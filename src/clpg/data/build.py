"""Build every split from the raw downloads into JSONL files plus a manifest.

Layout under ``out``::

    suites/  fc_unseen, bfcl_ast, bfcl_irrelevance, gsm8k_test   (held-out, reported)
    val/     fc_val, gsm8k_val, irr_val                           (checkpoint selection)
    train/   fc_train, gsm8k_train
    manifest.json                                                 (counts, hashes, drops)

Every tool-calling reference is checked against its own ground truth with the scorer; APIGen
rows whose answer the checker rejects (answer contradicts its schema) are dropped and counted.
For BFCL the same check runs and any rejection is reported as a checker bug, not dropped.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from clpg.data import apigen, bfcl, gsm8k
from clpg.schemas.core import Sample, Task, ToolCall
from clpg.scoring.toolcall import OMIT, score_calls


def _first_acceptable(cand: Any) -> Any:
    """Materialize one concrete value from a BFCL candidate."""
    if isinstance(cand, dict):
        out = {}
        for k, acc in cand.items():
            vals = [a for a in (acc if isinstance(acc, list) else [acc]) if a != OMIT]
            if vals:
                out[k] = _first_acceptable(vals[0])
        return out
    if isinstance(cand, list):
        return [_first_acceptable(c) for c in cand]
    return cand


def reference_answer(sample: Sample) -> list[ToolCall]:
    """The minimal answer the reference accepts: optional parameters left out, the first
    acceptable value for the rest (schema-required parameters are always filled in)."""
    tools = {t.name: t for t in sample.tools or []}
    calls = []
    for exp in sample.reference["calls"]:
        name, args = next(iter(exp.items()))
        spec = tools.get(name)
        required = set(spec.parameters.get("required", [])) if spec else set()
        concrete = {}
        for arg, acceptable in args.items():
            vals = [a for a in acceptable if not (isinstance(a, str) and a == OMIT)]
            if not vals or (arg not in required and len(vals) < len(acceptable)):
                continue
            concrete[arg] = _first_acceptable(vals[0])
        calls.append(ToolCall(name=name, arguments=concrete))
    return calls


def self_check(sample: Sample) -> str | None:
    if sample.task is not Task.toolcall or not sample.reference["calls"]:
        return None
    res = score_calls(
        reference_answer(sample),
        sample.reference,
        sample.tools,
        sample.meta.get("type_overrides"),
        variables=sample.meta.get("checker") == "bfcl",
    )
    return None if res.correct else (res.failure.kind.value if res.failure else "unknown")


def write_jsonl(path: Path, samples: list[Sample]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w") as f:
        for s in samples:
            line = s.model_dump_json(exclude_none=True) + "\n"
            f.write(line)
            h.update(line.encode())
    return {"n": len(samples), "sha256": h.hexdigest()}


def read_jsonl(path: Path) -> list[Sample]:
    with path.open() as f:
        return [Sample.model_validate_json(line) for line in f if line.strip()]


def build(raw: Path, out: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = {"files": {}, "dropped": {}, "self_check": {}}

    split = apigen.split_rows(
        apigen.iter_parquet_rows(str(raw / "apigen.parquet")), validate=self_check
    )
    kept = {"fc_unseen": split.test, "fc_val": split.val, "fc_train": split.train}
    manifest["dropped"]["apigen"] = dict(sorted(split.dropped.items()))

    b = bfcl.load_all(raw)
    bfcl_rejects: Counter[str] = Counter()
    rejected_ids: list[str] = []
    for s in b["bfcl_ast"]:
        r = self_check(s)
        if r is not None:
            bfcl_rejects[r] += 1
            rejected_ids.append(s.id)
    manifest["self_check"]["bfcl_ast"] = dict(bfcl_rejects)
    manifest["self_check"]["bfcl_ast_rejected_ids"] = rejected_ids[:50]

    import pyarrow.parquet as pq

    g_train_rows = pq.read_table(raw / "gsm8k_train.parquet").to_pylist()
    g_test_rows = pq.read_table(raw / "gsm8k_test.parquet").to_pylist()
    g_train, g_val = gsm8k.split_train(gsm8k.to_samples(g_train_rows, "train"))
    g_test = gsm8k.to_samples(g_test_rows, "test")

    files = {
        "suites/fc_unseen.jsonl": kept["fc_unseen"],
        "suites/bfcl_ast.jsonl": b["bfcl_ast"],
        "suites/bfcl_irrelevance.jsonl": b["bfcl_irrelevance"],
        "suites/gsm8k_test.jsonl": g_test,
        "val/fc_val.jsonl": kept["fc_val"],
        "val/gsm8k_val.jsonl": g_val,
        "val/irr_val.jsonl": split.irr_val,
        "train/fc_train.jsonl": kept["fc_train"],
        "train/gsm8k_train.jsonl": g_train,
    }
    for rel, samples in files.items():
        manifest["files"][rel] = write_jsonl(out / rel, samples)

    train_tools = {t.name for s in kept["fc_train"] for t in s.tools or []}
    eval_called = {
        name: {next(iter(c)) for s in kept[name] for c in s.reference["calls"]}
        for name in ("fc_unseen", "fc_val")
    }
    manifest["tool_split"] = {
        "train_listed_tools": len(train_tools),
        "fc_unseen_called_tools": len(eval_called["fc_unseen"]),
        "fc_val_called_tools": len(eval_called["fc_val"]),
        "fc_unseen_called_in_train": len(eval_called["fc_unseen"] & train_tools),
        "fc_val_called_in_train": len(eval_called["fc_val"] & train_tools),
        "val_test_overlap": len(eval_called["fc_unseen"] & eval_called["fc_val"]),
    }
    held_out = sum(manifest["files"][f"suites/{n}.jsonl"]["n"] for n in
                   ("fc_unseen", "bfcl_ast", "bfcl_irrelevance", "gsm8k_test"))
    manifest["held_out_samples"] = held_out
    kinds = Counter(s.meta.get("kind") for s in kept["fc_train"])
    manifest["fc_train_kinds"] = dict(kinds)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
