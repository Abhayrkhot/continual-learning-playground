"""Offline batch evaluation with vLLM (Explorer GPUs).

Prompts come from `clpg.prompts.render` and completions are scored by
`clpg.scoring.registry.score_sample`: the same code the trainer and the service use. Decoding
is greedy so a run is a deterministic function of (model, adapter, data, code).
"""

from __future__ import annotations

import gzip
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

from clpg.analysis.stats import wilson
from clpg.analysis.summary import summarize
from clpg.data.build import read_jsonl
from clpg.models import get_model
from clpg.prompts import render
from clpg.schemas.core import Sample, Task
from clpg.scoring.registry import is_canonical_format, score_sample

SUITE_SETS = {
    "val": ["val/fc_val.jsonl", "val/irr_val.jsonl", "val/gsm8k_val.jsonl"],
    "heldout": [
        "suites/fc_unseen.jsonl",
        "suites/bfcl_ast.jsonl",
        "suites/bfcl_irrelevance.jsonl",
        "suites/gsm8k_test.jsonl",
    ],
}


def load_samples(data_dir: Path, suites: list[str], limit: int | None = None) -> list[Sample]:
    files: list[str] = []
    for s in suites:
        files += SUITE_SETS.get(s, [s])
    out: list[Sample] = []
    for f in files:
        samples = read_jsonl(data_dir / f)
        out += samples[:limit] if limit else samples
    return out


def score_record(sample: Sample, text: str, finish_reason: str | None) -> dict[str, Any]:
    res = score_sample(sample, text, finish_reason)
    return {
        "id": sample.id,
        "suite": sample.suite,
        "category": sample.meta.get("category") or sample.meta.get("kind"),
        "completion": text,
        "finish_reason": finish_reason,
        "correct": res.correct,
        "score": res.score,
        "failure": res.failure.model_dump(mode="json", exclude_none=True) if res.failure else None,
        "canonical": is_canonical_format(sample, text),
    }


def _suite_file(data_dir: Path, suite: str) -> Path:
    for sub in ("suites", "val", "train"):
        if (f := data_dir / sub / f"{suite}.jsonl").exists():
            return f
    raise FileNotFoundError(f"no data file for suite {suite!r} under {data_dir}")


def rescore_run(run_dir: Path, data_dir: Path) -> dict[str, Any]:
    """Score a finished run's stored completions again with the current scorer (no model), so
    runs scored under different scorer versions become comparable. Rewrites samples.jsonl.gz
    and summary.json in place, keeping the generation metadata and recording the change under
    ``run.rescored``."""
    from clpg.scoring import SCORER_VERSION

    with gzip.open(run_dir / "samples.jsonl.gz", "rt") as f:
        old = [json.loads(line) for line in f]
    by_id: dict[str, Sample] = {}
    for suite in sorted({r["suite"] for r in old}):
        by_id.update({s.id: s for s in read_jsonl(_suite_file(data_dir, suite))})
    new = []
    for r in old:
        rec = score_record(by_id[r["id"]], r["completion"], r.get("finish_reason"))
        for k in ("prompt_tokens", "completion_tokens"):
            if k in r:
                rec[k] = r[k]
        new.append(rec)
    prev = json.loads((run_dir / "summary.json").read_text())
    summary = summarize(new)
    summary["run"] = {
        **prev.get("run", {}),
        "rescored": {
            "from_scorer_version": prev.get("scorer_version", 1),
            "changed_outcomes": sum(
                a["correct"] != b["correct"] for a, b in zip(old, new, strict=True)
            ),
            "git_sha": os.environ.get("CLPG_GIT_SHA", "unknown"),
        },
    }
    if prev.get("scorer_version", 1) == SCORER_VERSION:
        summary["run"]["rescored"] = prev.get("run", {}).get("rescored")
    with gzip.open(run_dir / "samples.jsonl.gz", "wt") as f:
        for r in new:
            f.write(json.dumps(r) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


class OfflineEvaluator:
    """One vLLM engine; evaluates the base model and any number of LoRA adapters (hot-swapped)."""

    def __init__(
        self,
        model: str,
        max_model_len: int = 16384,
        enable_lora: bool = True,
        max_lora_rank: int = 64,
        seed: int = 0,
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM

        self.model = model
        self.spec = get_model(model)
        self.seed = seed
        self.tok = AutoTokenizer.from_pretrained(self.spec.hf_id)
        self.llm = LLM(
            model=self.spec.hf_id,
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=0.85,
            seed=seed,
            enable_prefix_caching=True,
            enable_lora=enable_lora,
            max_lora_rank=max_lora_rank,
        )
        self._lora_ids: dict[str, int] = {}

    def prompts(self, samples: list[Sample]) -> tuple[list[str], list[int]]:
        prompts = [render(s, self.tok, self.spec.chat_template_kwargs) for s in samples]
        lens = [len(self.tok(p, add_special_tokens=False).input_ids) for p in prompts]
        return prompts, lens

    def evaluate(
        self,
        samples: list[Sample],
        run_id: str,
        out_dir: Path,
        adapter: str | None = None,
        max_tokens_tool: int = 768,
        max_tokens_math: int = 1024,
        suites: list[str] | None = None,
    ) -> dict[str, Any]:
        import torch
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        prompts, prompt_lens = self.prompts(samples)
        max_new = [max_tokens_math if s.task is Task.math else max_tokens_tool for s in samples]
        params = [SamplingParams(temperature=0.0, max_tokens=m, seed=self.seed) for m in max_new]
        lora = None
        if adapter:
            lid = self._lora_ids.setdefault(adapter, len(self._lora_ids) + 1)
            lora = LoRARequest(f"a{lid}", lid, adapter)
        t0 = time.perf_counter()
        outputs = self.llm.generate(prompts, params, lora_request=lora, use_tqdm=False)
        gen_s = time.perf_counter() - t0

        records = []
        completion_tokens = 0
        t1 = time.perf_counter()
        for s, o, pl in zip(samples, outputs, prompt_lens, strict=True):
            c = o.outputs[0]
            rec = score_record(s, c.text, c.finish_reason)
            rec["prompt_tokens"] = pl
            rec["completion_tokens"] = len(c.token_ids)
            completion_tokens += len(c.token_ids)
            records.append(rec)
        score_s = time.perf_counter() - t1

        summary = summarize(records)
        summary["run"] = {
            "run_id": run_id,
            "model": self.model,
            "hf_id": self.spec.hf_id,
            "adapter": adapter,
            "suites": suites,
            "decoding": {
                "temperature": 0.0,
                "max_tokens_tool": max_tokens_tool,
                "max_tokens_math": max_tokens_math,
                "seed": self.seed,
            },
            "git_sha": os.environ.get("CLPG_GIT_SHA", "unknown"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "host": platform.node(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "n_samples": len(records),
            "generate_seconds": gen_s,
            "score_seconds": score_s,
            "completion_tokens": completion_tokens,
        }
        out = out_dir / run_id
        out.mkdir(parents=True, exist_ok=True)
        with gzip.open(out / "samples.jsonl.gz", "wt") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def run_offline(
    model: str,
    data_dir: Path,
    suites: list[str],
    out_dir: Path,
    run_id: str,
    adapter: str | None = None,
    limit: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    samples = load_samples(data_dir, suites, limit)
    ev = OfflineEvaluator(model, enable_lora=adapter is not None, seed=seed)
    return ev.evaluate(samples, run_id, out_dir, adapter=adapter, suites=suites)


def checkpoint_dirs(run_dir: Path) -> list[tuple[int, Path]]:
    out = []
    for d in (run_dir / "checkpoints").iterdir():
        if d.name.startswith("checkpoint-") and (d / "adapter_config.json").exists():
            out.append((int(d.name.split("-")[1]), d))
    return sorted(out)


def select_checkpoint(
    curve: list[dict[str, Any]], select_suite: str, guard_suites: list[str] | tuple[str, ...] = ()
) -> dict[str, Any]:
    """The pre-registered selection rule (docs/decisions.md). `curve[0]` is the starting policy
    (step 0). A point is eligible if, on every guard suite, it is no lower than the start minus
    the half-width of the start's 95% Wilson interval; among eligible points (the start always
    is) the highest `select_suite` accuracy wins, ties to the earlier step."""
    start = curve[0]
    floors = {}
    for g in guard_suites:
        p, n = start[g], start["n"][g]
        lo, hi = wilson(round(p * n), n)
        floors[g] = p - (hi - lo) / 2
    eligible = [c for c in curve if all(c[g] >= floors[g] for g in guard_suites)]
    best = max(eligible, key=lambda c: (c.get(select_suite, 0.0), -c["step"]))
    return {
        "select_suite": select_suite,
        "guard": {
            "suites": list(guard_suites),
            "floors": floors,
            "rejected_steps": [c["step"] for c in curve if c not in eligible],
        },
        "best": best,
        "curve": curve,
    }


def sweep_checkpoints(
    model: str,
    run_dir: Path,
    data_dir: Path,
    select_suite: str = "fc_val",
    guard_suites: list[str] | None = None,
    seed: int = 0,
    tag: str = "",
) -> dict[str, Any]:
    """Score the starting policy (step 0: the base model, or the run's `init_adapter`) and every
    saved adapter on the validation suites, then apply `select_checkpoint`. Guard suites and the
    start default to the run's own config.json. Held-out suites are never touched here."""
    cfg_path = run_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    if guard_suites is None:
        guard_suites = list(cfg.get("guard_suites") or [])
    samples = load_samples(data_dir, ["val"])
    ev = OfflineEvaluator(model, seed=seed)
    points: list[tuple[int, str | None]] = [(0, cfg.get("init_adapter"))]
    points += [(step, str(path)) for step, path in checkpoint_dirs(run_dir)]
    if len(points) == 1:
        raise RuntimeError(f"no checkpoints under {run_dir}")
    curve = []
    for step, adapter in points:
        summ = ev.evaluate(
            samples, f"step-{step}", run_dir / f"val{tag}", adapter=adapter, suites=["val"]
        )
        curve.append(
            {
                "step": step,
                "adapter": adapter,
                **{k: v["accuracy"] for k, v in summ["suites"].items()},
                "n": {k: v["n"] for k, v in summ["suites"].items()},
            }
        )
    sel = select_checkpoint(curve, select_suite, guard_suites)
    (run_dir / f"selection{tag}.json").write_text(json.dumps(sel, indent=2) + "\n")
    return sel
