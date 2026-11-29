"""BFCL v3 (Berkeley Function Calling Leaderboard), Python AST categories and irrelevance.

Only single-turn categories with an AST ground truth are used. Questions are taken verbatim
(including live categories' system messages); function definitions are converted to JSON
Schema with BFCL's own type mapping, and the source types the checker needs (float, tuple,
any) are kept in ``meta["type_overrides"]``.
"""

from __future__ import annotations

import json
from pathlib import Path

from clpg.data.tools import bfcl_function_to_spec
from clpg.schemas.core import JSON, Message, Sample, Task

AST_CATEGORIES = (
    "simple",
    "multiple",
    "parallel",
    "parallel_multiple",
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
)
IRRELEVANCE_CATEGORIES = ("irrelevance",)


def _read_jsonl(path: Path) -> list[JSON]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _index_key(sample_id: str) -> str:
    return sample_id.split("-")[0]


def load_category(raw_dir: Path, category: str) -> list[Sample]:
    questions = _read_jsonl(raw_dir / f"BFCL_v3_{category}.json")
    answers: dict[str, JSON] = {}
    ans_path = raw_dir / "possible_answer" / f"BFCL_v3_{category}.json"
    if ans_path.exists():
        # Keyed by the index part of the id: live ids carry a suffix that is not always
        # consistent between files (live_multiple_1052-79-0 vs live_multiple_1052-279-0).
        answers = {_index_key(a["id"]): a for a in _read_jsonl(ans_path)}
    suite = "bfcl_irrelevance" if category in IRRELEVANCE_CATEGORIES else "bfcl_ast"
    out = []
    for q in questions:
        tools, overrides = [], {}
        for fn in q["function"]:
            spec, ov = bfcl_function_to_spec(fn)
            tools.append(spec)
            overrides.update(ov)
        turn = q["question"][0]
        if category in IRRELEVANCE_CATEGORIES:
            reference: JSON = {"calls": [], "order_sensitive": False}
        else:
            calls = answers[_index_key(q["id"])]["ground_truth"]
            if category.endswith("simple") and len(q["function"]) == 1 and len(calls) == 1:
                # BFCL's simple checker matches the documented function name, not the answer's
                # key; a few answers use a different spelling (simple_363).
                doc_name = q["function"][0]["name"]
                calls = [{doc_name: next(iter(calls[0].values()))}]
            reference = {"calls": calls, "order_sensitive": False}
        out.append(
            Sample(
                id=f"bfcl-{q['id']}",
                suite=suite,
                task=Task.toolcall,
                messages=[Message(role=m["role"], content=m["content"]) for m in turn],
                tools=tools,
                reference=reference,
                meta={
                    "category": category,
                    "checker": "bfcl",
                    "n_calls": len(reference["calls"]),
                    "type_overrides": overrides,
                    "raw_functions": q["function"],
                },
            )
        )
    return out


def load_all(raw_dir: Path) -> dict[str, list[Sample]]:
    ast_samples: list[Sample] = []
    for c in AST_CATEGORIES:
        ast_samples += load_category(raw_dir, c)
    irr: list[Sample] = []
    for c in IRRELEVANCE_CATEGORIES:
        irr += load_category(raw_dir, c)
    return {"bfcl_ast": ast_samples, "bfcl_irrelevance": irr}
