"""Turn per-sample records into the summary every run stores (offline evaluator and service).

A record is a dict with at least ``id, suite, correct``; optional ``category``, ``failure``
(``{"kind": ...}``), ``finish_reason``, ``completion_tokens``, ``canonical``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from clpg.analysis.stats import wilson
from clpg.scoring import SCORER_VERSION

# The pre-registered primary metric (docs/decisions.md): tool-calling accuracy on held-out
# samples, micro-averaged over the unseen-tool APIGen split and BFCL AST.
PRIMARY_SUITES = ("fc_unseen", "bfcl_ast")


def _block(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    k = sum(1 for r in recs if r["correct"])
    lo, hi = wilson(k, n)
    failures = Counter(r["failure"]["kind"] for r in recs if r.get("failure"))
    out: dict[str, Any] = {
        "n": n,
        "correct": k,
        "accuracy": k / n if n else 0.0,
        "ci95": [lo, hi],
        "failures": dict(failures.most_common()),
    }
    toks = [r["completion_tokens"] for r in recs if r.get("completion_tokens") is not None]
    if toks:
        out["mean_completion_tokens"] = sum(toks) / len(toks)
    if any("finish_reason" in r for r in recs):
        out["truncated"] = sum(1 for r in recs if r.get("finish_reason") == "length")
    if any("canonical" in r for r in recs):
        out["canonical_format"] = sum(1 for r in recs if r.get("canonical")) / n if n else 0.0
    return out


def summarize(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    recs = list(records)
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_suite[r["suite"]].append(r)
        if r.get("category"):
            by_cat[f"{r['suite']}/{r['category']}"].append(r)
    out: dict[str, Any] = {
        "scorer_version": SCORER_VERSION,
        "overall": _block(recs),
        "suites": {k: _block(v) for k, v in sorted(by_suite.items())},
        "categories": {k: _block(v) for k, v in sorted(by_cat.items())},
    }
    primary = [r for r in recs if r["suite"] in PRIMARY_SUITES]
    if primary and all(s in by_suite for s in PRIMARY_SUITES):
        out["primary"] = {"suites": list(PRIMARY_SUITES), **_block(primary)}
    return out
