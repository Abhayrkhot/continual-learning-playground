"""APIGen function-calling data (argilla/apigen-function-calling): xLAM + distilabel subsets.

Split by tool so evaluation measures generalization to APIs never seen in training:

* A tool is "held out" if ``sha1(name) % 1000 < 100`` (10% of tool names), deterministic and
  independent of row order. Held-out tools are further divided into validation tools
  (bucket < 30) and test tools (30..99), so validation and test never share an API either.
* Test / validation samples come from the execution-verified xLAM subset only, and every
  function they *call* must be a held-out tool of that split.
* Training samples may not *list* any held-out tool at all, not even as a distractor.
* Rows that mix are dropped. Queries that appear in an eval split are removed from training.
* Eval splits are sampled round-robin across called-tool sets (one sample per tool set per
  round), so popular APIs do not dominate the metric.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from clpg.data.reference import calls_to_reference
from clpg.data.tools import any_tool_to_spec
from clpg.schemas.core import Message, Sample, Task, ToolSpec

HELD_OUT_BUCKETS = 100  # of 1000
VAL_BUCKETS = 30


def tool_bucket(name: str) -> int:
    return int(hashlib.sha1(name.encode()).hexdigest(), 16) % 1000


def tool_split(name: str) -> str:
    b = tool_bucket(name)
    if b < VAL_BUCKETS:
        return "val"
    if b < HELD_OUT_BUCKETS:
        return "test"
    return "train"


def norm_query(q: str) -> str:
    return " ".join(q.lower().split())


def stable_key(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


@dataclass
class SplitResult:
    train: list[Sample] = field(default_factory=list)
    val: list[Sample] = field(default_factory=list)
    test: list[Sample] = field(default_factory=list)
    irr_val: list[Sample] = field(default_factory=list)  # abstention, validation tools only
    dropped: Counter[str] = field(default_factory=Counter)


def _row_to_sample(row: dict[str, Any], idx: int) -> tuple[Sample | None, str]:
    """Returns (sample, reason). `reason` names why a row was rejected, or its kind."""
    try:
        raw_tools = json.loads(row["tools"]) if row["tools"] else []
    except json.JSONDecodeError:
        return None, "bad_tools_json"
    try:
        tools = [any_tool_to_spec(t) for t in raw_tools]
    except (KeyError, TypeError, AttributeError):
        return None, "bad_tool_spec"
    origin = row.get("origin") or "unknown"
    answers_raw = row["answers"]
    try:
        answers = json.loads(answers_raw)
    except (json.JSONDecodeError, TypeError):
        answers = None
    if isinstance(answers, list):
        names = {t.name for t in tools}
        if not answers or any(
            not isinstance(a, dict) or a.get("name") not in names for a in answers
        ):
            return None, "answer_calls_unknown_function"
        for a in answers:
            props = next(t for t in tools if t.name == a["name"]).parameters["properties"]
            if any(k not in props for k in (a.get("arguments") or {})):
                return None, "answer_uses_unknown_param"
        reference = calls_to_reference(answers, tools)
        kind = "calls"
    elif isinstance(answers_raw, str) and answers_raw.startswith("The query cannot be answered"):
        reference = {"calls": [], "order_sensitive": False}
        kind = "irrelevance"
    else:
        return None, "unparseable_answer"
    sample = Sample(
        id=f"apigen-{origin.lower()}-{idx}",
        suite="apigen",
        task=Task.toolcall,
        messages=[Message(role="user", content=row["query"])],
        tools=tools or None,
        reference=reference,
        meta={"origin": origin, "kind": kind, "n_calls": len(reference["calls"])},
    )
    return sample, kind


def _called(sample: Sample) -> set[str]:
    return {next(iter(c)) for c in sample.reference["calls"]}


def _listed(sample: Sample) -> set[str]:
    return {t.name for t in (sample.tools or [])}


def split_rows(
    rows: Iterable[dict[str, Any]],
    n_test: int = 2000,
    n_val: int = 500,
    n_irr_val: int = 500,
    validate: Callable[[Sample], str | None] | None = None,
) -> SplitResult:
    """`validate` returns None for a usable sample, else a rejection reason."""
    res = SplitResult()
    pool: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    irr_cands: list[Sample] = []
    for idx, row in enumerate(rows):
        sample, reason = _row_to_sample(row, idx)
        if sample is None:
            res.dropped[reason] += 1
            continue
        bad = validate(sample) if validate else None
        if bad is not None:
            res.dropped[f"{sample.meta['origin']}:answer_rejected:{bad}"] += 1
            continue
        listed, called = _listed(sample), _called(sample)
        listed_splits = {tool_split(n) for n in listed}
        called_splits = {tool_split(n) for n in called}
        if (
            called
            and called_splits == {"val"}
            and listed - called
            and {tool_split(n) for n in listed - called} <= {"train", "val"}
        ):
            irr_cands.append(sample)
        if listed_splits <= {"train"}:
            pool["train"].append(sample)
        elif (
            sample.meta["origin"] == "xLAM"
            and called
            and len(called_splits) == 1
            and called_splits != {"train"}
        ):
            pool[called_splits.pop()].append(sample)
        else:
            res.dropped["mixes_held_out_tools"] += 1

    def take(
        samples: list[Sample], n: int, suite: str, group: Callable[[Sample], set[str]] = _called
    ) -> list[Sample]:
        """Round-robin over the set of called tools (listed tools for abstention), so each API
        carries about equal weight instead of the few popular ones dominating."""
        seen: set[str] = set()
        groups: dict[tuple[str, ...], list[Sample]] = {}
        for s in sorted(samples, key=lambda s: stable_key(s.id)):
            q = norm_query(s.messages[0].content or "")
            if q in seen:
                continue
            seen.add(q)
            groups.setdefault(tuple(sorted(group(s))), []).append(s)
        order = sorted(groups, key=lambda k: stable_key("|".join(k)))
        out: list[Sample] = []
        depth = 0
        while len(out) < n and any(len(groups[k]) > depth for k in order):
            for k in order:
                if depth < len(groups[k]) and len(out) < n:
                    out.append(groups[k][depth].model_copy(update={"suite": suite}))
            depth += 1
        return out

    res.test = take(pool["test"], n_test, "fc_unseen")
    res.val = take(pool["val"], n_val, "fc_val")
    eval_queries = {norm_query(s.messages[0].content or "") for s in res.test + res.val}
    for s in pool["train"]:
        if norm_query(s.messages[0].content or "") in eval_queries:
            res.dropped["train_query_in_eval"] += 1
            continue
        res.train.append(s.model_copy(update={"suite": "fc_train"}))
    # irr_val (added after round 1, docs/decisions.md 2026-11-30): queries whose answering
    # tools are validation tools, with those tools removed so only the row's own distractors
    # (train or validation tools, never test tools) remain and the right move is to call
    # nothing. Built from rows no other split uses and filtered against every other split, so
    # all pre-existing splits stay byte-identical.
    seen = eval_queries | {norm_query(s.messages[0].content or "") for s in res.train}
    used = {s.id for s in res.val}
    cands = []
    for s in irr_cands:
        if s.id in used or norm_query(s.messages[0].content or "") in seen:
            continue
        called = _called(s)
        cands.append(
            s.model_copy(
                update={
                    "id": f"{s.id}-irr",
                    "tools": [t for t in s.tools or [] if t.name not in called],
                    "reference": {"calls": [], "order_sensitive": False},
                    "meta": {
                        **s.meta,
                        "kind": "irrelevance",
                        "n_calls": 0,
                        "construction": "answering_tools_removed",
                        "removed": sorted(called),
                    },
                }
            )
        )
    res.irr_val = take(cands, n_irr_val, "irr_val", group=lambda s: set(s.meta["removed"]))
    return res


def iter_parquet_rows(path: str) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["answers", "query", "tools", "origin"])
    yield from table.to_pylist()


def tools_by_split(samples: Iterable[Sample]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for s in samples:
        for t in s.tools or []:
            out.setdefault(tool_split(t.name), set()).add(t.name)
    return out


__all__ = ["SplitResult", "ToolSpec", "split_rows", "tool_split"]
