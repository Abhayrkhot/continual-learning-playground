"""Paired comparison of two runs on the samples both scored."""

from __future__ import annotations

import uuid
from collections import Counter, defaultdict
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from sqlalchemy import and_, select
from sqlalchemy.orm import aliased

from clpg.analysis.stats import mcnemar_exact, paired_bootstrap
from clpg.service.api.deps import Engine
from clpg.service.api.runs import get_run_or_404
from clpg.service.schemas import CompareRow, CompareSummary, SuiteDelta
from clpg.service.tables import results

router = APIRouter(prefix="/api/compare", tags=["compare"])

RA = aliased(results, name="ra")
RB = aliased(results, name="rb")


async def _pairs(
    engine: Any, a: uuid.UUID, b: uuid.UUID, suite: str | None
) -> list[dict[str, Any]]:
    q = (
        select(
            RA.c.sample_id,
            RA.c.suite,
            RA.c.category,
            RA.c.correct.label("a_correct"),
            RB.c.correct.label("b_correct"),
            RA.c.failure_kind.label("a_failure"),
            RB.c.failure_kind.label("b_failure"),
        )
        .select_from(RA.join(RB, and_(RA.c.sample_id == RB.c.sample_id, RB.c.run_id == b)))
        .where(RA.c.run_id == a, RA.c.error.is_(None), RB.c.error.is_(None))
        .order_by(RA.c.suite, RA.c.sample_id)
    )
    if suite:
        q = q.where(RA.c.suite == suite)
    async with engine.connect() as conn:
        return [dict(r) for r in (await conn.execute(q)).mappings().all()]


def _delta(name: str, rows: list[dict[str, Any]]) -> SuiteDelta:
    a = [bool(r["a_correct"]) for r in rows]
    b = [bool(r["b_correct"]) for r in rows]
    n = len(rows)
    mean, lo, hi = paired_bootstrap(a, b, iters=2000) if n else (0.0, 0.0, 0.0)
    return SuiteDelta(
        suite=name,
        n=n,
        acc_a=sum(a) / n if n else 0.0,
        acc_b=sum(b) / n if n else 0.0,
        delta=mean,
        ci95=(lo, hi),
        mcnemar_p=mcnemar_exact(a, b),
        fixed=sum(1 for x, y in zip(a, b, strict=True) if not x and y),
        broken=sum(1 for x, y in zip(a, b, strict=True) if x and not y),
        both_correct=sum(1 for x, y in zip(a, b, strict=True) if x and y),
        both_wrong=sum(1 for x, y in zip(a, b, strict=True) if not x and not y),
    )


@router.get("/{a}/{b}/summary")
async def compare_summary(a: uuid.UUID, b: uuid.UUID, engine: Engine) -> CompareSummary:
    await get_run_or_404(engine, a)
    await get_run_or_404(engine, b)
    rows = await _pairs(engine, a, b, None)
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_suite[r["suite"]].append(r)
    trans: Counter[tuple[str, str]] = Counter(
        (r["a_failure"] or "correct", r["b_failure"] or "correct")
        for r in rows
        if r["a_failure"] != r["b_failure"]
    )
    return CompareSummary(
        a=a,
        b=b,
        overall=_delta("overall", rows),
        suites=[_delta(s, v) for s, v in sorted(by_suite.items())],
        failure_transitions=[{"from": f, "to": t, "n": n} for (f, t), n in trans.most_common(30)],
    )


@router.get("/{a}/{b}/rows")
async def compare_rows(
    a: uuid.UUID,
    b: uuid.UUID,
    engine: Engine,
    suite: str | None = None,
    filter: Annotated[Literal["all", "fixed", "broken", "both_wrong", "changed"], Query()] = "all",
) -> list[CompareRow]:
    """All paired rows (no completions; fetch those per sample). ~6K rows is ~0.5 MB of JSON,
    which the UI virtualizes, so there is no pagination here."""
    rows = await _pairs(engine, a, b, suite)

    def keep(r: dict[str, Any]) -> bool:
        a_ok, b_ok = bool(r["a_correct"]), bool(r["b_correct"])
        if filter == "fixed":
            return not a_ok and b_ok
        if filter == "broken":
            return a_ok and not b_ok
        if filter == "both_wrong":
            return not a_ok and not b_ok
        if filter == "changed":
            return a_ok != b_ok or r["a_failure"] != r["b_failure"]
        return True

    return [CompareRow.model_validate(r) for r in rows if keep(r)]
