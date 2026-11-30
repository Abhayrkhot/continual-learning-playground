"""Runs: create, list, inspect, cancel, stream progress, page through results, failure report."""

from __future__ import annotations

import asyncio
import uuid
from collections import Counter, defaultdict
from collections.abc import AsyncIterator
from typing import Annotated, Any

import orjson
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select

from clpg.service.api.deps import Engine
from clpg.service.schemas import (
    TERMINAL,
    FailureGroup,
    FailureReport,
    ResultDetail,
    ResultPage,
    ResultRow,
    RunCreate,
    RunDetail,
    RunOut,
)
from clpg.service.tables import results, runs, samples, traces

router = APIRouter(prefix="/api/runs", tags=["runs"])

RUN_COLS = [
    runs.c.id,
    runs.c.name,
    runs.c.kind,
    runs.c.status,
    runs.c.model_label,
    runs.c.suites,
    runs.c.n_total,
    runs.c.n_done,
    runs.c.n_errors,
    runs.c.parent_id,
    runs.c.created_at,
    runs.c.started_at,
    runs.c.finished_at,
    runs.c.error,
    runs.c.attempts,
    runs.c.summary["overall"]["accuracy"].as_float().label("accuracy"),
    runs.c.summary["primary"]["accuracy"].as_float().label("primary_accuracy"),
]
ROW_COLS = [
    results.c.sample_id,
    results.c.suite,
    results.c.category,
    results.c.correct,
    results.c.score,
    results.c.failure_kind,
    results.c.finish_reason,
    results.c.latency_ms,
    results.c.completion_tokens,
    results.c.error,
]


async def get_run_or_404(engine: Any, run_id: uuid.UUID) -> dict[str, Any]:
    async with engine.connect() as conn:
        row = (await conn.execute(select(runs).where(runs.c.id == run_id))).mappings().first()
    if row is None:
        raise HTTPException(404, "run not found")
    out = dict(row)
    summary = out.get("summary") or {}
    out["accuracy"] = summary.get("overall", {}).get("accuracy")
    out["primary_accuracy"] = summary.get("primary", {}).get("accuracy")
    return out


@router.post("", status_code=201)
async def create_run(body: RunCreate, engine: Engine) -> RunDetail:
    if body.backend.kind in ("completions", "chat") and not (
        body.backend.base_url and body.backend.model
    ):
        raise HTTPException(422, "completions/chat backends need base_url and model")
    if body.backend.kind == "replay":
        raise HTTPException(422, "replay runs are created by uploading traces")
    async with engine.begin() as conn:
        counts: dict[str, int] = dict(
            (
                await conn.execute(
                    select(samples.c.suite, func.count())
                    .where(samples.c.suite.in_(body.suites))
                    .group_by(samples.c.suite)
                )
            ).all()
        )
        missing = [s for s in body.suites if s not in counts]
        if missing:
            raise HTTPException(422, f"unknown suites: {missing}")
        n_total = sum(counts.values())
        if body.sample_limit:
            n_total = min(n_total, body.sample_limit)
        config = body.model_dump(
            mode="json",
            exclude_none=True,
            include={"backend", "decoding", "concurrency", "sample_limit", "max_error_rate"},
        )
        row = (
            (
                await conn.execute(
                    runs.insert()
                    .values(
                        name=body.name,
                        kind="eval",
                        status="queued",
                        model_label=body.model_label,
                        config=config,
                        suites=body.suites,
                        n_total=n_total,
                        parent_id=body.parent_id,
                    )
                    .returning(runs)
                )
            )
            .mappings()
            .one()
        )
    return RunDetail.model_validate(dict(row))


@router.get("")
async def list_runs(
    engine: Engine,
    kind: str | None = None,
    status: str | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[RunOut]:
    q = select(*RUN_COLS).order_by(runs.c.created_at.desc()).limit(limit)
    if kind:
        q = q.where(runs.c.kind == kind)
    if status:
        q = q.where(runs.c.status == status)
    async with engine.connect() as conn:
        rows = (await conn.execute(q)).mappings().all()
    return [RunOut.model_validate(dict(r)) for r in rows]


@router.get("/{run_id}")
async def get_run(run_id: uuid.UUID, engine: Engine) -> RunDetail:
    return RunDetail.model_validate(await get_run_or_404(engine, run_id))


@router.post("/{run_id}/cancel")
async def cancel_run(run_id: uuid.UUID, engine: Engine) -> RunOut:
    async with engine.begin() as conn:
        # Two statements keep the intent obvious: queued runs are cancelled outright, running
        # runs are asked to stop (the worker sees 'cancelling' on its next heartbeat).
        await conn.execute(
            runs.update()
            .where(runs.c.id == run_id, runs.c.status == "queued")
            .values(status="cancelled", finished_at=func.now())
        )
        await conn.execute(
            runs.update()
            .where(runs.c.id == run_id, runs.c.status == "running")
            .values(status="cancelling")
        )
    return RunOut.model_validate(await get_run_or_404(engine, run_id))


@router.delete("/{run_id}", status_code=204)
async def delete_run(run_id: uuid.UUID, engine: Engine) -> None:
    run = await get_run_or_404(engine, run_id)
    if run["status"] in ("running", "cancelling"):
        raise HTTPException(409, "cancel the run before deleting it")
    async with engine.begin() as conn:
        await conn.execute(runs.delete().where(runs.c.id == run_id))


@router.get("/{run_id}/events", response_class=StreamingResponse)
async def run_events(run_id: uuid.UUID, request: Request, engine: Engine) -> StreamingResponse:
    """Server-sent events with progress until the run reaches a terminal state."""
    await get_run_or_404(engine, run_id)

    async def stream() -> AsyncIterator[bytes]:
        last = None
        while not await request.is_disconnected():
            async with engine.connect() as conn:
                row = (
                    (
                        await conn.execute(
                            select(
                                runs.c.status, runs.c.n_done, runs.c.n_total, runs.c.n_errors
                            ).where(runs.c.id == run_id)
                        )
                    )
                    .mappings()
                    .first()
                )
            if row is None:
                yield b"event: gone\ndata: {}\n\n"
                return
            cur = {str(k): v for k, v in row.items()}
            if cur != last:
                yield b"event: progress\ndata: " + orjson.dumps(cur) + b"\n\n"
                last = cur
            if cur["status"] in TERMINAL:
                yield b"event: done\ndata: " + orjson.dumps(cur) + b"\n\n"
                return
            await asyncio.sleep(0.5)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/{run_id}/results")
async def list_results(
    run_id: uuid.UUID,
    engine: Engine,
    suite: str | None = None,
    correct: bool | None = None,
    failure_kind: str | None = None,
    after: str | None = None,
    limit: Annotated[int, Query(ge=1, le=10000)] = 500,
) -> ResultPage:
    """Keyset pagination by sample id (stable under concurrent inserts)."""
    q = select(*ROW_COLS).where(results.c.run_id == run_id)
    if suite:
        q = q.where(results.c.suite == suite)
    if correct is not None:
        q = q.where(results.c.correct.is_(correct))
    if failure_kind:
        q = q.where(results.c.failure_kind == failure_kind)
    if after:
        q = q.where(results.c.sample_id > after)
    q = q.order_by(results.c.sample_id).limit(limit + 1)
    async with engine.connect() as conn:
        rows = (await conn.execute(q)).mappings().all()
    items = [ResultRow.model_validate(dict(r)) for r in rows[:limit]]
    nxt = items[-1].sample_id if len(rows) > limit and items else None
    return ResultPage(items=items, next_after=nxt)


@router.get("/{run_id}/export", response_class=StreamingResponse)
async def export_results(run_id: uuid.UUID, engine: Engine) -> StreamingResponse:
    """Every result row with its completion, as NDJSON (streamed; ordered by sample id)."""
    await get_run_or_404(engine, run_id)
    cols = [*ROW_COLS, results.c.completion, results.c.prompt_tokens, results.c.canonical]

    async def stream() -> AsyncIterator[bytes]:
        async with engine.connect() as conn:
            res = await conn.stream(
                select(*cols).where(results.c.run_id == run_id).order_by(results.c.sample_id)
            )
            async for row in res.mappings():
                yield orjson.dumps({str(k): v for k, v in row.items()}) + b"\n"

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="run-{run_id}.jsonl"'},
    )


@router.get("/{run_id}/results/{sample_id}")
async def get_result(run_id: uuid.UUID, sample_id: str, engine: Engine) -> ResultDetail:
    async with engine.connect() as conn:
        row = (
            (
                await conn.execute(
                    select(
                        *ROW_COLS, results.c.completion, results.c.failure, results.c.canonical
                    ).where(results.c.run_id == run_id, results.c.sample_id == sample_id)
                )
            )
            .mappings()
            .first()
        )
        if row is None:
            raise HTTPException(404, "result not found")
        sample = (
            await conn.execute(select(samples.c.payload).where(samples.c.id == sample_id))
        ).scalar_one()
        trace = (
            (
                await conn.execute(
                    select(traces.c.messages, traces.c.tools, traces.c.meta).where(
                        traces.c.run_id == run_id, traces.c.sample_id == sample_id
                    )
                )
            )
            .mappings()
            .first()
        )
    return ResultDetail.model_validate(
        {**dict(row), "sample": sample, "trace": dict(trace) if trace else None}
    )


@router.get("/{run_id}/failures")
async def failure_report(
    run_id: uuid.UUID, engine: Engine, examples: Annotated[int, Query(ge=0, le=50)] = 5
) -> FailureReport:
    """Failures grouped by (suite, root cause), with the functions / arguments they hit most."""
    await get_run_or_404(engine, run_id)
    async with engine.connect() as conn:
        n_scored = (
            await conn.execute(
                select(func.count()).where(results.c.run_id == run_id, results.c.error.is_(None))
            )
        ).scalar_one()
        rows = (
            (
                await conn.execute(
                    select(
                        results.c.sample_id,
                        results.c.suite,
                        results.c.failure_kind,
                        results.c.failure,
                    )
                    .where(results.c.run_id == run_id, results.c.correct.is_(False))
                    .order_by(results.c.sample_id)
                )
            )
            .mappings()
            .all()
        )
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["suite"], r["failure_kind"] or "unknown")].append(dict(r))
    out = []
    for (suite, kind), items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        targets: Counter[str] = Counter()
        for it in items:
            f = it["failure"] or {}
            tgt = ".".join(x for x in (f.get("function"), f.get("argument")) if x)
            if tgt:
                targets[tgt] += 1
        out.append(
            FailureGroup(
                suite=suite,
                failure_kind=kind,
                n=len(items),
                share_of_failures=len(items) / max(len(rows), 1),
                examples=[it["sample_id"] for it in items[:examples]],
                top_targets=[{"target": t, "n": n} for t, n in targets.most_common(5)],
            )
        )
    return FailureReport(run_id=run_id, n_scored=n_scored, n_failed=len(rows), groups=out)
