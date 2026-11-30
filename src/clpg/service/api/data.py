"""Samples, trace uploads, and training telemetry."""

from __future__ import annotations

import uuid
from typing import Annotated, Any, Literal

import orjson
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import ValidationError
from sqlalchemy import func, literal_column, select
from sqlalchemy.dialects.postgresql import insert

from clpg.config import get_settings
from clpg.schemas.core import Sample
from clpg.service.api.deps import Engine
from clpg.service.api.runs import get_run_or_404
from clpg.service.ingest import iter_lines, parse_upload
from clpg.service.schemas import (
    Health,
    MetricPoint,
    RewardHistogram,
    SampleUpload,
    SuiteInfo,
    TraceUploadReport,
    TrainingImportReport,
)
from clpg.service.tables import runs, samples, traces, training_metrics, training_rollouts

router = APIRouter(prefix="/api", tags=["data"])
CHUNK = 1000


async def _read_limited(file: UploadFile) -> bytes:
    limit = get_settings().max_upload_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"upload exceeds {limit} bytes")
    return data


@router.get("/suites")
async def list_suites(engine: Engine) -> list[SuiteInfo]:
    async with engine.connect() as conn:
        rows = (
            (
                await conn.execute(
                    select(samples.c.suite, samples.c.task, func.count().label("n"))
                    .group_by(samples.c.suite, samples.c.task)
                    .order_by(samples.c.suite)
                )
            )
            .mappings()
            .all()
        )
    return [SuiteInfo.model_validate(dict(r)) for r in rows]


@router.post("/samples")
async def upload_samples(engine: Engine, file: Annotated[UploadFile, File()]) -> SampleUpload:
    """JSONL of `Sample` objects (the files under data/suites, data/val). Upserts by id."""
    data = await _read_limited(file)
    rows: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for n, raw in enumerate(iter_lines(data), start=1):
        if not raw.strip():
            continue
        try:
            s = Sample.model_validate_json(raw)
        except ValidationError as e:
            if len(rejected) < 100:
                rejected.append({"line": n, "error": e.errors()[0]["msg"]})
            continue
        rows.append(
            {
                "id": s.id,
                "suite": s.suite,
                "task": s.task.value,
                "category": s.meta.get("category") or s.meta.get("kind"),
                "payload": s.model_dump(mode="json", exclude_none=True),
            }
        )
    inserted = 0
    by_suite: dict[str, int] = {}
    async with engine.begin() as conn:
        for i in range(0, len(rows), CHUNK):
            chunk = rows[i : i + CHUNK]
            ins = insert(samples).values(chunk)
            stmt: Any = ins.on_conflict_do_update(
                index_elements=[samples.c.id],
                set_={
                    "suite": ins.excluded.suite,
                    "task": ins.excluded.task,
                    "category": ins.excluded.category,
                    "payload": ins.excluded.payload,
                },
            ).returning(literal_column("(xmax = 0)"))  # xmax = 0 marks a fresh insert
            inserted += sum(1 for x in (await conn.execute(stmt)).scalars() if x)
        for r in rows:
            by_suite[r["suite"]] = by_suite.get(r["suite"], 0) + 1
    return SampleUpload(
        inserted=inserted, updated=len(rows) - inserted, by_suite=by_suite, rejected=rejected
    )


@router.post("/traces")
async def upload_traces(
    engine: Engine,
    file: Annotated[UploadFile, File(description="JSONL or JSONL.gz of agent traces")],
    name: Annotated[str, Form(min_length=1)],
    model_label: Annotated[str | None, Form()] = None,
) -> TraceUploadReport:
    """Store the traces and queue a scoring-only (replay) run over them."""
    data = await _read_limited(file)
    async with engine.connect() as conn:
        known = set((await conn.execute(select(samples.c.id))).scalars().all())
    rep = parse_upload(data, known)
    if not rep.rows:
        return TraceUploadReport(
            run_id=None,
            accepted=0,
            rejected=rep.rejected,
            formats=dict(rep.formats),
            errors=rep.errors,
        )
    async with engine.connect() as conn:
        suite_of = dict(
            (
                await conn.execute(
                    select(samples.c.id, samples.c.suite).where(
                        samples.c.id.in_([r.sample_id for r in rep.rows])
                    )
                )
            ).all()
        )
    suites = sorted({suite_of[r.sample_id] for r in rep.rows})
    async with engine.begin() as conn:
        run_id = (
            await conn.execute(
                runs.insert()
                .values(
                    name=name,
                    kind="eval",
                    status="queued",
                    model_label=model_label,
                    config={
                        "backend": {"kind": "replay"},
                        "source": "upload",
                        "formats": dict(rep.formats),
                    },
                    suites=suites,
                    n_total=len(rep.rows),
                )
                .returning(runs.c.id)
            )
        ).scalar_one()
        for i in range(0, len(rep.rows), CHUNK):
            await conn.execute(
                traces.insert(),
                [
                    {
                        "run_id": run_id,
                        "sample_id": r.sample_id,
                        "messages": r.messages,
                        "tools": r.tools,
                        "meta": r.meta
                        | {
                            "completion": r.completion,
                            "finish_reason": r.finish_reason,
                            "format": r.fmt,
                        },
                        "content_hash": r.content_hash,
                    }
                    for r in rep.rows[i : i + CHUNK]
                ],
            )
    return TraceUploadReport(
        run_id=run_id,
        accepted=len(rep.rows),
        rejected=rep.rejected,
        formats=dict(rep.formats),
        errors=rep.errors,
    )


@router.post("/training/import")
async def import_training(
    engine: Engine,
    name: Annotated[str, Form(min_length=1)],
    metrics: Annotated[UploadFile, File(description="trainer metrics JSONL: {step, ...}")],
    rollouts: Annotated[UploadFile | None, File(description="sampled rollouts JSONL")] = None,
    model_label: Annotated[str | None, Form()] = None,
    config: Annotated[str | None, Form(description="JSON training config")] = None,
) -> TrainingImportReport:
    m_rows: dict[int, dict[str, float]] = {}
    for raw in iter_lines(await _read_limited(metrics)):
        if not raw.strip():
            continue
        rec = orjson.loads(raw)
        step = int(rec.pop("step"))
        vals = {k: float(v) for k, v in rec.items() if isinstance(v, (int, float))}
        m_rows.setdefault(step, {}).update(vals)
    r_rows: list[dict[str, Any]] = []
    if rollouts is not None:
        for raw in iter_lines(await _read_limited(rollouts)):
            if raw.strip():
                rec = orjson.loads(raw)
                r_rows.append(
                    {
                        "step": int(rec["step"]),
                        "sample_id": rec.get("sample_id"),
                        "reward": float(rec["reward"]),
                        "correct": rec.get("correct"),
                        "failure_kind": rec.get("failure_kind"),
                        "completion": rec.get("completion"),
                    }
                )
    cfg = orjson.loads(config) if config else {}
    async with engine.begin() as conn:
        run_id = (
            await conn.execute(
                runs.insert()
                .values(
                    name=name,
                    kind="training",
                    status="succeeded",
                    model_label=model_label,
                    config=cfg,
                    n_total=len(m_rows),
                    n_done=len(m_rows),
                    finished_at=func.now(),
                )
                .returning(runs.c.id)
            )
        ).scalar_one()
        items = [{"run_id": run_id, "step": k, "metrics": v} for k, v in sorted(m_rows.items())]
        for i in range(0, len(items), CHUNK):
            await conn.execute(training_metrics.insert(), items[i : i + CHUNK])
        for i in range(0, len(r_rows), CHUNK):
            await conn.execute(
                training_rollouts.insert(), [r | {"run_id": run_id} for r in r_rows[i : i + CHUNK]]
            )
    return TrainingImportReport(run_id=run_id, steps=len(m_rows), rollouts=len(r_rows))


@router.get("/training/{run_id}/metrics")
async def training_curves(run_id: uuid.UUID, engine: Engine) -> list[MetricPoint]:
    await get_run_or_404(engine, run_id)
    async with engine.connect() as conn:
        rows = (
            (
                await conn.execute(
                    select(training_metrics.c.step, training_metrics.c.metrics)
                    .where(training_metrics.c.run_id == run_id)
                    .order_by(training_metrics.c.step)
                )
            )
            .mappings()
            .all()
        )
    return [MetricPoint.model_validate(dict(r)) for r in rows]


@router.get("/training/{run_id}/rewards")
async def reward_distributions(
    run_id: uuid.UUID,
    engine: Engine,
    windows: Annotated[int, Query(ge=1, le=50)] = 8,
    bins: Annotated[int, Query(ge=2, le=100)] = 20,
    level: Annotated[Literal["sample", "group"], Query()] = "group",
) -> list[RewardHistogram]:
    """Reward histograms over equal step windows (how the reward distribution moves).

    ``level=group`` averages the logged rollouts of each (step, prompt) first: with binary
    rewards that is the prompt's success rate, whose spread is what drives GRPO advantages."""
    await get_run_or_404(engine, run_id)
    r = training_rollouts.c
    if level == "group":
        q = (
            select(r.step, func.avg(r.reward))
            .where(r.run_id == run_id)
            .group_by(r.step, r.sample_id)
            .order_by(r.step)
        )
    else:
        q = select(r.step, r.reward).where(r.run_id == run_id).order_by(r.step)
    async with engine.connect() as conn:
        rows = (await conn.execute(q)).all()
    if not rows:
        return []
    import numpy as np

    steps = np.array([row[0] for row in rows])
    rewards = np.array([float(row[1]) for row in rows], dtype=float)
    if level == "group":
        # Bins centered on 0, 1/(bins-1), ..., 1: with binary rewards and bins = G + 1 each bin
        # is "k of G rollouts succeeded".
        half = 0.5 / (bins - 1)
        edges = np.linspace(-half, 1 + half, bins + 1)
    else:
        lo, hi = float(rewards.min()), float(rewards.max())
        if hi <= lo:
            hi = lo + 1.0
        edges = np.linspace(lo, hi, bins + 1)
    bounds = np.linspace(steps.min(), steps.max() + 1, windows + 1)
    out = []
    for w in range(windows):
        m = (steps >= bounds[w]) & (steps < bounds[w + 1])
        if not m.any():
            continue
        counts, _ = np.histogram(rewards[m], bins=edges)
        out.append(
            RewardHistogram(
                step_start=int(bounds[w]),
                step_end=int(bounds[w + 1]) - 1,
                edges=[float(e) for e in edges],
                counts=[int(c) for c in counts],
                mean=float(rewards[m].mean()),
                n=int(m.sum()),
            )
        )
    return out


@router.get("/health")
async def health(engine: Engine) -> Health:
    try:
        async with engine.connect() as conn:
            counts: dict[str, int] = dict(
                (
                    await conn.execute(
                        select(runs.c.status, func.count())
                        .where(runs.c.status.in_(["queued", "running"]))
                        .group_by(runs.c.status)
                    )
                ).all()
            )
        ok = True
    except Exception:
        counts, ok = {}, False
    return Health(
        status="ok" if ok else "degraded",
        database=ok,
        queued_runs=counts.get("queued", 0),
        running_runs=counts.get("running", 0),
    )
