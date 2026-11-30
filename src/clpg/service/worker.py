"""Eval worker: claims runs from Postgres and executes them with bounded async concurrency.

Per run:

1. Load the run's samples that have no result row yet (so a resumed run skips finished work).
2. Fan out to the backend under a semaphore (``concurrency`` in flight). Each generation is
   scored in a process pool (scoring is CPU bound; math-verify can be slow) with a timeout.
3. A single writer task batches result rows into ``INSERT ... ON CONFLICT DO NOTHING`` and bumps
   the run's progress counters in the same transaction.
4. A heartbeat task extends the lease; it notices cancellation requests and lost leases.
5. At the end the summary is computed from the stored rows (the source of truth), not from
   in-memory state.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import logging
import multiprocessing
import os
import socket
import time
import uuid
from typing import Any

import orjson
from prometheus_client import Counter, Gauge, Histogram
from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from clpg.analysis.summary import summarize
from clpg.config import Settings
from clpg.inference.client import Backend, Generation, ReplayBackend, build_backend
from clpg.schemas.core import Sample, Task
from clpg.service import queue
from clpg.service.tables import results, runs, samples, traces

log = logging.getLogger("clpg.worker")

RESULTS = Counter("clpg_worker_results_total", "Result rows written", ["outcome"])
BACKEND_LATENCY = Histogram(
    "clpg_backend_latency_seconds",
    "Backend generation latency",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
)
SCORE_LATENCY = Histogram(
    "clpg_score_latency_seconds", "Scoring latency", buckets=(0.0005, 0.001, 0.005, 0.02, 0.1, 1, 5)
)
INFLIGHT = Gauge("clpg_worker_inflight", "Samples in flight")
RUNS = Counter("clpg_worker_runs_total", "Runs finished", ["status"])


def _score(sample_json: bytes, text_: str, finish_reason: str | None) -> dict[str, Any]:
    """Runs in a scoring process."""
    from clpg.scoring.registry import is_canonical_format, score_sample

    sample = Sample.model_validate_json(sample_json)
    res = score_sample(sample, text_, finish_reason)
    return {
        "correct": res.correct,
        "score": res.score,
        "failure": res.failure.model_dump(mode="json", exclude_none=True) if res.failure else None,
        "canonical": is_canonical_format(sample, text_),
    }


def make_pool(n: int) -> concurrent.futures.ProcessPoolExecutor:
    # forkserver: never fork the event loop's threads into scorers.
    ctx = multiprocessing.get_context("forkserver")
    return concurrent.futures.ProcessPoolExecutor(max_workers=n, mp_context=ctx)


class Worker:
    def __init__(
        self,
        engine: AsyncEngine,
        settings: Settings,
        owner: str | None = None,
        pool: concurrent.futures.Executor | None = None,
    ) -> None:
        self.engine = engine
        self.s = settings
        self.owner = owner or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"
        self._own_pool = pool is None
        self.pool: concurrent.futures.Executor = pool or make_pool(settings.scoring_processes)
        self.stopping = asyncio.Event()  # set on SIGTERM: hand the current run back and exit

    async def close(self) -> None:
        if self._own_pool:
            self.pool.shutdown(wait=False, cancel_futures=True)

    async def run_forever(self, stop: asyncio.Event) -> None:
        log.info("worker %s started", self.owner)
        self.stopping = stop
        while not stop.is_set():
            try:
                run = await queue.claim(self.engine, self.owner, self.s.worker_lease_seconds)
            except Exception:
                log.exception("claim failed")
                run = None
            if run is None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), self.s.worker_poll_seconds)
                continue
            try:
                await self.process(run)
            except Exception as e:
                log.exception("run %s crashed", run["id"])
                await queue.finish(self.engine, run["id"], self.owner, "failed", error=repr(e))
                RUNS.labels("failed").inc()

    async def run_once(self) -> bool:
        """Claim and process one run if available (tests, CLI)."""
        run = await queue.claim(self.engine, self.owner, self.s.worker_lease_seconds)
        if run is None:
            return False
        await self.process(run)
        return True

    # ------------------------------------------------------------------------------------------

    async def _pending(
        self, run_id: uuid.UUID, cfg: dict[str, Any], suites: list[str]
    ) -> list[Sample]:
        done = select(results.c.sample_id).where(results.c.run_id == run_id)
        q = select(samples.c.payload).where(samples.c.suite.in_(suites), samples.c.id.not_in(done))
        if cfg.get("backend", {}).get("kind") == "replay":
            q = q.where(
                samples.c.id.in_(select(traces.c.sample_id).where(traces.c.run_id == run_id))
            )
        limit = cfg.get("sample_limit")
        if limit:
            # A deterministic mixed subset across suites (hash order), the same for every run
            # with the same limit, so limited runs stay comparable sample by sample.
            # On resume the finished rows are all inside that subset, so the rest of it is the
            # next (limit - done) pending rows in the same order.
            remaining = max(0, int(limit) - await self._done_count(run_id))
            q = q.order_by(func.md5(samples.c.id)).limit(remaining)
        else:
            q = q.order_by(samples.c.id)
        async with self.engine.connect() as conn:
            rows = (await conn.execute(q)).scalars().all()
        return [Sample.model_validate(r) for r in rows]

    async def _done_count(self, run_id: uuid.UUID) -> int:
        async with self.engine.connect() as conn:
            return int(
                (
                    await conn.execute(select(func.count()).where(results.c.run_id == run_id))
                ).scalar_one()
            )

    async def _backend(self, run_id: uuid.UUID, cfg: dict[str, Any], concurrency: int) -> Backend:
        bcfg = cfg.get("backend", {})
        if bcfg.get("kind") == "replay":
            async with self.engine.connect() as conn:
                rows = (
                    await conn.execute(
                        select(traces.c.sample_id, traces.c.meta).where(traces.c.run_id == run_id)
                    )
                ).all()
            return ReplayBackend(
                {sid: (m.get("completion") or "", m.get("finish_reason")) for sid, m in rows}
            )
        return build_backend(
            bcfg, self.s.backend_timeout_seconds, self.s.backend_max_retries, concurrency
        )

    async def process(self, run: dict[str, Any]) -> None:
        run_id: uuid.UUID = run["id"]
        cfg: dict[str, Any] = run["config"] or {}
        suites: list[str] = run["suites"] or []
        decoding = cfg.get("decoding", {})
        max_tool = int(decoding.get("max_tokens_tool", 768))
        max_math = int(decoding.get("max_tokens_math", 1024))
        concurrency = max(
            1,
            min(int(cfg.get("concurrency", self.s.worker_concurrency)), self.s.worker_concurrency),
        )
        pending = await self._pending(run_id, cfg, suites)
        log.info("run %s: %d pending samples (attempt %d)", run_id, len(pending), run["attempts"])

        backend = await self._backend(run_id, cfg, concurrency)
        state = {"cancel": run["status"] == "cancelling", "lost": False}
        out_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        writer = asyncio.create_task(self._writer(run_id, out_q))
        heart = asyncio.create_task(self._heartbeat(run_id, state))
        sem = asyncio.Semaphore(concurrency)
        loop = asyncio.get_running_loop()

        async def one(sample: Sample) -> None:
            try:
                INFLIGHT.inc()
                max_tokens = max_math if sample.task is Task.math else max_tool
                t0 = time.perf_counter()
                gen: Generation | None = None
                err: str | None = None
                try:
                    gen = await backend.generate(sample, max_tokens)
                    BACKEND_LATENCY.observe(time.perf_counter() - t0)
                except Exception as e:  # after the backend's own retries
                    err = f"{type(e).__name__}: {e}"[:500]
                row: dict[str, Any] = {
                    "run_id": run_id,
                    "sample_id": sample.id,
                    "suite": sample.suite,
                    "category": sample.meta.get("category") or sample.meta.get("kind"),
                    "error": err,
                }
                if gen is not None:
                    t1 = time.perf_counter()
                    try:
                        scored = await asyncio.wait_for(
                            loop.run_in_executor(
                                self.pool,
                                _score,
                                sample.model_dump_json().encode(),
                                gen.text,
                                gen.finish_reason,
                            ),
                            self.s.scoring_timeout_seconds,
                        )
                    except TimeoutError:
                        scored = {
                            "correct": False,
                            "score": 0.0,
                            "canonical": False,
                            "failure": {"kind": "scorer_error", "detail": "timeout"},
                        }
                    SCORE_LATENCY.observe(time.perf_counter() - t1)
                    row.update(
                        completion=gen.text,
                        finish_reason=gen.finish_reason,
                        correct=scored["correct"],
                        score=scored["score"],
                        failure=scored["failure"],
                        failure_kind=scored["failure"]["kind"] if scored["failure"] else None,
                        canonical=scored["canonical"],
                        latency_ms=gen.latency_ms,
                        prompt_tokens=gen.prompt_tokens,
                        completion_tokens=gen.completion_tokens,
                    )
                await out_q.put(row)
            finally:
                INFLIGHT.dec()
                sem.release()

        tasks: set[asyncio.Task[None]] = set()
        try:
            for sample in pending:
                await sem.acquire()
                if state["cancel"] or state["lost"] or self.stopping.is_set():
                    sem.release()
                    break
                t = asyncio.create_task(one(sample))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
            while tasks:
                if state["cancel"] or state["lost"] or self.stopping.is_set():
                    for t in list(tasks):
                        t.cancel()
                await asyncio.wait(set(tasks), timeout=0.5)
        finally:
            await out_q.put(None)
            await writer
            heart.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heart
            await backend.aclose()

        if state["lost"]:
            log.warning("run %s: lease lost, leaving it to the new owner", run_id)
            return
        if self.stopping.is_set() and not state["cancel"]:
            await queue.release(self.engine, run_id, self.owner)
            log.info("run %s: released on shutdown", run_id)
            return
        if state["cancel"]:
            await queue.finish(self.engine, run_id, self.owner, "cancelled")
            RUNS.labels("cancelled").inc()
            return
        summary, n_errors, n_rows = await self._summary(run_id)
        status, error = "succeeded", None
        max_err = float(cfg.get("max_error_rate", 0.05))
        if n_rows and n_errors / n_rows > max_err:
            status, error = "failed", f"{n_errors}/{n_rows} samples failed at the backend"
        await queue.finish(
            self.engine, run_id, self.owner, status, orjson.dumps(summary).decode(), error
        )
        RUNS.labels(status).inc()

    async def _writer(self, run_id: uuid.UUID, q: asyncio.Queue[dict[str, Any] | None]) -> None:
        batch: list[dict[str, Any]] = []
        done = False
        while not done:
            try:
                item = await asyncio.wait_for(q.get(), 0.25)
                if item is None:
                    done = True
                else:
                    batch.append(item)
                    while len(batch) < self.s.worker_write_batch and not q.empty():
                        nxt = q.get_nowait()
                        if nxt is None:
                            done = True
                            break
                        batch.append(nxt)
            except TimeoutError:
                pass
            if batch and (done or len(batch) >= self.s.worker_write_batch or q.empty()):
                await self._flush(run_id, batch)
                batch = []

    async def _flush(self, run_id: uuid.UUID, batch: list[dict[str, Any]]) -> None:
        cols = [c.name for c in results.columns if c.name != "created_at"]
        rows = [{c: r.get(c) for c in cols} for r in batch]
        stmt = insert(results).values(rows).on_conflict_do_nothing().returning(results.c.error)
        for attempt in range(5):
            try:
                async with self.engine.begin() as conn:
                    inserted = (await conn.execute(stmt)).scalars().all()
                    n_err = sum(1 for e in inserted if e)
                    await conn.execute(
                        runs.update()
                        .where(runs.c.id == run_id)
                        .values(
                            n_done=runs.c.n_done + len(inserted), n_errors=runs.c.n_errors + n_err
                        )
                    )
                RESULTS.labels("error").inc(n_err)
                RESULTS.labels("ok").inc(len(inserted) - n_err)
                return
            except Exception:
                if attempt == 4:
                    raise
                log.exception("flush failed, retrying")
                await asyncio.sleep(0.5 * 2**attempt)

    async def _heartbeat(self, run_id: uuid.UUID, state: dict[str, bool]) -> None:
        interval = self.s.worker_lease_seconds / 3
        while True:
            await asyncio.sleep(interval)
            try:
                status = await queue.extend(
                    self.engine, run_id, self.owner, self.s.worker_lease_seconds
                )
            except Exception:
                log.exception("heartbeat failed")
                continue
            if status is None:
                state["lost"] = True
                return
            if status == "cancelling":
                state["cancel"] = True

    async def _summary(self, run_id: uuid.UUID) -> tuple[dict[str, Any], int, int]:
        async with self.engine.connect() as conn:
            rows = (
                (
                    await conn.execute(
                        select(
                            results.c.sample_id,
                            results.c.suite,
                            results.c.category,
                            results.c.correct,
                            results.c.failure,
                            results.c.finish_reason,
                            results.c.completion_tokens,
                            results.c.canonical,
                            results.c.error,
                            results.c.latency_ms,
                        ).where(results.c.run_id == run_id)
                    )
                )
                .mappings()
                .all()
            )
            timing = (
                await conn.execute(
                    text(
                        "SELECT EXTRACT(EPOCH FROM (max(results.created_at) - min(r.started_at))) "
                        "FROM results JOIN runs r ON r.id = results.run_id WHERE results.run_id = :id"
                    ),
                    {"id": run_id},
                )
            ).scalar()
        scored = [
            {
                "id": r["sample_id"],
                **{
                    k: r[k]
                    for k in (
                        "suite",
                        "category",
                        "correct",
                        "failure",
                        "finish_reason",
                        "completion_tokens",
                        "canonical",
                    )
                },
            }
            for r in rows
            if r["error"] is None
        ]
        summary = summarize(scored)
        lat = sorted(r["latency_ms"] for r in rows if r["latency_ms"] is not None)
        summary["service"] = {
            "rows": len(rows),
            "backend_errors": len(rows) - len(scored),
            "wall_seconds": float(timing) if timing is not None else None,
            "latency_ms_p50": lat[len(lat) // 2] if lat else None,
            "latency_ms_p95": lat[int(len(lat) * 0.95)] if lat else None,
        }
        return summary, len(rows) - len(scored), len(rows)
