"""Run queue on Postgres: claim with SKIP LOCKED, hold with a lease, recover lapsed leases.

A worker claims the oldest queued run, or a running run whose lease expired (its worker died).
While processing, it extends the lease every ``lease/3`` seconds; the extension is conditional on
still owning the lease, so a worker that was paused past its lease (GC, network partition)
learns it lost the run and stops instead of racing the new owner. Results are idempotent by
primary key, so even a brief overlap cannot duplicate rows.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

CLAIM_SQL = text(
    """
    UPDATE runs SET
        status = 'running',
        lease_owner = :owner,
        lease_expires_at = now() + make_interval(secs => :lease),
        attempts = attempts + 1,
        started_at = coalesce(started_at, now())
    WHERE id = (
        SELECT id FROM runs
        WHERE kind = 'eval'
          AND (status = 'queued'
               OR (status IN ('running', 'cancelling') AND lease_expires_at < now()))
        ORDER BY created_at
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    )
    RETURNING id, name, config, suites, attempts, status
    """
)

EXTEND_SQL = text(
    """
    UPDATE runs SET lease_expires_at = now() + make_interval(secs => :lease)
    WHERE id = :id AND lease_owner = :owner
    RETURNING status
    """
)

FINISH_SQL = text(
    """
    UPDATE runs SET status = :status, finished_at = now(), lease_owner = NULL,
        lease_expires_at = NULL, summary = coalesce(CAST(:summary AS jsonb), summary),
        error = :error
    WHERE id = :id AND lease_owner = :owner
    RETURNING id
    """
)


async def claim(engine: AsyncEngine, owner: str, lease_s: float) -> dict[str, Any] | None:
    async with engine.begin() as conn:
        row = (await conn.execute(CLAIM_SQL, {"owner": owner, "lease": lease_s})).mappings().first()
        return dict(row) if row else None


async def extend(engine: AsyncEngine, run_id: uuid.UUID, owner: str, lease_s: float) -> str | None:
    """Returns the run's status if we still hold the lease, else None."""
    async with engine.begin() as conn:
        row = (
            await conn.execute(EXTEND_SQL, {"id": run_id, "owner": owner, "lease": lease_s})
        ).first()
        return str(row[0]) if row else None


async def finish(
    engine: AsyncEngine,
    run_id: uuid.UUID,
    owner: str,
    status: str,
    summary_json: str | None = None,
    error: str | None = None,
) -> bool:
    async with engine.begin() as conn:
        row = (
            await conn.execute(
                FINISH_SQL,
                {
                    "id": run_id,
                    "owner": owner,
                    "status": status,
                    "summary": summary_json,
                    "error": error,
                },
            )
        ).first()
        return row is not None


RELEASE_SQL = text(
    """
    UPDATE runs SET lease_owner = NULL, lease_expires_at = now()
    WHERE id = :id AND lease_owner = :owner
    """
)


async def release(engine: AsyncEngine, run_id: uuid.UUID, owner: str) -> None:
    """Give a run back immediately (graceful shutdown): the next claim picks it up and resumes."""
    async with engine.begin() as conn:
        await conn.execute(RELEASE_SQL, {"id": run_id, "owner": owner})
