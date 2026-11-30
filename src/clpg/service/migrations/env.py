"""Alembic environment: async engine, one migration run at a time (Postgres advisory lock), so
the API and workers can all run `upgrade head` at startup without racing."""

from __future__ import annotations

import asyncio

from alembic import context
from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from clpg.service.tables import metadata

LOCK_ID = 0x434C5047  # "CLPG"


def run_sync(conn: Connection) -> None:
    conn.execute(text("SELECT pg_advisory_lock(:id)"), {"id": LOCK_ID})
    try:
        context.configure(connection=conn, target_metadata=metadata, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()
    finally:
        conn.execute(text("SELECT pg_advisory_unlock(:id)"), {"id": LOCK_ID})


async def main() -> None:
    engine = create_async_engine(context.config.get_main_option("sqlalchemy.url") or "")
    async with engine.connect() as conn:
        await conn.run_sync(run_sync)
        await conn.commit()
    await engine.dispose()


asyncio.run(main())
