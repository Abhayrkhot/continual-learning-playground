"""Async engine and schema management."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from clpg.service.tables import metadata


def make_engine(url: str, pool_size: int = 10) -> AsyncEngine:
    return create_async_engine(
        url,
        pool_size=pool_size,
        max_overflow=pool_size,
        pool_pre_ping=True,
        json_serializer=_dumps,
    )


def _dumps(obj: object) -> str:
    import orjson

    return orjson.dumps(obj, option=orjson.OPT_NON_STR_KEYS).decode()


async def create_schema(engine: AsyncEngine) -> None:
    """Create tables if missing (dev, tests, and first boot of the compose stack)."""
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pgcrypto"))
        await conn.run_sync(metadata.create_all)


async def drop_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(metadata.drop_all)
