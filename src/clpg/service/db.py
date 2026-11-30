"""Async engine and schema management (Alembic migrations, run at API and worker startup)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

MIGRATIONS = Path(__file__).parent / "migrations"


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


def _alembic_config(url: str) -> object:
    from alembic.config import Config

    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


def _upgrade(url: str, revision: str) -> None:
    from alembic import command

    command.upgrade(_alembic_config(url), revision)  # type: ignore[arg-type]


async def migrate(engine: AsyncEngine, revision: str = "head") -> None:
    """Upgrade the schema. Alembic's env.py starts its own event loop, so it runs in a thread;
    concurrent callers (API + workers starting together) are serialized by an advisory lock."""
    url = engine.url.render_as_string(hide_password=False)
    await asyncio.to_thread(_upgrade, url, revision)


# Kept for callers that only need the tables (equivalent to migrating to head).
create_schema = migrate


async def drop_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        for t in [
            "training_rollouts",
            "training_metrics",
            "traces",
            "results",
            "runs",
            "samples",
            "alembic_version",
        ]:
            await conn.execute(text(f"DROP TABLE IF EXISTS {t} CASCADE"))
