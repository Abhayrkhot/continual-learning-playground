from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from clpg.schemas.core import Message, Sample, Task, ToolSpec

DB_URL = os.environ.get("CLPG_TEST_DATABASE_URL")


def tool_sample(i: int, suite: str = "fc_unseen", n_calls: int = 1) -> Sample:
    spec = ToolSpec(
        name=f"get_item_{i % 7}",
        parameters={
            "type": "object",
            "properties": {"item_id": {"type": "integer"}, "q": {"type": "string"}},
            "required": ["item_id"],
        },
    )
    calls = [{spec.name: {"item_id": [i + k], "q": ["", "x"]}} for k in range(n_calls)]
    return Sample(
        id=f"{suite}-{i:04d}",
        suite=suite,
        task=Task.toolcall,
        messages=[Message(role="user", content=f"get item {i}")],
        tools=[spec],
        reference={"calls": calls, "order_sensitive": False},
        meta={"category": "parallel" if n_calls > 1 else "simple"},
    )


def math_sample(i: int) -> Sample:
    return Sample(
        id=f"gsm8k_test-{i:04d}",
        suite="gsm8k_test",
        task=Task.math,
        messages=[Message(role="user", content=f"what is {i} + 1?")],
        reference={"answer": str(i + 1)},
        meta={"category": "gsm8k"},
    )


def fixture_samples() -> list[Sample]:
    return (
        [tool_sample(i) for i in range(60)]
        + [tool_sample(i, n_calls=2) for i in range(60, 80)]
        + [math_sample(i) for i in range(40)]
    )


@pytest.fixture(scope="session")
async def engine() -> AsyncIterator[AsyncEngine]:
    if not DB_URL:
        pytest.skip("CLPG_TEST_DATABASE_URL not set")
    from clpg.service.db import drop_schema, make_engine, migrate

    eng = make_engine(DB_URL)
    try:
        async with eng.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as e:  # pragma: no cover
        pytest.skip(f"postgres not reachable: {e}")
    await drop_schema(eng)
    await migrate(eng)  # the tests run on the migrated schema, not create_all
    yield eng
    await eng.dispose()


@pytest.fixture
async def db(engine: AsyncEngine) -> AsyncEngine:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "TRUNCATE training_rollouts, training_metrics, traces, results, runs, samples CASCADE"
            )
        )
    return engine


@pytest.fixture(scope="session")
def scoring_pool() -> Any:
    import concurrent.futures

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    yield pool
    pool.shutdown()


@pytest.fixture
async def client(db: AsyncEngine) -> AsyncIterator[httpx.AsyncClient]:
    from clpg.config import Settings
    from clpg.service.app import create_app

    app = create_app(Settings(database_url=DB_URL or ""), engine=db)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
