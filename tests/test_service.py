from __future__ import annotations

import asyncio
import contextlib
import gzip
import io
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from clpg.config import Settings
from clpg.data.build import reference_answer
from clpg.inference.client import (
    BackendError,
    CompletionsBackend,
    MockBackend,
    post_with_retries,
    tool_calls_to_text,
)
from clpg.service import queue
from clpg.service.tables import results, runs
from clpg.service.worker import Worker
from tests.conftest import DB_URL, fixture_samples, tool_sample

pytestmark = pytest.mark.pg


def settings(**kw: Any) -> Settings:
    base = {
        "database_url": DB_URL or "",
        "worker_lease_seconds": 2.0,
        "worker_poll_seconds": 0.05,
        "worker_write_batch": 16,
        "scoring_processes": 2,
    }
    return Settings(**(base | kw))


async def upload_fixture(client: httpx.AsyncClient) -> None:
    body = "\n".join(s.model_dump_json() for s in fixture_samples()).encode()
    r = await client.post("/api/samples", files={"file": ("s.jsonl", body)})
    assert r.status_code == 200, r.text
    assert r.json()["by_suite"] == {"fc_unseen": 80, "gsm8k_test": 40}


async def create_mock_run(client: httpx.AsyncClient, name: str, **backend: Any) -> str:
    r = await client.post(
        "/api/runs",
        json={
            "name": name,
            "suites": ["fc_unseen", "gsm8k_test"],
            "backend": {"kind": "mock", "latency_ms": 5, **backend},
            "concurrency": 32,
        },
    )
    assert r.status_code == 201, r.text
    return str(r.json()["id"])


def worker(db: AsyncEngine, pool: Any, **kw: Any) -> Worker:
    return Worker(db, settings(**kw), pool=pool)


async def test_mock_run_end_to_end(
    client: httpx.AsyncClient, db: AsyncEngine, scoring_pool: Any
) -> None:
    await upload_fixture(client)
    run_id = await create_mock_run(client, "mock-a", accuracy=0.7, salt="a")
    assert await worker(db, scoring_pool).run_once()
    run = (await client.get(f"/api/runs/{run_id}")).json()
    assert run["status"] == "succeeded"
    assert run["n_done"] == run["n_total"] == 120
    acc = run["summary"]["overall"]["accuracy"]
    assert 0.55 < acc < 0.85
    assert run["summary"]["service"]["backend_errors"] == 0
    page = (await client.get(f"/api/runs/{run_id}/results", params={"limit": 50})).json()
    assert len(page["items"]) == 50 and page["next_after"]
    rest = (
        await client.get(
            f"/api/runs/{run_id}/results", params={"after": page["next_after"], "limit": 500}
        )
    ).json()
    assert len(page["items"]) + len(rest["items"]) == 120
    wrong = [r for r in page["items"] + rest["items"] if r["correct"] is False]
    assert wrong and all(r["failure_kind"] for r in wrong)
    detail = (await client.get(f"/api/runs/{run_id}/results/{wrong[0]['sample_id']}")).json()
    assert detail["completion"] and detail["sample"]["id"] == wrong[0]["sample_id"]
    export = (await client.get(f"/api/runs/{run_id}/export")).text.strip().splitlines()
    assert len(export) == 120 and "completion" in json.loads(export[0])
    report = (await client.get(f"/api/runs/{run_id}/failures")).json()
    assert report["n_failed"] == len(wrong)
    assert sum(g["n"] for g in report["groups"]) == len(wrong)


async def test_resume_skips_finished_samples(
    client: httpx.AsyncClient, db: AsyncEngine, scoring_pool: Any
) -> None:
    await upload_fixture(client)
    run_id = await create_mock_run(client, "resume")
    # Pretend a previous worker finished 50 samples before dying.
    w = worker(db, scoring_pool)
    run = await queue.claim(db, "dead-worker", 0.01)
    assert run is not None
    ids = [s.id for s in fixture_samples()][:50]
    async with db.begin() as conn:
        await conn.execute(
            results.insert(),
            [
                {
                    "run_id": run["id"],
                    "sample_id": i,
                    "suite": "fc_unseen",
                    "correct": True,
                    "score": 1.0,
                }
                for i in ids
            ],
        )
        await conn.execute(update(runs).where(runs.c.id == run["id"]).values(n_done=50))
    await asyncio.sleep(0.05)  # lease expires
    calls_before = 0
    assert await w.run_once()
    async with db.connect() as conn:
        n = (await conn.execute(select(func.count()).where(results.c.run_id == run["id"]))).scalar()
        attempts = (
            await conn.execute(select(runs.c.attempts).where(runs.c.id == run["id"]))
        ).scalar()
    assert n == 120 and attempts == 2
    final = (await client.get(f"/api/runs/{run_id}")).json()
    assert final["status"] == "succeeded" and final["n_done"] == 120
    del calls_before


async def test_live_lease_is_not_stolen(client: httpx.AsyncClient, db: AsyncEngine) -> None:
    await upload_fixture(client)
    await create_mock_run(client, "lease")
    first = await queue.claim(db, "a", 30)
    assert first is not None
    assert await queue.claim(db, "b", 30) is None
    assert await queue.extend(db, first["id"], "b", 30) is None  # not the owner
    assert await queue.extend(db, first["id"], "a", 30) == "running"


async def test_cancel(client: httpx.AsyncClient, db: AsyncEngine, scoring_pool: Any) -> None:
    await upload_fixture(client)
    queued = await create_mock_run(client, "queued")
    r = (await client.post(f"/api/runs/{queued}/cancel")).json()
    assert r["status"] == "cancelled"
    slow = await create_mock_run(client, "slow", latency_ms=200)
    w = worker(db, scoring_pool, worker_lease_seconds=0.6)
    task = asyncio.create_task(w.run_once())
    await asyncio.sleep(0.3)
    assert (await client.post(f"/api/runs/{slow}/cancel")).json()["status"] == "cancelling"
    await asyncio.wait_for(task, 10)
    final = (await client.get(f"/api/runs/{slow}")).json()
    assert final["status"] == "cancelled"
    assert final["n_done"] < 120


async def test_backend_errors_fail_the_run(
    client: httpx.AsyncClient, db: AsyncEngine, scoring_pool: Any
) -> None:
    await upload_fixture(client)
    run_id = await create_mock_run(client, "flaky", error_rate=0.5)
    await worker(db, scoring_pool).run_once()
    run = (await client.get(f"/api/runs/{run_id}")).json()
    assert run["status"] == "failed" and run["n_errors"] > 20
    assert run["n_done"] == 120
    assert "backend" in run["error"]


async def test_graceful_shutdown_hands_run_back(
    client: httpx.AsyncClient, db: AsyncEngine, scoring_pool: Any
) -> None:
    await upload_fixture(client)
    run_id = await create_mock_run(client, "shutdown", latency_ms=100)
    w = worker(db, scoring_pool)
    task = asyncio.create_task(w.run_once())
    await asyncio.sleep(0.25)
    w.stopping.set()
    await asyncio.wait_for(task, 10)
    mid = (await client.get(f"/api/runs/{run_id}")).json()
    assert mid["status"] == "running" and 0 < mid["n_done"] < 120
    assert await worker(db, scoring_pool).run_once()  # claimable at once, resumes
    final = (await client.get(f"/api/runs/{run_id}")).json()
    assert final["status"] == "succeeded" and final["n_done"] == 120


async def test_compare(client: httpx.AsyncClient, db: AsyncEngine, scoring_pool: Any) -> None:
    await upload_fixture(client)
    a = await create_mock_run(client, "a", accuracy=0.5, salt="x")
    b = await create_mock_run(client, "b", accuracy=0.9, salt="x")
    w = worker(db, scoring_pool)
    assert await w.run_once() and await w.run_once()
    summ = (await client.get(f"/api/compare/{a}/{b}/summary")).json()
    o = summ["overall"]
    assert o["n"] == 120
    assert o["fixed"] + o["broken"] + o["both_correct"] + o["both_wrong"] == 120
    assert o["acc_b"] > o["acc_a"] and o["delta"] == pytest.approx(o["acc_b"] - o["acc_a"])
    assert o["broken"] == 0  # same salt: b's correct set is a superset of a's
    rows = (await client.get(f"/api/compare/{a}/{b}/rows", params={"filter": "fixed"})).json()
    assert len(rows) == o["fixed"] and all(r["b_correct"] and not r["a_correct"] for r in rows)


async def test_trace_upload_and_replay(
    client: httpx.AsyncClient, db: AsyncEngine, scoring_pool: Any
) -> None:
    await upload_fixture(client)
    s0, s1, s2 = tool_sample(0), tool_sample(1), tool_sample(2)
    good = tool_calls_to_text(
        {
            "tool_calls": [
                {"function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in reference_answer(s0)
            ]
        }
    )
    lines = [
        {
            "sample_id": s0.id,
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": good}],
        },
        {
            "sample_id": s1.id,
            "request": {"messages": [{"role": "user", "content": "q"}]},
            "response": {
                "model": "m",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"function": {"name": "nope", "arguments": "{}"}}],
                        },
                    }
                ],
            },
        },
        {"id": s2.id, "completion": "no tool needed"},
        {"sample_id": "missing", "messages": [{"role": "assistant", "content": "x"}]},
        {"sample_id": s0.id, "messages": [{"role": "assistant", "content": "dup"}]},
        {"messages": [{"role": "robot", "content": "x"}], "sample_id": s1.id},
    ]
    raw = "\n".join(json.dumps(x) for x in lines).encode() + b"\nnot json\n"
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as g:
        g.write(raw)
    r = await client.post(
        "/api/traces",
        files={"file": ("t.jsonl.gz", buf.getvalue())},
        data={"name": "uploaded", "model_label": "agent-x"},
    )
    rep = r.json()
    assert rep["accepted"] == 3 and rep["rejected"] == 4
    assert rep["formats"] == {"native": 1, "openai_log": 1, "offline_record": 1}
    assert {e["line"] for e in rep["errors"]} == {4, 5, 6, 7}
    await worker(db, scoring_pool).run_once()
    run = (await client.get(f"/api/runs/{rep['run_id']}")).json()
    assert run["status"] == "succeeded" and run["n_done"] == 3
    rows = {
        x["sample_id"]: x
        for x in (await client.get(f"/api/runs/{rep['run_id']}/results")).json()["items"]
    }
    assert rows[s0.id]["correct"] is True
    assert rows[s1.id]["failure_kind"] == "hallucinated_function"
    assert rows[s2.id]["failure_kind"] == "no_call"
    detail = (await client.get(f"/api/runs/{rep['run_id']}/results/{s1.id}")).json()
    assert detail["trace"]["messages"][-1]["role"] == "assistant"


async def test_training_import(client: httpx.AsyncClient) -> None:
    metrics = "\n".join(
        json.dumps({"step": i, "reward": i / 10, "kl": 0.01 * i}) for i in range(10)
    )
    rollouts = "\n".join(
        json.dumps({"step": i, "reward": float(i % 2), "sample_id": f"s{i}"}) for i in range(100)
    )
    r = await client.post(
        "/api/training/import",
        data={"name": "grpo-test", "config": json.dumps({"lr": 1e-5})},
        files={
            "metrics": ("m.jsonl", metrics.encode()),
            "rollouts": ("r.jsonl", rollouts.encode()),
        },
    )
    rep = r.json()
    assert rep["steps"] == 10 and rep["rollouts"] == 100
    curve = (await client.get(f"/api/training/{rep['run_id']}/metrics")).json()
    assert [p["step"] for p in curve] == list(range(10)) and curve[3]["metrics"][
        "kl"
    ] == pytest.approx(0.03)
    hist = (
        await client.get(f"/api/training/{rep['run_id']}/rewards", params={"windows": 4})
    ).json()
    assert sum(h["n"] for h in hist) == 100 and len(hist) == 4


async def test_events_stream_ends(
    client: httpx.AsyncClient, db: AsyncEngine, scoring_pool: Any
) -> None:
    await upload_fixture(client)
    run_id = await create_mock_run(client, "events")
    task = asyncio.create_task(worker(db, scoring_pool).run_once())
    events = []
    async with client.stream("GET", f"/api/runs/{run_id}/events") as resp:
        async for line in resp.aiter_lines():
            if line.startswith("event:"):
                events.append(line.split(":", 1)[1].strip())
    await task
    assert events[-1] == "done" and "progress" in events


async def test_validation_errors(client: httpx.AsyncClient) -> None:
    r = await client.post(
        "/api/runs", json={"name": "x", "suites": ["nope"], "backend": {"kind": "mock"}}
    )
    assert r.status_code == 422
    r = await client.post(
        "/api/runs", json={"name": "x", "suites": ["a"], "backend": {"kind": "completions"}}
    )
    assert r.status_code == 422
    assert (await client.get("/api/health")).json()["database"] is True


# --- backends (no database) -------------------------------------------------------------------


@contextlib.asynccontextmanager
async def http_server(handler: Any) -> AsyncIterator[str]:
    """A real local HTTP server (aiohttp's test server) that routes every POST to `handler`."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    app = web.Application()
    app.router.add_post("/{tail:.*}", handler)
    srv = TestServer(app)
    await srv.start_server()
    try:
        yield str(srv.make_url("")).rstrip("/")
    finally:
        await srv.close()


async def test_post_with_retries() -> None:
    import aiohttp
    from aiohttp import web

    calls = {"n": 0}

    async def flaky(req: web.Request) -> web.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return web.Response(status=503, headers={"Retry-After": "0"})
        return web.json_response({"ok": True})

    async def bad(req: web.Request) -> web.Response:
        return web.Response(status=400, text="nope")

    async with aiohttp.ClientSession() as c:
        async with http_server(flaky) as url:
            assert await post_with_retries(c, f"{url}/v1", {}, max_retries=4) == {"ok": True}
            assert calls["n"] == 3
        async with http_server(bad) as url:
            with pytest.raises(BackendError, match="HTTP 400"):
                await post_with_retries(c, f"{url}/v1", {}, max_retries=4)
        # nothing listening: connection errors are retried, then surface as BackendError
        with pytest.raises(BackendError):
            await post_with_retries(c, "http://127.0.0.1:9/v1", {}, 2, base_delay=0.001)


async def test_completions_backend_sends_rendered_prompt() -> None:
    from aiohttp import web

    seen: dict[str, Any] = {}

    async def handler(req: web.Request) -> web.Response:
        seen.update(await req.json())
        return web.json_response(
            {
                "choices": [{"text": "hi", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            }
        )

    class Tok:
        def apply_chat_template(self, conversation: Any, **kw: Any) -> str:
            return "PROMPT:" + conversation[-1]["content"] + f":{len(kw['tools'] or [])}"

    async with http_server(handler) as url:
        be = CompletionsBackend({"base_url": url, "model": "m"}, 5, 1, 4)
        be._tok = Tok()
        gen = await be.generate(tool_sample(3), 64)
        await be.aclose()
    assert seen["prompt"] == "PROMPT:get item 3:1" and seen["max_tokens"] == 64
    assert gen.text == "hi" and gen.completion_tokens == 1


async def test_backend_client_scales_with_concurrency() -> None:
    """256 requests in flight against a server that takes 200 ms each should finish in about
    one latency. httpx's pool needed about 4 s here (62 req/s past 64 in flight)."""
    from aiohttp import web

    async def slow(req: web.Request) -> web.Response:
        await req.read()
        await asyncio.sleep(0.2)
        return web.json_response({"choices": [{"text": "x", "finish_reason": "stop"}]})

    class Tok:
        def apply_chat_template(self, conversation: Any, **kw: Any) -> str:
            return "p" * 4000

    async with http_server(slow) as url:
        be = CompletionsBackend({"base_url": url, "model": "m"}, 30, 0, 256)
        be._tok = Tok()
        t0 = time.perf_counter()
        await asyncio.gather(*(be.generate(tool_sample(i), 8) for i in range(256)))
        elapsed = time.perf_counter() - t0
        await be.aclose()
    assert elapsed < 1.5, f"256 concurrent requests took {elapsed:.2f}s"


async def test_mock_backend_is_deterministic() -> None:
    s = tool_sample(5)
    a = await MockBackend({"accuracy": 0.5, "latency_ms": 0, "salt": "q"}).generate(s, 10)
    b = await MockBackend({"accuracy": 0.5, "latency_ms": 0, "salt": "q"}).generate(s, 10)
    assert a.text == b.text


async def test_sample_limit_is_mixed_and_stable(
    client: httpx.AsyncClient, db: AsyncEngine, scoring_pool: Any
) -> None:
    await upload_fixture(client)
    ids = []
    for name in ("lim-a", "lim-b"):
        r = await client.post(
            "/api/runs",
            json={
                "name": name,
                "suites": ["fc_unseen", "gsm8k_test"],
                "sample_limit": 30,
                "backend": {"kind": "mock", "latency_ms": 1},
            },
        )
        assert r.json()["n_total"] == 30
        await worker(db, scoring_pool).run_once()
        rows = (await client.get(f"/api/runs/{r.json()['id']}/results")).json()["items"]
        ids.append({x["sample_id"] for x in rows})
        assert {x["suite"] for x in rows} == {"fc_unseen", "gsm8k_test"}
    assert ids[0] == ids[1] and len(ids[0]) == 30


async def test_migrations_match_models(engine: AsyncEngine) -> None:
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from clpg.service.tables import metadata

    async with engine.connect() as conn:
        diff = await conn.run_sync(
            lambda c: compare_metadata(
                MigrationContext.configure(c, opts={"compare_type": True}), metadata
            )
        )
    assert diff == []


async def test_sample_payload_keeps_key_order(client: httpx.AsyncClient, db: AsyncEngine) -> None:
    """jsonb would sort these keys ({"a", "limit", "query"}) and change the rendered prompt."""
    from clpg.schemas.core import Message, Sample, Task, ToolSpec
    from clpg.service.worker import Worker

    props = {"query": {"type": "string"}, "a": {"type": "integer"}, "limit": {"type": "integer"}}
    s = Sample(
        id="order-1",
        suite="fc_unseen",
        task=Task.toolcall,
        messages=[Message(role="user", content="q")],
        tools=[
            ToolSpec(
                name="f", parameters={"type": "object", "properties": props, "required": ["query"]}
            )
        ],
        reference={"calls": [], "order_sensitive": False},
    )
    await client.post("/api/samples", files={"file": ("s.jsonl", s.model_dump_json().encode())})
    loaded = await Worker(db, settings())._pending(  # type: ignore[arg-type]
        __import__("uuid").uuid4(), {}, ["fc_unseen"]
    )
    assert list(loaded[0].tools[0].parameters["properties"]) == ["query", "a", "limit"]  # type: ignore[index]
    assert loaded[0].model_dump_json() == s.model_dump_json()
