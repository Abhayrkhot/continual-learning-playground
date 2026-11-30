"""Inference backends the eval worker can drive. All are async and safe to call concurrently.

* ``completions``: OpenAI-compatible ``/v1/completions`` with prompts rendered by
  `clpg.prompts.render`, the same bytes the trainer saw. Default for our own models (vLLM).
* ``chat``: OpenAI-compatible ``/v1/chat/completions`` for models we cannot template locally;
  returned ``tool_calls`` are re-serialized into the tagged format so one parser scores both.
* ``replay``: completions that already exist (uploaded traces, offline runs): scoring only.
* ``mock``: no network; deterministic answers and configurable latency / error injection, for
  tests and for measuring the service's own overhead.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

import aiohttp
import orjson

from clpg.prompts import chat_messages, render, tool_schemas
from clpg.schemas.core import JSON, Sample


@dataclass
class Generation:
    text: str
    finish_reason: str | None
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class BackendError(RuntimeError):
    pass


class Backend(Protocol):
    async def generate(self, sample: Sample, max_tokens: int) -> Generation: ...

    async def aclose(self) -> None: ...


RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


async def post_with_retries(
    session: aiohttp.ClientSession,
    url: str,
    payload: JSON,
    max_retries: int,
    base_delay: float = 0.25,
    max_delay: float = 8.0,
) -> JSON:
    """POST with exponential backoff and full jitter; honors Retry-After on 429/503."""
    body = orjson.dumps(payload)
    headers = {"Content-Type": "application/json"}
    attempt = 0
    while True:
        try:
            async with session.post(url, data=body, headers=headers) as resp:
                if resp.status < 400:
                    data: JSON = orjson.loads(await resp.read())
                    return data
                text = await resp.text()
                if resp.status not in RETRY_STATUS or attempt >= max_retries:
                    raise BackendError(f"HTTP {resp.status}: {text[:300]}")
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else None
        except (aiohttp.ClientError, TimeoutError) as e:
            if attempt >= max_retries:
                raise BackendError(f"{type(e).__name__}: {e}") from e
            delay = None
        if delay is None:
            delay = random.uniform(0, min(max_delay, base_delay * 2**attempt))
        attempt += 1
        await asyncio.sleep(delay)


class _HTTPBackend:
    """Shared HTTP plumbing. The client is aiohttp, not httpx: httpx's async connection pool
    stops scaling past about 64 concurrent requests (62 req/s at 128 to 512 in flight against a
    server with a fixed 250 ms latency, where aiohttp reaches 496 to 1,804 req/s), which capped
    the service at a fraction of what vLLM could serve. See docs/RESULTS_LOG.md, bench v3."""

    def __init__(self, cfg: JSON, timeout_s: float, max_retries: int, concurrency: int) -> None:
        self.base_url = str(cfg["base_url"]).rstrip("/")
        self.model = str(cfg["model"])
        self.temperature = float(cfg.get("temperature", 0.0))
        self.seed = cfg.get("seed", 0)
        self.max_retries = max_retries
        key = cfg.get("api_key") or (
            os.environ.get(cfg["api_key_env"]) if cfg.get("api_key_env") else None
        )
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.timeout = aiohttp.ClientTimeout(total=timeout_s, connect=10.0)
        self.concurrency = concurrency
        self._session: aiohttp.ClientSession | None = None

    @property
    def session(self) -> aiohttp.ClientSession:
        """Created on first use, inside the running event loop."""
        if self._session is None:
            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=self.concurrency),
                timeout=self.timeout,
                headers=self.headers,
            )
        return self._session

    async def aclose(self) -> None:
        if self._session is not None:
            await self._session.close()


_TOKENIZERS: dict[str, Any] = {}
_TOKENIZER_LOCK = threading.Lock()


def load_tokenizer(tokenizer_id: str) -> Any:
    """One tokenizer per id per process: loading it per run cost a Hub round trip each time."""
    with _TOKENIZER_LOCK:
        tok = _TOKENIZERS.get(tokenizer_id)
        if tok is None:
            from transformers import AutoTokenizer

            tok = _TOKENIZERS[tokenizer_id] = AutoTokenizer.from_pretrained(tokenizer_id)
        return tok


class CompletionsBackend(_HTTPBackend):
    def __init__(self, cfg: JSON, timeout_s: float, max_retries: int, concurrency: int) -> None:
        super().__init__(cfg, timeout_s, max_retries, concurrency)
        self.tokenizer_id = str(cfg.get("tokenizer") or cfg["model"])
        self.template_kwargs: JSON = dict(cfg.get("chat_template_kwargs") or {})
        self._tok: Any = None
        self._tok_lock = asyncio.Lock()

    async def _tokenizer(self) -> Any:
        async with self._tok_lock:
            if self._tok is None:
                self._tok = await asyncio.to_thread(load_tokenizer, self.tokenizer_id)
        return self._tok

    async def generate(self, sample: Sample, max_tokens: int) -> Generation:
        prompt = render(sample, await self._tokenizer(), self.template_kwargs)
        t0 = time.perf_counter()
        data = await post_with_retries(
            self.session,
            f"{self.base_url}/v1/completions",
            {
                "model": self.model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": self.temperature,
                "seed": self.seed,
            },
            self.max_retries,
        )
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        return Generation(
            text=choice.get("text") or "",
            finish_reason=choice.get("finish_reason"),
            latency_ms=(time.perf_counter() - t0) * 1000,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )


def tool_calls_to_text(message: JSON) -> str:
    parts = [message.get("content") or ""]
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", tc)
        args = fn.get("arguments", {})
        if isinstance(args, str):
            with contextlib.suppress(json.JSONDecodeError):
                args = json.loads(args) if args.strip() else {}
        body = json.dumps({"name": fn.get("name"), "arguments": args})
        parts.append(f"<tool_call>\n{body}\n</tool_call>")
    return "\n".join(p for p in parts if p)


class ChatBackend(_HTTPBackend):
    async def generate(self, sample: Sample, max_tokens: int) -> Generation:
        payload: JSON = {
            "model": self.model,
            "messages": chat_messages(sample),
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }
        tools = tool_schemas(sample)
        if tools:
            payload["tools"] = tools
        t0 = time.perf_counter()
        data = await post_with_retries(
            self.session, f"{self.base_url}/v1/chat/completions", payload, self.max_retries
        )
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        return Generation(
            text=tool_calls_to_text(choice.get("message") or {}),
            finish_reason=choice.get("finish_reason"),
            latency_ms=(time.perf_counter() - t0) * 1000,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )


class ReplayBackend:
    """Completions are supplied up front (sample_id -> (text, finish_reason))."""

    def __init__(self, completions: dict[str, tuple[str, str | None]]) -> None:
        self.completions = completions

    async def generate(self, sample: Sample, max_tokens: int) -> Generation:
        text, finish = self.completions.get(sample.id, ("", None))
        return Generation(text=text, finish_reason=finish, latency_ms=0.0)

    async def aclose(self) -> None:
        return None


def _unit(seed: str) -> float:
    return int(hashlib.sha1(seed.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


class MockBackend:
    """Answers correctly with probability `accuracy` (decided per sample id, so reruns agree),
    sleeps `latency_ms` (+/- `jitter`), and fails transiently with probability `error_rate`."""

    def __init__(self, cfg: JSON) -> None:
        self.accuracy = float(cfg.get("accuracy", 0.7))
        self.latency_ms = float(cfg.get("latency_ms", 50.0))
        self.jitter = float(cfg.get("jitter", 0.2))
        self.error_rate = float(cfg.get("error_rate", 0.0))
        self.salt = str(cfg.get("salt", ""))
        self.calls = 0

    async def generate(self, sample: Sample, max_tokens: int) -> Generation:
        from clpg.data.build import reference_answer

        self.calls += 1
        rng = random.Random(f"{self.salt}:{sample.id}:{self.calls}")
        delay = self.latency_ms * (1 + self.jitter * (2 * rng.random() - 1)) / 1000
        await asyncio.sleep(max(0.0, delay))
        if rng.random() < self.error_rate:
            raise BackendError("mock transient error")
        good = _unit(f"{self.salt}:{sample.id}") < self.accuracy
        if sample.task.value == "math":
            ans = sample.reference["answer"] if good else "-1"
            text = f"Let me think. \\boxed{{{ans}}}"
        elif not sample.reference.get("calls"):
            text = (
                "I can't help with that using these tools."
                if good
                else ('<tool_call>\n{"name": "x", "arguments": {}}\n</tool_call>')
            )
        else:
            calls = reference_answer(sample)
            if not good:
                calls = (
                    calls[:-1]
                    if len(calls) > 1
                    else [c.model_copy(update={"name": c.name + "_x"}) for c in calls]
                )
            text = "\n".join(
                "<tool_call>\n"
                + json.dumps({"name": c.name, "arguments": c.arguments})
                + "\n</tool_call>"
                for c in calls
            )
        return Generation(text=text, finish_reason="stop", latency_ms=delay * 1000)

    async def aclose(self) -> None:
        return None


def build_backend(cfg: JSON, timeout_s: float, max_retries: int, concurrency: int) -> Backend:
    kind = cfg.get("kind", "completions")
    if kind == "completions":
        return CompletionsBackend(cfg, timeout_s, max_retries, concurrency)
    if kind == "chat":
        return ChatBackend(cfg, timeout_s, max_retries, concurrency)
    if kind == "mock":
        return MockBackend(cfg)
    raise ValueError(f"unknown backend kind {kind!r}")
