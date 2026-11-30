"""A stand-in for the vLLM server, for measuring the evaluation service on its own (no GPU).

    python scripts/fake_openai.py --offline-run results/runs/heldout-base-qwen3-0.6b-38e795a \
        --data-dir data --model Qwen/Qwen3-0.6B --port 8299

Serves ``/v1/completions`` by looking the prompt up among an offline run's prompts (rendered
with the same `clpg.prompts.render` the service uses) and answering with that run's completion,
after a delay that models an unsaturated engine: ``ttft_ms + per_token_ms * completion_tokens``.
An unknown prompt is a 400, so prompt drift between the service and the offline path shows up as
backend errors. ``/metrics`` exposes the vLLM gauge and counter names the service bench reads.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from clpg.models import get_model
from clpg.prompts import render
from clpg.schemas.core import Sample

SUITES = ["fc_unseen", "bfcl_ast", "bfcl_irrelevance", "gsm8k_test"]


def _key(prompt: str) -> str:
    return hashlib.sha1(prompt.encode()).hexdigest()


def build_table(run_dir: Path, data_dir: Path, model: str) -> dict[str, dict[str, Any]]:
    from transformers import AutoTokenizer

    spec = get_model(model)
    tok = AutoTokenizer.from_pretrained(spec.hf_id)
    with gzip.open(run_dir / "samples.jsonl.gz", "rt") as f:
        recs = {r["id"]: r for r in map(json.loads, f)}
    table: dict[str, dict[str, Any]] = {}
    for suite in SUITES:
        for line in (data_dir / "suites" / f"{suite}.jsonl").open():
            s = Sample.model_validate_json(line)
            r = recs.get(s.id)
            if r is None:
                continue
            n = r.get("completion_tokens") or len(tok(r["completion"])["input_ids"])
            table[_key(render(s, tok, spec.chat_template_kwargs))] = {
                "text": r["completion"],
                "finish_reason": r.get("finish_reason") or "stop",
                "prompt_tokens": r.get("prompt_tokens"),
                "completion_tokens": n,
            }
    return table


def make_app(table: dict[str, dict[str, Any]], ttft_ms: float, per_token_ms: float) -> Starlette:
    state = {"running": 0, "requests": 0, "unknown": 0}

    async def completions(req: Request) -> JSONResponse:
        body = await req.json()
        hit = table.get(_key(body["prompt"]))
        state["requests"] += 1
        if hit is None:
            state["unknown"] += 1
            return JSONResponse({"error": {"message": "prompt not in the offline run"}}, 400)
        state["running"] += 1
        try:
            await asyncio.sleep((ttft_ms + per_token_ms * hit["completion_tokens"]) / 1000)
        finally:
            state["running"] -= 1
        return JSONResponse(
            {
                "object": "text_completion",
                "model": body.get("model"),
                "choices": [
                    {"index": 0, "text": hit["text"], "finish_reason": hit["finish_reason"]}
                ],
                "usage": {
                    "prompt_tokens": hit["prompt_tokens"],
                    "completion_tokens": hit["completion_tokens"],
                },
            }
        )

    async def metrics(_: Request) -> PlainTextResponse:
        return PlainTextResponse(
            f"vllm:num_requests_running {state['running']}\n"
            "vllm:num_requests_waiting 0\n"
            "vllm:num_preemptions_total 0\n"
            f"fake:requests_total {state['requests']}\n"
            f"fake:unknown_prompts_total {state['unknown']}\n"
        )

    async def health(_: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    return Starlette(
        routes=[
            Route("/v1/completions", completions, methods=["POST"]),
            Route("/metrics", metrics),
            Route("/health", health),
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline-run", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model", default="qwen3-0.6b", help="clpg model key")
    ap.add_argument("--port", type=int, default=8299)
    ap.add_argument("--ttft-ms", type=float, default=20.0)
    ap.add_argument("--per-token-ms", type=float, default=5.0)
    args = ap.parse_args()
    table = build_table(Path(args.offline_run), Path(args.data_dir), args.model)
    print(f"{len(table)} prompts loaded", flush=True)
    app = make_app(table, args.ttft_ms, args.per_token_ms)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
