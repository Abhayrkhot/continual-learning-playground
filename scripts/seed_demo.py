"""Seed a running API with synthetic samples (same suite sizes as the real held-out pool, 5,910)
and two mock runs, for UI development and the Playwright tests. No model or GPU needed.

    python scripts/seed_demo.py --api http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import time

import httpx

from clpg.schemas.core import Message, Sample, Task, ToolSpec

SIZES = {"fc_unseen": 2000, "bfcl_ast": 2351, "bfcl_irrelevance": 240, "gsm8k_test": 1319}


def samples() -> list[Sample]:
    out: list[Sample] = []
    for suite, n in SIZES.items():
        for i in range(n):
            sid = f"{suite}-{i:05d}"
            if suite == "gsm8k_test":
                out.append(
                    Sample(
                        id=sid,
                        suite=suite,
                        task=Task.math,
                        messages=[Message(role="user", content=f"What is {i} + 7?")],
                        reference={"answer": str(i + 7)},
                        meta={"category": "gsm8k"},
                    )
                )
                continue
            tool = ToolSpec(
                name=f"lookup_{i % 40}",
                description="Look something up.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                    "required": ["query"],
                },
            )
            calls = (
                []
                if suite == "bfcl_irrelevance"
                else [{tool.name: {"query": [f"item {i}"], "limit": ["", 10]}}]
            )
            out.append(
                Sample(
                    id=sid,
                    suite=suite,
                    task=Task.toolcall,
                    messages=[Message(role="user", content=f"Find item {i}")],
                    tools=[tool],
                    reference={"calls": calls, "order_sensitive": False},
                    meta={"category": ["simple", "multiple", "parallel"][i % 3]},
                )
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    args = ap.parse_args()
    c = httpx.Client(base_url=args.api, timeout=120)
    body = "\n".join(s.model_dump_json() for s in samples()).encode()
    print(
        c.post("/api/samples", files={"file": ("demo.jsonl", body)})
        .raise_for_status()
        .json()["by_suite"]
    )
    ids = []
    for name, acc in (("demo-base", 0.62), ("demo-tuned", 0.81)):
        r = (
            c.post(
                "/api/runs",
                json={
                    "name": name,
                    "model_label": "mock",
                    "suites": list(SIZES),
                    "backend": {"kind": "mock", "accuracy": acc, "latency_ms": 1, "salt": "demo"},
                    "concurrency": 256,
                },
            )
            .raise_for_status()
            .json()
        )
        ids.append(r["id"])
    for rid in ids:
        while c.get(f"/api/runs/{rid}").json()["status"] not in ("succeeded", "failed"):
            time.sleep(0.5)
    metrics = "\n".join(
        json.dumps(
            {
                "step": s,
                "reward": 0.6 + 0.2 * s / 100,
                "reward_std": 0.3,
                "frac_reward_zero_std": 0.5 - 0.002 * s,
                "rollout/correct": 0.6 + 0.002 * s,
                "rollout/no_call": 0.2 - 0.001 * s,
                "rollout/wrong_arg_value": 0.2 - 0.001 * s,
            }
        )
        for s in range(1, 101)
    )
    rollouts = "\n".join(
        json.dumps({"step": s, "sample_id": f"p{s}-{k // 8}", "reward": float((s + k) % 3 == 0)})
        for s in range(1, 101)
        for k in range(16)
    )
    t = c.post(
        "/api/training/import",
        data={"name": "demo-grpo", "config": json.dumps({"model": "mock", "lora_r": 32})},
        files={
            "metrics": ("m.jsonl", metrics.encode()),
            "rollouts": ("r.jsonl", rollouts.encode()),
        },
    )
    print(json.dumps({"runs": ids, "training": t.raise_for_status().json()["run_id"]}))


if __name__ == "__main__":
    main()
