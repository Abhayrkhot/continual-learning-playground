"""Benchmark the evaluation service against a real vLLM server (run by slurm/service_bench.sbatch).

Expects the API at --api (with a worker attached) and an OpenAI-compatible vLLM server at
--vllm. Measures, writing one JSON file:

* concurrency sweep: the same 1,000-sample mixed subset (tool calls + math) at several
  in-flight limits; wall time from the worker's start to its last result row;
* the full held-out pool (5,910 samples) at the highest concurrency;
* scoring only: the offline evaluator's outputs uploaded as traces and rescored (no model);
* parity: per-sample agreement between the service run and the offline evaluator's run.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
from typing import Any

import httpx

HELDOUT = ["fc_unseen", "bfcl_ast", "bfcl_irrelevance", "gsm8k_test"]


def wait_done(c: httpx.Client, run_id: str, timeout: float = 3600) -> dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = c.get(f"/api/runs/{run_id}").json()
        if r["status"] in ("succeeded", "failed", "cancelled"):
            return r
        time.sleep(0.2)
    raise TimeoutError(run_id)


def wall(run: dict[str, Any]) -> float:
    svc = (run.get("summary") or {}).get("service") or {}
    return float(svc.get("wall_seconds") or 0.0)


def run_eval(
    c: httpx.Client,
    name: str,
    backend: dict[str, Any],
    suites: list[str],
    concurrency: int,
    limit: int | None,
) -> dict[str, Any]:
    body = {
        "name": name,
        "model_label": backend["model"],
        "suites": suites,
        "backend": backend,
        "concurrency": concurrency,
    }
    if limit:
        body["sample_limit"] = limit
    t0 = time.time()
    run = c.post("/api/runs", json=body).raise_for_status().json()
    done = wait_done(c, run["id"])
    client_s = time.time() - t0
    svc = (done.get("summary") or {}).get("service") or {}
    return {
        "name": name,
        "run_id": run["id"],
        "status": done["status"],
        "concurrency": concurrency,
        "n": done["n_done"],
        "errors": done["n_errors"],
        "wall_seconds": wall(done),
        "client_seconds": client_s,
        "responses_per_second": done["n_done"] / max(wall(done), 1e-9),
        "latency_ms_p50": svc.get("latency_ms_p50"),
        "latency_ms_p95": svc.get("latency_ms_p95"),
        "accuracy": (done.get("summary") or {}).get("overall", {}).get("accuracy"),
        "primary": (done.get("summary") or {}).get("primary", {}).get("accuracy"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--vllm", required=True)
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--offline-run", help="offline run dir (samples.jsonl.gz) for parity/replay")
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", default="1,8,32,128,512")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--label", default="base")
    args = ap.parse_args()

    c = httpx.Client(base_url=args.api, timeout=600)
    for f in [
        "suites/fc_unseen.jsonl",
        "suites/bfcl_ast.jsonl",
        "suites/bfcl_irrelevance.jsonl",
        "suites/gsm8k_test.jsonl",
    ]:
        with open(Path(args.data_dir) / f, "rb") as fh:
            c.post("/api/samples", files={"file": (f, fh)}).raise_for_status()

    backend = {
        "kind": "completions",
        "base_url": args.vllm,
        "model": args.model,
        "tokenizer": args.tokenizer,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    out: dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "limit": args.limit,
        "sweep": [],
        "env": {},
    }
    # warm-up: tokenizer load, CUDA graphs, prefix cache cold start excluded from the sweep
    run_eval(c, "warmup", backend, HELDOUT, 64, 64)
    for conc in [int(x) for x in args.concurrency.split(",")]:
        res = run_eval(c, f"sweep-c{conc}", backend, HELDOUT, conc, args.limit)
        print(json.dumps(res), flush=True)
        out["sweep"].append(res)
    top = max(int(x) for x in args.concurrency.split(","))
    full = run_eval(c, "heldout-full", backend, HELDOUT, top, None)
    print(json.dumps(full), flush=True)
    out["full"] = full

    if args.offline_run:
        with gzip.open(Path(args.offline_run) / "samples.jsonl.gz", "rt") as fh:
            recs = [json.loads(line) for line in fh]
        blob = gzip.compress(
            "\n".join(
                json.dumps(
                    {
                        "id": r["id"],
                        "completion": r["completion"],
                        "finish_reason": r["finish_reason"],
                    }
                )
                for r in recs
            ).encode()
        )
        t0 = time.time()
        rep = (
            c.post(
                "/api/traces",
                files={"file": ("offline.jsonl.gz", blob)},
                data={"name": "replay-offline", "model_label": args.model},
            )
            .raise_for_status()
            .json()
        )
        upload_s = time.time() - t0
        done = wait_done(c, rep["run_id"])
        out["replay"] = {
            "n": done["n_done"],
            "upload_seconds": upload_s,
            "score_wall_seconds": wall(done),
            "responses_per_second": done["n_done"] / max(wall(done), 1e-9),
            "rejected": rep["rejected"],
        }
        print(json.dumps(out["replay"]), flush=True)
        # Same outputs, two scoring paths (offline loop vs service pool): must agree exactly.
        off = {r["id"]: r["correct"] for r in recs}
        rows = c.get(f"/api/runs/{rep['run_id']}/results", params={"limit": 10000}).json()["items"]
        out["replay"]["scoring_agreement"] = sum(
            off[x["sample_id"]] == x["correct"] for x in rows
        ) / len(rows)
        # Same model, two generation paths (offline vLLM engine vs service via the server).
        rows = c.get(f"/api/runs/{full['run_id']}/results", params={"limit": 10000}).json()["items"]
        same = sum(off.get(x["sample_id"]) == x["correct"] for x in rows if x["sample_id"] in off)
        out["parity"] = {
            "n": len(rows),
            "outcome_agreement": same / len(rows),
            "service_accuracy": full["accuracy"],
            "offline_accuracy": sum(off.values()) / len(off),
        }
        print(json.dumps(out["parity"]), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
