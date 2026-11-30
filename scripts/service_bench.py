"""Benchmark the evaluation service against a real vLLM server (run by slurm/service_bench.sbatch).

Expects the API at --api (with a worker attached) and an OpenAI-compatible vLLM server at
--vllm. Writes one JSON file with:

* sweep: the same 1,000-sample mixed subset (tool calls + math) at several in-flight limits;
  wall time from the worker's start to its last result row, plus vLLM preemptions;
* full: the whole held-out pool (5,910 samples) at --full-concurrency;
* replay: the offline evaluator's outputs uploaded as traces and rescored (no model);
* determinism: per-sample agreement between runs of the same model and data that differ only
  in batching (concurrency levels, and the offline engine's single big batch), plus whether
  the prompts were token-identical. Per-sample exports are saved next to the JSON.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

HELDOUT = ["fc_unseen", "bfcl_ast", "bfcl_irrelevance", "gsm8k_test"]


GAUGES: dict[str, float] = {}


def vllm_gauge(vllm: str, name: str) -> float:
    try:
        return vllm_counter(vllm, name)
    except httpx.HTTPError:
        return 0.0


def wait_done(
    c: httpx.Client, run_id: str, timeout: float = 3600, vllm: str | None = None
) -> dict[str, Any]:
    """Poll until the run ends; with `vllm`, also track the server's peak running/waiting requests."""
    t0 = time.time()
    GAUGES.clear()
    while time.time() - t0 < timeout:
        r = c.get(f"/api/runs/{run_id}").json()
        if vllm:
            for g in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
                GAUGES[g] = max(GAUGES.get(g, 0.0), vllm_gauge(vllm, g))
        if r["status"] in ("succeeded", "failed", "cancelled"):
            return r
        time.sleep(0.2)
    raise TimeoutError(run_id)


def vllm_counter(vllm: str, name: str) -> float:
    text = httpx.get(f"{vllm}/metrics", timeout=30).text
    total = 0.0
    for line in text.splitlines():
        if line.startswith(name) and not line.startswith("#"):
            m = re.search(r"\s([0-9.eE+-]+)$", line)
            if m:
                total += float(m.group(1))
    return total


def export(c: httpx.Client, run_id: str) -> dict[str, dict[str, Any]]:
    out = {}
    with c.stream("GET", f"/api/runs/{run_id}/export") as r:
        for line in r.iter_lines():
            if line:
                row = json.loads(line)
                out[row["sample_id"]] = row
    return out


def run_eval(
    c: httpx.Client,
    vllm: str,
    name: str,
    backend: dict[str, Any],
    concurrency: int,
    limit: int | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "name": name,
        "model_label": backend["model"],
        "suites": HELDOUT,
        "backend": backend,
        "concurrency": concurrency,
    }
    if limit:
        body["sample_limit"] = limit
    pre0 = vllm_counter(vllm, "vllm:num_preemptions")
    t0 = time.time()
    run = c.post("/api/runs", json=body).raise_for_status().json()
    done = wait_done(c, run["id"], vllm=vllm)
    client_s = time.time() - t0
    s = done.get("summary") or {}
    svc = s.get("service") or {}
    wall = float(svc.get("wall_seconds") or 0.0)
    return {
        "name": name,
        "run_id": run["id"],
        "status": done["status"],
        "concurrency": concurrency,
        "n": done["n_done"],
        "errors": done["n_errors"],
        "wall_seconds": wall,
        "client_seconds": client_s,
        "responses_per_second": done["n_done"] / max(wall, 1e-9),
        "latency_ms_p50": svc.get("latency_ms_p50"),
        "latency_ms_p95": svc.get("latency_ms_p95"),
        "vllm_preemptions": vllm_counter(vllm, "vllm:num_preemptions") - pre0,
        "vllm_peak_running": GAUGES.get("vllm:num_requests_running"),
        "vllm_peak_waiting": GAUGES.get("vllm:num_requests_waiting"),
        "accuracy": s.get("overall", {}).get("accuracy"),
        "primary": s.get("primary", {}).get("accuracy"),
    }


def agreement(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ids = sorted(set(a) & set(b))
    by_suite: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for i in ids:
        s = by_suite[a[i]["suite"]]
        s[0] += 1
        s[1] += int(a[i]["correct"] == b[i]["correct"])
        s[2] += int(a[i]["completion"] == b[i]["completion"])
    n = len(ids)
    return {
        "n": n,
        "outcome_agreement": sum(v[1] for v in by_suite.values()) / max(n, 1),
        "identical_completions": sum(v[2] for v in by_suite.values()) / max(n, 1),
        "by_suite": {
            k: {"n": v[0], "outcome_agreement": v[1] / v[0], "identical_completions": v[2] / v[0]}
            for k, v in sorted(by_suite.items())
        },
    }


def save(rows: dict[str, dict[str, Any]], path: Path) -> None:
    with gzip.open(path, "wt") as f:
        for r in rows.values():
            f.write(json.dumps({"id": r["sample_id"], **r}, default=str) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True)
    ap.add_argument("--vllm", required=True)
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--offline-run", help="offline run dir (samples.jsonl.gz) for parity/replay")
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", default="1,8,32,64,128,256,512")
    ap.add_argument("--full-concurrency", type=int, default=128)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--label", default="base")
    args = ap.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = out_path.with_suffix("")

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
    }
    run_eval(c, args.vllm, "warmup", backend, 64, 64)  # tokenizer load, CUDA graphs
    exports: dict[str, dict[str, dict[str, Any]]] = {}
    for conc in [int(x) for x in args.concurrency.split(",")]:
        res = run_eval(c, args.vllm, f"sweep-c{conc}", backend, conc, args.limit)
        print(json.dumps(res), flush=True)
        out["sweep"].append(res)
        exports[f"c{conc}"] = export(c, res["run_id"])
    full = run_eval(c, args.vllm, "heldout-full", backend, args.full_concurrency, None)
    print(json.dumps(full), flush=True)
    out["full"] = full
    exports["full"] = export(c, full["run_id"])
    save(exports["full"], Path(f"{stem}-full.jsonl.gz"))

    det: dict[str, Any] = {"pairs": {}}
    keys = [k for k in exports if k.startswith("c")]
    for a, b in itertools.combinations(keys, 2):
        det["pairs"][f"{a}~{b}"] = agreement(exports[a], exports[b])

    if args.offline_run:
        with gzip.open(Path(args.offline_run) / "samples.jsonl.gz", "rt") as fh:
            recs = [json.loads(line) for line in fh]
        offline = {r["id"]: {**r, "sample_id": r["id"]} for r in recs}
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
        wall = float(((done.get("summary") or {}).get("service") or {}).get("wall_seconds") or 0)
        replay = export(c, rep["run_id"])
        out["replay"] = {
            "n": done["n_done"],
            "upload_seconds": upload_s,
            "score_wall_seconds": wall,
            "responses_per_second": done["n_done"] / max(wall, 1e-9),
            "rejected": rep["rejected"],
            # same completions through two scoring paths (offline loop vs service pool)
            "scoring_agreement": agreement(offline, replay)["outcome_agreement"],
        }
        print(json.dumps(out["replay"]), flush=True)
        det["offline~full"] = agreement(offline, exports["full"])
        det["offline~c1"] = agreement(offline, exports["c1"]) if "c1" in exports else None
        tok_same = [
            offline[i]["prompt_tokens"] == r["prompt_tokens"]
            for i, r in exports["full"].items()
            if i in offline and r.get("prompt_tokens")
        ]
        det["prompt_tokens_identical"] = sum(tok_same) / max(len(tok_same), 1)
        det["offline_accuracy"] = sum(r["correct"] for r in recs) / len(recs)
        det["service_accuracy"] = full["accuracy"]
    out["determinism"] = det
    print(
        json.dumps({k: v for k, v in det.items() if k != "pairs"}, default=str)[:3000], flush=True
    )
    out_path.write_text(json.dumps(out, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
