#!/usr/bin/env bash
# The service benchmark against scripts/fake_openai.py instead of vLLM: measures the service's
# own overhead (rendering, HTTP, scoring, Postgres writes) with no GPU. Runs inside the dev
# container on the box, against a throwaway database in the clpg-pg Postgres.
#   CLPG_CPUS=16 scripts/dev.sh 'scripts/service_overhead_bench.sh results/service_bench/overhead.json'
set -euo pipefail
out=${1:?output json}
offline=${OFFLINE_RUN:-results/runs/heldout-base-qwen3-0.6b-38e795a}
tmp=$(mktemp -d)
pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT

admin=postgresql+asyncpg://clpg:clpg@localhost:55432/clpg
uv run --frozen --all-extras python - <<'EOF'
import asyncio, asyncpg
async def main():
    c = await asyncpg.connect("postgresql://clpg:clpg@localhost:55432/clpg")
    await c.execute("DROP DATABASE IF EXISTS clpg_bench WITH (FORCE)")
    await c.execute("CREATE DATABASE clpg_bench")
    await c.close()
asyncio.run(main())
EOF
export CLPG_DATABASE_URL=${admin%/clpg}/clpg_bench
export CLPG_WORKER_CONCURRENCY=512 CLPG_SCORING_PROCESSES=${CLPG_SCORING_PROCESSES:-8}

uv run --frozen --all-extras python scripts/fake_openai.py --offline-run "$offline" \
  --port 8299 ${FAKE_ARGS:-} > "$tmp/fake.log" 2>&1 &
pids+=($!)
uv run --frozen --all-extras clpg service api --port 8199 > "$tmp/api.log" 2>&1 &
pids+=($!)
for _ in $(seq 120); do curl -sf localhost:8199/api/health >/dev/null && curl -sf localhost:8299/health >/dev/null && break; sleep 1; done
uv run --frozen --all-extras clpg service worker --metrics-port 9499 > "$tmp/worker.log" 2>&1 &
pids+=($!)

uv run --frozen --all-extras python scripts/service_bench.py --api http://localhost:8199 \
  --vllm http://localhost:8299 --model Qwen/Qwen3-0.6B --tokenizer Qwen/Qwen3-0.6B \
  --data-dir data --offline-run "$offline" --label fake --out "$out" ${BENCH_ARGS:-}
cp "$tmp/worker.log" "${out%.json}-worker.log"
curl -s localhost:8299/metrics | grep fake
