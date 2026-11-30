#!/usr/bin/env bash
#SBATCH --job-name=clpg-svc-bench
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/%u/clpg/logs/%x-%j.out
# End-to-end service benchmark on one node: Postgres (its own image), a vLLM OpenAI server,
# the API and one worker, then scripts/service_bench.py.
#   sbatch slurm/service_bench.sbatch <model> <offline-run-dir> [adapter-dir]
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
model=$1; offline=$2; adapter=${3:-}
PG_SIF=$CLPG_ROOT/postgres17.sif
if [ ! -f "$PG_SIF" ]; then
  APPTAINER_TMPDIR=/tmp APPTAINER_CACHEDIR=/tmp/apptainer-$USER apptainer pull "$PG_SIF" docker://postgres:17-alpine
fi
tmp=$(mktemp -d /tmp/clpg-bench.XXXXXX)
pg_port=$((20000 + RANDOM % 5000)); vllm_port=$((25000 + RANDOM % 5000)); api_port=$((30000 + RANDOM % 5000))
pids=()
cleanup() { for p in "${pids[@]}"; do kill -- -"$p" 2>/dev/null || kill "$p" 2>/dev/null || true; done; rm -rf "$tmp"; }
trap cleanup EXIT

mkdir -p "$tmp/pg"
apptainer exec --bind "$tmp/pg:/pg" "$PG_SIF" initdb -D /pg/data -U clpg --auth=trust >/dev/null
setsid apptainer exec --bind "$tmp/pg:/pg" "$PG_SIF" postgres -D /pg/data -p "$pg_port" -k /pg \
  -c listen_addresses=127.0.0.1 -c fsync=off -c synchronous_commit=off -c max_connections=200 \
  > "$tmp/pg.log" 2>&1 &
pids+=($!)
for _ in $(seq 60); do apptainer exec --bind "$tmp/pg:/pg" "$PG_SIF" pg_isready -h 127.0.0.1 -p "$pg_port" >/dev/null 2>&1 && break; sleep 1; done
apptainer exec --bind "$tmp/pg:/pg" "$PG_SIF" createdb -h 127.0.0.1 -p "$pg_port" -U clpg clpg

hf_id=$(in_image python3 -c "from clpg.models import get_model; print(get_model('$model').hf_id)")
served=$hf_id
lora_args=()
if [ -n "$adapter" ]; then lora_args=(--enable-lora --max-lora-rank 64 --lora-modules "tuned=$adapter"); served=tuned; fi
setsid bash -c "$(declare -f in_image); in_image python3 -m vllm.entrypoints.openai.api_server --model $hf_id \
  --port $vllm_port --max-model-len 8192 --gpu-memory-utilization 0.85 --enable-prefix-caching \
  ${lora_args[*]}" > "$tmp/vllm.log" 2>&1 &
pids+=($!)
for _ in $(seq 300); do curl -sf "http://127.0.0.1:$vllm_port/health" >/dev/null && break; sleep 2; done
curl -sf "http://127.0.0.1:$vllm_port/health" >/dev/null || { tail -50 "$tmp/vllm.log"; exit 1; }

export CLPG_DATABASE_URL=postgresql+asyncpg://clpg@127.0.0.1:$pg_port/clpg
export CLPG_WORKER_CONCURRENCY=512 CLPG_SCORING_PROCESSES=8
setsid bash -c "$(declare -f in_image); in_image python3 -m clpg.cli service api --port $api_port" > "$tmp/api.log" 2>&1 &
pids+=($!)
for _ in $(seq 60); do curl -sf "http://127.0.0.1:$api_port/api/health" >/dev/null && break; sleep 1; done
setsid bash -c "$(declare -f in_image); in_image python3 -m clpg.cli service worker" > "$tmp/worker.log" 2>&1 &
pids+=($!)

label=${adapter:+tuned}; label=${label:-base}
out=$CLPG_RESULTS/service_bench/$label-$model-$CLPG_GIT_SHA.json
in_image python3 scripts/service_bench.py --api "http://127.0.0.1:$api_port" \
  --vllm "http://127.0.0.1:$vllm_port" --model "$served" --tokenizer "$hf_id" \
  --data-dir "$CLPG_ROOT/data" --offline-run "$offline" --label "$label" --out "$out"
tail -5 "$tmp/worker.log"
cp "$tmp/vllm.log" "${out%.json}-vllm.log"
cp "$tmp/worker.log" "${out%.json}-worker.log"

# Floor for run-to-run agreement: the offline engine twice on identical input (same batch).
for p in "${pids[@]}"; do kill -- -"$p" 2>/dev/null || true; done
sleep 10
for tag in a b; do
  in_image python3 -m clpg.cli eval offline --model "$model" --suites heldout \
    --run-id "repeat-$tag-$label-$model-$CLPG_GIT_SHA" --data-dir "$CLPG_ROOT/data" \
    --out "$tmp/repeat" ${adapter:+--adapter "$adapter"} > /dev/null
done
in_image python3 scripts/compare_runs.py "$tmp/repeat/repeat-a-$label-$model-$CLPG_GIT_SHA" \
  "$tmp/repeat/repeat-b-$label-$model-$CLPG_GIT_SHA" --merge-into "$out" --key offline_repeat
