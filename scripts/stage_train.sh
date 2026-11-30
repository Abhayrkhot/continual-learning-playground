#!/usr/bin/env bash
# Train one GRPO run, select its checkpoint on validation, evaluate it on the held-out suites.
#   sbatch --partition=gpu --gres=gpu:h200:1 --time=08:00:00 slurm/gpu.sbatch \
#     bash scripts/stage_train.sh configs/grpo/r1_toolcall.toml <seed> [extra train args]
# Each step runs in its own process so the GPU is fully released between them. Training resumes
# from the last checkpoint, so the stage can run as a chain of short jobs (see slurm/chain_train.sh).
set -euo pipefail
config=$1; seed=$2; shift 2
name=$(python3 -c "import tomllib,sys; print(tomllib.load(open(sys.argv[1],'rb'))['name'])" "$config")
model=$(python3 -c "import tomllib,sys; print(tomllib.load(open(sys.argv[1],'rb'))['model'])" "$config")
select=$(python3 -c "import tomllib,sys; print(tomllib.load(open(sys.argv[1],'rb')).get('select_suite','fc_val'))" "$config")
run=$name-s$seed${RUN_SUFFIX:-}
dir=$CLPG_ROOT/train/$run
export_dir=$CLPG_RESULTS/train/$run
mkdir -p "$export_dir" "$(dirname "$dir")"
# Links of a chain are serialized by afterany dependencies (slurm/chain_train.sh).
heldout=$CLPG_RESULTS/runs/heldout-$run-$CLPG_GIT_SHA
if [ -f "$heldout/summary.json" ]; then echo "$run already trained and evaluated"; exit 0; fi
if [ ! -f "$dir/checkpoints/final/adapter_config.json" ]; then
  python3 -m clpg.cli train grpo --config "$config" --out "$dir" --data-dir "$CLPG_ROOT/data" \
    --seed "$seed" "$@"
fi
cp "$dir"/{config.json,data.json,metrics.jsonl} "$export_dir/"
gzip -c "$dir/rollouts.jsonl" > "$export_dir/rollouts.jsonl.gz"
[ "${SKIP_EVAL:-0}" = 1 ] && exit 0
[ -f "$dir/selection.json" ] || python3 -m clpg.cli eval checkpoints --model "$model" \
  --run-dir "$dir" --data-dir "$CLPG_ROOT/data" --select-suite "$select"
cp "$dir/selection.json" "$export_dir/"
# The selected point can be the start (step 0: base model, no adapter) if no checkpoint beat it
# within the guards; the held-out run is then the starting policy, reported as such.
best=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['best']['adapter'] or '')" "$dir/selection.json")
python3 -m clpg.cli eval offline --model "$model" --suites heldout ${best:+--adapter "$best"} \
  --run-id "$(basename "$heldout")" --data-dir "$CLPG_ROOT/data" --out "$CLPG_RESULTS/runs"
