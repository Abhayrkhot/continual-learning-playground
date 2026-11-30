#!/usr/bin/env bash
# Held-out evaluation of a base model or an adapter.
#   sbatch slurm/gpu.sbatch bash scripts/stage_heldout.sh <model> <run-id> [adapter]
set -euo pipefail
model=$1; run_id=$2; adapter=${3:-}
python3 -m clpg.cli eval offline --model "$model" --suites heldout --run-id "$run_id" \
  --data-dir "$CLPG_ROOT/data" --out "$CLPG_RESULTS/runs" ${adapter:+--adapter "$adapter"}
