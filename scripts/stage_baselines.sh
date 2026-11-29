#!/usr/bin/env bash
# Candidate base models on the validation suites (model selection; docs/decisions.md).
#   sbatch slurm/gpu.sbatch bash scripts/stage_baselines.sh
set -euo pipefail
sha=${CLPG_GIT_SHA:-unknown}
for m in ${MODELS:-qwen2.5-0.5b qwen2.5-1.5b qwen3-0.6b qwen3-1.7b}; do
  python3 -m clpg.cli eval offline --model "$m" --suites val --run-id "val-base-$m-$sha" \
    --data-dir "$CLPG_ROOT/data" --out "$CLPG_RESULTS/runs"
done
