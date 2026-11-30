#!/usr/bin/env bash
# Base model held-out baseline + pass rates on candidate training prompts (one GPU job).
#   sbatch --partition=gpu-short --time=01:30:00 slurm/gpu.sbatch bash scripts/stage_round1_prep.sh qwen3-0.6b
set -euo pipefail
model=$1
bash scripts/stage_heldout.sh "$model" "heldout-base-$model-$CLPG_GIT_SHA"
bash scripts/stage_passrate.sh "$model" "${PASSRATE_N:-24000}"
