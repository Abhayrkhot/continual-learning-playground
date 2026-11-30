#!/usr/bin/env bash
# Submit one training run as a chain of short gpu-short jobs (each resumes from the last
# checkpoint; later links exit immediately once the run is finished and evaluated).
#   bash slurm/chain_train.sh <config> <seed> [links=3] [extra train args...]
set -euo pipefail
config=$1; seed=$2; links=${3:-3}; shift 3 || shift $#
dep=()
for i in $(seq "$links"); do
  id=$(sbatch --parsable --partition=gpu-short --gres=gpu:h200:1 --mem=48G --time=02:00:00 \
    "${dep[@]}" slurm/gpu.sbatch bash scripts/stage_train.sh "$config" "$seed" "$@")
  echo "$id"
  dep=(--dependency=afterany:$id)
done
