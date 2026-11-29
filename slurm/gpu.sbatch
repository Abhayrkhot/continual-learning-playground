#!/usr/bin/env bash
#SBATCH --job-name=clpg-gpu
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/clpg/logs/%x-%j.out
# One GPU stage. Submit from a synced code dir:
#   sbatch [--gres=gpu:h200:1 --partition=gpu --time=..] slurm/gpu.sbatch <cmd...>
# e.g.  sbatch slurm/gpu.sbatch python3 -m clpg.cli eval offline --model qwen2.5-1.5b ...
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "git $CLPG_GIT_SHA  job $SLURM_JOB_ID  node $(hostname -s)"
in_image bash scripts/ensure_data.sh
in_image "$@"
