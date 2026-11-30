#!/usr/bin/env bash
#SBATCH --job-name=clpg-gpu
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/clpg/logs/%x-%j.out
# One GPU stage. Submit from a synced code dir, always with a GPU type (plain gpu:1 can land on
# a V100, which the CUDA 13 image cannot use):
#   sbatch --gres=gpu:h200:1 [--partition=gpu --time=..] slurm/gpu.sbatch <cmd...>
# (gpu/gpu-short only: `sharing` nodes run driver 545, too old for the image)
# e.g.  sbatch slurm/gpu.sbatch python3 -m clpg.cli eval offline --model qwen2.5-1.5b ...
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
# The image is CUDA 13, which dropped Volta (V100, sm_70): fail fast instead of deep in vLLM.
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
if [ "${cc:-0}" -lt 75 ]; then echo "GPU compute capability $cc < 7.5; request --gres=gpu:a100:1 or gpu:h200:1"; exit 3; fi
# CUDA 13 forward compatibility needs a recent driver branch; the 545 nodes in `sharing` fail.
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${drv:-0}" -lt 570 ]; then echo "driver $drv < 570 cannot run the CUDA 13 image; use gpu/gpu-short"; exit 3; fi
echo "git $CLPG_GIT_SHA  job $SLURM_JOB_ID  node $(hostname -s)"
in_image bash scripts/ensure_data.sh
in_image "$@"
