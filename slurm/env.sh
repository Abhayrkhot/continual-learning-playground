# Sourced by every job: paths, caches, and `in_image` (run a command inside the vLLM image with
# this project's venv layered on top). The scratch copy of the code is a `git archive` of one
# commit with GIT_SHA next to it, so every result records the exact code that produced it.
export CLPG_ROOT=${CLPG_ROOT:-/scratch/$USER/clpg}
export CLPG_SIF=${CLPG_SIF:-/scratch/$USER/icp/vllm.sif}   # vllm/vllm-openai v0.34.0 (CUDA 13)
export CLPG_VENV=$CLPG_ROOT/venv
export HF_HOME=$CLPG_ROOT/hf HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME=$CLPG_ROOT/cache TRITON_CACHE_DIR=$CLPG_ROOT/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$CLPG_ROOT/cache/inductor PIP_CACHE_DIR=$CLPG_ROOT/pip-cache
export VLLM_CACHE_ROOT=$CLPG_ROOT/cache/vllm
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1  # ~/.local has an old torch
export TRANSFORMERS_VERBOSITY=error HF_DATASETS_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export no_proxy=localhost,127.0.0.1${no_proxy:+,$no_proxy} NO_PROXY=localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}
export CLPG_GIT_SHA=${CLPG_GIT_SHA:-$(cat "${SLURM_SUBMIT_DIR:-.}/GIT_SHA" 2>/dev/null || echo unknown)}
export CLPG_RESULTS=$CLPG_ROOT/results
mkdir -p "$CLPG_ROOT/logs" "$HF_HOME" "$XDG_CACHE_HOME" "$CLPG_RESULTS"
# The image's CUDA 13 user-mode driver needs driver >= 580; A100/H200 nodes (570) use compat libs.
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1 || true)
export CLPG_CUDA_COMPAT=0
if [ -n "$DRIVER" ] && [ "$DRIVER" -lt 580 ]; then CLPG_CUDA_COMPAT=1; fi

# in_image <command...>   (run from the code directory)
in_image() {
  apptainer exec --nv --bind "/scratch/$USER" --pwd "$PWD" "$CLPG_SIF" bash -c '
    if [ "$CLPG_CUDA_COMPAT" = 1 ]; then export LD_LIBRARY_PATH=/usr/local/cuda/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}; fi
    source "$CLPG_VENV/bin/activate"
    export PYTHONPATH=$PWD/src
    exec "$@"' _ "$@"
}
