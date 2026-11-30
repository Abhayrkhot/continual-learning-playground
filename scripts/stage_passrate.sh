#!/usr/bin/env bash
# Base-model pass rates on candidate tool-calling training prompts (k=8, T=1).
#   sbatch slurm/gpu.sbatch bash scripts/stage_passrate.sh <model> [n]
set -euo pipefail
model=$1; n=${2:-24000}
out=$CLPG_ROOT/passrate/$model-n$n.jsonl
python3 -m clpg.cli train passrate --model "$model" --n "$n" --out "$out" --data-dir "$CLPG_ROOT/data"
mkdir -p "$CLPG_RESULTS/passrate" && cp "${out%.jsonl}.summary.json" "$CLPG_RESULTS/passrate/"
