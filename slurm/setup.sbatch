#!/usr/bin/env bash
#SBATCH --job-name=clpg-setup
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/clpg/logs/%x-%j.out
# CPU node, one time per lockfile change: venv on top of the vLLM image, models into the HF cache,
# raw data downloaded at pinned revisions and rebuilt; the rebuilt files must hash-match the
# manifest committed from the box build (results/data_manifest.json).
#   cd /scratch/$USER/clpg/code/<sha> && sbatch slurm/setup.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
apptainer exec --bind "/scratch/$USER" "$CLPG_SIF" bash -c '
  set -e
  [ -d "$CLPG_VENV" ] || python3 -m venv --system-site-packages "$CLPG_VENV"
  source "$CLPG_VENV/bin/activate"
  pip freeze | grep -v " @ " > /tmp/clpg-base.txt
  pip install -q -c /tmp/clpg-base.txt -r slurm/requirements.txt
  pip install -q --no-deps -r slurm/requirements-nodeps.txt
  pip freeze > "$CLPG_ROOT/logs/pip-freeze.txt"
  pip check > "$CLPG_ROOT/logs/pip-check.txt" 2>&1 || true
  python3 -c "import torch, transformers, vllm, trl, peft, datasets, math_verify; from trl import GRPOTrainer, GRPOConfig; print(\"torch\", torch.__version__, \"transformers\", transformers.__version__, \"vllm\", vllm.__version__, \"trl\", trl.__version__, \"peft\", peft.__version__, \"datasets\", datasets.__version__)"
'
mkdir -p "$CLPG_ROOT/data"
bash scripts/fetch_raw.sh "$CLPG_ROOT/data/raw"
in_image python3 -m clpg.cli data build --raw "$CLPG_ROOT/data/raw" --out "$CLPG_ROOT/data" > "$CLPG_ROOT/logs/data-build.txt"
in_image python3 - <<'PY'
import json, os
root = os.environ["CLPG_ROOT"]
built = json.load(open(f"{root}/data/manifest.json"))["files"]
ref = json.load(open("results/data_manifest.json"))["files"]
bad = {k: (built.get(k), v) for k, v in ref.items() if built.get(k, {}).get("sha256") != v["sha256"]}
print("data hashes match the box build" if not bad else f"MISMATCH: {bad}")
assert not bad
PY
in_image python3 - <<'PY'
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"]:
    snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "*.model"])
    print("downloaded", m)
PY
