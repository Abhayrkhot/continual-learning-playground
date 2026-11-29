#!/usr/bin/env bash
# Download the raw datasets into data/raw (idempotent). Sources and licenses:
#   argilla/apigen-function-calling (CC-BY-4.0), gorilla-llm/Berkeley-Function-Calling-Leaderboard
#   (Apache-2.0), openai/gsm8k (MIT). Pinned to Hub revisions so rebuilds are byte-identical.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=${1:-data/raw}
mkdir -p "$RAW/possible_answer"
HF=https://huggingface.co/datasets
APIGEN_REV=${APIGEN_REV:-170a8a7e0832101f2495a00c9ad9ba1821d3a9b0}
BFCL_REV=${BFCL_REV:-61fc0608cfd831fcfbbaa676ebdfef0ed963eeda}
GSM_REV=${GSM_REV:-740312add88f781978c0658806c59bc2815b9866}
get() {
  [ -s "$2" ] && return 0
  curl -fsSL --retry 5 -o "$2.tmp" "$1"
  mv "$2.tmp" "$2"
}
get "$HF/argilla/apigen-function-calling/resolve/$APIGEN_REV/data/train-00000-of-00001.parquet" "$RAW/apigen.parquet"
for c in simple multiple parallel parallel_multiple live_simple live_multiple live_parallel live_parallel_multiple irrelevance; do
  get "$HF/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/$BFCL_REV/BFCL_v3_$c.json" "$RAW/BFCL_v3_$c.json"
  [ "$c" = irrelevance ] || get "$HF/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/$BFCL_REV/possible_answer/BFCL_v3_$c.json" "$RAW/possible_answer/BFCL_v3_$c.json"
done
get "$HF/openai/gsm8k/resolve/$GSM_REV/main/train-00000-of-00001.parquet" "$RAW/gsm8k_train.parquet"
get "$HF/openai/gsm8k/resolve/$GSM_REV/main/test-00000-of-00001.parquet" "$RAW/gsm8k_test.parquet"
(cd "$RAW" && sha256sum apigen.parquet gsm8k_*.parquet BFCL_v3_*.json possible_answer/*.json) > "$RAW/SHA256SUMS"
echo "raw data in $RAW"
