#!/usr/bin/env bash
# Rebuild $CLPG_ROOT/data if its manifest does not hash-match results/data_manifest.json of this
# commit (cheap check; a rebuild from the cached raw files takes about a minute).
set -euo pipefail
# Jobs that start together must not rebuild concurrently (one rebuilds, the others then see a
# matching manifest).
exec 9>"$CLPG_ROOT/.data.lock"
flock 9
ok=$(python3 - <<'PY'
import json, os
root = os.environ["CLPG_ROOT"]
try:
    built = json.load(open(f"{root}/data/manifest.json"))["files"]
except FileNotFoundError:
    print("no"); raise SystemExit
ref = json.load(open("results/data_manifest.json"))["files"]
print("yes" if all(built.get(k, {}).get("sha256") == v["sha256"] for k, v in ref.items()) else "no")
PY
)
if [ "$ok" != yes ]; then
  echo "rebuilding data for $CLPG_GIT_SHA"
  bash scripts/fetch_raw.sh "$CLPG_ROOT/data/raw"
  python3 -m clpg.cli data build --raw "$CLPG_ROOT/data/raw" --out "$CLPG_ROOT/data.tmp" > /dev/null
  python3 - <<'PY'
import json, os
root = os.environ["CLPG_ROOT"]
built = json.load(open(f"{root}/data.tmp/manifest.json"))["files"]
ref = json.load(open("results/data_manifest.json"))["files"]
bad = [k for k, v in ref.items() if built[k]["sha256"] != v["sha256"]]
assert not bad, f"rebuilt data does not match the committed manifest: {bad}"
PY
  rm -rf "$CLPG_ROOT/data.old"; [ -d "$CLPG_ROOT/data" ] && mv "$CLPG_ROOT/data" "$CLPG_ROOT/data.old"
  mv "$CLPG_ROOT/data.tmp" "$CLPG_ROOT/data"
  [ -d "$CLPG_ROOT/data.old/raw" ] && mv "$CLPG_ROOT/data.old/raw" "$CLPG_ROOT/data/raw"
  rm -rf "$CLPG_ROOT/data.old"
fi
echo "data ok"
