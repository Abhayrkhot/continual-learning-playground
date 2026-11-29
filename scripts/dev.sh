#!/usr/bin/env bash
# Run a command inside the clpgdev container with the repo mounted at /src.
#   scripts/dev.sh 'uv run pytest -q'
# Env: CLPG_CPUS (docker --cpus, default 6), CLPG_NET (default host).
# Tests that need Postgres use the clpg-pg container (scripts/pg.sh up) on localhost:55432.
set -euo pipefail
cd "$(dirname "$0")/.."
image=clpgdev:py3.12
if ! docker image inspect "$image" >/dev/null 2>&1; then
  docker build -q -t "$image" -f docker/dev.Dockerfile docker >/dev/null
fi
mkdir -p "$HOME/.cache/clpgdev"
args=(--rm -i -v "$PWD:/src" -v "$HOME/.cache/clpgdev:/cache" -w /src
      --user "$(id -u):$(id -g)" -e HOME=/cache --network "${CLPG_NET:-host}"
      --cpus "${CLPG_CPUS:-6}" -e OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
      -e CLPG_TEST_DATABASE_URL="${CLPG_TEST_DATABASE_URL:-postgresql+asyncpg://clpg:clpg@localhost:55432/clpg_test}"
      -e npm_config_cache=/cache/npm)
exec docker run "${args[@]}" "$image" bash -lc "$*"
