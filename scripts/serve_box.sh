#!/usr/bin/env bash
# Run the API (serving the built web app) and one worker on the box, detached, against the
# clpg-pg Postgres.   scripts/serve_box.sh up|down|logs
set -euo pipefail
cd "$(dirname "$0")/.."
image=clpgdev:py3.12
db=${CLPG_DATABASE_URL:-postgresql+asyncpg://clpg:clpg@localhost:55432/clpg}
common=(-d --network host --user "$(id -u):$(id -g)" -v "$PWD:/src" -v "$HOME/.cache/clpgdev:/cache"
        -w /src -e HOME=/cache -e CLPG_DATABASE_URL="$db" -e HF_HOME=/cache/hf)
case "${1:-up}" in
  up)
    scripts/pg.sh up >/dev/null
    docker rm -f clpg-api clpg-worker >/dev/null 2>&1 || true
    docker run "${common[@]}" --name clpg-api "$image" bash -lc \
      "uv run --frozen --all-extras clpg service api --port ${CLPG_PORT:-8000} --web-dist web/dist"
    docker run "${common[@]}" --name clpg-worker -e CLPG_SCORING_PROCESSES=4 "$image" bash -lc \
      "uv run --frozen --all-extras clpg service worker --metrics-port 9464"
    for _ in $(seq 60); do curl -sf "localhost:${CLPG_PORT:-8000}/api/health" >/dev/null && break; sleep 1; done
    curl -s "localhost:${CLPG_PORT:-8000}/api/health"; echo ;;
  down) docker rm -f clpg-api clpg-worker ;;
  logs) docker logs --tail 50 "clpg-${2:-api}" ;;
esac
