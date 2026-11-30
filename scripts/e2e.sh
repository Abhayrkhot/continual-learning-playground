#!/usr/bin/env bash
# Playwright end-to-end tests on the box: fresh database, API serving the built app, one worker,
# seeded demo data. Runs inside the official Playwright image (browsers preinstalled).
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/pg.sh up >/dev/null
docker exec clpg-pg psql -U clpg -d clpg -qc 'DROP DATABASE IF EXISTS clpg_e2e' -c 'CREATE DATABASE clpg_e2e'
export CLPG_DATABASE_URL=postgresql+asyncpg://clpg:clpg@localhost:55432/clpg_e2e CLPG_PORT=8011
scripts/dev.sh 'cd web && npx vite build >/dev/null'
docker rm -f clpg-e2e-api clpg-e2e-worker >/dev/null 2>&1 || true
common=(-d --network host --user "$(id -u):$(id -g)" -v "$PWD:/src" -v "$HOME/.cache/clpgdev:/cache" -w /src -e HOME=/cache -e CLPG_DATABASE_URL)
docker run "${common[@]}" --name clpg-e2e-api clpgdev:py3.12 bash -lc "uv run --frozen clpg service api --port 8011 --web-dist web/dist"
docker run "${common[@]}" --name clpg-e2e-worker clpgdev:py3.12 bash -lc "uv run --frozen clpg service worker"
trap 'docker rm -f clpg-e2e-api clpg-e2e-worker >/dev/null' EXIT
for _ in $(seq 60); do curl -sf localhost:8011/api/health >/dev/null && break; sleep 1; done
scripts/dev.sh 'uv run --frozen python scripts/seed_demo.py --api http://localhost:8011'
docker run --rm --network host --user "$(id -u):$(id -g)" -v "$PWD/web:/web" -w /web -e HOME=/tmp \
  -e E2E_BASE_URL=http://localhost:8011 -e SCREENSHOTS -e SHOT_RUN -e SHOT_A -e SHOT_B -e SHOT_TRAIN mcr.microsoft.com/playwright:v1.65.1-noble npx playwright test "$@"
