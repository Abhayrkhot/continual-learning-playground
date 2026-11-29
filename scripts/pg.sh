#!/usr/bin/env bash
# Local Postgres for tests and dev on the box:  scripts/pg.sh up|down|psql
set -euo pipefail
name=clpg-pg
case "${1:-up}" in
  up)
    if ! docker ps --format '{{.Names}}' | grep -qx "$name"; then
      docker rm -f "$name" >/dev/null 2>&1 || true
      docker run -d --name "$name" -p 127.0.0.1:55432:5432 \
        -e POSTGRES_USER=clpg -e POSTGRES_PASSWORD=clpg -e POSTGRES_DB=clpg \
        --tmpfs /var/lib/postgresql/data:rw,size=2g postgres:17-alpine \
        -c fsync=off -c synchronous_commit=off -c full_page_writes=off >/dev/null
      # pg_isready passes during the image's init phase, before POSTGRES_DB exists; wait for a query.
      for _ in $(seq 120); do docker exec "$name" psql -U clpg -d clpg -c 'SELECT 1' >/dev/null 2>&1 && break; sleep 0.5; done
    fi
    if ! docker exec "$name" psql -U clpg -d clpg -tAc "SELECT 1 FROM pg_database WHERE datname = 'clpg_test'" | grep -q 1; then
      docker exec "$name" psql -U clpg -d clpg -c 'CREATE DATABASE clpg_test' >/dev/null
    fi
    echo "postgres up on 127.0.0.1:55432" ;;
  down) docker rm -f "$name" >/dev/null && echo "removed $name" ;;
  psql) shift; exec docker exec -it "$name" psql -U clpg "$@" ;;
esac
