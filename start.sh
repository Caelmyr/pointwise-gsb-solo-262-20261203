#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "${1:-}" = stop ]; then
    shift
    exec docker compose down "$@"
fi
exec docker compose up --build --wait "$@"
