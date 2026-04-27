#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${INGEST_ENV_FILE:-$SCRIPT_DIR/.env}"

if [[ -f "$ENV_FILE" ]]; then
    set -a
    source "$ENV_FILE"
    set +a
fi

if [[ -z "${INGEST_REPOS:-}" ]]; then
    echo "Missing INGEST_REPOS. Set it in .env or the shell environment." >&2
    exit 1
fi

read -r -a REPOS <<< "$INGEST_REPOS"

if [[ ${#REPOS[@]} -eq 0 ]]; then
    echo "INGEST_REPOS does not contain any repository slugs." >&2
    exit 1
fi

source "$SCRIPT_DIR/.venv/bin/activate"

python ingest.py cursor unblocked --repos "${REPOS[@]}" --incremental "$@"
