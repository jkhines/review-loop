#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/.venv/bin/activate"

REPOS=(
    "example-org/example-repo"
    "example-org/example-repo"
    "example-org/example-repo"
    "example-org/example-repo"
    "example-org/example-repo"
)

python ingest.py cursor unblocked --repos "${REPOS[@]}" --incremental "$@"
