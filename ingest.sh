#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/.venv/bin/activate"

REPOS=(
    "Sorenson-AST/poc-ast-translator-api"
    "Sorenson-AST/products-client-app"
    "Sorenson-AST/products-team-automation"
    "Sorenson-AST/savvy-test"
)

python ingest.py cursor unblocked --repos "${REPOS[@]}" "$@"
