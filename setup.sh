#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOOKS_DIR="$SCRIPT_DIR/.githooks"
PRE_COMMIT_HOOK="$HOOKS_DIR/pre-commit"

if [[ ! -f "$PRE_COMMIT_HOOK" ]]; then
    echo "Missing pre-commit hook: $PRE_COMMIT_HOOK" >&2
    exit 1
fi

chmod 755 "$PRE_COMMIT_HOOK"
git -C "$SCRIPT_DIR" config --local --replace-all core.hooksPath .githooks

echo "Git hooks configured."

