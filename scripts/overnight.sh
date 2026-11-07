#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
python="$root/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo 'Prepare the locked Python environment first. See docs/SIX_JUMP_OVERNIGHT.md.' >&2
    exit 1
fi
exec "$python" "$root/scripts/overnight.py" "$@"
