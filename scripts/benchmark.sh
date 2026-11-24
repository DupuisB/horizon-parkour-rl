#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
baseline=${HORIZON_BASELINE_DIR:-../horizon-rl-baseline}
binary=${HORIZON_BASELINE_BINARY:-"$baseline/horizon-rl-benchmark"}
if [[ -n "${HORIZON_DIR:-}" ]]; then
  horizon=$HORIZON_DIR
elif [[ -d "$PWD/minecraft/horizon" ]]; then
  horizon="$PWD/minecraft/horizon"
else
  horizon=../horizon
fi
: "${HORIZON_RESOURCES:?Set HORIZON_RESOURCES to your prepared Minecraft 26.3 resource directory}"
[[ -x "$binary" ]] || { printf 'Missing baseline executable: %s; see docs/BASELINE.md\n' "$binary" >&2; exit 1; }
[[ -s "$HORIZON_RESOURCES/movement-properties.nbt" ]] || { printf 'Missing prepared movement resources in %s\n' "$HORIZON_RESOURCES" >&2; exit 1; }
commit=$(git -C "$horizon" rev-parse HEAD) || exit 1
[[ "$commit" == 41f822b659789780f58d32c63ddfb6887ea1b8bf ]] || { printf 'Horizon checkout is not at the reference commit\n' >&2; exit 1; }
[[ -z "$(git -C "$horizon" status --porcelain)" ]] || { printf 'Horizon checkout has uncommitted changes; cannot establish reference provenance\n' >&2; exit 1; }
printf 'Running existing baseline binary; its build provenance is not independently verified.\n' >&2
exec "$binary" "$HORIZON_RESOURCES" "${1:-5000}" "${2:-5}"
