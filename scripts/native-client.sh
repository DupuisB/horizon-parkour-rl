#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

revision=41f822b659789780f58d32c63ddfb6887ea1b8bf
horizon=${HORIZON_DIR:-../horizon}
work="$PWD/.local/m8a0"
source="$work/horizon-$revision"
target="$work/target"
binary="$target/fast/horizon-client"
exporter="$work/tools/debug/parkour-export"

case "${1:-}" in
  build)
    if [[ $# != 1 ]]; then
      echo "Usage: $0 build" >&2
      exit 2
    fi
    ./scripts/setup.sh
    if ! git -C "$horizon" cat-file -e "$revision^{commit}"; then
      echo "Pinned Horizon source is unavailable. Set HORIZON_DIR to a checkout containing $revision." >&2
      exit 1
    fi

    mkdir -p "$work"
    (
      flock -x 9
      if [[ ! -d "$source" ]]; then
        staging=$(mktemp -d "$work/source.XXXXXXXX")
        trap 'rm -rf -- "$staging"' EXIT
        git -C "$horizon" archive "$revision" | tar -x -C "$staging"
        mv -T "$staging" "$source"
      fi
      for file in native/parkour-ai/*.rs src/authoring.rs; do
        dest="$source/crates/horizon-client/src/${file##*/}"
        if ! cmp -s "$file" "$dest"; then
          cp "$file" "$dest"
        fi
      done

      cargo build --locked --bin parkour-export --target-dir "$work/tools"
      echo "Building Horizon $revision with the Parkour AI native mod"
      HORIZON_COMMIT="$revision" cargo build --locked --profile fast \
        --manifest-path "$source/Cargo.toml" --target-dir "$target" \
        -p horizon-client --bin horizon-client --no-default-features
    ) 9>"$work/build.lock"
    printf 'Native client built at %s\n' "$binary"
    ;;
  launch)
    shift
    if [[ ! -x "$binary" || ! -x "$exporter" ]]; then
      echo "Native client is missing. Run $0 build first." >&2
      exit 1
    fi
    if [[ -z "${HORIZON_RESOURCES:-}" || ! -f "$HORIZON_RESOURCES/horizon-resources.json" ]]; then
      echo "Set HORIZON_RESOURCES to the prepared Minecraft 26.3 directory containing horizon-resources.json." >&2
      exit 1
    fi

    game="$work/game"
    export PARKOUR_EXPORTER="$exporter"
    export PARKOUR_EXPORT_DIR="${PARKOUR_EXPORT_DIR:-$PWD/artifacts/courses}"
    mkdir -p "$game"
    printf 'Launching Parkour AI client. Horizon log: %s\n' "$game/logs/latest.log"
    exec "$binary" --resources "$HORIZON_RESOURCES" --game-dir "$game" --home "$game" "$@"
    ;;
  *)
    echo "Usage: $0 build | launch [Horizon options]" >&2
    exit 2
    ;;
esac
