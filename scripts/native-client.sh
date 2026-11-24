#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

revision=41f822b659789780f58d32c63ddfb6887ea1b8bf
if [[ -n "${HORIZON_DIR:-}" ]]; then
  horizon=$HORIZON_DIR
elif [[ -d "$PWD/minecraft/horizon" ]]; then
  horizon="$PWD/minecraft/horizon"
else
  horizon=../horizon
fi
work="$PWD/.local/m8a0"
source="$work/horizon-$revision"
target="$work/target"
binary="$target/fast/horizon-client"
exporter="$work/tools/debug/parkour-export"

case "${1:-}" in
  build|test)
    action=$1
    if [[ $# != 1 ]]; then
      echo "Usage: $0 $action" >&2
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
      export GIT_CEILING_DIRECTORIES="$work"
      patches=("$PWD"/native/parkour-ai/{local-owner,world-save}.patch)
      if ! git -C "$source" apply --reverse --check "$PWD/native/parkour-ai/studio-origin.patch" 2>/dev/null; then
        patches+=("$PWD"/native/parkour-ai/{studio-worlds,studio-origin}.patch)
      fi
      for patch in "${patches[@]}"; do
        if ! git -C "$source" apply --reverse --check "$patch" 2>/dev/null; then
          git -C "$source" apply "$patch"
        fi
      done
      unset GIT_CEILING_DIRECTORIES
      for file in native/parkour-ai/{*.rs,*.json} src/{authoring,course,replay}.rs \
        fixtures/courses/{six-jump,ceiling-two-jump}.json; do
        dest="$source/crates/horizon-client/src/${file##*/}"
        if ! cmp -s "$file" "$dest"; then
          cp "$file" "$dest"
        fi
      done
      resolved="$source/crates/horizon-client/src/resolved_config.rs"
      if ! cmp -s rl-config/src/lib.rs "$resolved"; then
        cp rl-config/src/lib.rs "$resolved"
      fi

      if [[ "$action" == build ]]; then
        cargo build --locked --bin parkour-export --target-dir "$work/tools"
        cargo build --locked --manifest-path rl-config/Cargo.toml
        uv sync --project configs --locked
        echo "Building Horizon $revision with the Parkour AI native mod"
        test_args=()
      else
        test_args=(m8)
      fi
      HORIZON_COMMIT="$revision" cargo "$action" --locked --profile fast \
        --manifest-path "$source/Cargo.toml" --target-dir "$target" \
        -p horizon-client --bin horizon-client --no-default-features \
        --features serde_json/float_roundtrip "${test_args[@]}"
    ) 9>"$work/build.lock"
    if [[ "$action" == build ]]; then
      printf 'Native client built at %s\n' "$binary"
    fi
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
    export PARKOUR_REPLAY_DIR="${PARKOUR_REPLAY_DIR:-$PWD/artifacts/replays}"
    export PARKOUR_TRAIN_PYTHON="$PWD/.venv/bin/python"
    export PARKOUR_TRAIN_HELPER="$PWD/scripts/horizon_training.py"
    export PARKOUR_TRAIN_DIR="$PWD/artifacts/horizon-training"
    export PARKOUR_TRAIN_CONTROL="$PWD/.local/m8c2-training"
    export PARKOUR_EXPERIMENT_DIR="${PARKOUR_EXPERIMENT_DIR:-$PWD/artifacts}"
    mkdir -p "$game" "$PARKOUR_REPLAY_DIR"
    printf 'Launching Parkour AI client. Horizon log: %s\n' "$game/logs/latest.log"
    exec "$binary" --resources "$HORIZON_RESOURCES" --game-dir "$game" --home "$game" "$@"
    ;;
  *)
    echo "Usage: $0 build | test | launch [Horizon options]" >&2
    exit 2
    ;;
esac
