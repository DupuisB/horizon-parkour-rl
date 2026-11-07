# M7b parkour replay debugging

The user accepted M7b at `c789a749e19122cdc61ceb801db15b3f8168a57c` based on the verification below. The implementation is `02c8daedd6ebd001cca5f105b18689382d64eeb8`, built on the accepted M7a viewer at `24f33f6` and Horizon at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. M6b4 acceptance was recorded in `a32b8bfbc07f78c87a278a6f8ee0febd9e12daa1` against `5909fa7`. [M7a integration](M7A_REPLAY.md), [M6b4 results and acceptance](M6B4_BROADER_TRAINING.md).

## Launch and controls

Use the full prepared Minecraft Java 26.3 bundle, including the client textures, models and font assets. [Resource setup](HORIZON_INTEGRATION.md#resources-and-commands).

```sh
export HORIZON_RESOURCES=/absolute/path/to/prepared/horizon-client/26.3
./scripts/setup.sh
cargo build --release --locked --features viewer --bin replay-viewer

target/release/replay-viewer --example m6a6
target/release/replay-viewer --example m6b3 --camera fixed
target/release/replay-viewer --example m6b4-success --camera fixed
target/release/replay-viewer --example m6b4-lateral --camera fixed
```

| Key | Effect |
| --- | --- |
| Space | Play or pause at a target of 20 recorded ticks per second. Playback stops at the final tick. |
| Left / Right | Pause and step backward or forward one recorded tick. |
| R | Return to the exact tick-zero state and pause. |
| C | Switch between Follow, the M7a course overview that pans down as the player falls, and Fixed, which frames the course and the full trajectory. |
| J / L | Orbit left or right. |
| I / K | Raise or lower the viewing angle. |
| U / O | Zoom in or out. |
| V | Toggle the path, launch markers, terminal marker and goal outline. The diagnostic HUD stays visible. |
| Esc | Close the window. |

The viewer starts paused in Follow. Orbit and zoom apply to both modes. Camera and overlay settings persist through replay restart. Use `--camera fixed` to start with an overview that stays in place while you step. Append `--snapshot TICK OUTPUT.png` as the final option to capture a frame and exit.

The viewer also opens a standalone M7a-format episode with its original course. Omit `--trace` to inspect the course spawn and goal alone.

```sh
target/release/replay-viewer \
  --course experiments/m6b4-evidence/replay/success-course.json \
  --trace experiments/m6b4-evidence/replay/success-episode.json \
  --camera fixed --snapshot 26 t31-terminal.png
```

## Reading the view

- **Blue** connects successive recorded feet centers in world XYZ. The line segments are a visual guide between samples. The model always uses the exact selected sample and retains M7a's standing pose.
- **Magenta** marks the last recorded feet center before a tick with native `jumped: true`. For the main jump in these four episodes, step from tick 14 to tick 15 to see the departure. The early hop is also marked. Launch markers require recorded jump events.
- **Green** marks a terminal native success. **Red** marks any other terminal result. The HUD names the native status for the current tick and the outcome of the complete episode.
- **Yellow** outlines the M1 goal rectangle, from the minimum block corner through the maximum corner plus one on X and Z. It sits 0.012 blocks above the target surface for visibility. The native environment's grounded landing rule is the source of success. [M1 goal geometry](COURSE_FORMAT.md#spawn-and-landing-area), [native landing rule](ENVIRONMENT.md#outcome-and-reward).

Velocity and grounded state come from the selected trace row. Legacy rows without those fields display `unavailable`. The action is the four-category v1 input that produced the displayed state. Tick zero has no action. Yaw and pitch are labeled as fixed course look because the archived v1 action format has no look input. The playback cursor selects immutable rows and the camera, gizmos and HUD read them. The runtime uses Horizon's `gfx::Renderer`, `gizmos`, and `hud` interfaces, with the default player skin and dynamic text in the same `HudAtlas`.

## Four archived diagnoses

Positions below are recorded feet centers rounded to five decimals. Every goal surface is at Y = 64. The near and far lips give the gap along world Z. The magenta marker at tick 14 identifies the origin of the second jump applied on tick 15.

| Example | Gap and launch | Crossing or miss | Native end |
| --- | --- | --- | --- |
| `m6a6`, original greedy episode 0 | Near Z = 4, far Z = 5. Launch `(1.29448, 64, 3.36112)`. | Tick 19 is above the goal at `(1.38307, 65.24919, 5.20384)`. | Tick 26 lands at `(1.44436, 64, 7.35054)`. |
| `m6b3`, T08 greedy | Near Z = 2, far Z = 6. Launch `(0.50000, 64, 2.18028)`, with native support on the runway lip. | Tick 26 is already below the landing surface at Z = 4.39077. The trace ends short of the far lip, consistent with `insufficient_forward_reach`. | Tick 32 falls at `(0.32401, 59.59563, 5.34946)`. |
| `m6b4-success`, T31 greedy | Near Z = 3, far Z = 7. Launch `(1.16303, 64, 3.41185)` from native runway support. | Tick 25 is above the landing rectangle at `(1.46165, 64.12130, 7.04081)`. | Tick 26 lands at `(1.45676, 64, 7.33156)`. |
| `m6b4-lateral`, V08 greedy | Near Z = 5, far Z = 6. Launch `(1.05306, 64, 3.45429)`. | Tick 22 reaches Z = 6.04094 at Y = 65.02442, but X = 1.29105 is outside the goal span `[2, 3)`. The archived classification is `incorrect_lateral_movement`. | Tick 32 falls beside the goal at `(1.40693, 59.59563, 8.19320)`. |

[M6a6 traces](../experiments/m6a6-evidence/final/movement-traces.json.gz), [M6b3 episode summaries](../experiments/m6b3-evidence/after/episodes.jsonl), [M6b4 episode summaries](../experiments/m6b4-evidence/after/episodes.jsonl).

For V08, start in Fixed, press **I** six times, then step to tick 22. The high-angle view separates the blue path from the narrow yellow landing region. The oblique view shows the vertical drop at tick 32. [V08 crossing from above](../experiments/m7b-evidence/m6b4-lateral-22-orbit.png), [V08 terminal](../experiments/m7b-evidence/m6b4-lateral-32.png).

## Verification

Verified on WSL Linux with Rust 1.99.1 and Python 3.12.14. The headless suites used the prepared bundle also used for graphical checks. The release build and maturin reported the existing deprecated linker optimization warning.

```sh
export HORIZON_RESOURCES="$PWD/.local/m7a-graphics"
export RUST_TEST_THREADS=1 CARGO_BUILD_JOBS=3
unset DISPLAY WAYLAND_DISPLAY
. .venv/bin/activate

./scripts/setup.sh
./scripts/verify.sh
./scripts/verify.sh --horizon
cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings
cargo test --locked --features viewer --bin replay-viewer
cargo build --release --locked --features viewer --bin replay-viewer --bin parkour-benchmark
uv lock --check
maturin develop --release --locked
./scripts/verify-python.sh
cargo build --locked --features horizon --bin parkour-benchmark
target/release/parkour-benchmark check benchmark/m5b2-v1
./scripts/benchmark.sh 1 1
git diff --check
```

| Check | Result |
| --- | --- |
| Setup, formatting, Clippy and tooling | Passed. |
| Rust and Horizon | 24 default tests and 59 Horizon-feature tests passed. Three opt-in throughput tests were skipped. |
| Viewer | Eight tests passed. They compare all four traces against two passes of native controlled ticks, each starting from reset. They also verify the replay cursor, M1 blocks and goal bounds, marker placement, HUD data, the legacy M7a row and the archived T31 export. |
| Python | One native fault test and seven Python interface tests passed. |
| PPO verification | 30 tests passed, including offline reproduction of the saved M6b2 and M6b4 evaluations. The single optimizer smoke test was excluded because it updates policy parameters. |
| Benchmark and archives | 1,140 cases, 200 stored witnesses and their perturbation sample passed. All prior archive checksums and six prepared resource hashes matched. |
| Baseline smoke | The existing baseline executable reproduced its 64-tick episode bit for bit and passed the two-player isolation check. Its build provenance was outside this check. |

To run the same PPO subset, use the prepared Python environment and the debug benchmark binary from the commands above.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 2-5 python - <<'PY'
import unittest

skip = "test_ppo_training_checkpoint_and_seeded_evaluation"

def without_training(suite):
    for entry in suite:
        if isinstance(entry, unittest.TestSuite):
            yield from without_training(entry)
        elif entry._testMethodName != skip:
            yield entry
        else:
            print(f"Excluded optimizer test: {entry.id()}", flush=True)

suite = unittest.defaultTestLoader.discover("tests/ppo")
result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(without_training(suite)))
raise SystemExit(not result.wasSuccessful())
PY
```

```sh
git diff --exit-code 5909fa7 -- benchmark experiments fixtures ':(exclude)experiments/m7b-evidence'
test "$(git -C ../horizon rev-parse HEAD)" = 41f822b659789780f58d32c63ddfb6887ea1b8bf
test -z "$(git -C ../horizon status --porcelain)"
for manifest in experiments/*/SHA256SUMS; do
  (cd "$(dirname "$manifest")" && sha256sum -c SHA256SUMS)
done
(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
```

### Graphical checks

The initial WSLg capture exposed a blank HUD. Binding the real HUD atlas to Horizon's shared texture and using the Steve sprite's atlas coordinates restored readable text and the native skin. A repeat WSLg capture passed, with Mesa DZN's conformance warning. The full capture and input checks ran on authenticated TCP Xvfb with Mesa Lavapipe. Xvfb printed nonfatal keyboard mapping warnings.

Run this block from the repository root with the prepared bundle and release viewer. It uses display 93 and the installed Mesa Lavapipe ICD.

```sh
(
  set -euo pipefail
  out=artifacts/m7b
  mkdir -p "$out"
  unset WAYLAND_DISPLAY
  export DISPLAY=127.0.0.1:93 WGPU_BACKEND=vulkan
  export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
  export XAUTHORITY
  XAUTHORITY=$(mktemp)
  xauth -f "$XAUTHORITY" add "$DISPLAY" MIT-MAGIC-COOKIE-1 "$(mcookie)"
  Xvfb :93 -screen 0 1024x768x24 -nolisten unix -nolisten local -listen tcp \
    -auth "$XAUTHORITY" >"$out/xvfb.log" 2>&1 &
  display_pid=$!
  trap 'kill "$display_pid"; wait "$display_pid" 2>/dev/null || :; unlink "$XAUTHORITY"' EXIT
  for i in {1..30}; do
    if xprop -root >/dev/null 2>&1; then break; fi
    sleep 0.2
  done
  xprop -root >/dev/null

  target/release/replay-viewer --course fixtures/courses/two-platform-gap.json \
    --snapshot 0 "$out/fixture-0.png"
  for item in m6a6:14:19:26 m6b3:14:26:32 m6b4-success:14:25:26 m6b4-lateral:14:22:32; do
    IFS=: read -r name launch crossing end <<<"$item"
    for tick in "$launch" "$crossing" "$end"; do
      target/release/replay-viewer --example "$name" --camera fixed \
        --snapshot "$tick" "$out/$name-$tick.png"
    done
  done
  target/release/replay-viewer \
    --course experiments/m6b4-evidence/replay/success-course.json \
    --trace experiments/m6b4-evidence/replay/success-episode.json \
    --camera fixed --snapshot 26 "$out/standalone-26.png"
  cmp "$out/m6b4-success-26.png" "$out/standalone-26.png"
)
```

The 960 × 640 frames were inspected at launch, at the crossing or shortfall, and at the terminal outcome for all four episodes. The fixed-camera T31 terminal screenshot matched the standalone capture byte for byte. The legacy M7a test row also rendered, with missing velocity and grounded telemetry marked unavailable. [M6a6 terminal](../experiments/m7b-evidence/m6a6-26.png), [M6b3 terminal](../experiments/m7b-evidence/m6b3-32.png), [M6b4 T31 terminal](../experiments/m7b-evidence/m6b4-success-26.png), [legacy HUD](../experiments/m7b-evidence/minimal-m7a-1.png).

X11 input checks stepped forward and backward in each example, played to the archived outcome in both camera modes, restarted to tick zero and closed with Esc. The initial world pixels matched after a backward step and after restart. At tick zero, switching camera, orbiting, zooming and toggling the overlay each changed the world pixels while preserving the tick. In M6a6, playback stayed at tick 5 while paused, then reached tick 26 with the expected success after switching camera and toggling the overlay during playback. The V08 crossing capture came from the actual window after raising the camera and stepping to tick 22.

The gizmos draw the full episode even when the playhead is at tick zero. The path and markers draw over terrain so a buried or falling endpoint remains visible. Use orbit to separate a line from the goal when they overlap in projection. A close zoom or a small window can clip part of the scene or HUD. The final held-out evaluation split remains reserved.
