# M7a offline replay

The user accepted M7a at implementation commit `24f33f6` based on the
verification below. The accepted viewer plays offline recorded states at
discrete 20 TPS samples with a standing player pose. For fixed-look
actions, pitch comes from the course. Graphical verification passed on
Xvfb with Mesa Lavapipe. The original Horizon checkout remained unchanged
at the pinned revision. The viewer performs no live neural-network control.

Horizon is pinned to `41f822b659789780f58d32c63ddfb6887ea1b8bf`.
Its regular window starts in `entry::main_with` and `game::run_with`.
The single-player window connects in memory to an integrated server
thread. World opening reads saves or generates terrain, then streaming
workers light and mesh client chunks. `Game::render` derives a camera
and submits terrain and model geometry to `gfx::Renderer`. The ordinary
third-person player body uses Horizon's baked player model. Render
frames sample positions between game ticks using a partial tick.
The client and server also have distinct prediction and authority paths.

M7a uses a separate offline entry point to those same graphical client
components. The public `horizon-client-lib` exports `World`, `Chunk`,
the light and mesh builders, `gfx::Renderer`, and the model drawing
API. The full game's startup, input and simulation state are private.
The controlled player tick is callable from the library with its
mutable scene and resources, as in the headless environment, but the
normal window has its own input, prediction, server and save lifecycle.
Installing a controlled player into that lifecycle would require
changes to the pinned client.

The viewer uses the headless course-to-world adapter, native chunk
lighting and meshing, and the native player model with a fixed pose.
It submits immutable recorded feet positions to the renderer. The
archive's v1 actions have no look controls, so the matching course's
spawn yaw and pitch apply for every frame. A separate viewing camera
and a goal outline provide context. This keeps replay independent of
world generation, saves, physics ticks, networking and policy inference.
The viewer builds against the public APIs at the pinned revision.

## Launch

Install the repository's pinned Rust toolchain and C compiler. Prepare
the full Minecraft Java 26.3 Horizon resource bundle, including
`assets/`, `data/`, the render tables, the entity models and the
default player skin. A display and a Horizon-compatible graphics
backend are required. [Resource setup](HORIZON_INTEGRATION.md#resources-and-commands).

```sh
export HORIZON_RESOURCES=/absolute/path/to/prepared/horizon-client/26.3
./scripts/setup.sh
cargo build --release --locked --features viewer --bin replay-viewer

target/release/replay-viewer --course fixtures/courses/two-platform-gap.json
target/release/replay-viewer --example m6a6
target/release/replay-viewer --example m6b3
```

The viewer starts paused at tick 0. Press **Space** to play or pause,
**Left/Right** to step one tick, **R** to return to tick 0 paused, and
**Esc** to close. The title shows the course, tick and recorded outcome.
Playback stops on the last recorded state. The clock targets 20 recorded
ticks per second (50 ms between advances). After an event-loop stall
it resumes one tick at a time. The renderer draws discrete
snapshots and can present fewer frames than there are recorded ticks
under load. Single stepping exposes each state.

For a local trace, pass an ordinary v1 course and one uncompressed JSON
episode in the archived M6b3 row format.

```sh
target/release/replay-viewer --course course.json --trace episode.json
```

The episode has a `course` ID and a `frames` array. Each frame has a
`tick`, a world-space `position` (feet center), and a `status`. Tick 0
comes from reset, has no action and must match the course spawn position.
Each subsequent frame carries the four v1 action categories that
produced it. Only the last frame may have a terminal status.
The viewer checks the course ID and spawn on supplied files. Choose
the exact original course file for standalone rows. The built-in
examples check the benchmark's frozen
geometry digest and read their states directly from the archives.

## Graphical checks

- **M1 straight fixture.** The stone runway occupies Z cells 0–1,
  the cobblestone goal occupies Z cells 4–5, and the empty cells
  between them span two blocks. The avatar starts at (0.5, 64, 0.5)
  facing +Z. The yellow outline follows the top of the 2 × 2 goal.
- **M6a6 successful jump.** The first greedy endpoint episode uses
  the seed-17 training course. Step to tick 3 for the early hop,
  tick 15 for the main takeoff, and tick 19 to see the avatar across
  the far lip at Z = 5. Tick 26 holds the native success at feet
  position (1.44436, 64, 7.35054).
  [Archived movement traces](../experiments/m6a6-evidence/final/movement-traces.json.gz).
- **M6b3 failed four-block jump.** The greedy endpoint episode for
  training slot T08 launches again at tick 15. At tick 20 it is
  airborne above the gap. At tick 26 it is already below the
  platform height and short of the destination lip at Z = 6.
  Tick 32 holds the recorded fall at (0.32401, 59.59563, 5.34946).
  [Archived movement traces](../experiments/m6b3-evidence/after/trajectories.jsonl.gz),
  [outcomes](../experiments/m6b3-evidence/after/episodes.jsonl).

For a single-frame capture, append `--snapshot TICK OUTPUT.png` to
any launch command. This opens a window, saves the selected frame
through Horizon's screenshot path, and exits. Compare screenshots with
the serialized bounds and the recorded tick numbers. The goal outline
is a visual guide and sits slightly above the block surface.

## State verification and limits

```sh
cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings
cargo test --locked --features viewer --bin replay-viewer
```

The tests check every non-air block in the viewer's world against the
v1 course, including material IDs. They apply the archived actions
through the existing headless controlled tick and compare reset and
every recorded tick for feet position, yaw and native outcome. Pitch
comes from the matching course because the archives carry no look
controls. A standalone trace test exercises a nonzero yaw and pitch,
tick ordering, the initial position, and terminal validation. Both
archived sequences are compared again after resetting the cursor and
the headless environment. The state comparisons are independent of
rendering, model transforms and GPU precision.

The display uses the native default player skin, a standing model
pose and a course overview camera that pans down on the fall. Playback
uses discrete stored samples at its data boundary. Camera, lighting and framing are
viewer choices. These checks establish state equality on this build
and verify that Horizon can draw the samples. Pixel and frame timing
equivalence to live gameplay are outside the test.

## Verification record

Verified on Linux under WSL with Rust 1.99.1, Python 3.12.14 and the
prepared 26.3 launcher bundle. The headless suites ran with
`DISPLAY` and `WAYLAND_DISPLAY` unset, `RUST_TEST_THREADS=1` and
`CARGO_BUILD_JOBS=3`. The Python commands ran in the repository's
locked PPO virtual environment.

| Command | Result |
| --- | --- |
| `./scripts/setup.sh` | Passed the toolchain and C compiler checks. |
| `./scripts/verify.sh` | 24 tests passed. Formatting, Clippy and tooling checks passed. |
| `./scripts/verify.sh --horizon` | 59 tests passed, with three opt-in throughput tests skipped. Formatting, Clippy and tooling checks passed. |
| `cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings` | Passed. |
| `cargo test --locked --features viewer --bin replay-viewer` | All three viewer tests passed. |
| `cargo build --release --locked --features viewer --bin replay-viewer --bin parkour-benchmark` | Passed with the existing deprecated linker optimization warning. |
| `uv lock --check` and `maturin develop --release --locked` | Passed. The same linker warning appeared. |
| `./scripts/verify-python.sh` and `./scripts/verify-python.sh --ppo` | Both passed one native fault test and seven Python interface tests. PPO mode also passed 25 tests. |
| `target/release/parkour-benchmark check benchmark/m5b2-v1` | Verified 1,140 cases, 200 archived witnesses and the perturbation sample. |
| `sha256sum -c SHA256SUMS` in both example evidence directories | All entries matched. |
| `sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt` in the prepared bundle | All six entries matched. |
| `git diff --exit-code ade68ff -- benchmark experiments fixtures` | Passed. The original Horizon checkout was clean at the pinned commit. |

The first Horizon suite attempt caught an outdated test call to the
shared world loader (`E0308`). The corrected suite passed. An initial
WSLg capture succeeded, but the compositor reset during a concurrent
input check and a later window launch reported
`Could not find wayland compositor`. Xvfb's Unix socket startup
also failed on this host's `/tmp/.X11-unix` mount. The graphical
checks passed using Xvfb with an authenticated TCP display and
Mesa Lavapipe. The renderer printed DRI3 warnings on that display.

These commands captured the fixture spawn and key frames on the
working display. The screenshots were inspected against the M1
geometry and the archived outcomes.

```sh
out=artifacts/m7a
mkdir -p "$out"
target/release/replay-viewer --course fixtures/courses/two-platform-gap.json \
  --snapshot 0 "$out/fixture-spawn.png"
for tick in 3 15 19 26; do
  target/release/replay-viewer --example m6a6 --snapshot "$tick" "$out/m6a6-$tick.png"
done
for tick in 15 20 26 32; do
  target/release/replay-viewer --example m6b3 --snapshot "$tick" "$out/m6b3-$tick.png"
done
id=m5a-diagonal-000000000000001d-n2-g4-4-l2-2-w1-5-d1-5
target/release/parkour-benchmark course benchmark/m5b2-v1 "$id" "$out/t08-course.json"
gzip -dc experiments/m6b3-evidence/after/trajectories.jsonl.gz |
  awk -v id="$id" 'index($0, "\"course\":\"" id "\"") && /"suite":"training"/ && /"variant":"original"/ && /"mode":"greedy"/' \
  > "$out/t08-episode.json"
target/release/replay-viewer --course "$out/t08-course.json" \
  --trace "$out/t08-episode.json" --snapshot 32 "$out/t08-standalone-32.png"
cmp "$out/m6b3-32.png" "$out/t08-standalone-32.png"
```

X11 input checks observed each example at tick 0, stepped forward and
back, played to its terminal state twice with a restart in between,
and closed with Esc. The final held-out split remains reserved.
