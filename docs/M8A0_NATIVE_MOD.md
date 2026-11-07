# M8a0 — Horizon native mod integration

Horizon is pinned to `41f822b659789780f58d32c63ddfb6887ea1b8bf`.
That source defines native hooks API 411 in
`crates/horizon-client/src/game/native_hooks.rs`. The catalogue
(`native-hooks.json` plus `tools/native-hook-fragments/`) and
`horizon-mod-api-gen` generate the typed interfaces during the build.
The assessment below uses the catalogue, the implementations and their
call sites in this revision.

## Acceptance

The user approved M8a0 against
`18a00f51ac24c8a5c11e4a8fe20df9b633845e40` based on the verification
record below. The recorded coverage and limitations apply to that revision.

## Pinned API assessment

| Capability | Available at the pin |
| --- | --- |
| Registration and compilation | Native mods are Rust compiled into the game. The launcher's `native-build` stages Horizon, rewrites trait packages' `horizon-client` dependencies to the staged source, and generates an executable that calls each package's `hooks()` and passes the ordered list to `entry::main_with`. A launcher bundle declares its package under `[api]` in `horizon-mixin.toml`. Raw mixin bundles use `horizon-mixins` for source injection. A trait-only bundle skips injection. See `launcher/src/native_mods/api.rs` and `crates/horizon-client/src/entry.rs`. |
| Graphical input | `Hooks::key` reports named key presses/releases without repeats. It also reports gameplay mouse buttons. Use `Host::playing` to exclude menus and `Host::mod_key` to look up a saved mod binding. `input_key` observes actual window key events, including repeats and modifiers, after the game handles them. The screen-key and interaction hooks cover specific cancellable paths. |
| Commands | Client `commands` adds top-level names to chat completion, and `command` can claim a line before it goes to the server. The integrated server offers `register_commands` and `perform_command` with typed argument declarations, operator levels, the acting player and `Host::feedback`. Client command completion uses a greedy argument tail. See `game/chat.rs`, `game/native_server.rs` and `mod_api::NativeCommand`. |
| HUD and rendering | `hud` draws in the normal game HUD using corner stacking and `Host::text`, `fill` and `text_width`. F1 hides it. The API also has GUI-layer callbacks and `gui_render_post`, `world_primitives` for world-space lines, boxes and text, and `RenderHooks` for wgpu work after the world pass. |
| Local player and camera | `Host::player` returns player feet XYZ, yaw, pitch and dimension when a player is present. `Host::camera` returns the last extracted world frame, including the interpolated camera position and matrices. `Host::raycast` uses player eye and look direction and can hit distant terrain beyond loaded chunks. Use server player position and rotation when saving an authoritative spawn. |
| World reads | `Host::block` and `block_property` read the current world's cached state. `block` reports air for unloaded cells. On the authoritative server, `Host::level(dimension)` returns a `LevelRef`; `is_loaded`, `height` and `block_state` distinguish an unavailable cell and return the full state string for loaded blocks. These methods do not load chunks. The heightmap column helper is relative to surface height and can fill unloaded cells with air. An exact rectangular export should scan the bounded cuboid through `LevelRef` on the integrated server. |
| Rust libraries and packaging | Native code can use Rust dependencies and local I/O with the process's permissions. The standard launcher builder checks third-party crate versions against Horizon's lockfile. Its `[api]` path must stay inside the bundle, so a dependency on the adjacent Parkour repo would need a different packaging arrangement. Our development build uses Horizon's unmodified lockfile and adds zero dependencies. An export adapter can use the existing Parkour Rust crate with its default features outside that locked game workspace. |

The pinned hooks suffice for a local Creative authoring workflow using
explicit coordinates and loaded chunks. A whole-region snapshot/export
operation and a typed interface to the authoritative world on a remote
client are unavailable. The native player and camera helpers are reads.
Driving a controlled physics player or spawning a live visual ghost
would need its own assessment. This milestone exercises HUD and local
player reads.

## Implementation and launch

This section records the HUD-only build at the accepted revision.
For the current client, see [Creative course authoring](M8A_COURSE_AUTHORING.md).

[`native/parkour-ai/parkour_ai.rs`](../native/parkour-ai/parkour_ai.rs)
implements the native HUD trait.
[`main.rs`](../native/parkour-ai/main.rs) registers its instance by ID
and invokes Horizon's normal graphical entry point. The HUD is stateless
and displays live feet coordinates rounded to two decimals. It respects
Horizon's HUD visibility. The debug overlay can cover the same corner
because the internal `native_corner_shown` helper is absent from `Host`.

From the Parkour repo root on Linux or WSL, install Rust 1.99.1 with
rustfmt and Clippy, a native C compiler and linker, `flock` from util-linux,
and the usual Horizon graphics runtime. Use a local Horizon checkout
containing the pinned commit (`HORIZON_DIR=../horizon` by default) and
a full prepared Minecraft 26.3 bundle as described in
[Horizon integration](HORIZON_INTEGRATION.md#resources-and-commands).
World creation needs the game data in addition to the physics tables.
A local copy of the prepared bundle avoids writes to the launcher
bundle's caches.

```sh
export HORIZON_RESOURCES=/absolute/path/to/prepared/horizon-client/26.3
./scripts/setup.sh
CARGO_BUILD_JOBS=6 ./scripts/native-client.sh build
./scripts/native-client.sh launch --world Parkour-AI --seed 42 --creative --render-distance 4
```

The build archives the pinned Git object into `.local/m8a0/horizon-<revision>`
and overlays only the two entry-point files in `crates/horizon-client/src/`.
It compiles the standard `horizon-client` binary with
`cargo build --locked --profile fast -p horizon-client --bin horizon-client --no-default-features`.
The staging tree is a disposable build input. The executable and its
build cache are in `.local/m8a0/target/`. Audio output and controller
support are disabled for this Linux build. No launcher installation or
runtime mod flag is needed. A stock binary from the launcher will have a
different compiled hook list.

The launch script passes the prepared resource path and uses
`.local/m8a0/game/` for saves, options and logs. Extra arguments go to
Horizon. A launch with no extra arguments opens the title screen. A
new `--world` in Creative mode enables commands for the owner. After the
world opens, look for **Parkour AI loaded | XYZ …** in the upper left.
Move or fly to check the coordinates, press **F1** to hide the HUD, and
press it again to restore it. Cargo errors and Horizon's startup errors
reach the terminal. Horizon writes its runtime log to
`.local/m8a0/game/logs/latest.log`.

## Verification

The native build and graphical check ran on Fedora under WSL with Rust
1.99.1 and GCC. The game reused a local copy of the existing prepared
26.3 resources, including the launcher's `worldgen/` and
`biome-parameters/` directories. The graphical check used an
authenticated Xvfb display and Mesa Lavapipe. For this setup, run the
following after building, with `HORIZON_RESOURCES` pointing to the
prepared bundle. In a desktop session use the launch command above.

```sh
(
  set -euo pipefail
  unset WAYLAND_DISPLAY
  export DISPLAY=127.0.0.1:94 WGPU_BACKEND=vulkan
  export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
  export HORIZON_TELEMETRY_URL=off HORIZON_NO_DISCORD=1
  export XAUTHORITY
  XAUTHORITY=$(mktemp)
  xauth -f "$XAUTHORITY" add "$DISPLAY" MIT-MAGIC-COOKIE-1 "$(mcookie)"
  Xvfb :94 -screen 0 1024x768x24 -nolisten unix -nolisten local -listen tcp \
    -auth "$XAUTHORITY" &
  display_pid=$!
  trap 'kill "$display_pid"; wait "$display_pid" 2>/dev/null || :; unlink "$XAUTHORITY"' EXIT
  for i in {1..30}; do
    if xprop -root >/dev/null 2>&1; then break; fi
    sleep 0.2
  done
  xprop -root >/dev/null

  ./scripts/native-client.sh launch --world Parkour-AI --seed 42 --creative \
    --render-distance 4 --width 960 --height 640
)
```

The observed run added `--control-socket PATH` for Horizon's local
`status`, `screenshot` and `quit` commands. The game opened the Creative
world, and the HUD read `-27.50 / 81.00 / 4.50` at spawn. Holding **W**
through X11 moved the player and changed the HUD to
`-27.50 / 81.00 / 5.70`, matching the control socket position rounded
to two decimals. Two X11 **F1** presses hid and restored the HUD. All
four captured frames were inspected. Local captures are under
`artifacts/m8a0/` as `hud-before.png`, `hud-after-movement.png`,
`hud-hidden.png` and `hud-restored.png`.

A second launch used
`./scripts/native-client.sh launch --world Parkour-AI --creative --render-distance 4 --width 960 --height 640 --world-frames 3 --smoke-report artifacts/m8a0/client-smoke.json`.
It exited successfully with a player position, meshed chunks and no
reported error. Horizon identified the Vulkan CPU adapter as llvmpipe.
The software-adapter and Xvfb keyboard map warnings were nonfatal.
Launcher packaging and other graphics environments are outside this
verification.

| Command | Result |
| --- | --- |
| `./scripts/setup.sh` | Passed the Rust 1.99.1 and native compiler checks. |
| `CARGO_BUILD_JOBS=6 ./scripts/native-client.sh build` | Built the graphical binary. Its staged lockfile matched the pinned Horizon lockfile byte for byte. |
| `bash -n scripts/native-client.sh` and `rustfmt --edition 2024 --check native/parkour-ai/main.rs` | Passed. |
| `.local/m8a0/target/fast/horizon-client --launch-api` | Exited 0 and reported Minecraft 26.3 and launch API 0.1.0. |
| `env -u HORIZON_RESOURCES ./scripts/native-client.sh launch` and `./scripts/native-client.sh launch --m8a0-invalid` | Exited 1 and 2 respectively with resource and argument diagnostics. |
| `./scripts/verify.sh` and `./scripts/verify.sh --horizon` | Passed formatting, Clippy, tooling, 24 default and 59 Horizon tests. Three opt-in throughput tests were skipped. |
| `cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings` and `cargo test --locked --features viewer --bin replay-viewer` | Passed, including all eight viewer tests. |
| `cargo build --locked --features viewer --bin replay-viewer` and `target/debug/replay-viewer --example m6a6 --camera fixed --snapshot 26 artifacts/m8a0/replay-m6a6-26.png` | Built and rendered the archived success frame with the M7 diagnostic HUD and path. |
| `target/debug/replay-viewer --example m6a6 --camera fixed` | X11 input verified stepping, camera switching, overlay toggling, playback to the recorded success, restart and exit. |
| `uv lock --check` and `maturin build --locked --interpreter "$PWD/.venv/bin/python" --out .local/m8a0/wheels` | The lock matched and the Python 3.12 wheel built. |
| `./scripts/verify-python.sh --ppo` | Passed the native fault test, 13 Python tests and 31 PPO tests, including optimizer, checkpoint and archived-evaluation checks. |
| `./scripts/overnight.sh start --course ceiling-two-jump --root "$PWD/artifacts/m8a0/training" --steps 2048 --seconds 15 --eval-samples 3` | Applied and optimized 2,048 ticks. The final checkpoint checksum matched, and the HTML report and evaluation were written. |
| `target/debug/parkour-benchmark check benchmark/m5b2-v1` | Checked 1,140 cases, 200 stored witnesses and their perturbation sample. |
| `./scripts/benchmark.sh 1 1` | The existing baseline executable reproduced the 64-tick episode bit for bit and passed player isolation. The baseline's executable build provenance was outside this check. |

The headless suites used `RUST_TEST_THREADS=1`, `CARGO_BUILD_JOBS=3`,
and the prepared bundle used by the M7 viewer. Python verification ran
with the locked `.venv` dependencies and used the fresh wheel via
`PYTHONPATH`.

```sh
export PATH="$PWD/.venv/bin:$PATH"
python -m zipfile -e .local/m8a0/wheels/horizon_parkour-*.whl .local/m8a0/python
export PYTHONPATH="$PWD/.local/m8a0/python"
export LD_LIBRARY_PATH="$(python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./scripts/verify-python.sh --ppo
```

The original Horizon checkout was clean at the pin. The files in the
frozen benchmark, experiments and fixtures matched the pre-milestone
Git tree. All experiment checksums and all six baseline resource
checksums matched.

```sh
export GIT_OPTIONAL_LOCKS=0
test "$(git -C ../horizon rev-parse HEAD)" = 41f822b659789780f58d32c63ddfb6887ea1b8bf
test -z "$(git -C ../horizon status --porcelain)"
git diff --exit-code 8045a47e4eb6fda15d93703caffd53cb8ae3eff7 -- benchmark experiments fixtures Cargo.toml Cargo.lock src python
for manifest in experiments/*/SHA256SUMS; do
  (cd "$(dirname "$manifest")" && sha256sum -c SHA256SUMS)
done
(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
```

The initial native build hit `E0599` when the HUD used the internal
corner visibility helper. The corrected HUD built using the typed
corner placement API. The first graphical batch reached the native
client checks before the debug replay executable was ready. The
separate replay snapshot ran successfully after its build. The replay
input harness required two corrections to match the displayed `Follow`
label and wait for the process in its parent shell.

The first Python pass hit a missing `libpython3.12.so.1.0` at test
startup. Adding the uv Python library directory to `LD_LIBRARY_PATH`
resolved it. `maturin develop --locked` refreshed the editable install.
The Maturin builds wrote the source-tree extension. The prior release
extension was restored and verified against its original SHA-256. The
detached smoke then used that existing release extension. Its initial status parser expected
only JSON. The command prints the run path first, and the run's
`state.json` and checkpoint were checked directly.

## M8a design notes at M8a0

The subsequent implementation and its verification are in
[Creative course authoring](M8A_COURSE_AUTHORING.md).

1. Use a local Creative world and one server-side command family.
   Register two corner markers with explicit block coordinates, a spawn
   marker from the acting player's feet and look angles, a one-block
   goal marker, and export by course ID. Give feedback in chat. Keep
   selection state scoped to the player, world open and dimension.
   Client ray picking could improve the workflow after the basic round
   trip. It would still need to pass a selected cell to the server for
   validation.
2. Normalize the inclusive corners and preflight bounds and a small
   volume cap before scanning. Require every column in the selection
   to be loaded and confirm the goal and spawn are inside the chosen
   region. Take the bounded snapshot on the integrated server thread,
   then hand off owned data for file I/O. Report unavailable and
   unsupported cells with coordinates.
3. Export only the M1 v1 domain. Treat air variants as empty and accept
   default stone and cobblestone. Reject other materials, properties,
   fluids and block entities. Ask authors to keep natural terrain out of
   the selection, for example by building above it. Normalize yaw into
   the course range. Pass the owned snapshot to a small backend Rust
   command through stdin, and return its result in chat. The backend can
   use `Course::validate` and `Course::save` to enforce geometry, ordering
   and atomic output with the existing course-only build. This keeps the
   client's Cargo lock independent and gives the user the M1 file path
   from a single in-game export action.
4. Verify a hand-built gap course spanning a chunk boundary, a negative
   coordinate selection, an unloaded or out-of-range selection, an
   unsupported block and missing markers. Round-trip the exported JSON
   through `Course::load`, native environment reset and a scripted
   controlled tick. Compare each exported block, spawn pose and goal
   with the game selection and check that repeat exports are deterministic.

The course adapter, headless environment and viewer are the intended
consumers. The native client owns authoring and display. A later training
interface can use the backend's existing course, checkpoint and
experiment files and launch or monitor PPO outside the game process.
