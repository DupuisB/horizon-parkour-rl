# M8a — Course authoring in Horizon Creative

The user accepted M8a against `bdf3badff8c668f5c04b6d618d0760e25666a019`
based on the verification below. The recorded coverage and limitations
apply to that revision.

Build and launch from the repository root with Rust 1.99.1 and a full
prepared Minecraft 26.3 resource bundle. The development build stages
Horizon at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. The launch script
uses `.local/m8a0/game/` for local saves and logs, and
`artifacts/courses/` for exports by default. [Resource setup](HORIZON_INTEGRATION.md#resources-and-commands).

```sh
export HORIZON_RESOURCES=/absolute/path/to/prepared/horizon-client/26.3
./scripts/setup.sh
CARGO_BUILD_JOBS=6 ./scripts/native-client.sh build
./scripts/native-client.sh launch --world Parkour-Courses --seed 42 --creative --render-distance 4
```

To choose another output directory, set `PARKOUR_EXPORT_DIR` when
launching. Relative paths are resolved from the repository root. To
create a world through the title screen, omit `--world` and choose
Creative with Allow Commands enabled. Open the local Overworld and
look for the **Parkour AI loaded** HUD. For WSL with software graphics,
use the authenticated Xvfb and Lavapipe setup from
[M8a0](M8A0_NATIVE_MOD.md#verification) with the launch command above.

## Build, mark and export

Build in Creative with stone and cobblestone. A course above the natural
terrain is easy to select. Use the absolute integer XYZ of each
block cell for the corners and goal. The F3 debug screen can help
identify block coordinates.

| In-game command | Meaning |
| --- | --- |
| `/parkour pos1 X Y Z` | First inclusive corner of the cuboid. Enter the block coordinate, including its block Y. |
| `/parkour pos2 X Y Z` | Opposite inclusive corner. Either corner may be larger on any axis. Empty cells inside the cuboid are part of the scan. |
| `/parkour spawn` | Record the acting player's exact feet center and look angles on the server. Stand still on a full block and face the intended starting direction. |
| `/parkour goal X Y Z` | Mark the integer coordinate of one landing block. Enter the block's own Y. Its top surface is at Y + 1. |
| `/parkour status` | Show every marker or its missing status, plus whether an export is pending. |
| `/parkour clear` | Clear your current selection. |
| `/parkour export NAME` | Validate the current live geometry and start export. Wait for the saved-path message in chat. |

The corners and goal take explicit coordinates. Spawn is the only
marker taken from the player's pose. Spawn must have a selected stone
or cobblestone block directly below its feet center and room for a
standing player. Yaw is wrapped into `[-180, 180)` with zero facing +Z.
For a goal at `(X, Y, Z)`, the M1 landing surface has X in
`[X, X + 1)`, Z in `[Z, Z + 1)` and feet Y at `Y + 1`. The
block above the goal must be air. The spawn and goal clearance reads
can extend past the selected cuboid and must be in the loaded level.
[Coordinate and landing rules](COURSE_FORMAT.md).

Names must be 1–64 characters and match `[a-z0-9][a-z0-9_-]*`. The
exporter appends `.json` and reports the absolute path. Existing files
are preserved. The scan permits up to 64 cells along each axis, 16,384
cells total and 8,192 non-air blocks. Any unloaded chunk or unsupported
block in the selection stops the export with its coordinates. Air,
cave air and void air are empty. Other states, including fluids and
blocks with properties, produce an error. Markers are per player and
world open. Wait for the result before closing the world. This
development workflow covers the local integrated Overworld with
Creative and operator level 2 or higher. A dedicated server, remote world,
launcher package and other graphics stacks are outside its verification.

### Reproduce the sky-gap course

In a fresh Creative world with seed 42, enter these commands in game.
The first two build a four-row runway and a two-row destination, with
a two-row gap at Z = 16 and 17.

```text
/fill -28 100 12 -26 100 15 minecraft:stone
/fill -28 100 18 -26 100 19 minecraft:cobblestone
/give @s minecraft:cobblestone 1
/tp @s -26.5 101 15.5 0 29.1
```

Hold the cobblestone and right-click the top face of the center front
destination block at `(-27, 100, 18)`. This places the goal at
`(-27, 101, 18)`. Return to the runway, let the player settle on it
and set the markers.

```text
/tp @s -26.5 101 12.5 5 8
/parkour pos1 -26 101 19
/parkour pos2 -28 100 12
/parkour spawn
/parkour goal -27 101 18
/parkour status
/parkour export sky-gap
```

## Load and preview

With the resource path still set, run the existing native simulator's
single-jump search, which loads the M1 JSON and steps Horizon's
controlled tick. Then replay the recorded inputs in a fresh environment.
Use a fresh witness filename for each search.

```sh
course=artifacts/courses/sky-gap.json
cargo build --locked --features horizon --bin parkour-reachability
target/debug/parkour-reachability search "$course" 128 20261107 artifacts/sky-gap-witness.json
target/debug/parkour-reachability replay artifacts/sky-gap-witness.json
```

The existing Python trainer's Gymnasium interface takes the same file
contents. With the Python environment from [Python setup](PYTHON_RL.md#setup-and-checks)
active, load and step it directly.

```sh
python - "$course" <<'PY'
from pathlib import Path
from sys import argv

from horizon_parkour import ParkourEnv

with ParkourEnv(Path(argv[1]).read_text(), max_ticks=40, fall_below_y=97) as env:
    env.reset(seed=42)
    _, _, _, _, info = env.step([0, 0, 0, 0])
    print(info)
PY
```

To preview the geometry, spawn and outlined goal with the existing
viewer, run this from a graphical session.

```sh
cargo build --locked --features viewer --bin replay-viewer
target/debug/replay-viewer --course "$course" --camera fixed
```

## Pinned API and implementation

The typed API 411 implementation in the pinned source was checked
against the generated hook signatures and their call sites. In
`game/native_hooks.rs`, `register_commands` builds the server's
command tree, and `perform_command` supplies a `NativeServerPlayer`.
The integrated server routes typed chat commands through
`game/lan_actions.rs` and `game/native_server.rs`. The acting player's
record contains feet XYZ, yaw, pitch, dimension, game mode and
permission. `Host::feedback` answers commands in chat.

`Host::level` resolves the authoritative level for the acting player.
In `game/native_level_refs.rs`, `LevelRef::height` provides the build
range, `is_loaded` checks chunk residency and `block_state` returns
the full state string or absence. The export preflights every touched
chunk and reads the bounded cuboid on the integrated server thread.
The client HUD reads the local player for display. World lifecycle
events scope markers to the integrated world's open epoch.

After the scan, a background worker sends the owned snapshot through
stdin to the course-only `parkour-export` backend. It constructs the
existing `Course`, validates and serializes it through the M1 writer,
and publishes the file with `Course::save_new`. A server tick delivers
the result to the requesting player's chat using `Host::tell`. The
Horizon lockfile and the Parkour dependency manifests are unchanged.

## Verification

The final graphical run used Fedora under WSL, Xvfb display
`127.0.0.1:94`, and Mesa Lavapipe. With the M8a0 display environment
and prepared resource copy, the exact game launch was

```sh
export HORIZON_RESOURCES="$PWD/.local/m8a0/resources-26.3"
export XDG_RUNTIME_DIR="$PWD/.local/m8a0/xvfb-runtime"
export PARKOUR_EXPORT_DIR="$PWD/artifacts/m8a/courses"
./scripts/native-client.sh launch --world Parkour-M8a-Yaw --seed 42 --creative \
  --render-distance 4 --width 960 --height 640 --control-socket "$XDG_RUNTIME_DIR/m8a.sock"
```

Vanilla build and teleport commands went through Horizon's local
control socket. X11 input placed the raised goal with a right-click
and entered every Parkour command in the graphical chat box. The game
reported missing markers, an unsafe name, an unsupported plank at its
exact cell, an unloaded chunk after teleporting away, a successful
export on return, and an existing-file conflict. Clear and status then
confirmed empty markers. An independent live block census matched all
19 exported states and their integer coordinates. There were 12 stone
blocks, seven cobblestone blocks and zero blocks at Z = 16 or 17. The
server saved feet at `(-26.5, 101, 12.5)` with yaw 5° and pitch 8°. The
landing bounds were X `[-27, -26)` and Z `[18, 19)` at feet Y = 102.
[In-game screenshot](evidence/m8a/in-game-export.png),
[command transcript and block census](evidence/m8a/in-game-transcript.json),
[exported M1 JSON](evidence/m8a/sky-gap.json).

The Rust search found a successful jump on attempt 3. Reset restored
the recorded spawn, the player had runway support on tick 2, crossed
the empty rows airborne, and landed on `(-27, 101, 18)` at tick 24.
A separate process replayed all 24 results exactly. The Python
`ParkourEnv` loaded the exported JSON and ran the same inputs through
action version 2, reaching success with reward 1.0 on tick 24. The
viewer opened the exported course with
`target/debug/replay-viewer --course artifacts/m8a/courses/sky-gap.json --camera fixed --snapshot 0 "$PWD/artifacts/m8a/viewer-sky-gap.png"`.
[Recorded headless witness](evidence/m8a/sky-gap-witness.json),
[standalone viewer screenshot](evidence/m8a/viewer-sky-gap.png).

| Command | Result |
| --- | --- |
| `./scripts/setup.sh` and `CARGO_BUILD_JOBS=6 ./scripts/native-client.sh build` | Passed. The staged Horizon lockfile matched the pinned Git object. |
| `bash -n scripts/native-client.sh` and `rustfmt --edition 2024 --config skip_children=true --check native/parkour-ai/*.rs` | Passed. |
| `./scripts/verify.sh` | Passed formatting, Clippy, tooling and 33 tests, including nine authoring tests. |
| `./scripts/verify.sh --horizon` | Passed formatting, Clippy, tooling and 69 tests. Three opt-in throughput tests were skipped. |
| `cargo test --locked --features horizon --test parkour_environment creative_export_replays_on_its_original_geometry -- --nocapture` | Passed with the committed export and recorded inputs. |
| `target/debug/parkour-reachability search artifacts/m8a/courses/sky-gap.json 128 20261107 artifacts/m8a/sky-gap-witness.json` and `target/debug/parkour-reachability replay artifacts/m8a/sky-gap-witness.json` | Search and exact replay passed. |
| `cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings` and `cargo test --locked --features viewer --bin replay-viewer` | Passed, including eight viewer tests. |
| `uv lock --check`, `maturin build --locked --interpreter "$PWD/.venv/bin/python" --out artifacts/m8a/wheels`, and `./scripts/verify-python.sh --ppo` | Lock check and wheel build passed. With the fresh wheel extracted on `PYTHONPATH` and Python's libdir on `LD_LIBRARY_PATH`, the native fault test, 13 Python tests and 31 PPO regression tests passed. |
| `./scripts/benchmark.sh 1 1` and `target/debug/parkour-benchmark check benchmark/m5b2-v1` | The existing baseline reproduced its fixed trace and passed player isolation. The frozen check validated 1,140 cases, 200 witnesses and the perturbation sample. |

The suites used `RUST_TEST_THREADS=1` and `CARGO_BUILD_JOBS=4`. The
original Horizon checkout was clean at the pin. Frozen benchmark,
experiment and fixture paths matched `18a00f5`, and experiment and
baseline resource checksums matched. The baseline used the existing
executable with unverified build provenance. The first automated authoring
pass used a malformed goal with an occupied cell above it and received
the obstruction error before the expected missing-support error. The
test now isolates missing support. The first graphical harness queried
the wrong JSON field for the crosshair hit, which was corrected before
the successful runs. The software adapter warning was expected on
Lavapipe.
