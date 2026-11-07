# M8b — Watch archived attempts in Horizon Creative

The user accepted M8b against `b35d720eaf9b8f0d318032667abcd2cee47c8cd5`
on the [graphical evidence](#graphical-evidence) and [verification](#verification)
below. The M6b4 T31 ghost landed successfully at tick 26 and the T08
ghost fell at tick 32. Both matched the stored poses and exact live
course blocks and air. The player retained Creative movement, and a
fresh M8a export succeeded in the same client.

The verified path used an integrated Creative world and saved M1/M7
pairs at their original coordinates. Legacy traces can lack velocity,
ground contact or checkpoint metadata. The ghost uses the archived yaw
when present and the course's initial yaw and pitch as the legacy
orientation. Replay availability depends on loaded and matching geometry.
The checks used the original Horizon pin
`41f822b659789780f58d32c63ddfb6887ea1b8bf`.

The Parkour AI native mod draws a cyan-tinted Steve model labeled **REPLAY
GHOST** in the local Creative Overworld. The live player keeps the normal
camera, movement and controls. The same HUD shows the live player's XYZ
and the selected replay's name, checkpoint or tick count, cursor,
playback state, final native outcome, and recorded ground and velocity
telemetry. Missing fields read **unavailable**.

## Build, export and record

From the repository root, set the prepared 26.3 resource path, build the
staged native client and open a local Creative world.

```sh
export HORIZON_RESOURCES=/absolute/path/to/prepared/horizon-client/26.3
./scripts/setup.sh
CARGO_BUILD_JOBS=4 ./scripts/native-client.sh build
./scripts/native-client.sh launch --world Parkour-Courses --seed 42 --creative --render-distance 4
```

Build a course from stone and cobblestone. Mark its exact absolute
coordinates with `/parkour pos1`, `pos2`, `spawn` and `goal`, then
run `/parkour export NAME`. The default output is
`artifacts/courses/NAME.json`. The sky-gap example includes exact build
and export commands. [M8a course authoring](M8A_COURSE_AUTHORING.md).

Use the exported M1 file as the headless course definition. For example,
the following offline evaluation records a greedy attempt from the saved
M6b4 action-v1, observation-v1 checkpoint on the M8a sky-gap export.
It uses the existing `ParkourBatch` and PPO evaluator and writes one
existing-format M7 episode. Activate the prepared PPO environment first.
The seed and fall threshold are evaluation settings. Use a threshold
below the course's lowest landing surface.
[Python environment setup](PYTHON_RL.md#setup-and-checks).

```sh
. .venv/bin/activate
export PARKOUR_REPLAY_DIR="$PWD/artifacts/replays"
course=artifacts/courses/sky-gap.json
checkpoint=experiments/m6b4-evidence/training/checkpoints/000393216.zip
python - "$course" "$checkpoint" "$PARKOUR_REPLAY_DIR" <<'PY'
from contextlib import closing
import json
from pathlib import Path
import sys

from stable_baselines3 import PPO
from horizon_parkour import ParkourBatch
from horizon_parkour.ppo import evaluate_policy

course, checkpoint, directory = map(Path, sys.argv[1:])
definition = course.read_text()
course_id = json.loads(definition)["id"]
model = PPO.load(checkpoint, device="cpu")
rows = []
with closing(ParkourBatch([definition], max_ticks=40, fall_below_y=97,
                          track_position=True, track_movement=True)) as batch:
    evaluate_policy(model, batch, [course_id], 42, True, trace_rows=rows)

def frame(obs, info, action=None):
    return dict(tick=int(info["tick"][0]), position=info["position"][0].tolist(),
                yaw=float(info["yaw"][0]), status=str(info["status"][0]),
                grounded=bool(obs[0, 3]), velocity=info["velocity"][0].tolist(),
                jumped=bool(info["jumped"][0]), action=action)

frames = [frame(*rows[0])]
frames += [frame(obs, info, actions[0].tolist()) for actions, _, obs, _, info in rows[1:]]
directory.mkdir(parents=True, exist_ok=True)
(directory / "sky-gap-eval.course.json").write_text(definition)
(directory / "sky-gap-eval.json").write_text(json.dumps(dict(
    course=course_id, action_version=1, frames=frames,
    checkpoint=checkpoint.name, model_ticks=model.num_timesteps,
), allow_nan=False) + "\n")
PY
```

An existing [overnight PPO run](SIX_JUMP_OVERNIGHT.md) already supplies
`course.json` and M7 episodes under `replays/`. Copy the original
course and any complete retained training or evaluation attempt to the
two filenames below. The run's `replays.jsonl` links each attempt ID
to its trace, role and metadata. If useful, copy the row's
`checkpoint`, `model_ticks`, `trained_ticks` or `env_ticks` fields
into the copied episode's top-level JSON object. Some training
attempts span optimizer updates and have only an environment tick
count. Compressed M7 archive comparisons store one JSON object per
line. Extract the matching complete episode first, as in the
[M7 examples](M7A_REPLAY.md#verification-record). The older M6a6
movement archive stores `initial` and `steps` separately. To stage one
of those episodes, combine `[initial, *steps]` into `frames` under the
same course ID, as the M7 viewer does.

## Select and watch

Keep the exact course alongside the recording. The names are local
aliases and may differ from the course ID. The client expects both
files directly under `PARKOUR_REPLAY_DIR`, which defaults to
`artifacts/replays/`.

| File | Contents |
| --- | --- |
| `NAME.course.json` | Original M1 course with ID, blocks, spawn and goal |
| `NAME.json` | One complete M7 episode with `course` and `frames`, optionally with checkpoint metadata |

Names use 1–64 characters and match `[a-z0-9][a-z0-9_-]*`. The
directory listing checks at most 256 entries, sorts matching pairs
and shows their names. Each file is limited to 4 MiB. Both files must
be regular files with one link. A name cannot select a path or a
symlink. Files are read when selected, so staged pairs can be added
while the game is open.

Return to the same Creative course with the replay directory set.
Run these commands in graphical chat. The watching process needs the
native binary and prepared Horizon assets.

| Command | Effect |
| --- | --- |
| `/parkour replay list` | List available replay pairs |
| `/parkour replay load NAME` | Validate the recording and the world, then show the ghost paused at tick 0 |
| `/parkour replay play` | Check geometry and advance one recorded state per client tick, targeting 20 ticks per second. At the terminal tick, play restarts from tick 0 |
| `/parkour replay pause` | Hold the selected state |
| `/parkour replay step` | Pause and advance exactly one sample, holding at the terminal sample |
| `/parkour replay reset` | Return to tick 0 and pause |
| `/parkour replay stop` | Clear the replay and hide the ghost |

The ghost stays in its final recorded pose until another command.
While it plays, move or fly around the course as usual. The mod
shows discrete poses, so slow rendering can display fewer visual
frames than client ticks. F1 hides the HUD.

## Geometry and native API

Load compares the trace's course ID and tick-zero feet and yaw with the
supplied M1 file. It then compares every cell of a bounded world
cuboid against the M1 geometry using the integrated server's
`LevelRef::is_loaded` and `block_state`. The cuboid encloses all course
blocks, the air above the goal, and the recorded feet path expanded
to standing clearance and the layer below the feet. The scanned Y
interval is clipped to the build height. The volume must fit within
64 blocks per axis and 16,384 cells. An unlisted cell must be air.
An unexpected state reports its coordinates, expected state and
actual state. Keep the original companion course with legacy traces,
which identify their course by ID. All recorded positions remain in
their original XYZ coordinates.

Play rechecks the cuboid. A committed block change in that cuboid or
chunk unload clears the replay. State is scoped to the integrated
world open. Leaving the Overworld hides and pauses the ghost.
The development workflow covers local Creative with commands enabled
on Linux/WSL and prepared Minecraft 26.3 resources.

Horizon API 411 at `41f822b659789780f58d32c63ddfb6887ea1b8bf`
exposes `Hooks::world_submit` and `NativeWorldDraw` in
`game/native_world_draw.rs`. The canvas carries a
`BlockEntityDraw` pose stack independently of any source block.
`Host::bake_layer` loads `minecraft:player#main`, and
`Host::draw_model_part` submits its textured quads to Horizon's
ordinary depth-tested entity pipeline with a cyan tint.
`NativeWorldDraw::translate_world` subtracts the camera in f64
before conversion to render precision. The standing model transform
matches M7 and applies Minecraft yaw and the course spawn pitch.
Recorded yaw overrides fixed course yaw on frames that carry it.
The depth-tested name tag uses `Hooks::world_primitives`.
`Hooks::client_tick_post` advances the replay cursor.

The cursor reads immutable samples. The drawing hook emits model
geometry and the label. The integrated server reads blocks and sends
chat feedback. The ghost uses the standing model pose.
M7a/M7b fixed-look traces and newer heading-aware traces are
supported. Pitch stays fixed at the M1 spawn pitch. The staged build
uses the same M1 and M7 parsers as the project, with Serde's
`float_roundtrip` feature enabled for exact decimal-to-f64 parsing.

## Reproduce the two archived examples

Stage the original T31 success and T08 failure from the M6b4 final
evaluation. The only additions to these copies are checkpoint metadata.

```sh
export PARKOUR_REPLAY_DIR="$PWD/artifacts/m8b/replays"
python3 - "$PARKOUR_REPLAY_DIR" <<'PY'
import json
from pathlib import Path
from shutil import copyfile
import sys

archive = Path("experiments/m6b4-evidence")
directory = Path(sys.argv[1])
directory.mkdir(parents=True, exist_ok=True)
step = json.loads((archive / "after/protocol.json").read_text())["step"]
for name in ("success", "failure"):
    copyfile(archive / f"replay/{name}-course.json", directory / f"{name}.course.json")
    episode = json.loads((archive / f"replay/{name}-episode.json").read_text())
    episode.update(checkpoint=f"{step:09d}.zip", model_ticks=step)
    (directory / f"{name}.json").write_text(json.dumps(episode) + "\n")
PY
```

For graphical verification, start the authenticated Xvfb and Mesa
Lavapipe display from the M8a0 recipe. The observed run used display
`127.0.0.1:94` and a 960 × 640 window. [Xvfb setup](M8A0_NATIVE_MOD.md#verification).

```sh
export HORIZON_RESOURCES="$PWD/.local/m8a0/resources-26.3"
export XDG_RUNTIME_DIR="$PWD/.local/m8a0/xvfb-runtime"
export PARKOUR_EXPORT_DIR="$PWD/artifacts/m8b/courses"
install -d -m 700 "$XDG_RUNTIME_DIR"
./scripts/native-client.sh launch --world Parkour-M8b-Ghosts --seed 42 --creative \
  --render-distance 4 --width 960 --height 640 --control-socket "$XDG_RUNTIME_DIR/m8b.sock"
```

In this fresh test world, use the first block of commands to clear
terrain and create two viewing ledges outside the replay volume.
Run it again between the two examples. Build just one layout at a time
because the recordings share absolute coordinates.

```text
/tp @s 10.5 99 3.5
/time set noon
/fill -7 54 -7 12 95 17 minecraft:air
/fill 5 63 -2 8 63 11 minecraft:polished_andesite
/fill 2 58 3 5 58 8 minecraft:polished_andesite
```

T31 success

```text
/fill 0 63 0 4 63 2 minecraft:stone
/fill -1 63 7 3 63 8 minecraft:cobblestone
/tp @s 6.5 64 4.5 85.643025 4.560759
/parkour replay list
/parkour replay load success
/parkour replay play
```

T08 failure

```text
/fill 0 63 0 0 63 1 minecraft:stone
/fill -2 63 6 0 63 10 minecraft:cobblestone
/tp @s 5.5 64 6.5 105.255119 15.863390
/parkour replay load failure
/parkour replay play
```

For the T08 terminal sample, view from the lower ledge with
`/tp @s 3.5 59 5.5 90 2.245743`. The ghost holds its last airborne
pose. For T31's landing, view from the upper ledge with
`/tp @s 5.5 64 6.5 78.418268 10.550586`.

## Graphical evidence

Both M6b4 recordings start at feet `(0.5, 64, 0.5)`, yaw 0° and pitch
0°. The graphical client's block census matched all 25 T31 blocks
and all 17 T08 blocks, and the mod validated air throughout each replay
volume. In-game step replies matched the stored XYZ and orientation at
every tick, including both tick-zero states. Reset restored that pose.
Continuous play reached the same terminal sample and held it. Playing
again restarted from tick 0. Pausing mid-attempt and stepping resumed
from the held tick. X11 keyboard input moved the Creative player
independently of the ghost.

| Archive | Observed in Horizon |
| --- | --- |
| M6b4 T31 greedy | Crossed in midair at tick 19. Landed grounded on cobblestone at `(1.4567592134186715, 64.0, 7.331562414359484)` at tick 26. Native outcome `success`. |
| M6b4 T08 greedy | Dropped below landing height while still short of Z = 6. Fell to `(0.4409223554021454, 59.59563273362987, 5.50264813828794)` at tick 32. Native outcome `fell`. |

[Spawn](evidence/m8b/success-spawn.png), [T31 crossing](evidence/m8b/success-crossing.png),
[T31 landing](evidence/m8b/success-terminal.png),
[T08 shortfall](evidence/m8b/failure-miss.png),
[T08 terminal](evidence/m8b/failure-terminal.png).

The in-game chat rejected traversal, the wrong course, and a stone
block in required air. Adding the block during an active session
cleared the replay. After both examples, the same client marked a
fresh six-block selection, exported the exact blocks, spawn and
goal, and cleared its authoring markers.
[In-game commands, block census and pose checks](evidence/m8b/in-game-transcript.json).

A second launch loaded the documented offline evaluation on the
exported sky-gap course and verified negative coordinates and the 5°
yaw and 8° pitch. It also loaded the locally archived ceiling-course
training attempt `train-00000014` and sampled evaluation attempt
`eval-000000002048-sampled-00`. The first five steps of each matched
the stored coordinates and changing yaw, including +45° and −45°.
[Sky-gap in-game pose](evidence/m8b/sky-gap-pose.png).

## Verification

Verified on Fedora under WSL with Rust 1.99.1, Python 3.12.14, the
prepared 26.3 bundle, `RUST_TEST_THREADS=1` and `CARGO_BUILD_JOBS=4`.
The graphical client used Mesa's Vulkan software adapter.

| Command | Result |
| --- | --- |
| `./scripts/setup.sh`, `bash -n scripts/native-client.sh`, and `rustfmt --edition 2024 --config skip_children=true --check native/parkour-ai/*.rs` | Passed. |
| `./scripts/native-client.sh build` and `./scripts/native-client.sh test` | Built the staged client and passed seven M8b tests for file safety, legacy and heading-aware traces, exact f64 values, M1 geometry, cursor controls, draw state, and missing telemetry. The staged lockfile matched the pin. |
| `./scripts/verify.sh` and `./scripts/verify.sh --horizon` | Passed formatting, Clippy and tooling checks, with 33 default and 69 Horizon tests. Three opt-in throughput tests were skipped. |
| `cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings` and `cargo test --locked --features viewer --bin replay-viewer` | Passed, including all eight M7 viewer tests. |
| `uv lock --check` and `maturin build --locked --interpreter "$PWD/.venv/bin/python" --out artifacts/m8b/wheels` | Passed. |
| `./scripts/verify-python.sh` with the new wheel extracted onto `PYTHONPATH` and Python's library directory on `LD_LIBRARY_PATH` | Passed Clippy, one native fault test and 13 Python tests. |
| PPO regression discovery filtered as below | 30 passed. The optimizer training smoke test was excluded. |
| `./scripts/benchmark.sh 1 1` and `target/debug/parkour-benchmark check benchmark/m5b2-v1` | The existing baseline reproduced its 64-tick trace and player isolation. Frozen benchmark verification covered 1,140 cases, 200 witnesses and their perturbation sample. The baseline binary's build provenance was outside the check. |
| `git diff --exit-code bdf3bad -- benchmark experiments fixtures`, `sha256sum -c SHA256SUMS` for each experiment manifest, and `sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt` in the resource directory | Passed. Both Git working trees were clean and the original Horizon checkout was at the pin. |

Run the PPO subset with the same Python and resource environment as
`verify-python.sh`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python - <<'PY'
import unittest

def without_training(suite):
    for entry in suite:
        if isinstance(entry, unittest.TestSuite):
            yield from without_training(entry)
        elif entry._testMethodName != "test_ppo_training_checkpoint_and_seeded_evaluation":
            yield entry

suite = unittest.defaultTestLoader.discover("tests/ppo")
result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(without_training(suite)))
raise SystemExit(not result.wasSuccessful())
PY
```

The first setup attempt resolved a stale toolchain path. Verification
used the existing Rust 1.99.1 installation under
`.local/m8a0/toolchain/`. Initial builds exposed a missing closure
capture and mismatches with the pinned Rust and Horizon APIs
(`Once` construction and the dimension enum). A missing test closure
annotation also surfaced. The corrected build and tests passed. During the graphical check, the export harness initially
waited for the progress line after the saved-path reply had already
arrived. A follow-up read the success reply and compared all six
exported blocks and both markers.
