# M8c2 — Launch and monitor PPO in Horizon Creative

The staged Parkour AI client can start a new external PPO run, inspect
durable status, request a safe stop and browse saved evaluations from the
local Creative Overworld. A training process keeps its own Linux session
and output directory when the game exits.

## Setup and commands

From the repository root, use Rust 1.99.1 and the full prepared
Minecraft 26.3 resources. The native build stages Horizon
`41f822b659789780f58d32c63ddfb6887ea1b8bf`.
[Resource setup](HORIZON_INTEGRATION.md#resources-and-commands).

```sh
export HORIZON_RESOURCES=/absolute/path/to/prepared/horizon-client/26.3
./scripts/setup.sh
uv sync --locked --no-install-project --group ppo
. .venv/bin/activate
maturin develop --release --locked
./scripts/native-client.sh build
./scripts/native-client.sh launch --world Parkour-M8c2 --seed 42 --creative --render-distance 4
```

Use the integrated owner with Creative and Allow Commands enabled.
Build the chosen course at its original coordinates. The
[six-jump world commands](M8C1_TRAINING_HISTORY.md#build-and-open-the-six-jump-experiment)
reproduce the six-jump geometry. The ceiling course has starting and
landing blocks at `(0,63,0)`, `(0,63,5)` and `(0,63,8)` and a stone roof
from `(-2,66,-2)` to `(2,66,10)`, inclusive. It uses the same initial
feet position and view angles as six-jump. The game checks loaded blocks
and required air in the preset's declared region. If it reports an
unloaded cell, move near the course and wait for chunks to load. If it
reports a mismatch, correct the indicated block and retry. The trainer
uses the exact verified fixture, including its spawn and goal. Exported
M1 files can still be loaded headlessly but have no in-game training
preset until their training configuration is verified and allowlisted.

| Preset | Course and configuration | Stop training at the first limit |
| --- | --- | --- |
| `six-jump` | Verified six-jump fixture, archived seed, PPO/reward settings and 15 sampled attempts per evaluation | 600 seconds or 1,048,576 environment ticks |
| `ceiling-two-jump` | Verified low-ceiling fixture and its archived settings | 600 seconds or 1,048,576 environment ticks |
| `six-jump-smoke` | Same six-jump course, seed, PPO and reward settings, 3 sampled attempts per evaluation and evaluation every 16,384 optimized ticks | 60 seconds or 262,144 environment ticks |

All three start fresh policies. Standard presets evaluate every 131,072
optimized ticks or 300 seconds. Initialization and periodic evaluations
count toward the time limit. Final evaluation and report writing can finish
after either limit. Use the smoke preset for the verification below.

```text
/parkour train presets
/parkour train start six-jump-smoke
/parkour train status
/parkour train logs
/parkour runs refresh
/parkour runs list
/parkour runs snapshots RUN
/parkour runs play RUN latest
/parkour replay pause
/parkour replay stop
/parkour train stop
/parkour train status
/parkour runs refresh
/parkour runs play RUN final
/parkour runs report RUN
```

Use the `horizon-…` ID printed by the start and status commands in place of
`RUN`. Wait for the index-ready message after refreshing. The owner can
refresh the eight most recent managed runs and the existing offline index
without closing the world. The offline index at
`$PARKOUR_EXPERIMENT_DIR/parkour-runs.json` is optional and remains
read-only from the game. Use the existing [offline indexer](M8C1_TRAINING_HISTORY.md)
for a curated archive of older runs. To index managed runs alongside old
archives, use a common root above both directories, such as `artifacts`.
The detached worker generates the usual `report.html` when it exits.

`train status` reads the latest run and prints its recorded elapsed time,
native environment ticks, best route progress, latest mean training reward
over a window with completed episodes, evaluation completion counts and
rates, latest verified checkpoint and latest complete replay. It also
prints the heartbeat's age and the reward's source tick and age. Each
status request takes a new sample. Older values in chat are the sample
from the corresponding request. The completion counts are fixed-seed
evaluations at the printed policy step. The log command prints the log
path and a bounded tail. Missing metrics remain unavailable until flushed.

## Process and replay boundaries

The staged build adds an owner bit based on the integrated server's owner
UUID and the in-memory connection's full address. API 411 exposes only
the IP in the command event, so it cannot distinguish the memory
transport from a loopback network connection by itself. The small patch
applies only to the staged copy and is compiled with the native mod.
The command handler also checks operator level 4, Creative, the
Overworld and the current integrated world epoch. Remote guests and
other local seats cannot run the training commands or request a managed
manifest. The control socket, when enabled, has the game's existing
local owner-console authority.

The game validates the preset's fixture fingerprint and live geometry
using the M8b validator. A background thread calls a fixed repository
helper through the repository Python environment with the preset token and
fingerprint. The helper uses the existing overnight launch, configuration
parser, worker, stop and report interfaces. It verifies the exact course
bytes that the worker receives. The launcher creates a unique
`artifacts/horizon-training/run-*` directory. A serialized control
transaction publishes the latest directory name in `.local/m8c2-training`
before launch. The independent worker inherits a per-run lock and a
checkout-level managed-worker lock. That second lock prevents another
managed launch even if the output directory disappears while the worker
is active. Other CLI runs in their own output roots remain independent.

No PID is used for liveness or stopping. Closing or killing Horizon
leaves a launched worker running. Reopening any matching local Creative
world recovers the latest run from disk. Stop requests create a marker
for the active run, and the worker checks it at rollout boundaries and
during collection. It keeps completed updates, discards any partial
rollout, and writes the final evaluation and report. Wait for **Worker
inactive** before starting another run. If the lock is free and a
nonterminal heartbeat remains, the run reports **interrupted**. Exceptions
reported by the worker show **failed**. A missing directory is reported
explicitly. Keep the control directory and run folders in place while a
worker runs. A damaged or removed control directory can lose local
tracking. The terminal command `./scripts/overnight.sh status RUN_PATH`
can still inspect a surviving run directory.

Browser refresh reads only the bounded managed history and the archived
manifest on a worker, at the owner's request. The managed index reuses
the M8c1 heartbeat cutoff, evaluation journals and checkpoint checksums.
The mod additionally validates managed M7 traces before exposing them.
Selection rechecks the artifact fingerprints and the live geometry.
Training writes files independently of the read-only ghost renderer,
and playing or clearing a replay has no effect on training.

Keep Windows awake and WSL running. Host sleep suspends progress and can
affect elapsed budgets. Windows restart, WSL shutdown or termination and
an OS crash can interrupt the worker. Horizon, its terminal and Codex
can close independently. In-game start creates a fresh policy. The
existing CLI resume creates a new run with checkpoint policy and Adam
state, fresh native episodes and new RNG streams. It requires matching
recorded provenance. Archives created before the launcher changed
require their original recorded source for the existing strict resume
check. See the [overnight runner workflow](SIX_JUMP_OVERNIGHT.md).

## Graphical verification

Verified in Fedora on WSL with the Vulkan software adapter (Mesa
Lavapipe), authenticated Xvfb on `127.0.0.1:96` and a 960 × 640 window.
The harness started two client processes in succession against the same
saved world and issued the launch, duplicate launch, status, log, replay
and stop requests through X11 keyboard input into chat. Use the
[M8c1 Xvfb setup](M8C1_TRAINING_HISTORY.md#graphical-verification) with
display 96, Xvfb screen 0 at 1024 × 768 × 24, and a fresh Xauthority
file. With that display available, run from the repository root.

```sh
export HORIZON_RESOURCES="$PWD/.local/m8a0/resources-26.3"
export XDG_RUNTIME_DIR="$PWD/.local/m8a0/xvfb-runtime"
export PARKOUR_EXPERIMENT_DIR="$PWD/artifacts"
export PARKOUR_EXPORT_DIR="$PWD/artifacts/m8c2/courses"
export HORIZON_TELEMETRY_URL=off HORIZON_NO_DISCORD=1
python tests/graphics/m8c2.py "$XDG_RUNTIME_DIR/m8c2.sock" artifacts/m8c2/graphics
```

The test used only the `six-jump-smoke` preset. It rejected an unknown
path-like preset, the ceiling preset on the six-jump world, an extra
stone block in required air, Survival mode and a duplicate start.
The duplicate left the run directory count unchanged.

| Observation | Result |
| --- | --- |
| Live training status | At 16,384 environment ticks, 24.9% best route progress, mean reward −0.045, heartbeat age 0.3 seconds and completed evaluation at step 16,384. |
| Live snapshot discovery and replay | Refresh exposed steps 0 and 16,384 alongside the archived runs. The latter ghost matched the recorded spawn and tick-1 pose. Keyboard movement moved the real player during playback and training. |
| Game exit and recovery | The first client exited at 20,480 ticks. The worker advanced to 22,528 ticks with the game closed. A new client recovered the same running experiment at 26,624 ticks. |
| Cooperative stop | Stopped at 28,840 applied ticks in 22.4 seconds. The worker retained 28,672 optimized ticks and discarded the 168-tick partial rollout. The last ZIP, durable metrics, final evaluation and HTML report were present. Refresh found the final ghost at step 28,672. The worker released its lock. |

The experiment ID was `horizon-20261107t173315-679706z-2r_7ozy4` and its
directory was `artifacts/horizon-training/run-20261107T173315.679706Z-2r_7ozy4`.
The sampled and greedy completion rates were both zero within this
smoke budget. [Live status](evidence/m8c2/live-training.png),
[recorded ghost](evidence/m8c2/training-replay.png),
[command transcript](evidence/m8c2/in-game-transcript.json).

The archive regression used the same graphical stack and an independent
fresh world. Start this client in one terminal and run the harness in a
second terminal with the same environment. Choose an empty export directory
if rerunning the test.

```sh
./scripts/native-client.sh launch --world Parkour-M8c2-Archive-Review --seed 42 --creative \
  --render-distance 4 --width 960 --height 640 --control-socket "$XDG_RUNTIME_DIR/m8c2-regression.sock"
python tests/graphics/m8c1.py "$XDG_RUNTIME_DIR/m8c2-regression.sock" \
  "$PARKOUR_EXPERIMENT_DIR" artifacts/m8c2/regression
```

The archive regression matched the six-jump history metrics and recorded
poses for the early fall at tick 110, intermediate fall at tick 61 and
final success at tick 74. The player retained independent movement.
A fresh M8a export matched the original eight blocks, spawn and goal.
[Archive regression transcript](evidence/m8c2/archive-regression-transcript.json).

## Automated verification and integrity

Used Rust 1.99.1, Python 3.12.14, the prepared Minecraft 26.3 resource
bundle, `RUST_TEST_THREADS=1` and `CARGO_BUILD_JOBS=4`. The Python and
graphical checks used the rebuilt wheel extracted onto `PYTHONPATH` and
the interpreter's library directory on `LD_LIBRARY_PATH`.

| Command | Result |
| --- | --- |
| `./scripts/setup.sh`, `./scripts/verify.sh`, `./scripts/verify.sh --horizon` | Passed. 33 default and 69 Horizon tests. Three opt-in throughput tests were skipped. |
| `bash -n scripts/native-client.sh`, `rustfmt --edition 2024 --config skip_children=true --check native/parkour-ai/*.rs` | Passed. |
| `./scripts/native-client.sh build`, `./scripts/native-client.sh test` | Passed, including 11 native tests for parsing, geometry, archive and playback validation. |
| `.venv/bin/python -m py_compile scripts/{horizon_training,index_runs,overnight}.py tests/graphics/m8c2.py` and `.venv/bin/python -m unittest discover -s tests/archive -v` | Passed. 10 tests covered detached lock handoff, duplicate rejection, recovery, safe stopping, missing directories, invalid metadata, partial reward rows and checkpoint/replay validation. |
| `cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings`, `cargo test --locked --features viewer --bin replay-viewer` | Passed, including eight viewer tests. |
| `uv lock --check`, `maturin build --locked --interpreter "$PWD/.venv/bin/python" --out artifacts/m8c2/wheels`, `./scripts/verify-python.sh --ppo` | Passed. One native fault test, 13 Python tests and 31 PPO tests, including the existing bounded optimizer test. |
| `cargo build --locked --features horizon --bin parkour-benchmark`, `./scripts/benchmark.sh 1 1`, `target/debug/parkour-benchmark check benchmark/m5b2-v1` | Passed. The existing baseline binary reproduced its 64-tick episode and independent-player check. Its build provenance was outside this check. The frozen verifier checked 1,140 cases, 200 witnesses and their perturbation sample. |

The archive SHA-256 check covered 523 files and the existing M8c1
index separately. The original Horizon checkout remained clean at the
pin and its lockfile matched the staged lockfile. The tracked benchmark,
experiment and fixture paths matched `6729540`. The tracked experiment
checksums and prepared resources matched their existing checksum lists.

```sh
find artifacts/six-jump artifacts/ceiling-smoke.I3PvbU experiments benchmark \
  -type f -print0 | sort -z | xargs -0 sha256sum > artifacts/m8c2/archive-before.sha256
sha256sum artifacts/parkour-runs.json > artifacts/m8c2/index-before.sha256
# After verification
sha256sum -c artifacts/m8c2/archive-before.sha256
sha256sum -c artifacts/m8c2/index-before.sha256
git diff --exit-code 6729540 -- benchmark experiments fixtures
git -C ../horizon rev-parse HEAD
git -C ../horizon status --porcelain=v1 --untracked-files=all
cmp ../horizon/Cargo.lock .local/m8a0/horizon-41f822b659789780f58d32c63ddfb6887ea1b8bf/Cargo.lock
for list in experiments/*/SHA256SUMS; do
  (cd "${list%/*}" && sha256sum -c SHA256SUMS)
done
(cd .local/m8a0/resources-26.3 && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
```
