# M8c3 — Train a Creative course and loop the best recorded attempt

The workflow below still applies. See [M9a](M9A_CONTROLS_REWARDS.md) for the
current default controls, observation and rewards. This page records the
original M8c3 training contract and evidence.

## Launch and use

Prepare the full Minecraft 26.3 resources and install Rust 1.99.1.
Run these commands from the project root with the Rust tools on `PATH`.
The build stages the pinned Horizon
`41f822b659789780f58d32c63ddfb6887ea1b8bf` in `.local/m8a0`.
[Resource setup](HORIZON_INTEGRATION.md#resources-and-commands).

```sh
export HORIZON_RESOURCES=/absolute/path/to/prepared/horizon-client/26.3
./scripts/setup.sh
uv sync --locked --no-install-project --group ppo
. .venv/bin/activate
maturin develop --release --locked
./scripts/native-client.sh build
./scripts/native-client.sh launch --world Parkour-Custom --seed 42 --creative --render-distance 4
```

In the integrated Overworld, enable Allow Commands and use the Creative
owner seat. Build a course from stone and cobblestone. Mark opposite
corners with `/parkour pos1 X Y Z` and `/parkour pos2 X Y Z`, stand on the
starting block facing the desired direction, and enter `/parkour spawn`.
Mark the goal block with `/parkour goal X Y Z` and wait for the save
confirmation after export. [Course authoring details](M8A_COURSE_AUTHORING.md).

```text
/parkour export my-course
/parkour train start my-course
/parkour best loop
/parkour best status
/parkour train status
/parkour train stop
/parkour best stop
```

Use the experiment ID printed in chat to find the run in
`artifacts/horizon-training` or the `/parkour runs` browser after
`/parkour runs refresh`. Exports go to `artifacts/courses` unless
`PARKOUR_EXPORT_DIR` is set. Preset names retain precedence in
`train start NAME`. To train on an export named like a preset, use
`/parkour train start custom NAME`.

With the loop off, the HUD follows the latest managed experiment.
`best loop` attaches the ghost and HUD to that experiment until stopped,
replaced by manual replay, or the world closes. On reopening the course world,
the HUD recovers the latest run automatically. Use `/parkour best loop`
to recover its ghost. `train stop` requests cooperative worker shutdown.
The current ghost continues looping until `best stop`, manual playback,
or world closure. See the existing `train logs` and `train status`
controls for failures and finalization. The worker runs in an independent
Linux session, with a 600-second or 1,048,576-environment-tick limit for
managed custom launches. [Process and recovery details](M8C2_TRAINING_CONTROLS.md#process-and-replay-boundaries).

The external runner also accepts a bounded custom launch. This example
uses a checked-in M1 course and a short budget.

```sh
./scripts/overnight.sh start --course-file fixtures/courses/diagonal-jump.json \
  --seconds 20 --steps 12288 --eval-samples 2 --root artifacts/custom-smoke
./scripts/overnight.sh status /absolute/path/to/the/run-directory
```

CLI runs in separate output roots are independent of the in-game managed
worker. For custom runs, use `--finish-reward`, `--progress-reward`,
`--fell-reward`, `--timeout-reward` and `--episode-ticks` to configure the
reward and timeout. The in-game command uses fixed defaults.

## Choose a live ghost mode

| Command | Playback |
| --- | --- |
| `/parkour best loop` | Loop the best training attempt and switch to a better one at the replay boundary. |
| `/parkour latest loop` | Loop the newest completed training attempt. At the boundary, adopt the newest attempt available then. |
| `/parkour latest swarm loop` | Start with the latest completed attempt. While it plays, queue every newer attempt. At the boundary, start the entire queued batch together from tick zero. |

The commands switch between modes. Use `/parkour latest status` to see the active
mode and `/parkour latest stop` to clear it. The `best status` and `best stop`
commands also work for the active mode. Each command attaches to the latest
managed experiment when selected. Re-select the mode to attach to a later
experiment.

The swarm HUD shows the visible ghost count, playback tick and queued count.
Shorter attempts hold their final pose until the longest finishes. The current
batch loops while the queue is empty. World
geometry and loaded chunks still determine which poses can display. A swarm
attempt that fails live geometry validation remains queued for a later check.

New in-game training runs save a replay for every completed training episode.
That uses more disk space than saving selected attempts. Use `--record-attempts`
to enable the feed for an external CLI launch. Older runs can still use Best
Loop or their archived snapshots. Latest and Swarm require a run with the feed.

The Windows graphical regression published three attempts during a single
swarm replay and observed all three start the next batch at tick zero. It also
verified that Latest adopted only the newest attempt and that switching back
to Best recovered the original ranked replay.

## Course, reward and observation contract

Start verifies the export name, file identity, exact block states, required
air and spawn clearance in the loaded world. The helper rechecks the exact
file SHA-256 and preflights the native environment, including the standing
hitbox. It freezes the complete original bytes in `course.json` and stores
both the full course SHA-256 and the geometry SHA-256 in `config.json` and
`provenance.json`. The geometry hash uses the same sorted absolute block
positions, materials and goal encoding as the frozen benchmark. The full
course hash also covers the spawn, yaw, pitch and identity.

Every slot resets to the original M1 spawn and runs the full course. The
worker uses Horizon's controlled tick, native termination and action v3
with the existing discrete look choices. Observation v3 uses the native
observation and the three relative goal-center coordinates divided by
eight and clipped to `[-1, 1]`. Custom courses have no ordered platform
indices, checkpoint rewards, checkpoint resets or scripted actions.

| Reward `m1_goal_distance_v1` | Default and condition |
| --- | --- |
| Finish | +10 on native airborne landing success on the goal |
| Fall | −0.2 below four blocks beneath the lowest placed block or spawn, whichever is lower |
| Timeout | −0.2 at 600 ticks, configurable up to 1,200 ticks with the CLI |
| Progress | Up to +0.1 per episode, proportional to improvements in normalized grounded distance, or zero with `--progress-reward 0` |

Distance is Euclidean from the feet to the nearest point of the goal
landing rectangle at goal-top Y. The start distance is the denominator.
Only grounded poses that reduce the closest distance earn progress.
Incomplete runs are capped at 99 percent, including a walk onto the
goal without the required native landing. A start on the goal plane at
zero distance earns shaping only through the native completion reward.
Oscillation and repeated contact leave the closest-distance record
unchanged. The metric can plateau or mislead on winding courses and
courses that initially lead away from the goal. It is a local learning
signal, with no path planning or guarantee of learning a route.

The trainer supports the M8a export limits of 8,192 blocks, 64 blocks per
axis and 16,384 cells in the block box. M1 stores placed blocks and
treats unlisted cells as air. The original authoring selection bounds
are absent from M1. The live check covers the block bounding box and
additional spawn, goal and swept replay clearance. Keep the relevant
chunks loaded. A block change in validated space or an unloaded chunk
clears the affected ghost until the recording can be validated again.

## Recording and playback

The existing rollout already captures each actual native episode before
the vector environment resets the slot. The worker publishes strict
improvements. Native success outranks every incomplete attempt. Custom
attempts then rank by greatest grounded progress and closest grounded
distance. Among successful attempts, the shorter attempt wins. Earlier
episodes win exact ties. Presets retain their existing route landing and
progress ranking. The best training reward is tracked independently of
this task ranking. Fixed-seed evaluation attempts remain labeled
`evaluation` in the existing archive. They do not enter the live ranking.

Each promoted M7 trace is published to an exclusive
`replays/train-NNNNNNNN.json` name. It contains the initial pose,
per-tick positions and yaw, actions and native terminal outcome. After
the complete trace is visible, the worker atomically replaces
`latest-best.json` v1 with the episode ID, source stream, environment
tick, reward, success, progress, length, path and SHA-256 fingerprints.
A crash between those writes leaves the previous manifest usable. A
trace written before such an interruption can remain unreferenced.
Checkpoints retain the overnight runner's separate atomic ZIP and
journal protocol.

The native mod uses a background reader for a bounded heartbeat and
manifest sample roughly once a second. Only a newer recording causes
the worker thread to read and parse the full trace. The integrated
server verifies the loaded blocks and air before a candidate becomes
visible. At the terminal boundary the client requests a fresh read,
takes the newest valid candidate, and begins it at tick zero. With no
new valid candidate, it starts the same replay again. Playback advances
one recorded state per Horizon client game tick at 20 Hz. The default
terminal hold is eight ticks. Set `PARKOUR_BEST_HOLD_TICKS` to an integer
from 0 through 40 before launching to adjust it. If a boundary read
outlives a further ten client ticks, the current replay restarts while
the background read continues. The real player keeps independent
controls throughout.

The HUD uses the durable `state.json` heartbeat and worker lock.
Unavailable metrics display a dash. Unreadable metrics retain a stale
sample when one is available. The heartbeat can briefly trail a newly
published recording. Its counters describe the training process, while
the ghost lines describe the currently displayed episode and its
separate recording tick, replay cursor and pending update.

## Graphical smoke

Verified with Fedora on WSL, Vulkan Lavapipe and an authenticated
Xvfb display `127.0.0.1:97` at 1024 × 768 × 24. The client used a 960 × 640
window. With the [Xvfb environment](M8C1_TRAINING_HISTORY.md#graphical-verification)
configured for display 97, use a fresh export/output directory.

```sh
export HORIZON_RESOURCES="$PWD/.local/m8a0/resources-26.3"
export XDG_RUNTIME_DIR="$PWD/.local/m8a0/xvfb-runtime"
export PARKOUR_EXPORT_DIR="$PWD/artifacts/m8c3/courses"
export HORIZON_TELEMETRY_URL=off HORIZON_NO_DISCORD=1
python tests/graphics/m8c3.py "$XDG_RUNTIME_DIR/m8c3.sock" artifacts/m8c3/graphics-review
```

The harness built a 33-block mixed-material course and exported it from
Creative chat with spawn `[33.5, 111.0, 32.5]`, yaw 22.5°, pitch −8°
and goal block `[33, 110, 41]`. It verified the frozen bytes and spawn
in the recording. Traversal, an unexpected stone block in the gap,
Survival mode, and duplicate launch were rejected.

The real run `horizon-20261107t181328-733818z-ehubyh0a` published its first
training best at environment tick 272. The HUD displayed 4,096 overall
ticks while the ghost showed episode 10 from tick 1,272. Keyboard
movement changed the real player's X position independently. With
Horizon closed, training advanced from 6,144 to 8,192 ticks. Reopening
recovered the same experiment and ghost.

The worker stopped cooperatively after 17,928 applied ticks and 162
training episodes, including seven native successes. It retained 16,384
optimized ticks, a valid final ZIP and the final report. The reopened
client finished genuine episode 145 at replay tick 101, then adopted
episode 154 at tick zero. The latter was recorded at environment tick
17,192 and completed in 92 replay ticks. Its reward was about 10.098.
The separate maximum training reward was 10.099.

An isolated deterministic publisher then replayed copies of genuine
traces from the run using test publication IDs. The ghost looped an
unchanged attempt from tick 34 back to tick 0, retained it when the
test manifest became malformed, and adopted test generation 3 at tick
zero after generation 1 reached tick 34. Generation 2 was superseded
during that playback. These publication IDs are test fixtures. The
original run's metrics, traces, and manifest were kept intact.

[Export](evidence/m8c3/custom-course.json),
[live HUD and ghost](evidence/m8c3/live-best.png),
[stopped training and queued best](evidence/m8c3/stopped-best.png),
[deterministic boundary test](evidence/m8c3/boundary-best.png),
[boundary log](evidence/m8c3/replay-boundaries.txt),
[command and lifecycle transcript](evidence/m8c3/in-game-transcript.json).

## Verification and integrity

The automated checks used Rust 1.99.1, Python 3.12.14, the prepared
Minecraft 26.3 bundle, `RUST_TEST_THREADS=1` and `CARGO_BUILD_JOBS=4`.
The Python suite used the freshly built wheel extracted onto
`PYTHONPATH`, with the interpreter's library directory on
`LD_LIBRARY_PATH`. Logs and bounded run artifacts are in
`artifacts/m8c3` and `artifacts/horizon-training`.

| Command | Result |
| --- | --- |
| `./scripts/setup.sh`, `./scripts/verify.sh`, `./scripts/verify.sh --horizon` | Passed. 33 default and 69 Horizon tests. Three opt-in throughput tests were skipped. |
| `bash -n scripts/native-client.sh`, `rustfmt --edition 2024 --config skip_children=true --check native/parkour-ai/*.rs`, `git diff --check` | Passed. |
| `./scripts/native-client.sh build`, `./scripts/native-client.sh test` | Passed. 15 tests, including manifest and trace validation, stopped/failed/interrupted states, unchanged loops, stale reads, and newest-at-boundary selection. |
| `python -m py_compile scripts/{overnight,overnight_train,overnight_report,best_recording,horizon_training}.py tests/graphics/{m8c1,m8c3}.py`, `python -m unittest discover -s tests/archive -v` | Passed. 14 archive, controller, and publication tests. |
| `uv lock --check`, `maturin build --locked --interpreter "$PWD/.venv/bin/python" --out artifacts/m8c3/wheels`, `./scripts/verify-python.sh --ppo` | Passed. One native fault test, 13 interface tests, and 33 PPO tests including the new reward checks. |
| `cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings`, `cargo test --locked --features viewer --bin replay-viewer` | Passed. Eight viewer tests. |
| `./scripts/overnight.sh start --course-file fixtures/courses/diagonal-jump.json --seconds 20 --steps 12288 --eval-samples 2 --root artifacts/m8c3/cli-final` | Completed at 12,288 ticks. 238 native training episodes, no native successes, 51.0% best grounded progress, valid replay and report. |
| `cargo build --locked --features horizon --bin parkour-benchmark`, `./scripts/benchmark.sh 1 1`, `target/debug/parkour-benchmark check benchmark/m5b2-v1` | Passed. The existing reference executable reproduced the 64-tick episode and independent-player check. Its build provenance is outside this check. The frozen verifier checked 1,140 cases, 200 stored witnesses and the perturbation sample. |

The graphical regression used the same Lavapipe setup on display 98.
The named `six-jump-smoke` preset stopped at 38,464 applied ticks and
36,864 optimized ticks after the original launch, browser, manual replay,
exit, recovery and stop assertions passed. The archive harness verified
the early, intermediate and final six-jump ghosts, manual controls,
independent player movement and a fresh M8a export matching the archived
eight blocks, spawn and goal.
[Preset transcript](evidence/m8c3/preset-regression-transcript.json),
[archive transcript](evidence/m8c3/archive-regression-transcript.json).

```sh
export PARKOUR_EXPERIMENT_DIR="$PWD/artifacts"
export PARKOUR_EXPORT_DIR="$PWD/artifacts/m8c3/archive-courses"
python tests/graphics/m8c2.py "$XDG_RUNTIME_DIR/m8c3-presets.sock" \
  artifacts/m8c3/preset-regression

# Launch in one terminal and run the harness after its control socket is ready.
./scripts/native-client.sh launch --world Parkour-M8c3-Archive --seed 42 --creative \
  --render-distance 4 --width 960 --height 640 --control-socket "$XDG_RUNTIME_DIR/m8c3-archive-final.sock"
python tests/graphics/m8c1.py "$XDG_RUNTIME_DIR/m8c3-archive-final.sock" \
  "$PARKOUR_EXPERIMENT_DIR" artifacts/m8c3/archive-regression
```

The first CLI smoke lacked Rust on the worker's `PATH`. The first
custom graphical harness queried status before the next heartbeat
sample. The first geometry-hash test assigned a block its existing
material. Those checks passed after adding the toolchain to `PATH`,
waiting for a matching HUD sample, and changing the tested material.
The archive regression needed a ready control socket and a page-aware
list check because the new managed runs pushed archived experiments
onto a later page. Xvfb emitted nonfatal keyboard mapping warnings.

The pre-run SHA-256 inventory covered 560 files, including the existing
managed run, previous archives, offline index, fixtures and frozen
benchmark. All matched. The tracked experiment checksum lists and the
prepared resource checksums also matched. The Horizon source tree was
clean at the pin and its lockfile matched the staged copy.

```sh
sha256sum -c artifacts/m8c3/archive-before.sha256
git diff --exit-code 45ce300 -- benchmark experiments fixtures
git -C ../horizon rev-parse HEAD
git -C ../horizon status --porcelain=v1 --untracked-files=all
cmp ../horizon/Cargo.lock .local/m8a0/horizon-41f822b659789780f58d32c63ddfb6887ea1b8bf/Cargo.lock
for list in experiments/*/SHA256SUMS; do
  (cd "${list%/*}" && sha256sum -c SHA256SUMS)
done
(cd .local/m8a0/resources-26.3 && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
```
