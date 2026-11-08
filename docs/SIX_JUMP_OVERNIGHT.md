# Six-jump overnight PPO

## Run it

From the repository root on the prepared machine, launch a fresh policy with:

```sh
./scripts/overnight.sh start
```

The command prints the new run directory and returns immediately. The worker
runs in its own Linux session with detached input and a file-backed log. It
trains for up to eight hours by default. A final checkpoint, fixed-seed
evaluation, and report can finish shortly after the training deadline. The
timer includes initialization and periodic evaluation. `--seconds N` sets a
different deadline, and `--steps N` caps applied training ticks across all
slots. A step budget smaller than one synchronized tick is rejected. The worker
stops before the next batch would exceed the limit.

```sh
./scripts/overnight.sh status
./scripts/overnight.sh stop
./scripts/overnight.sh report
./scripts/overnight.sh open
./scripts/overnight.sh watch --attempt deepest
./scripts/overnight.sh watch --attempt final_policy
./scripts/overnight.sh resume --trust-local-archive
```

These commands select the newest run by default. Pass the printed run
directory as a positional argument to select a particular run. `--root DIR`
sets the experiment root and defaults to `artifacts/six-jump`. `status`
shows progress, checkpoints, evaluation, and worker activity. `stop` asks the
worker to finish safely. Wait for `"active": false` before resuming. An
incomplete rollout is accounted for as applied ticks and discarded before
optimization. Completed episodes from that rollout stay in the logs.

`resume --trust-local-archive` creates a separate run from an inactive local
archive. It selects the latest published checkpoint by default. Use
`--checkpoint-ticks N` to select an exact run-local optimized tick, including
zero. Only attest trust for a run you control and whose checkpoint origin
you know. SB3 deserialization can execute code, and the archive's SHA-256
provides integrity checking within that trust boundary.

The worker verifies the effective physics manifest, source and native
identities, and restored PPO settings. Compatible pre-Wave 2E managed runs
require `--allow-legacy-physics` because their resource coverage is partial.
SB3 restores policy weights, Adam state, and inherited optimization counters.
The worker advances the training seed by one modulo 2³² and starts with
fresh native episodes and an empty rollout buffer. Applied ticks in the new
run and cumulative model ticks are tracked separately. Each invocation
has its own time and additional-step budget. See the
[Wave 2E report](remediation/WAVE_2E_RESUME_PROVENANCE.md).

`open` regenerates the report from disk and opens it with Windows Explorer
dispatch under WSL or `xdg-open` under Linux. `report` regenerates it and prints
its path. The HTML includes the command for each saved trajectory. Use Space to
play or pause in Horizon, arrows to step, R to restart, and Esc to close. See
the [M7b controls](M7B_REPLAY_DEBUGGING.md).

Keep the host powered and awake, including when plugged in with the laptop lid
closed. On WSL, keep the distribution running and leave Windows awake. Closing
the launching terminal or ChatGPT is fine. Avoid restarting Windows or running
`wsl --shutdown` or `wsl --terminate` during training. If the worker is
interrupted, `status` identifies a stale run and `report` rebuilds the HTML
from flushed files.

### Setup on another Linux or WSL checkout

The launcher uses the repository's `.venv`. It uses `HORIZON_RESOURCES` if
set, or the existing `.local/m7a-graphics` bundle on this checkout. Point
`HORIZON_RESOURCES` at a full prepared Minecraft Java 26.3 bundle for both
training and graphical playback. WSLg or a Linux graphical session is required
for playback. [Resource preparation](HORIZON_INTEGRATION.md#resources-and-commands).

```sh
./scripts/setup.sh
uv sync --locked --no-install-project --group ppo
. .venv/bin/activate
maturin develop --release --locked
cargo build --release --locked --features viewer --bin replay-viewer
```

## Course and reward

The M1 fixture contains exactly eight stone blocks and uses feet spawn
`(0.5, 64, 0.5)` at yaw 0°, facing +Z. The native goal is the top of
`(3, 64, 23)`. Every training and evaluation episode uses this geometry and
spawn. Intermediate landings affect the reward and route observation only.
Horizon determines success, a fall below Y=60, or the 200-tick episode limit.

| Reward component | Default | CLI setting |
| --- | ---: | --- |
| First native landing on each of Platforms 1–5 | +1 | `--landing-reward` |
| Native finish success | +10 | `--finish-reward` |
| Progress along each active segment | Up to +0.1 | `--progress-reward` |
| Fall | −0.2 | `--fell-reward` |
| Time limit | −0.2 | `--timeout-reward` |

A landing requires an airborne approach, downward collision, feet at the
native support's top face, and overlap between the player and supporting
block. Intermediate landings can occur on the lip. The native finish also
requires the feet center within the goal rectangle. A reach records a valid
landing or a feet-center crossing within 1.5 blocks above a platform surface.
A finish reach is separate from finish success.

Shaping projects horizontal position along the route from the last furthest
native landing, or spawn, to the next platform's center. The projection must
stay within 0.7 blocks of the segment and between 0.05 blocks below and
1.5 blocks above its interpolated surface height. The projected fraction
contributes only new high-water progress, with the last fraction reserved for
native contact. Contact with a later platform advances the anchor and awards
that landing, including if earlier blocks were skipped. Segment budgets
total at most 0.6 by default. The observation carries the relative XYZ offset
to the next route platform, divided by 8 and clamped, after the original
421 features. This authored-course observation v2 has width 424.

Action v3 retains forward/back, left/right, jump, and sprint, and adds a
heading index for hold, 0°, −22.5°, −45°, +22.5°, and +45°. Horizon applies
the keys simultaneously and handles the timing of held jumps, diagonal
input, sprinting, and air steering. Replays retain the four M7b action
fields and add the heading index and actual native yaw. Archived replays
continue to use fixed course look.

## PPO and reporting

| Setting | Default |
| --- | --- |
| Policy | SB3 MLP, two 128-unit hidden layers, single CPU thread |
| Training slots | 8 synchronous environments |
| Rollout and minibatch | 256 ticks per slot, 2,048 transitions per rollout, 256 per minibatch |
| Adam learning rate and PPO epochs | 0.0003 and 4 |
| Discount, GAE, clip, entropy coefficient | 0.995, 0.95, 0.2, 0.015 |
| Initial training seed | 20261107, native world seed plus slot index |
| Evaluation | Initial, after 131,072 additional optimized ticks or 300 seconds, and final |
| Fixed evaluation suite | One greedy and 15 sampled episodes, seed 61337 for policy draws and 92611 onward for worlds |

The rollout collects diverse experience from independent worlds and the high
discount keeps distant landings relevant to earlier actions. Entropy
regularization encourages trying more input combinations. These are starting
settings. Training and sampled evaluation have separate random streams. The
same episode, reward, and observation contracts apply throughout a run.

Each run directory holds:

| File | Contents |
| --- | --- |
| `course.json`, `config.json`, `provenance.json` | Geometry, settings, seeds, source and resource digests, software versions |
| `state.json`, `train.log` | Live tick counts, result or error, latest and best checkpoint, worker output |
| `training-episodes.jsonl`, `evaluation-episodes.jsonl` | Individual returns, components, outcomes, episode lengths, each first reach and landing tick and simulated time |
| `training-updates.jsonl` | Window rewards, per-platform rates, progress, rollout speed, losses, entropy, KL, explained variance, and Adam update count |
| `evaluations.jsonl` | Fixed-seed greedy and sampled summaries for each assessed checkpoint |
| `checkpoints/`, `checkpoints.jsonl` | SB3 model and optimizer snapshots with checksums, timestamps, and tick counts |
| `replays/`, `replays.jsonl` | M7b traces and the reasons each trace was retained |
| `report.html` | Standalone charts, best and final policy comparison, and replay timeline |

Episode times are simulation seconds at 20 ticks per second. Chart time
is elapsed run time, including evaluation and saving. Attempt ranking uses
native completion, highest landed platform, bounded route progress,
highest reach, closest valid approach, then fewer ticks among completions.
Policy ranking starts with sampled success rate and uses the best ranked
attempt as a tie-breaker. Each assessment retains a representative
attempt. The report highlights early, middle and late assessments when
available, and labels the initial and final policies separately. Record
reaches, record landings, the deepest attempt, and the first and fastest
completions are retained as they occur. Training traces can span optimizer
updates. In-flight episodes at shutdown have no terminal trace.

## Verification

Verified on Linux under WSL with the prepared `.local/m7a-graphics` bundle,
Rust 1.99.1, and Python 3.12.14. The native extension was rebuilt with
`maturin develop --release --locked` before running the following suites.

```sh
export HORIZON_RESOURCES="$PWD/.local/m7a-graphics"
export RUST_TEST_THREADS=1 CARGO_BUILD_JOBS=3
unset DISPLAY WAYLAND_DISPLAY
. .venv/bin/activate
./scripts/setup.sh
./scripts/verify.sh
./scripts/verify.sh --horizon
./scripts/verify-python.sh --ppo
cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings
cargo test --locked --features viewer --bin replay-viewer
cargo build --release --locked --features viewer --bin replay-viewer --bin parkour-benchmark
uv lock --check
target/release/parkour-benchmark check benchmark/m5b2-v1
git diff --check
```

- Default Rust passed 24 tests. Horizon passed 59 tests and skipped three
  opt-in throughput benchmarks. The native Python fault test, 12 Python
  tests, all 31 PPO tests, and eight viewer tests passed.
- Release builds reported the existing deprecated linker optimization warning.
  Benchmark verification checked 1,140 cases and 200 stored witnesses.
  The frozen split, earlier experiments, Horizon checkout, 202 archive checks,
  and six resource hashes were verified against their existing evidence.
- Native tests exercised spawn and a genuine Platform 1 landing on the full
  fixture, direct collision probes on all six surfaces, falling, timeout, and
  success. Reward tests exercised backtracking, duplicates, skips, the rise
  and turn, and finishing without earlier landings.
- The existing bounded search returned unresolved on the full fixture with
  `target/debug/parkour-reachability search fixtures/courses/six-jump.json 256 20261107 artifacts/six-jump-diagnostic.json`.
  Its controller models a single jump. With a diagnostic copy targeting
  Platform 1 it found a landing in three attempts of a 128-attempt budget.
  Neither diagnostic determines complete-course reachability.

The step-bounded detached smoke used an isolated root and the following
commands. Run status until the worker exits before resuming.

```sh
smoke=$(mktemp -d "$PWD/artifacts/six-jump-smoke.XXXXXX")
run=$(./scripts/overnight.sh start --root "$smoke" --seconds 20 --steps 768 \
  --envs 4 --rollout 32 --eval-every 256 --eval-samples 3)
./scripts/overnight.sh status "$run"
./scripts/overnight.sh report "$run"
./scripts/overnight.sh open "$run"
./scripts/overnight.sh resume "$run" --root "$smoke" --seconds 20 --steps 128
```

The smoke saved checkpoints at 0, 256, 512 and 768 ticks, logged 16 training
episodes and 16 fixed-seed evaluation episodes, and changed the randomly
initialized policy weights. All nine saved traces matched a native rerun
frame for frame. The resume copied the policy and all Adam buffers exactly at
768 cumulative ticks, then advanced to 896 in a new directory. The normal
eight-slot settings were exercised with `--seconds 15 --steps 2056`. This
run saved one optimized rollout (2,048 ticks), recorded eight discarded
ticks, and retained a sampled Platform 1 landing from the initial policy.
Smoke runs produced no full-course success.

A separate `start --seconds 20 --steps 8192 --envs 4 --rollout 32 --eval-every 256 --eval-samples 3`
received `stop` after its first logged update and produced its final report.
A two-second, 8,192-tick-capped run stopped on the wall budget. A two-second,
four-tick-capped run with an out-of-range progress reward exited with a
failed status and HTML. All used the isolated smoke root. No long training
run was started.

Horizon rendered the initial, final and deepest smoke replays through
`./scripts/overnight.sh watch RUN --attempt ROLE --snapshot TICK OUTPUT.png`
under Xvfb with Mesa Lavapipe. The final replay opened interactively using
`./scripts/overnight.sh watch RUN --attempt final_policy`. Right, R, Space
and Esc stepped, restarted, played and closed the replay. The first
interactive check could only verify window launch because `xdotool` was
unavailable. The repeat exercised input through X11 XTEST. The report also
opened through Windows dispatch with `./scripts/overnight.sh open RUN`.

## Ceiling two-jump course

The alternate preset has a single start at `(0,63,0)`, a landing at
`(0,63,5)`, and a finish at `(0,63,8)`. The overhead rectangle occupies
Y=66, X=−2…2 and Z=−2…10 inclusive. Spawn is `(0.5,64,0.5)` facing +Z.
The PPO runner uses both jumps in every episode and awards the intermediate
landing once. Ceiling blocks are ordinary collision geometry.

```sh
./scripts/overnight.sh start --course ceiling-two-jump
env -u WAYLAND_DISPLAY WGPU_BACKEND=vulkan \
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
  ./scripts/overnight.sh watch --attempt deepest
```

The replay command uses the tested WSLg X11 and Lavapipe settings. On a
working native Linux graphics session, use the watch command directly.
Pass a run directory to select it explicitly.

Setup, `./scripts/verify.sh`, and the six tests from
`HORIZON_RESOURCES="$PWD/.local/m7a-graphics" .venv/bin/python -m unittest discover -s tests/python -p test_six_jump.py -v`
passed. The new native test confirmed the head collision on a jump from spawn.
A detached `start --course ceiling-two-jump --root DIR --steps 2048 --seconds 15 --eval-samples 3`
smoke saved two checkpoints and an HTML report and rendered its deepest
replay on WSLg. It stopped short of the first landing. The existing
single-jump search returned unresolved at 128 attempts both with the
original finish and with a diagnostic copy targeting the first landing.
The training geometry stays fixed and the diagnostic is advisory.

Existing reports and replay traces remain readable. Resume checks the
runner source hashes, so use the originating revision for checkpoints
from before the ceiling preset was added.
