# Six-jump training restoration

## Archived runs

The original run catalog is `../horizon-parkour-rl/artifacts/parkour-runs.json`
from this worktree. It references two long-form six-jump experiments under
`artifacts/six-jump/`. The documented in-game browser session played
`/parkour runs play six-jump-stopped best`, which resolves to
`eval-000001689600-greedy-00`. The browser has other selectable snapshots
and the catalog does not record the user's current selection. See
[the M8c1 acceptance record](../M8C1_TRAINING_HISTORY.md).

| Catalog ID | Archive directory | Archived run state | Applied / optimized ticks | Native completions during training |
| --- | --- | --- | --- | --- |
| `six-jump-long` | `run-20261107T053814.055286Z-fikxmlb3` | Interrupted at the last heartbeat, 1,388.951 s | 6,213,632 / 6,213,632 | 71,675 / 84,829 (84.49%) |
| `six-jump-stopped` | `run-20261107T053840.721748Z-oj27eiqq` | Cooperative stop at 352.267 s | 1,690,504 / 1,689,600 (904 discarded) | 10,806 / 23,743 (45.51%) |

The course file in each archive matches the byte SHA-256 of
[`fixtures/courses/six-jump.json`](../../fixtures/courses/six-jump.json),
`3d2df22d3b217e8a2e7ab37034f6461d761b40063d2b09e4c3d2c612f4b106f1`.
The eight stone blocks, in route order, are `(0,63,0)` and `(0,63,1)` for
the runway, then `(0,63,4)`, `(0,63,8)`, `(0,64,11)`, `(3,64,14)`,
`(3,64,18)` and `(3,64,23)`. Spawn feet are at `(0.5,64,0.5)`,
with zero yaw and pitch. The third landing rises one block and the
fourth shifts east three blocks. The native finish is the last block,
with feet at Y=65 and the player center inside its horizontal bounds.

Both saved configs match. Provenance identifies clean project revision
`5cebe74a7a6be10acf12ee92e6190b674762c817`, Horizon
`41f822b659789780f58d32c63ddfb6887ea1b8bf`, Minecraft 26.3, and a Linux
WSL2 runtime with Python 3.12.14, Gymnasium 1.2.3, NumPy 2.4.2, SB3 2.7.1
and PyTorch 2.9.1+cpu.

| Setting | Archived value |
| --- | --- |
| Initialization | Random weights, no resumed policy. Training seed `20261107`. |
| Action v3 | `MultiDiscrete([3,3,2,2,6])`. Forward/back, left/right, jump held, sprint key, and keep yaw or set one of 0°, −22.5°, −45°, +22.5°, +45°. Native sprint and jump delay apply. A held jump can take off again after landing. |
| Observation v2 | 424 float32 features. The 421 native features are followed by the next target's world-axis XYZ displacement divided by 8 and clipped to [−1, 1]. |
| `six_jump_route_v1` | +1 per first intermediate native contact, +10 for native goal success, up to +0.1 per segment for bounded progress, −0.2 for falling and −0.2 for timeout. Legacy intermediate credit can advance to a later platform. |
| Episode | 200 ticks, fall when feet Y < 60. |
| PPO | 8 synchronous worlds, 256 ticks per world per rollout, 2,048 total. 256-sample minibatches, four epochs per rollout, learning rate 0.0003, gamma 0.995, GAE lambda 0.95, clip 0.2, entropy coefficient 0.015. Value coefficient 0.5, gradient norm cap 0.5, normalized advantages, no target KL or state-dependent exploration. |
| Network | SB3 CPU `MlpPolicy`, flattened input, separate actor and critic with two 128-unit Tanh layers each, categorical action heads and a scalar value head, Adam. |
| Budgets and evaluation | 28,800 s configured wall cap, no configured tick cap. Evaluate initially, every 131,072 optimized ticks or 300 s, and on finalization when the policy changed. One greedy episode and 15 sampled episodes. Policy seed 61337, greedy world seed 92611, sampled world seeds 92612–92626. |

### Checkpoint selection and native results

Checkpoint ZIP hashes matched all 62 journal entries. Course and trajectory
hashes matched all 62 six-jump catalog snapshots. The table gives the
counts recorded for the named checkpoints. The archive's Best selector ranks
sampled success rate first, then its top episode and landing coverage. It
can retain an earlier tied result. For this restoration the preferred
reference is the **earliest perfect suite with all 16 finishes in 74 ticks**,
at **2,883,584 optimized ticks**. Its file remains in the original archive.

| Run and checkpoint | Selection | Greedy / sampled completions | Greedy / mean sampled ticks to finish | Elapsed at checkpoint |
| --- | --- | --- | --- | --- |
| Long `ticks-000001703936.zip` | Archived Best | 1/1 and 15/15 | 74 and 75.067 | 356.962 s |
| Long `ticks-000002883584.zip` | Preferred reference by the criterion above | 1/1 and 15/15 | 74 and 74 | 599.521 s |
| Long `ticks-000006160384.zip` | Latest durable checkpoint | 1/1 and 15/15 | 74 and 74 | 1,373.562 s |
| Stopped `ticks-000001689600.zip` | Browser Best, Latest and Final | 1/1 and 15/15 | 74 and 75 | 352.170 s |

- Preferred reference under `artifacts/six-jump/run-20261107T053814.055286Z-fikxmlb3/checkpoints/`.
  SHA-256 `c4033724847c45a008057d319d8139e5d0e07f9c4300302586d35023ae180de5`.
  Matching ghost `replays/eval-000002883584-greedy-00.json` in that run,
  SHA-256 `611f18ed82ed478bb3b1a21fd016ecc8ef6248b72984ce5d543b40d936b698e2`.
- Documented browser checkpoint under
  `artifacts/six-jump/run-20261107T053840.721748Z-oj27eiqq/checkpoints/`.
  SHA-256 `617dfb362ed42414824870ecd74ef6ea1e347257ba711176220a20e524f0b6f0`.
  Matching ghost `replays/eval-000001689600-greedy-00.json`, SHA-256
  `c8daf7284924749642d2b991e67a276d3deb7205ee90672ed38880476b966cd3`.

Each run first recorded sampled success at 786,432 ticks (1/15), greedy
success at 917,504 (sampled 10/15), and a perfect suite at 1,048,576.
The long run had 36 perfect suites out of 48 and the stopped run had 5 out
of 14. Each run's first six suites had zero completions, even though a
representative ghost reached over 96% shaped progress. The indexed
successes comprise 42 long-run ghosts and 8 stopped-run ghosts.

The later managed directory `artifacts/horizon-training/` holds a separate
run feed. Its three six-jump entries ended at 28,672, 36,864 and 10,240
optimized ticks with zero recorded native completions. The first two
were stopped. The 10,240-tick worker failed while replacing its required
`state.json` heartbeat with Windows error 1175. That directory also contains
goal-distance custom-course runs with different contracts. The M6a/M6b
research checkpoints and the later `reward-only` ablation are separate
experiments.

## Start the original preset

From this worktree, with the pinned Windows toolchain and editable native
package installed, run the following. The 600-second and 1,048,576-tick
limits match the current in-game `six-jump` preset. Each start initializes
fresh weights. `scripts/overnight.py start --help` lists the named fixture
and its supported flags.

```powershell
$env:HORIZON_RESOURCES = Join-Path (Split-Path -Parent $PWD.Path) 'resources/26.3'
$py = '.\.venv\Scripts\python.exe'
$run = & $py scripts/overnight.py start --course six-jump --root .local/legacy-original `
  --seconds 600 --steps 1048576 --envs 8 --rollout 256 --seed 20261107 `
  --eval-every 131072 --eval-seconds 300 --eval-samples 15 --record-attempts
& $py scripts/overnight.py status $run
```

Use `--steps 2048 --seconds 90 --eval-samples 3` in place of those
three options for a one-rollout smoke. The named preset reads the
original fixture, uses the archived 200-tick horizon and fall threshold,
and records action v3, observation v2 and `six_jump_route_v1` in its
provenance and checkpoint. The fixture path is selected with `--course`.
`--course-file` selects the custom workflow, even for identical geometry.

## Opt in to six-jump-style custom training

The CLI profile `six-jump-route` uses action v3, the same 424-feature
observation v2 layout, and a separate reward contract
`m1_ordered_route_v1`. Its appended observation points to the next
required landing. After the last marker it points to the center of
the native goal surface. The course must explicitly contain an ordered
array of intermediate support blocks. This example marks the first two
intermediates from the reference geometry.

```json
"route": {
  "version": 1,
  "targets": [
    {"x": 0, "y": 63, "z": 4},
    {"x": 0, "y": 63, "z": 8}
  ]
}
```

- Version 1 permits 1–64 distinct stone or cobblestone support cells in
  the saved M1 geometry. A target needs two clear cells above it in the
  export and must be separate from spawn support and the native goal.
  The exporter preserves author order, including elevation and turns.
- Native airborne contact on the next target pays +1 and advances the
  observation once. Earlier contacts and out-of-order contacts yield no
  milestone credit. Landing one block of a multi-block platform credits
  the route only if that block is the marked support cell.
- High-water projection along the active segment pays at most +0.1.
  Before contact the projection caps at 99% and must be within a 0.7-block
  horizontal corridor and −0.05 to +1.5 blocks of interpolated foot
  height. A segment with zero horizontal length earns progress on
  contact only. Repetition at the same projection or after a credited
  landing earns no further credit. There is no jump or per-tick bonus.
- A native goal landing ends the episode and pays +10, including a legal
  shortcut past one or more markers. Skipped targets remain empty in
  the per-target landing journal. Falls and timeouts each cost −0.2.
  Marker validation is structural. Course reachability depends on the
  action space, geometry and episode budget.

Course format v1 remains the M1 geometry format. The optional route
section has its own version. Geometry hashes still cover the same block
and goal data. Complete course hashes bind route metadata to the export,
run, checkpoints, replay heads and world association. Legacy courses
without route metadata retain their file identities. Ordinary custom
starts, including on marked exports, select M9a. M9b is an independent
experimental profile.

### Minecraft commands

Build the branch's native client and exporter together using the prepared
Windows environment and `scripts/build-windows.ps1`. Use the local owner
seat in the integrated Creative Overworld with commands enabled.

1. Build from stone or cobblestone. Mark the export bounds with
   `/parkour pos1 X Y Z` and `/parkour pos2 X Y Z`. Include the runway,
   all intended landings and obstacles.
2. Stand on the starting block, face the intended direction and enter
   `/parkour spawn`. Mark the finish block with `/parkour goal X Y Z`.
3. Enter `/parkour route add X Y Z` once per intermediate support block,
   in order. `/parkour status` shows the count. Use `/parkour route clear`
   to reset the order and enter the markers again.
4. Run `/parkour export my-course` and wait for the save message. Choose
   a new export name if you change the route or the world geometry.
5. Run `/parkour train start route my-course` and `/parkour train status`.
   The HUD displays **Six-jump-style route | Action v3 | Observation v2**.
   Status includes `m1_ordered_route_v1`. The managed limit is 600 seconds
   or 1,048,576 ticks, with the normal custom timeout of 600 ticks.
6. After an episode is recorded, use `/parkour best loop` for the best
   training attempt or `/parkour latest loop` for the latest. Switch
   between modes with the same commands.
7. Use `/parkour train stop` and check `/parkour train status` for
   finalization. Reopen the same save to recover its associated run.
   Enable the desired replay loop again to watch the saved attempts.

### Headless marked-course smoke

Use an exported marked course, or generate a temporary marked copy of
the reference fixture. This example retains all five intermediates.

```powershell
New-Item -ItemType Directory -Force .local | Out-Null
$marked = Join-Path $PWD.Path '.local/six-jump-marked.json'
$course = Get-Content fixtures/courses/six-jump.json -Raw | ConvertFrom-Json
$course.id = 'six-jump-marked'
$course | Add-Member -NotePropertyName route -NotePropertyValue @{
  version = 1
  targets = @($course.blocks[2..6] | ForEach-Object { $_.position })
}
[IO.File]::WriteAllText($marked, ($course | ConvertTo-Json -Depth 10))
$run = & $py scripts/overnight.py start --course-file $marked --custom-profile six-jump-route `
  --episode-ticks 200 --root .local/legacy-route --steps 2048 --seconds 90 `
  --envs 8 --rollout 256 --seed 20261107 --eval-samples 3 --record-attempts
& $py scripts/overnight.py status $run
# After the run is inactive
& $py scripts/overnight.py reconcile $run
```

Managed route exports use the existing Best and Latest replay formats.
This branch's reader opens historical replays and exports with route
metadata. A pose trace's action version identifies its
playback schema. The training config, provenance and model metadata bind
reward and observation versions separately. Resume checks checkpoint
trust and exact provenance. A checkpoint from a different build or
profile may fail those gates. Use its compatible environment for
historical inference, and start a fresh model for the ordered route.

## Verification

The isolated branch started at
`ecb88eeb4b4d179c143f7a8e4c068a2359f7bef0`. The implementation commit is
`af7098b82ea4a9e9cb6952f4b8fb87b792675ce8`.

The 50 indexed successful ghosts were re-stepped through the current
native engine in both the original preset and the marked reference
course. Native status, yaw, contacts and jump events matched every saved
frame. Positions and velocities matched within 1e−9 blocks and blocks
per tick. All original reward components matched within 1e−9. The
three named reference ghosts (long Best, long Latest and stopped Best)
landed at ticks `17, 29, 38, 50, 62, 74` and earned 15.6 total
(5.0 intermediate, 0.6 progress, 10.0 finish).

The second witness course, `shifted-wide-six`, translates geometry,
markers, goal and spawn by (+7, +8, −11), changes the fifth intermediate
to cobblestone, and adds the cobblestone block immediately east of the
original finish to the goal rectangle. Both archived Best action
sequences reached all five ordered targets and the wider native finish
at the same 74 ticks. The witness demonstrates reachability using
action v3, including the rise and the turn. Archived checkpoint ZIP
inspection used JSON metadata and hashes. The native witness uses the
saved actions to measure trajectory fidelity.

The prepared Windows bundle matched all six resource hashes recorded
in the original run's partial physics provenance. Both bounded starts
used the same 8 × 256 rollout, seed 20261107 and a 90-second safety cap.
Each completed with checkpoints at 0 and 2,048 ticks, one optimized
rollout and 32 Adam steps. The course SHA, checkpoint SHA, model tick
count and saved action, observation and reward metadata matched the
journals. Reconciliation found complete Best and Latest heads for the
route run.

| Fresh start | Applied / optimized ticks | Training native completions | Final greedy / sampled | Final evaluation outcomes |
| --- | --- | --- | --- | --- |
| Named `six-jump` | 2,048 / 2,048 | 0/44, with one confirmed intermediate in training | 0/1 and 0/3 | 4 falls, 0 timeouts |
| `six-jump-route` on `shifted-wide-six` | 2,048 / 2,048 | 0/41, zero ordered intermediates | 0/1 and 0/3 | 3 falls, 1 timeout |

The controller smoke passed the saved export's hash and world identity
through the real scoped start path, with a test cap of 32,768 ticks and
90 seconds. The owning save requested stop. The worker finalized at
2,256 applied and 2,048 optimized ticks, discarding the last 208 applied
ticks from optimization. A new controller recovered the same run and
profile. A different save saw no associated run and sent no stop.
Headless replay integration verified the current Rust reader against
the Python producer for the existing feeds and an ordered v3 feed.
Reopening the scoped route selected Best episode 1 and Latest episode
2 from that save's fixture.

The short PPO starts verify initialization, optimization, termination
and persistence. Learning quality remains to be measured in the
multi-seed comparison. The Minecraft workflow was exercised through
the controller, exporter and native test harnesses. Graphical
acceptance remains untested.

### Commands and results

The Windows verification used Rust 1.99.1, MSVC, the prepared 26.3
bundle and the worktree's locked Python 3.12.14 environment. Set the
environment with `. ./scripts/windows-common.ps1` before the PowerShell
commands, and call `Enable-NativeBuild` for Cargo builds. Git Bash used
MSVC's linker and a local `cc` shim for the setup script's C probe.

| Command | Result |
| --- | --- |
| `uv sync --locked --no-install-project --inexact --group ppo --python 3.12.14` and `./scripts/build-windows.ps1 -PythonOnly` | Locked editable native package installed and the original and marked M1 fixtures loaded. |
| `scripts/verify.sh` | Passed setup, format, check, Clippy, 35 Rust tests and tooling failure-path tests. |
| `scripts/verify.sh --horizon` | Passed setup, format, check, Clippy, 72 Rust tests and tooling failure-path tests. The release throughput benchmark stayed ignored. |
| `cargo build --locked --features horizon --example python-oracle --bin parkour-reachability --bin parkour-benchmark` | Built the headless test executables. |
| `& $py -m unittest discover -s tests/archive -v` | 64 passed. |
| `& $py -m unittest discover -s tests/python -v` | 24 passed, including five ordered-route tests. |
| `& $py -m unittest discover -s tests/ppo -v` | 80 passed, including resume, M9a, M9b, legacy controls and historical protocol gates. |
| `& $py -m unittest discover -s tests/ppo -p test_historical_evaluation.py -v` | 10 passed under the branch. The catalog's two exact-source tests verified rejection before deserialization. The same 10 passed from the approved `6d8eba5` source extracted into scratch, using the pinned Windows runtime and the worktree's benchmark executable. The approved source reproduced the original result and the labeled transfer. |
| `& $py scripts/stage-windows.py` and the staged native `cargo test` below | 31 passed, 1 filtered by `m8`. |
| `cargo build --locked --manifest-path tests/integration/replay-reader/Cargo.toml --target-dir .local/replay-reader-target` then `& $py tests/integration/replay_contract.py .local/replay-reader-target/debug/wave1-replay-contract.exe` | Passed legacy, managed, damaged managed and ordered route cases. |
| `& $py .local/audit-six-jump.py --native` and `& $py .local/verify-route-worker.py` | Worktree-local read-only archive audit and bounded native controller smoke. Results above. |

```powershell
$pin = '41f822b659789780f58d32c63ddfb6887ea1b8bf'
cargo test --locked --profile fast --manifest-path ".local/windows/horizon-$pin/Cargo.toml" `
  --target-dir .local/windows/target -p horizon-client --bin horizon-client `
  --no-default-features --features serde_json/float_roundtrip m8
```

Initial Git Bash verification attempts found the wrong Windows linker
and passed a setup-only compiler shim to Cargo. The completed checks
used MSVC tools on `PATH`. The first Python/PPO suite attempts lacked
the headless binaries. The historical regression also needed its
expected source mismatch set updated to cover the added course
metadata and route implementation. The evaluator and catalog stayed
byte-identical. A direct PowerShell poll of the active original smoke
hit a state-file share violation. The official status command
confirmed the worker completed.

## Proposed comparison

Freeze the same prepared 26.3 resources, worktree revision and runtime
dependencies. Compare the four arms below on the original block
geometry. Run five paired training seeds `20261107` through `20261111`
sequentially, one worker at a time. Allocate 2,097,152 optimized ticks
per arm and seed with 8 worlds × 256 ticks per rollout. Use a 3,600 s
safety cap and treat any run that hits it before the tick budget as
incomplete. Record the actual optimized ticks. Keep the default PPO
coefficients and 128×128 actor/critic widths. Evaluate at initialization,
every 131,072 optimized ticks and at the final policy using one greedy
and 15 sampled episodes with the fixed evaluation seeds above. Use
`--eval-seconds 86400` to make the evaluation cadence tick-aligned.

| Arm | Start arguments | Action and observation | Shaping |
| --- | --- | --- | --- |
| A | `--course six-jump` | v3, [3,3,2,2,6], v2 width 424 | Original `six_jump_route_v1`. |
| B | `--course-file $marked --custom-profile six-jump-route --episode-ticks 200` | Same action and observation dimensions as A | Ordered `m1_ordered_route_v1`. |
| C | `--course-file fixtures/courses/six-jump.json --custom-profile reward-only --episode-ticks 200` | v4, [3,3,2,2,7], v3 width 424 | `m1_goal_distance_v3` with zero away cost, held jump, relative yaw and a small tick cost. |
| D | `--course-file fixtures/courses/six-jump.json --custom-profile m9a --episode-ticks 200` | v5, [3,3,2,2,2,7], v4 width 427 | `m1_goal_distance_v4` with jump edge, requested sprint/crouch state and transition costs. |

```powershell
# Repeat for each seed after the prior worker is inactive.
$seed = 20261107
$common = @('--steps','2097152','--seconds','3600','--envs','8','--rollout','256',
  '--seed',"$seed",'--eval-every','131072','--eval-seconds','86400','--eval-samples','15')
& $py scripts/overnight.py start --root ".local/legacy-comparison/A-$seed" --course six-jump @common
# Wait for A to complete and check the optimized tick count.
& $py scripts/overnight.py start --root ".local/legacy-comparison/B-$seed" --course-file $marked --custom-profile six-jump-route --episode-ticks 200 @common
# Wait for B to complete.
& $py scripts/overnight.py start --root ".local/legacy-comparison/C-$seed" --course-file fixtures/courses/six-jump.json --custom-profile reward-only --episode-ticks 200 @common
# Wait for C to complete.
& $py scripts/overnight.py start --root ".local/legacy-comparison/D-$seed" --course-file fixtures/courses/six-jump.json --custom-profile m9a --episode-ticks 200 @common
```

The output heads and observation features change parameter counts
despite matching hidden widths. C and D observe the goal offset instead
of a moving route target. B, C and D use the stock custom fall threshold
of Y=59 on this geometry, while A uses Y=60. Log this difference and
compare fall and timeout separately. At 2,097,152 optimized ticks, use
the final checkpoint for each arm as the primary comparison. Report
sampled native completion counts per seed, paired differences between
arms and greedy completion separately. Plot the fixed-tick learning
curves and report ticks to first native completion. Keep the seeds as
the independent training units.

Use `evaluation-episodes.jsonl` for per-episode outcomes, falls,
timeouts and ticks to finish. For common intermediate and missed-jump
metrics across arms, collect full native frame data at the preselected
final checkpoints using the same evaluation loop, with the verified
run-specific task and checkpoint loader. Count distinct native
`landed_on` contacts on the five reference marker blocks regardless of
reward. Define a missed jump as a native takeoff whose next native
landing is neither a new reference target nor the native finish, or
whose episode ends before such a landing. Track timeout separately for
jumps cut off at the limit. Preserve all episode traces in this small
evaluation, since representative ghost selection otherwise biases these
counts. Compare the modified course as a separate B/C/D block after
freezing its own route and geometry. Use native success for every
completion statistic. No full comparisons were run in this worktree.
