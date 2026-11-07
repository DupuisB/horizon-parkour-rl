# M9a — Custom-course controls and rewards

Fresh custom-course runs, including `/parkour train start NAME`, use action
v5, custom observation v4 and reward `m1_goal_distance_v4`. The CLI accepts
`--custom-profile legacy` for the previous v4 actions and v3 rewards, or
`--custom-profile reward-only` for that configuration with zero away cost.
Named presets retain their existing controls and rewards.

## Controls and native movement

Action v5 is `[longitudinal, lateral, jump, sprint_disabled, crouch, turn]` in
`MultiDiscrete([3, 3, 2, 2, 2, 7])`. Movement retains the neutral, forward/back
and left/right choices. Turn indices 0–6 mean −15°, −6°, −2°, 0°, +2°, +6° and
+15° relative to the previous native yaw. The neutral action is
`[0, 0, 0, 0, 0, 3]`. On reset the agent requests sprint, with movement,
jump and crouch released. Active slots apply one complete request per tick.
Masked slots retain their last requests and do not advance.

Horizon treats the sprint key as a held input to its sprint-entry logic. The
resulting sprint flag and movement-speed modifier have their own lifetime.
In dry parkour, stationary, backward and sideways input cannot sustain sprint.
Positive forward input can initiate sprint on the ground or in the air if
Horizon allows it. Native local crouching uses the previous tick's shift
input and clearance. It can prevent sprint entry, while an existing forward
sprint can remain flagged during crouched movement. Horizon controls pose,
sneaking speed, edge protection and automatic sprint cancellation.

An ON request holds the native sprint key. An OFF request clears an active
sprint through Horizon's `set_sprinting(false)` and keeps the sprint key
released. V5 uses Horizon's zero-window option to disable forward double-tap
sprint. A stationary player can have sprint requested while actual sprint is
false. Crouch uses the native shift key throughout each requested hold. Both
modes can change on any physics tick.

Horizon checks the jump level each tick. On a dry course a held input does
nothing in the air and can jump again after ground contact once its native
delay permits. Native release clears that delay. V5 passes jump through on a
released-to-held edge and records the requested held state until release.
A press before the native player is grounded, including during spawn
settling, is consumed on that tick. A later release and press can jump on
the first eligible grounded tick. Horizon supplies the normal impulse,
sprint boost and collision response. The adapter adds no cooldown or
jump buffering.

The frozen reachability controller presses jump for one tick at its chosen
takeoff. In the archived successful M8c3 evaluation
`run-20261107T180849.261776Z-dsd3_xvp/eval-000000051200-sampled-01`, the policy
held jump for 40 of 65 ticks and made 16 presses and five native takeoffs.
Two takeoffs occurred while the input was already held from the prior tick.
Legacy action versions retain that behavior.

Custom observation v4 has 427 floats. After the 421 native v1 channels,
indices 421–423 report requested sprint disabled, crouch, and jump held.
Actual sprint remains at index 4. The last three channels are the existing
relative goal coordinates. Legacy custom observation v3 has 424 floats.
The trainer checks action, observation and reward versions before checkpoint
deserialization, then applies the existing source, native binary, settings
and artifact provenance checks. Resuming a historical checkpoint across a
changed build still requires the original matching implementation. The
legacy profiles reproduce the earlier controls and rewards in fresh runs.

## Reward and diagnostics

| Component | Default |
| --- | ---: |
| Native airborne goal landing | +10 |
| Closest valid grounded progress | Up to +0.1 per episode |
| Moving away | 0 |
| Physics tick, including the terminal tick | −0.0001 |
| Fall | −0.2 |
| Timeout | −0.2 |
| Requested sprint transition, either direction | −0.002 |
| Requested crouch transition, either direction | −0.002 |
| Jump | 0 |

The existing closest-distance shaping still caps incomplete progress at 99%.
Airborne movement earns no progress and incurs no away cost in v4. The free
reset state is sprint ON and crouch OFF. Transition rewards compare successive
requests, so native sprint cancellation and a mode held across ticks carry no
transition cost.

Training and evaluation episode journals record length, total reward, each
component, goal landings, furthest grounded progress and native outcome.
Control counters record jump presses, native jump events, jump-held ticks,
requested sprint on/off ticks, actual sprint-active ticks, sprint transitions,
crouch-held ticks and crouch transitions. In legacy comparison runs sprint
requests count the old key level and its transitions. The HTML report and
rollout/evaluation summaries expose control totals and sampled reward
components. The in-game HUD remains compact.

Replay v5 keeps the four recorded movement/jump/sprint values and the separate
turn index. The sprint value is `sprint_disabled` and each applied frame adds a
Boolean `crouch`. Frame zero implies the v5 reset controls and has no action.
The viewer and game use recorded poses and yaw. Historical replays continue
through their original validation and playback paths.

## Bounded PPO comparison

All arms used the unchanged 33-block Creative export, three training seeds
(20261107–20261109), eight slots, 256 ticks per slot per rollout, and 65,536
applied and optimized ticks per seed and arm. Each final checkpoint used 64
sampled episodes with fixed policy seed 61337 and world seeds starting at
92612, plus one greedy episode per training seed at world seed 92611.
Evaluation used each run's recorded schema and reward. [M8c3 Creative export](evidence/m8c3/custom-course.json).

| Profile | Final sampled finishes | Finishes by training seed (of 64) | Greedy finishes | Mean / max sampled progress | Mean sampled reward | Mean sampled ticks | Sampled falls / timeouts |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 103/192 (53.6%) | 27, 35, 41 | 3/3 | 75.5% / 100% | 5.300 | 94.79 | 89 / 0 |
| Reward-only | 136/192 (70.8%) | 46, 41, 49 | 2/3 | 80.6% / 100% | 7.093 | 85.24 | 56 / 0 |
| M9a | 23/192 (12.0%) | 4, 2, 17 | 0/3 | 48.3% / 100% | 0.958 | 84.45 | 169 / 0 |

| Final sampled metric, per 100 applied episode ticks | Baseline | Reward-only | M9a |
| --- | ---: | ---: | ---: |
| Jump presses | 24.23 | 24.94 | 23.33 |
| Native takeoffs | 7.57 | 7.45 | 6.14 |
| Jump-held ticks | 57.51 | 53.13 | 46.12 |
| Requested sprint-on ticks | 48.36 | 51.03 | 37.46 |
| Actual sprint-active ticks | 31.95 | 32.92 | 13.56 |
| Requested sprint transitions | 48.19 | 48.31 | 32.89 |
| Crouch-held ticks | 0 | 0 | 31.98 |
| Requested crouch transitions | 0 | 0 | 28.41 |

Across completed training episodes the baseline finished 340/2,037,
reward-only finished 564/2,028, and M9a finished 53/2,123. M9a had four
training timeouts and one final greedy timeout. All other incomplete
attempts in those training and final evaluation sets were falls.

Removing the away cost improved sampled completion on this course at this
budget. The combined M9a configuration reduced takeoff and sprint-transition
rates and completed less often on every seed. The three-seed comparison on
one course cannot separate the effects of crouch exploration, sprint semantics,
jump gating and transition costs or establish longer-budget performance.
[Per-seed metrics, run IDs and course hashes](evidence/m9a-comparison.json).

To reproduce a comparison arm, run this from the repository root on Windows.
Use the corresponding profile and seed in a fresh output directory.

```powershell
./scripts/training-windows.ps1 start --course-file docs/evidence/m8c3/custom-course.json --custom-profile m9a --seed 20261107 --seconds 180 --steps 65536 --eval-samples 64 --eval-every 65536 --eval-seconds 180 --root artifacts/m9a/reproduction
```

Raw run journals, checkpoints and reports are in `artifacts/m9a/comparison`.

## Verification

| Check | Result |
| --- | --- |
| `./scripts/setup-windows.ps1 -SkipBuild` | Passed with Rust 1.99.1, Python 3.12.14 and the native MSVC compile/link probe. |
| `./scripts/verify-windows.ps1` | Passed formatting and Clippy, 70 Rust/Horizon correctness tests, one Rust-to-Python fault test, 19 Python interface tests, 40 PPO tests, eight viewer tests and 15 staged native-mod tests. The opt-in Rust throughput test was ignored. |
| `python -m unittest discover -s tests/archive -v` | All 15 passed with the final controller path fix, including detached process locks, replay publication and archive indexing. |
| Staged Horizon `cargo test --locked --profile fast --manifest-path $stage --target-dir .local/windows/target -p horizon-client-lib --lib --no-default-features`, separately filtered by `sprint::tests` and `motion::tests` | Passed one sprint test and 50 movement tests. `$stage` was the staged pin's `Cargo.toml` and `HORIZON_TEST_RESOURCES` selected the prepared 26.3 bundle. |
| `target/debug/parkour-benchmark.exe check benchmark/m5b2-v1` | Passed all 1,140 cases, 200 stored witnesses and their perturbation sample. |
| `.local/windows/target/fast/parkour-reference-benchmark.exe $env:HORIZON_RESOURCES 1 1` | Reproduced the 64-tick reference episode bit for bit and the independent-player check. |
| `target/release/replay-viewer.exe --course <frozen-course> --trace <v5-trace> --camera fixed --snapshot 1 artifacts/m9a/viewer-v5.png` | Captured a v5 rollout at tick 1. |
| `./scripts/training-windows.ps1 start --course six-jump --seconds 25 --steps 4096 --eval-samples 2 --root artifacts/m9a/preset-smoke` | Completed 4,096 applied and optimized ticks with action v3, observation v2 and `six_jump_route_v1`. |
| `bash scripts/verify.sh --horizon` from Git Bash | Exited 1 at the Unix `cc` probe. The native Windows verifier passed. |

The graphical test used the rebuilt native client and a disposable copy of the
graphics resources. From the repository root, with `HORIZON_RESOURCES` set to
that copy, run the harness with a fresh output directory.

```powershell
./.venv/Scripts/python.exe tests/graphics/m8c3_windows.py artifacts/m9a/graphics-verified-control.json artifacts/m9a/graphics-verified --legacy-run artifacts/horizon-training/run-20261107T181328.733818Z-ehubyh0a
```

The test exported 33 blocks, rejected changed geometry and duplicate launch,
and verified the M9a launch config and replay hashes. It observed the compact
HUD, independent player movement, detached progress from 4,096 to 6,144 ticks
while Minecraft was closed, and a cooperative stop at 12,048 applied ticks.
The browser played and stepped a new v5 snapshot and the archived v3 M8c3
snapshot. The replay loop held its current recording through a malformed
manifest and switched to generation 3 at tick zero after generation 1
reached tick 36. The test used Horizon's local control API.
[Graphical transcript](../artifacts/m9a/graphics-verified/in-game-transcript.json).

The first graphical attempt exposed a pre-existing mismatch between the native
mod's configured training paths and the helper's hardcoded paths. That test
worker was stopped, its output was isolated and the prior controller selection
was restored. The helper now honors the same environment settings as the mod.

The original Horizon checkout remained clean at
`41f822b659789780f58d32c63ddfb6887ea1b8bf`. The reference benchmark checkout
and tracked frozen data, experiment archives and fixtures were unchanged.
The migration manifest audit checked 57,158 files before and after verification.
Only `horizon-data.bin` and `horizon-sprites.cache` differed from the migration
manifest, and their current hashes were the same before and after M9a.
Verification logs are in `artifacts/m9a/verification`.
