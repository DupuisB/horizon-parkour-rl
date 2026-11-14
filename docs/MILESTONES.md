# Milestones

M0 and M1 are accepted. M2a verification was approved to proceed to M2b, with the evidence recorded below. M2b, M3, M4a, M4b, M5a, M5b1 and M5b2 are accepted. M6a1 and M6a2 are accepted. M6a3 is accepted. M6a4 is accepted. M6a5 is accepted. M6a6 is accepted. M6b1 is accepted. M6b2 is accepted. M6b3 is accepted. M7a is accepted. M6b4 is accepted. M7b is accepted.

## M0 — Reproducible project foundation
The user accepted M0 on 2026-11-06 at `2571c1bddd60ef87d708d77c4eca53d6a0a2da1f`. That commit established the independent workspace, project documents, setup and verification scripts, and the benchmark wrapper.

The original M0 report recorded passing `./scripts/setup.sh` and `./scripts/verify.sh` with Rust 1.99.1. Verification covered Cargo metadata, formatting, compilation, Clippy, and the benchmark wrapper's failure paths. Cargo ran zero Rust tests at M0. The report also recorded a successful `./scripts/benchmark.sh 1 1` smoke run using the existing executable and prepared resources, with a 64-tick episode and passing movement and replay checks. The Horizon checkout was reported clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. See [baseline evidence](BASELINE.md) for provenance and measured workloads.

Horizon dependency integration remains open. The M0 lockfile does not pin Horizon, and dependency resolution, workspace patches and game-resource provisioning still need validation for this project. The existing benchmark executable's build provenance was not independently verified.

## M1 — Course representation
M1 was accepted on 2026-11-06 after the requested final checks passed at `2319d9bc17019e02b3d37fb2ce14f45d6c9bf4aa`, following the user's provisional acceptance of `1539d1e18256307e5a7136797b0a854b3225640b`. M1 implements a deterministic course representation, the [versioned JSON schema](COURSE_FORMAT.md), and four hand-authored fixtures.

`./scripts/setup.sh`, `cargo test --locked --test course --test course_fixtures`, and `./scripts/verify.sh` passed with Rust 1.99.1 and the Zig 0.14.1 C compiler wrapper. Setup compiled and linked a C probe. The verification script also checked that setup failed with an actionable diagnostic when `CC` pointed to a missing executable. All 14 course tests and four fixture tests passed, including cases for invalid coordinates, duplicate block positions, unsupported states and properties, and non-finite spawn positions and angles. The format defines block and spawn coordinates and the half-open horizontal bounds of a landing region. Physics reachability belongs to later milestones.

## M2 — Single-agent environment
Objective: one player and course via Horizon controlled tick. Depends on M1 and pinned dependency integration. Deliverables: explicit reset/step, action and observation interfaces, resource setup. Non-goals: physics rewrite, batching or training. Acceptance: controlled trajectory advances and complete reset repeats it. Verification: headless integration and reset tests. Evidence: resource provenance, commands and state traces.

### M2a — Pinned headless tick integration

On 2026-11-06, the user approved proceeding to M2b from M2a at `0090255db11d3506516336138a91ab634f6f8d9e`, subject to recording the M2a evidence. That revision passed `./scripts/setup.sh`, `./scripts/verify.sh`, `./scripts/verify.sh --horizon` and `cargo test --locked --features horizon --test horizon_movement -- --nocapture` on Linux/WSL with Rust 1.99.1, the Zig 0.14.1 C compiler wrapper, and the prepared Minecraft Java 26.3 launcher bundle. At the start of M2b, setup and the focused headless test passed again, and `sha256sum -c` matched all six hashes recorded by the baseline.

The focused test matched the baseline's zero-based tick-63 position exactly at `(0.5, 64.49520087700593, 19.449894318810372)`. The four jumps landed at ticks 23, 37, 51 and 65. The M2a report recorded explicit failures with the resource variable unset and with the movement table omitted. The evidence covers one static platform and the existing resource bundle. Fresh resource preparation, other host platforms, course loading and episode reset were outside the M2a verification. The Horizon reference was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. See the [integration guide](HORIZON_INTEGRATION.md).

### M2b — Single-agent parkour environment
The user accepted M2b on 2026-11-06 at implementation commit `589cfa750d70d9c0b23e18fd6165c6a670e64345`, based on the previously reported evidence and limitations below.

The environment loads M1 fixture geometry into Horizon, exposes reset and one-tick step, and reports grounded landing success, fall failure or time-limit truncation. On the original two-platform gap, the scripted player jumps at episode tick 9 and lands on cobblestone at tick 20. With the jump omitted, the player falls below the configured Y = 60 threshold on tick 21. Both trajectories replay identically after reset. See the [action, observation and outcome rules](ENVIRONMENT.md).

Verification on Linux/WSL used Rust 1.99.1, the Zig 0.14.1 C compiler wrapper, and the same prepared launcher bundle as M2a, with `DISPLAY` and `WAYLAND_DISPLAY` unset. `./scripts/setup.sh` and `./scripts/verify.sh` passed, including 18 course and fixture tests and the tooling failure checks. `./scripts/verify.sh --horizon` passed all 29 correctness tests and skipped the opt-in throughput measurement. `cargo test --locked --features horizon --test horizon_movement --test parkour_environment -- --nocapture` passed all nine focused tests. `git diff --exit-code 0090255 -- tests/horizon_movement.rs` passed, and the Horizon reference checkout was clean at the pinned commit before and after verification.

`cargo test --locked --features horizon --test parkour_environment sprints_and_jumps_across_the_existing_gap_then_replays -- --exact` exited 101 as expected in two runs. With `HORIZON_RESOURCES` unset it requested a prepared bundle. With the resource directory pointing to a temporary bundle omitting `cached-collision.nbt`, it reported a collision-loading error. `taskset -c 0 ./scripts/benchmark.sh 1 1` passed the reference executable's 64-tick movement and replay smoke checks.

Only the two-platform fixture's jump was evaluated for reachability. All four fixtures were checked for block placement. Determinism was verified on the same build and resource bundle. Fresh resource preparation and other host platforms remain unverified.

Two release benchmark processes averaged 267,145 environment ticks/s and 268,379 direct native ticks/s on the same gap route, excluding initialization and resets. The per-run wrapper delta changed sign. The published flat-platform baseline is 244,531 ticks/s. The release linker reported that it ignored a deprecated optimization setting. [Benchmark command and conditions](ENVIRONMENT.md#throughput).

## M3 — Correctness and physics validation

The user accepted M3 on 2026-11-06 at verified commit `9653ffab362816381a5a6f753b415508ec4b092e` with full vanilla local-player wall/sprint parity still unresolved. The project suite passed lifecycle, reset, and controlled-tick regression tests on the pinned Horizon build. Five native comparisons matched over 649 ticks, and 160 resets replayed 20,768 ticks exactly. Vanilla ledge-backoff parity passed on both pinned JARs. The vanilla sprint scene exposed a minor wall-collision and sprint-state discrepancy in its server-actor oracle. See the [M3 verification report](PHYSICS_VALIDATION.md) for commands, scope, and the first divergent tick.

## M4 — Independent environments

### M4a — Sequential isolation

The user accepted M4a at `be743859783a6cdab447aca9761671be7fa61858` based on the reported correctness and performance evidence. A set owns one Horizon world, player and episode per slot and shares one prepared resource bundle.

Setup and both verification modes passed. Horizon verification passed 36 correctness tests and skipped two opt-in benchmarks. The focused isolation tests compared 27,840 interleaved steps at 1, 16 and 128 slots in forward and reverse order, including mixed courses, staggered resets and separate RNG streams. The 11 focused Horizon integration tests and the reference executable's 64-tick movement and replay smoke checks passed. All six resource hashes matched.

At 128 slots on one logical CPU, median aggregate throughput was 302.4 k ticks/s on the gap and 324.6 k ticks/s on the flat platform. Warm allocator growth was about 18.3 and 17.7 KiB per additional slot, respectively. These release runs used static one-chunk fixtures, one prepared 26.3 bundle and same-build determinism. Larger worlds and counts were outside the measurement. The M3 vanilla minor wall collision and sprint parity limitation remains open. [Ownership, commands and results](INDEPENDENT_ENVIRONMENTS.md).

### M4b — Synchronous batch stepping and scaling

The user accepted M4b at `0af0026a5b2359285ef156828fab02f5ce7db8ad` based on the reported verification and benchmarks. That revision includes the batch implementation at `a0ada3415dc08331a0caf8d629b4d141df88ee7b` and the benchmark harness at `6abd8a221b15c6b189b6a0c34ef64038596c00f5`.

The recorded Horizon verification suite passed all 39 correctness tests, including batch parity with individual stepping, interleaved resets and atomic input rejection. All 50 opt-in benchmark processes completed across five counts from 1 to 1,024 and five course layouts. At 1,024 slots, batch medians ranged from 159.6 to 229.0 k aggregate ticks/s. The large layout used 131.65 MiB of warm process RSS and the mixed layout used 72.73 MiB. [Verification commands and scaling report](BATCH_SCALING.md).

Throughput declined at larger counts, and repeating larger worlds increased memory use and initialization time. If a native Horizon tick fails, the batch can be partially advanced and returns its completed prefix. Recovery from an induced native error was outside the reported checks. Vanilla local-player wall contact and sprint parity remains unresolved. [API contract](ENVIRONMENT.md#synchronous-batch-stepping), [M3 parity evidence](PHYSICS_VALIDATION.md#vanilla-evidence).

## M5 — Procedural parkour generation

### M5a — Deterministic course generation

The user accepted M5a at verified revision `100dbebc908612f9b32871261bed8c5822d0e1d6`, which records the evidence for implementation commit `be354c4985198ef8ed8d4606c0661cd3f00e1d19`. The three level platform families generate complete v1 courses from explicit seeds and bounded parameters. Plain verification passed 24 correctness tests, and Horizon verification passed 48 with three opt-in benchmarks skipped. The recorded checks include 3,000 seed and family combinations, byte-identical CLI exports, matching resource hashes, and three controlled-tick smoke routes with two goal landings and one intermediate landing. [Exact commands and results](GENERATION.md#verification).

Generator validation establishes structural validity. The smoke routes provide physical evidence for those routes on the pinned Horizon build and prepared Minecraft 26.3 bundle. Wider physical reachability, sequence completion, fresh resource preparation, and other host platforms remain outside the accepted evidence.

### M5b1 — Single-jump reachability

The user accepted M5b1 based on the evidence at `0f2d5ea90b160dc0288029b88af406d1e344ed03`. The harness at `b006deae08d6fc57dc140ffbd601d6b52cbc91b3` searches ordinary player inputs through the pinned Horizon environment and verifies each successful trajectory by exact replay. Both M1 jump fixtures and all 200 distinct sampled M5a default straight and diagonal layouts produced replayed witnesses. A separate CLI process replayed 203 saved witnesses, including the two fixtures and an additional diagonal example. Repeated sample runs produced byte-identical summaries and witnesses. Horizon verification passed 53 correctness tests with three opt-in benchmarks skipped. Search exhaustion is unresolved. Wider parameter ranges and other default layouts were outside the evaluation, and multi-platform completion remains unverified. A successful search witness establishes reachability from the recorded initial state. It gives no measure of RL difficulty or robustness. [Commands, results and limitations](REACHABILITY.md).

### M5b2 — Parkour generator calibration and training benchmark

The user accepted M5b2 on 2026-11-06 based on the evidence at `830255930d61a05becc323db949bb23d264ee3c0`. Implementation and frozen evidence are at `dc8548a42f7a8d50fb217dc6235daf78edc0379f`. The bounded sweep found successful witnesses for 433 of 960 distinct layouts. Search left the other 527 unresolved, with no proof of impossibility. Robustness testing covered selected initial-condition perturbations, including 180 paired spawn variants and 640 replays on 32 training witnesses.

The frozen benchmark includes only witnessed-reachable layouts and contains 160 training, 20 validation and 20 evaluation courses with distinct geometry. An independent process reproduced the deterministic evidence byte for byte. Horizon verification passed 58 correctness tests and skipped three opt-in throughput measurements. Search effort has no validated interpretation as RL difficulty. Multi-platform completion and broader vanilla parity remain open. [Calibration results, frozen splits and verification commands](CALIBRATION.md).

## M6 — Reinforcement learning integration
Objective: connect the environment to an initial training experiment. Depends on M4 and M5. Deliverables: Python interface, observations, actions and rewards. Non-goals: choosing an extensive training architecture in advance. Acceptance: a reproducible small experiment runs with documented interfaces. Verification to implement: binding contract and experiment smoke tests. Evidence: commands, configuration and outputs.

### M6a1 — RL interface and baseline evaluation

The user accepted M6a1 based on the verification recorded at `6302b4b341f5c241b1e4d8b641a865bdb678e619`. The Python interface at `f1488518a4d149fb1f12fe0d8f97a275e97816e2` wraps the pinned Horizon tick in a single-agent Gymnasium environment and an explicit synchronous batch API. It uses 421 float32 features, four discrete keyboard controls and one controlled tick per applied action. The pinned setup and cross-language tests cover seeded resets, action and observation ordering, native outcome parity, atomic input rejection and partial native batch errors. [Setup and interface](PYTHON_RL.md).

The evaluator at `867c8a3f04a4a733427bbf6121e11e70b36f4fff` ran three fixed policies on the unmodified M5b2-v1 splits. On evaluation courses, the scripted policy landed two of 20 jumps, the seeded random policy landed zero and the inactive policy truncated all 20. All nine trace hashes reproduced in a separate process. Plain and Horizon verification passed 24 and 59 Rust correctness tests, respectively. Python verification passed six Python tests and a native fault test. [Results, limitations and exact verification commands](M6A1_BASELINES.md).

The evidence covers one baseline policy seed, same-build replay, and witnessed-reachable level single jumps. The fixed script used no lateral steering. Multi-platform completion, broader vanilla parity, other hosts, and cross-build determinism remain open.

### M6a2 — First PPO training experiment

The user accepted M6a2 as a reproducible completed experiment at
`c45e5a00dad70fc4e9baa4518d279f816bfd841f` with the learning failure unresolved.
One straight and two diagonal M5b1 witnesses replayed
through public policy actions with exact encoded observations and outcomes.
The opt-in PPO runner trained for 131,072 ticks on one frozen training
course at `e18c3cf001b823687fe2f640d30ef6d73bd468e8`. Its final greedy and
sampled policies each landed 0/64 episodes, compared with 64/64 for the fixed
script on that course. PPO shifted toward avoiding falls and timing out
short of the runway edge. Checkpoint evaluation reproduced in a separate
process with identical assessment metrics and all four trace hashes. The
original checkpoint and window metrics remain under `artifacts/ppo/a`.
Experiment B was gated on learning and was skipped. Frozen
evaluation courses were reserved for a future final assessment.
[Experiment, artifacts and verification](M6A2_PPO.md).

### M6a3 — Controlled reward-shaping experiment

The user accepted M6a3 as a reproducible negative experiment at
`d71b97a599399a9dd67528a4d63bb89e8947ffab`. One matched 131,072-tick PPO run added an optional
discounted runway progress potential to M6a2's native rewards. Both final
policy modes landed 0/64 times and never reached the runway-edge region.
Median sampled peak progress fell from 17.8% to 15.9% of the approach.
Neither reward configuration produced a final landing or a meaningful
improvement in the approach. The archived episode traces confirm that discounted shaping canceled
over complete trajectories. The fixed script landed 64/64 times under
the original success criterion.
Setup, base and Horizon verification, and the PPO suite passed at acceptance.
Saved-checkpoint evaluations matched all metrics and trace hashes, both
movement archives reproduced byte for byte, and the archived SHA-256 manifest
verified the original and shaped evidence.
[Comparison, archived evidence and verification](M6A3_REWARD_SHAPING.md).

### M6a4 — Diagnose exploration and train basic runway approach

Quantify action choice, persistence and progress in the two archived PPO
policies against seeded random and scripted controllers. Verify a grounded
approach task on the original training course, then train one fresh PPO
policy for 131,072 ticks with the original seed and settings. Assess 64
greedy and 64 sampled episodes under each of the approach and native
landing criteria. All policy assessments used the training course. The final checkpoint
completed 64/64 approach episodes in each mode, compared with 3/64 for
uniform random and 64/64 for the hold-W script. It landed 0/64 in each
mode under the original criterion. The learned approach uses an early
hop followed by grounded arrival. Setup, the base and Horizon suites,
the PPO and approach tests, and independent evaluation replay passed.
The user accepted M6a4 based on the evidence at
`a3491188828fcafd09864661b00e1e7f141c096f`. The approach implementation
is at `6b7ec5179f2505e1a7b885668d4720a1e843350e` with an additional
fall-reward assertion at `46f6823d18676f543b5a645010b6d2b853197b7c`.
The accepted experiment used 131,072 training ticks and reached the target
in a mean of 14 greedy ticks. Continuous grounded running and unseen-course
generalization remain untested. The original experiment archive is preserved.
[Results, artifacts and verification](M6A4_APPROACH.md).

### M6a5 — Learn a correct parkour takeoff

Validate a course-relative launch region and use Horizon's grounded jump
transition and forward movement as the success criterion. Replay the known
scripted jump and reject incorrect departures before training. Run one fresh
131,072-tick PPO experiment with the M6a4 course and settings, then evaluate
64 greedy and 64 sampled episodes against matched controllers. Measure any
clearance and native landing separately under fixed post-takeoff controls.

The final PPO checkpoint achieved 64/64 valid takeoffs in both greedy and
sampled evaluation, compared with 18/64 for random and 64/64 for the fixed
jump script. Each final PPO episode still used an early hop, followed by
a qualifying launch at tick 15. All 128 PPO launches led to native goal
landings under fixed post-takeoff controls. The setup, correctness and PPO
suites passed, and independent checkpoint evaluations reproduced the
saved metrics and traces. The user accepted M6a5 at
`866ca3743be372779099586514cba56995c890ce`. This accepts the learned
takeoff result and the fixed-control continuation evidence. The M6a5
experiment did not measure policy-controlled landings.
[Results, artifacts and reproduction](M6A5_TAKEOFF.md).

### M6a6 — Full parkour landing through PPO fine-tuning

First evaluate the frozen M6a5 checkpoint on native landing, using policy
actions from spawn through landing, falling or timeout. On the same seed-17
training course, continue from that checkpoint for 131,072 additional
environment ticks with the original sparse landing reward. Keep the
observation and action interfaces, architecture, and PPO settings.
Compare 64 greedy and 64 sampled full episodes before and after training,
including launch behavior, flight controls and native outcomes. Keep
the frozen evaluation split untouched.

The frozen policy landed 0/64 greedy and 60/64 sampled episodes. After
fine-tuning, the final policy landed 64/64 in each mode, retained 128/128
valid takeoffs, and still hopped at tick 3. Native verification and
independent evaluation replay passed. The user accepted M6a6 based on
the evidence at `05d08b5285fe209e50b31c0e1fa0d4726790abe3`. The fine-tuning
implementation and run provenance are at
`c7b2d44621372ae017fcbff31ef5fc9dc0e94730`.

Setup, the locked release builds, both Rust verification modes, Python and
PPO verification, the focused landing tests, archive checksums and the
reference movement smoke test passed. Independent checkpoint assessments
reproduced the archived metrics and movement traces. The evidence covers
one training course, one training seed and repeated deterministic initial
conditions, with no unseen-course evaluation. The tick-3 hop and the
unresolved vanilla local-player wall-contact and sprint parity issues
remain limitations.
[Results, artifacts and reproduction](M6A6_LANDING.md).

### M6b1 — Evaluate parkour policy generalization

Compare the frozen M6a5 and M6a6 checkpoints using native Horizon landing
on all 20 frozen validation courses under matched greedy and sampled
evaluation. Measure the frozen M6a6 policy on a small set of grounded
spawn perturbations of its original training course. Use movement traces
and stored validation witnesses to distinguish launch, flight, landing
and control-interface limitations. Keep the final evaluation split
reserved. This milestone runs inference only.

M6a6 landed 7/20 greedy and 53/160 sampled validation episodes, up from
4/20 and 33/160 for M6a5. Greedy straight-course performance improved,
while greedy diagonal performance stayed at 3/13 with three gains and
three regressions. M6a6 landed all 54 perturbed training-course episodes.
Both policies kept the tick-3 first hop and tick-15 second jump on
validation. All applicable suites passed, and two independent runs
reproduced the 423 episode records and traces byte for byte. The user
accepted M6b1 based on the evidence at
`81ee6bb35b587ad7a2f8b37393f9429265a477c3`. The original-course JSON
and traces also replayed exactly. Setup, locked builds, Rust and Python
suites, the movement smoke test, and resource and archive hashes passed.
The evidence covers two related checkpoints from one training seed,
20 level two-platform layouts and one prepared build. Cross-build
reproducibility, additional training seeds, multi-jump courses and
fixed-yaw reachability on the nine candidate layouts remain open.
The original archives and final evaluation split remain reserved.
[Results, artifacts and exact commands](M6B1_GENERALIZATION.md).

### M6b2 — First multi-course PPO fine-tuning experiment

Predeclare eight distinct v1-witnessed courses from the frozen training
split, four straight and four diagonal. Measure the frozen M6a6 checkpoint
before training. Continue native landing PPO from its policy and optimizer
state for exactly 131,072 additional applied ticks, one synchronous slot
per course with equal allocation. Retain the observation, action, reward,
PPO settings and training seed convention. Compare the fixed final
checkpoint with M6a6 on the eight courses, original training course and
20-course validation split using matched greedy and seeded sampled
evaluation. Measure movement and failure patterns and verify course
ordering, native resets, tick accounting, checkpoint restoration and
benchmark integrity. Reserve the final evaluation split for future work.
Review the controlled result regardless of the direction of change.

The fixed final checkpoint landed 7/8 greedy and 55/64 sampled on
the eight training courses, up from 2/8 and 23/64. Validation moved
from 7/20 and 53/160 to 8/20 and 52/160. The original course retained
64/64 landings in each mode. First and second jumps kept ticks 3 and
15 where they occurred. Second-jump frequency, launch positions and
steering changed. Each slot applied exactly 16,384 ticks, and the
independent evaluation matched the archived endpoint files byte for
byte. The user accepted M6b2 at `b374ceb13b16394843370b9cd06aa0195aafb0a9`.
Setup, locked builds, Rust, Horizon, Python and PPO suites, selection
replay, archive and resource checksums, and the reference movement smoke
test passed. T08, the four-block training course, missed all nine fixed
endpoint evaluations. The experiment used one training seed and changed
both course distribution and effective rollout size relative to M6a6.
The evaluation replay establishes reproducibility on the prepared build.
The frozen benchmark and prior evidence are retained.
[Results, artifacts and exact commands](M6B2_MULTI_COURSE_PPO.md).

### M6b3 — Controlled PPO rollout-size comparison

Start one 131,072-tick continuation from the original M6a6 policy and
Adam state. Keep M6b2's eight ordered slots, seed, interfaces, reward,
and other PPO settings. Restore the M6a6 effective rollout size of
2,048 transitions by doubling the steps per slot from 128 to 256.
Verify the configuration before training and evaluate the fixed endpoint
with the archived M6b2 protocol. Compare the saved M6b2 and M6b3 results,
including per-course validation changes, four-block movement traces,
and the difference in optimization scheduling. Reserve the held-out
split. One seed supports a paired descriptive comparison.

The fixed endpoint landed 6/8 greedy and 48/64 sampled on the training
courses, compared with M6b2's 7/8 and 55/64. Validation rose from 8/20
and 52/160 to 9/20 and 66/160. The original course kept 64/64 in each
mode. T08 still failed all nine endpoint attempts on forward reach.
The single run applied exactly 131,072 ticks and used 64 rollout
updates, compared with 128 in M6b2. All correctness suites passed,
and independent final-checkpoint inference matched the archived
evaluation byte for byte. The user accepted the reported evidence at
`ade68ff7f127a1b7e99335b260a1b87c81f2ac60`. The validation gains
came from one training seed. Doubling the rollout size also halved the
number of rollout updates. T08 remains unsolved and the final held-out
split remains reserved.
[Results, artifacts and exact commands](M6B3_ROLLOUT_SIZE.md).


### M6b4 — Broader multi-course PPO training

Continue once from the original M6a6 policy and Adam state, with the
same seed, eight slots, 256 steps per slot and 131,072 applied ticks
as M6b3. Use 32 witnessed training layouts, retaining all eight M6b3
courses. Keep the v1 interfaces and native sparse landing reward.
Reassign courses only at explicit episode resets and measure applied
ticks by course. Use the M6b3 evaluation protocol on the training
courses, original course and frozen validation courses. Reserve the
final held-out split. Inspect representative endpoint traces with
the M7a offline viewer.
[Predeclared course selection and schedule](../experiments/m6b4-plan/README.md).

The frozen 16-straight, 16-diagonal selection and reset-only least-tick
rotation completed one 131,072-tick continuation. Final training success
was 26/32 greedy and 192/256 sampled. Validation fell from M6b3's
9/20 and 66/160 to 6/20 and 54/160. The original course retained
64/64 in both modes. Correctness suites and independent checkpoint
evaluation passed, and two new trajectories work with the M7a viewer.
The 32-course run covered more training geometries and applied roughly
a quarter as many ticks per course. A single training seed cannot
establish the cause of the validation decline. The final held-out split
remains reserved. The user accepted the reported evidence at `5909fa7`.
[Results and verification](M6B4_BROADER_TRAINING.md).

### M6b5 — Increased training exposure on 32 parkour courses

Restore the final M6b4 policy and Adam state. Use the same 32 courses,
eight slots, 2,048-transition rollouts and PPO settings. Apply one
393,216-tick continuation for 524,288 ticks on the 32-course branch.
Assess the fixed endpoint on the M6b4 training, original and validation
protocol. Compare exposure, landings and movement failures with the
archived M6b3 and M6b4 results. Reserve the final held-out split.
[Frozen continuation protocol](../experiments/m6b5-plan/README.md).

One continuation completed the full budget. Training landings rose to
30/32 greedy and 234/256 sampled. Validation stayed at 6/20 greedy and
rose by one to 55/160 sampled. Forward reach remained the most frequent
validation failure. The original course retained 64/64 in each mode.
Independent final-checkpoint evaluation matched all five inference files
byte for byte. The result is ready for review and awaits acceptance.
[Results and verification](M6B5_TRAINING_EXPOSURE.md).

## M7 — Horizon visualization and replay
Objective: reconstruct and inspect courses and trajectories. Depends on M2 and M3; use generated courses when M5 is available. Deliverables: replay representation and Horizon visualization path. Non-goals: full featured editor. Acceptance: a recorded trajectory can be reconstructed and compared to its source trace. Verification to implement: replay round-trip and visual integration checks. Evidence: recording, reconstruction steps and comparison.

### M7a — First visual parkour replay

Open an M1 course in Horizon and play the archived M6a6 success and
M6b3 T08 failure offline. Reuse the pinned client rendering components
and compare the displayed state samples against headless controlled
ticks. The user accepted the reported evidence at `24f33f6`.
[Integration decision, examples and verification](M7A_REPLAY.md).

### M7b — Parkour replay debugging tools

Inspect archived movement with a fixed or following camera, orbit and
zoom, recorded path and launch markers, M1 goal bounds, and a tick-level
HUD. Compare representative M6a6, M6b3 and M6b4 episodes with their native
headless evidence. The viewer tests and graphical checks passed. The user
accepted the reported evidence at `c789a749e19122cdc61ceb801db15b3f8168a57c`.
[Controls, diagnoses, and verification](M7B_REPLAY_DEBUGGING.md).

## M8 — Authored six-jump overnight PPO

Train a fresh policy on one authored course from the original spawn in every
episode. Run the detached workflow with bounded smoke budgets and verify
native landings, reward accounting, restart, fixed-seed evaluations, and
standalone Horizon replays and reporting. The user launches the overnight run.
[Workflow and verification](SIX_JUMP_OVERNIGHT.md).

## M8a0 — Horizon native mod integration

Build the pinned graphical client with a Parkour AI native trait mod.
Observe its HUD and live player coordinates in a local Creative world.
Recheck headless training, M7 replay and the frozen benchmark. The
course-selection and export workflow belongs to M8a.
The native HUD, live position and F1 toggle were observed on Xvfb with
Lavapipe. Regression and integrity checks passed. The user accepted M8a0
at `18a00f51ac24c8a5c11e4a8fe20df9b633845e40`.
[API assessment, workflow and verification](M8A0_NATIVE_MOD.md).


## M8a — Course authoring in Horizon Creative

Select a bounded region, record a spawn pose and mark one landing block
using integrated-server commands. Export the live stone and cobblestone
geometry through the M1 writer and replay it through headless Horizon.
The user accepted M8a at `bdf3badff8c668f5c04b6d618d0760e25666a019`
based on the verified graphical and headless round trip.
[Workflow and verification](M8A_COURSE_AUTHORING.md).

## M8b — Archived agent ghosts in Horizon Creative

Select a complete M7 episode and its M1 course in the native client.
Validate the exact live geometry, then draw the recorded player poses
with pause, step, reset, restart and a compact HUD. A successful and
failed PPO attempt were observed in the graphical client. The user
accepted the reported evidence at `b35d720eaf9b8f0d318032667abcd2cee47c8cd5`.
[Workflow and verification](M8B_NATIVE_REPLAY.md).

## M8c1 — Training history and saved snapshots in Horizon Creative

Index durable training summaries and saved evaluation traces offline.
Browse experiments and select recordings inside the native mod. Reuse
M8b's live geometry validation and recorded-pose playback.
The six-jump archive was browsed in Horizon and its early, intermediate
and best/final attempts were verified graphically. The user accepted M8c1
against `6729540e7c2e9eb6ae0177f1019e967acbf0f4ac` on the reported
verification of three indexed experiments and 76 snapshots, six-jump
training metrics, early through completed ghost playback and independent
player movement. [Workflow and verification](M8C1_TRAINING_HISTORY.md).

## M8c2 — Launch and monitor external PPO in Horizon Creative

Launch an allowlisted overnight trainer preset from the integrated
Creative owner session. Read durable status, request a cooperative stop,
and refresh the existing snapshot browser while training runs
independently. The bounded six-jump smoke verified live progress, a new
ghost, game exit, reconnection and safe stop. The user accepted M8c2
against `45ce3000c5515be576ff8e1a75f825f7591d14a7` on that evidence.
[Controls and verification](M8C2_TRAINING_CONTROLS.md).

## M8c3 — Train an exported course and loop the best training ghost

Train fresh PPO policies on validated M1 exports through the existing
detached worker. Record native episodes, publish task-ranked best
attempts, and loop their verified poses in Horizon with a live HUD.
The bounded graphical smoke verified course authoring, live metrics,
replay-boundary changes, recovery and safe stop. M8c3 is ready for
user review. [Workflow and verification](M8C3_CUSTOM_COURSE_TRAINING.md).

## M9w � Native Windows migration

User-requested migration scope: preserve WSL references and histories, copy immutable
research data with hashes, build pinned Horizon and Python/Rust on Windows MSVC,
port detached process and guarded archive access, and verify bounded PPO plus the
Creative/HUD/ghost workflow. No physics, algorithm, frozen evidence or historical
provenance changes. Acceptance requires user approval and observed Windows input.

## M10a - Relative steering and time cost

User-authorized: new custom-course runs use seven relative yaw actions and a small
per-tick penalty. Preserve old action/reward semantics, archives and physics.
Verify native turns, masks/resets, reward accounting, PPO and ghost publication.

## M10b - Penalize movement away from the goal

New custom runs add a distance-increase penalty. Keep legacy rewards and all
physics/archives unchanged. Verify displacement accounting, PPO and reports.

## M9a - Improve parkour RL controls and rewards

Use sprint-on and crouch-off requests at reset, charge requested sprint and
crouch transitions, and require a fresh jump press. Default new custom runs to
zero away and jump costs. Preserve versioned legacy controls and replay playback.
[Implementation and bounded PPO evidence](M9A_CONTROLS_REWARDS.md).

## R2a — Historical PPO evaluation integrity

User-authorized Audit 3 A03-04 remediation: bind historical checkpoint evaluation
to saved task, geometry, horizon, semantics and runtime inputs; reject changes
before deserialization and label explicit transfers separately. Preserve trusted
archives and managed worker/replay behavior. Implementation is ready for review;
acceptance remains pending. [Compatibility and verification](R2A_EVALUATION_INTEGRITY.md).

## R1a - Recoverable Windows live replay publication

User-authorized focused implementation: bounded optional replay recovery,
verified immutable retries, valid previous heads, visible disabled recording,
continued PPO and cooperative final checkpoint, with required persistence
failures remaining fatal. Preserve physics, schemas, defaults and archives.
Command-line and bounded headless tests only; graphical acceptance NOT RUN.
Implementation awaits user review and approval. See
[R1a verification and limitations](R1A_REPLAY_RECOVERY.md).


## Wave 1 - Integration and headless verification

User-authorized integration of the four existing replay, Windows worker, Swarm
and historical-evaluation fixes, retaining all five audits. Based on the already
merged development HEAD 253e379 in isolated integration/wave1, with headless
regressions. No new features, graphical control, overnight training or automatic
development-branch merge. User acceptance remains pending. See
[the integration report](remediation/WAVE_1_INTEGRATION.md) for revisions,
commands, results, remaining findings and the supervised-training boundary.


## Versioned RL Milestone 3 - Experimental reward systems

User-authorized scope: implement G0/G1/G2/A0/A1 over merged held-control v7,
observation v6 and full-map PPO v2, with immutable rewards and an independent
scored-deadline contract. Verify arithmetic, native eligibility, PPO targets,
config, restore and historical regressions using existing fixtures and bounded
implementation smokes only. No learning-quality study, course design, reward
tuning or encoder/default change. See [contracts and evidence](research/EXPERIMENTAL_REWARDS.md).
Acceptance remains pending user approval.
