# M6b4 broader multi-course PPO training

The user accepted M6b4 at `5909fa79e964e334ed3675876e6ba848b8dbcabe`
based on the verification reported below. Training on 32 courses expanded
coverage of training geometries, with 4,082–4,113 applied ticks per course
compared with 16,384 in M6b3. The final held-out split remains reserved.

The single continuation reduced validation
landings from M6b3's **9/20 to 6/20 greedy** and **66/160 to 54/160
sampled**. The final checkpoint landed **26/32 greedy and 192/256 sampled**
on its selected training courses. On the original eight courses it kept
**6/8 greedy** and fell from **48/64 to 44/64 sampled**. The original
M6a6 course retained **64/64 in each mode**. This seed provides no evidence
that the broader distribution improved generalization.
[M6b3 comparison](M6B3_ROLLOUT_SIZE.md),
[endpoint comparisons](../experiments/m6b4-evidence/comparison.json).

## Frozen intervention

The implementation and plan were committed at
69b74f66c8821870557799cb7e66654e3069e86b before training. The plan
retains the eight ordered M6b3 courses and adds 24 distinct training
geometries. It has 16 straight and 16 diagonal courses, gaps of one to
four blocks, shifts −3 through 0, and 16 distinct runway/goal dimension
combinations. All courses are level two-platform layouts.
[IDs, full geometry hashes, dimensions and successful native v1 replay digests](../experiments/m6b4-plan/selection.json).

Only 29 eligible frozen witnesses directly fit v1 after excluding the
original retention course. To reach 32, three additional training
courses were qualified before selection was frozen by replaying their
archived buttons with fixed look. Their exact successful v1 action
sequences are recorded separately in the selection. They add one
three-block and two four-block diagonals with different shifts and
platform dimensions. This is a selection decision made for this run.
All 32 witnesses replay to native success within 40 ticks. Witness
controls are used only in qualification and correctness tests.
[Selection rationale](../experiments/m6b4-plan/README.md).

The configuration preserves M6b3's 421 observation features, four v1
action axes, original sparse landing reward, two 64-unit Tanh layers
per network, learning rate 0.0003, minibatch size 256, four epochs,
clip range 0.2, gamma 0.99, GAE lambda 0.95, entropy coefficient 0.01,
value coefficient 0.5 and max gradient norm 0.5. The restored checkpoint
has no target-KL stopping. Episode limits remain 40 ticks and Y = 60.
[Run configuration](../experiments/m6b4-plan/config.json).

The original M6a6 checkpoint and Adam state at cumulative tick 262,144
were restored exactly. Training seed 20261106 gives segment seed
20523250. Every world in a logical slot resets to the segment seed
plus its logical slot index. PPO uses eight ordered slots, 256 steps
per slot, 2,048 transitions per rollout and 64 optimization cycles,
for exactly 131,072 applied native ticks. The SB3 epoch counter
advanced from 512 to 768 and all 12 Adam entries advanced from
4,096 to 6,144. Only the final 393,216-tick checkpoint was saved.
[Provenance and dependency versions](../experiments/m6b4-evidence/training/provenance.json),
[checkpoint record and SHA-256](../experiments/m6b4-evidence/training/training.json).

Each logical slot starts on its original M6b3 course and owns a frozen
pool of four resident native worlds, two per geometry family. The
configured seed determines the partition. At terminal reset the slot
selects the course in its pool with the fewest cumulative applied ticks,
breaking ties by frozen pool order. A single masked native step advances
the eight selected worlds and returns rows in logical slot order.
Terminal observations belong to the finished course. The following
observation belongs to the explicitly reset course. Rollout and
reporting boundaries retain the current episode and counters.

Every slot applied 16,384 ticks. Each course received 4,082–4,113 ticks,
close to the nominal 4,096. Episode lengths produced 127–292 completions
per course. Actual steps drive scheduling. The original eight courses
each had 16,384 ticks in M6b3, roughly four times their M6b4 exposure.
The scheduling mechanism implements the broader distribution with
eight slots.

## Final checkpoint evaluation

The fixed endpoint uses the M6b3 protocol. Each course has one greedy
and eight sampled episodes, with world seed 20261107 and independent
sampled action seeds 20261107–20261114. The original course also repeats
the M6a6 batched 64+64 assessment at seed 20261107. The single-slot
evaluation has 477 episodes across training, retention and validation.
All 261 shared episode identities match M6b3 exactly. The 20 frozen
validation courses retain their original order and seeds.
[Protocol and hashes](../experiments/m6b4-evidence/after/protocol.json),
[per-episode outcomes and diagnostics](../experiments/m6b4-evidence/after/episodes.jsonl).

| Group | M6b3 greedy | M6b4 greedy | M6b3 sampled | M6b4 sampled |
| --- | ---: | ---: | ---: | ---: |
| Original eight training courses | 6/8 | 6/8 | 48/64 | 44/64 |
| All selected training courses | 6/8 | 26/32 | 48/64 | 192/256 |
| Training straight | 3/4 | 13/16 | 24/32 | 95/128 |
| Training diagonal | 3/4 | 13/16 | 24/32 | 97/128 |
| Added training courses | — | 20/24 | — | 148/192 |
| Original course, M6a6 protocol | 64/64 | 64/64 | 64/64 | 64/64 |
| Validation | 9/20 | 6/20 | 66/160 | 54/160 |
| Validation straight | 4/7 | 3/7 | 25/56 | 24/56 |
| Validation diagonal | 5/13 | 3/13 | 41/104 | 30/104 |

Full training groups differ in membership. The first row is the paired
training comparison. Validation greedy success fell from 45% to 30%,
and sampled success from 41.25% to 33.75%.

Greedy validation lost V01, V10 and V11. Sampled validation had one gain
on V15 and 13 losses, distributed across V01, V08, V11, V14 and V16.
Training sampled losses were one each on T02 and T04 and two on T07.
T01 and T08 still failed all nine fixed evaluations.
[Per-course counts with course IDs](../experiments/m6b4-evidence/courses.csv).

### Training courses

T01–T08 retain M6b3 labels. Remaining labels follow the frozen selection.
Gap and signed X shift are in blocks. Online counts include completed
episodes during training. Endpoint counts use the fixed final policy.

| Course | Gap | X shift | Applied ticks | Online landings / completions | Greedy | Sampled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T01 | 1 | 0 | 4,106 | 0/133 | 0/1 | 0/8 |
| T02 | 1 | 0 | 4,099 | 142/163 | 1/1 | 7/8 |
| T03 | 2 | 0 | 4,089 | 239/275 | 1/1 | 8/8 |
| T04 | 3 | 0 | 4,092 | 59/174 | 1/1 | 7/8 |
| T05 | 1 | -1 | 4,103 | 217/220 | 1/1 | 8/8 |
| T06 | 2 | -3 | 4,082 | 85/170 | 1/1 | 8/8 |
| T07 | 3 | -1 | 4,096 | 56/173 | 1/1 | 6/8 |
| T08 | 4 | -2 | 4,102 | 1/163 | 0/1 | 0/8 |
| T09 | 1 | -1 | 4,093 | 128/162 | 1/1 | 8/8 |
| T10 | 2 | -1 | 4,097 | 122/160 | 1/1 | 7/8 |
| T11 | 1 | -1 | 4,092 | 147/158 | 1/1 | 8/8 |
| T12 | 1 | -2 | 4,096 | 155/158 | 1/1 | 8/8 |
| T13 | 1 | -1 | 4,092 | 89/134 | 1/1 | 8/8 |
| T14 | 1 | -2 | 4,100 | 36/134 | 1/1 | 7/8 |
| T15 | 2 | -2 | 4,098 | 139/157 | 1/1 | 8/8 |
| T16 | 2 | -1 | 4,096 | 90/175 | 1/1 | 8/8 |
| T17 | 2 | -2 | 4,087 | 78/161 | 1/1 | 7/8 |
| T18 | 1 | 0 | 4,092 | 284/285 | 1/1 | 8/8 |
| T19 | 1 | 0 | 4,104 | 113/168 | 1/1 | 6/8 |
| T20 | 2 | 0 | 4,102 | 58/177 | 1/1 | 6/8 |
| T21 | 2 | 0 | 4,088 | 56/178 | 1/1 | 6/8 |
| T22 | 2 | 0 | 4,102 | 49/132 | 0/1 | 5/8 |
| T23 | 2 | 0 | 4,091 | 74/183 | 1/1 | 7/8 |
| T24 | 1 | 0 | 4,095 | 231/234 | 1/1 | 8/8 |
| T25 | 1 | 0 | 4,094 | 7/127 | 0/1 | 3/8 |
| T26 | 2 | 0 | 4,113 | 28/130 | 1/1 | 1/8 |
| T27 | 1 | 0 | 4,103 | 255/256 | 1/1 | 8/8 |
| T28 | 3 | 0 | 4,096 | 56/176 | 1/1 | 7/8 |
| T29 | 1 | 0 | 4,093 | 292/292 | 1/1 | 8/8 |
| T30 | 3 | -2 | 4,099 | 0/200 | 0/1 | 0/8 |
| T31 | 4 | -1 | 4,089 | 84/145 | 1/1 | 6/8 |
| T32 | 4 | -3 | 4,091 | 0/127 | 0/1 | 0/8 |

### Validation courses

V labels retain the M6b3 frozen validation order.

| Course | Gap | X shift | Greedy M6b3 → M6b4 | Sampled M6b3 → M6b4 |
| --- | ---: | ---: | ---: | ---: |
| V01 | 2 | 0 | 1/1 → 0/1 | 1/8 → 0/8 |
| V02 | 1 | 0 | 1/1 → 1/1 | 8/8 → 8/8 |
| V03 | 1 | 0 | 1/1 → 1/1 | 8/8 → 8/8 |
| V04 | 2 | 0 | 1/1 → 1/1 | 8/8 → 8/8 |
| V05 | 3 | 0 | 0/1 → 0/1 | 0/8 → 0/8 |
| V06 | 4 | 0 | 0/1 → 0/1 | 0/8 → 0/8 |
| V07 | 3 | 0 | 0/1 → 0/1 | 0/8 → 0/8 |
| V08 | 1 | 2 | 0/1 → 0/1 | 5/8 → 1/8 |
| V09 | 1 | 1 | 1/1 → 1/1 | 8/8 → 8/8 |
| V10 | 1 | -2 | 1/1 → 0/1 | 8/8 → 8/8 |
| V11 | 2 | 1 | 1/1 → 0/1 | 4/8 → 0/8 |
| V12 | 2 | 2 | 0/1 → 0/1 | 0/8 → 0/8 |
| V13 | 1 | 2 | 0/1 → 0/1 | 0/8 → 0/8 |
| V14 | 3 | 1 | 1/1 → 1/1 | 8/8 → 7/8 |
| V15 | 3 | -3 | 0/1 → 0/1 | 0/8 → 1/8 |
| V16 | 3 | -3 | 1/1 → 1/1 | 8/8 → 5/8 |
| V17 | 4 | -1 | 0/1 → 0/1 | 0/8 → 0/8 |
| V18 | 2 | 3 | 0/1 → 0/1 | 0/8 → 0/8 |
| V19 | 2 | 3 | 0/1 → 0/1 | 0/8 → 0/8 |
| V20 | 3 | 2 | 0/1 → 0/1 | 0/8 → 0/8 |

## Movement and failures

The same diagnostics classify native outcomes and feet-center geometry
as M6b3. A primary failure category follows the existing classifier's
priority order. A timeout can also have a lateral or clearance signature.
Strict clearance and native landing measure different events.

| Diagnostic | Shared training M6b3 → M6b4 | Validation M6b3 → M6b4 |
| --- | ---: | ---: |
| Qualifying takeoff | 72/72 → 70/72 | 176/180 → 175/180 |
| Strict gap clearance | 63/72 → 59/72 | 72/180 → 58/180 |
| Insufficient forward reach | 9 → 13 | 63 → 71 |
| Lateral miss at the far lip | 0 → 0 | 42 → 41 |
| Clearance without native landing | 9 → 9 | 0 → 2 |
| Early launch failure | 0 → 0 | 0 → 2 |
| Native falls | 18 → 22 | 100 → 115 |
| Native timeouts | 0 → 0 | 5 → 5 |

All 180 validation episodes still made their first hop on tick 3.
Second launches changed from 84 at tick 15 and seven at tick 16 to
100 at tick 15. On the 91 paired validation episodes with a second
launch at both endpoints, mean distance before the near lip was
0.862 → 0.859 blocks and forward velocity 0.278 → 0.284 blocks/tick.
Mean launch X/Z moved from 1.392/3.105 to 1.161/3.108. These averages
do not establish improved launch placement across individual layouts.

The 53 paired training second launches moved from a mean 0.542 blocks
beyond the near lip to 0.406 beyond it. Mean forward velocity changed
0.258 → 0.254 blocks/tick and launch X/Z 0.938/2.523 → 0.672/2.387.
Across all 32 courses, 283/288 episodes had a qualifying takeoff and
224/288 had strict clearance.

Validation airborne strafe inputs rose from 1,601/4,002 ticks (40.0%)
to 1,842/4,204 (43.8%). A inputs fell 1,215 → 1,160 and D inputs rose
386 → 682. Shared-training strafe use remained close, 508/1,638 (31.0%)
to 537/1,739 (30.9%), while A/D counts changed from 392/116 to 357/180.
Airborne counts use the pre-action native grounded flag.

- V01 and V11 lost greedy landings on insufficient forward reach.
  V01 ended at Z = 6.651 below the platform, compared with its
  M6b3 landing at Z = 7.056. V11 ended at Z = 6.752 below platform
  height, compared with its earlier landing at Z = 7.289.
- V10 crossed the far lip inside the lateral span and above platform
  height, then timed out at tick 40. Its earlier greedy policy landed
  at tick 14. All eight sampled final episodes still landed.
- V08 sampled success fell 5/8 → 1/8. V16 fell 8/8 → 5/8 while
  retaining its greedy landing. V15 gained one sampled landing but
  its greedy attempt still failed forward reach.

[Trace-derived comparison and family breakdowns](../experiments/m6b4-evidence/comparison.json),
[final trajectories](../experiments/m6b4-evidence/after/trajectories.jsonl.gz).

### Four-block layouts and retention

T08 again failed all nine endpoint episodes on forward reach. Its
greedy second launch exactly matches M6b3 at tick 15 from X/Z
0.500/2.180 with forward velocity 0.137 blocks/tick and shortfall
1.750 blocks at platform height. Sampled mean shortfall worsened
from 0.800 to 1.240 blocks. Training produced one landing in
163 completed T08 episodes, compared with M6b3's 28/682.

Added four-block T31 landed 1/1 greedy and 6/8 sampled. Its greedy
second launch was at tick 15 from X/Z 1.163/3.412 with forward
velocity 0.295 blocks/tick and native landing on tick 26. Added
four-block T32 failed 0/9, including a greedy timeout after three
jumps. Together the three four-block training courses landed 7/27.
The two validation four-block courses still failed all 18 episodes
on forward reach. M6b3 did not evaluate T31 or T32, so their endpoint
success does not establish a paired gain.

The original M6a6 course retained all 64 greedy and 64 sampled native
landings. Its matched single-slot trajectories still hopped at tick 3
and launched again at tick 15.
[Original-course retention metrics](../experiments/m6b4-evidence/after/original-64.json).

## Training and PPO diagnostics

The run completed 3,370 successful landings, 2,177 falls and 133 timeouts
in 5,680 completed episodes. Mean return was 0.210 and mean episode
length 23.05 ticks. Online success on the eight shared courses was
799/1,471, compared with 3,644/6,233 in M6b3. First-window success
was 316/765 (41.3%), rising to
522/675 (77.3%) in the last window. Episode totals count completions,
including episodes that began in a previous reporting window.
Active partial episodes at budget exhaustion contribute their applied ticks.

| Additional ticks | Online landings / completions | Mean return | Mean length |
| --- | ---: | ---: | ---: |
| 16,384 | 316/765 | −0.141 | 21.29 |
| 32,768 | 354/764 | −0.059 | 21.40 |
| 49,152 | 376/745 | 0.042 | 22.04 |
| 65,536 | 421/717 | 0.198 | 22.89 |
| 81,920 | 427/669 | 0.296 | 24.42 |
| 98,304 | 464/670 | 0.404 | 24.49 |
| 114,688 | 490/675 | 0.476 | 24.26 |
| 131,072 | 522/675 | 0.567 | 24.23 |

| Training diagnostic | M6b3 | M6b4 |
| --- | ---: | ---: |
| Online landings / completions | 3,644/6,233 | 3,370/5,680 |
| Training-window time, seconds | 21.08 | 25.31 |
| Applied ticks/s across windows | 6,219 | 5,178 |
| Optimization time, seconds | 7.61 | 8.99 |
| Batch creation through checkpoint save, seconds | 21.90 | 26.16 |
| Last logged loss | 0.00026 | −0.00054 |
| Last policy-gradient loss | −0.01024 | −0.00761 |
| Last value loss | 0.05437 | 0.06608 |
| Last entropy loss | −1.77651 | −1.72632 |
| Last explained variance | 0.90108 | 0.80971 |
| Last approximate KL | 0.00966 | 0.00717 |
| Last clip fraction | 0.11279 | 0.03992 |

Diagnostics sample the last optimization cycle of each reporting window.
Both continuations used CPU 0 and the same locked Python dependencies.
Verification workloads ran concurrently on this host. Wall-clock
differences include scheduling overhead and host contention.
[Timing, per-course counts and PPO diagnostics](../experiments/m6b4-evidence/training/windows.json).

The broader run learned many added geometries within the fixed budget,
including one added four-block course. The paired validation and shared
training counts declined. The outcome is consistent with distributing
a fixed budget over more geometries, without a validation benefit at
this seed. Course distribution changes the experienced trajectories and
episode boundaries. This single seed does not distinguish insufficient
per-course exposure from other optimization effects or establish
performance across independent training seeds. Positive-shift training
witnesses were outside the selected compatible set. The prepared
Horizon build retains the local-player wall-contact and sprint parity
limitations recorded in the preceding experiments.

## M7a replay diagnostics

The existing standalone workflow consumed both exported final trajectories
and rendered their launch and terminal samples under Xvfb with Mesa
Lavapipe. The successful T31 avatar is supported on the outlined goal
at tick 26. Failed T08 is below platform height at tick 32.
Native replay tests compare every serialized frame against a fresh
headless action replay.

~~~sh
target/release/replay-viewer \
  --course experiments/m6b4-evidence/replay/success-course.json \
  --trace experiments/m6b4-evidence/replay/success-episode.json
target/release/replay-viewer \
  --course experiments/m6b4-evidence/replay/failure-course.json \
  --trace experiments/m6b4-evidence/replay/failure-episode.json
~~~

[Successful terminal snapshot](../experiments/m6b4-evidence/replay/success.png),
[failed terminal snapshot](../experiments/m6b4-evidence/replay/failure.png).

The graphical check used the full prepared bundle at
.local/m7a-graphics, Xvfb display 91 with an Xauthority cookie, and
the Lavapipe Vulkan ICD. The logged snapshot commands exercised tick 15
and the terminal tick of each trace.
[Graphical command output](../experiments/m6b4-evidence/verification/graphical.txt).

## Verification and reproduction

The recorded host used Rust 1.99.1, Python 3.12.14, NumPy 2.4.2,
Gymnasium 1.2.3, PyTorch 2.9.1+cpu, SB3 2.7.1 and maturin 1.12.6.
Cargo and UV lock hashes, CPU affinity, source commit, resource hashes,
and checkpoint hashes are recorded with the run.

~~~sh
export HORIZON_RESOURCES=/mnt/c/Users/benyo/AppData/Roaming/horizon-launcher/versions/v0.2.50/.local/horizon-client/26.3
export RUST_TEST_THREADS=1 CARGO_BUILD_JOBS=3
unset DISPLAY WAYLAND_DISPLAY
./scripts/setup.sh
uv lock --check
uv sync --locked --no-install-project --group ppo
. .venv/bin/activate
cargo build --release --locked --features viewer --bin replay-viewer --bin parkour-benchmark
maturin develop --release --locked

./scripts/verify.sh
./scripts/verify.sh --horizon
./scripts/verify-python.sh
taskset -c 2-5 ./scripts/verify-python.sh --ppo
cargo clippy --locked --features viewer --bin replay-viewer --tests -- -D warnings
cargo test --locked --features viewer --bin replay-viewer
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  taskset -c 2-5 python -m unittest discover -s tests/ppo -p test_m6b4.py -v
target/release/parkour-benchmark check benchmark/m5b2-v1
./scripts/benchmark.sh 1 1
(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)

for manifest in experiments/*/SHA256SUMS; do
  (cd "$(dirname "$manifest")" && sha256sum -c SHA256SUMS)
done
git diff --exit-code 24f33f6 -- benchmark fixtures experiments ':(exclude)experiments/m6b4-*'
test -z "$(git status --porcelain -- benchmark fixtures)"
test "$(git -C ../horizon rev-parse HEAD)" = 41f822b659789780f58d32c63ddfb6887ea1b8bf
test -z "$(git -C ../horizon status --porcelain)"
git diff --check
~~~

These commands regenerate selection and final inference into fresh paths.
The fixed endpoint is the archived checkpoint, including its Adam state.
The single checkpoint is 819,110 bytes and follows the existing
experiment evidence convention.

~~~sh
out=artifacts/m6b4-review
evidence=experiments/m6b4-evidence
taskset -c 0 python scripts/m6b4.py select "$out/plan"
cmp experiments/m6b4-plan/config.json "$out/plan/config.json"
cmp experiments/m6b4-plan/selection.json "$out/plan/selection.json"
taskset -c 0 python scripts/m6b4.py evaluate "$out/after" --run "$evidence/training"
diff -qr "$evidence/after" "$out/after"
python scripts/summarize-m6b4.py "$evidence"
~~~

The historical training command below ran exactly once, with the frozen
plan and clean source at 69b74f6. The trainer requires a fresh output
directory and verifies the policy tensors, Adam state, architecture
and PPO settings against the original source ZIP before collection.

~~~sh
taskset -c 0 python scripts/m6b4.py train artifacts/m6b4/training
taskset -c 0 python scripts/m6b4.py evaluate artifacts/m6b4/after \
  --run artifacts/m6b4/training
taskset -c 0 python scripts/m6b4.py evaluate artifacts/m6b4/after-repeat \
  --run artifacts/m6b4/training
diff -qr artifacts/m6b4/after artifacts/m6b4/after-repeat
~~~

| Verification | Result |
| --- | --- |
| Setup, lock/sync and release builds | Passed. The existing deprecated linker optimization warning appeared. |
| Rust and Horizon | Default suite passed 24 tests. Horizon suite passed 59 tests and skipped three opt-in throughput tests. Formatting, Clippy and tooling checks passed. |
| Python and PPO | Each mode passed one native partial-batch fault test and seven Python interface tests. Final PPO suite passed 31 tests, including six focused M6b4 tests. Existing verification smoke tests retain their bounded optimizer checks. |
| Course scheduling and reset | Repeated selection matched both frozen JSON files byte for byte. All 32 witness replays succeeded. Independent native worlds matched actions, observations, rewards, outcomes, terminal observations and resets under asynchronous episode endings. A separate test verified timeout status, episode length, next-course reset observations and rejection of an active-episode reassignment. |
| Rollout and run accounting | Update-disabled preflight restored source policy and Adam state and collected a 256 × 8 rollout with 421 features and four actions. Every training window agreed on course counts, slot counts, action tallies, SB3 timesteps and epoch updates. Each slot contributed 16,384 ticks and the run applied exactly 131,072. |
| Fixed endpoint reproducibility | Independent final-checkpoint evaluation matched all five inference files byte for byte. The archived-checkpoint test repeated that check with the debug exporter. All 477 endpoint summaries matched their terminal trace and the protocol matched all shared M6b3 episode identities. |
| Viewer | Three existing native viewer tests passed. Both new exported traces matched native action replay frame by frame. The unchanged viewer consumed both through its course/trace workflow and saved launch and terminal snapshots under Xvfb and Mesa Lavapipe. |
| References and archives | All six resource hashes and every prior archive checksum matched. Benchmark integrity checked 1,140 cases, 200 frozen witnesses and their perturbation sample. The original Horizon checkout was clean at the pinned commit. Git comparison preserved all frozen benchmark files, fixtures, prior experiments and archived replay examples. The separate baseline smoke passed exact 64-tick replay and two-player isolation using its existing binary of unverified build provenance. |

The native integrity check replays benchmark witnesses as before. Policy
inference uses the declared training courses, original retention course
and validation split. The reserved final split received no policy evaluation.

The first selection command failed with ModuleNotFoundError after UV sync
removed the editable project installation. Running the required maturin
build restored it and selection then passed. A display information probe
was unavailable because xdpyinfo is absent. The viewer itself successfully
created the authenticated TCP Xvfb windows and captured all requested frames.
Xvfb printed nonfatal keyboard mapping warnings. These setup probes did
not start training. No continuation was retried.

Independent training and cross-build inference reproducibility remain
unmeasured.
[Archived command output](../experiments/m6b4-evidence/verification).
