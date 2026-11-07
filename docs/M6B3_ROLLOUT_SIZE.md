# M6b3 controlled PPO rollout-size comparison

The user accepted M6b3 at
`ade68ff7f127a1b7e99335b260a1b87c81f2ac60` based on the reported
comparison and verification below. This includes the passing Rust,
Horizon, Python and PPO suites, byte-identical independent checkpoint
evaluation, and frozen-reference integrity checks. The validation gains
came from one training seed, the rollout change also halved the number
of rollout updates, T08 remains unsolved, and the final held-out split
remains reserved.

With 2,048 transitions per rollout, the fixed M6b3 checkpoint landed
**9/20 greedy and 66/160 sampled validation episodes**, compared with
**8/20 and 52/160** for M6b2 at 1,024 transitions. Training-course
landings fell from **7/8 to 6/8 greedy** and **55/64 to 48/64 sampled**.
The original course retained **64/64 in each mode**. T08, the four-block
course, still failed all nine fixed evaluations. These are paired results
from one training seed. [M6b2 baseline](M6B2_MULTI_COURSE_PPO.md),
[M6b3 evidence](../experiments/m6b3-evidence).

## Controlled change

Effective rollout size is the total number of environment transitions
collected before one PPO optimization cycle, across all slots. M6a6
used 16 copies of one course with 128 steps per slot. M6b2 assigned
one slot to each of eight courses and kept 128 steps per slot, cutting
the rollout size in half. M6b3 changes only `ppo.n_steps`, from 128 to
256, in the saved M6b2 configuration. [M6a6 configuration](../experiments/m6a6-evidence/config.json),
[M6b2 configuration](../experiments/m6b2-evidence/training/config.json),
[M6b3 configuration](../experiments/m6b3.json),
[ordered course assignment](../experiments/m6b2-plan/selection.json).

| Setting per 131,072-tick continuation | M6a6 | M6b2 | M6b3 |
| --- | ---: | ---: | ---: |
| Environment slots | 16 | 8 | 8 |
| Steps per slot per rollout | 128 | 128 | 256 |
| Transitions per rollout | 2,048 | 1,024 | 2,048 |
| Rollout and optimization cycles | 64 | 128 | 64 |
| Minibatches per epoch | 8 | 4 | 8 |
| Epochs per cycle | 4 | 4 | 4 |
| Total epochs in segment | 256 | 512 | 256 |
| Total Adam minibatch steps in segment | 2,048 | 2,048 | 2,048 |

Both multi-course runs began from the same M6a6 ZIP at 262,144
cumulative ticks. Before collection, M6b3 compared the loaded policy
tensors and Adam state exactly against that ZIP. All 12 Adam state
entries advanced from step 4,096 to 6,144 in both runs. In M6b3 the
SB3 epoch counter advanced from 512 to 768, compared with 512 to 1,024
in M6b2. M6b3 refreshed the collection policy and bootstrapped GAE
at rollout boundaries every 256 slot steps instead of every 128.
Episode boundaries still used the same native termination and
timeout rules. Each slot applied exactly 16,384 ticks. Only the
393,216-tick checkpoint was saved and evaluated.
[Source checkpoint](../experiments/m6a6-evidence/checkpoints/000262144.zip),
[M6b3 training metadata](../experiments/m6b3-evidence/training/training.json),
[provenance](../experiments/m6b3-evidence/training/provenance.json).

Both continuations used seed 20261106, segment seed 20523250, and
segment seed plus slot index for the first reset of each world.
They used the same 421 v1 features, v1 action axes (forward/back,
left/right, jump, sprint), native reward (+1 landing, −1 fall, zero
otherwise), 40-tick limit and Y = 60 fall threshold. Both used two
64-unit Tanh layers per network, a learning rate of 0.0003, clip
range 0.2, gamma 0.99, GAE lambda 0.95, entropy coefficient 0.01,
value coefficient 0.5, max gradient norm 0.5, 256-example minibatches,
four epochs and no target-KL stopping.

## Fixed checkpoint evaluation

The M6b2 protocol runs one greedy and eight sampled episodes per
layout with world seed 20261107 and sampled action seeds
20261107–20261114. The original course also has the 64+64 M6a6
assessment at seed 20261107. All 261 single-slot episode identities
matched across checkpoints, including order and seeds. Policy inference
covered the eight training courses, the original course and the 20
frozen validation courses. The final held-out split remains reserved.
[M6b2 protocol](../experiments/m6b2-evidence/after/protocol.json),
[M6b3 protocol](../experiments/m6b3-evidence/after/protocol.json).

| Group | M6b2 greedy | M6b3 greedy | M6b2 sampled | M6b3 sampled |
| --- | ---: | ---: | ---: | ---: |
| Selected training courses | 7/8 | 6/8 | 55/64 | 48/64 |
| Training straight | 4/4 | 3/4 | 31/32 | 24/32 |
| Training diagonal | 3/4 | 3/4 | 24/32 | 24/32 |
| Original course, M6a6 protocol | 64/64 | 64/64 | 64/64 | 64/64 |
| Validation | 8/20 | 9/20 | 52/160 | 66/160 |
| Validation straight | 4/7 | 4/7 | 26/56 | 25/56 |
| Validation diagonal | 4/13 | 5/13 | 26/104 | 41/104 |

T labels follow training slot order. V labels follow the frozen
validation order used in M6b2. Greedy counts are out of one, sampled
out of eight. Strict clearance is counted across all nine episodes.
Landing uses Horizon's native outcome. Strict clearance requires the
feet center to cross the far lip at platform height within the goal's
lateral span. A native landing can use support when the feet center
was outside that span at the lip.
[M6b2 episode records](../experiments/m6b2-evidence/after/episodes.jsonl),
[M6b3 episode records](../experiments/m6b3-evidence/after/episodes.jsonl).

| Course | Gap | X shift | Greedy | Sampled | Strict clearance |
| --- | ---: | ---: | ---: | ---: | ---: |
| T01 | 1 | 0 | 1 → 0 | 7 → 0 | 9 → 9 |
| T02 | 1 | 0 | 1 → 1 | 8 → 8 | 9 → 9 |
| T03 | 2 | 0 | 1 → 1 | 8 → 8 | 9 → 9 |
| T04 | 3 | 0 | 1 → 1 | 8 → 8 | 9 → 9 |
| T05 | 1 | −1 | 1 → 1 | 8 → 8 | 9 → 9 |
| T06 | 2 | −3 | 1 → 1 | 8 → 8 | 9 → 9 |
| T07 | 3 | −1 | 1 → 1 | 8 → 8 | 9 → 9 |
| T08 | 4 | −2 | 0 → 0 | 0 → 0 | 0 → 0 |
| V01 | 2 | 0 | 1 → 1 | 2 → 1 | 4 → 2 |
| V02 | 1 | 0 | 1 → 1 | 8 → 8 | 9 → 9 |
| V03 | 1 | 0 | 1 → 1 | 8 → 8 | 9 → 9 |
| V04 | 2 | 0 | 1 → 1 | 8 → 8 | 9 → 9 |
| V05 | 3 | 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| V06 | 4 | 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| V07 | 3 | 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| V08 | 1 | +2 | 0 → 0 | 2 → 5 | 0 → 4 |
| V09 | 1 | +1 | 1 → 1 | 7 → 8 | 4 → 7 |
| V10 | 1 | −2 | 0 → 1 | 8 → 8 | 9 → 9 |
| V11 | 2 | +1 | 1 → 1 | 2 → 4 | 2 → 5 |
| V12 | 2 | +2 | 0 → 0 | 0 → 0 | 0 → 0 |
| V13 | 1 | +2 | 0 → 0 | 0 → 0 | 0 → 0 |
| V14 | 3 | +1 | 1 → 1 | 7 → 8 | 8 → 9 |
| V15 | 3 | −3 | 0 → 0 | 0 → 0 | 0 → 0 |
| V16 | 3 | −3 | 1 → 1 | 0 → 8 | 1 → 9 |
| V17 | 4 | −1 | 0 → 0 | 0 → 0 | 0 → 0 |
| V18 | 2 | +3 | 0 → 0 | 0 → 0 | 0 → 0 |
| V19 | 2 | +3 | 0 → 0 | 0 → 0 | 0 → 0 |
| V20 | 3 | +2 | 0 → 0 | 0 → 0 | 0 → 0 |

V10 was the sole greedy validation gain. Sampled validation had 16
gains and two regressions on matched course and seed pairs. V16
accounted for eight gains, V08 for three, V11 for three, and V09 and
V14 for one each. V01 lost seed 20261112 after falling short at the far
lip. V11 lost seed 20261110 for the same diagnostic reason, alongside
its three gains. Eleven validation courses had zero landings in either
mode at both endpoints.

## Movement and failures

The native takeoff diagnostic requires a grounded-to-airborne jump
event with upward motion. The qualifying takeoff additionally requires
a forward launch from the prescribed feet-center runway region.
Each rate below uses all matched greedy and sampled episodes in the
group. Each failure gets one primary signature from the M6b2 classifier.

| Metric | Training M6b2 → M6b3 | Validation M6b2 → M6b3 |
| --- | ---: | ---: |
| Any native takeoff | 72/72 → 72/72 | 180/180 → 180/180 |
| Qualifying takeoff | 72/72 → 72/72 | 177/180 → 176/180 |
| Strict gap clearance | 63/72 → 63/72 | 55/180 → 72/180 |
| Far lip reached at platform height | 63/72 → 63/72 | 105/180 → 117/180 |
| First hop at tick 3 | 72/72 → 72/72 | 180/180 → 180/180 |
| Second launch at tick 15 | 48/72 → 52/72 | 98/180 → 84/180 |
| Second launch at tick 16 | 0/72 → 2/72 | 0/180 → 7/180 |
| Insufficient forward reach | 9 → 9 | 73 → 63 |
| Lateral miss at the far lip | 0 → 0 | 43 → 42 |
| Clearance without native landing | 1 → 9 | 2 → 0 |
| Launch before the qualifying window | 0 → 0 | 2 → 0 |
| Native falls | 10 → 18 | 115 → 100 |
| Native timeouts | 0 → 0 | 5 → 5 |

The original course kept qualifying takeoff and strict clearance in
all 64 episodes per mode at both endpoints. Every episode in that
assessment hopped at tick 3 and launched at tick 15. The mean greedy
landing X/Z moved from 1.444/7.351 to 2.056/7.114 blocks.
[Original-course metrics](../experiments/m6b3-evidence/after/original-64.json).

Among the 46 paired training episodes with a second jump at both
endpoints, mean distance before the near lip moved from +0.092 to
−0.230 blocks and post-launch forward velocity from 0.250 to 0.256
blocks/tick. On the 90 paired validation episodes with a second
jump at both endpoints, the distance moved from +1.317 to +0.895
and velocity from 0.272 to 0.278. Negative distance places the feet
center beyond the lip at the grounded pre-tick frame. On greedy T04
and T07, that second launch shifted from X/Z 0.846/2.185 to 0.518/2.311
and both still landed. On greedy T06, the policy held X = 0.500
throughout the episode and landed with zero airborne strafe inputs,
down from four such inputs.

Across ticks chosen from airborne observations, including the native
reset frames before contact, training strafe use fell from 570/1,524
(37.4%) to 508/1,638 (31.0%) and validation from 1,752/4,183 (41.9%)
to 1,601/4,002 (40.0%). Validation D use fell from 636 to 386 ticks,
while A use rose from 1,116 to 1,215. The movement changes varied
by layout.

- T01's greedy first hop accelerated from 0.072 to 0.177 blocks/tick
  at takeoff. M6b2 landed at Z = 2.390 on tick 14. M6b3 crossed the
  far lip on tick 9, then reached Z = 3.361 at platform height on tick
  14, beyond the goal's feet-center span Z ∈ [2, 3). The frame still
  had native support, followed by a second jump and a fall. All nine
  M6b3 attempts cleared the gap and failed the native landing.
- V10's greedy rollout changed from a tick-40 timeout after two
  further jumps to a tick-14 landing on the first flight. Its
  tick-3 forward takeoff speed rose from 0.072 to 0.197 blocks/tick
  and airborne D ticks fell from 11 to zero.
- V08's greedy lip crossing moved from X = 1.410 to 1.564, still
  short of the goal's X span [2, 3). Sampled seed 20261107 moved from
  X = 0.834 to 2.044 at the lip and landed.
- V16's sampled rollouts all reached the far lip within the lateral
  span at platform height, up from zero. Their second launches
  moved from Z = 1.963–2.187 to Z = 3.253–3.506. The higher
  forward reach coincided with the eight sampled landings.

[M6b2 movement traces](../experiments/m6b2-evidence/after/trajectories.jsonl.gz),
[M6b3 movement traces](../experiments/m6b3-evidence/after/trajectories.jsonl.gz).

### Four-block training course T08

T08 has a 1.5-block runway from spawn to the near lip at Z = 2,
with the far lip at Z = 6 and a goal span of X ∈ [−2, 1). Both
policies' greedy second launches began at X/Z 0.500/2.180 on tick
15, with post-launch forward velocity 0.137 blocks/tick and a
1.750-block shortfall at platform height. All nine attempts at
each endpoint failed on forward reach. Sampled shortfalls averaged
0.664 blocks in M6b2 (range 0.445–0.939) and 0.800 in M6b3 (range
0.328–2.174). M6b3's closest sample, seed 20261114, jumped on tick
16 from X/Z 0.676/2.447 at 0.247 blocks/tick. Seed 20261107 launched
on tick 15 from X/Z 0.958/2.004 at 0.116 blocks/tick and had the
largest shortfall.

The stored fixed-yaw witness replays a single sprint launch on tick
12 from X/Z 0.500/2.497 at 0.262 blocks/tick and lands at tick 23.
Native ground contact permitted that launch beyond the feet-center
runway region. The recorded policy trajectories reached the second
launch with less forward runway progress or speed than the witness.
Online training recorded 8/617 landings in M6b2 and 28/682 in M6b3.
The fixed final endpoints each landed 0/9. [Witness recipe and replay digest](../experiments/m6b2-plan/selection.json),
[recorded witness controls](../benchmark/m5b2-v1/witnesses.jsonl).

## Training and optimization

| Metric | M6b2 | M6b3 |
| --- | ---: | ---: |
| Online landings / completions | 3,953/5,974 | 3,644/6,233 |
| Online falls / timeouts | 2,004 / 17 | 2,570 / 19 |
| Mean return | 0.326 | 0.172 |
| Mean completed episode length (ticks) | 21.93 | 21.01 |
| First window landings / completions | 366/839 | 369/842 |
| Last window landings / completions | 618/729 | 573/731 |
| Training-window time (s) | 21.65 | 21.08 |
| Applied ticks/s across training windows | 6,054 | 6,219 |
| Optimization time across training windows (s) | 7.85 | 7.61 |
| Batch creation through checkpoint save (s) | 22.50 | 21.90 |

| Final optimization cycle diagnostic | M6b2 | M6b3 |
| --- | ---: | ---: |
| Logged loss | −0.00410 | 0.00026 |
| Policy-gradient loss | −0.00480 | −0.01024 |
| Value loss | 0.03098 | 0.05437 |
| Entropy loss | −1.57616 | −1.77651 |
| Explained variance | 0.90596 | 0.90108 |
| Approximate KL | 0.00321 | 0.00966 |
| Clip fraction | 0.00977 | 0.11279 |

The logs sample the last optimization cycle of each 16,384-tick
window. In all eight windows, M6b3 had higher approximate KL and
clip fraction at those logged cycles. Both runs used CPU 0 and the
same locked software versions. Throughput is the budget divided
by the sum of window wall times. Each measurement comes from one
run. [M6b2 training windows](../experiments/m6b2-evidence/training/windows.json),
[M6b3 training windows](../experiments/m6b3-evidence/training/windows.json).

The comparison isolates the configured rollout change at this seed.
The larger buffer collected twice as many transitions per course
under each collection policy, with half as many policy refreshes
and the same total number of Adam steps. The experiment measured
KL, clipping and landing changes. Effective sample diversity and
gradient noise were unmeasured. The paired evaluation seeds sample
two fixed policies. A statistically reliable causal estimate would
require independent training seeds.

## Reproduction and verification

Use a fresh output directory and a prepared Horizon 26.3 resource
bundle. These are the commands and CPU assignments used on the
recorded host.

```bash
export HORIZON_RESOURCES=/mnt/c/Users/benyo/AppData/Roaming/horizon-launcher/versions/v0.2.50/.local/horizon-client/26.3
export RUST_TEST_THREADS=1
unset DISPLAY WAYLAND_DISPLAY
./scripts/setup.sh
uv lock --check
uv sync --locked --no-install-project --group ppo
. .venv/bin/activate
maturin develop --release --locked
cargo build --release --locked --features horizon --bin parkour-benchmark

taskset -c 6-9 ./scripts/verify.sh
taskset -c 6-9 ./scripts/verify.sh --horizon
taskset -c 2-5 ./scripts/verify-python.sh
taskset -c 2-5 ./scripts/verify-python.sh --ppo
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    taskset -c 2-5 python -m unittest discover -s tests/ppo -p test_m6b2.py -v
taskset -c 10 target/release/parkour-benchmark check benchmark/m5b2-v1
taskset -c 10 ./scripts/benchmark.sh 1 1
(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
git -C ../horizon rev-parse HEAD
git -C ../horizon status --short

for prior in m6a3-evidence m6a4-evidence m6a5-evidence m6a6-evidence m6b1-evidence m6b2-evidence m6b3-evidence; do
    (cd "experiments/$prior" && sha256sum -c SHA256SUMS)
done
git diff --exit-code b374ceb -- benchmark experiments/m6a3-evidence experiments/m6a4-evidence \
    experiments/m6a5-evidence experiments/m6a6-evidence experiments/m6b1-evidence \
    experiments/m6b2-evidence experiments/m6b2-plan
test -z "$(git ls-files --others --exclude-standard -- benchmark)"
git diff --check
```

The training command ran once on clean commit
`290d12eab3ed59990aca0788a0103417be67d314`. It verifies the archived
M6b2 pretraining assessment against the source checkpoint and plan.
Use a fresh directory for a training reproduction. To independently
replay inference, use the archived training directory directly.

```bash
out=artifacts/m6b3-review
evidence=experiments/m6b3-evidence
taskset -c 0 python scripts/m6b2.py train "$out/training" \
    experiments/m6b2-evidence/before --rollout-comparison
cmp experiments/m6b3.json "$out/training/config.json"
taskset -c 0 python scripts/m6b2.py evaluate "$out/after" \
    --run "$out/training" --rollout-comparison
taskset -c 0 python scripts/m6b2.py evaluate "$out/after-repeat" \
    --run "$out/training" --rollout-comparison
diff -qr "$out/after" "$out/after-repeat"
taskset -c 0 python scripts/m6b2.py evaluate "$out/archived-replay" \
    --run "$evidence/training" --rollout-comparison
diff -qr "$evidence/after" "$out/archived-replay"
```

| Verification | Result |
| --- | --- |
| Setup and release builds | Setup, UV lock/sync, maturin and the locked Horizon exporter build passed with Rust 1.99.1 and Python 3.12.14. The linker emitted the existing deprecated optimization warning. |
| Rust and Horizon | Default verification passed 24 tests. Horizon verification passed 59 and skipped three opt-in throughput tests. Both passed formatting, Clippy and tooling. The separate reference movement smoke passed exact 64-tick replay and two-player isolation with the existing binary of unverified build provenance. |
| Python and PPO | Both modes passed one native partial-batch fault test and seven Python interface tests. PPO mode passed 25 tests. All five focused multi-course tests passed before training. |
| Preflight and tick accounting | Eight ordered worlds matched independent native worlds for observations, actions, rewards, terminal observations and masked resets. The comparison test restored policy and Adam state, collected one 2,048-tick rollout with optimizer updates mocked, and verified deterministic resets, observation/action buffer dimensions of 256 × 8 × 421 and 256 × 8 × 4, and eight minibatches with 256 rows each. The training run verified all eight windows against native counts, SB3 timesteps and its epoch counter. |
| Fixed endpoint replay | Independent evaluation from the saved final checkpoint reproduced all five evaluation files byte for byte. The archived M6b2 endpoint also replayed byte for byte in the focused test. All 522 paired endpoint summaries agreed with their terminal movement frames. |
| Frozen references | Benchmark integrity passed for 1,140 cases, 200 stored scripted witnesses and their perturbation sample. The frozen benchmark Git comparison and all archive hashes passed. All six resource hashes matched, and the Horizon reference checkout was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. |

Inference reproducibility was verified on this prepared build.
Independent training and cross-build reproducibility remain untested.
The benchmark here covers level two-platform layouts. The prepared
Horizon build retains the local-player wall-contact and sprint
parity limitations described in M6b2.
[Reference limitations](M6B2_MULTI_COURSE_PPO.md#reproduction-and-verification).
