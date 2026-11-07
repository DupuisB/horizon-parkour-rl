# M6b2 multi-course PPO continuation

The fixed final checkpoint improved landing on the eight training
courses from **2/8 to 7/8 greedy** and **23/64 to 55/64 sampled**.
On the 20 unseen validation courses, greedy improved from **7/20 to
8/20** and sampled moved from **53/160 to 52/160**. The two modes
combined had 60 validation landings at each endpoint. The original
course retained 64/64 landings in each mode under the M6a6 protocol.
[Pretraining evidence](../experiments/m6b2-evidence/before),
[final evidence](../experiments/m6b2-evidence/after),
[fixed checkpoint](../experiments/m6b2-evidence/training/checkpoints/000393216.zip).

## Plan and protocol

The deterministic rule selected four straight and four diagonal
training layouts with distinct geometry hashes and replayed a stored
successful v1 witness on each. Gap lengths span one to four blocks,
runways span 0.5 to 2.5 blocks, and diagonal shifts span −1 to −3 blocks.
The selection was committed at `c45a1df` and the frozen pretraining
assessment at `24cf187` before any optimization. The original seed-17
course was reserved for retention. Training used a fixed slot per
selected course and 16,384 ticks per slot. Native resets preserved
the slot's course, spawn and world seed. Witness controls were confined
to the eligibility replay. [Predeclared rule, course IDs, hashes and configuration](../experiments/m6b2-plan).

The run loaded M6a6 at 262,144 cumulative ticks and compared the loaded
policy tensors and Adam state against the source ZIP exactly. It used
421 v1 features, four v1 action controls and the original sparse
reward, with +1 for native landing, −1 for a fall and zero at the
time limit. It retained the 40-tick limit, Y = 60 fall threshold,
two 64-unit Tanh layers per network, all PPO settings and the
continuation seed convention. The base seed 20261106 and starting
tick yielded segment seed 20523250. Eight slots × 128 steps formed a
1,024-tick rollout with 256-example minibatches and four PPO epochs.
The optimizer ran 128 rollouts and saved the fixed 393,216-tick
checkpoint. There was one training run.
[Run provenance](../experiments/m6b2-evidence/training/provenance.json).

Each endpoint used the M6b1 inference protocol for all 29 layouts.
Each layout ran once greedily and once per action seed 20261107–20261114.
The single-slot world reset seed was 20261107. Both endpoints also ran
the original M6a6 assessment of 64 greedy and 64 sampled batched
episodes on seed 17 with seed 20261107. Validation ran as endpoint
inference. The frozen final 20 courses remain reserved for policy
evaluation. [Matched evaluation protocol](../experiments/m6b2-evidence/after/protocol.json),
[M6b1 methods and definitions](M6B1_GENERALIZATION.md#protocol).

## Per-course landing results

T01–T08 follow slot order, and V01–V20 use the M6b1 manifest order.
Greedy counts are out of one, sampled out of eight. T/C counts valid
takeoff and strict lip clearance across all nine episodes. Native
success uses Horizon's landing event and goal support checks.
[Per-episode measurements before](../experiments/m6b2-evidence/before/episodes.jsonl),
[per-episode measurements after](../experiments/m6b2-evidence/after/episodes.jsonl).

| Course | Generator seed | Gap | X shift | Runway | Greedy | Sampled | T/C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T01 | 25 | 1 | +0 | 0.5 | 0 → 1 | 0 → 7 | 9/9 → 9/9 |
| T02 | 8 | 1 | +0 | 2.5 | 0 → 1 | 7 → 8 | 9/7 → 9/9 |
| T03 | 31 | 2 | +0 | 0.5 | 1 → 1 | 8 → 8 | 9/9 → 9/9 |
| T04 | 2 | 3 | +0 | 1.5 | 0 → 1 | 0 → 8 | 9/0 → 9/9 |
| T05 | 29 | 1 | -1 | 1.5 | 1 → 1 | 8 → 8 | 9/9 → 9/9 |
| T06 | 2 | 2 | -3 | 1.5 | 0 → 1 | 0 → 8 | 9/0 → 9/9 |
| T07 | 2 | 3 | -1 | 1.5 | 0 → 1 | 0 → 8 | 9/0 → 9/9 |
| T08 | 29 | 4 | -2 | 1.5 | 0 → 0 | 0 → 0 | 9/0 → 9/0 |
| O01 | 17 | 1 | +0 | 3.5 | 1 → 1 | 8 → 8 | 9/9 → 9/9 |

| Course | Generator seed | Gap | X shift | Runway | Greedy | Sampled | T/C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V01 | 21 | 2 | +0 | 4.5 | 1 → 1 | 2 → 2 | 9/4 → 9/4 |
| V02 | 19 | 1 | +0 | 0.5 | 1 → 1 | 8 → 8 | 9/9 → 9/9 |
| V03 | 18 | 1 | +0 | 3.5 | 1 → 1 | 4 → 8 | 2/8 → 8/9 |
| V04 | 11 | 2 | +0 | 0.5 | 1 → 1 | 8 → 8 | 9/9 → 9/9 |
| V05 | 10 | 3 | +0 | 4.5 | 0 → 0 | 0 → 0 | 9/0 → 7/0 |
| V06 | 26 | 4 | +0 | 2.5 | 0 → 0 | 0 → 0 | 9/0 → 9/0 |
| V07 | 4 | 3 | +0 | 4.5 | 0 → 0 | 0 → 0 | 9/0 → 9/0 |
| V08 | 7 | 1 | +2 | 4.5 | 0 → 0 | 4 → 2 | 9/2 → 9/0 |
| V09 | 19 | 1 | +1 | 0.5 | 0 → 1 | 7 → 7 | 9/2 → 9/4 |
| V10 | 2 | 1 | -2 | 1.5 | 1 → 0 | 8 → 8 | 9/9 → 9/9 |
| V11 | 7 | 2 | +1 | 4.5 | 1 → 1 | 4 → 2 | 9/5 → 9/2 |
| V12 | 19 | 2 | +2 | 0.5 | 0 → 0 | 0 → 0 | 9/0 → 9/0 |
| V13 | 19 | 1 | +2 | 0.5 | 0 → 0 | 0 → 0 | 9/0 → 9/0 |
| V14 | 13 | 3 | +1 | 1.5 | 0 → 1 | 0 → 7 | 9/0 → 9/8 |
| V15 | 11 | 3 | -3 | 0.5 | 0 → 0 | 0 → 0 | 9/0 → 9/0 |
| V16 | 20 | 3 | -3 | 2.5 | 1 → 1 | 8 → 0 | 9/7 → 9/1 |
| V17 | 26 | 4 | -1 | 2.5 | 0 → 0 | 0 → 0 | 9/0 → 9/0 |
| V18 | 24 | 2 | +3 | 0.5 | 0 → 0 | 0 → 0 | 9/0 → 9/0 |
| V19 | 19 | 2 | +3 | 0.5 | 0 → 0 | 0 → 0 | 9/0 → 9/0 |
| V20 | 19 | 3 | +2 | 0.5 | 0 → 0 | 0 → 0 | 9/0 → 9/0 |

| Group | M6a6 greedy | Final greedy | M6a6 sampled | Final sampled |
| --- | ---: | ---: | ---: | ---: |
| Selected training courses | 2/8 (25.0%) | 7/8 (87.5%) | 23/64 (35.9%) | 55/64 (85.9%) |
| Training straight | 1/4 | 4/4 | 15/32 | 31/32 |
| Training diagonal | 1/4 | 3/4 | 8/32 | 24/32 |
| Original course, M6a6 protocol | 64/64 | 64/64 | 64/64 | 64/64 |
| Validation | 7/20 (35.0%) | 8/20 (40.0%) | 53/160 (33.1%) | 52/160 (32.5%) |
| Validation straight | 4/7 | 4/7 | 22/56 | 26/56 |
| Validation diagonal | 3/13 | 4/13 | 31/104 | 26/104 |

All 37 changes on the matched training rollouts were gains. On
validation, two greedy courses improved (V09 and V14) and one
regressed (V10). Sampled runs had 13 gains and 14 regressions on
matched course/seed pairs. V14 gained seven sampled landings while
V16 lost eight. Sampled straight gains were concentrated on V03.
M6b1's earlier M6a5 comparator landed 4/20 greedy and 33/160 sampled.
The M6b2 endpoint kept most of that improvement over M6a5 while
showing little aggregate change relative to M6a6.
[M6b1 validation comparison](M6B1_GENERALIZATION.md#native-landing-results).

## Movement and failure patterns

Every first native jump was at tick 3 in all 261 matched episodes at
each endpoint. On short runways that first jump could clear the gap.
Second jumps on the training layouts rose from 16/72 to 48/72 and
on validation from 82/180 to 98/180. Every second jump still occurred
at tick 15. The six third jumps in final validation occurred at tick
27, as did all ten before training. The final policy changed whether
the second jump occurred and where it took off. The observed jump
ticks remained fixed across geometries.

- **Launch location and reach.** Greedy T02 gained a tick-15 launch
  at X = 0.500, Z = 2.390, 0.610 blocks before the lip, with forward
  velocity 0.262 blocks/tick. It had been 0.523 blocks short at
  platform height. Greedy T04 and T07 gained second jumps at
  X = 0.846, Z = 2.185 with forward velocity 0.246 blocks/tick.
  The feet center was already 0.185 blocks past the runway lip at
  launch, with native ground contact still present. Both had been
  roughly 1.53 blocks short at height and both landed after training.
  In contrast, T01 landed at tick 14 by slowing the first flight,
  with forward displacement falling from 7.455 blocks at the failed
  terminal frame to 1.890 at landing. T08 still missed all nine
  attempts. Its greedy second jump had forward velocity 0.137
  blocks/tick and its at-height shortfall fell from 2.523 to 1.750
  blocks. Among the 81 matched validation episodes with a second
  jump at both endpoints, mean forward velocity fell from 0.289
  to 0.275 blocks/tick and mean distance from the near lip at launch
  increased from 0.808 to 1.416 blocks.
- **Steering and alignment.** Counting controls chosen from airborne
  observations, including native reset frames before ground contact,
  A/D use rose from 425/1,394 to 570/1,524 ticks on training and
  from 1,348/4,044 to 1,752/4,183 on validation. Validation D use
  rose from 192 to 636 ticks. On greedy V09, the first at-height lip
  crossing moved from X = 0.799 outside the goal to X = 1.208 inside
  it, with a native landing on tick 14. V08 moved from X = 1.138 to
  X = 1.410 at its greedy crossing and still missed the goal span
  [2, 3). V10's greedy rollout crossed within the span but used D
  on 11 airborne ticks and ended 1.685 blocks laterally from spawn,
  falling after its former tick-14 landing opportunity. The courses
  show alignment gains and regressions. Validation strict clearance
  stayed at 55/180 and at-height far-lip reach fell from 109/180 to
  105/180.
- **Retention.** All original-course episodes in the 64+64 regression
  at each endpoint hopped at tick 3, jumped at tick 15 and landed at
  tick 26. The greedy launch and landing positions were the same
  (X/Z 1.294/3.361 and 1.444/7.351 blocks). Across the nine single-slot
  controls, the mean sampled-and-greedy second-jump distance to the
  lip moved from 0.664 to 0.733 blocks, with similar mean forward
  speeds of 0.286 blocks/tick. The original course retained native
  landing despite changes in steering. [Original-course regression](../experiments/m6b2-evidence/after/original-64.json).

The trajectory changes include speed control and whether the policy
can jump again on the available support, in addition to lateral
inputs. They support adaptation within a fixed timing pattern.
The reported launch position is pre-tick and velocity is post-tick.
Per-episode records include final displacement in X/Z relative to
spawn, takeoff and crossing positions, and the at-height shortfall
on the last excursion when measurable.
[Pretraining trajectories](../experiments/m6b2-evidence/before/trajectories.jsonl.gz),
[final trajectories](../experiments/m6b2-evidence/after/trajectories.jsonl.gz).

| Primary failure signature | Training before | Training after | Validation before | Validation after |
| --- | ---: | ---: | ---: | ---: |
| Insufficient forward reach at platform height | 38 | 9 | 70 | 73 |
| Incorrect lateral movement at the far lip | 0 | 0 | 44 | 43 |
| Clearance without native landing | 9 | 1 | 5 | 2 |
| No meaningful grounded approach and no valid takeoff | 0 | 0 | 1 | 0 |
| Launch before the qualifying approach window | 0 | 0 | 0 | 2 |
| Total failures | 47 | 10 | 120 | 120 |

All failed training-course evaluations ended in native falls. On
validation, falls and timeouts went from 113 and seven to 115 and
five. M6b1's diagnostic classifier assigns timeouts with crossing
evidence to the corresponding crossing category. It uses feet-center
geometry for valid takeoff and clearance, so those counts can differ
from native success or second-jump counts.

## Training quality

The run applied exactly 131,072 native ticks across eight slots.
The action tallies, native batch counts and SB3 timestep counter
agreed in every window. Episode totals count completions, so
partial episodes crossing a window boundary are reported in the window
where they end. Across the run, 3,953 of 5,974 completed episodes
landed, 2,004 fell and 17 timed out. Mean return was 0.326 and mean
length was 21.93 ticks. Throughput was 6,054 applied ticks/s across
the 21.65 seconds of training windows. The continuation took 22.50
seconds from batch creation through checkpoint save on one pinned
logical CPU. Verification ran on separate CPU indices during training.
[Full training windows, losses and timing](../experiments/m6b2-evidence/training/windows.json).

| Additional ticks | Landings / episodes | Mean return | Mean length | PPO entropy loss | Explained variance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 366/839 | −0.126 | 19.43 | −1.986 | 0.997 |
| 32,768 | 385/819 | −0.051 | 20.00 | −1.965 | 0.920 |
| 49,152 | 450/748 | 0.207 | 21.88 | −1.782 | 0.866 |
| 65,536 | 490/717 | 0.367 | 22.85 | −1.653 | 0.832 |
| 81,920 | 560/725 | 0.546 | 22.64 | −1.595 | 0.961 |
| 98,304 | 547/711 | 0.541 | 23.03 | −1.402 | 0.887 |
| 114,688 | 537/686 | 0.566 | 23.84 | −1.405 | 0.960 |
| 131,072 | 618/729 | 0.700 | 22.51 | −1.576 | 0.906 |

PPO columns summarize the last update in each window. In the final
update, the logged loss was −0.00410, policy-gradient loss −0.00480,
value loss 0.03098, approximate KL 0.00321 and clip fraction 0.00977.
The cumulative PPO epoch counter advanced from 512 to 1,024.
Training success improved from 43.6% in the first window to 84.8%
in the last. Original-course retention and the training traces
showed no evidence of catastrophic forgetting or collapse at the
fixed endpoint. The four-block T08 remained the weakest slot with
eight native landings in 617 online episodes, including one in the
last window.

| Slot | Ticks | Landings / episodes | Mean return | Mean length |
| --- | ---: | ---: | ---: | ---: |
| T01 | 16,384 | 75/567 | −0.735 | 28.88 |
| T02 | 16,384 | 603/630 | 0.919 | 26.00 |
| T03 | 16,384 | 1,146/1,162 | 0.972 | 14.09 |
| T04 | 16,384 | 385/692 | 0.113 | 23.67 |
| T05 | 16,384 | 941/954 | 0.975 | 17.17 |
| T06 | 16,384 | 424/660 | 0.300 | 24.81 |
| T07 | 16,384 | 371/692 | 0.072 | 23.66 |
| T08 | 16,384 | 8/617 | −0.971 | 26.51 |

## Reproduction and verification

Use a prepared Horizon 26.3 resource bundle and a fresh output
directory. The recorded host used the CPU indices below. Evaluation
replays are independent inferences from the archived checkpoints.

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

out=artifacts/m6b2-review
evidence=experiments/m6b2-evidence
taskset -c 0 python scripts/m6b2.py select "$out/plan-repeat"
for name in config.json selection.json; do
    cmp "experiments/m6b2-plan/$name" "$out/plan-repeat/$name"
done
taskset -c 0 python scripts/m6b2.py evaluate "$out/before-repeat"
taskset -c 0 python scripts/m6b2.py evaluate "$out/after-repeat" --run "$evidence/training"
diff -qr "$evidence/before" "$out/before-repeat"
diff -qr "$evidence/after" "$out/after-repeat"

for prior in m6a3-evidence m6a4-evidence m6a5-evidence m6a6-evidence m6b1-evidence m6b2-evidence; do
    (cd "experiments/$prior" && sha256sum -c SHA256SUMS)
done
git diff --exit-code 81ee6bb -- benchmark experiments/m6a3-evidence experiments/m6a4-evidence \
    experiments/m6a5-evidence experiments/m6a6-evidence experiments/m6b1-evidence
git diff --check
```

The historical training command below was run once on the clean
source commit `24cf1875127e9b910c9d371c8eeb06240a67636a`.
The CLI requires fresh output paths. For a future reproduction, use a
fresh output path under `artifacts/` in place of the recorded training
directory, and pass that same path to final evaluation.

```bash
taskset -c 0 python scripts/m6b2.py train \
    experiments/m6b2-evidence/training experiments/m6b2-evidence/before
taskset -c 0 python scripts/m6b2.py evaluate experiments/m6b2-evidence/after \
    --run experiments/m6b2-evidence/training
```

| Verification | Result |
| --- | --- |
| Setup, lock check, sync and release builds | Passed with Rust 1.99.1 and Python 3.12.14. The linker emitted its existing deprecated optimization warning. |
| Default and Horizon verification | Passed 24 and 59 Rust correctness tests respectively, plus formatting, Clippy and tooling checks. The three opt-in Rust throughput tests were skipped. |
| Python and PPO verification | Seven Python interface tests and one native partial-batch fault test passed in both modes. PPO mode passed 24 tests. All four focused M6b2 tests also passed separately. |
| Native slot checks | The eight-slot batch matched eight single-slot native worlds for observations, rewards, completion and masked resets under different action sequences. An update-disabled SB3 rollout accounted for all 1,024 native ticks. The training run and archived metrics accounted for all 16,384 ticks per course. |
| Selection, prior parity and final replay | A fresh selection matched both frozen plan files byte for byte. All 180 pretraining validation summaries matched the M6b1 M6a6 records after aligning metadata and the new displacement field. The original-course M6a6 assessment matched the archived metrics and gzip trace. Independent runs reproduced every before and after file byte for byte, including the fixed final checkpoint's metrics and movement traces. Each of the 522 matched-episode summaries agreed with its terminal trace frame. |
| Frozen reference and archive integrity | The integrity check covered 1,140 benchmark cases, 200 stored witnesses and their perturbation sample. Policy rollouts covered the training and validation courses listed in the protocol. The Horizon reference was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf` and all six resource hashes matched. The pre-existing reference binary passed two-player isolation and 64-tick exact replay. The smoke uses a binary of unverified build provenance. Archive hashes and the Git comparison against `81ee6bb` passed. |

An initial archive verification command looked for the M6a3 checksum
manifest in its child directories. The manifest at the archive root
passed on rerun. An exploratory summary initially attempted to take a
mean for the training-diagonal matched-second-jump group, which was
empty. The corrected summary excludes that empty comparison.

The result covers one continuation seed, eight training courses and
20 validation courses. All four trained diagonal shifts were negative,
reflecting the compatible stored witnesses. The eight-slot vector
configuration retains PPO's settings and changes the effective rollout
size from 2,048 to 1,024 transitions. This yields twice as many
rollouts for the same tick budget as M6a6. The experiment measures
the complete multi-course configuration. It cannot isolate the effect
of course diversity from that rollout geometry. The prepared build's
local-player wall-contact and sprint parity limitations still apply.
The saved checkpoints reproduced inference on the prepared build.
Independent training and cross-build reproducibility remain open.

M6b2 is ready for user review.
