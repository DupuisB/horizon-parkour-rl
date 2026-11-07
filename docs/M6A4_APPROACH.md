# M6a4 exploration and grounded runway approach

The archived M6a2 and M6a3 final policies are replayed on the seed-17 training
course before training a new model. The original traces, metrics, and
checkpoint bytes remain in the M6a3 archive. The diagnostic uses the same
64 slots and evaluation seed 20261107. Uniform random draws independent
controls per active slot and tick using NumPy PCG64 seeded with the evaluation
seed and training split index. The fixed jump script is the M6a1 baseline.
The walk controller holds W with the other controls released. It does not
read a witness. Policy probabilities are taken from the four categorical
heads before action selection. Their product gives each joint action's
probability. Entropy sums the four head entropies, in nats. Greedy entropy
describes the underlying categorical distributions at visited states.

The approach experiment uses the M6a2 seed, geometry, spawn, 16 training
slots, one controlled tick per action, model architecture and PPO settings.
Each of 64 repeated greedy episodes and 64 sampled episodes uses the same
training course. Greedy repeats check deterministic execution at a fixed
spawn. Only training slots supply gradient updates. Validation and the
frozen evaluation split are excluded from the policy assessments. The
final checkpoint is fixed at 131,072 ticks. No demonstrations, witness
actions or hyperparameter sweep enter the experiment.
[Original PPO settings](M6A2_PPO.md#protocol),
[approach configuration](../experiments/m6a4.json).

The optional task is `grounded_runway_approach_v1`. It pays +0.10 each for
the first valid grounded position at or beyond 25%, 50% and 75% of the
spawn-to-edge distance. The goal pays an additional +1.00 and ends the
episode. It spans Z in [3.125, 4) on the starting platform at Y = 64.
Falls, invalid states, a native landing that bypasses the approach, and
the time limit pay zero on their own. The progress counters reset with
each episode. The default environment still uses the original native
sparse rewards and landing criterion.
[Geometry and terminal precedence](DECISIONS.md#m6a4-grounded-runway-approach-task).

## Archived exploration diagnosis

The counts below use applied ticks. Forward input means W is held, with or
without other keys. Forward motion means feet advance by more than 1e-6
blocks along the runway direction during a tick. A streak is a maximal
uninterrupted run of W inputs within one episode. Peak progress is the
maximum longitudinal projection from spawn, clipped to [0%, 100%]. It can
include airborne frames. Horizontal displacement is the Euclidean distance
from spawn, regardless of direction.

| Controller | W input | Forward motion | Sprint input | Jump input | Longest W streak, median / max | Peak progress, median / max | Final horizontal displacement, median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M6a2 greedy | 30.0% | 65.0% | 10.0% | 90.0% | 6 / 6 | 17.8% / 17.8% | 0.71 blocks |
| M6a2 sampled | 32.0% | 58.6% | 46.3% | 57.3% | 6 / 7 | 17.8% / 44.2% | 0.69 blocks |
| M6a3 greedy | 15.0% | 25.0% | 65.0% | 35.0% | 6 / 6 | 15.5% / 15.5% | 1.49 blocks |
| M6a3 sampled | 29.8% | 54.9% | 42.9% | 57.7% | 4 / 7 | 15.9% / 39.0% | 1.28 blocks |
| Uniform random | 32.9% | 59.7% | 47.8% | 49.5% | 3 / 9 | 21.8% / 100% | 1.43 blocks |
| Fixed jump script | 90.0% | 90.0% | 75.0% | 5.0% | 18 / 18 | 100% / 100% | 4.76 blocks |
| Hold W under native rules | 100% | 80.6% | 0% | 0% | 31 / 31 | 100% / 100% | 4.26 blocks |
| Inactive | 0% | 0% | 0% | 0% | 0 / 0 | 0% / 0% | 0.00 blocks |

The native hold-W episode continues past the edge and eventually falls.
Before that, it reaches the grounded final block on tick 15 at Z = 3.179.
From spawn to that tick, the observed goal-Z offset falls from 0.4375 to
0.2701, the post-tick Z velocity rises from zero to 0.1178 blocks per tick,
and the encoded Z fraction matches the feet coordinate modulo one. The
diagnostic checks these channels against tracked coordinates through the
walk. Collision can zero post-tick velocity after movement, as observed
after leaving the runway. The native observation encodes post-tick
velocity.

| Saved policy | Spawn probability of W | Spawn probability of neutral longitudinal | Mean probability of neutral longitudinal | Mean probability of both horizontal controls neutral | Mean entropy |
| --- | ---: | ---: | ---: | ---: | ---: |
| M6a2 greedy states | 2.0% | 92.3% | 56.9% | 19.9% | 2.697 nats |
| M6a2 sampled states | 2.0% | 92.3% | 49.0% | 17.6% | 2.672 nats |
| M6a3 greedy states | 7.2% | 88.5% | 56.0% | 16.7% | 3.010 nats |
| M6a3 sampled states | 7.2% | 88.5% | 45.6% | 12.8% | 2.877 nats |
| Uniform random distribution | 33.3% | 33.3% | 33.3% | 11.1% | 3.584 nats |

Both sampled policies moved horizontally on at least 98.8% of ticks.
Neither greedy trajectory chose both horizontal controls neutral on any
tick. The strongest shared preference was neutral longitudinal input at
spawn. Sampled forward streaks could last as long as seven ticks, and their
per-episode median longest streak exceeded random's. Their progress still
lagged random, which reached the runway-edge region in 10/64 native
episodes. The results point to poorly directed movement and reluctance to
start forward, with frequent jump input. They provide little evidence of
a general preference for complete inactivity. All 36 joint action counts
and probabilities, marginal counts, full streak histograms, displacement
ranges, and scalar observation ranges are in the diagnostic JSON.
[Archived exploration data](../experiments/m6a4-evidence/exploration.json),
[M6a3 trajectory archive](../experiments/m6a3-evidence).

## Approach results

The grounded threshold columns count earned milestones. Peak progress
includes all frames and is separate from the grounded thresholds. A
completed episode stops within the final section, so peak progress can be
below 100%. Random sometimes crossed the edge without a valid grounded
arrival.

| Controller | Completed / 64 | Grounded 25% / 50% / 75% | Peak progress min / median / max | Falls / timeouts | Mean ticks | Mean return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inactive | 0 | 0% / 0% / 0% | 0% / 0% / 0% | 0% / 100% | 40.00 | 0.000 |
| Uniform random | 3 | 35.9% / 17.2% / 4.7% | 0% / 25.2% / 100% | 28.1% / 67.2% | 37.20 | 0.105 |
| Hold W | 64 | 100% / 100% / 100% | 76.5% / 76.5% / 76.5% | 0% / 0% | 15.00 | 1.300 |
| PPO greedy | 64 | 100% / 100% / 100% | 83.1% / 83.1% / 83.1% | 0% / 0% | 14.00 | 1.300 |
| PPO sampled | 64 | 100% / 100% / 100% | 76.0% / 82.3% / 95.2% | 0% / 0% | 14.27 | 1.300 |

| Controller | W input | Forward motion | Sprint input | Jump input | Longest W streak min / median / max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inactive | 0% | 0% | 0% | 0% | 0 / 0 / 0 |
| Uniform random | 33.1% | 59.0% | 47.7% | 49.3% | 1 / 3 / 9 |
| Hold W | 100% | 100% | 0% | 0% | 15 / 15 / 15 |
| PPO greedy | 92.9% | 100% | 78.6% | 57.1% | 13 / 13 / 13 |
| PPO sampled | 89.3% | 99.9% | 66.9% | 58.1% | 8 / 12 / 14 |

The modal PPO action in both modes was forward, lateral neutral, jump and
sprint. It accounted for 320/896 greedy ticks and 275/913 sampled ticks.
The sampled policy's mean categorical entropy was 1.772 nats. Complete
joint and marginal action distributions, probability means, streak
histograms, and displacement are in the evaluation JSON. The compressed
traces contain one record per episode with per-tick action, exact feet
coordinates, the first 16 observation features, reward, and status.
[Baseline data](../experiments/m6a4-evidence/approach-baselines.json),
[evaluation data](../experiments/m6a4-evidence/evaluation.json),
[evaluation traces](../experiments/m6a4-evidence/evaluation-traces.json.gz).

### Learning curves

Training columns cover episodes completed within each preceding
16,384-tick window. Greedy and sampled columns measure the checkpoint
at the end of the window. Mean returns are undiscounted environment
rewards before any timeout bootstrap.
[Learning curves](../experiments/m6a4-evidence/learning-curves.svg).

| Applied ticks | Training completions / episodes | Training mean return | Training mean ticks | Greedy / 64 | Sampled / 64 | Sampled mean return |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | — | — | — | 0 | 6 | 0.170 |
| 16,384 | 120 / 456 | 0.419 | 35.28 | 64 | 30 | 0.697 |
| 32,768 | 381 / 600 | 0.885 | 27.53 | 64 | 49 | 1.037 |
| 49,152 | 739 / 840 | 1.162 | 19.59 | 64 | 61 | 1.248 |
| 65,536 | 995 / 1,024 | 1.267 | 15.98 | 64 | 61 | 1.242 |
| 81,920 | 1,103 / 1,112 | 1.291 | 14.74 | 64 | 63 | 1.281 |
| 98,304 | 1,142 / 1,147 | 1.295 | 14.26 | 64 | 63 | 1.281 |
| 114,688 | 1,162 / 1,163 | 1.299 | 14.13 | 64 | 64 | 1.300 |
| 131,072 | 1,161 / 1,162 | 1.299 | 14.08 | 64 | 64 | 1.300 |

### Original parkour landing task

With the same checkpoint, original sparse rewards and native landing
criterion, greedy landed 0/64 and all 64 episodes timed out. Sampled
landed 0/64, with 2 falls and 62 timeouts. Greedy ran for 40.00 ticks
at mean return 0.000. Sampled ran for 39.81 ticks at mean return −0.031.
The fixed M6a1 jump script landed 64/64 in the archived same-course replay.
The native evaluation uses the original training course and no further
gradient updates.

## Interpretation

The movement-learning pipeline is functional on this fixed layout and
seed. The checkpoint initiated forward movement and reached the grounded
target consistently in both action selection modes. Grounded eligibility
applies to scoring frames. Earlier airborne ticks are allowed. Every
final approach episode had a detected takeoff, with median first takeoff
Z = 0.574 for greedy and Z = 0.567 for sampled. Grounded frames accounted
for 14.3% and 14.7% of their applied ticks. The learned route uses an early
hop and a grounded arrival, whereas the W baseline walks to the target.
The experiment establishes directed approach and grounded arrival.
Continuous grounded running and transfer across courses or training
seeds remain unmeasured.

The task changed the goal, added progress rewards, and removed the fall
cost together. The run cannot distinguish the contribution of each change.
The native landing result and early takeoff location point to timing as
the next skill to test. In a later milestone, use the same spawn and
controls and first test a single forward takeoff from a grounded state
inside a geometry-defined launch window verified by a simple script.
Then extend the curriculum to gap clearance and native landing. No
follow-up training ran in M6a4.

## Artifacts and reproduction

The uninterrupted training run used one CPU with affinity 0 and a clean
source revision `6b7ec5179f2505e1a7b885668d4720a1e843350e`. It spent
37.85 s inside the training windows and 49.16 s in the training CLI.
The committed archive contains the final checkpoint, all window metrics,
configuration, provenance, timing and evaluation traces. The full local
run at `artifacts/ppo/m6a4` also retains the intermediate checkpoints.
The final checkpoint SHA-256 is
`8098532406ab8e94e31e2c780e6a3df114d5c5cc90fef12dbe43bf8ccb8a2ece`.
The provenance records tool and package versions, affinity, source
revisions and resource hashes. The final checkpoint was replayed in
separate processes on the same host and resource bundle. End-to-end
training reproducibility and cross-host determinism remain unmeasured.
[Archived evidence and checksums](../experiments/m6a4-evidence).

Use the prepared Minecraft 26.3 bundle and an available logical CPU in
place of 0 if needed. The training command is opt-in and requires a fresh
output directory. The archived checkpoint can be evaluated directly by
setting `run=experiments/m6a4-evidence`.
[Resource setup](HORIZON_INTEGRATION.md).

```sh
export RUST_TEST_THREADS=1
unset DISPLAY WAYLAND_DISPLAY
./scripts/setup.sh
uv python install 3.12.14
uv lock --check
uv sync --locked --no-install-project --group ppo
. .venv/bin/activate
maturin develop --release --locked
cargo build --release --locked --features horizon --bin parkour-benchmark

checks=artifacts/ppo/m6a4-review
evidence=experiments/m6a4-evidence
mkdir -p "$checks"
taskset -c 0 python scripts/diagnose-ppo.py "$checks/exploration.json"
taskset -c 0 python scripts/diagnose-ppo.py --config experiments/m6a4.json "$checks/baselines.json"
cmp "$evidence/exploration.json" "$checks/exploration.json"
cmp "$evidence/approach-baselines.json" "$checks/baselines.json"

# Reuse the committed checkpoint to reproduce evaluation without training.
run="$evidence"
taskset -c 0 python scripts/train-ppo.py evaluate "$run" 131072 "$checks/replay.json"
taskset -c 0 python scripts/diagnose-ppo.py --run "$run" --traces "$checks/evaluation-traces.json.gz" "$checks/evaluation.json"
cmp "$evidence/replay.json" "$checks/replay.json"
cmp "$evidence/evaluation.json" "$checks/evaluation.json"
cmp "$evidence/evaluation-traces.json.gz" "$checks/evaluation-traces.json.gz"

# Reproduce the bounded training invocation when needed.
run=artifacts/ppo/m6a4-review-run
/usr/bin/time -f '%e' -o "$checks/wall-seconds.txt" taskset -c 0 python scripts/train-ppo.py train experiments/m6a4.json "$run"
```

## Verification

| Command or check | Result |
| --- | --- |
| Setup, locked dependency install and release builds above | Passed. The release linker emitted its existing deprecated optimization warning. |
| `./scripts/verify.sh` | Passed 24 Rust tests, formatting, Clippy, and tooling failure-path checks. |
| `./scripts/verify.sh --horizon` | Passed 59 tests. The three opt-in throughput tests were skipped. |
| `./scripts/verify-python.sh` | Passed seven interface tests and the native partial-batch fault test. |
| `./scripts/verify-python.sh --ppo` | Passed the interface and fault tests and all 11 PPO and reward tests. |
| `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -m unittest discover -s tests/ppo -p test_approach.py -v` | Passed all five approach tests, covering forward success, inactivity, deterministic masked reset and replay, one-time rewards, backward crossings, airborne and fall handling, native sparse and landing parity, and terminal precedence through the PPO adapter. |
| `target/release/parkour-benchmark check benchmark/m5b2-v1` | Checked 1,140 cases, 200 stored witnesses and their perturbation sample for benchmark integrity. |
| `taskset -c 0 ./scripts/benchmark.sh 1 1` | Reference movement, player isolation, and exact 64-tick replay passed. |
| `taskset -c 0 python scripts/evaluate-baselines.py --split training --output artifacts/ppo/m6a4-checks/m6a1-training.json` | All three published M6a1 training trace hashes and untimed metrics matched. |
| `git diff --exit-code d71b97a -- benchmark docs/m6a1-baselines.json docs/m6a2-results.json experiments/m6a2-a.json experiments/m6a2-b.json experiments/m6a3.json experiments/m6a3-evidence` | Frozen benchmark and prior published evidence matched. |
| `git -C ../horizon rev-parse HEAD` and `git -C ../horizon status --short` | The reference checkout was clean at the pinned revision. |
| `(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)` | All six resource hashes matched. |
| M6a3 archived `train-ppo.py evaluate` and `trace-ppo.py` commands, with the `cmp` checks in its report | Both earlier checkpoints reproduced the saved metrics and traces before and after adding the task. |
| M6a4 diagnosis, baseline and archived evaluation commands above | Independent output files matched byte for byte, including the final checkpoint’s compressed traces for both tasks. Trainer replay also matched the final recorded evaluation. |
| `git diff --check` and `(cd experiments/m6a4-evidence && sha256sum -c SHA256SUMS)` | Passed, as did the M6a3 archive checksum manifest. |

The first exploration probe compared displacement with the sign of
post-tick velocity beyond the runway. A collision produced movement
followed by zero velocity on one tick. The corrected probe checks that
relationship on the scripted approach through the grounded target. Two
initial fixture assertions also failed before training. The first action
sequence turned back before crossing 25%, and the selected native
landing script had already passed through the grounded approach region.
The corrected test inputs cross the threshold repeatedly and land on the
native goal while bypassing the grounded target. The final focused suite
and all replays passed. An additional byte comparison between the input
and saved config also exposed the trainer's JSON key sorting. Comparing
the parsed settings confirmed equality.

The user accepted M6a4 based on this report at
`a3491188828fcafd09864661b00e1e7f141c096f`. Continuous grounded running
and unseen-course generalization remain untested.
