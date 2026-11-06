# M6a2 PPO experiment

## Protocol

Experiment A uses the first basic straight course in manifest order with a
one-block gap and both platforms at least 3 by 3. This selects seed 17, with a
5 by 4 start and a 4 by 5 goal. Experiment B uses all 11 basic straight
training courses with one- or two-block gaps and both platforms at least
2 by 2, including A's course. Selection uses frozen geometry and split
membership. The trainer loads only the selected course geometry through the
existing exporter. It never opens the witness archive.

A uses 16 identical training slots and a budget of 131,072 applied ticks.
Advance to B if A's final checkpoint lands in at least 90% of both its greedy
and sampled assessments on its training course. B starts with a fresh model,
uses two slots per course (22 total), and budgets 270,336 ticks. Both run one
training seed. The seven basic and long straight validation courses are
separate diagnostic suites and receive no gradient updates. The final
checkpoint is fixed by the budget, with no selection from intermediate
validation scores. The frozen evaluation split is reserved for final
assessment after method selection.

Assessment runs the greedy argmax and the sampled policy with evaluation seed
20261107. A uses 64 repeated episodes on its training course. B uses 16
episodes per training course. Both use 16 episodes per validation course. The
static spawn and identical deterministic policy mean repeated greedy
episodes on the same course are repeatability checks. Sampled assessments
use a separate, seeded Torch random stream. Each result retains aggregate and
per-course outcomes, return, episode length, action component counts and a
trace hash.

The policy and critic each have two 64-unit tanh layers. SB3 PPO uses Adam at
a constant learning rate of 0.0003, 128 ticks per slot per update, 256-sample
minibatches, four epochs, discount 0.99, GAE 0.95, clip range 0.2, entropy
coefficient 0.01, value coefficient 0.5 and max gradient norm 0.5. The
training seed is 20261106. One CPU thread steps the native batch and trains
the model. Actions use v1's four categorical controls for comparison with
M6a1. Observations use the existing 421 bounded features as supplied. There is
no running normalization, reward shaping, action repeat, or imitation. The
sparse rewards, 40-tick limit and fall threshold Y = 60 match M6a1.
[Policy interface](PYTHON_RL.md), [M6a1 baselines](M6A1_BASELINES.md),
[SB3 PPO](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ppo.html),
[SB3 vector environments](https://stable-baselines3.readthedocs.io/en/v2.7.1/guide/vec_envs.html).

## Reproduction

Use the [prepared bundle and Python setup](PYTHON_RL.md#setup-and-checks).
From a clean checkout, with `HORIZON_RESOURCES` set and the repository's
toolchain on PATH:

```sh
uv lock --check
uv sync --locked --no-install-project --group ppo
. .venv/bin/activate
maturin develop --release --locked
cargo build --release --locked --features horizon --bin parkour-benchmark
./scripts/verify-python.sh --ppo

taskset -c 0 python scripts/train-ppo.py train experiments/m6a2-a.json artifacts/ppo/a
taskset -c 0 python scripts/train-ppo.py evaluate artifacts/ppo/a 131072 artifacts/ppo/a-replay.json
# If A passes the gate:
taskset -c 0 python scripts/train-ppo.py train experiments/m6a2-b.json artifacts/ppo/b
taskset -c 0 python scripts/train-ppo.py evaluate artifacts/ppo/b 270336 artifacts/ppo/b-replay.json
```

Use an available logical CPU in place of 0 if necessary. Each fresh output
directory contains `config.json`, `provenance.json`, `metrics/<step>.json` and
`checkpoints/<step>.zip`. The metrics record pairs each checkpoint hash with
its training window and evaluation results. Step 0 records initial policy
performance. Throughput divides applied training ticks by elapsed
`learn` time or by time inside the public batch step. Policy forward time
covers the actor/critic rollout forward pass and action sampling. Optimization
time covers SB3's update calls. Native resets have their own timer. Periodic
assessments and checkpoint I/O are outside training throughput. The PPO
dependency group is optional, and full experiment budgets are opt-in.

To stop at a completed rollout, use `train ... --stop-at <absolute-step>`.
To continue from any saved positive step, use a fresh output directory and
`train ... --resume <prior-run-dir> --resume-step <saved-step>`. The
checkpoint restores weights, optimizer and timestep count. Resume starts
fresh environments and derives a new segment seed from the original training
seed and checkpoint step. It is reproducible as a segmented run, with
different rollout history from an uninterrupted run. An interrupt during a
window leaves the previous completed checkpoint available. Load checkpoints
from trusted sources.

## Action and observation verification

The public keyboard inputs can press W or S, A or D, Space and sprint on the
same tick. Axis choices allow diagonal movement and strafing, with sprint
and jump timing evaluated by Horizon. Holding Space across ticks preserves
Horizon key history and cooldown. The straight witness matched every public
observation and outcome in v1. The diagonal fixture changed yaw from −45°
to about −40.60°, and generated diagonal seed 34 changed from 0° to about
−24.44°. Both matched through v2. See the complete versioned action contract.
[Python action and observation specification](PYTHON_RL.md).

The Python tests reconstruct the feature layout independently from the
course and native traces. The observation audit used all 11 planned B
training courses and the seven straight validation courses, with 32 uniform
action episodes per course and NumPy PCG64 seeded with 20261107. The 18
reset vectors were distinct. All 21,291 sampled step rows and the reset
rows were finite and within `[-1, 1]`. At reset, velocities and native
grounded/sprint flags were zero, yaw was zero and remaining time was one.
The reset feature tests also check position fractions and the voxel grid.
A separate test holds local occupancy fixed while moving a distant goal
by one block and checks the expected goal offset change.

In the audit, yaw sine and cosine (indices 5 and 6) were the only constant
scalar channels. Zero occupancy counts by Y layer from −3 to +1 were
81, 13, 11, 19 and 17 out of 81 cells per layer. These are properties of
the sampled trajectories and flat layouts. The observed longitudinal
goal offset ranged from −0.025 to +0.711 after dividing by 16. Goal width
and depth ranged from 0.125 to 0.625 after dividing by 8. Velocity remained
within the unit bounds without observed saturation. Local occupancy is
binary, and time and position fractions already have unit scales.
The inputs contain static geometry and current state, including elapsed
time. The encoder has no witness or outcome inputs. Native key history and
geometry beyond the grid can still alias states. The observed scales and
geometry distinctions did not warrant changing normalization or removing
channels for the first run. [Audit ranges and constants](m6a2-results.json).

## Experiment A results

A ran the full 131,072-tick budget on one CPU. The final policy landed zero
of 64 episodes in both greedy and sampled assessments on the training
course. All 128 assessment episodes truncated. The final checkpoint also
landed zero of 112 episodes in each straight validation assessment,
representing seven distinct unseen courses. B was skipped after A missed
its learning gate. No training, tuning, or policy assessment used frozen
evaluation courses. This is a single-seed result. The sampled training-course
result of 0/64 has a nominal 95% Wilson interval of 0% to 5.7%, conditional
on this checkpoint and layout. Repeated greedy episodes test repeatability,
and the seven validation courses are a fixed suite.

### Learning curve

Training statistics are for completed episodes in each interval. Sampled
assessment columns count successful landings after the update. The greedy
policy landed zero on the training course at every checkpoint.

| Applied ticks | Training successes / episodes | Training mean return | Training mean ticks | Sampled on training / 64 | Sampled on validation / 112 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | — | — | — | 2 | 3 |
| 16,384 | 14 / 415 | −0.084 | 38.78 | 2 | 7 |
| 32,768 | 12 / 412 | 0.000 | 39.71 | 0 | 4 |
| 49,152 | 1 / 411 | −0.007 | 39.93 | 0 | 10 |
| 65,536 | 0 / 409 | −0.005 | 39.93 | 0 | 3 |
| 81,920 | 0 / 412 | −0.010 | 39.90 | 0 | 7 |
| 98,304 | 0 / 409 | 0.000 | 40.00 | 0 | 6 |
| 114,688 | 0 / 408 | 0.000 | 40.00 | 0 | 1 |
| 131,072 | 0 / 411 | 0.000 | 40.00 | 0 | 0 |

### Matched baselines and final checkpoint

The comparison reuses the M6a1 action rules on the A suites. The random
policy draws independently per active slot and tick using PCG64 seeded
with the evaluation seed and M6a1 split index. The published M6a1 run used
a different seed and drew for all slots every round. Its original split
results remain available for the broader benchmark. [M6a1 fixed-policy results](M6A1_BASELINES.md).

| Suite | Policy | Successes / episodes | Falls | Truncations | Mean return | Mean ticks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A training | Inactive | 0 / 64 | 0 | 64 | 0.000 | 40.00 |
| A training | Random | 0 / 64 | 20 | 44 | −0.313 | 37.80 |
| A training | Fixed script | 64 / 64 | 0 | 0 | +1.000 | 20.00 |
| A training | PPO greedy | 0 / 64 | 0 | 64 | 0.000 | 40.00 |
| A training | PPO sampled | 0 / 64 | 0 | 64 | 0.000 | 40.00 |
| Straight validation | Inactive | 0 / 112 | 0 | 112 | 0.000 | 40.00 |
| Straight validation | Random | 3 / 112 | 35 | 74 | −0.286 | 36.59 |
| Straight validation | Fixed script | 16 / 112 | 96 | 0 | −0.714 | 24.71 |
| Straight validation | PPO greedy | 0 / 112 | 64 | 48 | −0.571 | 31.57 |
| Straight validation | PPO sampled | 0 / 112 | 40 | 72 | −0.357 | 36.21 |

### Diagnosis

There were 27 successes in 3,287 completed training episodes, all in the
first 49,152 ticks. From the first to the last window, falls dropped from
49/415 to 0/411. The final policy continued to jump. Its sampled actions
held Space on 57.3% of ticks and used forward on 32.0%, compared with 50.3%
and 32.1% for the initial sampled policy. The frequency of holding forward,
jump and sprint together also stayed similar (191 initial ticks, 199
final). The difference was where the policy used those controls. With the
runway ending at Z = 4, seven initial sampled episodes reached the edge and
six lifted off in the last runway block. No final episode reached the edge
or lifted off from that block. Median maximum Z fell from 1.586 to 1.122
blocks. The observed behavior is consistent with PPO learning to avoid
the −1 fall penalty while receiving too few +1 landings to reinforce the
approach and takeoff. The result leaves the effect of other seeds,
exploration settings and reward formulations unresolved.

If another experiment is approved, compare one matched-budget run on the
same course with a small discounted potential based on forward progress
toward the goal. Preserve native success as the evaluation criterion.
Test the shaping wrapper for no positive return from standing still or
repeating a closed movement loop, and verify that falling and timing out
do not improve the shaped return. Defer distribution training until the
single-course gate is met.

### Throughput and artifacts

The run spent 15.65 s inside training windows, for 8.37k training ticks/s.
Time inside batch steps was 1.62 s, for 80.67k environment ticks/s. Native
reset bookkeeping took 0.082 s, policy forward passes took 4.55 s and PPO
optimization took 7.88 s. The run used an Intel Core Ultra 7 255H under
WSL2 x86-64 with affinity set to CPU 0, Python 3.12.14, PyTorch 2.9.1+cpu,
Stable-Baselines3 2.7.1, Gymnasium 1.2.3, NumPy 2.4.2 and project package
0.1.0. The clean training revision was `e18c3cf001b823687fe2f640d30ef6d73bd468e8`
with Horizon pinned at `41f822b659789780f58d32c63ddfb6887ea1b8bf`.

The final checkpoint is at `artifacts/ppo/a/checkpoints/000131072.zip`
(about 818 KiB). SHA-256 is
`8fdb5360e85045dcba3a39931d52813f4d4f52132811a29ebf1da974551f0a3b`.
The independent evaluate command loaded the checkpoint and reproduced all
four final assessment trace hashes and every recorded assessment metric.
The run directory contains the intermediate checkpoints and full
per-course metrics. The committed summary retains checkpoint hashes,
learning curves, final per-course validation results and provenance.
[Machine-readable summary](m6a2-results.json).

## Verification

With the prepared 26.3 bundle, `RUST_TEST_THREADS=1`, and `DISPLAY` and
`WAYLAND_DISPLAY` unset, the following checks passed in addition to the
setup, build, and A commands above:

| Command | Result |
| --- | --- |
| `./scripts/setup.sh` | Rust 1.99.1 and C compiler/linker probe passed |
| `uv python install 3.12.14` and `uv lock --check` | Pinned Python available and dependency lock current |
| `./scripts/verify.sh` | 24 Rust tests, formatting, Clippy, and tooling checks passed |
| `./scripts/verify.sh --horizon` | 59 Rust tests passed and three opt-in throughput tests skipped |
| `./scripts/verify-python.sh` | Seven interface tests and one native fault test passed |
| `./scripts/verify-python.sh --ppo` | Interface and fault tests plus two PPO tests passed, including model inference, weight updates, optimizer restore, continued training, and identical greedy and sampled checkpoint evaluations |
| `target/release/parkour-benchmark check benchmark/m5b2-v1` | Verified 1,140 benchmark cases, 200 stored witnesses and their perturbation sample |
| `taskset -c 0 ./scripts/benchmark.sh 1 1` | Reference movement and exact 64-tick replay checks passed |
| `taskset -c 0 python scripts/evaluate-baselines.py --split training --output artifacts/ppo/m6a1-training-smoke.json` | Reproduced all three published M6a1 training trace hashes and untimed metrics |
| `git diff --exit-code 6302b4b -- benchmark docs/m6a1-baselines.json` | Frozen benchmark and published baseline JSON matched |
| `git -C ../horizon rev-parse HEAD` and `git -C ../horizon status --short` | Reference revision matched and checkout was clean |
| `(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)` | All six resource hashes matched |

The release builds emitted the existing deprecated linker-optimization
warning. The PPO checks use tiny opt-in smoke budgets. Same-checkpoint
evaluation replay was verified on this host and bundle. End-to-end
training repeatability across processes or hosts and exact continuation of
an interrupted simulator state were outside the checks.

`git diff --check` passed. The M6a2 CLI stop/resume workflow is documented.
The smoke test verified optimizer restoration and continued updates through
the PPO adapter. The full Experiment A used one uninterrupted invocation.
