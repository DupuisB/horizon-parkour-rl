# M6a5 forward takeoff experiment

M6a4 was accepted at `a3491188828fcafd09864661b00e1e7f141c096f`.
M6a5 validated the optional `forward_takeoff_v1` task at
`3ce4d05aa22e522b7d3aed3f2a4b4aac8fca21c2` before starting one fresh
PPO run. The run used the seed-17 M6a4 course and the same settings.
The task selector is the only config difference. The policy received the
original 421 features, used the original v1 actions, and had two 64-unit
tanh layers in each of the actor and critic. Training used seed 20261106,
16 slots, 128 steps per rollout, and a 131,072-tick budget. One controlled
Horizon tick ran per action. The trainer initialized a fresh model and
loaded course geometry without witness actions. The archived approach
checkpoint was loaded only for comparison after training.
[Configuration](../experiments/m6a5-evidence/config.json),
[provenance](../experiments/m6a5-evidence/provenance.json).

## Task and validation

The launch region is the final 2.5 blocks of the course-relative runway
projection, with the feet center over the connected starting platform
and grounded at its top. On this course, the bounds are X in [0, 5),
Y = 64 within 1e-6, and Z in [1.5, 4). The near edge of the gap is Z = 4
and the far lip is Z = 5. The known script launches 2.3285 blocks before
the edge. Rounding that distance up to the next half-block includes it and
allows later launch timings. The existing script takes off on tick 9 and
lands natively on tick 20. A separate walk-speed jump takes off on tick 14,
and shifting the original sprint jump to ticks 10 through 13 also produced
native landings during the pre-training probes.

The first grounded arrival in the region pays +0.10. A valid launch pays
+1.00 once and ends the episode. The launch tick must begin grounded in
the region, emit Horizon's native jump statistic event, leave the ground
with upward displacement and vertical velocity, and have positive
course-forward displacement and velocity. Falling and premature or
backward jumps pay zero on those transitions. The automated checks replayed
the original script, rejected a real jump at spawn and a real backward jump
from the region, rejected a walk-off and a stationary grounded arrival,
and verified terminal precedence, one-time reward and deterministic reset.
The native landing and M6a4 approach tasks retain their original criteria.
[Bounds and Horizon API dependencies](DECISIONS.md#m6a5-forward-takeoff-task),
[tests](../tests/ppo/test_takeoff.py).

## Final checkpoint and baselines

Each controller ran 64 episodes on the training course with evaluation
seed 20261107. Greedy and sampled refer to policy action selection.
The random controller draws independently for each control, tick and
active slot using NumPy PCG64 with the evaluation seed and training split
index. The scripted controller is the unchanged M6a1 baseline. It waits
two ticks, holds W from tick 3, adds sprint from tick 6, and presses jump
on tick 9. The M6a4 policy was evaluated on the M6a5 objective with the
same observation and action interfaces.

| Controller | Valid / 64 | Failure / timeout | Mean return | Mean launch tick | Mean launch feet X, Y, Z | Mean forward velocity | Mean blocks to edge |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| PPO greedy | 64 | 0% / 0% | 1.100 | 15.0 | 2.076, 64, 3.059 | 0.2591 | 0.941 |
| PPO sampled | 64 | 0% / 0% | 1.100 | 15.0 | 1.475, 64, 3.204 | 0.2339 | 0.796 |
| Uniform random | 18 | 21.9% / 50.0% | 0.327 | 22.5 | 0.801, 64, 2.358 | 0.0751 | 1.642 |
| Fixed jump script | 64 | 0% / 0% | 1.100 | 9.0 | 0.500, 64, 1.672 | 0.2576 | 2.328 |
| M6a4 greedy | 0 | 0% / 100% | 0.100 | — | — | — | — |
| M6a4 sampled | 10 | 0% / 84.4% | 0.256 | 24.8 | 1.129, 64, 3.339 | 0.0980 | 0.661 |

Ticks are one-based. Position and edge distance use the grounded frame
before the jump tick. Velocity is the exact Horizon post-tick horizontal
velocity projected along the runway, in blocks per tick. Launch statistics
are conditional on success. PPO sampled launch distances span
0.491–1.091 blocks before the edge, with a median of 0.793 blocks.
All 128 final PPO episodes made the valid launch on tick 15.

| Controller | Episodes with an early jump / 64 | Early jumps per episode | Early jump input rate |
| --- | ---: | ---: | ---: |
| PPO greedy | 64 | 1.00 | 100.0% |
| PPO sampled | 64 | 1.00 | 91.3% |
| Uniform random | 64 | 2.11 | 47.9% |
| Fixed jump script | 0 | 0.00 | 0.0% |
| M6a4 greedy | 64 | 1.00 | 100.0% |
| M6a4 sampled | 64 | 1.00 | 89.7% |

Early means that the feet start the tick before the longitudinal near
boundary of the region. The input rate uses all such ticks. The jump
count uses actual upward grounded-to-airborne transitions with a Horizon
jump event. Every final PPO episode hopped at tick 3, landed on the runway,
and launched again from the region at tick 15. The reward permitted this
trajectory by paying only for grounded arrival and the qualifying launch.
[Evaluation statistics](../experiments/m6a5-evidence/evaluation.json),
[takeoff positions](../experiments/m6a5-evidence/takeoff-positions.csv),
[movement traces](../experiments/m6a5-evidence/movement-traces.json.gz).

## Fixed continuation after takeoff

For each qualifying takeoff, the evaluator resets a native landing
environment with the same slot seed and replays the recorded actions
through the launch tick. It checks exact positions, velocities, ground
contact and jump events against the takeoff trace. Starting the next
tick it holds W and sprint, with jump and lateral controls released
(`[1, 0, 0, 1]`). The diagnostic stops at first ground contact, a native
terminal outcome or 20 post-launch ticks. Clearance requires a forward
feet-center crossing of Z = 5, linearly interpolated between adjacent
ticks, within the landing X span [0, 4) and at or above Y = 64 within 1e-6.
Landing uses Horizon's native goal outcome.

| Controller | Continued episodes | Cleared gap | Native goal landing |
| --- | ---: | ---: | ---: |
| PPO greedy | 64 | 64 | 64 |
| PPO sampled | 64 | 64 | 64 |
| Uniform random | 18 | 2 | 2 |
| Fixed jump script | 64 | 64 | 64 |
| M6a4 greedy | 0 | — | — |
| M6a4 sampled | 10 | 8 | 8 |

All continued PPO landings occurred 11 ticks after takeoff. The policy
supplied actions only through takeoff. Native landings in this table
measure the launch state under fixed controls. PPO control through the
air and landing was outside this experiment.

## Learning progression

Training columns summarize episodes completed during the preceding
16,384 training ticks. Evaluation columns use the checkpoint at the end
of each window. The eight training windows total exactly 131,072 applied
environment ticks. The run took 23.84 seconds wall time on CPU 0,
including checkpoint writes and evaluations.
[Learning curves](../experiments/m6a5-evidence/learning-curves.svg),
[curve data](../experiments/m6a5-evidence/learning-curve.csv).

| Applied ticks | Training valid / completed | Training mean return | Greedy / 64 | Sampled / 64 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | — | — | 0 | 17 |
| 16,384 | 435 / 618 | 0.783 | 64 | 60 |
| 32,768 | 936 / 947 | 1.088 | 64 | 64 |
| 49,152 | 1,061 / 1,063 | 1.098 | 64 | 64 |
| 65,536 | 1,086 / 1,086 | 1.100 | 64 | 64 |
| 81,920 | 1,093 / 1,093 | 1.100 | 64 | 64 |
| 98,304 | 1,086 / 1,087 | 1.099 | 64 | 64 |
| 114,688 | 1,092 / 1,092 | 1.100 | 64 | 64 |
| 131,072 | 1,093 / 1,093 | 1.100 | 64 | 64 |

The training metrics recorded 11 `missed_takeoff` episodes in three
windows. In those episodes the native landing criterion succeeded before
the task observed a qualifying launch. They count as task failures.
One seed and one course were evaluated. Greedy repeats use the same
geometry and spawn and check same-build repeatability. Unseen courses,
a continuously grounded approach, other seeds, and cross-host or
full-training replay determinism remain untested.

## Reproduction

Set `HORIZON_RESOURCES` to the prepared 26.3 launcher bundle. CPU indices
below can be replaced with available indices. The evidence contains the
initial checkpoint and all eight training-window checkpoints, including
the final checkpoint at `checkpoints/000131072.zip`.
[Resource setup](HORIZON_INTEGRATION.md),
[experiment archive](../experiments/m6a5-evidence).

```sh
export RUST_TEST_THREADS=1
unset DISPLAY WAYLAND_DISPLAY
./scripts/setup.sh
uv lock --check
uv sync --locked --no-install-project --group ppo
. .venv/bin/activate
maturin develop --release --locked
cargo build --release --locked --features horizon --bin parkour-benchmark

evidence=experiments/m6a5-evidence
checks=artifacts/ppo/m6a5-review
mkdir -p "$checks"
(cd "$evidence" && sha256sum -c SHA256SUMS)
taskset -c 0 python scripts/train-ppo.py evaluate "$evidence" 131072 "$checks/replay.json"
cmp "$evidence/replay.json" "$checks/replay.json"
taskset -c 0 python scripts/evaluate-takeoff.py "$evidence" "$checks/diagnostics"
for name in evaluation.json learning-curve.csv movement-traces.json.gz takeoff-positions.csv; do
    cmp "$evidence/$name" "$checks/diagnostics/$name"
done

python - "$evidence/learning-curve.csv" "$checks/learning-curves.svg" <<'PYTHON'
import csv
import sys
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt

with open(sys.argv[1], newline="") as stream:
    rows = list(csv.DictReader(stream))
ticks = [int(row["ticks"]) for row in rows]
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5.4), layout="constrained")
series = (("training", "Training window", "#007d72", "-"),
          ("greedy", "Greedy evaluation", "#974a00", "--"),
          ("sampled", "Sampled evaluation", "#2b62a0", ":"))
for ax, metric, scale, label, upper in (
    (axes[0], "success_rate", 100, "Valid takeoffs (%)", 105),
    (axes[1], "mean_return", 1, "Mean episode return", 1.16),
):
    for prefix, name, color, style in series:
        values = [float(row[f"{prefix}_{metric}"]) * scale if row[f"{prefix}_{metric}"] else float("nan")
                  for row in rows]
        ax.plot(ticks, values, style, color=color, label=name, linewidth=2)
    ax.set(ylabel=label, ylim=(-0.03 * upper, upper))
    ax.grid(alpha=0.2)
axes[0].legend(loc="lower right", frameon=False)
axes[1].set_xlabel("Applied training ticks")
fig.suptitle("M6a5 forward takeoff on the seed-17 course")
with matplotlib.rc_context({"svg.hashsalt": "m6a5"}):
    fig.savefig(sys.argv[2], metadata={"Date": None})
PYTHON
sed -i 's/[[:blank:]]*$//' "$checks/learning-curves.svg"
cmp "$evidence/learning-curves.svg" "$checks/learning-curves.svg"

# Optional fresh reproduction using a new output directory.
run=artifacts/ppo/m6a5-review-run
/usr/bin/time -f '%e' -o "$checks/wall-seconds.txt" taskset -c 0 python scripts/train-ppo.py train experiments/m6a5.json "$run"
```

## Verification

| Command or check | Result |
| --- | --- |
| Setup, locked dependency sync and release builds above | Passed with Rust 1.99.1 and Python 3.12.14. The release linker reported the existing deprecated optimization setting warning. |
| `taskset -c 2-5 ./scripts/verify.sh` | 24 Rust correctness tests passed, along with formatting, Clippy, and tooling failure-path tests. |
| `taskset -c 2-5 ./scripts/verify.sh --horizon` | 59 Rust correctness tests passed. Three opt-in throughput benchmarks were skipped. |
| `taskset -c 2-5 ./scripts/verify-python.sh` | Seven Python interface tests and the native partial-batch fault test passed. |
| `./scripts/verify-python.sh --ppo` | The interface and fault suites plus all 17 PPO tests passed before training, including all six new takeoff tests. |
| `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -m unittest discover -s tests/ppo -p test_takeoff.py -v` | All six focused tests passed on independent rerun. |
| `target/release/parkour-benchmark check benchmark/m5b2-v1` | Checked 1,140 cases, 200 stored witnesses and their perturbation sample. |
| `taskset -c 2 ./scripts/benchmark.sh 1 1` | Reference movement, player isolation and exact 64-tick replay passed. |
| `(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)` | All six hashes matched the reference. Horizon was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. |
| Final trainer replay and detailed evaluator above | Both policy modes matched the recorded evaluation. Independent detailed runs produced byte-identical statistics, position data, learning-curve data and compressed movement traces. |
| M6a2, M6a3 and M6a4 archived evaluations and traces | The saved outputs reproduced byte for byte using the commands in the [M6a3 report](M6A3_REWARD_SHAPING.md#reproduction-and-verification) and [M6a4 report](M6A4_APPROACH.md#artifacts-and-reproduction). Prior evidence and frozen benchmark bytes were preserved. |
| `git diff --check` and the M6a3, M6a4 and M6a5 archive checksum manifests | Passed. |

One archive replay command initially passed `--fixed-baselines` to the
shaped M6a3 run. The trace tool rejected that invocation with exit 2, as
designed. The documented M6a3 invocation reproduced its archived trace.
M6a5 is ready for user review.
