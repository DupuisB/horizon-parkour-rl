# M6a6 full parkour landing through PPO fine-tuning

M6a5 was accepted at `866ca3743be372779099586514cba56995c890ce` for
learned takeoff. Its 128 continuation landings used fixed controls after
launch. M6a6 first evaluated that frozen checkpoint through native episode
end and archived the result at `40eb245`. The only fine-tuning run used
the clean code at `c7b2d44621372ae017fcbff31ef5fc9dc0e94730`.
[Acceptance record](MILESTONES.md#m6a5--learn-a-correct-parkour-takeoff),
[M6a5 report](M6A5_TAKEOFF.md),
[run provenance](../experiments/m6a6-evidence/provenance.json).

## Protocol

Training and checkpoint assessments used the same seed-17 straight course
as M6a2 A and M6a5. Each evaluation mode ran 64 episodes with seed 20261107.
The native environment applied one Horizon controlled tick per policy
action from spawn through the terminal tick. Successful landing pays +1,
falling below Y = 60 pays −1, and the 40-tick timeout pays zero. A native
goal landing requires arrival from the air, ground collision and support
on the goal, and the feet center inside the goal bounds. The launch event
is used only in diagnostics. Training loads the course geometry and uses
no demonstrations or witness actions.
[Native environment](../src/environment.rs),
[Horizon resource and revision setup](HORIZON_INTEGRATION.md),
[configuration](../experiments/m6a6-evidence/config.json).

The trainer restored the actor, critic, Adam moments and step counters
from M6a5. The observation encoder still produces the same 421 bounded
features, including the remaining-time feature computed with the original
40-tick cap. Inputs pass through SB3 as float features with no running
normalizer. The four v1 action categories are forward/back, lateral, jump
and sprint. The actor and critic each have two 64-unit tanh layers.
PPO uses the original 16 slots, 128 ticks per slot, minibatches of 256,
four epochs, Adam at 0.0003, discount 0.99, GAE 0.95, clipping 0.2,
entropy coefficient 0.01, value coefficient 0.5 and max gradient norm 0.5.
The seed for the new rollout stream is 20392178, derived by adding the
checkpoint's 131,072 applied ticks to the base seed, as in the existing
resume convention. The first training rollout begins at a fresh spawn.
Native terminal slots reset for their next episode.
[Compatibility tests](../tests/ppo/test_ppo_landing.py),
[observation and action contract](PYTHON_RL.md).

## Native outcomes

Each row covers 64 episodes. The two continuation rows quote the
published M6a5 diagnostic, where the M6a5 policy supplied the actions
through the launch tick and W + sprint supplied every action afterward.
The fixed script is the M6a1 route on this same course. M6a2 is the final
checkpoint of experiment A. The clearance diagnostic checks a forward
crossing of the far lip Z = 5 at or above the goal surface and inside
its lateral span. Native landing is measured separately.
[M6a5 frozen assessment](../experiments/m6a6-evidence/frozen/evaluation.json),
[final assessment](../experiments/m6a6-evidence/final/evaluation.json),
[M6a2 assessment](../experiments/m6a6-evidence/m6a2/evaluation.json),
[M6a5 continuation record](../experiments/m6a5-evidence/evaluation.json).

| Controller | Native goal / 64 | Valid launch / 64 | Cleared / 64 | Falls / 64 | Timeouts / 64 | Mean return | Mean ticks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M6a5 frozen greedy | 0 | 64 | 64 | 0 | 64 | 0.000 | 40 |
| M6a5 frozen sampled | 60 | 64 | 62 | 2 | 2 | 0.906 | 27 |
| M6a6 fine-tuned greedy | 64 | 64 | 64 | 0 | 0 | 1.000 | 26 |
| M6a6 fine-tuned sampled | 64 | 64 | 64 | 0 | 0 | 1.000 | 26 |
| M6a5 greedy, fixed continuation | 64 | 64 | 64 | 0 | 0 | — | 26 |
| M6a5 sampled, fixed continuation | 64 | 64 | 64 | 0 | 0 | — | 26 |
| M6a1 fixed script | 64 | 64 | 64 | 0 | 0 | 1.000 | 20 |
| M6a2 greedy | 0 | 0 | 0 | 0 | 64 | 0.000 | 40 |
| M6a2 sampled | 0 | 0 | 0 | 0 | 64 | 0.000 | 40 |

The frozen greedy policy held the A lateral input on all 704 first-flight
ticks. It cleared the gap and made contact at (4.135, 64, 6.142), beyond
the native goal's X < 4 feet-center bound. It hopped again on tick 27 and
timed out before falling below Y = 60. In the frozen sampled run the two
falls ended short of the far lip, and both timeouts cleared the lip but
missed the landing. After fine-tuning, all greedy first-flight actions
held forward and released the lateral controls. The sampled policy
also used fewer lateral inputs and moved faster along the course in
flight. These are observed movement changes from one training run.
[Frozen traces](../experiments/m6a6-evidence/frozen/movement-traces.json.gz),
[final traces](../experiments/m6a6-evidence/final/movement-traces.json.gz),
[M6a2 traces](../experiments/m6a6-evidence/m6a2/movement-traces.json.gz).

## Takeoff, flight and regression

Every M6a5 and M6a6 evaluation episode reached the grounded launch
region, hopped early on tick 3 and made a valid launch on tick 15. The
launch moved closer to the edge after training. The sampled distances
changed from 0.491–1.091 to 0.370–0.785 blocks. There were no missed
launches or timeouts after fine-tuning. The fixed script reached the
region and launched on tick 9 with no early hop. M6a2 reached the
region in 0 greedy and 2 sampled episodes and never made a valid launch.

| Controller | Mean launch tick | Mean pre-launch feet X, Y, Z | Mean blocks to edge | Launch forward velocity | Flight forward velocity | Mean final feet X, Y, Z | Mean native landing X, Y, Z |
| --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| M6a5 frozen greedy | 15 | 2.076, 64, 3.059 | 0.941 | 0.2591 | 0.2157 | 6.537, 62.580, 8.201 | — |
| M6a5 frozen sampled | 15 | 1.475, 64, 3.204 | 0.796 | 0.2339 | 0.1961 | 2.875, 63.827, 6.164 | 2.799, 64, 6.220 |
| M6a6 fine-tuned greedy | 15 | 1.294, 64, 3.361 | 0.639 | 0.3024 | 0.2842 | 1.444, 64, 7.351 | 1.444, 64, 7.351 |
| M6a6 fine-tuned sampled | 15 | 1.207, 64, 3.393 | 0.607 | 0.2875 | 0.2659 | 1.940, 64, 7.133 | 1.940, 64, 7.133 |
| M6a5 greedy, fixed continuation | 15 | 2.076, 64, 3.059 | 0.941 | 0.2591 | 0.2585 | 3.236, 64, 6.659 | 3.236, 64, 6.659 |
| M6a5 sampled, fixed continuation | 15 | 1.475, 64, 3.204 | 0.796 | 0.2339 | 0.2435 | 2.248, 64, 6.576 | 2.248, 64, 6.576 |
| M6a1 fixed script | 9 | 0.500, 64, 1.672 | 2.328 | 0.2576 | 0.2576 | 0.500, 64, 5.257 | 0.500, 64, 5.257 |

Velocities are native post-tick values along +Z in blocks per tick. Flight
averages use every tick after the valid launch through first ground contact
or native episode end, including the contact tick. The table below counts
actions in that interval. The evaluation JSON also includes joint action
counts and counts across the entire span from takeoff to native termination.
The frozen greedy and sampled policies took 1,600 and 768 actions across
that full span, respectively. Both fine-tuned modes took 704.
[Full distributions](../experiments/m6a6-evidence/final/evaluation.json),
[fixed continuation traces](../experiments/m6a5-evidence/movement-traces.json.gz).

| Controller | Flight ticks | Forward / neutral / back | A / neutral / D | Jump held | Sprint held |
| --- | ---: | --- | --- | ---: | ---: |
| M6a5 frozen greedy | 704 | 576 / 128 / 0 | 704 / 0 / 0 | 320 | 0 |
| M6a5 frozen sampled | 716 | 547 / 151 / 18 | 443 / 258 / 15 | 442 | 101 |
| M6a6 fine-tuned greedy | 704 | 704 / 0 / 0 | 0 / 704 / 0 | 320 | 320 |
| M6a6 fine-tuned sampled | 704 | 694 / 10 / 0 | 183 / 517 / 4 | 425 | 325 |
| Fixed script or either fixed continuation | 704 | 704 / 0 / 0 | 0 / 704 / 0 | 0 | 704 |

## Training and throughput

The 64 PPO rollouts applied exactly 131,072 additional training ticks.
Checkpoints are named by cumulative ticks, starting at 131,072 and ending
at 262,144. Training episode counts are completions during each window.
Both policy modes landed 64/64 from the first updated checkpoint through
the final checkpoint. The first window had five falls and four timeouts.
All 4,411 completed training episodes in the subsequent windows landed.

| Additional ticks | Training landings / completed | Training mean return | Greedy / 64 | Sampled / 64 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | — | — | 0 | 60 |
| 16,384 | 604 / 613 | 0.9772 | 64 | 64 |
| 32,768 | 630 / 630 | 1.0000 | 64 | 64 |
| 49,152 | 631 / 631 | 1.0000 | 64 | 64 |
| 65,536 | 633 / 633 | 1.0000 | 64 | 64 |
| 81,920 | 624 / 624 | 1.0000 | 64 | 64 |
| 98,304 | 632 / 632 | 1.0000 | 64 | 64 |
| 114,688 | 632 / 632 | 1.0000 | 64 | 64 |
| 131,072 | 629 / 629 | 1.0000 | 64 | 64 |

In the last PPO update, approximate KL was 0.00560, clip fraction 0.03064,
entropy loss −1.56963, policy-gradient loss −0.00357, value loss
0.00000213, and explained variance 0.99951. The cumulative SB3 epoch
counter advanced from 256 to 512. The eight training windows took
15.67 seconds combined, or about 8,365 applied ticks/s. End-to-end wall
time, including startup, assessments and checkpoint writes, was 21.81
seconds, or about 6,010 applied ticks/s. This was one pinned logical CPU
on an Intel Core Ultra 7 255H.
[Window metrics](../experiments/m6a6-evidence/metrics),
[learning curve data](../experiments/m6a6-evidence/learning-curve.csv),
[learning curves](../experiments/m6a6-evidence/learning-curves.svg),
[wall time](../experiments/m6a6-evidence/wall-time.json),
[final checkpoint](../experiments/m6a6-evidence/checkpoints/000262144.zip).

## Reproduction and verification

Set `HORIZON_RESOURCES` to the prepared 26.3 launcher bundle. The
commands use the repo's locked runtime and recorded CPU affinities.
Choose available CPU indices if these differ on your host.

```sh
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
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 2-5 \
    python -m unittest discover -s tests/ppo -p test_ppo_landing.py -v
taskset -c 10 target/release/parkour-benchmark check benchmark/m5b2-v1
taskset -c 10 ./scripts/benchmark.sh 1 1

source_run=experiments/m6a5-evidence
evidence=experiments/m6a6-evidence
checks=artifacts/ppo/m6a6-review
mkdir -p "$checks"
(cd "$source_run" && sha256sum -c SHA256SUMS)
(cd "$evidence" && sha256sum -c SHA256SUMS)

taskset -c 0 python scripts/evaluate-landing.py "$source_run" 131072 "$checks/frozen" --fixed-script
taskset -c 0 python scripts/evaluate-landing.py experiments/m6a3-evidence/m6a2 131072 "$checks/m6a2"
taskset -c 0 python scripts/evaluate-landing.py "$evidence" 262144 "$checks/final"
taskset -c 0 python scripts/train-ppo.py evaluate "$evidence" 262144 "$checks/replay.json"
for name in frozen m6a2 final; do
    diff -qr "$evidence/$name" "$checks/$name"
done
cmp "$evidence/replay.json" "$checks/replay.json"

# Optional full experiment reproduction in a new directory.
# The original run used c7b2d44, so the provenance field records that commit.
run=artifacts/ppo/m6a6-review-run
/usr/bin/time -f '%e' -o "$checks/wall-seconds.txt" taskset -c 0 \
    python scripts/train-ppo.py train experiments/m6a6.json "$run" --fine-tune-from "$source_run"
```

Generate the learning curves from recorded metrics with Matplotlib 3.11.2.

```sh
python - "$evidence" "$checks" <<'PY'
import csv
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt

evidence, output = map(Path, sys.argv[1:])
start = json.loads((evidence / "provenance.json").read_text())["start_step"]
rows = []
for path in sorted((evidence / "metrics").glob("*.json")):
    record = json.loads(path.read_text())
    training = record["training"] or {}
    greedy, sampled = (record["evaluation"]["training"][mode] for mode in ("greedy", "sampled"))
    rows.append({
        "additional_ticks": record["step"] - start,
        "training_episodes": training.get("episodes"),
        "training_landings": training.get("outcomes", {}).get("success"),
        "training_success_rate": training.get("success_rate"),
        "training_mean_return": training.get("mean_return"),
        "greedy_success_rate": greedy["success_rate"],
        "sampled_success_rate": sampled["success_rate"],
        "greedy_mean_return": greedy["mean_return"],
        "sampled_mean_return": sampled["mean_return"],
    })
with (output / "learning-curve.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5.4), layout="constrained")
ticks = [row["additional_ticks"] for row in rows]
series = (("training", "Training window", "#007d72", "-"),
          ("greedy", "Greedy evaluation", "#974a00", "--"),
          ("sampled", "Sampled evaluation", "#2b62a0", ":"))
for ax, metric, scale, label in (
    (axes[0], "success_rate", 100, "Native landings (%)"),
    (axes[1], "mean_return", 1, "Mean episode return"),
):
    for prefix, name, color, style in series:
        values = [float("nan") if row[f"{prefix}_{metric}"] is None
                  else scale * row[f"{prefix}_{metric}"] for row in rows]
        ax.plot(ticks, values, style, color=color, label=name, linewidth=2)
    ax.set(ylabel=label, ylim=(-0.04 * scale, 1.06 * scale))
    ax.grid(alpha=0.2)
axes[0].legend(loc="lower right", frameon=False)
axes[1].set_xlabel("Additional applied training ticks")
fig.suptitle("M6a6 native landing on the seed-17 course")
with matplotlib.rc_context({"svg.hashsalt": "m6a6"}):
    fig.savefig(output / "learning-curves.svg", metadata={"Date": None})
PY
sed -i 's/[[:blank:]]*$//' "$checks/learning-curves.svg"
cmp "$evidence/learning-curve.csv" "$checks/learning-curve.csv"
cmp "$evidence/learning-curves.svg" "$checks/learning-curves.svg"
```

| Verification | Result |
| --- | --- |
| Setup, lock check, sync and release builds above | Passed with Rust 1.99.1 and Python 3.12.14. Release builds emitted the existing deprecated linker optimization warning. |
| Default and Horizon Rust suites above | 24 and 59 correctness tests passed, respectively, plus formatting, Clippy and tooling checks. Three opt-in Horizon throughput tests were skipped. |
| Python, PPO and focused suites above | Seven Python interface tests and the native partial-batch fault test passed in both modes. All 20 PPO tests passed, including three new focused tests. The three focused tests passed again independently. |
| Resource and Horizon revision checks | `(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)` matched all six files. The Horizon checkout was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. |
| Frozen benchmark integrity and movement reference commands above | The read-only integrity check replayed the benchmark's existing witnesses and perturbation sample, covering 1,140 cases and 200 stored witnesses. The movement reference validated two isolated players and exact 64-tick replay. Its pre-existing binary's build provenance was not independently verified. |
| Checkpoint and movement replays | Independent frozen and final evaluations reproduced the JSON and gzip traces byte for byte. Trainer evaluations matched the detailed evaluation metrics at both endpoints, and the M6a2 training-course results matched its archive. |
| Archive and Git integrity | `git diff --check`, the M6a5 and M6a6 SHA-256 manifests, and `git diff --exit-code 866ca37 -- benchmark experiments/m6a5-evidence experiments/m6a4-evidence experiments/m6a3-evidence` passed. |

The first diagnostic invocation hit a list-indexing error while formatting
launch data. Converting the positions to a NumPy array fixed it before any
results were saved or training code was changed. A standalone plot-snippet
invocation initially omitted the two shell variables. The documented
invocation generated byte-identical curve files on repeat.

## Scope and status

This is a single course, one training seed and one fine-tuning run.
Greedy repeats test same-build repeatability at the same spawn. Sampled
results use one fixed random stream. The early hop remains, and the
experiment does not establish continuous grounded running, other-seed
performance, generalization or cross-host training reproducibility.
The held-out split received no policy training, tuning or evaluation.
The user accepted M6a6 based on this evidence. [Acceptance record](MILESTONES.md#m6a6--full-parkour-landing-through-ppo-fine-tuning).
