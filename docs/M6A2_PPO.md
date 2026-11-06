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
