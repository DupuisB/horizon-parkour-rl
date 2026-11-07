# M6a3 controlled reward-shaping experiment

The user accepted this reproducible negative experiment at
`d71b97a599399a9dd67528a4d63bb89e8947ffab`. Both final policies failed to
land, and neither reward configuration produced a meaningful approach.
The archived evidence and verification below support that acceptance.

## Protocol

M6a2 was accepted at `c45e5a00dad70fc4e9baa4518d279f816bfd841f` as a
reproducible experiment with an unresolved learning failure. Before modifying
the reward, replay of the initial and final saved policies matched the original
training-course evaluation metrics and hashes. All 128 final episodes timed
out. The final greedy policy peaked at Z = 1.122. The sampled median peak was
Z = 1.122 and the furthest episode reached Z = 2.049. The last runway block
begins at Z = 3. The policy held jump on 57.3% of sampled ticks and performed
3.125 detected takeoffs per episode, with median takeoff at Z = 0.874.
The native policy action path had already reproduced successful witnesses in
M6a2, and the fixed script again landed all 64 episodes through that path.
The evidence supported testing the reward without changing the interface.
[M6a2 protocol and original evidence](M6A2_PPO.md).

The M6a3 configuration adds only `approach_reward_scale = 0.10` to
Experiment A. Both runs use the seed-17 straight training course, 16 training
slots, seed 20261106, 131,072 applied physics ticks, v1 observations and actions,
and the same PPO settings and assessment cadence. The initial checkpoints
matched all four native trace hashes, covering both policy modes on the
training and validation suites. The seven straight validation courses were
assessed on the original schedule. The frozen evaluation split was reserved
and no witness data entered training or policy inputs.
[Shaped configuration](../experiments/m6a3.json).

## Reward

From the course spawn, trace a horizontal ray toward the nearest point on the
goal footprint. Its unit direction is **u**. The first exit from contiguous
level runway blocks along the ray is **L** blocks from spawn. For horizontal
feet displacement **x** from spawn, define `p = clip(dot(x, u) / L, 0, 1)` and
`Φ = 0.10 × p`. On this course the direction is +Z, the feet start at Z = 0.5
and the edge is at Z = 4, so L = 3.5. Progress depends on the longitudinal
projection, including during flight. Sideways movement alone gives zero
increase. Shaping is disabled by default.

The training adapter returns `R + γ Φ(next) − Φ(current)`, with the existing
PPO discount γ = 0.99 and native reward R. It sets the next potential to zero
on landing, falling, other native termination, or timeout. A forward step
on the slope produces a positive signal if its increase exceeds the discount
term. Moving backward down the slope produces a negative signal. The term is
bounded by 0.10 in magnitude. The adapter logs the native and shaped returns
separately and preserves the native success criterion and SB3 timeout bootstrap
interface. Exact feet coordinates come from opt-in batch info.

With a zero potential at spawn and at the end of an episode, the discounted
sum of shaping terms telescopes to zero for every complete trajectory. Waiting
or oscillating cannot raise that objective. The undiscounted shaping sum
equals `−(1 − γ) × sum(interior potentials)`, which explains the small negative
reported shaped returns on timeouts. The identity applies to environment
rewards. PPO still uses approximate values, GAE and timeout bootstrapping.

## Final checkpoint comparison

Each policy runs 64 episodes on the training course with evaluation seed
20261107. Repeated greedy episodes on the static course measure repeatability.
Returns in the table are undiscounted episode sums before any PPO bootstrap.
Progress is measured from the full trace including reset and terminal frames.
The edge region is the final block of longitudinal approach, Z in [3, 4),
within the runway footprint. An airborne player can enter that region.
The traces also record whether the player crosses Z = 4 and the maximum
projection for each individual episode.

| Policy | Landings / 64 | Native return | Shaped return | Mean ticks | Falls | Timeouts | Peak progress min / median / max | Edge region |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| M6a2 greedy | 0 | 0 | 0 | 40.00 | 0% | 100% | 17.8% / 17.8% / 17.8% | 0% |
| M6a3 greedy | 0 | 0 | −0.001605 | 40.00 | 0% | 100% | 15.5% / 15.5% / 15.5% | 0% |
| M6a2 sampled | 0 | 0 | 0 | 40.00 | 0% | 100% | 10.5% / 17.8% / 44.2% | 0% |
| M6a3 sampled | 0 | 0 | −0.002913 | 40.00 | 0% | 100% | 4.8% / 15.9% / 39.0% | 0% |
| Inactive | 0 | 0 | 0 | 40.00 | 0% | 100% | 0% / 0% / 0% | 0% |
| Uniform random | 0 | −0.3125 | −0.3125 | 37.80 | 31.25% | 68.75% | 0% / 21.8% / 100% | 15.6% |
| Fixed script | 64 | +1 | +1 | 20.00 | 0% | 0% | 100% / 100% / 100% | 100% |

A detected takeoff is a grounded-to-airborne transition with upward velocity
and jump input. Takeoff Z is the feet position on the preceding tick.

| Policy | Ticks with jump input | Takeoffs per episode | Median takeoff Z |
| --- | ---: | ---: | ---: |
| M6a2 greedy | 90.0% | 4.000 | 0.916 |
| M6a3 greedy | 35.0% | 1.000 | 0.500 |
| M6a2 sampled | 57.3% | 3.125 | 0.874 |
| M6a3 sampled | 57.7% | 3.141 | 0.744 |
| Inactive | 0% | 0 | — |
| Uniform random | 49.5% | 2.719 | 0.539 |
| Fixed script | 5.0% | 1.000 | 1.672 |

All 128 shaped episodes had absolute discounted shaping sums below
1.1 × 10⁻¹⁷. The largest absolute shaping term was 0.03165 in sampled
evaluation and 0.00281 in greedy evaluation. The reward tests also cover
stationary, forward, backward, and repeated reversing trajectories, and
compare landing, falling and truncation tick by tick with shaping disabled.

## Training and interpretation

Over 3,287 completed training episodes, M6a2 landed 27 times and fell 71
times. M6a3 landed 9 times and fell 84 times. All M6a3 training landings were
in the first 32,768 ticks. At 16,384 ticks the sampled shaped policy landed
3/64 versus 2/64 for M6a2. Both returned to 0/64 by the 32,768-tick
checkpoint and stayed there. Each final training window had 411 timeouts
and zero falls. The final shaped checkpoint also landed 0/112 in each
mode on the separate validation suite.

| Final PPO update or run measure | M6a2 | M6a3 |
| --- | ---: | ---: |
| Mean shaped episode return, final training window | 0 | −0.002767 |
| Approximate KL | 0.00617 | 0.00797 |
| Clip fraction | 0.0444 | 0.0997 |
| Entropy, nats | 2.680 | 2.869 |
| Value loss | 0.0000125 | 0.0000278 |
| Explained variance | 0.796 | 0.986 |
| Policy gradient loss | −0.00427 | −0.00859 |
| PPO learn time | 15.65 s | 39.07 s |
| Applied ticks per second during learn | 8,373 | 3,354 |
| Applied ticks per second inside batch step | 80,666 | 26,895 |
| Full CLI wall time, including evaluation and saves | — | 53.04 s |
| Applied ticks per second over full CLI wall time | — | 2,471 |

The throughput measurements used CPU 0 on the same host. Rust verification
was active during the shaped run, and both policy inference and optimizer
time increased. These timings include host contention and reward bookkeeping.
Full CLI wall time is available only for M6a3.

At this coefficient and seed, shaping changed the action distribution but
produced no meaningful improvement in approach, exploration near the gap,
or landing. Both final policies stayed short of the edge, and sampled
takeoffs remained concentrated near spawn. The early sampled landings show
the policy could reach the goal by chance. The fixed route also shows a
jump can succeed from inside the runway. Together with the late disappearance
of falls, the data are consistent with early fall penalties favoring safer
behavior as PPO updates the policy. A potential difference redistributes
feedback within the trajectory while preserving its complete discounted
return. Neither the trajectories nor the reward identity indicate profitable
reward farming. These results cover one course, seed and scale.

The next diagnostic would be one matched fall-cost ablation with shaping
off and the −1 fall reward set to zero, keeping fall termination and the +1
landing reward. Compare the approach and fall distributions as well as
landing success to test whether the fall cost suppresses approach.

## Reproduction and verification

The two archived runs contain the original final checkpoint bytes, window
metrics, configuration, provenance, saved-checkpoint replay results and
compressed training-course traces. The complete local runs under
`artifacts/ppo/a` and `artifacts/ppo/m6a3` also retain intermediate
checkpoints. The M6a2 run files were checked against their pre-change hashes.
The clean M6a3 training revision was
`ab884da8131809afa251a275360d5406879633a9`.
[Archived evidence and checksums](../experiments/m6a3-evidence).

Use the prepared [Horizon bundle](HORIZON_INTEGRATION.md) and an available
logical CPU in place of 0 if needed. The full run is opt-in. Only one shaped
training invocation was performed.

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

/usr/bin/time -f '%e' -o /tmp/m6a3-wall-seconds.txt taskset -c 0 python scripts/train-ppo.py train experiments/m6a3.json artifacts/ppo/m6a3

evidence=experiments/m6a3-evidence
mkdir -p artifacts/ppo
taskset -c 0 python scripts/train-ppo.py evaluate "$evidence/m6a2" 131072 artifacts/ppo/m6a2-review-replay.json
taskset -c 0 python scripts/train-ppo.py evaluate "$evidence/m6a3" 131072 artifacts/ppo/m6a3-review-replay.json
cmp "$evidence/m6a2/replay.json" artifacts/ppo/m6a2-review-replay.json
cmp "$evidence/m6a3/replay.json" artifacts/ppo/m6a3-review-replay.json
taskset -c 0 python scripts/trace-ppo.py "$evidence/m6a2" 131072 artifacts/ppo/m6a2-review-traces.json.gz --fixed-baselines
taskset -c 0 python scripts/trace-ppo.py "$evidence/m6a3" 131072 artifacts/ppo/m6a3-review-traces.json.gz
cmp "$evidence/m6a2/approach-traces.json.gz" artifacts/ppo/m6a2-review-traces.json.gz
cmp "$evidence/m6a3/approach-traces.json.gz" artifacts/ppo/m6a3-review-traces.json.gz
(cd "$evidence" && sha256sum -c SHA256SUMS)
```

| Command or check | Result |
| --- | --- |
| Setup, locked dependency install and release builds above | Passed. The existing deprecated linker optimization warning appeared. |
| `./scripts/verify.sh` | 24 tests passed, along with format, Clippy and tooling checks. |
| `./scripts/verify.sh --horizon` | 59 tests passed. Three opt-in throughput tests were skipped. |
| `./scripts/verify-python.sh --ppo` | Native fault test, seven interface tests and six PPO/reward tests passed. The first `python -m unittest discover -s tests/ppo -v` run exposed an incorrectly rotated test spawn. The corrected suite passed. |
| `target/release/parkour-benchmark check benchmark/m5b2-v1` | Verified 1,140 cases, 200 stored witnesses and the perturbation sample as a benchmark integrity check. |
| `taskset -c 0 ./scripts/benchmark.sh 1 1` | Existing reference binary passed movement, isolation and bit-exact 64-tick replay checks. Its build provenance was outside this check. |
| `taskset -c 0 python scripts/evaluate-baselines.py --split training --output artifacts/ppo/m6a3-m6a1-training-smoke.json` | All three published M6a1 training trace hashes and untimed metrics matched. |
| `git diff --exit-code c45e5a0 -- benchmark docs/m6a1-baselines.json docs/m6a2-results.json experiments/m6a2-a.json experiments/m6a2-b.json` | Frozen benchmark and prior published evidence matched. |
| `git -C ../horizon rev-parse HEAD` and `git -C ../horizon status --short` | Pinned revision matched and checkout was clean. |
| `(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)` | All six resource hashes matched. |
| Checkpoint replay and trace commands above | Both final replays matched every saved evaluation metric and trace hash. Both archived movement traces reproduced byte for byte. |
| `git diff --check` and archived checksum check | Passed. |

Checkpoint evaluation was reproduced in separate processes on this host and
bundle. End-to-end training repetition and cross-host determinism remain
unmeasured.
