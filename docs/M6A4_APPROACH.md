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
