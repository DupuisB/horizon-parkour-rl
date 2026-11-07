# M6b5 frozen continuation plan

Use the final M6b4 checkpoint from reference `5909fa7`. The 32 ordered
IDs, full geometry hashes and eight ordered slot pools are the existing
[selection](../m6b4-plan/selection.json). Use the existing
[configuration](../m6b4-plan/config.json) with only `total_timesteps`
set to 393,216 for this segment. Each rollout is 256 ticks per slot and
2,048 transitions. The 192 rollouts preserve the 421-feature observations,
v1 actions, sparse native landing reward and PPO architecture and settings.

[The frozen continuation record](continuation.json) pins the M6b4 checkpoint
and window log by SHA-256. The ZIP contains policy and Adam tensors, SB3
configuration and counters, the last observation and episode-start flags.
It lacks the Python, NumPy and Torch RNG states, Horizon player and world
state, and the scheduler's active course assignments. The last observation
and flags alone are insufficient to resume the unfinished episodes. The
previous rollout was collected and optimized at the checkpoint boundary.

Seed the fresh CPU process via SB3's existing load path with
`(20261106 + 393216) % 2**32 = 20654322`. SB3 seeds Python, NumPy, Torch
and the training environment before building the policy and restoring the
saved parameters. Aggregate the archived applied ticks by course. On the
initial full reset select the least-exposed course in each frozen pool,
breaking ties by pool order. Fresh native episodes reset to the segment
seed plus the logical slot index. Keep the same cumulative least-tick
rule for every subsequent terminal reset. Rollout and reporting boundaries
carry the live episodes and counters. A clean startup avoids splicing
new rollout rows onto the prior native episodes. This is a deterministic
restart protocol from saved parameters and accounting, with no bitwise
continuation claim about the old random streams or native episodes.

The 32-course branch reaches 524,288 ticks, including M6b4's 131,072.
SB3's preserved lifetime counter includes the ancestor's 262,144 ticks,
so its final checkpoint is `000786432.zip`. Save intermediate diagnostic
checkpoints at branch ticks 262,144 and 393,216 and record their hashes.
Evaluate only the final checkpoint with the M6b4 seeds and procedures on
the 32 selected courses, the original M6a6 course and the 20 validation
courses. Validation plays no role in checkpoint selection.
