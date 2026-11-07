# M10b - Movement away from the goal

This page records the v3 reward experiment. [M9a](M9A_CONTROLS_REWARDS.md)
defaults to zero away cost and exposes v3 through `--custom-profile legacy`.

New custom-course launches use `m1_goal_distance_v3`. They retain relative
action version 4 and the time cost, and add:

`away reward = -0.01 * max(0, current distance - previous tick distance)`

Distance is the existing 3D Euclidean distance from the player's feet to the
nearest point of the goal landing rectangle. The first transition compares
against the spawn distance. Each attempt owns its previous-distance state;
reset creates a fresh attempt. Airborne and terminal ticks count as well as
grounded ticks. A one-block increase costs 0.01; no movement or movement closer
adds zero away cost. Every outward leg of an oscillation is charged. Returning
does not refund it or reset the existing closest-ever progress reward.

The CLI accepts `--away-reward` (default `-0.01`, nonpositive and finite).
Existing configurations without this field use zero. Both legacy custom reward
versions v1 and v2 remain recognized. The observation/action formats, physics,
success/fall/timeout rules and best-replay ranking are unchanged. Checkpoints
retain the strict provenance gate. No historical results are rewritten.

Other defaults: finish +10, progress up to approximately +0.1 per attempt,
fall/timeout -0.2, and time -0.0001 per tick. All components add together.
This is a direct-distance heuristic, not route planning: it can penalize useful
detours or jumping upward. Learning improvements require a separate experiment.

To use it, stop the old run, wait until stopped, then start a fresh run with
`/parkour train start NAME` and `/parkour best loop`. No game rebuild or course
re-export is needed for this Python-only reward change. An already-running
worker retains its old loaded implementation.

Verification: 36 PPO tests, including stationary/approaching/retreating,
oscillation, airborne and terminal accounting, invalid weights, fresh-attempt
state and legacy zero cost; archive/controller checks; and a bounded five-second,
4,096-tick Windows smoke in `artifacts/windows/away-penalty`. The smoke completed
4,096 optimized ticks. Per-episode away totals were independently recomputed
from saved native poses. Native Windows setup and the full Windows verifier
are the platform checks; the original Unix verifier still fails at its `cc`
probe under Git Bash, as documented in the migration report. No overnight run
was started. Milestone acceptance remains subject to user review.

Final `scripts/verify-windows.ps1` passed: 69 Rust correctness tests, the native
fault test, 14 archive tests, 15 Python interface tests, 36 PPO tests, eight viewer
tests, 15 native-mod tests, formatting/Clippy and frozen benchmark checks.
The unrelated throughput test was skipped, as were the platform-gated Linux
memory benchmarks. The smoke worker exited normally; 295 stored transitions
and their episode totals independently matched the distance penalty formula.
