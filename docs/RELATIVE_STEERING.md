# M10a - Relative steering and a small time cost

This page records the v4 action experiment. [M9a](M9A_CONTROLS_REWARDS.md)
retains the relative turns and time cost with its v5 action schema.

New custom-course launches use action version 4. The five action dimensions
remain forward/backward, strafe, jump, sprint, and heading. Heading indices
0 through 6 now mean relative turns of `-15, -6, -2, 0, +2, +6, +15` degrees
per controlled tick. At 20 Hz, the fastest turn is 300 degrees/second. Yaw wraps
to `[-180, 180)`. Each slot derives its next heading from the last actual native
observation; resets restore the spawn heading and masked slots do not turn.
The native physics tick and movement code are unchanged.

Custom reward version `m1_goal_distance_v2` adds a default `-0.0001` cost on
every applied tick, including the final tick. This costs `0.002` per simulated
second or `0.06` over 600 ticks. Finish remains +10; the other reward values
and task-progress ranking are unchanged. The CLI accepts `--tick-reward` for
custom courses. Positive or nonfinite time rewards are rejected.

Versions 1-3 keep their original action meanings. Named six-jump presets keep
version 3 and their existing rewards. Legacy custom reward records omit the
tick term and retain a zero cost. Old archives are not rewritten. Configs,
provenance, and traces identify the new versions. Recorded replay poses contain
the actual native yaw; viewers do not reinterpret old headings as relative turns.
The strict resume gate remains in place: do not reuse an old-action checkpoint
with the new action space.

To use the changes, close the old game and launch the updated executable with
the root `launch-minecraft.ps1`. If an old worker is running, request
`/parkour train stop` and wait for its stopped status. Start a fresh experiment
on an existing export:

```text
/parkour train start my-course
/parkour best loop
```

Each start creates a separate run directory. No re-export is needed if the live
course still matches its export. New runs learn from scratch. Bounded turning
and a time cost do not guarantee a smooth policy: it can still repeatedly choose
a turning action. Learning quality needs a separate experiment.

Windows verification: `scripts/verify-windows.ps1`, focused native turning tests,
reward accounting tests, and a five-second/4,096-tick PPO smoke under
`artifacts/windows/relative-steering`. The smoke completed 4,096 optimized ticks.
All 291 saved frame transitions matched their selected relative angle, and
episode time-cost totals matched applied ticks. Historical checkpoint inference
and frozen data checks remain part of the unchanged regression suite.

Final Windows checks passed: setup's native C probe; 69 Rust correctness tests;
one Python/native fault test; 14 archive tests; 15 Python interface tests;
34 PPO tests; eight viewer tests; 15 native-mod tests; formatting and Clippy;
and the frozen verifier's 1,140 cases/200 witnesses. One opt-in throughput test
was skipped as unrelated; Linux allocator/RSS benchmarks remain platform-gated.
The original `scripts/verify.sh` was attempted in Git Bash and still exits 1
at its Unix-only `cc` probe; `scripts/verify-windows.ps1` passed instead.
The first compilation check found a spawn yaw f64-to-f32 collection mismatch,
which was corrected before the successful native build and tests.

`tests/graphics/m8c3_windows.py` also passed with the rebuilt executable and
new action/reward versions. Evidence is in
`artifacts/windows/relative-steering-graphics` and `migration/steering-graphics.log`.
Its bounded managed run stopped at 16,488 applied ticks, with 172 episodes and
two native training successes. This establishes pipeline operation, not a
reliable learned policy. Ghost looping, boundary-only updates, duplicate
rejection, game-exit survival, reconnect and cooperative stop were rechecked.
No overnight training was started. The pin/reference and frozen data stayed
unchanged. Milestone acceptance awaits user review.
