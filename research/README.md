# Parkour research tools

Run the tools from the repository root after Windows setup. The runner forwards arguments to the named script in [the tools directory](scripts/).

```powershell
.\.venv\Scripts\python.exe research/run.py parkour_campaign_audit fingerprint fixtures/courses/diagonal-jump.json
.\.venv\Scripts\python.exe research/run.py evaluate_campaign --help
```

- [V2 courses and evaluation](../docs/V2_CAMPAIGN_COURSES.md)
- [V3 courses and evaluation](../docs/V3_CAMPAIGN_COURSES.md)
- [Certified diverse splits and uniform versus PLR results](../docs/DIVERSE_PLR_RESULTS.md)
- [INF8250AE ten-seed fixed-course benchmark and reproduction commands](paper-multiseed/SUMMARY.md)
- [Observation layouts and policy experiments](../docs/RL_ENVIRONMENT.md#experimental-route-policy-layout-clearance_3d)
- [Frozen policy evaluation in Studio](../docs/WINDOWS.md#evaluate-a-frozen-research-policy-in-studio)

The exploratory scripts `collect_recovery_demos`, `course_experiment_report`, `recovery_policy`, `refine_spawn_policy`, `report_voxel_campaign` and `train_shared_without_demos` remain here for reproducing one-off experiments.

Existing fixture paths and archived evidence retain their recorded names. To regenerate a historical sealed release, use the Git revision in its freeze manifest. Managed PPO similarly requires the recorded source and dependency hashes for exact checkpoint resume. The Studio can still read existing archives, including the historical `ordered_landing_v1` reward contract. To compose that reward explicitly, pass `reward.version=ordered_landing_v1` with G2 to the config resolver.
