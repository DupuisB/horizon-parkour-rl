# Architecture

```text
Course JSON (Creative export or generate-course)
   │
   ▼
Rust Core (src/)
   ├─ course.rs / authoring.rs / generator.rs   — v1 schema, validation, seeded layouts
   ├─ environment.rs                            — HorizonResources, ParkourEnvironment, ParkourEnvironmentSet
   ├─ replay.rs                                 — recorded frame validation and playback cursor
   └─ python.rs + python/observation.rs         — PyO3 _native module (Action v7, Observation v6 base)
   │
   ▼
Python RL & Training (python/horizon_parkour/, scripts/, configs/, rl-config/)
   ├─ __init__.py                               — ParkourBatch & ParkourEnv (Gymnasium)
   ├─ full_map.py + experimental_rewards.py     — Dict observations, full-map rewards, recording
   ├─ map_policy.py + ppo.py                    — FullMapExtractorV2 / FullMapPolicyV2, ParkourVecEnv, TimedPPO
   ├─ configs/ + rl-config/                     — Hydra YAML profiles → canonical SHA-256 JSON validator
   └─ scripts/train_*.py, horizon_training.py— Detached Windows PPO worker, provenance, atomic replays
   │
   ▼
Parkour Studio Native Mod (native/parkour-ai/, native/parkour-windows-files/)
   ├─ Staged into .local/windows/horizon-41f822b6... via scripts/stage-windows.py
   ├─ Creative course authoring, export (/parkour export), and Studio UI
   ├─ Training launch/status/stop via scripts/horizon_training.py
   └─ 20 Hz tinted ghost playback (Best / Latest / Swarm / Archived snapshots)
```

## Workspace layout

- `minecraft/` *(gitignored)* — Self-contained local Horizon checkout (`minecraft/horizon` at `41f822b659789780f58d32c63ddfb6887ea1b8bf`), prepared Minecraft 26.3 bundle (`minecraft/resources/26.3`), Python 3.12 runtime, and Windows SDK packages.
- `src/` — Core Rust library, `generate-course`, and `parkour-export` binaries.
- `rl-config/` — Standalone Rust validator (`parkour-config`) shared by Python scripts and the native Studio mod.
- `python/horizon_parkour/` — Single modern Python package built via `maturin`.
- `configs/` — Hydra YAML declarations for `A0`, `A1`, `A1Forward`, `G0`, `G1`, `G2` and `S1`.
- `scripts/` — Windows setup, build, launch, verification, and detached training/replay management scripts.
- `research/` ? Campaign generation, training, audit, and evaluation tools. The associated policy and observation modules are in `python/horizon_parkour/research/`.
- `native/` — Parkour Studio native mod sources, patches against pinned Horizon, and Windows file-handle guard helper.
- `fixtures/courses/` — Hand-authored v1 courses (`flat-platform`, `two-platform-gap`, `diagonal-jump`, `platform-sequence`, `six-jump`, `ceiling-two-jump`).
- `tests/` — Rust unit/integration suites and Python suites (`rewards`, `config`, `training`, `python`, `ppo`, `graphics`).
