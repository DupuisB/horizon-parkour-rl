# Horizon Parkour RL

A reproducible, headless Minecraft parkour reinforcement-learning environment and in-game Creative studio built on Horizon's controlled player tick (pinned at `41f822b659789780f58d32c63ddfb6887ea1b8bf`, Minecraft Java 26.3).

Trained policies clearing unseen courses in-game ([more recordings](media/README.md)):

| Unseen multi-obstacle chain | Unseen six-jump course |
| :---: | :---: |
| ![Unseen multi-obstacle chain](media/gifs/ingame-dense-chain-voxel.gif) | ![Unseen six-jump course](media/gifs/ingame-six-jump-runway.gif) |
| **Unseen double Neo** | **Unseen low ceiling** |
| ![Unseen double Neo](media/gifs/ingame-double-neo-voxel.gif) | ![Unseen low ceiling](media/gifs/ingame-2bc-ceiling.gif) |

## Core capabilities

- **Deterministic Rust simulation** (`src/`): Static v1 JSON courses, seeded procedural course generator (`generate-course`), and synchronous multi-slot batch stepping through Horizon's real movement and collision tick.
- **Modern Full-Map RL stack** (`python/horizon_parkour/`, `configs/`, `rl-config/`):
  - **Action v7**: Held movement, jump, sprint, crouch, and 7-choice relative yaw steering (`[-15°, -6°, -2°, 0°, +2°, +6°, +15°]`).
  - **Observation v6**: 18 ego-frame player/control features, `7×9×9` local block occupancy, exact finish/target top-face rectangles, and canonical padded full-map block tokens (up to 8,192 blocks).
  - **Full-Map PPO v2**: Stable-Baselines3 `MultiInputActorCriticPolicy` with masked multi-head attention over integer-relative map blocks.
  - **Versioned profiles (`configs/`)** with autonomous, guided, and staged modes. Each run records its reward settings in a SHA-256-bound canonical config and uses `scored_deadline_v1` timeout semantics.
- **Parkour Studio native mod** (`native/parkour-ai/`): Author courses in Horizon Creative, export them to v1 JSON, launch and monitor detached PPO runs, and watch live 20 Hz best/latest/swarm ghosts directly in-game.

In Parkour Studio, select **Autonomous A1 (Hold Forward)** (`A1Forward`) under **Train AI → Training mode** to train with forward held every tick. It uses the same reward and observations as A1.

## Quick start (Windows)

Place the pinned Horizon clone at `minecraft/horizon` and prepared Minecraft 26.3 bundle at `minecraft/resources/26.3` (gitignored under `/minecraft/`), then run:

```powershell
.\scripts\setup-windows.ps1
.\scripts\build-windows.ps1
.\scripts\verify-windows.ps1
```

Launch Minecraft Creative with Parkour Studio:

```powershell
.\scripts\launch-minecraft.ps1
```

Run a headless CLI training experiment:

```powershell
.\scripts\training-windows.ps1 start --profile A1 --course-file fixtures/courses/diagonal-jump.json --seconds 60 --steps 16384 --eval-samples 3 --root artifacts/cli-smoke
.\scripts\training-windows.ps1 status --root artifacts/cli-smoke
.\scripts\training-windows.ps1 stop --root artifacts/cli-smoke
.\scripts\training-windows.ps1 open --root artifacts/cli-smoke
```

## Documentation

- [Design reasoning & decisions](docs/DECISIONS.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Research tools and campaigns](research/README.md)
- [RL environment, rewards & configs](docs/RL_ENVIRONMENT.md)
- [Course format](docs/COURSE_FORMAT.md)
- [Windows setup & Parkour Studio](docs/WINDOWS.md)
- [In-game recordings](media/README.md)
