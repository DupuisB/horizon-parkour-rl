# Windows Setup & Parkour Studio

## Prerequisites

- Windows x64 with Visual Studio C++ x64 Build Tools
- `git`, `rustup` (installs Rust `1.99.1`), and `uv`
- In-repo gitignored `minecraft/` folder containing:
  - `minecraft/horizon/`: clean clone of Horizon at commit `41f822b659789780f58d32c63ddfb6887ea1b8bf`
  - `minecraft/resources/26.3/`: prepared Minecraft Java 26.3 resource bundle containing `horizon-resources.json`

*(Alternatively, set `HORIZON_DIR` and `HORIZON_RESOURCES` explicitly, or place `horizon/` and `resources/26.3/` in the parent directory.)*

## Setup, Build & Verify

From PowerShell at the repository root:

```powershell
.\scripts\setup-windows.ps1        # provisions Python 3.12.14, .venv, Windows SDK, checks pin, and builds
.\scripts\build-windows.ps1        # rebuilds Python extension, rl-config, tools, and modded horizon-client
.\scripts\verify-windows.ps1       # runs fmt, clippy, Ruff, ty, and Rust, Python, PPO and Studio tests
```

Use `.\scripts\setup-windows.ps1 -SkipBuild` to provision toolchains without building, or `.\scripts\build-windows.ps1 -PythonOnly` to rebuild only the PyO3 extension.

## Parkour Studio (In-Game Creative Mod)

Launch the modded Horizon Creative client (opens at the title screen by default):

```powershell
.\scripts\launch-minecraft.ps1
```

Pass `-World NAME` to jump straight into a specific save (e.g. `-World Parkour-Windows`), or `-Title` to force the title screen. Build courses with stone and cobblestone, then use the Studio menu or chat commands:

```text
/parkour pos1 X Y Z
/parkour pos2 X Y Z
/parkour spawn
/parkour goal X Y Z
/parkour route add X Y Z
/parkour export my-course
/parkour train profiles
/parkour train start my-course A1
/parkour train start my-course G2 unlimited
/parkour train start my-course S1
/parkour train status
/parkour best loop
/parkour latest loop
/parkour latest swarm loop
/parkour train stop
/parkour best stop
```

`S1` (`Staged S1`) runs the Phase 1 staged landing curriculum (`StagedBatch`,
`TimedPPO`, `NativeTickBuffer`, `RecordDurations(adaptive_entropy=True)`) and
requires authored intermediate targets (`/parkour route add X Y Z`). `G2`
(`Guided G2`, `ordered_landing_v2`) runs classic non-staged `FullMapBatch` PPO
with staged-like rewards (`+1.0` per ordered landing and finish, `0.15`
closest-approach shaping, `-0.02` crouch penalty, `0.0` fall/deadline). Passing
`unlimited` (or `0`, or choosing `Unlimited` in Studio) runs until
`/parkour train stop`.

Training runs in an independent detached worker process. New installations keep Studio control state in `.local/studio-training/`. Existing installations continue using their previous control directory to retain run associations and worker locks. Reopen the save at any time and run `/parkour best loop` to recover live ghost playback.

## Evaluate a research policy in Studio

In a Creative save, open any course with intermediate route targets in Parkour Studio (`J`) and click **Evaluate AI** to pick from every discovered policy checkpoint in `artifacts/` (no CLI environment variables required), or run chat commands directly:

```text
/parkour eval models
/parkour eval diverse-voxel sample COURSE 16
/parkour eval diverse-voxel-best greedy COURSE
/parkour eval diverse-runway sample COURSE 16
/parkour eval voxel sample COURSE 64
/parkour eval artifacts/models/my-policy.pt sample COURSE 16
```

Named shortcuts (`diverse-voxel`, `diverse-voxel-best`, `diverse-runway`, `voxel`, `runway`, `clearance`) appear in Minecraft's `/parkour eval` tab-autocomplete and auto-detect their observation layout from the checkpoint, as do bare `.pt` paths. Explicit `LAYOUT=PATH.pt` overrides and environment overrides (`PARKOUR_EVAL_CHECKPOINT`, `PARKOUR_EVAL2_CHECKPOINT`, `PARKOUR_EVAL3_CHECKPOINT`) remain supported. Sample mode defaults to 64 attempts and accepts 1–4096. Studio publishes and plays the first finish or the best attempt if none finish, reusing a warm `eval-server` helper process across evaluations to avoid repeating Python/PyTorch/`Resources` startup (reloading modified `.pt` files automatically).

| Model | Default checkpoint path | Override |
| --- | --- | --- |
| `diverse-voxel` | `artifacts/diverse-voxel-10k/overnight/final/actor.pt` | `PARKOUR_EVAL_DIVERSE_VOXEL_CHECKPOINT` |
| `diverse-voxel-best` | `artifacts/diverse-voxel-10k/overnight/best-dev/actor.pt` | `PARKOUR_EVAL_DIVERSE_VOXEL_BEST_CHECKPOINT` |
| `diverse-runway` | `artifacts/diverse-plr-scale/stage-b/final/actor.pt` | `PARKOUR_EVAL_DIVERSE_RUNWAY_CHECKPOINT` |
| `voxel` | `artifacts/v4-voxel/frozen/voxel.pt` | `PARKOUR_EVAL3_CHECKPOINT` |
| `runway` | `artifacts/v3-campaign/frozen/candidate.pt` | `PARKOUR_EVAL2_CHECKPOINT` |
| `clearance` | `artifacts/night/frozen/policy.pt` | `PARKOUR_EVAL_CHECKPOINT` |

Existing `/parkour eval greedy COURSE`, `eval2` and `eval3` commands remain aliases.

## Headless CLI Training & Course Generation

```powershell
# Generate a seeded course
.\target\debug\generate-course.exe diagonal 34 artifacts/courses/diag-34.json

# Run a bounded PPO experiment
.\scripts\training-windows.ps1 start --profile A1 --course-file fixtures/courses/diagonal-jump.json --seconds 60 --steps 16384 --eval-samples 3 --root artifacts/cli-smoke
.\scripts\training-windows.ps1 status --root artifacts/cli-smoke
.\scripts\training-windows.ps1 stop --root artifacts/cli-smoke
.\scripts\training-windows.ps1 open --root artifacts/cli-smoke
```

Pass `--unlimited` or `--seconds 0` to remove the time limit. An explicit `--steps` still caps training. CLI and Studio use each profile's evaluation defaults. Full-map profiles evaluate every 131,072 ticks with three sampled attempts, and S1 evaluates every 32,768 ticks with 15 sampled attempts. The CLI can override these using `--eval-every` and `--eval-samples`.

## Staged training on one authored course

Export the course with ordered `route.targets` and a separate finish. For the bundled
six-jump course, compare fresh PPO policies using one-tick controls and selectable
one-, four-, or eight-tick holds. Its spawn already faces the straight opening
jump. Omit `--fixed-opening-yaw` on a course that requires opening steering.

```powershell
.\.venv\Scripts\python.exe research/run.py staged_training pilot --course fixtures/courses/six-jump-guided.json --fixed-opening-yaw --out artifacts/staged-pilot
.\.venv\Scripts\python.exe research/run.py staged_training course --pilot artifacts/staged-pilot --out artifacts/staged-course
```

The pilot uses three paired seeds and 131,072 Horizon training ticks per arm
and seed by default. Budgets round up to a complete PPO rollout. Compare the
actual ticks, repeat landing rates, and timing breakdown in
`artifacts/staged-pilot/comparison.json`. The curriculum continues the arm
with the highest mean sampled landing rate, with greedy rates and discovery
time breaking ties. It defaults to that arm's strongest seed. Use `--arm` and
`--seed` to override the selection, or `course --course FILE` for a fresh start.
Run directories must be new.

The same policy learns each successive stage. It advances after a greedy
attempt and at least 80 of 100 sampled attempts from spawn reach the stage
in order. Each stage has a separate `--ticks` budget. Earlier landings can be
replayed as practice starts, and their physics ticks count in that budget.
Evaluation always runs continuously from the original spawn. The run's
`summary.json` gives the final passing depth and CPU timings, and
`evaluations.jsonl` and `evaluation-episodes.jsonl` contain checkpoint and
per-attempt results.

To watch the course run in-game, open the matching course geometry in a
local Creative world. While the trainer is running, launch the client with
its replay directory and load either ghost in chat.

```powershell
.\scripts\launch-minecraft.ps1 -ReplayRoot artifacts/staged-course/ghosts
```

```text
/parkour replay load latest
/parkour replay play
/parkour replay load best
/parkour replay play
```

Load `latest` again after a new evaluation to refresh the replay. The
trainer publishes new files at evaluation boundaries. For an already
running client launched with the default replay directory, pass
`--ghost-dir artifacts/replays` to the trainer and use
`/parkour replay load staged-six-jump-guided-latest` for this fixture.
