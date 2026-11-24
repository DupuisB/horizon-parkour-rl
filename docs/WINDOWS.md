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
.\scripts\verify-windows.ps1       # runs fmt, clippy, Rust, Python, config, archive, PPO & native mod tests
```

Use `.\scripts\setup-windows.ps1 -SkipBuild` to provision toolchains without building, or `.\scripts\build-windows.ps1 -PythonOnly` to rebuild only the PyO3 extension.

## Parkour Studio (In-Game Creative Mod)

Launch the modded Horizon Creative client:

```powershell
.\scripts\launch-minecraft.ps1
```

Pass `-World NAME` to open a specific save or `-Title` to open the title screen. Build courses with stone and cobblestone, then use the Studio menu or chat commands:

```text
/parkour pos1 X Y Z
/parkour pos2 X Y Z
/parkour spawn
/parkour goal X Y Z
/parkour route add X Y Z
/parkour export my-course
/parkour train profiles
/parkour train start my-course A1
/parkour train status
/parkour best loop
/parkour latest loop
/parkour latest swarm loop
/parkour train stop
/parkour best stop
```

Training runs in an independent detached worker process. Reopen the save at any time and run `/parkour best loop` to recover live ghost playback.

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
