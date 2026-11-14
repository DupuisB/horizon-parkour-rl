# Horizon Parkour RL

A headless Minecraft parkour environment using Horizon's controlled player tick. The Rust crate implements a portable static course format, individual episode reset and step, and synchronous batch stepping across independent environments. [Course format and examples](docs/COURSE_FORMAT.md), [environment API](docs/ENVIRONMENT.md).

Read [AGENTS.md](AGENTS.md), the [specification](docs/SPEC.md), [architecture](docs/ARCHITECTURE.md), [milestones](docs/MILESTONES.md), [decisions](docs/DECISIONS.md), and [measured baseline](docs/BASELINE.md).

Install rustup and Rust 1.99.1 with rustfmt, Clippy, and a native C compiler and linker. Setup checks that `cc` (or the compiler executable named by `CC`) can compile and link a C program. Then run:

```sh
./scripts/setup.sh
./scripts/verify.sh
```

Course verification needs no local Horizon checkout or game resources. Cargo may fetch pinned Horizon sources when resolving the lockfile. Set `HORIZON_DIR` to report the revision of another reference checkout.

Use the seeded course generator to export straight, diagonal, or sequence layouts as v1 JSON. [Generator commands and parameters](docs/GENERATION.md).

For the headless movement and environment tests, set `HORIZON_RESOURCES` to a prepared Minecraft 26.3 resource directory and run `./scripts/verify.sh --horizon`. See the [integration guide](docs/HORIZON_INTEGRATION.md) for resource preparation and expected results.

The opt-in `replay-viewer` opens M1 courses and archived parkour episodes with Horizon's renderer. With prepared resources and a display, run `cargo run --release --locked --features viewer --bin replay-viewer -- --example m6a6`. [Setup, camera controls and four debugging examples](docs/M7B_REPLAY_DEBUGGING.md).

The Parkour AI native mod adds a coordinates HUD, course export and
archived ghost playback, training history, and live best-run replay to Horizon Creative.
[Build, mark and export a course](docs/M8A_COURSE_AUTHORING.md),
[watch archived attempts in the game](docs/M8B_NATIVE_REPLAY.md),
[browse experiments and play saved snapshots](docs/M8C1_TRAINING_HISTORY.md),
[manage PPO training](docs/M8C2_TRAINING_CONTROLS.md), and
[train on a Creative export with a live best-run ghost](docs/M8C3_CUSTOM_COURSE_TRAINING.md).
Fresh custom-course runs use the [M9a controls and rewards](docs/M9A_CONTROLS_REWARDS.md).

The opt-in `parkour-reachability` CLI searches for straight and diagonal jump witnesses and replays their recorded actions through Horizon. [Commands and evaluation](docs/REACHABILITY.md).

The `parkour-benchmark` CLI regenerates and checks the frozen M5b2 single-jump benchmark and exports its course references as v1 JSON. [Calibration results and reproduction commands](docs/CALIBRATION.md).

The opt-in environment benchmarks cover the scripted gap jump and compare batch with individual stepping across up to 1,024 slots. The separate `./scripts/benchmark.sh` command runs the existing reference benchmark executable. [Environment throughput](docs/ENVIRONMENT.md#throughput), [batch scaling](docs/BATCH_SCALING.md), [baseline evidence](docs/BASELINE.md).

The Gymnasium environment and synchronous Python batch share Horizon's controlled tick. [Pinned Python setup, interface and verification](docs/PYTHON_RL.md).

The opt-in PPO runner trains and evaluates a single-threaded policy with reproducible seeds, checkpoints, and frozen course splits. [First experiment and reproduction commands](docs/M6A2_PPO.md).

The authored six-jump course has a detached overnight PPO workflow with
fixed-seed evaluations, Horizon replays, and a standalone HTML report.
[Launch and verification](docs/SIX_JUMP_OVERNIGHT.md).

The opt-in managed experiment launcher accepts a versioned, SHA-256-bound
configuration composed from YAML.
[Configuration schema and workflow](docs/research/VERSIONED_RL_CONFIG.md).

## Native Windows

For the migrated Windows installation, see [Windows setup and use](docs/WINDOWS.md).
Run `C:\Users\benyo\Documents\MinecraftAI\launch-minecraft.ps1` to launch the
already-built client. The Windows workflow does not require WSL.

