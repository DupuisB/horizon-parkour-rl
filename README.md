# Horizon Parkour RL

A separate research project for a headless Minecraft parkour environment using Horizon's controlled player tick. The Rust crate implements a portable static course format. [Course format and examples](docs/COURSE_FORMAT.md)

Read [AGENTS.md](AGENTS.md), the [specification](docs/SPEC.md), [architecture](docs/ARCHITECTURE.md), [milestones](docs/MILESTONES.md), [decisions](docs/DECISIONS.md), and [measured baseline](docs/BASELINE.md).

Install rustup and Rust 1.99.1 with rustfmt, Clippy, and a native C compiler and linker. Setup checks that `cc` (or the compiler executable named by `CC`) can compile and link a C program. Then run:

```sh
./scripts/setup.sh
./scripts/verify.sh
```

Course verification runs without Horizon or game resources. Set `HORIZON_DIR` to inspect another checkout. `./scripts/benchmark.sh` runs the existing baseline with its executable and `HORIZON_RESOURCES`. See the [baseline evidence](docs/BASELINE.md).
