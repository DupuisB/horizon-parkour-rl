# Horizon Parkour RL

A separate research project for a headless Minecraft parkour environment using Horizon's controlled player tick. The Rust crate implements a portable static course format. [Course format and examples](docs/COURSE_FORMAT.md)

Read [AGENTS.md](AGENTS.md), the [specification](docs/SPEC.md), [architecture](docs/ARCHITECTURE.md), [milestones](docs/MILESTONES.md), [decisions](docs/DECISIONS.md), and [measured baseline](docs/BASELINE.md).

Install rustup and Rust 1.99.1 with rustfmt, Clippy, and a native C compiler and linker. Setup checks that `cc` (or the compiler executable named by `CC`) can compile and link a C program. Then run:

```sh
./scripts/setup.sh
./scripts/verify.sh
```

Course verification needs no local Horizon checkout or game resources. Cargo may fetch pinned Horizon sources when resolving the lockfile. Set `HORIZON_DIR` to report the revision of another reference checkout.

For the headless movement test, set `HORIZON_RESOURCES` to a prepared Minecraft 26.3 resource directory and run `./scripts/verify.sh --horizon`. See the [integration guide](docs/HORIZON_INTEGRATION.md) for resource preparation and expected results. The separate `./scripts/benchmark.sh` command runs the existing benchmark executable. See the [baseline evidence](docs/BASELINE.md).
