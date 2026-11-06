# Horizon Parkour RL

A separate research project for a headless Minecraft parkour environment using Horizon's controlled player tick. M0 provides documentation and verification; it does not implement a simulator.

Read [AGENTS.md](AGENTS.md), the [specification](docs/SPEC.md), [architecture](docs/ARCHITECTURE.md), [milestones](docs/MILESTONES.md), [decisions](docs/DECISIONS.md), and [measured baseline](docs/BASELINE.md).

Install rustup and Rust 1.99.1 with rustfmt and Clippy, then run:

```sh
./scripts/setup.sh
./scripts/verify.sh
```

The sibling Horizon checkout and benchmark are optional for M0 verification. Set `HORIZON_DIR` to inspect another checkout. `./scripts/benchmark.sh` runs the existing baseline only when its executable and `HORIZON_RESOURCES` are supplied; see the baseline document. No game files are included or downloaded.
