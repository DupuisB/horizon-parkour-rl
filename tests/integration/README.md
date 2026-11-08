# Wave 1 headless integration regressions

Run from the repository root on native Windows after installing the locked PPO
dependencies and native extension. Set `PYTHONPATH` to `<repo>/python`,
`HORIZON_RESOURCES` to the prepared 26.3 bundle, and `TEMP`/`TMP` to an isolated
writable directory. Use the MSVC environment from `scripts/windows-common.ps1`.
Neither regression launches a game, opens a window, or controls desktop input.

```powershell
& .venv/Scripts/python.exe tests/integration/wave1_worker.py .local/wave1/new-worker-run
$env:CARGO_TARGET_DIR = "$PWD/.local/wave1/reader-target"
cargo build --locked --manifest-path tests/integration/replay-reader/Cargo.toml
& .venv/Scripts/python.exe tests/integration/replay_contract.py .local/wave1/reader-target/debug/wave1-replay-contract.exe
```

The worker destination must not exist. The fixture uses the real controller,
launch, locks, worker, native simulation and PPO. It adds only process diagnostics,
bounded observation gates, and an error-1175 injection at optional live-head
replacement. The controller exits before optimization. Assertions cover the OS
process image, authenticated ready identity, absence of a console, duplicate
rejection, two optimized rollouts, preserved heads, cooperative stop, released
locks, complete journals, checkpoint digest/ZIP/reload/optimizer state and exit 0.
The worker has a 60-second/6,144-tick configured budget; observation gates have
20-second deadlines. The driver retains a process handle for bounded cleanup.
Artifacts and `result.json` remain under the supplied disposable destination.

The replay fixture publishes 32 synthetic two-frame v5 records with the production
Python publisher, including identical completed retries. Its Rust probe compiles
the production course, guarded-file, replay, geometry and live-reader modules.
Only the managed-root accessor is supplied by the harness. It verifies Best,
Latest, fresh Swarm, bounded catch-up, missing/corrupt intermediate recovery,
cursor advancement and strict block geometry. The fixture makes no claim of
physical validity for its synthetic terminal poses. Native playback's queue,
display, frame and geometry-work budgets are tested separately by the staged
client's `m8` unit suite, including 10,000-attempt tests.

The probe's strict Clippy command encounters an existing manual-range-pattern
lint in imported `replay_files.rs:218`. To check the harness without changing
that production source, use:

```powershell
cargo clippy --locked --manifest-path tests/integration/replay-reader/Cargo.toml -- -D warnings -A clippy::manual_range_patterns
```

Graphical and physical-input acceptance are **NOT RUN** by these tests.
