# Headless integration regressions

Run from the repository root on native Windows after installing the locked PPO
dependencies and native extension. Set `PYTHONPATH` to `<repo>/python`,
`HORIZON_RESOURCES` to the prepared 26.3 bundle, and `TEMP`/`TMP` to an isolated
writable directory. Use the MSVC environment from `scripts/windows-common.ps1`.
Neither regression launches a game, opens a window, or controls desktop input.

```powershell
& .venv/Scripts/python.exe tests/integration/wave1_worker.py .local/wave2/new-worker-run
$env:CARGO_TARGET_DIR = "$PWD/.local/wave2/reader-target"
cargo build --locked --manifest-path tests/integration/replay-reader/Cargo.toml
& .venv/Scripts/python.exe tests/integration/replay_contract.py .local/wave2/reader-target/debug/wave1-replay-contract.exe
```

The worker destination must not exist. The fixture uses the real controller,
launch, locks, worker, native simulation and PPO. It adds only process diagnostics,
bounded observation gates, and an error-1175 injection at optional live-head
replacement. The controller exits before optimization. Assertions cover the OS
process image, authenticated ready identity, absence of a console, duplicate
rejection, two optimized rollouts, replay retirement and preserved heads, correct
save-scoped stop, released locks, complete journals and checkpoint integrity.
The fresh worker has a 60-second/6,144-tick budget and 20-second observation
gates. The driver retains a process handle for bounded cleanup. It exercises
the CLI trust gate and resumes for one more rollout, comparing the parent final
policy and Adam state exactly to the child initial checkpoint. It checks
reconciliation, reports and the generated archive index for both runs.
Artifacts and `result.json` remain in the disposable destination.

The replay fixture uses both production Python publishers. It exercises 32
legacy v5 records with identical completed retries and 2,000 managed attempts
with a reserve drop, rolling retention and pinned Best. The Rust probe compiles
the production course, guarded-file, replay, geometry and live-reader modules.
It verifies world-scoped Best, Latest and Swarm discovery, cursor reset on save
switch, intentional gaps, missing or corrupt intermediate recovery, and strict
block geometry. Native queue, display, frame and geometry-work budgets are
covered by the staged client's `m8` tests. The probe also accepts
`archived COURSE TRACE` for the frozen v4 witness and
`experimental COURSE TRACE` for a standalone v6 runner output.

The probe imports an existing manual range-pattern lint from the replay loader,
and large-enum and argument-count lints from save discovery. The harness
verification uses these command-line allowances.

```powershell
cargo clippy --locked --manifest-path tests/integration/replay-reader/Cargo.toml -- -D warnings -A clippy::manual_range_patterns -A clippy::large_enum_variant -A clippy::too_many_arguments
```

Graphical and physical-input acceptance are **NOT RUN** by these tests.
