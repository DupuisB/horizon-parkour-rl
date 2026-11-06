# Milestones

M0 and M1 are accepted. M2a verification was approved to proceed to M2b, subject to the final acceptance record below. M2b and M3–M7 are pending.

## M0 — Reproducible project foundation
The user accepted M0 on 2026-11-06 at `2571c1bddd60ef87d708d77c4eca53d6a0a2da1f`. That commit established the independent workspace, project documents, setup and verification scripts, and the benchmark wrapper.

The original M0 report recorded passing `./scripts/setup.sh` and `./scripts/verify.sh` with Rust 1.99.1. Verification covered Cargo metadata, formatting, compilation, Clippy, and the benchmark wrapper's failure paths. Cargo ran zero Rust tests at M0. The report also recorded a successful `./scripts/benchmark.sh 1 1` smoke run using the existing executable and prepared resources, with a 64-tick episode and passing movement and replay checks. The Horizon checkout was reported clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. See [baseline evidence](BASELINE.md) for provenance and measured workloads.

Horizon dependency integration remains open. The M0 lockfile does not pin Horizon, and dependency resolution, workspace patches and game-resource provisioning still need validation for this project. The existing benchmark executable's build provenance was not independently verified.

## M1 — Course representation
M1 was accepted on 2026-11-06 after the requested final checks passed at `2319d9bc17019e02b3d37fb2ce14f45d6c9bf4aa`, following the user's provisional acceptance of `1539d1e18256307e5a7136797b0a854b3225640b`. M1 implements a deterministic course representation, the [versioned JSON schema](COURSE_FORMAT.md), and four hand-authored fixtures.

`./scripts/setup.sh`, `cargo test --locked --test course --test course_fixtures`, and `./scripts/verify.sh` passed with Rust 1.99.1 and the Zig 0.14.1 C compiler wrapper. Setup compiled and linked a C probe. The verification script also checked that setup failed with an actionable diagnostic when `CC` pointed to a missing executable. All 14 course tests and four fixture tests passed, including cases for invalid coordinates, duplicate block positions, unsupported states and properties, and non-finite spawn positions and angles. The format defines block and spawn coordinates and the half-open horizontal bounds of a landing region. Physics reachability belongs to later milestones.

## M2 — Single-agent environment
Objective: one player and course via Horizon controlled tick. Depends on M1 and pinned dependency integration. Deliverables: explicit reset/step, action and observation interfaces, resource setup. Non-goals: physics rewrite, batching or training. Acceptance: controlled trajectory advances and complete reset repeats it. Verification: headless integration and reset tests. Evidence: resource provenance, commands and state traces.

### M2a — Pinned headless tick integration

On 2026-11-06, the user approved proceeding to M2b from M2a at `0090255db11d3506516336138a91ab634f6f8d9e`, subject to recording the M2a evidence. That revision passed `./scripts/setup.sh`, `./scripts/verify.sh`, `./scripts/verify.sh --horizon` and `cargo test --locked --features horizon --test horizon_movement -- --nocapture` on Linux/WSL with Rust 1.99.1, the Zig 0.14.1 C compiler wrapper, and the prepared Minecraft Java 26.3 launcher bundle. At the start of M2b, setup and the focused headless test passed again, and `sha256sum -c` matched all six hashes recorded by the baseline.

The focused test matched the baseline's zero-based tick-63 position exactly at `(0.5, 64.49520087700593, 19.449894318810372)`. The four jumps landed at ticks 23, 37, 51 and 65. The M2a report recorded explicit failures with the resource variable unset and with the movement table omitted. The evidence covers one static platform and the existing resource bundle. Fresh resource preparation, other host platforms, course loading and episode reset were outside the M2a verification. The Horizon reference was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. See the [integration guide](HORIZON_INTEGRATION.md).

## M3 — Correctness and physics validation
Objective: validate tick and collision behavior. Depends on M2. Deliverables: deterministic replay and comparison cases against reference Horizon. Non-goals: exhaustive vanilla proof. Acceptance: agreed scenarios and tolerances pass, limitations recorded. Verification to implement: differential trajectory and collision tests. Evidence: inputs, per-tick comparison and reference commit.

## M4 — Independent environments
Objective: independently resettable environments stepped sequentially. Depends on M3. Deliverables: multi-environment lifecycle and isolation checks. Non-goals: parallel optimization. Acceptance: reset or actions in one environment do not change another's trajectory. Verification to implement: interleaving and RNG isolation tests. Evidence: reproducible traces and test output.

## M5 — Procedural parkour generation
Objective: generate reproducible courses. Depends on M1 and M3. Deliverables: seed and difficulty controls, validity checks. Non-goals: optimal course difficulty or training curriculum. Acceptance: same seed/config yields same valid course; failure cases are explicit. Verification to implement: seeded fixtures and validation tests. Evidence: seeds, configurations and results.

## M6 — Reinforcement learning integration
Objective: connect the environment to an initial training experiment. Depends on M4 and M5. Deliverables: Python interface, observations, actions and rewards. Non-goals: choosing an extensive training architecture in advance. Acceptance: a reproducible small experiment runs with documented interfaces. Verification to implement: binding contract and experiment smoke tests. Evidence: commands, configuration and outputs.

## M7 — Horizon visualization and replay
Objective: reconstruct and inspect courses and trajectories. Depends on M2 and M3; use generated courses when M5 is available. Deliverables: replay representation and Horizon visualization path. Non-goals: full featured editor. Acceptance: a recorded trajectory can be reconstructed and compared to its source trace. Verification to implement: replay round-trip and visual integration checks. Evidence: recording, reconstruction steps and comparison.
