# M5b1 single-jump reachability

`parkour-reachability` is a feature-gated Rust CLI for testing straight and diagonal jumps. It loads a version 1 course with `Course::load` or generates a course with an M5a preset. Each attempt restores the initial player and world RNG through `ParkourEnvironment::reset` and sends normal held keys and absolute yaw through `ParkourEnvironment::step`. The environment drives the pinned Horizon controlled tick and decides the outcome. [Action, reset and landing rules](ENVIRONMENT.md).

## Search and classification

The controller waits two ticks for ground contact, walks and sprints forward during a run-up, presses jump for one tick, then keeps moving forward or releases movement starting four ticks after the press tick. It sets an approach heading at the start of movement and a jump heading at takeoff. The candidate list combines the following settings.

| Setting | Values |
| --- | --- |
| Run-up | 1–16 movement ticks before pressing jump |
| Walking before sprint | 0 ticks, 3 ticks when the run-up permits, or the entire run-up |
| Jump heading | Aim from spawn toward the nearest goal block-center X at the goal's center Z, that heading ±10°, aim at the goal center, or use spawn yaw |
| Approach heading | Same as the jump heading or +Z |
| Air input | Keep forward and sprint held, or release both after the first four ticks of the jump phase |

The first candidate uses six run-up ticks with three walking ticks, the nearest goal heading for both phases, and sustained forward input. The remainder of the grid is shuffled without replacement using the generator's existing SplitMix64 stream and the explicit search seed. Candidate order is independent of the attempt budget. The CLI uses world seed 42, a limit of 40 controlled ticks per attempt, and a fall threshold four blocks below the lower of the spawn feet and goal top. The Rust API accepts explicit episode limits and world seeds.

- **Witnessed reachable** means Horizon reported a genuine landing in the target region, then reproduced the initial observation and every recorded tick in a fresh environment. Success requires airborne approach, grounded collision below, actual overlapping target support, and a feet center inside the goal at the required height. Merely crossing above the region or settling at a grounded spawn does not qualify.
- **Unresolved** means the attempt budget or the finite candidate list was exhausted. A fall or timeout ends an attempt and counts against the budget. Native tick errors and replay mismatches abort the run with an error.
- **Proven unreachable** requires a sound proof or verified physical bound. This harness produces the first two classifications.

Search covers one short run-up and a single jump press with forward-only movement, two yaw setpoints, and optional coasting. Its fixed timings and headings can miss routes that need repositioning, strafing, held jump, midair turns, or successive jumps. Attempt count measures this controller and search order. The evidence applies to the tested Horizon build and prepared resources. [Horizon and vanilla parity scope](PHYSICS_VALIDATION.md).

## Evidence and replay

A successful search writes a version 1 JSON witness. It contains the complete M1 course, pinned Horizon revision, Minecraft version, search budget and seed, world RNG seed, episode limits, and the winning attempt number. The course spawn includes the initial position and both angles. The reset observation records tick zero, and Horizon reconstructs the private player state from the pinned initializer and resource bundle. Each frame pairs the exact action with its post-tick observation, status and reward. Observations include the feet position, velocity, yaw, ground and sprint flags, support and goal offset. The final frame carries the landing outcome and the total tick count.

Replay reads the stored actions directly, reconstructs the environment, and compares the reset observation and every step result exactly as Rust values. A valid trace ends on the successful landing tick. The CLI shares loaded resources across a list of witnesses and verifies each one sequentially. Use the same prepared 26.3 bundle and locked build for reproduction. The verification run checked the baseline's six resource hashes separately from the witness files. [Resource setup](HORIZON_INTEGRATION.md#resources-and-commands).

`search` and `generate` save a witness only for a successful result. Use a fresh output filename in an existing directory. `sample` creates a new directory and writes one witness per success and a `summary.json` upon completion. The summary lists each tested course seed, empty Z rows, signed X displacement between platform origins, attempts, classification and optional witness filename. With the default presets, each course seed in the summary reproduces its course. A directory without a summary can contain partial output from an interrupted or failed sample.

## Evaluation

The sample took the first 100 distinct block-coordinate layouts per default preset, considering course seeds in ascending order from 0 and allowing up to 1,000 seeds. It examined 145 straight and 114 diagonal seeds before reaching the two quotas. Each layout had a budget of 128 attempts and search seed `20261106`. The two M1 fixtures were exercised first. Each jumped on tick 9 and landed on tick 20 on the first attempt. The straight fixture landed on support `(0, 63, 5)`, and the diagonal fixture landed on `(1, 63, 4)`.

| Family | Unique layouts | Witnessed | Unresolved | Total attempts | Attempts per success (mean / median / p95 / max) | Wall time |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Straight | 100 | 100 | 0 | 254 | 2.54 / 1 / 13 / 13 | 1.123 s |
| Diagonal | 100 | 100 | 0 | 707 | 7.07 / 1 / 21 / 73 | 1.040 s |

The p95 is the 95th sorted attempt count in each 100-layout sample. Wall time includes resource loading, generation, search, fresh replay, and writing the evidence. The separate replay of the saved files and repeated sample runs are outside the reported times.

| Family | Gap (empty rows) | X shift magnitude | Witnessed / tested | Within 16 attempts | Mean attempts | Max attempts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Straight | 1 | 0 | 29 / 29 | 29 | 2.03 | 7 |
| Straight | 2 | 0 | 43 / 43 | 43 | 1.67 | 4 |
| Straight | 3 | 0 | 28 / 28 | 28 | 4.39 | 13 |
| Diagonal | 1 | 1 | 13 / 13 | 13 | 1.92 | 7 |
| Diagonal | 1 | 2 | 14 / 14 | 14 | 1.43 | 5 |
| Diagonal | 2 | 1 | 17 / 17 | 17 | 1.24 | 2 |
| Diagonal | 2 | 2 | 24 / 24 | 19 | 5.79 | 17 |
| Diagonal | 3 | 1 | 15 / 15 | 15 | 3.60 | 13 |
| Diagonal | 3 | 2 | 17 / 17 | 8 | 26.35 | 73 |

The fixed first candidate solved 66 straight and 51 diagonal cases. The 16-attempt column uses the prefix of the same search order. All 14 diagonal layouts whose first 16 attempts missed had a two-block shift and a gap of at least two rows. Within the three-row, two-block-shift group, the 11 positive shifts averaged 34.36 attempts and the six negative shifts averaged 11.67. The fixed spawn is near the low-X edge of the start platform. A positive shift increases the minimum target X, while some negative shifts still align with the spawn column. This is a plausible contributor to the observed asymmetry. Diagonal seed 34 was unresolved with budget 16 and produced a witness on attempt 73 with budget 128.

These samples establish reachability for the recorded layouts. The remaining default layouts, wider configured gap and lateral ranges, narrow platforms, and course sequences are outside this evaluation. Questions for M5b2 include which of those layouts admit witnesses, whether different approach or air inputs improve low-budget coverage, and how landing position and velocity affect the next jump in a sequence.

## Verification commands

The checks used x86-64 Linux/WSL2 on an Intel Core Ultra 7 255H, Rust 1.99.1 and the Zig 0.14.1 C compiler wrapper. The release runs were pinned to logical CPU 0. The reference Horizon checkout was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`, and all six baseline hashes matched. Run the commands from the project root with a fresh output location.

```bash
set -euo pipefail
export HORIZON_RESOURCES=/mnt/c/Users/benyo/AppData/Roaming/horizon-launcher/versions/v0.2.50/.local/horizon-client/26.3
unset DISPLAY WAYLAND_DISPLAY
./scripts/setup.sh
./scripts/verify.sh
./scripts/verify.sh --horizon
cargo test --locked --features horizon --lib --test parkour_environment reachability -- --nocapture
cargo build --release --locked --features horizon --bin parkour-reachability
(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
git -C ../horizon rev-parse HEAD
git -C ../horizon status --short

out=artifacts/m5b1
bin=target/release/parkour-reachability
mkdir -p "$out"
for fixture in two-platform-gap diagonal-jump; do
  taskset -c 0 "$bin" search "fixtures/courses/$fixture.json" 128 20261106 "$out/$fixture.json"
done
taskset -c 0 "$bin" generate diagonal 34 16 20261106 "$out/unresolved.json"
test ! -e "$out/unresolved.json"
taskset -c 0 "$bin" generate diagonal 34 128 20261106 "$out/generated-diagonal-34.json"
for family in straight diagonal; do
  time taskset -c 0 "$bin" sample "$family" 100 1000 128 20261106 "$out/$family"
  taskset -c 0 "$bin" sample "$family" 100 1000 128 20261106 "$out/$family-repeat"
  diff -qr "$out/$family" "$out/$family-repeat"
done
taskset -c 0 "$bin" replay "$out"/{two-platform-gap,diagonal-jump,generated-diagonal-34}.json \
  "$out"/{straight,diagonal}/witness-*.json | tee "$out/replay.log" >/dev/null
wc -l "$out/replay.log"
sha256sum "$out"/{straight,diagonal}/summary.json
git diff --check
```

Setup and plain verification passed, including 24 correctness tests. Horizon verification passed 53 correctness tests and skipped the three existing opt-in throughput benchmarks. The focused run passed five reachability tests. They cover known fixtures, JSON round trips, exact replay and direct environment parity, a later seeded success after prior misses, fall and timeout handling, and rejection of incomplete, falsely labeled, or post-terminal traces. Both verification modes passed the tooling failure-path checks. The release build succeeded with a linker warning that it ignored a deprecated optimization setting. Standalone vanilla parity checks were outside this run.

Both repeated samples produced byte-identical summaries and witnesses. A separate CLI process replayed all 203 saved files from the primary runs, including the two M1 witnesses and the standalone generated diagonal example. The files are kept under the ignored `artifacts/m5b1/` directory. The straight summary SHA-256 was `2243fee5b21fbbf420071440abd881737e933acf7b4ceb2c720b0058c727793e` and the diagonal summary SHA-256 was `e95e7a5695f6a6089472338185bba0aaec461c399d4e2e065085cb67c2f4260a`.
