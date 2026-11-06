# M5a course generation

Generate a course with a family preset and an explicit unsigned 64-bit decimal seed.

```sh
cargo run --locked --bin generate-course -- --seed 12345 --family diagonal --output course.json
```

The CLI writes a complete course with `Course::save`, and `Course::load` reads it directly. Generation and export require no Horizon resources. To customize the geometry, start with `GeneratorConfig::new(CourseFamily)`, set the desired fields, and call `generate_course(seed, &config)`. [Course format and loader](COURSE_FORMAT.md).

## Families

| Family | Geometry | Default platform count | Default lateral magnitude |
| --- | --- | ---: | --- |
| `straight` | Two aligned platform origins with a gap along +Z | 2 | 0 |
| `diagonal` | Two platform origins separated along +Z and shifted along X | 2 | 1–2 |
| `sequence` | A short chain of platforms with a gap and optional sideways shift at each transition | 4 | 0–2 |

The first platform starts at block `(0, 63, 0)`. Every platform is a one-layer rectangle at block Y = 63. The spawn is centered over the first block at feet position `[0.5, 64.0, 0.5]`, facing +Z with level pitch. A diagonal route can require steering from that orientation. The final platform is cobblestone and serves as the entire goal region. Earlier platforms are stone.

## Configuration

Ranges are inclusive integer bounds. Use equal endpoints for a fixed value.

| Field | Supported values | Meaning |
| --- | --- | --- |
| `gap` | 1–6, default 1–3 | Number of empty Z rows between platforms, sampled per transition |
| `lateral` | Straight 0, diagonal 1–4, sequence 0–4 | X displacement magnitude between successive minimum corners, sampled per transition with a seeded sign |
| `width` | 1–8, default 2–4 | Size along X, sampled per platform |
| `depth` | 1–8, default 2–4 | Size along Z, sampled per platform |
| `platform_count` | Straight and diagonal 2, sequence 3–6 | Exact count including spawn and goal |
| `max_blocks` | 1–384, default 64 | Budget for the worst case, `platform_count × width.max × depth.max` |

The generator rejects a budget below the worst-case requirement before sampling or allocating the block list. This makes configuration validity independent of the seed. Elevation is fixed. The CLI exposes the family presets, and the Rust API exposes the parameters.

## Determinism and validation

The generator uses a local SplitMix64 stream with fixed integer sampling and sorts blocks in the same coordinate order as the v1 writer. The same seed and configuration reproduce the same course and JSON bytes with the same generator revision and locked writer, including across process runs. Reproducibility across software versions is unguaranteed. Archive the JSON for replay. It contains the geometry, spawn, and goal explicitly. The course ID includes the family, hexadecimal seed, and geometry parameters. The budget only gates validity, so changing it within the valid range leaves the generated course unchanged.

Every generated course passes v1 validation, which checks the version and identifier, supported blocks and coordinates, uniqueness, finite spawn position and angles, and a fully supported, unobstructed goal rectangle on a single layer. The goal corners are bounded integers. Each positive gap separates adjacent platforms' Z ranges. Generation also checks the block count, the coordinate envelope derived from the configured maxima, the fixed Y layer, and the spawn support block. With the centered feet above the only block layer, the player's standing hitbox has clear space. The Horizon adapter checks the native hitbox when loading the course. Invalid inputs or outputs return errors.

## Reachability

Structural validation describes the geometry and clearances. The physics smoke tests exercise selected generated routes on pinned Horizon resources. M5b must establish which parameter combinations admit reproducible start-to-goal trajectories, including diagonal steering, takeoff timing, and successive landings. That work needs an explicit success criterion and a way to report or exclude configurations where the reachability check fails.

## Verification

The implementation at `be354c4985198ef8ed8d4606c0661cd3f00e1d19` passed the checks below on x86-64 Linux/WSL2 with Rust 1.99.1, the Zig 0.14.1 C compiler wrapper, and the prepared Minecraft Java 26.3 bundle. [Resource provenance](HORIZON_INTEGRATION.md#resources-and-commands).

```bash
export HORIZON_RESOURCES=/mnt/c/Users/benyo/AppData/Roaming/horizon-launcher/versions/v0.2.50/.local/horizon-client/26.3
unset DISPLAY WAYLAND_DISPLAY
./scripts/setup.sh
./scripts/verify.sh
./scripts/verify.sh --horizon
cargo test --locked --test generator -- --nocapture
cargo test --locked --features horizon --test parkour_environment generated:: -- --nocapture
out=$(mktemp -d)
cargo run --locked --bin generate-course -- --seed 12345 --family diagonal --output "$out/course.json"
cargo run --locked --bin generate-course -- --seed 12345 --family diagonal --output "$out/repeat.json"
cmp "$out/course.json" "$out/repeat.json"
sha256sum "$out/course.json"
(cd "$HORIZON_RESOURCES" && sha256sum -c /home/ben/experiments/horizon-rl-baseline/resource-hashes.txt)
taskset -c 0 ./scripts/benchmark.sh 1 1
git -C ../horizon rev-parse HEAD
git -C ../horizon status --short
git diff --check
```

Setup passed the C compile and link probe. Plain verification passed 24 correctness tests. Horizon verification passed 48 correctness tests and skipped three opt-in release benchmarks. Both modes passed the tooling failure-path checks. All six resource hashes matched, the reference executable passed its 64-tick movement and replay smoke checks, and the reference Horizon checkout was clean at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. The M4b benchmark matrix and standalone vanilla parity checks were outside the M5a run.

The six focused generator tests passed. The structural sweep used seeds 0 through 999 with each default family configuration, yielding 3,000 valid courses and the distinct block-coordinate layouts below. The tests reconstruct rectangles from occupied rows and check their dimensions, materials, count, gap and lateral ranges, spawn support, and goal. Other cases cover the two-block minimum, the 384-block maximum, rejected configurations, and JSON round trips. Two independent CLI processes per family produced matching bytes and files readable with `Course::load`. The standalone diagonal CLI comparison passed with SHA-256 `5b041f62b44646ef1e44ce50820c80186056ee6740c858e12011fafebaa023a4`.

| Default family | Seeds | Distinct block-coordinate layouts |
| --- | ---: | ---: |
| Straight | 1,000 | 241 |
| Diagonal | 1,000 | 633 |
| Sequence | 1,000 | 1,000 |

All three focused Horizon tests passed. They loaded generated courses through the v1 JSON reader and the environment adapter, using 2 × 2 platforms and two empty Z rows at each gap.

| Family and seed | Controlled-tick result |
| --- | --- |
| Straight, 12345 | Goal landing on tick 20 and exact trace replay after reset. The script without a jump fell below Y = 60 on tick 21. |
| Diagonal, 78 | With X displacement +1, the steered jump landed on the goal block `(1, 63, 5)` on tick 20. |
| Sequence, 19 | On a four-platform course with zero lateral displacement, the first jump landed on the intermediate block `(0, 63, 5)` on tick 20. |

During development, the focused Horizon command first failed to compile with E0583 because the integration test module path was implicit. After the path was corrected, it exited 101 on a sequence assertion that expected support at Z = 4. The native tick reported Z = 5, also on the intended platform. The test now checks both valid support rows. The final suite passed. Physics evidence covers those three courses and the prepared bundle. It establishes two goal landings and one intermediate landing, with broader reachability still open.
