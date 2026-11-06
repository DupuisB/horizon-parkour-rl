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
