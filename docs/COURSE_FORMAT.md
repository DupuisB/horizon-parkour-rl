# Course format v1

A course is a UTF-8 JSON object containing all of its placed blocks. A generated course can use this same format by saving its geometry, spawn and goal. The document carries everything needed to reconstruct that geometry without a generator or its seed.

| Field | Representation and rules |
| --- | --- |
| `format_version` | Unsigned 32-bit integer. The reader accepts version `1` and reports other unsigned versions before applying the v1 schema. |
| `id` | Author-assigned string matching `[a-z0-9][a-z0-9_-]*`. Keep it stable across saves. Uniqueness across files belongs to the author or consumer. |
| `blocks` | Nonempty array of objects with `position` and `id`. Each position may occur once. Block IDs are strings and v1 accepts `minecraft:stone` and `minecraft:cobblestone`. |
| `spawn` | Object containing the feet center as `position: [x, y, z]` plus `yaw` and `pitch` in degrees. All components are finite double-precision numbers. |
| `goal` | Object containing `min` and `max` block positions. These are the inclusive corners of the target rectangle on one Y layer. |
| `route` | Optional training metadata. Version `1` contains `version` and an ordered `targets` array of 1–64 distinct block positions. |

Unknown or duplicate object fields fail parsing. The two accepted block IDs represent their default full-cube states. State properties, state suffixes, numeric registry IDs, partial blocks, block entities, and fluids are outside v1. Every unlisted cell is empty. Each route target must be a placed block with two empty cells above it, separate from the spawn support and goal. The writer omits absent route metadata. [Ordered-route authoring and training](WINDOWS.md#staged-training-on-one-authored-course).

## Coordinates and placement

The axes follow Minecraft Java conventions. Positive X is east, positive Y is up, and positive Z is south. Each block position is an object with signed 32-bit integer fields `x`, `y` and `z`. It marks the minimum corner of a unit cube. On each axis a block at coordinate `n` occupies the cell from `n` inclusive to `n + 1` exclusive for grid membership. Flooring each component maps a point to its cell, including at negative coordinates. For example, a block at `(-1, 63, 0)` has its top face at Y = 64 and horizontal center at X = -0.5, Z = 0.5.

V1 uses a fixed Overworld-style placement range. X and Z are in `[-30_000_000, 30_000_000)`, and block Y is in `[-64, 320)`. Goal corners use the same bounds. Spawn feet use the same horizontal range and Y in `[-64, 320]` so they can start on the top face of a block at Y = 319.

## Spawn and landing area

The spawn position is the center of the player's feet in world coordinates, with no eye-height or block-center offset. The cell containing that point, found by flooring each coordinate, must be empty. A spawn on a block's top face lies in the cell above it. Airborne starts are allowed. The format checks that single point, and the Horizon environment checks the full player hitbox. Yaw is in `[-180, 180)` degrees. Zero faces +Z and +90 faces -X. Pitch is in `[-90, 90]` degrees. Zero is level and positive values look down.

The goal corners must have the same Y and be ordered along X and Z. Every cell in the rectangle must contain a placed block, and the cell immediately above each target block must be empty. The landing region is at `min.y + 1` with X in `[min.x, max.x + 1)` and Z in `[min.z, max.z + 1)`. The minimum edges are included and the maximum edges are excluded, following grid membership. A one-block goal uses identical corners. The format validates the surface geometry. The environment evaluates grounded contact and goal success during a physics tick. [Training profiles and rewards](RL_ENVIRONMENT.md#experiment-profiles-configs).

## Jump sizes for course design

The table assumes Minecraft Java movement on full stone blocks with open headroom, no effects, and enough flat run-up for a sprint setup hop. Edge landings count for the design table. A goal finish uses the landing area defined above.

Count the empty block rows between the takeoff and landing blocks along each horizontal axis. Write the larger gap first and omit the second gap when it is zero. The height suffix is the landing block's Y minus the takeoff block's Y. For example, a `3×2+1` jump from `(0, 63, 0)` ends at `(3, 64, 4)`.

| Horizontal gap | One block down (`−1`) | Level | One block up (`+1`) |
| --- | --- | --- | --- |
| `0` (adjacent) | Yes | Yes | Yes |
| `1` | Yes | Yes | Yes |
| `1×1` | Yes | Yes | Yes |
| `2` | Yes | Yes | Yes |
| `2×1` | Yes | Yes | Yes |
| `2×2` | Yes | Yes | Yes |
| `3` | Yes | Yes | Yes |
| `3×1` | Yes | Yes | Yes |
| `3×2` | Yes | Yes | Yes, tight |
| `3×3` | Yes | Yes | No |
| `4` | Yes | Yes | No |
| `4×1` | Yes | Yes | No |
| `4×2` | Yes | Yes | No |
| `4×3` | Yes | No | No |
| `4×4` | Excluded | No | No |
| `5` | Excluded | No | No |
| `5×1` | Excluded | No | No |
| `5×2` | No | No | No |
| `5×3` | No | No | No |
| `5×4`, `5×5` | No | No | No |
| `6` or longer, any sideways gap | No | No | No |

This project excludes the physically possible `5−1` and `5×1−1` because they are too difficult for its course designs. `4×4−1` remains unresolved and is also excluded.

## Reading and writing

Use `Course::load` and `Course::save` for files, `Course::from_json` and `Course::to_json` for strings, and `Course::validate` for courses built or edited in Rust. These APIs reject malformed data and return typed validation, JSON or I/O errors. The raw Serde traits provide field encoding and decoding, so use the course APIs to enforce semantic validation at I/O boundaries.

The validated reader orders blocks lexicographically by `(x, y, z)`. The writer sorts a copy of the blocks, emits fields in schema order as shown above, and uses two-space indentation with a final newline. Input whitespace, object field order and block order can vary. Load and save preserve numeric values at the stored double precision. Repeated round trips of the same values produce the same bytes with the locked writer. `save` validates before writing a temporary file beside the destination and replaces the destination after writing succeeds. Use
`Course::save_new` to publish with the same serialization and fail
if the destination already exists.

## Comparing course geometry

Use `research/run.py parkour_campaign_audit fingerprint COURSE [COURSE ...]` to compare labeled Course v1 geometry. The fingerprint includes block types, spawn pose, the finish rectangle, and ordered route targets. It canonicalizes integer translations and horizontal quarter-turns and reflections. Campaign split checks use the existing occupancy fingerprint to catch overlap even when a course has a different palette or spawn.

## Fixtures

- A single flat platform with a goal stripe. [flat-platform.json](../fixtures/courses/flat-platform.json)
- Two level platforms separated along Z. [two-platform-gap.json](../fixtures/courses/two-platform-gap.json)
- Two pads offset on both horizontal axes, with a negative-X start. [diagonal-jump.json](../fixtures/courses/diagonal-jump.json)
- Four separated platforms with a change of elevation. [platform-sequence.json](../fixtures/courses/platform-sequence.json)

The [Horizon movement integration test](../tests/horizon_movement.rs) verifies a scripted jump across the two-platform gap.

## Horizon boundary

The Horizon environment loader validates the course, resolves the namespaced block IDs to the pinned Horizon registry's default states and places the blocks using its world and chunk APIs. The environment uses the same spawn and goal fields for reset and landing checks. [Environment implementation](../src/environment.rs).
