# Course format v1

A course is a UTF-8 JSON object containing all of its placed blocks. A generated course can use this same format by saving its geometry, spawn and goal. The document carries everything needed to reconstruct that geometry without a generator or its seed.

| Field | Representation and rules |
| --- | --- |
| `format_version` | Unsigned 32-bit integer. The reader accepts version `1` and reports other unsigned versions before applying the v1 schema. |
| `id` | Author-assigned string matching `[a-z0-9][a-z0-9_-]*`. Keep it stable across saves. Uniqueness across files belongs to the author or consumer. |
| `blocks` | Nonempty array of objects with `position` and `id`. Each position may occur once. Block IDs are strings and v1 accepts `minecraft:stone` and `minecraft:cobblestone`. |
| `spawn` | Object containing the feet center as `position: [x, y, z]` plus `yaw` and `pitch` in degrees. All components are finite double-precision numbers. |
| `goal` | Object containing `min` and `max` block positions. These are the inclusive corners of the target rectangle on one Y layer. |

All fields shown are required. Unknown or duplicate object fields fail parsing. The two accepted block IDs represent their default full-cube states. State properties, state suffixes, numeric registry IDs, partial blocks, block entities, and fluids are outside v1. Every unlisted cell is empty.

## Coordinates and placement

The axes follow Minecraft Java conventions. Positive X is east, positive Y is up, and positive Z is south. Each block position is an object with signed 32-bit integer fields `x`, `y` and `z`. It marks the minimum corner of a unit cube. On each axis a block at coordinate `n` occupies the cell from `n` inclusive to `n + 1` exclusive for grid membership. Flooring each component maps a point to its cell, including at negative coordinates. For example, a block at `(-1, 63, 0)` has its top face at Y = 64 and horizontal center at X = -0.5, Z = 0.5.

V1 uses a fixed Overworld-style placement range. X and Z are in `[-30_000_000, 30_000_000)`, and block Y is in `[-64, 320)`. Goal corners use the same bounds. Spawn feet use the same horizontal range and Y in `[-64, 320]` so they can start on the top face of a block at Y = 319.

## Spawn and landing area

The spawn position is the center of the player's feet in world coordinates, with no eye-height or block-center offset. The cell containing that point, found by flooring each coordinate, must be empty. A spawn on a block's top face lies in the cell above it. Airborne starts are allowed. The format checks that single point. A future environment must check the full player hitbox and apply the spawn to its reset state. Yaw is in `[-180, 180)` degrees. Zero faces +Z and +90 faces -X. Pitch is in `[-90, 90]` degrees. Zero is level and positive values look down.

The goal corners must have the same Y and be ordered along X and Z. Every cell in the rectangle must contain a placed block, and the cell immediately above each target block must be empty. The landing region is at `min.y + 1` with X in `[min.x, max.x + 1)` and Z in `[min.z, max.z + 1)`. The minimum edges are included and the maximum edges are excluded, following grid membership. A one-block goal uses identical corners. The format validates this surface geometry. Player clearance, grounded contact, success tolerances and jump reachability belong to later environment and physics checks.

## Reading and writing

Use `Course::load` and `Course::save` for files, `Course::from_json` and `Course::to_json` for strings, and `Course::validate` for courses built or edited in Rust. These APIs reject malformed data and return typed validation, JSON or I/O errors. The raw Serde traits provide field encoding and decoding, so use the course APIs to enforce semantic validation at I/O boundaries.

The validated reader orders blocks lexicographically by `(x, y, z)`. The writer sorts a copy of the blocks, emits fields in schema order as shown above, and uses two-space indentation with a final newline. Input whitespace, object field order and block order can vary. Load and save preserve numeric values at the stored double precision. Repeated round trips of the same values produce the same bytes with the locked writer. `save` validates before writing a temporary file beside the destination and replaces the destination after writing succeeds.

## Fixtures

- A single flat platform with a goal stripe. [flat-platform.json](../fixtures/courses/flat-platform.json)
- Two level platforms separated along Z. [two-platform-gap.json](../fixtures/courses/two-platform-gap.json)
- Two pads offset on both horizontal axes, with a negative-X start. [diagonal-jump.json](../fixtures/courses/diagonal-jump.json)
- Four separated platforms with a change of elevation. [platform-sequence.json](../fixtures/courses/platform-sequence.json)

These fixtures describe geometry. Their jumps have yet to be evaluated with physics.

## Horizon boundary

A future loader will consume a validated course, resolve the namespaced block IDs to the pinned Horizon registry's default states, and place the blocks into an empty world using its world and chunk APIs. That loader owns resource availability, registry resolution, supported world bounds and collision checks for the initialized player. The future environment can use the same data to reset the player and evaluate the goal surface. Generation, visualization and replay can share the portable definition.
