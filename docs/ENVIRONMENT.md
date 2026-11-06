# Headless parkour environment

Enable the Cargo feature `horizon` and load a prepared Minecraft Java 26.3 resource bundle. Reuse the loaded tables when constructing an environment for another course. Horizon's asset loader retains the registry for the lifetime of the process. See the [resource setup](HORIZON_INTEGRATION.md).

```rust
use horizon_parkour_rl::{
    course::Course,
    environment::{EpisodeConfig, HorizonResources, ParkourEnvironment, PlayerAction},
};

let root = std::env::var("HORIZON_RESOURCES")?;
let resources = HorizonResources::load(root)?;
let course = Course::load("fixtures/courses/two-platform-gap.json")?;
let mut environment = ParkourEnvironment::new(&course, &resources, EpisodeConfig::default())?;
let start = environment.reset();
let first_tick = environment.step(PlayerAction::default())?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

## World and reset

The adapter validates the M1 course, resolves the default air, stone and cobblestone states, and writes each block at its exact integer position in a Horizon Overworld chunk. Unlisted cells and absent chunks are air. Horizon checks the standing player's full hitbox at spawn. It supplies the initial motion state, including zero velocity and unset ground and support flags. The first controlled ticks establish ground contact. The player starts at the M1 feet position with the M1 yaw and pitch converted to Horizon's angle precision.

Reset clones the initial `PlayerMotion`, including its attribute allocator and modifiers, health and movement clocks, jump and sprint history, collision flags, and support state. It also restores Horizon's world RNG snapshot, seeded with 42, and clears the episode tick and outcome. The resident world contains static blocks and no entities. The controlled tick reads geometry and world rules and can consume RNG. The host does not run a separate world update, so scene time, chunk membership and block state stay fixed across episodes. Replays have been verified on the same build and resource bundle.

## Action and observation

Each successful call to `step` executes one `MotionWorld::controlled_simulation_tick`. The action supplies the keyboard's forward, backward, left, right, jump, sprint and sneak flags for that tick. Horizon handles movement, opposite directions, sprint decisions and key history. The optional absolute yaw is applied before movement and retained until changed. It must be finite and in `[-180, 180)` degrees. Zero faces +Z and +90 faces −X. Yaw validation errors leave the episode unchanged.

Observations expose post-tick feet position, stored velocity, yaw, grounded and sprint flags, the selected supporting block, episode tick and a vector from the feet to the center of the goal top face. Position and goal offset are in blocks and velocity is in blocks per tick. All vectors use world order [X, Y, Z], with +X east, +Y up and +Z south. The reset observation is the pre-tick state at tick zero.

## Outcome and reward

| Status | Condition | Reward |
| --- | --- | ---: |
| Success | Horizon resolves a landing on the goal surface as defined below. | +1 |
| Failure | The player falls strictly below the configured Y threshold, dies or has non-finite position or velocity. | −1 |
| Truncated | The episode reaches the configured tick limit without success or failure. | 0 |
| Running | The episode continues. | 0 |

Defaults are 200 ticks and a fall threshold of Y = −64. The tick limit must be in `1..=i32::MAX` and the fall threshold must be finite. Success and failure are terminated outcomes. Reset is required after any finished episode. A native tick error returns a diagnostic and also requires reset, since the tick may have partially updated Horizon state.

For success, the player must start the tick airborne, with feet above the goal top face or with accumulated fall distance. After the tick, Horizon must report grounded contact and a collision below. The feet must be within `1e-6` blocks of the goal top face and their horizontal center must lie in the M1 half-open goal rectangle. Horizon's selected support block must be in the goal rectangle on its declared Y layer, and the current foot box must overlap that block horizontally by a positive amount on both axes. The overlap check accounts for Horizon's support fallback to the previous footprint. Spawn settling on the goal and walking onto it leave the episode running.

## Scripted validation

The original [two-platform gap](../fixtures/courses/two-platform-gap.json) has empty block rows Z = 2 and Z = 3. The successful route uses two idle ticks, three forward ticks, then forward and sprint with jump held only on episode tick 9. It lands at episode tick 20 at `(0.5, 64.0, 5.257019876854261)`, supported by cobblestone at `(0, 63, 5)`. Omitting jump crosses the start edge and falls below Y = 60 on tick 21. Both routes replay from reset with identical observations and outcomes.

```sh
./scripts/setup.sh
./scripts/verify.sh
./scripts/verify.sh --horizon
cargo test --locked --features horizon --test parkour_environment -- --nocapture
```

The feature-gated checks also compare each step against the direct native tick, read back each fixture's registry states, and exercise truncation, invalid courses and spawn hitboxes, missing resources, yaw, strafing and sneak.
