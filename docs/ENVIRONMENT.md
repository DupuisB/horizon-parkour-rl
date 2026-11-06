# Headless parkour environment

Enable the Cargo feature `horizon` and load a prepared Minecraft Java 26.3 resource bundle. Reuse the loaded tables when constructing an environment for another course. Horizon's asset loader retains the registry for the lifetime of the process. See the [resource setup](HORIZON_INTEGRATION.md).

```rust
use horizon_parkour_rl::{
    course::Course,
    environment::{EpisodeConfig, HorizonResources, ParkourEnvironment, PlayerAction},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::env::var("HORIZON_RESOURCES")?;
    let resources = HorizonResources::load(root)?;
    let course = Course::load("fixtures/courses/two-platform-gap.json")?;
    let mut environment = ParkourEnvironment::new(&course, &resources, EpisodeConfig::default())?;
    println!("{:?}", environment.reset());
    println!("{:?}", environment.step(PlayerAction::default())?);
    Ok(())
}
```

## World and reset

The adapter validates the M1 course, resolves the default air, stone and cobblestone states, and writes each block at its exact integer position in a Horizon Overworld chunk. Unlisted cells and absent chunks are air. Horizon checks the standing player's full hitbox at spawn. It supplies the initial motion state, including zero velocity and unset ground and support flags. The first controlled ticks establish ground contact. The player starts at the M1 feet position with the M1 yaw and pitch converted to Horizon's angle precision.

Reset clones the initial `PlayerMotion`, including its attribute allocator and modifiers, health and movement clocks, jump and sprint history, collision flags, and support state. It also restores Horizon's world RNG snapshot and clears the episode tick and outcome. `ParkourEnvironment::new` seeds the RNG with 42. Use `ParkourEnvironment::with_seed` to choose the seed. The resident world contains static blocks and no entities. The controlled tick reads geometry and world rules and can consume RNG. The host does not run a separate world update, so scene time, chunk membership and block state stay fixed across episodes. Replays have been verified on the same build and resource bundle.

## Multiple environments

Supply one `EnvironmentSpec` per slot with its course (including spawn and goal), episode limits and world RNG seed. Load the prepared bundle once for the headless process and pass it to the set. Construction builds every slot at tick zero. IDs are zero-based indices in spec order. A failed construction returns the underlying environment error. An out-of-range ID returns `EnvironmentError::UnknownEnvironment(id)`. The following example reuses the loaded resources.

```rust
use horizon_parkour_rl::environment::{EnvironmentSpec, ParkourEnvironmentSet};

let gap = Course::load("fixtures/courses/two-platform-gap.json")?;
let flat = Course::load("fixtures/courses/flat-platform.json")?;
let mut set = ParkourEnvironmentSet::new(
    &resources,
    &[
        EnvironmentSpec { course: &gap, config: EpisodeConfig::default(), world_seed: 42 },
        EnvironmentSpec { course: &flat, config: EpisodeConfig::default(), world_seed: -9 },
    ],
)?;
let first = set.step(0, PlayerAction::default())?;
let flat_spawn = set.reset(1)?;
```

`step(id, action)` and `reset(id)` operate on one slot. A finished slot requires its own reset and the other slots remain available for individual stepping. Reset replays the current seed, initially assigned at construction. `reset_seeded(id, world_seed)` replaces the selected RNG snapshot and resets the slot. The [M4a report](INDEPENDENT_ENVIRONMENTS.md) covers isolation, the supported process configuration and the sequential benchmark.

### Synchronous batch stepping

`set.step_batch(&actions)` returns `Result<Vec<StepResult>, BatchError>`. Provide exactly one action per slot. Action and result indices are environment IDs in construction order. Each successful call executes one controlled tick per slot, sequentially in ascending ID order. An empty set accepts an empty batch.

The set checks the action count first, then checks each slot's episode status and yaw in ID order. A count mismatch returns `BatchError::ActionCount`. An invalid yaw or finished slot returns `BatchError::Rejected` with the first offending ID and the corresponding individual-step error. Every slot stays unchanged on these preflight errors. Reset any finished slots explicitly before the next batch. You can interleave individual steps and resets with batches, so a batch may contain episodes at different ticks.

If Horizon returns an error during a native tick, `BatchError::Physics` identifies the failed slot and carries the results for all preceding slots in ID order. The failed slot enters `Failure::PhysicsError` and requires reset. Later slots remain at their previous ticks. Callers can use individual operations to recover the intended episode alignment before resuming batch calls.

`step_masked(&actions)` takes one optional action per slot. It validates all selected actions before ticking and compacts successful results in ascending slot order. A physics error carries the completed active prefix before its failed slot. Skipped slots keep their episode state.

The opt-in benchmark compares both stepping APIs on identical and mixed courses at up to 1,024 slots. [Reproduction commands and measurements](BATCH_SCALING.md).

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

Defaults are 200 ticks and a fall threshold of Y = −64. The tick limit must be in `1..=i32::MAX` and the fall threshold must be finite. Success and failure are terminated outcomes and take precedence over truncation on the limit tick. After success, failure or truncation, every `step` call returns `EnvironmentError::EpisodeFinished(status)` until reset. A rejected call leaves the episode unchanged and returns no observation or reward. A native tick error returns a diagnostic and also requires reset, since the tick may have partially updated Horizon state.

For success, the player must start the tick airborne, with feet above the goal top face or with accumulated fall distance. After the tick, Horizon must report grounded contact and a collision below. The feet must be within `1e-6` blocks of the goal top face and their horizontal center must lie in the M1 half-open goal rectangle. Horizon's selected support block must be in the goal rectangle on its declared Y layer, and the current foot box must overlap that block horizontally by a positive amount on both axes. The overlap check accounts for Horizon's support fallback to the previous footprint. Spawn settling on the goal and walking onto it leave the episode running.

## Scripted validation

The original [two-platform gap](../fixtures/courses/two-platform-gap.json) has empty block rows Z = 2 and Z = 3. The successful route uses two idle ticks, three forward ticks, then forward and sprint with jump held only on episode tick 9. It lands at episode tick 20 at `(0.5, 64.0, 5.257019876854261)`, supported by cobblestone at `(0, 63, 5)`. Omitting jump crosses the start edge and falls below Y = 60 on tick 21. Both routes replay from reset with identical observations and outcomes.

```sh
./scripts/setup.sh
./scripts/verify.sh
./scripts/verify.sh --horizon
cargo test --locked --features horizon --test parkour_environment -- --nocapture
```

The feature-gated checks also compare each step against the direct native tick, read back each fixture's registry states, and exercise truncation, invalid courses and spawn hitboxes, missing resources, yaw, strafing and sneak. The [M3 validation report](PHYSICS_VALIDATION.md) covers deterministic replays, collision cases and the scoped vanilla comparisons.

## Throughput

Run the opt-in benchmark with the prepared bundle on an allowed CPU. The reported runs pinned CPU 0 on an Intel Core Ultra 7 255H under WSL2, with Rust 1.99.1, the Zig 0.14.1 C compiler wrapper, release opt-level 3, thin LTO and one codegen unit. The test uses the system allocator.

```sh
CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
  taskset -c 0 cargo test --release --locked --features horizon --lib \
  benchmark_environment -- --ignored --nocapture
```

Each process warmed up both paths and ran five alternating pairs of 200,000 ticks per path. Each sample replayed the same 20-tick successful gap route 10,000 times. Timing excludes resource loading, world construction, reset and the post-episode landing position check. Both paths time the action loop, event queue clearing and native tick. The environment path also times action validation, observation creation, reward calculation and outcome checks, with results passed to `black_box`.

| Run | Direct native ticks/s | Environment ticks/s | Environment time minus native per tick |
| --- | ---: | ---: | ---: |
| 1 | 260,767 | 274,997 | −0.198 µs |
| 2 | 276,448 | 259,729 | +0.233 µs |
| Combined | 268,379 | 267,145 | +0.017 µs |

The combined rates divide two million ticks per path by 7.452152 s of native time and 7.486575 s of environment time. The per-run delta changed sign, so this measurement could not resolve the wrapper overhead. The environment's combined throughput was 9.2% above the historical 244,531 ticks/s baseline. That baseline ran longer episodes on a larger flat stone platform and used mimalloc. The same-course comparison above controls for geometry, script and allocator. [Baseline conditions](BASELINE.md).
