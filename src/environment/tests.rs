use super::*;
use horizon_core::random::RandomSource;
use std::{env, path::PathBuf};

fn resources() -> HorizonResources {
    let root = env::var_os("HORIZON_RESOURCES")
        .filter(|path| !path.is_empty())
        .expect("set HORIZON_RESOURCES to prepared Minecraft 26.3 resources");
    HorizonResources::load(root).unwrap()
}

fn course(name: &str) -> Course {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/courses");
    Course::load(path.join(format!("{name}.json"))).unwrap()
}

fn gap_action(index: u32) -> PlayerAction {
    PlayerAction {
        forward: index >= 2,
        sprint: index >= 5,
        jump: index == 8,
        ..PlayerAction::default()
    }
}

#[test]
fn fixtures_place_exact_registry_states_at_world_coordinates() {
    let resources = resources();
    let registry = resources.assets.registry;
    let air = registry.default_state("minecraft:air").unwrap();
    let stone = registry.default_state("minecraft:stone").unwrap();
    let cobblestone = registry.default_state("minecraft:cobblestone").unwrap();
    for fixture in [
        "flat-platform",
        "two-platform-gap",
        "diagonal-jump",
        "platform-sequence",
    ] {
        let course = course(fixture);
        let environment =
            ParkourEnvironment::new(&course, &resources, EpisodeConfig::default()).unwrap();
        for block in &course.blocks {
            let BlockPos { x, y, z } = block.position;
            let expected = match block.id {
                BlockId::Stone => stone,
                BlockId::Cobblestone => cobblestone,
            };
            assert_eq!(environment.world.block(x, y, z), expected);
        }
        assert_eq!(environment.world.revision, course.blocks.len() as u64);
        if fixture == "two-platform-gap" {
            for z in 2..=3 {
                assert_eq!(environment.world.block(0, 63, z), air);
            }
        }
    }
}

#[test]
fn reset_restores_rng_even_after_consuming_random_values() {
    let resources = resources();
    let course = course("two-platform-gap");
    let mut environment =
        ParkourEnvironment::new(&course, &resources, EpisodeConfig::default()).unwrap();
    let mut seeded = LegacyRandom::new(42);
    let initial_state = seeded.state();
    let first_gaussian = seeded.next_gaussian().to_bits();
    let second_gaussian = seeded.next_gaussian().to_bits();

    // Leave a cached Gaussian as well as an advanced generator state before reset.
    environment.world.random.next_long();
    environment.world.random.next_gaussian();
    assert_ne!(environment.world.random.state(), initial_state);
    environment.reset();
    assert_eq!(environment.world.random.state(), initial_state);
    assert_eq!(
        environment.world.random.next_gaussian().to_bits(),
        first_gaussian
    );
    assert_eq!(
        environment.world.random.next_gaussian().to_bits(),
        second_gaussian
    );
}

#[test]
fn requested_controls_keep_equivalent_native_movement_and_crouch_traces() {
    let resources = resources();
    let course = course("flat-platform");
    let make = || ParkourEnvironment::new(&course, &resources, EpisodeConfig::default()).unwrap();
    for sprint in [false, true] {
        let mut legacy = make();
        let mut requested = make();
        requested.requested_keys = Some(default_requested_keys());
        // Walk with crouch toggles, or sprint and jump with one-tick press.
        for tick in 0..24 {
            let action = PlayerAction {
                forward: (1..5).contains(&tick),
                backward: (7..9).contains(&tick),
                sneak: !sprint && (2..6).contains(&tick),
                jump: sprint && tick == 5,
                sprint,
                ..PlayerAction::default()
            };
            let old = legacy.step(action).unwrap();
            let new = requested.step(action).unwrap();
            assert_eq!(old, new, "sprint {sprint}, tick {tick}");
            assert_eq!(
                legacy.player.shift_key_down,
                requested.player.shift_key_down
            );
            assert_eq!(
                legacy.player.local_crouching,
                requested.player.local_crouching
            );
            assert_eq!(legacy.player.pose, requested.player.pose);
            if new.status != EpisodeStatus::Running {
                break;
            }
        }
    }
}

mod batch;
mod benchmark;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod benchmark_batch;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod benchmark_set;
mod independence;
mod validation;
