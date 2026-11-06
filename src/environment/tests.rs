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
    let air = resources.state("minecraft:air").unwrap();
    let stone = resources.state("minecraft:stone").unwrap();
    let cobblestone = resources.state("minecraft:cobblestone").unwrap();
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
fn steps_match_native_ticks_and_reset_restores_the_player_clock_and_rng() {
    let resources = resources();
    let course = course("two-platform-gap");
    let config = EpisodeConfig::default();
    let mut environment = ParkourEnvironment::new(&course, &resources, config).unwrap();
    let mut native = ParkourEnvironment::new(&course, &resources, config).unwrap();
    let revision = environment.world.revision;
    for index in 0..20 {
        let action = gap_action(index);
        let step = environment.step(action).unwrap();
        native
            .motion()
            .controlled_simulation_tick(action.keys())
            .unwrap();
        native.tick += 1;
        assert_eq!(environment.player.health.tick_count, index as i32 + 1);
        assert_eq!(step.observation, native.observe());
    }
    assert_eq!(environment.world.revision, revision);

    // Consume RNG explicitly so the reset check is independent of whether this route uses it.
    let first_random = environment.initial_random.clone().next_long();
    environment.world.random.next_long();
    assert_eq!(environment.reset().tick, 0);
    assert_eq!(environment.world.random.next_long(), first_random);
    assert_eq!(environment.player.health.tick_count, 0);
    assert_eq!(environment.world.revision, revision);
}

mod benchmark;
