use horizon_client_lib::{
    assets::Assets,
    chunk::Chunk,
    collisions,
    motion::{MotionResources, MotionWorld, PlayerMotion},
    sprint::Keys,
    world::World,
};
use horizon_core::geometry::Vec3;
use std::{env, path::PathBuf, sync::Arc, time::Instant};

#[test]
fn controlled_tick_walks_sprints_jumps_and_lands() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(
        env::var_os("HORIZON_RESOURCES")
            .filter(|value| !value.is_empty())
            .ok_or("Set HORIZON_RESOURCES to a prepared Minecraft 26.3 resource directory")?,
    );
    let movement_table = root.join("movement-properties.nbt");
    if !movement_table.is_file() {
        return Err(format!(
            "Missing Horizon movement table {}",
            movement_table.display()
        )
        .into());
    }
    let assets = Assets::load(&root)
        .map_err(|err| format!("Loading Horizon assets from {}: {err}", root.display()))?;
    let collision_binding = collisions::load(&root, assets.registry)
        .map_err(|err| format!("Loading Horizon collisions from {}: {err}", root.display()))?;
    let resources = MotionResources::load(&root, &assets).map_err(|err| {
        format!(
            "Loading Horizon motion tables from {}: {err}",
            root.display()
        )
    })?;

    // The measured baseline's 7-by-32 stone platform, seed and spawn.
    let air = assets
        .registry
        .default_state("minecraft:air")
        .ok_or("missing air state")?;
    let stone = assets
        .registry
        .default_state("minecraft:stone")
        .ok_or("missing stone state")?;
    let mut world = World::new(air, 42);
    for x in -1..=0 {
        for z in 0..=1 {
            world.chunks.insert((x, z), Arc::new(Chunk::empty(x, z)));
        }
    }
    for x in -3..=3 {
        for z in 0..32 {
            world.set(x, 63, z, stone)?;
        }
    }
    let revision = world.revision;
    let spawn = Vec3::new(0.5, 64.0, 0.5);
    let mut player = PlayerMotion::new(&resources, spawn)?;

    const BASELINE_TICKS: usize = 64;
    const JUMP_TICKS: [usize; 4] = [12, 26, 40, 54];
    let mut jumps = 0;
    let mut landings = 0;
    let mut sprint_ticks = 0;
    let start = Instant::now();
    // Continue with released keys after the baseline to observe the last landing.
    for tick in 0..BASELINE_TICKS + 12 {
        let keys = Keys {
            forward: tick < BASELINE_TICKS,
            sprint: (6..BASELINE_TICKS).contains(&tick),
            jump: JUMP_TICKS.contains(&tick),
            ..Default::default()
        };
        let was_grounded = player.ground.on_ground;
        MotionWorld {
            entities: &[],
            player: &mut player,
            scene: &mut world,
            assets: &assets,
            collision_binding: &collision_binding,
            resources: &resources,
            health: &resources.health,
        }
        .controlled_simulation_tick(keys)?;

        let grounded = player.ground.on_ground;
        let jumped = was_grounded && !grounded && player.velocity.y > 0.0;
        let landed = !was_grounded && grounded;
        assert_eq!(jumped, keys.jump, "takeoff at tick {tick}");
        if jumped {
            assert!(player.position.y > spawn.y, "jump height at tick {tick}");
            jumps += 1;
        }
        if landed {
            assert!(
                (player.position.y - spawn.y).abs() < 1e-9,
                "landing height at tick {tick}"
            );
            assert!(player.collision.below, "landing collision at tick {tick}");
            assert!(
                player.ground.supporting_block.is_some(),
                "support at tick {tick}"
            );
            // The first ground contact is spawn settling, before any jump.
            landings += usize::from(jumps > 0);
        }
        if jumped || landed || tick == BASELINE_TICKS - 1 {
            println!(
                "tick={tick} position={:?} velocity={:?} grounded={grounded} sprinting={} support={:?}",
                player.position, player.velocity, player.sprinting, player.ground.supporting_block
            );
        }
        if tick == 5 {
            assert!(grounded && !player.sprinting);
            assert!(player.position.z > spawn.z && player.velocity.z > 0.0);
        }
        if tick < BASELINE_TICKS && player.sprinting {
            sprint_ticks += 1;
        }
        if tick == BASELINE_TICKS - 1 {
            assert_eq!((jumps, landings, sprint_ticks), (4, 3, 58));
            assert!(!grounded);
            let expected = Vec3::new(0.5, 64.49520087700593, 19.449894318810372);
            assert!(
                (player.position.x - expected.x).abs() < 1e-9
                    && (player.position.y - expected.y).abs() < 1e-9
                    && (player.position.z - expected.z).abs() < 1e-9,
                "tick {tick} position {:?} differs from baseline {expected:?}",
                player.position
            );
        }
    }
    assert_eq!(landings, jumps);
    assert!(player.ground.on_ground && (spawn.z..32.0).contains(&player.position.z));
    assert_eq!(world.revision, revision);
    println!(
        "stepped {} ticks in {:?}",
        BASELINE_TICKS + 12,
        start.elapsed()
    );
    Ok(())
}
