use horizon_parkour_rl::{
    course::{Block, BlockId, BlockPos, Course, CourseError},
    environment::{
        EnvironmentError, EpisodeConfig, EpisodeStatus, Failure, HorizonResources, Observation,
        ParkourEnvironment, PlayerAction, StepResult,
    },
};
use std::{env, path::PathBuf, sync::OnceLock};

#[path = "parkour_environment/generated.rs"]
mod generated;
#[path = "parkour_environment/reachability.rs"]
mod reachability;

fn resources() -> &'static HorizonResources {
    static RESOURCES: OnceLock<HorizonResources> = OnceLock::new();
    RESOURCES.get_or_init(|| {
        let root = env::var_os("HORIZON_RESOURCES")
            .filter(|path| !path.is_empty())
            .expect("set HORIZON_RESOURCES to prepared Minecraft 26.3 resources");
        HorizonResources::load(root).expect("load prepared Horizon resources")
    })
}

fn fixture(id: &str) -> Course {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/courses");
    Course::load(path.join(format!("{id}.json"))).unwrap()
}

fn episode(course: &str, config: EpisodeConfig) -> ParkourEnvironment<'static> {
    ParkourEnvironment::new(&fixture(course), resources(), config).unwrap()
}

fn run_gap_script(environment: &mut ParkourEnvironment<'_>, jump: bool) -> Vec<StepResult> {
    let mut trace = Vec::new();
    for index in 0..80 {
        let step = environment
            .step(PlayerAction {
                forward: index >= 2,
                sprint: index >= 5,
                jump: jump && index == 8,
                ..PlayerAction::default()
            })
            .unwrap();
        assert_eq!(step.observation.tick, index + 1);
        trace.push(step);
        if step.status != EpisodeStatus::Running {
            return trace;
        }
        assert_eq!(step.reward, 0.0);
    }
    panic!("the gap script did not finish");
}

fn assert_reset_required(environment: &mut ParkourEnvironment<'_>, status: EpisodeStatus) {
    for yaw in [None, Some(90.0), Some(f32::NAN)] {
        assert!(matches!(
            environment.step(PlayerAction { forward: true, jump: true, yaw, ..Default::default() }),
            Err(EnvironmentError::EpisodeFinished(actual)) if actual == status
        ));
    }
}

#[test]
fn sprints_and_jumps_across_the_existing_gap_then_replays() {
    let mut environment = episode("two-platform-gap", EpisodeConfig::default());
    let initial = environment.reset();
    assert_eq!(
        initial,
        Observation {
            position: [0.5, 64.0, 0.5],
            velocity: [0.0; 3],
            yaw: 0.0,
            grounded: false,
            sprinting: false,
            supporting_block: None,
            tick: 0,
            goal_offset: [0.5, 0.0, 4.5],
        }
    );
    let trace = run_gap_script(&mut environment, true);
    let standing = trace[1].observation;
    assert_eq!(standing.position, initial.position);
    assert!(standing.grounded);
    assert_eq!(
        standing.supporting_block,
        Some(BlockPos { x: 0, y: 63, z: 0 })
    );
    let walking = trace[4].observation;
    assert!(walking.grounded && !walking.sprinting);
    assert!(walking.position[2] > standing.position[2] && walking.velocity[2] > 0.0);
    let sprinting = trace[7].observation;
    assert!(sprinting.grounded && sprinting.sprinting);
    assert!(sprinting.velocity[2] > walking.velocity[2]);
    assert!(sprinting.position[2] < 2.0);

    let takeoff = trace[8].observation;
    assert!(!takeoff.grounded && takeoff.velocity[1] > 0.0 && takeoff.position[1] > 64.0);
    assert!(trace.iter().any(|step| {
        let o = step.observation;
        (2.3..3.7).contains(&o.position[2]) && !o.grounded
    }));
    assert!(trace.iter().any(|step| {
        let o = step.observation;
        (4.0..6.0).contains(&o.position[2])
            && o.position[1] > 64.0
            && !o.grounded
            && step.status == EpisodeStatus::Running
    }));

    let landed = trace.last().unwrap();
    assert_eq!(landed.status, EpisodeStatus::Success);
    assert!(landed.status.terminated() && !landed.status.truncated());
    assert_eq!(landed.reward, 1.0);
    assert!(landed.observation.grounded);
    assert_eq!(landed.observation.position[1], 64.0);
    assert_eq!(landed.observation.goal_offset[1], 0.0);
    assert!((4.0..6.0).contains(&landed.observation.position[2]));
    assert!(matches!(
        landed.observation.supporting_block,
        Some(BlockPos {
            y: 63,
            z: 4..=5,
            ..
        })
    ));
    println!("takeoff {takeoff:?}\nlanding {landed:?}");
    assert_reset_required(&mut environment, landed.status);

    for _ in 0..3 {
        assert_eq!(environment.reset(), initial);
        assert_eq!(run_gap_script(&mut environment, true), trace);
    }
    let mut same_tick = episode(
        "two-platform-gap",
        EpisodeConfig {
            max_ticks: landed.observation.tick,
            ..EpisodeConfig::default()
        },
    );
    assert_eq!(run_gap_script(&mut same_tick, true), trace);
}

#[test]
fn walking_off_the_edge_fails_below_the_configured_height() {
    let config = EpisodeConfig {
        fall_below_y: 60.0,
        ..EpisodeConfig::default()
    };
    let mut environment = episode("two-platform-gap", config);
    let initial = environment.reset();
    let trace = run_gap_script(&mut environment, false);
    let last = trace.last().unwrap();
    assert_eq!(last.status, EpisodeStatus::Failure(Failure::Fell));
    assert!(last.status.terminated() && !last.status.truncated());
    assert_eq!(last.reward, -1.0);
    assert!(last.observation.position[1] < config.fall_below_y);
    assert!(trace[trace.len() - 2].observation.position[1] >= config.fall_below_y);
    assert!(!last.observation.grounded && last.observation.supporting_block.is_none());
    println!("miss {last:?}");
    assert_reset_required(&mut environment, last.status);
    assert_eq!(environment.reset(), initial);
    assert_eq!(run_gap_script(&mut environment, false), trace);

    let mut same_tick = episode(
        "two-platform-gap",
        EpisodeConfig {
            max_ticks: last.observation.tick,
            ..config
        },
    );
    assert_eq!(run_gap_script(&mut same_tick, false), trace);
}

#[test]
fn episode_truncates_exactly_at_the_limit_and_can_reset() {
    let mut environment = episode(
        "flat-platform",
        EpisodeConfig {
            max_ticks: 3,
            ..EpisodeConfig::default()
        },
    );
    let initial = environment.reset();
    for tick in 1..=3 {
        let step = environment.step(PlayerAction::default()).unwrap();
        assert_eq!(step.observation.tick, tick);
        assert_eq!(step.reward, 0.0);
        assert!(!step.status.terminated());
        assert_eq!(step.status.truncated(), tick == 3);
    }
    assert_reset_required(&mut environment, EpisodeStatus::Truncated);
    assert_eq!(environment.reset(), initial);
    assert_eq!(
        environment
            .step(PlayerAction::default())
            .unwrap()
            .observation
            .tick,
        1
    );
}

#[test]
fn spawn_settling_and_walking_on_goal_are_not_landings() {
    let mut course = fixture("flat-platform");
    course.spawn.position[2] = 2.5;
    let mut environment =
        ParkourEnvironment::new(&course, resources(), EpisodeConfig::default()).unwrap();
    for _ in 0..3 {
        assert_eq!(
            environment.step(PlayerAction::default()).unwrap().status,
            EpisodeStatus::Running
        );
    }
    let mut environment = episode("flat-platform", EpisodeConfig::default());
    for _ in 0..24 {
        let step = environment
            .step(PlayerAction {
                forward: true,
                ..PlayerAction::default()
            })
            .unwrap();
        assert_eq!(step.status, EpisodeStatus::Running);
        if step.observation.position[2] >= 2.0 {
            assert!(step.observation.grounded);
            return;
        }
    }
    panic!("player did not walk into the goal");
}

#[test]
fn goal_landings_use_half_open_bounds_and_actual_support() {
    let mut course = fixture("flat-platform");
    for (name, x, z, success, support_z) in [
        ("inside", 0.5, 2.5, true, 2),
        ("inclusive minimum X", 0.0, 2.5, true, 2),
        ("inclusive minimum Z", 0.5, 2.0, true, 2),
        ("exclusive maximum X", 2.0, 2.5, false, 2),
        ("exclusive maximum Z", 0.5, 3.0, false, 2),
        ("outside with foot overlap", 2.25, 2.5, false, 2),
        ("adjacent non-goal block", 0.5, 1.875, false, 1),
    ] {
        course.spawn.position = [x, 65.0, z];
        let mut environment =
            ParkourEnvironment::new(&course, resources(), EpisodeConfig::default()).unwrap();
        for tick in 1..=12 {
            let step = environment.step(PlayerAction::default()).unwrap();
            let landed = step.observation.grounded;
            let expected = if landed && success {
                EpisodeStatus::Success
            } else {
                EpisodeStatus::Running
            };
            assert_eq!(step.status, expected, "{name}, tick {tick}");
            assert_eq!(step.reward, if landed && success { 1.0 } else { 0.0 });
            if landed {
                assert_eq!(step.observation.position, [x, 64.0, z], "{name}");
                assert_eq!(
                    step.observation.supporting_block.unwrap().z,
                    support_z,
                    "{name}"
                );
                break;
            }
            assert!(tick < 12, "no landing observed for {name}");
        }
    }
}

#[test]
fn flying_over_goal_and_landing_beyond_it_never_awards_success() {
    let mut course = fixture("two-platform-gap");
    course.goal.max.z = 4;
    let config = EpisodeConfig {
        max_ticks: 20,
        ..Default::default()
    };
    let mut environment = ParkourEnvironment::new(&course, resources(), config).unwrap();
    let trace = run_gap_script(&mut environment, true);
    assert!(trace.iter().any(|step| {
        let [_, y, z] = step.observation.position;
        (4.0..5.0).contains(&z) && y > 64.0 && !step.observation.grounded
    }));
    let landed = trace.last().unwrap();
    assert_eq!(landed.status, EpisodeStatus::Truncated);
    assert_eq!(landed.reward, 0.0);
    assert!(landed.observation.grounded);
    assert_eq!(
        landed.observation.supporting_block,
        Some(BlockPos { x: 0, y: 63, z: 5 })
    );
}

#[test]
fn uses_spawn_yaw_and_applies_turns_before_keyboard_movement() {
    let mut environment = episode("diagonal-jump", EpisodeConfig::default());
    assert_eq!(environment.reset().yaw, -45.0);
    assert!(matches!(
        environment.step(PlayerAction {
            yaw: Some(f32::NAN),
            ..PlayerAction::default()
        }),
        Err(EnvironmentError::InvalidYaw)
    ));
    let start = environment
        .step(PlayerAction {
            yaw: Some(-90.0),
            ..PlayerAction::default()
        })
        .unwrap()
        .observation;
    assert_eq!(start.tick, 1);
    assert_eq!(start.yaw, -90.0);
    let next = environment
        .step(PlayerAction {
            forward: true,
            ..PlayerAction::default()
        })
        .unwrap()
        .observation;
    assert_eq!(next.yaw, -90.0);
    assert!(next.position[0] > start.position[0]);
    assert_eq!(next.position[2], start.position[2]);
    assert_eq!(environment.reset().yaw, -45.0);
}

#[test]
fn backward_strafe_and_sneak_use_horizon_key_semantics() {
    let mut environment = episode("flat-platform", EpisodeConfig::default());
    let settled_move = |environment: &mut ParkourEnvironment<'_>, action: PlayerAction| {
        environment.reset();
        for _ in 0..2 {
            environment.step(PlayerAction::default()).unwrap();
        }
        // Horizon updates crouch from the previously held sneak key.
        environment.step(action).unwrap();
        environment.step(action).unwrap().observation
    };
    for (action, axis, sign) in [
        (
            PlayerAction {
                backward: true,
                ..PlayerAction::default()
            },
            2,
            -1.0,
        ),
        (
            PlayerAction {
                left: true,
                ..PlayerAction::default()
            },
            0,
            1.0,
        ),
        (
            PlayerAction {
                right: true,
                ..PlayerAction::default()
            },
            0,
            -1.0,
        ),
    ] {
        let o = settled_move(&mut environment, action);
        assert!(o.grounded && (o.position[axis] - 0.5) * sign > 0.0);
    }
    let walk = settled_move(
        &mut environment,
        PlayerAction {
            forward: true,
            ..PlayerAction::default()
        },
    );
    let sneak = settled_move(
        &mut environment,
        PlayerAction {
            forward: true,
            sneak: true,
            ..PlayerAction::default()
        },
    );
    assert!(sneak.position[2] > 0.5 && sneak.position[2] < walk.position[2]);
}

#[test]
fn rejects_invalid_course_spawn_hitbox_and_episode_config() {
    let mut course = fixture("two-platform-gap");
    course.blocks.push(course.blocks[0]);
    assert!(matches!(
        ParkourEnvironment::new(&course, resources(), EpisodeConfig::default()),
        Err(EnvironmentError::Course(CourseError::DuplicateBlock(_)))
    ));
    course.blocks.pop();
    course.spawn.position[0] = 0.99;
    course.blocks.push(Block {
        position: BlockPos { x: 1, y: 65, z: 0 },
        id: BlockId::Stone,
    });
    course.validate().unwrap();
    assert!(matches!(
        ParkourEnvironment::new(&course, resources(), EpisodeConfig::default()),
        Err(EnvironmentError::SpawnObstructed)
    ));
    for config in [
        EpisodeConfig {
            max_ticks: 0,
            ..EpisodeConfig::default()
        },
        EpisodeConfig {
            max_ticks: u32::MAX,
            ..EpisodeConfig::default()
        },
        EpisodeConfig {
            fall_below_y: f64::NAN,
            ..EpisodeConfig::default()
        },
    ] {
        assert!(matches!(
            ParkourEnvironment::new(&course, resources(), config),
            Err(EnvironmentError::InvalidConfig)
        ));
    }
}

#[test]
fn missing_horizon_resources_are_explicit() {
    let root = tempfile::tempdir().unwrap();
    let movement = root.path().join("movement-properties.nbt");
    assert!(matches!(
        HorizonResources::load(root.path()),
        Err(EnvironmentError::MissingMovementTable(path)) if path == movement
    ));
    std::fs::File::create(&movement).unwrap();
    assert!(matches!(
        HorizonResources::load(root.path()),
        Err(EnvironmentError::Horizon(message)) if message.contains("loading assets")
    ));
}
