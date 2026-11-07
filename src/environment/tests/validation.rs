use super::*;
use horizon_core::position::BlockPos as NativeBlockPos;
use horizon_world::ground_support::GroundState;

#[derive(Debug, PartialEq)]
pub(super) struct MovementState {
    position: [u64; 3],
    velocity: [u64; 3],
    angles: [u32; 3],
    ground: GroundState,
    collisions: [bool; 4],
    sprint: (bool, i32, bool, bool),
    jump: (bool, bool, i32, i32),
    crouch: (bool, bool, &'static str),
    input: ([u32; 2], [u32; 2]),
    fall_distance: u64,
    health: (u32, u32, bool),
    clock: (i32, i64),
    rng: u64,
}

fn vector_bits(v: Vec3) -> [u64; 3] {
    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
}

impl MovementState {
    pub(super) fn capture(player: &PlayerMotion, world: &World) -> Self {
        let collision = player.collision;
        let sprint = player.sprint_input;
        Self {
            position: vector_bits(player.position),
            velocity: vector_bits(player.velocity),
            angles: [player.yaw, player.head_yaw, player.pitch].map(f32::to_bits),
            ground: player.ground,
            collisions: [
                collision.horizontal,
                collision.vertical,
                collision.below,
                collision.minor,
            ],
            sprint: (
                player.sprinting,
                sprint.trigger_time,
                sprint.previous_forward,
                sprint.previous_shift,
            ),
            jump: (
                player.jumping,
                player.was_jumping,
                player.no_jump_delay,
                player.jump_trigger_time,
            ),
            crouch: (
                player.shift_key_down,
                player.local_crouching,
                player.pose.name(),
            ),
            input: (
                player.move_vector.map(f32::to_bits),
                player.applied_input.map(f32::to_bits),
            ),
            fall_distance: player.fall_distance.to_bits(),
            health: (
                player.health.health().to_bits(),
                player.health.absorption().to_bits(),
                player.health.dead_or_dying(),
            ),
            clock: (player.health.tick_count, player.health.game_time),
            rng: world.random.state(),
        }
    }
}

fn compare_and_replay(
    name: &str,
    course: &Course,
    resources: &HorizonResources,
    config: EpisodeConfig,
    actions: impl Fn(u32) -> PlayerAction,
    end: (u32, EpisodeStatus, f64),
) -> Vec<(StepResult, MovementState)> {
    let mut env = ParkourEnvironment::new(course, resources, config).unwrap();
    // Share the course loader, but bypass the adapter's player initialization,
    // key translation, observation and step logic in the reference path.
    let mut world = course_world(course, resources.assets.registry, DEFAULT_WORLD_SEED).unwrap();
    let [x, y, z] = course.spawn.position;
    let mut player = PlayerMotion::new(&resources.motion, Vec3::new(x, y, z)).unwrap();
    player.yaw = course.spawn.yaw as f32;
    player.head_yaw = player.yaw;
    player.pitch = course.spawn.pitch as f32;
    let initial = env.reset();
    let initial_state = MovementState::capture(&player, &world);
    let revision = env.world.revision;
    let (last_tick, final_status, final_reward) = end;
    let mut trace = Vec::new();
    for index in 0..last_tick {
        let tick = index + 1;
        let action = actions(index);
        if let Some(yaw) = action.yaw {
            player.yaw = yaw;
        }
        player.events.clear();
        MotionWorld {
            entities: &[],
            player: &mut player,
            scene: &mut world,
            assets: &resources.assets,
            collision_binding: &resources.collisions,
            resources: &resources.motion,
            health: &resources.motion.health,
        }
        .controlled_simulation_tick(Keys {
            forward: action.forward,
            backward: action.backward,
            left: action.left,
            right: action.right,
            jump: action.jump,
            sprint: action.sprint,
            shift: action.sneak,
            ..Keys::default()
        })
        .unwrap_or_else(|err| panic!("{name} native tick {tick}: {err}"));
        let result = env
            .step(action)
            .unwrap_or_else(|err| panic!("{name} tick {tick}: {err}"));
        let state = MovementState::capture(&env.player, &env.world);
        assert_eq!(
            state,
            MovementState::capture(&player, &world),
            "{name} native tick {tick}"
        );
        assert_eq!(state.clock.0, tick as i32, "{name} native clock");
        let Vec3 { x, y, z } = player.position;
        let Vec3 {
            x: vx,
            y: vy,
            z: vz,
        } = player.velocity;
        let Goal { min, max } = course.goal;
        let goal_center = [
            (f64::from(min.x) + f64::from(max.x) + 1.0) / 2.0,
            f64::from(min.y) + 1.0,
            (f64::from(min.z) + f64::from(max.z) + 1.0) / 2.0,
        ];
        assert_eq!(
            result.observation,
            Observation {
                position: [x, y, z],
                velocity: [vx, vy, vz],
                yaw: player.yaw,
                grounded: player.ground.on_ground,
                sprinting: player.sprinting,
                supporting_block: player
                    .ground
                    .supporting_block
                    .map(|NativeBlockPos { x, y, z }| BlockPos { x, y, z }),
                tick,
                goal_offset: [goal_center[0] - x, goal_center[1] - y, goal_center[2] - z],
            },
            "{name} observation at tick {tick}",
        );
        let expected = if tick == last_tick {
            (final_status, final_reward)
        } else {
            (EpisodeStatus::Running, 0.0)
        };
        assert_eq!(
            (result.status, result.reward),
            expected,
            "{name} outcome at tick {tick}"
        );
        trace.push((result, state));
    }
    for replay in 1..=32 {
        assert_eq!(env.reset(), initial, "{name} reset {replay} observation");
        assert_eq!(
            MovementState::capture(&env.player, &env.world),
            initial_state,
            "{name} reset {replay} state"
        );
        for (index, (expected, state)) in trace.iter().enumerate() {
            let tick = index + 1;
            let result = env
                .step(actions(index as u32))
                .unwrap_or_else(|err| panic!("{name} replay {replay} tick {tick}: {err}"));
            assert_eq!(&result, expected, "{name} replay {replay} tick {tick}");
            assert_eq!(
                &MovementState::capture(&env.player, &env.world),
                state,
                "{name} replay {replay} tick {tick}"
            );
        }
        // Finished steps must reject input before even applying a valid yaw.
        for yaw in [Some(123.0), Some(f32::NAN)] {
            assert!(matches!(
                env.step(PlayerAction { yaw, jump: true, ..Default::default() }),
                Err(EnvironmentError::EpisodeFinished(status)) if status == final_status
            ));
        }
        let (result, state) = trace.last().unwrap();
        assert_eq!(env.observe(), result.observation);
        assert_eq!(&MovementState::capture(&env.player, &env.world), state);
        assert_eq!(env.world.revision, revision, "{name} geometry changed");
    }
    println!("{name}: {last_tick} direct ticks, 32 exact replays, {final_status:?}");
    trace
}

#[test]
fn gap_walk_sprint_jump_and_fall_match_native() {
    let resources = resources();
    let course = course("two-platform-gap");
    let config = EpisodeConfig {
        fall_below_y: 60.0,
        ..Default::default()
    };
    compare_and_replay(
        "sprint jump across gap",
        &course,
        &resources,
        config,
        gap_action,
        (20, EpisodeStatus::Success, 1.0),
    );
    compare_and_replay(
        "sprint off edge",
        &course,
        &resources,
        config,
        |i| PlayerAction {
            jump: false,
            ..gap_action(i)
        },
        (21, EpisodeStatus::Failure(Failure::Fell), -1.0),
    );
}

#[test]
fn jump_from_rest_air_steering_and_held_jumps_match_native() {
    let resources = resources();
    let mut course = course("flat-platform");
    course.spawn.yaw = 27.5;
    course.spawn.pitch = -10.0;
    let trace = compare_and_replay(
        "jump and steer, then hold jump",
        &course,
        &resources,
        EpisodeConfig {
            max_ticks: 512,
            ..Default::default()
        },
        |i| PlayerAction {
            jump: i == 2 || i >= 32,
            forward: (3..6).contains(&i),
            yaw: match i {
                3 => Some(-90.0),
                128 | 384 => Some(-135.0),
                256 => Some(45.0),
                _ => None,
            },
            ..Default::default()
        },
        (512, EpisodeStatus::Truncated, 0.0),
    );
    let takeoff = trace[2].0.observation;
    assert_eq!([takeoff.position[0], takeoff.position[2]], [0.5, 0.5]);
    assert!(!takeoff.grounded && takeoff.velocity[1] > 0.0);
    let steered = trace[5].0.observation;
    assert!(!steered.grounded && steered.velocity[0] > 0.0 && steered.position[0] > 0.5);
    let landings = trace[2..]
        .windows(2)
        .filter(|ticks| !ticks[0].0.observation.grounded && ticks[1].0.observation.grounded)
        .count();
    assert!(landings > 30, "held jump produced only {landings} landings");
}

#[test]
fn wall_ceiling_and_sneak_edge_match_native() {
    use crate::course::Block;
    let resources = resources();
    let mut obstacle_course = course("flat-platform");
    for (y, z) in [(66, 0), (64, 1), (65, 1)] {
        obstacle_course.blocks.push(Block {
            position: BlockPos { x: 0, y, z },
            id: BlockId::Stone,
        });
    }
    let config = EpisodeConfig {
        max_ticks: 48,
        ..Default::default()
    };
    let collisions = compare_and_replay(
        "low ceiling and wall",
        &obstacle_course,
        &resources,
        config,
        |i| PlayerAction {
            jump: i == 2,
            forward: i >= 8,
            sprint: i >= 8,
            ..Default::default()
        },
        (48, EpisodeStatus::Truncated, 0.0),
    );
    let [_, vertical, below, _] = collisions[2].1.collisions;
    assert!(vertical && !below, "jump never hit the ceiling");
    let wall_hit = collisions[8..]
        .windows(2)
        .find(|ticks| ticks[0].1.collisions[0])
        .expect("sprint never hit the wall");
    // The pinned controlled tick uses LocalPlayer's minor-collision rule.
    assert!(wall_hit[0].1.collisions[3], "first wall contact is minor");
    assert!(
        wall_hit[1].0.observation.sprinting,
        "minor contact keeps sprint active on the next tick"
    );
    let wall_z = collisions.last().unwrap().0.observation.position[2];
    assert!((wall_z - (1.0 - f64::from(0.6_f32) / 2.0)).abs() < 1e-9);

    let sneak = compare_and_replay(
        "sneak backwards over edge",
        &course("flat-platform"),
        &resources,
        config,
        |i| PlayerAction {
            backward: i >= 2,
            sneak: i >= 1,
            ..Default::default()
        },
        (48, EpisodeStatus::Truncated, 0.0),
    );
    let (step, state) = sneak.last().unwrap();
    assert!(step.observation.grounded && (-0.31..0.0).contains(&step.observation.position[2]));
    assert_eq!(state.crouch, (true, true, "CROUCHING"));
    assert_eq!(
        step.observation.position[2],
        sneak[39].0.observation.position[2]
    );
}
