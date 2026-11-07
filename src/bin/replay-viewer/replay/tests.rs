use super::*;
use horizon_client_lib::assets::Assets;
use horizon_parkour_rl::environment::{
    EpisodeConfig, EpisodeStatus, Failure, HorizonResources, ParkourEnvironment, PlayerAction,
    course_world,
};
use std::collections::HashMap;

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn resources() -> std::path::PathBuf {
    std::env::var_os("HORIZON_RESOURCES")
        .expect("set HORIZON_RESOURCES to the prepared Minecraft 26.3 bundle")
        .into()
}

#[test]
fn archived_frames_match_controlled_horizon_ticks_and_restart() {
    let resources = HorizonResources::load(resources()).unwrap();
    for (name, end_tick, end_status, position) in [
        (
            "m6a6",
            26,
            Status::Success,
            [1.4443586477250236, 64.0, 7.350538609339536],
        ),
        (
            "m6b3",
            32,
            Status::Fell,
            [0.3240140722379712, 59.59563273362987, 5.349462013923519],
        ),
        (
            "m6b4-success",
            26,
            Status::Success,
            [1.4567592134186715, 64.0, 7.331562414359484],
        ),
        (
            "m6b4-lateral",
            32,
            Status::Fell,
            [1.4069259663165266, 59.59563273362987, 8.193202868405224],
        ),
    ] {
        let (course, mut replay) = example(root(), name).unwrap();
        assert_eq!(replay.last_tick(), end_tick);
        let mut native = ParkourEnvironment::with_seed(
            &course,
            &resources,
            EpisodeConfig {
                max_ticks: 40,
                fall_below_y: 60.0,
            },
            20261107,
        )
        .unwrap();
        let mut first_pass = Vec::new();
        for pass in 0..2 {
            replay.seek(0);
            let start = native.reset();
            assert_eq!(replay.current().position, start.position);
            assert_eq!(replay.current().velocity, Some(start.velocity));
            assert_eq!(replay.current().grounded, Some(start.grounded));
            assert_eq!(replay.current().status, Status::Running);
            assert_eq!(replay.orientation, [start.yaw, 0.0]);
            let reset = replay.current();
            for tick in 1..=end_tick {
                replay.seek(tick);
                let frame = replay.current();
                let [forward, lateral, jump, sprint] = frame.action.unwrap();
                let step = native
                    .step(PlayerAction {
                        forward: forward == 1,
                        backward: forward == 2,
                        left: lateral == 1,
                        right: lateral == 2,
                        jump: jump == 1,
                        sprint: sprint == 1,
                        ..Default::default()
                    })
                    .unwrap();
                assert_eq!(frame.tick, step.observation.tick);
                assert_eq!(
                    frame.position, step.observation.position,
                    "{name} at tick {tick}"
                );
                assert_eq!(frame.velocity, Some(step.observation.velocity));
                assert_eq!(frame.grounded, Some(step.observation.grounded));
                assert_eq!(replay.orientation, [step.observation.yaw, 0.0]);
                assert_eq!(
                    frame.status,
                    match step.status {
                        EpisodeStatus::Running => Status::Running,
                        EpisodeStatus::Success => Status::Success,
                        EpisodeStatus::Failure(Failure::Fell) => Status::Fell,
                        other => panic!("unexpected native status {other:?}"),
                    }
                );
                if pass == 0 {
                    first_pass.push(frame);
                } else {
                    assert_eq!(frame, first_pass[tick as usize - 1]);
                }
            }
            assert_eq!(replay.current().status, end_status);
            assert_eq!(replay.current().position, position);
            replay.seek(end_tick + 1);
            assert_eq!(replay.current(), *first_pass.last().unwrap());
            for tick in (0..end_tick).rev() {
                replay.seek(tick);
                assert_eq!(replay.current(), replay.frames()[tick as usize]);
            }
            assert_eq!(replay.current(), reset);
        }
    }
}

#[test]
fn graphical_world_preserves_all_course_blocks_and_empty_cells() {
    let assets = Assets::load(&resources()).unwrap();
    let fixture = Course::load(root().join("fixtures/courses/two-platform-gap.json")).unwrap();
    assert_eq!(fixture.spawn.position, [0.5, 64.0, 0.5]);
    assert_eq!(fixture.goal.min.z, 4);
    assert_eq!(fixture.goal.max.z, 5);
    for course in [
        fixture,
        example(root(), "m6a6").unwrap().0,
        example(root(), "m6b3").unwrap().0,
        example(root(), "m6b4-success").unwrap().0,
        example(root(), "m6b4-lateral").unwrap().0,
    ] {
        let world = course_world(&course, assets.registry, 0).unwrap();
        let expected: HashMap<_, _> = course
            .blocks
            .iter()
            .map(|block| {
                let p = block.position;
                let id = match block.id {
                    horizon_parkour_rl::course::BlockId::Stone => "minecraft:stone",
                    horizon_parkour_rl::course::BlockId::Cobblestone => "minecraft:cobblestone",
                };
                ((p.x, p.y, p.z), assets.registry.default_state(id).unwrap())
            })
            .collect();
        let air = assets.registry.default_state("minecraft:air").unwrap();
        let mut actual = HashMap::new();
        for &(cx, cz) in world.chunks.keys() {
            for x in cx * 16..cx * 16 + 16 {
                for z in cz * 16..cz * 16 + 16 {
                    for y in world.bottom_y()..world.top_y() {
                        let id = world.block(x, y, z);
                        if id != air {
                            actual.insert((x, y, z), id);
                        }
                    }
                }
            }
        }
        assert_eq!(actual, expected, "{}", course.id.0);
    }
}

#[test]
fn standalone_trace_validates_initial_pose_tick_order_and_terminal_frame() {
    let mut course = Course::load(root().join("fixtures/courses/two-platform-gap.json")).unwrap();
    course.spawn.yaw = 90.0;
    course.spawn.pitch = -30.5;
    let episode = |tick, end, start| Episode {
        action_version: None,
        course: course.id.0.clone(),
        frames: vec![
            Frame {
                tick: 0,
                position: start,
                velocity: None,
                grounded: None,
                jumped: None,
                status: Status::Running,
                action: None,
                heading: None,
                crouch: None,
                yaw: None,
            },
            Frame {
                tick,
                position: [0.5, 64.0, 4.5],
                velocity: None,
                grounded: None,
                jumped: None,
                status: end,
                action: Some([1, 0, 0, 0]),
                heading: None,
                crouch: None,
                yaw: None,
            },
        ],
    };
    let dir = tempfile::tempdir().unwrap();
    let trace = dir.path().join("trace.json");
    std::fs::write(
        &trace,
        r#"{
      "course": "two-platform-gap",
      "frames": [
        {"tick":0, "position":[0.5,64,0.5], "status":"running"},
        {"tick":1, "position":[0.5,64,4.5], "status":"success", "action":[1,0,0,0], "heading":3, "yaw":-45}
      ]
    }"#,
    )
    .unwrap();
    let mut replay = Replay::load(&course, &trace).unwrap();
    assert_eq!(replay.orientation, [90.0, -30.5]);
    let start = course.spawn.position;
    assert_eq!(replay.current().position, start);
    assert_eq!(replay.current_orientation(), [90.0, -30.5]);
    replay.seek(1);
    assert_eq!(replay.current().position, [0.5, 64.0, 4.5]);
    assert_eq!(replay.current().status, Status::Success);
    assert_eq!(replay.current_orientation(), [-45.0, -30.5]);
    assert_eq!(replay.current().heading, Some(3));
    assert_eq!(replay.current().velocity, None);
    assert_eq!(replay.current().grounded, None);
    assert_eq!(replay.current().jumped, None);
    assert!(Replay::new(&course, episode(2, Status::Success, start)).is_err());
    assert!(Replay::new(&course, episode(1, Status::Running, start)).is_err());
    assert!(Replay::new(&course, episode(1, Status::Success, [0.0; 3])).is_err());
}

#[test]
fn m6b4_export_loads_the_same_frames_and_geometry_as_the_builtin() {
    let directory = root().join("experiments/m6b4-evidence/replay");
    let course = Course::load(directory.join("success-course.json")).unwrap();
    let standalone = Replay::load(&course, &directory.join("success-episode.json")).unwrap();
    let (frozen, builtin) = example(root(), "m6b4-success").unwrap();
    assert_eq!(course, frozen);
    assert_eq!(standalone.frames(), builtin.frames());
}
