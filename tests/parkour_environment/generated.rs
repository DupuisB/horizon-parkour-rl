use super::{resources, run_gap_script};
use horizon_parkour_rl::{
    course::{BlockPos, Course},
    environment::{EpisodeConfig, EpisodeStatus, Failure, ParkourEnvironment, PlayerAction},
    generator::{CourseFamily, GeneratorConfig, generate_course},
};

fn generated_course(seed: u64, family: CourseFamily, lateral: u8) -> Course {
    let config = GeneratorConfig {
        gap: 2..=2,
        lateral: lateral..=lateral,
        width: 2..=2,
        depth: 2..=2,
        ..GeneratorConfig::new(family)
    };
    let course = generate_course(seed, &config).unwrap();
    Course::from_json(&course.to_json().unwrap()).unwrap()
}

#[test]
fn straight_course_supports_a_gap_landing_and_a_missed_jump() {
    let course = generated_course(12345, CourseFamily::Straight, 0);
    let mut environment = ParkourEnvironment::new(
        &course,
        resources(),
        EpisodeConfig {
            fall_below_y: 60.0,
            ..EpisodeConfig::default()
        },
    )
    .unwrap();
    let initial = environment.reset();
    assert_eq!(initial.position, course.spawn.position);
    let landed = run_gap_script(&mut environment, true);
    assert_eq!(landed.last().unwrap().status, EpisodeStatus::Success);
    assert_eq!(environment.reset(), initial);
    assert_eq!(run_gap_script(&mut environment, true), landed);
    environment.reset();
    let missed = run_gap_script(&mut environment, false);
    assert_eq!(
        missed.last().unwrap().status,
        EpisodeStatus::Failure(Failure::Fell)
    );
    println!(
        "straight landed at tick {} and fell without jumping at tick {}",
        landed.last().unwrap().observation.tick,
        missed.last().unwrap().observation.tick
    );
}

#[test]
fn diagonal_course_supports_a_steered_gap_landing() {
    let course = generated_course(78, CourseFamily::Diagonal, 1);
    let mut environment =
        ParkourEnvironment::new(&course, resources(), EpisodeConfig::default()).unwrap();
    let x = course.goal.min.x;
    let yaw = if x > 0 { -15.0 } else { 15.0 };
    for tick in 1..=24 {
        let step = environment
            .step(PlayerAction {
                forward: tick >= 3,
                sprint: tick >= 6,
                jump: tick == 9,
                yaw: Some(yaw),
                ..PlayerAction::default()
            })
            .unwrap();
        if step.status == EpisodeStatus::Success {
            assert!(step.observation.grounded);
            let support = step.observation.supporting_block.unwrap();
            assert!((x..=x + 1).contains(&support.x));
            assert!((4..=5).contains(&support.z));
            assert!((step.observation.position[0] - course.spawn.position[0]).abs() > 0.5);
            println!("diagonal landed at tick {tick} on {support:?}");
            return;
        }
        assert_eq!(step.status, EpisodeStatus::Running);
    }
    panic!("diagonal route did not reach the goal");
}

#[test]
fn sequence_course_supports_an_intermediate_landing() {
    let course = generated_course(19, CourseFamily::Sequence, 0);
    let mut environment =
        ParkourEnvironment::new(&course, resources(), EpisodeConfig::default()).unwrap();
    for tick in 1..=24 {
        let step = environment
            .step(PlayerAction {
                forward: tick >= 3,
                sprint: tick >= 6,
                jump: tick == 9,
                ..PlayerAction::default()
            })
            .unwrap();
        assert_eq!(step.status, EpisodeStatus::Running);
        if tick == 9 {
            assert!(!step.observation.grounded && step.observation.position[1] > 64.0);
        }
        if tick > 9 && step.observation.grounded {
            let support = step.observation.supporting_block.unwrap();
            assert!(matches!(
                support,
                BlockPos {
                    x: 0,
                    y: 63,
                    z: 4..=5
                }
            ));
            assert!(support.z < course.goal.min.z);
            println!("sequence landed at tick {tick} on {support:?}");
            return;
        }
    }
    panic!("sequence route did not reach the intermediate platform");
}
