use super::{fixture, resources, run_gap_script};
use horizon_parkour_rl::{
    environment::{EpisodeStatus, ParkourEnvironment, PlayerAction},
    generator::{CourseFamily, GeneratorConfig, generate_course},
    reachability::{Frame, ReachabilityError, SearchConfig, Witness, search},
};
use std::fs::File;

#[test]
fn known_single_jumps_yield_repeatable_saved_witnesses() {
    for id in ["two-platform-gap", "diagonal-jump"] {
        let course = fixture(id);
        let mut config = SearchConfig::single_jump(&course, 128.try_into().unwrap(), 20261106);
        config.world_seed = -17;
        let result = search(&course, resources(), config).unwrap();
        assert_eq!(result, search(&course, resources(), config).unwrap());
        let witness = result.witness.unwrap_or_else(|| panic!("unresolved: {id}"));
        assert_eq!(witness.attempt, result.attempts);
        let last = witness.frames.last().unwrap().result;
        assert_eq!(last.status, EpisodeStatus::Success);
        assert_eq!(last.observation.tick as usize, witness.frames.len());
        assert!(last.observation.grounded);
        let support = last.observation.supporting_block.unwrap();
        assert_eq!(support.y, course.goal.min.y);
        assert!((course.goal.min.x..=course.goal.max.x).contains(&support.x));
        assert!((course.goal.min.z..=course.goal.max.z).contains(&support.z));

        let file = tempfile::NamedTempFile::new().unwrap();
        serde_json::to_writer(file.as_file(), &witness).unwrap();
        let saved: Witness = serde_json::from_reader(File::open(file.path()).unwrap()).unwrap();
        assert_eq!(saved, witness);
        saved.replay(resources()).unwrap();

        let mut direct =
            ParkourEnvironment::with_seed(&course, resources(), config.episode, config.world_seed)
                .unwrap();
        assert_eq!(direct.reset(), saved.initial);
        for frame in saved.frames {
            assert_eq!(direct.step(frame.action).unwrap(), frame.result);
        }
    }
}

#[test]
fn seeded_search_repeats_a_witness_after_failed_attempts() {
    let course = generate_course(34, &GeneratorConfig::new(CourseFamily::Diagonal)).unwrap();
    let mut config = SearchConfig::single_jump(&course, 128.try_into().unwrap(), 20261106);
    let result = search(&course, resources(), config).unwrap();
    assert!(result.witness.is_some());
    assert_eq!(result, search(&course, resources(), config).unwrap());

    let smaller_budget = result.attempts - 1;
    config.attempt_budget = smaller_budget.try_into().unwrap();
    let unresolved = search(&course, resources(), config).unwrap();
    assert_eq!(unresolved.attempts, smaller_budget);
    assert!(unresolved.witness.is_none());
}

#[test]
fn overflight_and_timeouts_exhaust_the_attempt_budget() {
    let mut course = fixture("two-platform-gap");
    course.goal.max.z = 4;
    let mut config = SearchConfig::single_jump(&course, 1.try_into().unwrap(), 20261106);
    config.episode.max_ticks = 20;
    let mut direct = ParkourEnvironment::new(&course, resources(), config.episode).unwrap();
    let overflight = run_gap_script(&mut direct, true);
    let last = overflight.last().unwrap();
    assert!(last.observation.grounded);
    assert_eq!(last.observation.supporting_block.unwrap().z, 5);
    assert_eq!(last.status, EpisodeStatus::Truncated);
    let result = search(&course, resources(), config).unwrap();
    assert_eq!(result.attempts, 1);
    assert!(result.witness.is_none());

    config.episode.max_ticks = 2;
    config.attempt_budget = 5.try_into().unwrap();
    let result = search(&course, resources(), config).unwrap();
    assert_eq!(result.attempts, 5);
    assert!(result.witness.is_none());
}

#[test]
fn replay_rejects_incomplete_false_or_post_terminal_traces() {
    let course = fixture("two-platform-gap");
    let config = SearchConfig::single_jump(&course, 1.try_into().unwrap(), 20261106);
    let witness = search(&course, resources(), config)
        .unwrap()
        .witness
        .unwrap();

    let mut incomplete = witness.clone();
    incomplete.frames.pop();
    assert!(matches!(
        incomplete.replay(resources()),
        Err(ReachabilityError::ReplayMismatch(
            "no terminal goal landing"
        ))
    ));

    let mut extra = witness.clone();
    extra.frames.push(*witness.frames.last().unwrap());
    assert!(matches!(
        extra.replay(resources()),
        Err(ReachabilityError::ReplayMismatch(
            "recorded tick trace changed"
        ))
    ));

    let mut failed = witness;
    let mut direct = ParkourEnvironment::new(&course, resources(), config.episode).unwrap();
    failed.frames = run_gap_script(&mut direct, false)
        .into_iter()
        .enumerate()
        .map(|(index, result)| Frame {
            action: PlayerAction {
                forward: index >= 2,
                sprint: index >= 5,
                ..PlayerAction::default()
            },
            result,
        })
        .collect();
    assert!(matches!(
        failed.frames.last().unwrap().result.status,
        EpisodeStatus::Failure(_)
    ));
    assert!(matches!(
        failed.replay(resources()),
        Err(ReachabilityError::ReplayMismatch(
            "no terminal goal landing"
        ))
    ));
    failed.frames.last_mut().unwrap().result.status = EpisodeStatus::Success;
    assert!(matches!(
        failed.replay(resources()),
        Err(ReachabilityError::ReplayMismatch(
            "recorded tick trace changed"
        ))
    ));
}

#[test]
fn creative_export_replays_on_its_original_geometry() {
    use horizon_parkour_rl::course::{BlockPos, Course};

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/evidence/m8a");
    let course = Course::load(path.join("sky-gap.json")).unwrap();
    let witness: Witness =
        serde_json::from_reader(File::open(path.join("sky-gap-witness.json")).unwrap()).unwrap();
    assert_eq!(course, witness.course);
    assert_eq!(course.blocks.len(), 19);
    assert!(
        course
            .blocks
            .iter()
            .all(|block| !matches!(block.position.z, 16 | 17))
    );
    assert_eq!(course.spawn.position, [-26.5, 101.0, 12.5]);
    assert_eq!((course.spawn.yaw, course.spawn.pitch), (5.0, 8.0));
    let target = BlockPos {
        x: -27,
        y: 101,
        z: 18,
    };
    assert_eq!((course.goal.min, course.goal.max), (target, target));

    let mut environment = ParkourEnvironment::with_seed(
        &course,
        resources(),
        witness.search.episode,
        witness.search.world_seed,
    )
    .unwrap();
    let reset = environment.reset();
    assert_eq!(reset, witness.initial);
    assert_eq!(reset.position, course.spawn.position);
    assert_eq!(reset.yaw, 5.0);
    assert_eq!(reset.goal_offset, [0.0, 1.0, 6.0]);
    for frame in &witness.frames {
        assert_eq!(environment.step(frame.action).unwrap(), frame.result);
    }
    assert_eq!(
        witness.frames[1].result.observation.supporting_block,
        Some(BlockPos {
            x: -27,
            y: 100,
            z: 12
        })
    );
    let crossing = witness.frames[18].result.observation;
    assert!((16.0..18.0).contains(&crossing.position[2]));
    assert!(crossing.supporting_block.is_none());

    let landing = witness.frames.last().unwrap().result;
    assert_eq!(landing.status, EpisodeStatus::Success);
    assert_eq!(landing.observation.tick, 24);
    assert_eq!(landing.observation.supporting_block, Some(target));
    let [x, y, z] = landing.observation.position;
    assert!((-27.0..-26.0).contains(&x) && (18.0..19.0).contains(&z));
    assert_eq!(y, 102.0);
}
