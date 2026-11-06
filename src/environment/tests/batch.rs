use super::{validation::MovementState, *};

fn snapshot(env: &ParkourEnvironment<'_>) -> (Observation, EpisodeStatus, MovementState) {
    (
        env.observe(),
        env.status,
        MovementState::capture(&env.player, &env.world),
    )
}

#[test]
fn batches_match_individual_steps_over_long_interleaved_trajectories() {
    let resources = resources();
    let flat = course("flat-platform");
    let spec = EnvironmentSpec {
        course: &flat,
        config: EpisodeConfig {
            max_ticks: 512,
            ..Default::default()
        },
        world_seed: 42,
    };
    let specs = [
        spec,
        spec,
        EnvironmentSpec {
            world_seed: -9,
            ..spec
        },
        spec,
    ];
    let mut batch = ParkourEnvironmentSet::new(&resources, &specs).unwrap();
    let mut individual = ParkourEnvironmentSet::new(&resources, &specs).unwrap();

    for replay in 0..3 {
        for id in 0..specs.len() {
            assert_eq!(batch.reset(id).unwrap(), individual.reset(id).unwrap());
        }
        for round in 0..512 {
            if round == 137 {
                assert_eq!(batch.reset(3).unwrap(), individual.reset(3).unwrap());
            }
            if round == 271 {
                assert_eq!(
                    batch.step(3, PlayerAction::default()).unwrap(),
                    individual.step(3, PlayerAction::default()).unwrap()
                );
            }
            let jump_and_steer = PlayerAction {
                jump: round == 2 || round >= 32,
                forward: (3..6).contains(&round),
                yaw: (round == 3).then_some(-90.0),
                ..Default::default()
            };
            let actions = [
                jump_and_steer,
                jump_and_steer,
                PlayerAction {
                    right: (3..6).contains(&round),
                    sneak: (3..6).contains(&round),
                    yaw: (round == 128).then_some(135.0),
                    ..Default::default()
                },
                PlayerAction {
                    jump: round % 17 == 2,
                    ..Default::default()
                },
            ];
            let results = batch.step_batch(&actions).unwrap();
            assert_eq!(results.len(), specs.len());
            assert_eq!(
                snapshot(&batch.environments[0]),
                snapshot(&batch.environments[1])
            );
            assert_eq!(results[0], results[1]);
            for (id, action) in actions.into_iter().enumerate().rev() {
                assert_eq!(
                    results[id],
                    individual.step(id, action).unwrap(),
                    "replay {replay}, round {round}, slot {id}"
                );
                assert_eq!(
                    snapshot(&batch.environments[id]),
                    snapshot(&individual.environments[id]),
                    "replay {replay}, round {round}, slot {id}"
                );
            }
            if round == 5 {
                assert_ne!(
                    results[0].observation.position,
                    results[2].observation.position
                );
            }
            if round == 511 {
                assert_eq!(results[0].status, EpisodeStatus::Truncated);
                assert_eq!(results[2].status, EpisodeStatus::Truncated);
                assert_eq!(results[3].status, EpisodeStatus::Running);
                assert_eq!(results[3].observation.tick, 376);
            }
        }
    }
}

#[test]
fn invalid_count_and_yaw_leave_all_slots_unchanged() {
    let resources = resources();
    let flat = course("flat-platform");
    let spec = EnvironmentSpec {
        course: &flat,
        config: EpisodeConfig::default(),
        world_seed: 42,
    };
    let idle = PlayerAction::default();
    let mut empty = ParkourEnvironmentSet::new(&resources, &[]).unwrap();
    assert!(empty.step_batch(&[]).unwrap().is_empty());
    assert!(matches!(
        empty.step_batch(&[idle]),
        Err(BatchError::ActionCount {
            expected: 0,
            actual: 1
        })
    ));
    let mut set = ParkourEnvironmentSet::new(&resources, &[spec; 3]).unwrap();
    set.step_batch(&[idle; 3]).unwrap();
    let before: Vec<_> = set.environments.iter().map(snapshot).collect();
    for actual in [0, 2, 4] {
        assert!(matches!(
            set.step_batch(&[idle; 4][..actual]),
            Err(BatchError::ActionCount { expected: 3, actual: size }) if size == actual
        ));
        assert!(
            set.environments
                .iter()
                .zip(&before)
                .all(|(env, saved)| snapshot(env) == *saved)
        );
    }
    for yaw in [f32::NAN, f32::INFINITY, -181.0, 180.0] {
        let turning = PlayerAction {
            yaw: Some(-180.0),
            forward: true,
            ..idle
        };
        let invalid = PlayerAction {
            yaw: Some(yaw),
            ..idle
        };
        assert!(matches!(
            set.step_batch(&[turning, turning, invalid]),
            Err(BatchError::Rejected {
                env_id: 2,
                source: EnvironmentError::InvalidYaw
            })
        ));
        assert!(
            set.environments
                .iter()
                .zip(&before)
                .all(|(env, saved)| snapshot(env) == *saved)
        );
    }
    let result = set.step_batch(&[idle; 3]).unwrap();
    assert!(result.iter().all(|step| step.observation.tick == 2));
}

#[test]
fn every_finished_outcome_rejects_the_whole_batch_until_explicit_reset() {
    let resources = resources();
    let gap = course("two-platform-gap");
    let flat = course("flat-platform");
    let live = EnvironmentSpec {
        course: &flat,
        config: EpisodeConfig::default(),
        world_seed: 42,
    };
    for (last_tick, status) in [
        (20, EpisodeStatus::Success),
        (21, EpisodeStatus::Failure(Failure::Fell)),
        (1, EpisodeStatus::Truncated),
    ] {
        let ending = EnvironmentSpec {
            course: &gap,
            config: EpisodeConfig {
                max_ticks: last_tick,
                fall_below_y: 60.0,
            },
            ..live
        };
        let mut set = ParkourEnvironmentSet::new(&resources, &[live, ending, live]).unwrap();
        for index in 0..last_tick {
            let mut action = gap_action(index);
            action.jump &= status == EpisodeStatus::Success;
            let results = set
                .step_batch(&[PlayerAction::default(), action, PlayerAction::default()])
                .unwrap();
            assert_eq!(
                results[1].status,
                if index + 1 == last_tick {
                    status
                } else {
                    EpisodeStatus::Running
                }
            );
        }
        let before: Vec<_> = set.environments.iter().map(snapshot).collect();
        assert!(matches!(
            set.step_batch(&[PlayerAction::default(); 3]),
            Err(BatchError::Rejected { env_id: 1, source: EnvironmentError::EpisodeFinished(actual) }) if actual == status
        ));
        assert!(
            set.environments
                .iter()
                .zip(&before)
                .all(|(env, saved)| snapshot(env) == *saved)
        );
        assert_eq!(set.reset(1).unwrap().tick, 0);
        assert_eq!(snapshot(&set.environments[0]), before[0]);
        assert_eq!(snapshot(&set.environments[2]), before[2]);
        let results = set.step_batch(&[PlayerAction::default(); 3]).unwrap();
        assert_eq!(
            results
                .iter()
                .map(|step| step.observation.tick)
                .collect::<Vec<_>>(),
            [last_tick + 1, 1, last_tick + 1]
        );
    }
}

#[test]
fn seeded_reset_replaces_only_the_selected_world_rng_snapshot() {
    use horizon_core::random::RandomSource;

    let resources = resources();
    let flat = course("flat-platform");
    let spec = EnvironmentSpec {
        course: &flat,
        config: EpisodeConfig::default(),
        world_seed: 42,
    };
    let mut set = ParkourEnvironmentSet::new(&resources, &[spec; 2]).unwrap();
    set.step_batch(&[PlayerAction::default(); 2]).unwrap();
    let other = snapshot(&set.environments[1]);
    let expected = ParkourEnvironment::with_seed(&flat, &resources, spec.config, -17).unwrap();
    assert_eq!(set.reset_seeded(0, -17).unwrap(), expected.observe());
    assert_eq!(snapshot(&set.environments[0]), snapshot(&expected));
    assert_eq!(snapshot(&set.environments[1]), other);
    set.environments[0].world.random.next_long();
    set.step(0, PlayerAction::default()).unwrap();
    assert_eq!(set.reset(0).unwrap(), expected.observe());
    assert_eq!(snapshot(&set.environments[0]), snapshot(&expected));
}
