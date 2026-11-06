use super::{validation::MovementState, *};

type ActionScript = fn(u32) -> PlayerAction;

fn miss_gap(index: u32) -> PlayerAction {
    PlayerAction {
        jump: false,
        ..gap_action(index)
    }
}

fn jump_in_place(index: u32) -> PlayerAction {
    PlayerAction {
        jump: index >= 2,
        ..PlayerAction::default()
    }
}

fn native_state(environment: &ParkourEnvironment<'_>) -> MovementState {
    MovementState::capture(&environment.player, &environment.world)
}

#[test]
fn interleaving_and_step_order_match_isolated_episodes() {
    let resources = resources();
    let gap = course("two-platform-gap");
    let flat = course("flat-platform");
    let diagonal = course("diagonal-jump");
    let sequence = course("platform-sequence");
    let config = EpisodeConfig {
        max_ticks: 32,
        fall_below_y: 60.0,
    };
    let gap_spec = EnvironmentSpec {
        course: &gap,
        config,
        world_seed: 42,
    };
    // The first two slots repeat the same initial conditions and actions.
    // The miss and flat slots apply identical inputs at the same spawn, but
    // encounter different blocks where the gap begins.
    let scenarios: [(EnvironmentSpec<'_>, ActionScript); 6] = [
        (gap_spec, gap_action),
        (gap_spec, gap_action),
        (
            EnvironmentSpec {
                world_seed: -9,
                ..gap_spec
            },
            miss_gap,
        ),
        (
            EnvironmentSpec {
                course: &flat,
                ..gap_spec
            },
            miss_gap,
        ),
        (
            EnvironmentSpec {
                course: &diagonal,
                config: EpisodeConfig {
                    max_ticks: 29,
                    ..config
                },
                ..gap_spec
            },
            jump_in_place,
        ),
        (
            EnvironmentSpec {
                course: &sequence,
                ..gap_spec
            },
            gap_action,
        ),
    ];
    let isolated: Vec<_> = scenarios
        .iter()
        .map(|(spec, action)| {
            let mut env = ParkourEnvironment::with_seed(
                spec.course,
                &resources,
                spec.config,
                spec.world_seed,
            )
            .unwrap();
            let initial = (env.reset(), native_state(&env));
            let mut trace = Vec::new();
            for index in 0..spec.config.max_ticks {
                let step = env.step(action(index)).unwrap();
                trace.push((step, native_state(&env)));
                if step.status != EpisodeStatus::Running {
                    break;
                }
            }
            (initial, trace)
        })
        .collect();
    assert_eq!(isolated[0], isolated[1]);
    assert_eq!(
        isolated[0].1.last().unwrap().0.status,
        EpisodeStatus::Success
    );
    assert_eq!(
        isolated[2].1.last().unwrap().0.status,
        EpisodeStatus::Failure(Failure::Fell)
    );
    assert_eq!(isolated[2].0.0.position, isolated[3].0.0.position);
    assert!(
        isolated[2]
            .1
            .iter()
            .zip(&isolated[3].1)
            .any(|((gap, _), (flat, _))| !gap.observation.grounded && flat.observation.grounded)
    );
    assert_eq!(isolated[4].0.0.yaw, -45.0);
    assert_eq!(
        isolated[4].1.last().unwrap().0.status,
        EpisodeStatus::Truncated
    );

    for count in [1, 16, 128] {
        let specs: Vec<_> = scenarios
            .iter()
            .map(|(spec, _)| *spec)
            .cycle()
            .take(count)
            .collect();
        for reverse in [false, true] {
            let mut set = ParkourEnvironmentSet::new(&resources, &specs).unwrap();
            let world_revisions: Vec<_> = set
                .environments
                .iter()
                .map(|env| (env.world.revision, env.world.chunks.membership_revision()))
                .collect();
            let mut progress = vec![0; count];
            for round in 0..96 {
                for slot in 0..count {
                    let id = if reverse { count - 1 - slot } else { slot };
                    let scenario = id % scenarios.len();
                    let ((initial, initial_native), trace) = &isolated[scenario];
                    let index = &mut progress[id];
                    if *index == trace.len() {
                        let status = trace.last().unwrap().0.status;
                        assert!(matches!(
                            set.step(id, PlayerAction::default()),
                            Err(EnvironmentError::EpisodeFinished(actual)) if actual == status
                        ));
                        *index = 0;
                    }
                    if *index == 0 {
                        assert_eq!(
                            set.reset(id).unwrap(),
                            *initial,
                            "reset slot {id}, round {round}"
                        );
                        assert_eq!(native_state(&set.environments[id]), *initial_native);
                    }
                    let action = scenarios[scenario].1(*index as u32);
                    let step = set.step(id, action).unwrap();
                    let env = &set.environments[id];
                    assert_eq!(
                        (step, native_state(env)),
                        trace[*index],
                        "count {count}, reverse {reverse}, slot {id}, round {round}"
                    );
                    assert_eq!(
                        (env.world.revision, env.world.chunks.membership_revision()),
                        world_revisions[id]
                    );
                    *index += 1;
                }
            }
        }
    }
}

#[test]
fn resetting_one_slot_preserves_the_others_rng_and_in_progress_episode() {
    let resources = resources();
    let flat = course("flat-platform");
    let first = EnvironmentSpec {
        course: &flat,
        config: EpisodeConfig::default(),
        world_seed: 42,
    };
    let second = EnvironmentSpec {
        world_seed: -9,
        ..first
    };
    let mut set = ParkourEnvironmentSet::new(&resources, &[first, second]).unwrap();
    let mut expected_first = LegacyRandom::new(first.world_seed);
    let mut expected_second = LegacyRandom::new(second.world_seed);
    assert_ne!(expected_first.state(), expected_second.state());

    let initial = set.reset(0).unwrap();
    // Stone and air need no random draws in these scripts. Advance both native
    // streams explicitly, leaving the second stream with a cached Gaussian.
    assert_eq!(
        set.environments[0].world.random.next_long(),
        expected_first.next_long()
    );
    assert_eq!(
        set.environments[1].world.random.next_gaussian().to_bits(),
        expected_second.next_gaussian().to_bits()
    );
    set.step(
        0,
        PlayerAction {
            yaw: Some(90.0),
            ..Default::default()
        },
    )
    .unwrap();
    let other_step = set
        .step(
            1,
            PlayerAction {
                forward: true,
                ..Default::default()
            },
        )
        .unwrap();
    let other_state = native_state(&set.environments[1]);

    assert!(matches!(
        set.reset(2),
        Err(EnvironmentError::UnknownEnvironment(2))
    ));
    assert!(matches!(
        set.step(2, PlayerAction::default()),
        Err(EnvironmentError::UnknownEnvironment(2))
    ));
    assert_eq!(set.reset(0).unwrap(), initial);
    assert_eq!(set.environments[1].observe(), other_step.observation);
    assert_eq!(native_state(&set.environments[1]), other_state);
    assert_eq!(
        set.environments[1].world.random.next_gaussian().to_bits(),
        expected_second.next_gaussian().to_bits()
    );
    assert_eq!(
        set.environments[1].world.random.next_long(),
        expected_second.next_long()
    );

    for (id, spec) in [(0, first), (1, second)] {
        set.reset(id).unwrap();
        let mut seeded = LegacyRandom::new(spec.world_seed);
        let actual = &mut set.environments[id].world.random;
        assert_eq!(actual.state(), seeded.state());
        for _ in 0..2 {
            assert_eq!(
                actual.next_gaussian().to_bits(),
                seeded.next_gaussian().to_bits()
            );
        }
    }
}
