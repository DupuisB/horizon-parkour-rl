use super::*;
use crate::{
    best_files::Evaluation,
    course::{BlockPos, Course, Route},
};

fn selected_studio(source: Source, route: bool) -> Studio {
    let entry = Entry {
        source,
        name: "six-jump".into(),
    };
    let mut course = Course::from_json(include_str!("six-jump.json")).unwrap();
    if route {
        course.route = Some(Route {
            version: 1,
            targets: vec![BlockPos { x: 0, y: 63, z: 4 }],
        });
        course.validate().unwrap();
    }
    let destination = crate::parkour_library::draft(&course, (-64, 384));
    Studio {
        page: Page::Training,
        creative: true,
        owner: Some(7),
        selected: Some(entry.clone()),
        detail: Some(Arc::new(Detail {
            entry,
            course,
            digest: "a".repeat(64),
            destination,
            offset: [0; 3],
        })),
        ..Studio::default()
    }
}

fn controls(rows: &[Row]) -> impl Iterator<Item = &Control> {
    rows.iter().filter_map(|row| match row {
        Row::Controls(control, _) => Some(control),
        _ => None,
    })
}

#[test]
fn every_mode_is_reachable_through_each_version_selector() {
    let mut studio = selected_studio(Source::BuiltIn, true);
    assert_eq!(studio.profile, Profile::DEFAULT);
    studio.go(Page::EnvironmentVersions);
    for component in [Component::Action, Component::Observation, Component::Reward] {
        for definition in definitions() {
            let previous = studio.profile;
            let value = component.value(definition);
            studio.activate(Action::Page(Page::Version(component)));
            let choices = studio.rows();
            let select = controls(&choices)
                .find(|control| control.label == value.label())
                .unwrap();
            studio.activate(select.action.clone().unwrap());
            assert_eq!(studio.profile, previous);
            let combinations = studio.rows();
            assert!(
                controls(&combinations).all(|control| match &control.action {
                    Some(Action::Profile(profile)) => value.matches(profile.definition()),
                    _ => false,
                })
            );
            let use_profile = controls(&combinations)
                .filter_map(|control| control.action.clone())
                .find(|action| *action == Action::Profile(definition.profile()))
                .unwrap();
            studio.activate(use_profile);
            assert_eq!(studio.profile, definition.profile());
            assert_eq!(studio.page, Page::EnvironmentVersions);
        }
    }
}

#[test]
fn ineligible_versions_and_foreign_profiles_leave_the_selection_valid() {
    let mut studio = selected_studio(Source::Owned, false);
    studio.go(Page::TrainingMode);
    let modes = studio.rows();
    let guided = definitions()
        .iter()
        .find(|def| def.label == "Guided G1")
        .unwrap();
    for name in ["Guided G0", "Guided G1", "Guided G2", "Staged S1"] {
        let row = controls(&modes)
            .find(|control| control.label == name)
            .unwrap();
        assert!(row.action.is_none());
    }
    studio.activate(Action::Profile(guided.profile()));
    assert_eq!(studio.profile, Profile::DEFAULT);
    for value in ["guided_potential_v1", "ordered_landing_v2", "staged_v1"] {
        let choices = studio.version_choices(Component::Reward);
        assert!(
            controls(&choices)
                .find(|control| control.label == value)
                .unwrap()
                .action
                .is_none()
        );
    }

    studio.go(Page::Combinations(Version::Reward("goal_potential_v1")));
    studio.activate(Action::Profile(guided.profile()));
    assert_eq!(studio.profile, Profile::DEFAULT);
    studio.go(Page::TrainingMode);
    let autonomous = definitions()
        .iter()
        .find(|def| def.label == "Autonomous A0")
        .unwrap();
    studio.activate(Action::Profile(autonomous.profile()));
    assert_eq!(studio.profile, autonomous.profile());
    studio.select(Entry {
        source: Source::Import,
        name: "another".into(),
    });
    assert_eq!(studio.profile, Profile::DEFAULT);
    assert!(studio.detail.is_none());

    let mut studio = selected_studio(Source::Owned, true);
    studio.go(Page::TrainingMode);
    studio.activate(Action::Profile(guided.profile()));
    assert_eq!(studio.profile, guided.profile());
    studio.reset_world(Some(NativeWorldEpoch::new(8)));
    assert_eq!(studio.profile, Profile::DEFAULT);
    assert!(studio.detail.is_none() && studio.confirm.is_none());
    assert_eq!(studio.page, Page::Home);
}

#[test]
fn confirmation_lists_and_dispatches_the_selected_effective_configuration() {
    let mut studio = selected_studio(Source::Owned, true);
    let guided = definitions()
        .iter()
        .find(|def| def.label == "Guided G2")
        .unwrap();
    studio.activate(Action::Profile(guided.profile()));
    studio.duration = 2;
    studio.activate(studio.training_primary().unwrap().action.unwrap());
    let rows = studio.rows();
    let displayed = rows
        .iter()
        .filter_map(|row| match row {
            Row::Heading(line) | Row::Text(line) => Some(line.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    for text in [
        "six-jump · Guided G2",
        "180 seconds · 600 ticks per episode",
        "Action v7",
        "Observation v6",
        "ordered_landing_v2",
        "guided_parkour_v1",
        "sb3_ppo_full_map_v2",
        "scored_deadline_v1",
        "Source SHA-256",
    ] {
        assert!(displayed.contains(text), "missing {text} in {displayed}");
    }
    studio.activate(studio.primary().unwrap().action.unwrap());
    assert!(matches!(studio.take_request(),
        Some(Request::Start(entry, digest, profile, 180, _)) if entry.name == "six-jump"
            && digest == "a".repeat(64) && profile == guided.profile()));

    let mut studio = selected_studio(Source::Owned, true);
    let staged = definitions()
        .iter()
        .find(|def| def.label == "Staged S1")
        .unwrap();
    studio.activate(Action::Profile(staged.profile()));
    studio.duration = 4;
    studio.activate(studio.training_primary().unwrap().action.unwrap());
    let rows = studio.rows();
    let displayed = rows
        .iter()
        .filter_map(|row| match row {
            Row::Heading(line) | Row::Text(line) => Some(line.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    for text in [
        "six-jump · Staged S1",
        "Unlimited (until stopped) · 80 ticks per stage",
        "Action v7",
        "Observation v7",
        "staged_v1",
        "staged_parkour_v1",
        "sb3_ppo_staged_v1",
        "scored_deadline_v1",
        "Source SHA-256",
    ] {
        assert!(displayed.contains(text), "missing {text} in {displayed}");
    }
    studio.activate(studio.primary().unwrap().action.unwrap());
    assert!(matches!(studio.take_request(),
        Some(Request::Start(entry, digest, profile, 0, _)) if entry.name == "six-jump"
            && digest == "a".repeat(64) && profile == staged.profile()));
}

#[test]
fn status_displays_the_archived_run_instead_of_the_next_selection() {
    let mut studio = selected_studio(Source::Owned, true);
    let mut run = running();
    run.effective = vec![
        "Task autonomous_parkour_v1".into(),
        "Reward goal_potential_v1".into(),
    ];
    studio.training_view = Some(run);
    assert_eq!(studio.profile, Profile::DEFAULT);
    let rows = studio.archived_config_rows();
    assert!(
        rows.iter()
            .any(|row| matches!(row, Row::Text(line) if line == "Reward goal_potential_v1"))
    );
    assert!(
        !rows
            .iter()
            .any(|row| matches!(row, Row::Text(line) if line.contains("ordered_landing_v2")))
    );
    assert!(studio.setup_detail().is_none());
}

#[test]
fn effective_config_screen_rejects_a_changed_projection_with_the_original_digest() {
    use crate::{
        archived_config::UNAVAILABLE, best_files::parkour_replay_tests::studio_archive_rows,
    };

    for (task, reward, profile, obs) in [
        (
            "guided_parkour_v1",
            "guided_potential_v1",
            "Guided G1",
            "Observation v6",
        ),
        (
            "autonomous_parkour_v1",
            "goal_potential_v1",
            "Autonomous A1",
            "Observation v6",
        ),
        (
            "staged_parkour_v1",
            "staged_v1",
            "Staged S1",
            "Observation v7",
        ),
    ] {
        let (verified, tampered) = studio_archive_rows(task, reward);
        let render = |effective| {
            let mut studio = selected_studio(Source::Owned, true);
            studio.training_view = Some(TrainingView {
                effective,
                ..running()
            });
            studio
                .archived_config_rows()
                .into_iter()
                .filter_map(|row| match row {
                    Row::Text(line) => Some(line),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let rows = render(verified);
        assert!(
            rows.iter()
                .any(|row| row == "Verified archived configuration")
        );
        assert!(rows.iter().any(|row| row == profile));
        assert!(rows.iter().any(|row| row.contains(obs)));
        assert!(rows.iter().any(|row| row == "Config SHA-256"));
        assert_eq!(render(tampered), ["current-run", UNAVAILABLE]);
    }
}

fn running() -> TrainingView {
    TrainingView {
        run: "current-run".into(),
        course: "six-jump".into(),
        profile_id: Some("S1"),
        profile_label: Some("Staged S1"),
        status: "running".into(),
        stale: false,
        elapsed_seconds: Some(125.0),
        applied_ticks: Some(2100),
        optimized_ticks: Some(2048),
        native_successes: Some(0),
        episodes: Some(8),
        mean_reward: Some(3.5),
        max_progress: Some(0.6),
        target_count: Some(3),
        landed_rates: vec![Some(1.0), Some(0.5), Some(0.0)],
        effective: vec![],
        evaluation: Some(Evaluation {
            trained_ticks: 2048,
            sampled_success_rate: 0.75,
            greedy_success_rate: 0.25,
            best_attempt_landed: Some(2),
        }),
        previous_evaluation: Some(Evaluation {
            trained_ticks: 1024,
            sampled_success_rate: 0.50,
            greedy_success_rate: 0.50,
            best_attempt_landed: Some(1),
        }),
        ..TrainingView::default()
    }
}

fn best(run: &str, cursor: Option<(u32, u32)>) -> ReplayView {
    ReplayView {
        source: "Best",
        run: Some(run.into()),
        course: Some("six-jump".into()),
        recording: None,
        model_ticks: None,
        state: if cursor.is_some() {
            "Playing"
        } else {
            "Waiting"
        },
        cursor,
        outcome: Some(Status::Fell),
    }
}

#[test]
fn training_attempts_and_evaluation_change_stay_separate() {
    let run = running();
    assert_eq!(native_finishes(&run), "No finishes in 8 training attempts");
    assert_eq!(
        evaluation_change(&run).as_deref(),
        Some("Since 1024 ticks · sampled +25.0 pts · greedy -25.0 pts")
    );
}

#[test]
fn training_only_watches_a_verified_best_from_its_own_run() {
    let mut studio = Studio {
        training_view: Some(running()),
        replay_view: Some(best("another-run", Some((0, 20)))),
        ..Studio::default()
    };
    assert!(matches!(
        studio.training_primary().unwrap().action,
        Some(Action::Request(Request::Replay("best", _)))
    ));
    studio.replay_view = Some(best("current-run", None));
    assert!(studio.training_primary().unwrap().action.is_none());
    studio.replay_view = Some(best("current-run", Some((0, 20))));
    assert!(matches!(
        studio.training_primary().unwrap().action,
        Some(Action::Watch)
    ));
}

#[test]
fn replay_browser_waits_for_verified_playback_before_leaving_menu() {
    let mut studio = Studio::default();
    assert!(matches!(
        studio.replay_primary().unwrap().action,
        Some(Action::Request(Request::Replay("best", _)))
    ));
    studio.replay_view = Some(best("current-run", None));
    assert!(studio.replay_primary().unwrap().action.is_none());
    studio.replay_view = Some(best("current-run", Some((0, 20))));
    assert!(matches!(
        studio.replay_primary().unwrap().action,
        Some(Action::Watch)
    ));
}

#[test]
fn training_and_replays_surface_active_and_background_runs_without_verbose_prose() {
    let mut studio = selected_studio(Source::Owned, true);
    studio.training_view = Some(running());
    studio.background_run = Some(TrainingView {
        run: "bg-run".into(),
        course: "ceiling-two-jump".into(),
        profile_id: Some("A1"),
        profile_label: Some("Autonomous A1"),
        origin: Some("Background"),
        status: "running".into(),
        elapsed_seconds: Some(45.0),
        optimized_ticks: Some(512),
        native_successes: Some(1),
        episodes: Some(10),
        ..TrainingView::default()
    });
    studio.runs = vec![
        StudioRun {
            id: "bg-run".into(),
            course: "ceiling-two-jump".into(),
            status: "running",
            active: true,
            elapsed_seconds: Some(45.0),
            env_ticks: Some(512),
            snapshots: vec![],
        },
        StudioRun {
            id: "old-run".into(),
            course: "six-jump".into(),
            status: "stopped",
            active: false,
            elapsed_seconds: Some(60.0),
            env_ticks: Some(1024),
            snapshots: vec![],
        },
    ];

    let train_rows = studio.training_rows();
    let train_text = train_rows
        .iter()
        .filter_map(|row| match row {
            Row::Heading(line) | Row::Text(line) => Some(line.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(train_text.contains("[RUNNING] six-jump · S1"));
    assert!(train_text.contains("Mean +3.50 · Max 60%"));
    assert!(train_text.contains("Landed  100/50/0%"));
    assert!(train_text.contains("Best 2/3"));
    assert!(train_text.contains("Background run"));

    let replay_rows = studio.replay_rows();
    let replay_controls = replay_rows
        .iter()
        .flat_map(|row| match row {
            Row::Controls(left, right) => [
                Some(left.label.as_str()),
                right.as_ref().map(|c| c.label.as_str()),
            ],
            _ => [None, None],
        })
        .flatten()
        .collect::<Vec<_>>();
    assert!(replay_controls.contains(&"[RUNNING] six-jump · S1"));
    assert!(replay_controls.contains(&"[RUNNING] ceiling-two-jump · A1 (Background)"));
    assert!(replay_controls.contains(&"[RUNNING] ceiling-two-jump"));
    assert!(replay_controls.contains(&"Watch Best"));
    assert!(replay_controls.contains(&"Watch Latest"));
    assert!(replay_controls.contains(&"Inspect"));
    assert!(replay_controls.contains(&"Stop training…"));

    studio.activate(Action::BackgroundTraining);
    assert_eq!(studio.page, Page::Training);
    let bg_text = studio
        .training_rows()
        .into_iter()
        .filter_map(|row| match row {
            Row::Heading(line) | Row::Text(line) => Some(line),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(bg_text.contains("[RUNNING] ceiling-two-jump · A1 (Background)"));
}
