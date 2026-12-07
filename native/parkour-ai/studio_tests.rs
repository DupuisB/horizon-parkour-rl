use super::*;

#[test]
fn training_start_and_stop_require_an_explicit_confirmation() {
    let mut studio = Studio {
        page: Page::Training,
        owner: Some(7),
        creative: true,
        ..Studio::default()
    };
    let entry = Entry {
        source: Source::BuiltIn,
        name: "six-jump".into(),
    };
    let start = Request::Start(
        entry,
        "preview-digest".into(),
        Profile::DEFAULT,
        30,
        RewardOverrides::new(),
    );
    studio.activate(Action::Confirm("Start?".into(), start.clone()));
    assert_eq!(studio.page, Page::Confirm);
    assert!(studio.request.is_none());
    studio.activate(Action::Back);
    assert_eq!(studio.page, Page::Training);
    assert!(studio.request.is_none());
    studio.activate(Action::Confirm("Start?".into(), start.clone()));
    studio.activate(Action::Request(start));
    assert!(matches!(
        studio.request.take(),
        Some(Request::Start(_, _, Profile::DEFAULT, 30, _))
    ));
    let stop = Request::Train(vec!["stop".into()]);
    studio.activate(Action::Confirm("Stop?".into(), stop.clone()));
    assert!(studio.request.is_none());
    studio.activate(Action::Request(stop));
    assert!(matches!(studio.request.take(), Some(Request::Train(words)) if words == ["stop"]));
}

#[test]
fn switching_worlds_clears_capture_draft_and_queued_work() {
    let mut studio = Studio {
        owner: Some(7),
        creative: true,
        epoch: Some(NativeWorldEpoch::new(1)),
        armed: true,
        hide_guidance: true,
        ..Studio::default()
    };
    studio.draft.pos1 = Some([0, 64, 0]);
    studio.queue(Request::author(&["pos2"]));
    assert!(studio.request.is_some());
    studio.reset_world(Some(NativeWorldEpoch::new(2)));
    assert!(studio.armed);
    assert!(studio.owner.is_none() && studio.request.is_none());
    assert_eq!(studio.draft, Draft::default());
    assert!(studio.hide_guidance);
}

#[test]
fn spectator_can_queue_replays_and_course_previews() {
    let mut studio = Studio {
        owner: Some(7),
        ..Studio::default()
    };
    studio.queue(Request::Playback("play"));
    assert!(matches!(
        studio.request.take(),
        Some(Request::Playback("play"))
    ));
    studio.queue(Request::Library);
    assert!(matches!(studio.request.take(), Some(Request::Library)));
    studio.queue(Request::Pick(Click::Left, Some([0, 0, 0])));
    assert!(studio.request.is_none());
    studio.queue(Request::Train(vec!["stop".into()]));
    assert!(studio.request.is_none());
}

#[test]
fn course_library_keeps_the_selected_entry_and_restores_back_focus() {
    let mut studio = Studio {
        owner: Some(7),
        creative: true,
        ..Studio::default()
    };
    let entry = Entry {
        source: Source::Import,
        name: "example-route".into(),
    };
    let action = Action::Course(entry.clone());
    studio.offset = 12;
    studio.focus = Some(action.clone());
    studio.activate(action.clone());
    assert_eq!(studio.page, Page::Course);
    assert_eq!(studio.selected_entry(), Some(&entry));
    assert!(matches!(studio.request.take(), Some(Request::Inspect(chosen)) if chosen == entry));
    studio.activate(Action::Back);
    assert_eq!(studio.page, Page::Home);
    assert_eq!(studio.offset, 12);
    assert!(studio.focus == Some(action));
}

#[test]
fn save_errors_leave_the_name_and_parent_available() {
    let mut studio = Studio {
        owner: Some(7),
        creative: true,
        ..Studio::default()
    };
    studio.go(Page::Editor);
    studio.activate(Action::Page(Page::Save));
    studio.name = "my-course".into();
    studio.activate(Action::Save);
    assert!(matches!(studio.take_request(), Some(Request::SaveDraft(name)) if name == "my-course"));
    studio.finish_request();
    studio.finish_save(Err("Name is already in use.".into()));
    assert_eq!(studio.page, Page::Save);
    assert_eq!(studio.name, "my-course");
    assert!(!studio.saving);
    studio.activate(Action::Save);
    assert!(studio.take_request().is_some());
    studio.finish_request();
    studio.finish_save(Ok("Course saved.".into()));
    assert_eq!(studio.page, Page::Editor);
}

#[test]
fn world_preview_returns_to_the_course_without_changing_navigation() {
    let mut studio = Studio::default();
    studio.go(Page::Course);
    studio.activate(Action::WorldPreview);
    assert!(studio.preview_destination);
    studio.request_open();
    assert!(!studio.preview_destination);
    assert_eq!(studio.page, Page::Course);
    studio.activate(Action::Back);
    assert_eq!(studio.page, Page::Home);
}

#[test]
fn home_surfaces_own_and_background_active_runs_with_quick_actions() {
    use crate::best_loop::TrainingView;

    let studio = Studio {
        owner: Some(7),
        creative: true,
        training_view: Some(TrainingView {
            run: "horizon-own".into(),
            course: "six-jump".into(),
            profile_id: Some("S1"),
            profile_label: Some("Staged S1"),
            status: "running".into(),
            elapsed_seconds: Some(90.0),
            optimized_ticks: Some(4096),
            native_successes: Some(2),
            episodes: Some(40),
            ..TrainingView::default()
        }),
        background_run: Some(TrainingView {
            run: "horizon-bg".into(),
            course: "diagonal-jump".into(),
            profile_id: Some("A1"),
            profile_label: Some("Autonomous A1"),
            origin: Some("Other save"),
            status: "running".into(),
            elapsed_seconds: Some(12.0),
            optimized_ticks: Some(512),
            native_successes: Some(0),
            episodes: Some(4),
            ..TrainingView::default()
        }),
        ..Studio::default()
    };
    let rows = studio.rows();
    let text = rows
        .iter()
        .filter_map(|row| match row {
            Row::Heading(line) | Row::Text(line) => Some(line.as_str()),
            Row::Controls(a, b) => Some(if b.is_some() {
                a.label.as_str()
            } else {
                a.label.as_str()
            }),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    let controls = rows
        .iter()
        .flat_map(|row| match row {
            Row::Controls(a, b) => [Some(a), b.as_ref()].into_iter().flatten().collect(),
            _ => Vec::new(),
        })
        .collect::<Vec<_>>();

    assert!(text.contains("Active training"));
    assert!(
        controls
            .iter()
            .any(|c| c.label.contains("[RUNNING] six-jump · S1"))
    );
    assert!(controls.iter().any(|c| {
        c.label
            .contains("[RUNNING] diagonal-jump · A1 (Other save)")
    }));
    assert!(controls.iter().any(|c| c.label == "Watch Best"));
    assert!(controls.iter().any(|c| c.label == "Watch Latest"));
    assert!(controls.iter().any(|c| c.label == "Inspect"));
    assert!(controls.iter().any(|c| c.label == "Stop training…"));
}

#[test]
fn studio_pages_avoid_verbose_tutorial_prose() {
    let mut studio = Studio {
        owner: Some(7),
        creative: true,
        ..Studio::default()
    };
    for page in [
        Page::Home,
        Page::Editor,
        Page::Save,
        Page::Settings,
        Page::Replays,
    ] {
        studio.page = page;
        let labels = studio
            .rows()
            .into_iter()
            .filter_map(|row| match row {
                Row::Text(line) => Some(line),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!labels.contains("Hold a stick"));
        assert!(!labels.contains("Use stone or cobblestone"));
        assert!(!labels.contains("Each name creates"));
        assert!(!labels.contains("Load Best or Latest"));
    }
}
