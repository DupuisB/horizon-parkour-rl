use super::*;
use crate::{
    replay::Status,
    run_browser::StudioSnapshot,
    run_index::ticks,
    studio_profiles::{definitions, digest_lines, version_rows},
};

fn live_ghost(group: &'static str, args: &[&str]) -> Action {
    Action::Request(Request::Replay(
        group,
        args.iter().map(|word| (*word).into()).collect(),
    ))
}

fn archived_ghost(run: &StudioRun, snapshot: &StudioSnapshot) -> Action {
    live_ghost("runs", &["play", &run.id, &snapshot.id])
}

fn playback(label: &str, action: &'static str) -> Control {
    Control::new(label, Action::Request(Request::Playback(action)))
}

fn outcome_label(outcome: Status) -> &'static str {
    match outcome {
        Status::Success => "Finished",
        Status::Fell => "Fell",
        Status::Truncated => "Time expired",
        Status::Running => "In progress",
        Status::InvalidPlayerState | Status::PhysicsError => "Attempt error",
    }
}

fn playback_rows(ghost: &ReplayView) -> Vec<Row> {
    let mut rows = vec![Row::heading(format!(
        "{} ghost · {}",
        ghost.source,
        if ghost.state == "Playing" {
            "Ready in world"
        } else {
            ghost.state
        }
    ))];
    if let Some((at, end)) = ghost.cursor {
        rows.push(Row::label(format!(
            "{} · Playback {at}/{end} ticks",
            ghost.outcome_label()
        )));
        let play_pause = match ghost.state {
            "Playing" => playback("Pause", "pause"),
            "Finished" => playback("Play again", "restart"),
            _ => playback("Play", "play"),
        };
        rows.push(Row::pair(play_pause, playback("Step", "step")));
        rows.push(Row::pair(
            playback("Reset", "reset"),
            playback("Clear ghost", "stop"),
        ));
        if let Some(course) = &ghost.course {
            rows.push(Row::label(format!("Course  {course}")));
        }
        if let Some(recording) = &ghost.recording {
            rows.push(Row::label(format!("Recording  {recording}")));
        }
        if let Some(tick) = ghost.model_ticks {
            rows.push(Row::label(format!("Model at {tick} training ticks")));
        }
        if let Some(run) = &ghost.run {
            rows.push(Row::label(format!("Run  {run}")));
        }
    } else {
        rows.push(Row::label(if ghost.state == "Unavailable" {
            "The recording could not be loaded. Check the course blocks or try another ghost."
        } else if ghost.run.is_none() {
            "Waiting for this save's training run."
        } else {
            "Waiting for a complete recording."
        }));
        rows.push(Row::button(
            "Clear ghost",
            Action::Request(Request::Playback("stop")),
        ));
    }
    rows
}

fn native_finishes(run: &TrainingView) -> String {
    match (run.native_successes, run.episodes) {
        (Some(0), Some(0)) => "No completed attempts yet".into(),
        (Some(0), Some(episodes)) => format!("No finishes in {episodes} training attempts"),
        (Some(finished), Some(episodes)) => {
            format!("{finished} finishes in {episodes} training attempts")
        }
        (Some(finished), None) => format!("{finished} native finishes"),
        _ => "Native finish count pending".into(),
    }
}

fn evaluation_change(run: &TrainingView) -> Option<String> {
    let current = run.evaluation.as_ref()?;
    let previous = run.previous_evaluation.as_ref()?;
    let sampled = (current.sampled_success_rate - previous.sampled_success_rate) * 100.0;
    let greedy = (current.greedy_success_rate - previous.greedy_success_rate) * 100.0;
    Some(format!(
        "Since {} ticks · sampled {sampled:+.1} pts · greedy {greedy:+.1} pts",
        previous.trained_ticks
    ))
}

fn unavailable(profile: Profile, detail: &Detail) -> Option<&str> {
    detail
        .destination
        .as_ref()
        .err()
        .map(String::as_str)
        .or(profile.unavailable(detail.course.route.is_some()))
}

fn selected_versions(profile: Profile) -> impl Iterator<Item = Row> {
    let def = profile.definition();
    version_rows(
        def.action,
        def.observation,
        def.reward,
        def.task,
        def.policy,
        def.termination,
    )
    .into_iter()
    .map(Row::label)
}

fn digest_rows(label: &str, digest: &str) -> impl Iterator<Item = Row> {
    digest_lines(label, digest).into_iter().map(Row::label)
}

impl Studio {
    fn training_seconds(&self) -> u64 {
        DURATIONS[self.duration]
    }

    fn setup_detail(&self) -> Option<&Detail> {
        self.training_detail().filter(|_| {
            !self
                .training_view
                .as_ref()
                .is_some_and(TrainingView::active)
        })
    }

    pub(super) fn choose_profile(&mut self, profile: Profile) {
        let Some(detail) = self.setup_detail() else {
            return;
        };
        if let Page::Combinations(version) = self.page
            && !version.matches(profile.definition())
        {
            return;
        }
        if let Some(reason) = unavailable(profile, detail) {
            self.post(Err(reason.into()));
            return;
        }
        self.profile = profile;
        match self.page {
            Page::TrainingMode => self.back(),
            Page::Combinations(_) => {
                self.back();
                self.back();
            }
            _ => {}
        }
    }

    pub(super) fn mode_rows(&self, version: Option<Version>) -> Vec<Row> {
        let Some(detail) = self.setup_detail() else {
            return vec![Row::label("Choose a course without an active run.")];
        };
        let mut rows = if let Some(version) = version {
            vec![
                Row::heading(version.label()),
                Row::label("Choose the full combination to apply this version."),
            ]
        } else {
            vec![Row::label(
                "Guided, Staged and Autonomous modes are experimental.",
            )]
        };
        for def in definitions()
            .iter()
            .filter(|def| version.is_none_or(|v| v.matches(def)))
        {
            let profile = def.profile();
            let label = if version.is_some() {
                format!(
                    "{} · Action v{} · Observation v{}",
                    def.label, def.action, def.observation
                )
            } else {
                def.label.into()
            };
            if let Some(reason) = unavailable(profile, detail) {
                rows.push(Row::controls(Control::disabled(label)));
                rows.push(Row::label(reason));
            } else {
                rows.push(if self.profile == profile {
                    Row::selected(label, Action::Profile(profile))
                } else {
                    Row::button(label, Action::Profile(profile))
                });
                rows.push(Row::label(if version.is_some() {
                    format!("{} · {}", def.task, def.reward)
                } else {
                    def.task.into()
                }));
                rows.push(Row::label(def.description));
            }
        }
        rows
    }

    pub(super) fn environment_rows(&self) -> Vec<Row> {
        if self.setup_detail().is_none() {
            return vec![Row::label("Choose a course without an active run.")];
        }
        let def = self.profile.definition();
        let mut rows = [Component::Action, Component::Observation, Component::Reward]
            .into_iter()
            .map(|component| {
                Row::button(
                    format!("{} · {}", component.title(), component.value(def).label()),
                    Action::Page(Page::Version(component)),
                )
            })
            .collect::<Vec<_>>();
        rows.push(Row::heading(def.label));
        rows.extend(selected_versions(self.profile));
        rows
    }

    pub(super) fn version_choices(&self, component: Component) -> Vec<Row> {
        let Some(detail) = self.setup_detail() else {
            return vec![Row::label("Choose a course without an active run.")];
        };
        let mut rows = vec![Row::label("Choose a version to see compatible modes.")];
        let mut shown = Vec::new();
        for def in definitions() {
            let value = component.value(def);
            if shown.contains(&value) {
                continue;
            }
            shown.push(value);
            let mut compatible = definitions().iter().filter(|def| value.matches(def));
            let first = compatible.next().expect("listed version");
            let available = std::iter::once(first)
                .chain(compatible)
                .any(|def| unavailable(def.profile(), detail).is_none());
            if available {
                rows.push(Row::button(
                    value.label(),
                    Action::Page(Page::Combinations(value)),
                ));
            } else {
                rows.push(Row::controls(Control::disabled(value.label())));
                if let Some(reason) = unavailable(first.profile(), detail) {
                    rows.push(Row::label(reason));
                }
            }
            if !value.description().is_empty() {
                rows.push(Row::label(value.description()));
            }
        }
        rows
    }

    pub(super) fn start_config_rows(
        &self,
        entry: &Entry,
        digest: &str,
        profile: Profile,
        seconds: u64,
    ) -> Vec<Row> {
        let budget = match seconds {
            0 => "Unlimited (until stopped)".to_string(),
            seconds => format!("{seconds} seconds"),
        };
        let mut rows = vec![
            Row::heading(format!("{} · {}", entry.name, profile.definition().label)),
            Row::label(format!(
                "{budget} · {} ticks per {}",
                profile.definition().episode_ticks,
                if profile.definition().task == "staged_parkour_v1" {
                    "stage"
                } else {
                    "episode"
                }
            )),
        ];
        rows.extend(selected_versions(profile));
        rows.extend(digest_rows("Source SHA-256", digest));
        rows
    }

    pub(super) fn archived_config_rows(&self) -> Vec<Row> {
        let Some(run) = self.training_view.as_ref() else {
            return vec![Row::label("No training run for this save.")];
        };
        let mut rows = vec![
            Row::heading(format!("{} · {}", run.course, run.status_label())),
            Row::label(&run.run),
        ];
        rows.extend(run.effective.iter().map(Row::label));
        rows
    }

    fn best_ghost(&self, run: &str) -> Option<&ReplayView> {
        self.replay_view
            .as_ref()
            .filter(|ghost| ghost.source == "Best" && ghost.run.as_deref() == Some(run))
    }

    pub(super) fn training_rows(&self) -> Vec<Row> {
        let mut rows = Vec::new();
        let selected = self.training_detail();
        let run = self.training_view.as_ref();
        let active = run.is_some_and(|run| run.active());
        if !active && let Some(detail) = selected {
            rows.push(Row::heading(detail.entry.name.clone()));
            rows.push(Row::button(
                format!("Training mode · {}", self.profile.definition().label),
                Action::Page(Page::TrainingMode),
            ));
            let duration_label = match self.training_seconds() {
                0 => "Unlimited".to_string(),
                seconds => format!("{seconds} sec"),
            };
            rows.push(Row::button(
                format!("Change duration · {duration_label}"),
                Action::CycleDuration,
            ));
            rows.push(Row::label(
                "Training checks the course blocks in this world.",
            ));
        } else if let Some(run) = run {
            rows.push(Row::heading(format!(
                "{} · {}{}",
                run.course,
                run.status_label(),
                if run.stale { " (stale)" } else { "" }
            )));
            rows.push(Row::label(format!(
                "Optimized ticks  {}",
                ticks(run.optimized_ticks)
            )));
            rows.push(Row::label(native_finishes(run)));
            rows.push(Row::button(
                "Effective run configuration",
                Action::Page(Page::TrainingConfig),
            ));
            if active && self.creative && run.status != "finalizing" {
                rows.push(Row::button(
                    "Stop this run…",
                    Action::Confirm(
                        format!(
                            "Request a safe stop for training on {}? The worker can finish saving before it exits.",
                            run.course
                        ),
                        Request::Train(vec!["stop".into()]),
                    ),
                ));
            }
            if let Some(eval) = &run.evaluation {
                rows.push(Row::label(format!(
                    "Evaluation at {} optimized ticks",
                    eval.trained_ticks
                )));
                rows.push(Row::label(format!(
                    "{:.0}% sampled · {:.0}% greedy success",
                    eval.sampled_success_rate * 100.0,
                    eval.greedy_success_rate * 100.0
                )));
            } else {
                rows.push(Row::label("No model evaluation yet"));
            }
            if let Some(ghost) = self.best_ghost(&run.run)
                && ghost.outcome == Some(Status::Success)
                && let Some((_, end)) = ghost.cursor
            {
                rows.push(Row::label(format!(
                    "Best verified finish · {:.2}s",
                    f64::from(end) * crate::replay::TICK.as_secs_f64()
                )));
            }
            if let Some(change) = evaluation_change(run) {
                rows.push(Row::label(change));
            }
            if active
                && let Some(detail) = selected.filter(|detail| detail.entry.name != run.course)
            {
                rows.push(Row::label(format!(
                    "Selected course  {}",
                    detail.entry.name
                )));
            }
        } else {
            rows.push(Row::heading("Train on a course"));
            rows.push(Row::label("Choose a course that is built in this world."));
        }
        if !self.creative {
            rows.push(Row::label("Switch to Creative to start or stop training."));
        }
        rows.push(Row::button(
            if self.advanced {
                "Hide advanced details"
            } else {
                "Advanced details"
            },
            Action::ToggleAdvanced,
        ));
        if !active && selected.is_none() && run.is_some() {
            rows.push(Row::button(
                "Choose a course",
                Action::Page(Page::TrainingCourse),
            ));
        }
        if run.is_some() && (active || selected.is_none()) {
            rows.push(Row::button("Browse replays", Action::Page(Page::Replays)));
        }
        if self.advanced {
            if selected.is_some() && !active {
                rows.push(Row::button(
                    "Environment versions",
                    Action::Page(Page::EnvironmentVersions),
                ));
                rows.extend(selected_versions(self.profile));
            }
            if self.creative {
                rows.push(Row::button(
                    "Refresh worker details",
                    Action::Request(Request::Train(vec!["status".into()])),
                ));
            }
            rows.extend(self.training_status.iter().map(Row::label));
        }
        rows
    }

    pub(super) fn training_primary(&self) -> Option<Control> {
        let selected = self.training_detail();
        if let Some(run) = self
            .training_view
            .as_ref()
            .filter(|run| run.active() || selected.is_none())
        {
            return Some(match self.best_ghost(&run.run) {
                Some(ghost) if ghost.cursor.is_some() => {
                    Control::new("Watch Best Ghost", Action::Watch)
                }
                Some(ghost) if ghost.state == "Waiting" => Control::disabled("Waiting for Best"),
                _ => Control::new("Load Best Ghost", live_ghost("best", &["loop"])),
            });
        }
        let Some(detail) = selected else {
            return Some(Control::new(
                "Choose Course",
                Action::Page(Page::TrainingCourse),
            ));
        };
        let seconds = self.training_seconds();
        Some(
            if self.creative && unavailable(self.profile, detail).is_none() {
                Control::new(
                    "Start Training",
                    Action::Confirm(
                        "Review this run before starting.".into(),
                        Request::Start(
                            detail.entry.clone(),
                            detail.digest.clone(),
                            self.profile,
                            seconds,
                        ),
                    ),
                )
            } else {
                Control::disabled("Start Training")
            },
        )
    }

    pub(super) fn replay_rows(&self) -> Vec<Row> {
        let mut rows = Vec::new();
        if let Some(ghost) = &self.replay_view {
            rows.extend(playback_rows(ghost));
        }
        rows.push(Row::heading(self.training_view.as_ref().map_or_else(
            || "Ghosts from this save".into(),
            |run| format!("Save ghosts · {}", run.course),
        )));
        if self.replay_view.is_none() {
            rows.push(Row::label(
                "Load Best or Latest, or choose an archived attempt.",
            ));
        }
        if self
            .replay_view
            .as_ref()
            .is_some_and(|ghost| ghost.cursor.is_some())
        {
            rows.push(Row::button(
                "Load Best Ghost",
                live_ghost("best", &["loop"]),
            ));
        }
        rows.push(Row::pair(
            Control::new("Load Latest", live_ghost("latest", &["loop"])),
            Control::new("Load Swarm", live_ghost("latest", &["swarm", "loop"])),
        ));

        rows.push(Row::heading(self.replay_filter.as_ref().map_or_else(
            || "Run archive".into(),
            |course| format!("Run archive · {course}"),
        )));
        let mut archive = self
            .runs
            .iter()
            .filter(|run| {
                self.replay_filter
                    .as_ref()
                    .is_none_or(|course| &run.course == course)
            })
            .peekable();
        if archive.peek().is_none() {
            rows.push(Row::label(
                "No archived runs here yet. Refresh after training publishes a run.",
            ));
        }
        rows.extend(archive.map(|run| {
            Row::entry(
                run.course.as_str(),
                format!(
                    "{} · {} retained · {}",
                    run.id,
                    run.snapshots.len(),
                    run.status
                ),
                Action::Run(run.id.clone()),
            )
        }));
        rows.push(Row::button(
            "Refresh Archive",
            live_ghost("runs", &["refresh"]),
        ));
        if self.replay_filter.is_some() {
            rows.push(Row::button("Show all courses", Action::Page(Page::Replays)));
        }
        if self.replay_view.is_some() {
            rows.push(Row::button(
                if self.advanced {
                    "Hide playback details"
                } else {
                    "Playback details"
                },
                Action::ToggleAdvanced,
            ));
            if self.advanced {
                rows.push(Row::button(
                    "Refresh playback details",
                    Action::Request(Request::Playback("status")),
                ));
                rows.extend(self.replay_status.iter().map(Row::label));
            }
        }
        rows
    }

    pub(super) fn replay_primary(&self) -> Option<Control> {
        Some(match &self.replay_view {
            Some(ghost) if ghost.cursor.is_some() => Control::new("Watch in World", Action::Watch),
            Some(ghost) if ghost.source == "Best" && ghost.state == "Waiting" => {
                Control::disabled("Waiting for Best")
            }
            _ => Control::new("Load Best Ghost", live_ghost("best", &["loop"])),
        })
    }

    fn selected_run(&self) -> Option<&StudioRun> {
        self.runs
            .iter()
            .find(|run| Some(&run.id) == self.run.as_ref())
    }

    fn selected_run_ghost(&self, run: &StudioRun) -> Option<&ReplayView> {
        self.replay_view.as_ref().filter(|ghost| {
            ghost.source == "Archive" && ghost.run.as_deref() == Some(run.id.as_str())
        })
    }

    pub(super) fn run_rows(&self) -> Vec<Row> {
        let Some(run) = self.selected_run() else {
            return vec![Row::label(
                "This run is unavailable. Go back and refresh the archive.",
            )];
        };
        let mut rows = self.selected_run_ghost(run).map_or_else(
            || {
                vec![
                    Row::heading(run.course.as_str()),
                    Row::label(format!("Run  {} · {}", run.id, run.status)),
                ]
            },
            playback_rows,
        );
        if run.snapshots.is_empty() {
            rows.push(Row::label("This run has no retained recordings."));
        } else {
            rows.push(Row::heading("Recorded attempts"));
        }
        rows.extend(run.snapshots.iter().map(|snapshot| {
            Row::entry(
                format!(
                    "{} · {} training ticks",
                    outcome_label(snapshot.outcome),
                    snapshot.ticks
                ),
                snapshot.id.as_str(),
                archived_ghost(run, snapshot),
            )
        }));
        rows
    }

    pub(super) fn run_primary(&self) -> Option<Control> {
        let run = self.selected_run()?;
        if self
            .selected_run_ghost(run)
            .is_some_and(|ghost| ghost.cursor.is_some())
        {
            return Some(Control::new("Watch in World", Action::Watch));
        }
        let snapshot = run.snapshots.first()?;
        let label = if snapshot.outcome == Status::Success {
            "Load Latest Finish"
        } else {
            "Load Latest Attempt"
        };
        Some(Control::new(label, archived_ghost(run, snapshot)))
    }
}

#[cfg(test)]
mod m8_run_view_tests {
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
            Some(Request::Start(entry, digest, profile, 180)) if entry.name == "six-jump"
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
            Some(Request::Start(entry, digest, profile, 0)) if entry.name == "six-jump"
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
        use crate::{archived_config::UNAVAILABLE, best_files::m8c3_tests::studio_archive_rows};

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
            status: "running".into(),
            stale: false,
            optimized_ticks: Some(2048),
            native_successes: Some(0),
            episodes: Some(8),
            effective: vec![],
            evaluation: Some(Evaluation {
                trained_ticks: 2048,
                sampled_success_rate: 0.75,
                greedy_success_rate: 0.25,
            }),
            previous_evaluation: Some(Evaluation {
                trained_ticks: 1024,
                sampled_success_rate: 0.50,
                greedy_success_rate: 0.50,
            }),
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
}
