use super::*;
use crate::{
    best_loop::{format_compact_ticks, format_elapsed},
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

fn stop_control(course: &str) -> Control {
    Control::new(
        "Stop training…",
        Action::Confirm(
            format!("Stop training on {course}? Worker will finish saving first."),
            Request::Train(vec!["stop".into()]),
        ),
    )
}

pub(super) fn format_landed_rates(rates: &[Option<f64>]) -> String {
    const LIMIT: usize = 6;
    let formatted = rates
        .iter()
        .take(LIMIT)
        .map(|rate| rate.map_or_else(|| "—".into(), |v| format!("{:.0}", v * 100.0)))
        .collect::<Vec<_>>()
        .join("/");
    if rates.len() > LIMIT {
        format!("{formatted}% … ({})", rates.len())
    } else {
        format!("{formatted}%")
    }
}

fn active_run_title(run: &TrainingView) -> String {
    match run.origin {
        Some(origin) => format!(
            "[{}] {} · {} ({origin})",
            run.badge_label(),
            run.course,
            run.profile_short()
        ),
        None => format!(
            "[{}] {} · {}",
            run.badge_label(),
            run.course,
            run.profile_short()
        ),
    }
}

fn active_run_meta(run: &TrainingView) -> String {
    format!(
        "{} · {} ticks · {} fin",
        run.elapsed_label(),
        run.ticks_label(),
        run.finishes_label()
    )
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
            "Recording unavailable; check course blocks."
        } else if ghost.run.is_none() {
            "Waiting for training run…"
        } else {
            "Waiting for recording…"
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
            return vec![Row::label("Stop active run or pick another course.")];
        };
        let mut rows = if let Some(version) = version {
            vec![Row::heading(version.label())]
        } else {
            Vec::new()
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
                    def.description.into()
                }));
            }
        }
        rows
    }

    pub(super) fn environment_rows(&self) -> Vec<Row> {
        if self.setup_detail().is_none() {
            return vec![Row::label("Stop active run or pick another course.")];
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
            return vec![Row::label("Stop active run or pick another course.")];
        };
        let mut rows = Vec::new();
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

    pub(super) fn reward_settings_rows(&self) -> Vec<Row> {
        let mut rows = vec![Row::heading(self.profile.definition().label)];
        rows.extend(self.reward_fields().iter().map(|parameter| {
            Row::button(
                format!("{} · {}", parameter.label, self.reward_value(parameter)),
                Action::EditReward(parameter.key),
            )
        }));
        rows
    }

    pub(super) fn reward_value_rows(&self, key: &str) -> Vec<Row> {
        let Some(parameter) = self.reward_fields().iter().find(|field| field.key == key) else {
            return Vec::new();
        };
        vec![
            Row::heading(parameter.label),
            Row::label(format!(
                "Current {} · Default {}",
                self.reward_value(parameter),
                parameter.default
            )),
            Row::field(format!("{}_", self.reward_input)),
            Row::label("Type a nonnegative number. Zero disables this term."),
        ]
    }

    pub(super) fn start_config_rows(
        &self,
        entry: &Entry,
        digest: &str,
        profile: Profile,
        seconds: u64,
        overrides: &RewardOverrides,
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
        rows.extend(
            reward_parameters(profile.definition().reward)
                .iter()
                .filter_map(|field| {
                    overrides
                        .get(field.key)
                        .map(|value| Row::label(format!("{}  {value}", field.label)))
                }),
        );
        rows.extend(digest_rows("Source SHA-256", digest));
        rows
    }

    fn inspected_training_run(&self) -> Option<&TrainingView> {
        if self.training_inspect_background {
            self.background_run.as_ref().or(self.training_view.as_ref())
        } else {
            self.training_view.as_ref()
        }
    }

    pub(super) fn active_run_section(&self, for_replays: bool) -> Vec<Row> {
        let own_active = self
            .training_view
            .as_ref()
            .filter(|run| run.active() || run.stale);
        let bg_active = self.background_run.as_ref().filter(|run| {
            (run.active() || run.stale) && own_active.is_none_or(|o| o.run != run.run)
        });
        if own_active.is_none() && bg_active.is_none() {
            return Vec::new();
        }
        let mut rows = vec![Row::heading("Active training")];
        if let Some(run) = own_active {
            rows.push(Row::entry(
                active_run_title(run),
                active_run_meta(run),
                Action::WorldTraining,
            ));
            rows.push(Row::pair(
                Control::new("Watch Best", live_ghost("best", &["loop"])),
                Control::new("Watch Latest", live_ghost("latest", &["loop"])),
            ));
            if self.creative && run.status != "finalizing" {
                rows.push(Row::pair(
                    Control::new("Inspect", Action::WorldTraining),
                    stop_control(&run.course),
                ));
            } else if !for_replays {
                rows.push(Row::button("Inspect", Action::WorldTraining));
            }
        }
        if let Some(bg) = bg_active {
            rows.push(Row::entry(
                active_run_title(bg),
                active_run_meta(bg),
                Action::BackgroundTraining,
            ));
            if !for_replays {
                rows.push(Row::pair(
                    Control::new("Inspect", Action::BackgroundTraining),
                    Control::new("All replays", Action::Page(Page::Replays)),
                ));
            } else {
                rows.push(Row::button("Inspect", Action::BackgroundTraining));
            }
        }
        rows
    }

    pub(super) fn archived_config_rows(&self) -> Vec<Row> {
        let Some(run) = self.inspected_training_run() else {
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
        let own = self.training_view.as_ref();
        let own_active = own.is_some_and(TrainingView::active);
        let bg = self
            .background_run
            .as_ref()
            .filter(|run| (run.active() || run.stale) && own.is_none_or(|o| o.run != run.run));
        let viewed = if self.training_inspect_background {
            bg.or(own)
        } else if !own_active && selected.is_none() && own.is_none() {
            bg
        } else {
            own
        };
        let viewing_active = viewed.is_some_and(TrainingView::active);
        if !self.training_inspect_background
            && !own_active
            && let Some(detail) = selected
        {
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
            rows.push(Row::button(
                "Reward settings",
                Action::Page(Page::RewardSettings),
            ));
            if let Some(bg) = bg {
                rows.push(Row::heading("Active background run"));
                rows.push(Row::entry(
                    active_run_title(bg),
                    active_run_meta(bg),
                    Action::BackgroundTraining,
                ));
            }
        } else if let Some(run) = viewed {
            let is_own_run = run.origin.is_none();
            rows.push(Row::heading(active_run_title(run)));
            rows.push(Row::label(format!(
                "Elapsed {} · Optimized {} · Applied {}",
                run.elapsed_label(),
                ticks(run.optimized_ticks),
                ticks(run.applied_ticks)
            )));
            rows.push(Row::label(format!(
                "{} · Mean {} · Max {}",
                native_finishes(run),
                run.mean_reward_label(),
                run.max_progress_label()
            )));
            if !run.landed_rates.is_empty() {
                rows.push(Row::label(format!(
                    "Landed  {}",
                    format_landed_rates(&run.landed_rates)
                )));
            }
            if is_own_run {
                rows.push(Row::pair(
                    Control::new("Watch Best", live_ghost("best", &["loop"])),
                    Control::new("Watch Latest", live_ghost("latest", &["loop"])),
                ));
                if viewing_active && self.creative && run.status != "finalizing" {
                    rows.push(Row::pair(
                        Control::new("Effective config", Action::Page(Page::TrainingConfig)),
                        stop_control(&run.course),
                    ));
                } else {
                    rows.push(Row::button(
                        "Effective config",
                        Action::Page(Page::TrainingConfig),
                    ));
                }
            } else {
                rows.push(Row::pair(
                    Control::new("Effective config", Action::Page(Page::TrainingConfig)),
                    Control::new("Browse replays", Action::Page(Page::Replays)),
                ));
            }
            if let Some(eval) = &run.evaluation {
                let best_landed = match (
                    eval.best_attempt_landed,
                    run.target_count.filter(|&t| t > 0),
                ) {
                    (Some(landed), Some(total)) => format!(" · Best {landed}/{total}"),
                    _ => String::new(),
                };
                rows.push(Row::label(format!(
                    "Eval @{} · {:.0}% sampled · {:.0}% greedy{best_landed}",
                    eval.trained_ticks,
                    eval.sampled_success_rate * 100.0,
                    eval.greedy_success_rate * 100.0
                )));
            } else {
                rows.push(Row::label("No model evaluation yet"));
            }
            if is_own_run
                && let Some(ghost) = self.best_ghost(&run.run)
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
            if viewing_active
                && let Some(detail) = selected.filter(|detail| detail.entry.name != run.course)
            {
                rows.push(Row::label(format!(
                    "Selected course  {}",
                    detail.entry.name
                )));
            }
            if is_own_run && let Some(bg) = bg {
                rows.push(Row::heading("Background run"));
                rows.push(Row::entry(
                    active_run_title(bg),
                    active_run_meta(bg),
                    Action::BackgroundTraining,
                ));
            }
        } else {
            rows.push(Row::heading("Train on a course"));
            rows.push(Row::label("Select a course."));
        }
        if !self.creative {
            rows.push(Row::label("Creative mode required to start/stop."));
        }
        rows.push(Row::button(
            if self.advanced {
                "Hide advanced details"
            } else {
                "Advanced details"
            },
            Action::ToggleAdvanced,
        ));
        if !own_active && selected.is_none() && (own.is_some() || bg.is_some()) {
            rows.push(Row::button(
                "Choose a course",
                Action::Page(Page::TrainingCourse),
            ));
        }
        if (own.is_some() || bg.is_some()) && (viewing_active || selected.is_none()) {
            rows.push(Row::button("Browse replays", Action::Page(Page::Replays)));
        }
        if self.advanced {
            if selected.is_some() && !own_active && !self.training_inspect_background {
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
        if self.training_inspect_background {
            return Some(Control::new("Browse replays", Action::Page(Page::Replays)));
        }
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
                            self.selected_reward_overrides()
                                .cloned()
                                .unwrap_or_default(),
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
        rows.extend(self.active_run_section(true));
        rows.push(Row::heading(self.training_view.as_ref().map_or_else(
            || "Ghosts from this save".into(),
            |run| format!("Save ghosts · {}", run.course),
        )));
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
            rows.push(Row::label("No archived runs yet."));
        }
        rows.extend(archive.map(|run| {
            let label = if run.active {
                format!("[{}] {}", run.status.to_ascii_uppercase(), run.course)
            } else {
                run.course.clone()
            };
            let meta = if run.active {
                format!(
                    "{} · {} · {} ticks · {} snapshots",
                    run.id,
                    format_elapsed(run.elapsed_seconds),
                    format_compact_ticks(run.env_ticks),
                    run.snapshots.len()
                )
            } else {
                format!(
                    "{} · {} retained · {}",
                    run.id,
                    run.snapshots.len(),
                    run.status
                )
            };
            Row::entry(label, meta, Action::Run(run.id.clone()))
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
            return vec![Row::label("Run unavailable. Refresh archive.")];
        };
        let mut rows = self.selected_run_ghost(run).map_or_else(
            || {
                let heading = if run.active {
                    format!("[{}] {}", run.status.to_ascii_uppercase(), run.course)
                } else {
                    run.course.clone()
                };
                let mut rows = vec![
                    Row::heading(heading),
                    Row::label(format!(
                        "{} · {} · {} ticks",
                        run.id,
                        format_elapsed(run.elapsed_seconds),
                        format_compact_ticks(run.env_ticks)
                    )),
                ];
                if run.active {
                    let is_own = self
                        .training_view
                        .as_ref()
                        .is_some_and(|view| view.run == run.id);
                    if is_own {
                        rows.push(Row::pair(
                            Control::new("Watch Best", live_ghost("best", &["loop"])),
                            Control::new("Watch Latest", live_ghost("latest", &["loop"])),
                        ));
                        if self.creative && run.status != "finalizing" {
                            rows.push(Row::pair(
                                Control::new("Inspect", Action::WorldTraining),
                                stop_control(&run.course),
                            ));
                        } else {
                            rows.push(Row::button("Inspect", Action::WorldTraining));
                        }
                    } else if self
                        .background_run
                        .as_ref()
                        .is_some_and(|view| view.run == run.id)
                    {
                        rows.push(Row::button("Inspect", Action::BackgroundTraining));
                    }
                }
                rows
            },
            playback_rows,
        );
        if run.snapshots.is_empty() {
            rows.push(Row::label("No retained recordings."));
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
#[path = "studio_run_view_tests.rs"]
mod parkour_run_view_tests;
