use super::*;
use crate::{replay::Status, run_browser::StudioSnapshot, run_index::ticks};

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

impl Studio {
    fn training_seconds(&self) -> u64 {
        if self.profile == Profile::Legacy {
            60
        } else {
            DURATIONS[self.duration]
        }
    }

    fn profile_label(&self) -> &'static str {
        match self.profile {
            Profile::M9a => "Standard",
            Profile::Route => "Ordered objectives",
            Profile::Legacy => "Original six-jump smoke test",
        }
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
            rows.push(Row::label(format!("Profile  {}", self.profile_label())));
            if self.profile == Profile::Legacy {
                rows.push(Row::label("Duration  60 seconds"));
            } else {
                rows.push(Row::button(
                    format!("Change duration · {} sec", self.training_seconds()),
                    Action::CycleDuration,
                ));
            }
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
            if let Some(detail) = selected.filter(|_| !active) {
                rows.push(Row::heading("Training profiles"));
                let legacy =
                    detail.entry.source == Source::BuiltIn && detail.entry.name == "six-jump";
                for (profile, label, allowed) in [
                    (Profile::M9a, "Standard (M9a)", true),
                    (
                        Profile::Route,
                        "Ordered objectives",
                        detail.course.route.is_some(),
                    ),
                    (Profile::Legacy, "Original six-jump smoke test", legacy),
                ] {
                    if allowed {
                        rows.push(if profile == self.profile {
                            Row::selected(label, Action::Profile(profile))
                        } else {
                            Row::button(label, Action::Profile(profile))
                        });
                    }
                }
                let versions = match self.profile {
                    Profile::M9a => "Action v5 · Observation v4 · m1_goal_distance_v4",
                    Profile::Route => "Action v3 · Observation v2 · m1_ordered_route_v1",
                    Profile::Legacy => "Action v3 · Observation v2 · six_jump_route_v1",
                };
                rows.push(Row::label(versions));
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
        Some(if self.creative {
            Control::new(
                "Start Training",
                Action::Confirm(
                    format!("Start a new {seconds}-second run on {}?", detail.entry.name),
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
        })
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
    use crate::best_files::Evaluation;

    fn running() -> TrainingView {
        TrainingView {
            run: "current-run".into(),
            course: "six-jump".into(),
            status: "running".into(),
            stale: false,
            optimized_ticks: Some(2048),
            native_successes: Some(0),
            episodes: Some(8),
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
