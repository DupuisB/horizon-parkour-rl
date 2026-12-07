use crate::{
    archived_config,
    best_files::{self, BackgroundRun, Candidate, Discovery, Evaluation, Metrics, Mode},
    replay::{Frame, Status},
    replay_geometry::ReplayGeometry,
};
use best_files::{
    SWARM_GEOMETRY_RETRIES, SWARM_QUEUED, SWARM_READS, SWARM_RETAINED_BYTES, SWARM_RETAINED_FRAMES,
    SWARM_VALIDATION_CELLS, SWARM_VISIBLE,
};
use horizon_client::mod_api::{Host, LevelRef, NativeCommand, RegisterCommandsEvent};
use std::{
    env,
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const POLL: Duration = Duration::from_secs(1);
const BOUNDARY_WAIT: u32 = 10;
const USAGES: [&str; 7] = [
    "best loop",
    "best stop",
    "best status",
    "latest loop",
    "latest swarm loop",
    "latest stop",
    "latest status",
];

#[derive(Default)]
struct Playback {
    kind: Mode,
    current: Vec<Candidate>,
    queued: Vec<Candidate>,
    seen: u64,
    terminal_ticks: u32,
    first_tick: bool,
    cycle: u64,
    skipped: u64,
}

impl Playback {
    fn known(&self) -> u64 {
        if self.kind == Mode::Swarm {
            self.seen
        } else {
            self.queued
                .last()
                .or(self.current.last())
                .map_or(0, |run| run.manifest.episode)
        }
    }

    fn queue(&mut self, candidate: Candidate) {
        if candidate.manifest.episode > self.known() {
            self.seen = candidate.manifest.episode;
            if self.kind != Mode::Swarm {
                self.queued.clear();
            }
            self.queued.push(candidate);
            self.trim();
        }
    }

    fn trim(&mut self) {
        if self.kind != Mode::Swarm {
            return;
        }
        while self.queued.len() > SWARM_QUEUED
            || self
                .current
                .iter()
                .chain(&self.queued)
                .map(|c| c.source_bytes)
                .sum::<usize>()
                > SWARM_RETAINED_BYTES
            || self
                .current
                .iter()
                .chain(&self.queued)
                .map(|c| c.replay.frames().len())
                .sum::<usize>()
                > SWARM_RETAINED_FRAMES
        {
            if self.queued.is_empty() {
                break;
            }
            let dropped = self.queued.remove(0);
            self.skipped = self.skipped.saturating_add(1);
            log::warn!(
                "Parkour swarm evicted queued episode {} (display budget)",
                dropped.manifest.episode
            );
        }
    }

    fn ingest(&mut self, batch: best_files::Batch) {
        for candidate in batch.recordings {
            self.queue(candidate);
        }
        if self.kind == Mode::Swarm {
            self.seen = self.seen.max(batch.through);
            self.skipped = self.skipped.saturating_add(batch.skipped);
        }
    }

    fn longest(&self) -> Option<&Candidate> {
        self.current.iter().max_by_key(|run| run.replay.last_tick())
    }

    fn boundary(&self, hold: u32) -> Option<u64> {
        let current = self.longest()?;
        (current.replay.current().tick == current.replay.last_tick() && self.terminal_ticks >= hold)
            .then_some(self.cycle)
    }

    fn ready(&self, boundary: Option<u64>, hold: u32) -> bool {
        if self.current.is_empty() {
            return !self.queued.is_empty();
        }
        boundary.is_some() && boundary == self.boundary(hold)
    }

    fn restart(
        &mut self,
        mut validate: impl FnMut(&ReplayGeometry) -> Result<(), String>,
    ) -> Result<(), String> {
        let previous = self
            .current
            .last()
            .map(|run| (&run.manifest.id, run.replay.current().tick));
        let mut accepted = Vec::new();
        let mut deferred = Vec::new();
        let mut error = None;
        let mut cells = 0;
        let mut attempts = 0;
        for mut next in self.queued.drain(..) {
            if self.kind == Mode::Swarm {
                let cost = next.geometry.validation_cells();
                if attempts >= SWARM_READS
                    || accepted.len() >= SWARM_VISIBLE
                    || cells + cost > SWARM_VALIDATION_CELLS
                {
                    deferred.push(next);
                    continue;
                }
                cells += cost;
                attempts += 1;
            }
            match validate(&next.geometry) {
                Ok(()) => accepted.push(next),
                Err(message) => {
                    if self.kind == Mode::Swarm {
                        next.geometry_retries += 1;
                        if next.geometry_retries < SWARM_GEOMETRY_RETRIES {
                            deferred.push(next);
                        } else {
                            self.skipped = self.skipped.saturating_add(1);
                            log::warn!(
                                "Parkour swarm skipped episode {} after geometry retries: {message}",
                                next.manifest.episode
                            );
                        }
                    }
                    error = Some(message);
                }
            }
        }
        self.queued = deferred;
        if let (Some(first), Some(last)) = (accepted.first(), accepted.last()) {
            if self.kind == Mode::Swarm {
                log::info!(
                    "Parkour latest swarm {} attempts {}..{} at tick 0",
                    accepted.len(),
                    first.manifest.id,
                    last.manifest.id,
                );
            } else {
                let mode = if self.kind == Mode::Best {
                    "best"
                } else {
                    "latest"
                };
                log::info!(
                    "Parkour {mode} replay {} -> {} tick 0/{} (recorded at environment tick {})",
                    previous.map_or_else(
                        || "initial".into(),
                        |(id, tick)| format!("{id} tick {tick}")
                    ),
                    last.manifest.id,
                    last.manifest.ticks,
                    last.manifest.env_ticks,
                );
            }
            self.current = accepted;
        }
        self.rewind();
        self.trim();
        error.map_or(Ok(()), |error| {
            if self.kind == Mode::Swarm {
                Err(format!(
                    "{} queued for geometry recheck: {error}",
                    self.queued.len()
                ))
            } else {
                Err(error)
            }
        })
    }

    fn rewind(&mut self) {
        for run in &mut self.current {
            run.replay.seek(0);
        }
        self.cycle += 1;
        self.first_tick = true;
        self.terminal_ticks = 0;
    }

    fn tick(&mut self, hold: u32) {
        let Some(current) = self.longest() else {
            return;
        };
        let tick = current.replay.current().tick;
        let last_tick = current.replay.last_tick();
        if std::mem::take(&mut self.first_tick) {
            return;
        }
        if tick < last_tick {
            for run in &mut self.current {
                run.replay.seek(tick + 1);
            }
            return;
        }
        self.terminal_ticks = self.terminal_ticks.saturating_add(1);
        if self.kind != Mode::Swarm && self.terminal_ticks >= hold + BOUNDARY_WAIT {
            // The next completed read remains eligible for the following boundary.
            self.rewind();
        }
    }

    fn invalidate(
        &mut self,
        mut check: impl FnMut(&ReplayGeometry) -> Result<(), String>,
    ) -> Option<String> {
        let mut error = None;
        let mut index = 0;
        while index < self.current.len() {
            if let Err(message) = check(&self.current[index].geometry) {
                let run = self.current.remove(index);
                if self.kind == Mode::Swarm {
                    self.queued.push(run);
                }
                error = Some(message);
            } else {
                index += 1;
            }
        }
        if error.is_some() && self.kind != Mode::Swarm {
            self.queued.clear();
        } else if error.is_some() {
            self.queued.sort_unstable_by_key(|run| run.manifest.episode);
        }
        self.trim();
        error
    }
}

struct Loop {
    run: Option<String>,
    playback: Playback,
    hold: u32,
    paused: bool,
    error: Option<String>,
}

struct Poll {
    request: u64,
    boundary: Option<u64>,
    worker: JoinHandle<Result<Discovery, String>>,
}

#[derive(Clone, Default)]
pub struct TrainingView {
    pub run: String,
    pub course: String,
    pub profile_id: Option<&'static str>,
    pub profile_label: Option<&'static str>,
    pub origin: Option<&'static str>,
    pub status: String,
    pub stale: bool,
    pub elapsed_seconds: Option<f64>,
    pub applied_ticks: Option<u64>,
    pub optimized_ticks: Option<u64>,
    pub native_successes: Option<u64>,
    pub episodes: Option<u64>,
    pub best_reward: Option<f64>,
    pub mean_reward: Option<f64>,
    pub max_progress: Option<f64>,
    pub highest_landed: Option<u64>,
    pub target_count: Option<usize>,
    pub landed_rates: Vec<Option<f64>>,
    pub evaluation: Option<Evaluation>,
    pub previous_evaluation: Option<Evaluation>,
    pub effective: Vec<String>,
}

impl TrainingView {
    fn from_metrics(
        run: &str,
        course: &str,
        origin: Option<&'static str>,
        metrics: &Metrics,
        previous_evaluation: Option<Evaluation>,
    ) -> Self {
        Self {
            run: crate::training::experiment_id(run),
            course: course.to_owned(),
            profile_id: metrics.profile_id,
            profile_label: metrics.profile_label,
            origin,
            status: metrics.status.clone(),
            stale: metrics.stale,
            elapsed_seconds: metrics.seconds,
            applied_ticks: metrics.ticks,
            optimized_ticks: metrics.trained_ticks,
            native_successes: metrics.training_successes,
            episodes: metrics.training_episodes,
            best_reward: metrics.best_training_reward,
            mean_reward: metrics.latest_mean_reward,
            max_progress: metrics.max_progress.or(metrics.best_training_progress),
            highest_landed: metrics.highest_landed,
            target_count: metrics.target_count,
            landed_rates: metrics.latest_landed_rates.clone(),
            evaluation: metrics.latest_evaluation.clone(),
            previous_evaluation,
            effective: metrics.effective.clone(),
        }
    }

    pub fn active(&self) -> bool {
        matches!(self.status.as_str(), "starting" | "running" | "finalizing")
    }

    pub fn status_label(&self) -> &'static str {
        match self.status.as_str() {
            "starting" => "Starting",
            "running" => "Running",
            "finalizing" => "Saving results",
            "stopped" => "Stopped",
            "completed" => "Run complete",
            "interrupted" => "Interrupted",
            "failed" => "Failed",
            _ => "Unavailable",
        }
    }

    pub fn badge_label(&self) -> &'static str {
        if self.stale {
            return "DELAYED";
        }
        match self.status.as_str() {
            "starting" => "STARTING",
            "running" => "RUNNING",
            "finalizing" => "SAVING",
            "stopped" => "STOPPED",
            "completed" => "DONE",
            "interrupted" => "INTERRUPTED",
            "failed" => "FAILED",
            _ => "UNAVAILABLE",
        }
    }

    pub fn profile_short(&self) -> &str {
        self.profile_id.or(self.profile_label).unwrap_or("—")
    }

    pub fn elapsed_label(&self) -> String {
        format_elapsed(self.elapsed_seconds)
    }

    pub fn ticks_label(&self) -> String {
        format_compact_ticks(self.optimized_ticks.or(self.applied_ticks))
    }

    pub fn finishes_label(&self) -> String {
        match (self.native_successes, self.episodes) {
            (Some(successes), Some(episodes)) => format!("{successes}/{episodes}"),
            (Some(successes), None) => successes.to_string(),
            _ => "—".into(),
        }
    }

    pub fn mean_reward_label(&self) -> String {
        self.mean_reward
            .or(self.best_reward)
            .map_or_else(|| "—".into(), |value| format!("{value:+.2}"))
    }

    pub fn max_progress_label(&self) -> String {
        self.max_progress
            .map_or_else(|| "—".into(), |value| format!("{:.0}%", value * 100.0))
    }
}

pub fn format_elapsed(seconds: Option<f64>) -> String {
    let Some(total) = seconds.filter(|s| s.is_finite() && *s >= 0.0) else {
        return "—".into();
    };
    let secs = total.floor() as u64;
    let hours = secs / 3600;
    let mins = (secs % 3600) / 60;
    let rem = secs % 60;
    if hours > 0 {
        format!("{hours}h {mins:02}m")
    } else if mins > 0 {
        format!("{mins}m {rem:02}s")
    } else {
        format!("{rem}s")
    }
}

pub fn format_compact_ticks(value: Option<u64>) -> String {
    let Some(n) = value else {
        return "—".into();
    };
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

#[derive(Clone)]
pub struct ReplayView {
    pub source: &'static str,
    pub run: Option<String>,
    pub course: Option<String>,
    pub recording: Option<String>,
    pub model_ticks: Option<u64>,
    pub state: &'static str,
    pub cursor: Option<(u32, u32)>,
    pub outcome: Option<Status>,
}

impl ReplayView {
    pub fn outcome_label(&self) -> &'static str {
        match self.outcome {
            Some(Status::Success) => "Course completed",
            Some(Status::Fell) => "Fell",
            Some(Status::Truncated) => "Time limit",
            Some(Status::InvalidPlayerState | Status::PhysicsError) => "Attempt invalid",
            _ => "Outcome unavailable",
        }
    }
}

#[derive(Default)]
pub struct BestLoop {
    mode: Option<Loop>,
    request: u64,
    next_poll: Option<Instant>,
    poll: Option<Poll>,
    tried_boundary: Option<u64>,
    metrics: Option<(String, String, bool, Metrics)>,
    previous_evaluation: Option<Evaluation>,
    background: Option<String>,
    background_run: Option<BackgroundRun>,
    player: Option<u128>,
}

impl BestLoop {
    pub fn training_view(&self) -> Option<TrainingView> {
        let (run, course, _, metrics) = self.metrics.as_ref()?;
        Some(TrainingView::from_metrics(
            run,
            course,
            None,
            metrics,
            self.previous_evaluation.clone(),
        ))
    }

    pub fn background_training_view(&self) -> Option<TrainingView> {
        let bg = self.background_run.as_ref()?;
        Some(TrainingView::from_metrics(
            &bg.run,
            &bg.course,
            Some(bg.origin),
            &bg.metrics,
            None,
        ))
    }

    pub fn replay_view(&self) -> Option<ReplayView> {
        let mode = self.mode.as_ref()?;
        let playback = &mode.playback;
        let source = match playback.kind {
            Mode::Best => "Best",
            Mode::Latest => "Latest",
            Mode::Swarm => "Swarm",
        };
        let swarm = playback.kind == Mode::Swarm;
        let visible = if swarm {
            playback.longest()
        } else {
            playback.current.first()
        };
        let state = match visible {
            Some(_) if mode.paused => "Paused",
            Some(_) => "Playing",
            None if mode.error.is_some() => "Unavailable",
            None => "Waiting",
        };
        let course = visible
            .map(|run| run.manifest.course_id.clone())
            .or_else(|| {
                self.metrics.as_ref().and_then(|(run, course, _, _)| {
                    (mode.run.as_ref() == Some(run)).then(|| course.clone())
                })
            });
        let single = visible.filter(|_| !swarm);
        Some(ReplayView {
            source,
            run: mode.run.as_deref().map(crate::training::experiment_id),
            course,
            recording: single.map(|run| run.manifest.id.clone()),
            model_ticks: None,
            state,
            cursor: visible.map(|run| (run.replay.current().tick, run.replay.last_tick())),
            outcome: single.map(|run| run.manifest.outcome),
        })
    }

    pub fn register(event: &mut RegisterCommandsEvent<'_>) {
        event.commands.extend(
            USAGES
                .iter()
                .map(|usage| NativeCommand::op(&format!("parkour {usage}"), 4)),
        );
    }

    pub fn start(&mut self, player: u128, kind: Mode) -> Result<String, String> {
        let hold = match env::var("PARKOUR_BEST_HOLD_TICKS") {
            Ok(value) => value
                .parse::<u32>()
                .ok()
                .filter(|value| *value <= 40)
                .ok_or("PARKOUR_BEST_HOLD_TICKS must be within 0..40.")?,
            Err(env::VarError::NotPresent) => 8,
            Err(_) => return Err("Invalid PARKOUR_BEST_HOLD_TICKS.".into()),
        };
        self.stop();
        self.player = Some(player);
        self.mode = Some(Loop {
            run: None,
            playback: Playback {
                kind,
                ..Playback::default()
            },
            hold,
            paused: false,
            error: None,
        });
        let label = match kind {
            Mode::Best => "Best",
            Mode::Latest => "Latest",
            Mode::Swarm => "Latest swarm",
        };
        Ok(format!(
            "{label} replay loop enabled for this save's training run."
        ))
    }

    pub fn stop(&mut self) {
        self.mode = None;
        self.request += 1;
        self.next_poll = None;
        self.tried_boundary = None;
    }

    // Keep at most one worker, including across stop/restart. A stale result is
    // joined and dropped here, releasing its whole bounded batch without adoption.
    fn complete_poll(&mut self) -> Option<(Option<u64>, Result<Discovery, String>)> {
        if !self
            .poll
            .as_ref()
            .is_some_and(|poll| poll.worker.is_finished())
        {
            return None;
        }
        let poll = self.poll.take().unwrap();
        let result = poll
            .worker
            .join()
            .unwrap_or_else(|_| Err("Live training read failed.".into()));
        (self.request == poll.request).then_some((poll.boundary, result))
    }

    pub fn block_changed(&mut self, cell: [i32; 3]) {
        if let Some(mode) = &mut self.mode
            && let Some(error) = mode.playback.invalidate(|geometry| {
                if geometry.contains(cell) {
                    Err("Course geometry changed.".into())
                } else {
                    Ok(())
                }
            })
        {
            mode.error = Some(error);
        }
    }

    pub fn active(&self) -> bool {
        self.mode.is_some()
    }

    pub fn control(
        &mut self,
        host: &dyn Host,
        level: LevelRef,
        action: &str,
    ) -> Result<String, String> {
        let mode = self.mode.as_mut().ok_or("Start a live ghost first.")?;
        if let Some(error) = mode.playback.invalidate(|geometry| {
            geometry.validate(|p| level.is_loaded(host, p), |p| level.block_state(host, p))
        }) {
            mode.error = Some(error.clone());
            return Err(error);
        }
        match action {
            "play" => mode.paused = false,
            "pause" => mode.paused = true,
            "reset" | "restart" => {
                mode.paused = action == "reset";
                mode.playback.rewind();
            }
            "step" => {
                mode.paused = true;
                mode.playback.first_tick = false;
                if let Some(current) = mode.playback.longest() {
                    let tick = (current.replay.current().tick + 1).min(current.replay.last_tick());
                    for run in &mut mode.playback.current {
                        run.replay.seek(tick);
                    }
                }
            }
            _ => return Err("Choose Play, Pause, Reset or Step.".into()),
        }
        Ok(self.status())
    }

    pub fn is_swarm(&self) -> bool {
        self.mode
            .as_ref()
            .is_some_and(|mode| mode.playback.kind == Mode::Swarm)
    }

    pub fn is_playing(&self) -> bool {
        self.mode.as_ref().is_some_and(|mode| !mode.paused)
    }

    pub fn client_tick(&mut self, in_overworld: bool) {
        if in_overworld
            && let Some(mode) = &mut self.mode
            && !mode.paused
        {
            mode.playback.tick(mode.hold);
        }
    }

    pub fn poses(&self) -> impl Iterator<Item = (Frame, [f32; 2])> + '_ {
        self.mode
            .iter()
            .flat_map(|mode| &mode.playback.current)
            .map(|run| (run.replay.current(), run.replay.current_orientation()))
    }

    pub fn status(&self) -> String {
        let mut lines = self.hud();
        if !self.is_swarm()
            && let Some((frame, [yaw, pitch])) = self.poses().next()
        {
            lines.push(format!(
                "Ghost XYZ {:?} yaw {yaw} pitch {pitch}",
                frame.position
            ));
        }
        if let Some(mode) = &self.mode {
            lines.push(
                if mode.paused {
                    "Ghost playback paused"
                } else {
                    "Ghost playback playing"
                }
                .into(),
            );
            if let Some(run) = &mode.run {
                lines.push(format!(
                    "Experiment {}",
                    crate::training::experiment_id(run)
                ));
            }
            if mode.error.is_some() {
                lines.push("Live recording needs attention. See the Horizon log.".into());
            }
        } else {
            lines.push("Replay loop is off.".into());
        }
        lines.join("\n")
    }

    pub fn hud(&self) -> Vec<String> {
        fn count(value: Option<u64>) -> String {
            value.map_or("—".into(), |n| n.to_string())
        }
        fn number(value: Option<f64>, precision: usize) -> String {
            value.map_or("—".into(), |n| format!("{n:.precision$}"))
        }
        let mut lines = Vec::new();
        if let Some((_, course, custom, m)) = &self.metrics {
            // M1 IDs are validated ASCII, so truncation stays on a character boundary.
            let course = if course.len() > 25 {
                format!("{}…", &course[..24])
            } else {
                course.clone()
            };
            let stale = if m.stale { " | stale" } else { "" };
            lines.push(format!(
                "Training {course} | {} | {}s{stale}",
                m.status,
                number(m.seconds, 1),
            ));
            if m.ordered_route {
                lines.push("Six-jump-style route | Action v3 | Observation v2".into());
            }
            lines.push(format!(
                "Applied {} ticks | Optimized {} ticks",
                count(m.ticks),
                count(m.trained_ticks),
            ));
            lines.push(format!(
                "Native completions {} / {} episodes",
                count(m.training_successes),
                count(m.training_episodes),
            ));
            let proximity = if *custom {
                "Grounded goal proximity"
            } else if m.autonomous {
                "Native finish indicator"
            } else {
                "Route progress"
            };
            lines.push(format!(
                "Best shaped return {} | {proximity} {}",
                number(m.best_training_reward, 3),
                m.best_training_progress
                    .map_or("—".into(), |p| format!("{:.1}%", p * 100.0)),
            ));
            if let Some(eval) = &m.latest_evaluation {
                lines.push(format!(
                    "Eval success at {} optimized | Sampled {:.0}% | Greedy {:.0}%",
                    eval.trained_ticks,
                    eval.sampled_success_rate * 100.0,
                    eval.greedy_success_rate * 100.0,
                ));
            }
        }
        if let Some(background) = &self.background {
            lines.push(background.clone());
        }
        if let Some(mode) = &self.mode {
            let kind = mode.playback.kind;
            if kind == Mode::Swarm {
                let playback = &mode.playback;
                let (tick, end) = playback.longest().map_or((0, 0), |run| {
                    (run.replay.current().tick, run.replay.last_tick())
                });
                let episodes = playback
                    .current
                    .iter()
                    .map(|run| run.manifest.episode.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                lines.push(format!(
                    "Latest swarm | {} ghosts | Playback {tick}/{end} | {} queued | {} skipped",
                    playback.current.len(),
                    playback.queued.len(),
                    playback.skipped,
                ));
                if !episodes.is_empty() {
                    lines.push(format!("Ghost episodes {episodes}"));
                }
                if mode.error.is_some() {
                    lines.push("Swarm recording unavailable. See Horizon log.".into());
                }
            } else if let Some(run) = mode.playback.current.first() {
                let m = &run.manifest;
                let queued = if !mode.playback.queued.is_empty() {
                    if kind == Mode::Best {
                        " | New best queued"
                    } else {
                        " | New attempt queued"
                    }
                } else if mode.error.is_some() {
                    " | New recording unavailable"
                } else {
                    ""
                };
                lines.push(format!(
                    "{} ghost {} | Playback {}/{}{queued}",
                    if kind == Mode::Latest {
                        "Latest"
                    } else {
                        "Best"
                    },
                    m.id,
                    run.replay.current().tick,
                    m.ticks
                ));
                let proximity = if self
                    .metrics
                    .as_ref()
                    .is_some_and(|(_, _, custom, _)| *custom)
                {
                    "Grounded goal proximity"
                } else {
                    "Route progress"
                };
                lines.push(format!(
                    "Native {:?} | Return {:.3} | {proximity} {:.1}%",
                    m.outcome,
                    m.reward,
                    m.progress * 100.0
                ));
            } else {
                let message = if mode.run.is_none() {
                    "Waiting for this save's run"
                } else if mode.error.is_some() {
                    "Recording unavailable. See Horizon log."
                } else {
                    "Waiting for a complete recording"
                };
                lines.push(format!(
                    "{} ghost | {}",
                    if kind == Mode::Best { "Best" } else { "Latest" },
                    message
                ));
            }
        }
        lines
    }

    pub fn server_tick(
        &mut self,
        host: &dyn Host,
        level: LevelRef,
        owner: Option<u128>,
        world: &str,
    ) {
        if self.player != owner {
            self.stop();
            self.metrics = None;
            self.previous_evaluation = None;
            self.background = None;
            self.background_run = None;
            self.player = owner;
        }
        if owner.is_none() {
            return;
        }
        if let Some(mode) = &mut self.mode
            && let Some(error) = mode
                .playback
                .invalidate(|geometry| geometry.check_loaded(|cell| level.is_loaded(host, cell)))
        {
            mode.error = Some(error);
        }
        if let Some((boundary, result)) = self.complete_poll() {
            self.receive(host, level, boundary, result);
        }

        let boundary = self
            .mode
            .as_ref()
            .filter(|mode| !mode.paused)
            .and_then(|mode| mode.playback.boundary(mode.hold))
            .filter(|cycle| Some(*cycle) != self.tried_boundary);
        let now = Instant::now();
        if self.poll.is_none()
            && (boundary.is_some() || self.next_poll.is_none_or(|next| now >= next))
            && let Some(height) = level.height(host)
        {
            let standing = horizon_client::pose::Pose::Standing.dimensions(1.0);
            let selected = self.mode.as_ref().and_then(|mode| mode.run.clone());
            let world = world.to_owned();
            let known = self.mode.as_ref().map_or(0, |mode| mode.playback.known());
            let kind = self.mode.as_ref().map(|mode| mode.playback.kind);
            let worker = thread::Builder::new()
                .name("parkour-live-training".into())
                .spawn(move || {
                    best_files::sample(
                        &world,
                        selected.as_deref(),
                        kind,
                        known,
                        height,
                        [f64::from(standing.width), f64::from(standing.height)],
                    )
                });
            self.next_poll = Some(now + POLL);
            match worker {
                Ok(worker) => {
                    self.poll = Some(Poll {
                        request: self.request,
                        boundary,
                        worker,
                    });
                    self.tried_boundary = boundary.or(self.tried_boundary);
                }
                Err(error) => log::warn!("Could not poll Parkour training files: {error}"),
            }
        }
    }

    fn receive(
        &mut self,
        host: &dyn Host,
        level: LevelRef,
        boundary: Option<u64>,
        result: Result<Discovery, String>,
    ) {
        match result {
            Ok(Discovery::Associated(sample)) => {
                self.background = sample.background;
                self.background_run = sample.background_run.map(|bg| *bg);
                match sample.metrics {
                    Ok(metrics) => self.update_training_metrics(
                        sample.run.clone(),
                        sample.course,
                        sample.custom_course,
                        metrics,
                    ),
                    Err(error) => {
                        log::debug!("Parkour training metrics unavailable: {error}");
                        if let Some((run, _, _, metrics)) = &mut self.metrics {
                            if *run == sample.run {
                                metrics.stale = true;
                                metrics.effective = vec![archived_config::UNAVAILABLE.into()];
                            } else {
                                self.metrics = None;
                                self.previous_evaluation = None;
                            }
                        }
                    }
                }
                if let Some(mode) = &mut self.mode {
                    if mode.run.as_ref() != Some(&sample.run) {
                        mode.playback = Playback {
                            kind: mode.playback.kind,
                            ..Playback::default()
                        };
                        self.tried_boundary = None;
                    }
                    mode.run = Some(sample.run);
                    match sample.candidates {
                        Ok(batch) => {
                            mode.error = batch.diagnostic.clone();
                            mode.playback.ingest(batch);
                        }
                        Err(error) => {
                            log::warn!("Parkour recording unavailable: {error}");
                            mode.error = Some(error);
                        }
                    }
                }
            }
            other => {
                self.metrics = None;
                self.previous_evaluation = None;
                match other {
                    Ok(Discovery::Unassociated {
                        notice,
                        background_run,
                    }) => {
                        self.background = notice;
                        self.background_run = background_run.map(|bg| *bg);
                    }
                    Err(error) => {
                        log::debug!("Parkour save association unavailable: {error}");
                        self.background =
                            Some("Training status unavailable. See Horizon log.".into());
                        self.background_run = None;
                    }
                    Ok(Discovery::Associated(_)) => unreachable!(),
                }
                if let Some(mode) = &mut self.mode {
                    mode.run = None;
                    mode.playback = Playback {
                        kind: mode.playback.kind,
                        ..Playback::default()
                    };
                    mode.error = None;
                    self.tried_boundary = None;
                }
            }
        }
        if let Some(mode) = &mut self.mode
            && mode
                .playback
                .ready(if mode.paused { None } else { boundary }, mode.hold)
            && let Err(error) = mode.playback.restart(|geometry| {
                geometry.validate(
                    |cell| level.is_loaded(host, cell),
                    |cell| level.block_state(host, cell),
                )
            })
        {
            mode.error = Some(error);
        }
    }

    fn update_training_metrics(
        &mut self,
        run: String,
        course: String,
        custom: bool,
        metrics: Metrics,
    ) {
        let previous = self
            .metrics
            .as_ref()
            .filter(|(old_run, old_course, _, _)| old_run == &run && old_course == &course)
            .and_then(|(_, _, _, old)| old.latest_evaluation.as_ref());
        match previous.zip(metrics.latest_evaluation.as_ref()) {
            Some((old, new)) if old.trained_ticks < new.trained_ticks => {
                self.previous_evaluation = Some(old.clone());
            }
            Some((old, new)) if old.trained_ticks == new.trained_ticks => {}
            _ => self.previous_evaluation = None,
        }
        self.metrics = Some((run, course, custom, metrics));
    }
}

#[cfg(test)]
mod parkour_replay_tests {
    use super::*;
    use crate::best_files::parkour_replay_tests::example;

    #[test]
    fn training_view_compares_distinct_evaluations_only_within_the_same_run() {
        let metrics = |tick| {
            serde_json::from_value(serde_json::json!({
                "status": "running",
                "trained_ticks": tick,
                "training_successes": 0,
                "training_episodes": 12,
                "best_training_progress": 0.99,
                "latest_evaluation": {
                    "trained_ticks": tick,
                    "sampled_success_rate": 0.25,
                    "greedy_success_rate": 0.0,
                },
            }))
            .unwrap()
        };
        let mut live = BestLoop::default();
        live.update_training_metrics("run-a".into(), "course-a".into(), true, metrics(100));
        assert!(live.training_view().unwrap().previous_evaluation.is_none());
        for _ in 0..2 {
            live.update_training_metrics("run-a".into(), "course-a".into(), true, metrics(200));
            let view = live.training_view().unwrap();
            assert_eq!(view.optimized_ticks, Some(200));
            assert_eq!(view.native_successes, Some(0));
            assert_eq!(view.previous_evaluation.unwrap().trained_ticks, 100);
        }
        live.update_training_metrics("run-b".into(), "course-a".into(), true, metrics(300));
        assert!(live.training_view().unwrap().previous_evaluation.is_none());
    }

    #[test]
    fn live_labels_distinguish_worker_outcomes_and_ghost_modes() {
        let metrics = serde_json::from_str(r#"{
            "status":"failed","ticks":4120,"trained_ticks":4096,"training_episodes":10,
            "training_successes":0,"best_training_reward":-0.25,"best_training_progress":0.99,
            "latest_evaluation":{"trained_ticks":4096,"sampled_success_rate":0.25,"greedy_success_rate":0.0}
        }"#).unwrap();
        let mut live = BestLoop {
            metrics: Some(("run-a".into(), "course-a".into(), true, metrics)),
            ..BestLoop::default()
        };
        let text = live.hud().join("\n");
        assert!(text.contains("course-a | failed"));
        assert!(text.contains("Applied 4120 ticks | Optimized 4096 ticks"));
        assert!(text.contains("Native completions 0 / 10 episodes"));
        assert!(text.contains("Best shaped return -0.250 | Grounded goal proximity 99.0%"));
        assert!(text.contains("Sampled 25% | Greedy 0%"));

        for (kind, label) in [
            (Mode::Best, "Best ghost train-00000001"),
            (Mode::Latest, "Latest ghost train-00000001"),
            (Mode::Swarm, "Latest swarm | 1 ghosts"),
        ] {
            let mut playback = Playback {
                kind,
                ..Playback::default()
            };
            playback.queue(example(1));
            playback.restart(|_| Ok(())).unwrap();
            live.mode = Some(Loop {
                run: Some("run-a".into()),
                playback,
                hold: 0,
                paused: false,
                error: None,
            });
            let text = live.hud().join("\n");
            let view = live.replay_view().unwrap();
            assert_eq!(view.cursor, Some((0, 2)));
            assert_eq!(view.state, "Playing");
            assert!(text.contains(label));
            assert!(text.contains("Playback 0/2"));
            if kind == Mode::Swarm {
                assert!(text.contains("Ghost episodes 1"));
            }
        }
    }

    fn visible(playback: &Playback) -> (u64, u32) {
        let current = playback.current.first().unwrap();
        (current.manifest.episode, current.replay.current().tick)
    }

    #[test]
    fn best_and_latest_keep_single_ghost_boundary_and_invalid_update_behavior() {
        for kind in [Mode::Best, Mode::Latest] {
            let mut playback = Playback {
                kind,
                ..Playback::default()
            };
            playback.queue(example(1));
            playback.restart(|_| Ok(())).unwrap();
            for episode in 2..=100 {
                playback.queue(example(episode));
                assert_eq!(playback.current.len(), 1);
                assert_eq!(playback.queued.len(), 1);
            }
            assert_eq!(visible(&playback), (1, 0));
            assert_eq!(playback.known(), 100);
            assert!(!playback.ready(Some(playback.cycle), 0));
            assert!(
                playback
                    .restart(|_| Err("geometry unavailable".into()))
                    .is_err()
            );
            assert_eq!(visible(&playback), (1, 0));
            assert!(playback.queued.is_empty());
        }
    }

    #[test]
    fn skipped_batches_advance_the_cursor_even_without_a_valid_recording() {
        let mut playback = Playback {
            kind: Mode::Swarm,
            ..Playback::default()
        };
        playback.ingest(best_files::Batch {
            through: 10_000,
            skipped: 10_000,
            ..best_files::Batch::default()
        });
        assert_eq!(playback.known(), 10_000);
        assert!(playback.queued.is_empty());
        playback.ingest(best_files::Batch {
            recordings: vec![example(10_001)],
            through: 10_002,
            skipped: 1,
            ..best_files::Batch::default()
        });
        assert_eq!(playback.known(), 10_002);
        assert_eq!(playback.skipped, 10_001);
        playback.restart(|_| Ok(())).unwrap();
        assert_eq!(visible(&playback), (10_001, 0));
    }

    #[test]
    fn swarm_bounds_many_short_attempts_and_releases_evicted_ownership() {
        let mut playback = Playback {
            kind: Mode::Swarm,
            ..Playback::default()
        };
        let first = example(1);
        let owners = first.geometry.ownership_probe();
        playback.queue(first);
        for episode in 2..=10_000 {
            playback.queue(example(episode));
            assert!(playback.queued.len() <= SWARM_QUEUED);
        }
        assert_eq!(owners(), 0);
        assert_eq!(playback.skipped, 10_000 - SWARM_QUEUED as u64);
        let mut checks = 0;
        playback
            .restart(|_| {
                checks += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(checks, SWARM_VISIBLE);
        assert_eq!(playback.current.len(), SWARM_VISIBLE);
        assert_eq!(playback.queued.len(), SWARM_QUEUED - SWARM_VISIBLE);
        assert!(
            playback
                .current
                .iter()
                .all(|c| c.replay.current().tick == 0)
        );
        assert!(
            playback
                .current
                .windows(2)
                .all(|w| w[0].manifest.episode < w[1].manifest.episode)
        );
    }

    #[test]
    fn swarm_enforces_aggregate_frames_and_source_bytes() {
        use crate::replay::{Episode, Replay, Status};
        let mut playback = Playback {
            kind: Mode::Swarm,
            ..Playback::default()
        };
        let course = crate::parkour_replay_fixtures::recording().0;
        for episode in 1..=100 {
            let mut candidate = example(episode);
            let mut frames = vec![candidate.replay.frames()[1]; 1201];
            frames[0] = candidate.replay.frames()[0];
            frames[1200] = candidate.replay.last();
            for (i, frame) in frames.iter_mut().enumerate() {
                frame.tick = i as u32;
                frame.status = if i == 1200 {
                    Status::Success
                } else {
                    Status::Running
                };
            }
            candidate.replay = Replay::new(
                &course,
                Episode {
                    course: course.id.0.clone(),
                    action_version: Some(3),
                    frames,
                },
            )
            .unwrap();
            candidate.source_bytes = best_files::SWARM_TRACE_BYTES as usize;
            playback.queue(candidate);
            assert!(
                playback
                    .current
                    .iter()
                    .chain(&playback.queued)
                    .map(|c| c.replay.frames().len())
                    .sum::<usize>()
                    <= SWARM_RETAINED_FRAMES
            );
            assert!(
                playback
                    .current
                    .iter()
                    .chain(&playback.queued)
                    .map(|c| c.source_bytes)
                    .sum::<usize>()
                    <= SWARM_RETAINED_BYTES
            );
            if episode % 10 == 0 {
                playback.restart(|_| Ok(())).unwrap();
            }
        }
        // Independently exercise the frame ceiling with small source accounting.
        for c in &mut playback.current {
            c.source_bytes = 1;
        }
        for c in &mut playback.queued {
            c.source_bytes = 1;
        }
        for episode in 101..=200 {
            let mut c = example(episode);
            // Source accounting deliberately small; long replay ownership remains real.
            let mut frames = vec![c.replay.frames()[1]; 1201];
            frames[0] = c.replay.frames()[0];
            frames[1200] = c.replay.last();
            for (i, frame) in frames.iter_mut().enumerate() {
                frame.tick = i as u32;
            }
            c.replay = Replay::new(
                &course,
                Episode {
                    course: course.id.0.clone(),
                    action_version: Some(3),
                    frames,
                },
            )
            .unwrap();
            c.source_bytes = 1;
            playback.queue(c);
            assert!(
                playback
                    .current
                    .iter()
                    .chain(&playback.queued)
                    .map(|c| c.replay.frames().len())
                    .sum::<usize>()
                    <= SWARM_RETAINED_FRAMES
            );
        }
        assert_eq!(playback.queued.last().unwrap().manifest.episode, 200);
        playback.restart(|_| Ok(())).unwrap();
        assert_eq!(playback.current.last().unwrap().manifest.episode, 200);
    }

    #[test]
    fn swarm_bounds_real_geometry_reads_and_eventually_discards_unavailable_chunks() {
        let mut playback = Playback {
            kind: Mode::Swarm,
            ..Playback::default()
        };
        let course = crate::parkour_replay_fixtures::recording().0;
        for episode in 1..=16 {
            let mut c = example(episode);
            c.geometry =
                ReplayGeometry::for_course(&course, (-64, 384), [-1, 63, 0], [30, 78, 31]).unwrap();
            playback.queue(c);
        }
        let reads = std::cell::Cell::new(0);
        playback
            .restart(|g| {
                g.validate(
                    |_| true,
                    |cell| {
                        reads.set(reads.get() + 1);
                        Some(
                            match cell {
                                [-1, 63, 0] => "minecraft:stone",
                                [1, 63, 2] => "minecraft:cobblestone",
                                _ => "minecraft:air",
                            }
                            .into(),
                        )
                    },
                )
            })
            .unwrap();
        assert_eq!(reads.get(), SWARM_VALIDATION_CELLS);
        assert_eq!(playback.current.len(), 4);
        assert_eq!(playback.queued.len(), 12);
        playback.invalidate(|_| Err("unloaded".into()));
        assert!(playback.current.is_empty());
        for _ in 0..12 {
            let mut cells = 0;
            let _ = playback.restart(|g| {
                cells += g.validation_cells();
                g.validate(|_| false, |_| panic!("must not read unloaded cells"))
            });
            assert!(cells <= SWARM_VALIDATION_CELLS);
        }
        assert!(playback.queued.is_empty());
        assert_eq!(playback.skipped, 16);
        playback.queue(example(17));
        playback.restart(|_| Ok(())).unwrap();
        assert_eq!(visible(&playback), (17, 0));
    }

    #[test]
    fn stopping_during_a_poll_discards_the_result_and_releases_its_batch() {
        let mut live = BestLoop::default();
        let candidate = example(1);
        let owners = candidate.geometry.ownership_probe();
        let (release, wait) = std::sync::mpsc::channel();
        live.poll = Some(Poll {
            request: live.request,
            boundary: None,
            worker: thread::spawn(move || {
                wait.recv().unwrap();
                Ok(Discovery::Associated(best_files::Sample {
                    run: "run-stopped".into(),
                    course: "native-test".into(),
                    custom_course: false,
                    background: None,
                    background_run: None,
                    metrics: Err("fixture".into()),
                    candidates: Ok(best_files::Batch {
                        recordings: vec![candidate],
                        through: 1,
                        ..best_files::Batch::default()
                    }),
                }))
            }),
        });
        live.stop();
        assert!(live.complete_poll().is_none());
        assert_eq!(owners(), 1);
        live.start(42, Mode::Swarm).unwrap();
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !live.poll.as_ref().unwrap().worker.is_finished() {
            assert!(Instant::now() < deadline, "fixture worker did not finish");
            thread::yield_now();
        }
        assert!(live.complete_poll().is_none());
        assert!(live.poll.is_none());
        let mode = live.mode.as_ref().unwrap();
        assert!(mode.playback.current.is_empty());
        assert!(mode.playback.queued.is_empty());
        assert_eq!(mode.playback.known(), 0);
        assert_eq!(owners(), 0);
    }

    #[test]
    fn queues_several_updates_and_installs_the_newest_at_tick_zero_only_at_boundary() {
        let mut playback = Playback::default();
        playback.queue(example(1));
        assert!(playback.ready(None, 2));
        playback.restart(|_| Ok(())).unwrap();
        assert_eq!(visible(&playback), (1, 0));
        playback.tick(2);
        playback.tick(2);
        assert_eq!(visible(&playback), (1, 1));

        playback.queue(example(3));
        playback.queue(example(4));
        playback.queue(example(2));
        assert_eq!(playback.known(), 4);
        assert!(!playback.ready(Some(playback.cycle), 2));
        assert_eq!(visible(&playback), (1, 1));
        playback.tick(2);
        assert_eq!(visible(&playback), (1, 2));
        playback.tick(2);
        assert!(playback.boundary(2).is_none());
        playback.tick(2);
        let boundary = playback.boundary(2).unwrap();
        assert!(!playback.ready(Some(boundary - 1), 2));
        assert!(playback.ready(Some(boundary), 2));
        playback.restart(|_| Ok(())).unwrap();
        assert_eq!(visible(&playback), (4, 0));
    }

    #[test]
    fn repeats_unchanged_when_updates_are_missing_invalid_or_slow() {
        let mut playback = Playback::default();
        playback.queue(example(1));
        playback.restart(|_| Ok(())).unwrap();

        for _ in 0..100 {
            for _ in 0..(3 + BOUNDARY_WAIT) {
                playback.tick(0);
            }
            assert_eq!(visible(&playback), (1, 0));
        }

        playback.queue(example(2));
        for _ in 0..(3 + BOUNDARY_WAIT) {
            playback.tick(0);
        }
        assert_eq!(visible(&playback), (1, 0));
        assert_eq!(playback.known(), 2);
        for _ in 0..3 {
            playback.tick(0);
        }
        assert!(playback.boundary(0).is_some());
        assert!(
            playback
                .restart(|_| Err("world geometry mismatch".into()))
                .is_err()
        );
        assert_eq!(visible(&playback), (1, 0));
    }

    #[test]
    fn swarm_queues_every_attempt_and_starts_them_at_the_same_tick() {
        use crate::replay::{Episode, Replay};

        let mut playback = Playback {
            kind: Mode::Swarm,
            ..Playback::default()
        };
        playback.queue(example(8));
        playback.restart(|_| Ok(())).unwrap();
        playback.tick(1);
        playback.tick(1);
        for episode in 9..12 {
            playback.queue(example(episode));
        }
        let (course, original) = crate::parkour_replay_fixtures::recording();
        let mut frames = original.frames().to_vec();
        frames.insert(
            2,
            Frame {
                tick: 2,
                ..frames[1]
            },
        );
        frames[3].tick = 3;
        let mut longer = example(12);
        longer.replay = Replay::new(
            &course,
            Episode {
                course: course.id.0.clone(),
                action_version: Some(3),
                frames,
            },
        )
        .unwrap();
        playback.queue(longer);
        playback.queue(example(11));
        assert_eq!(visible(&playback), (8, 1));
        assert!(!playback.ready(Some(playback.cycle), 1));
        for _ in 0..(BOUNDARY_WAIT + 3) {
            playback.tick(1);
        }
        assert_eq!(visible(&playback), (8, 2)); // A slow read holds the batch boundary.
        assert!(playback.ready(playback.boundary(1), 1));
        playback.restart(|_| Ok(())).unwrap();
        let ghosts = |playback: &Playback| {
            playback
                .current
                .iter()
                .map(|run| (run.manifest.episode, run.replay.current().tick))
                .collect::<Vec<_>>()
        };
        assert_eq!(ghosts(&playback), [(9, 0), (10, 0), (11, 0), (12, 0)]);
        assert!(playback.queued.is_empty());
        playback.tick(1);
        playback.tick(1);
        assert_eq!(ghosts(&playback), [(9, 1), (10, 1), (11, 1), (12, 1)]);
        playback.tick(1);
        assert!(playback.boundary(0).is_none());
        playback.tick(1);
        assert_eq!(ghosts(&playback), [(9, 2), (10, 2), (11, 2), (12, 3)]);
        assert!(playback.boundary(0).is_some());
    }

    #[test]
    fn swarm_retries_unavailable_geometry_without_losing_other_attempts() {
        let mut playback = Playback {
            kind: Mode::Swarm,
            ..Playback::default()
        };
        playback.queue(example(1));
        playback.queue(example(2));
        let mut calls = 0;
        assert!(
            playback
                .restart(|_| {
                    calls += 1;
                    if calls == 1 {
                        Err("chunk unavailable".into())
                    } else {
                        Ok(())
                    }
                })
                .is_err()
        );
        assert_eq!(visible(&playback), (2, 0));
        assert_eq!(playback.known(), 2);
        assert_eq!(playback.queued[0].manifest.episode, 1);
        playback.queue(example(3));
        playback.restart(|_| Ok(())).unwrap();
        assert_eq!(
            playback
                .current
                .iter()
                .map(|run| run.manifest.episode)
                .collect::<Vec<_>>(),
            [1, 3]
        );
    }
}
