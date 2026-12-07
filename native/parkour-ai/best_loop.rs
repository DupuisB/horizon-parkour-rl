use crate::{
    archived_config,
    best_files::{self, BackgroundRun, Candidate, Discovery, Evaluation, Metrics, Mode},
    replay::Frame,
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

#[path = "live_run_view.rs"]
mod live_run_view;
pub use live_run_view::{ReplayView, TrainingView, format_compact_ticks, format_elapsed};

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
            // Course IDs are validated ASCII, so truncation stays on a character boundary.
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
#[path = "best_loop_tests.rs"]
mod parkour_replay_tests;
