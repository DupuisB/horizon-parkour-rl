use crate::{
    best_files::{self, Candidate, Metrics, Mode},
    replay::Frame,
    replay_geometry::ReplayGeometry,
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
        for next in self.queued.drain(..) {
            match validate(&next.geometry) {
                Ok(()) => accepted.push(next),
                Err(message) => {
                    if self.kind == Mode::Swarm {
                        deferred.push(next);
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
                let run = self.current.swap_remove(index);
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
        error
    }
}

struct Loop {
    run: Option<String>,
    playback: Playback,
    hold: u32,
    error: Option<String>,
}

struct Poll {
    request: u64,
    boundary: Option<u64>,
    worker: JoinHandle<Result<best_files::Sample, String>>,
}

#[derive(Default)]
pub struct BestLoop {
    mode: Option<Loop>,
    request: u64,
    next_poll: Option<Instant>,
    poll: Option<Poll>,
    tried_boundary: Option<u64>,
    metrics: Option<(String, String, Metrics)>,
    player: Option<u128>,
}

impl BestLoop {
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
            error: None,
        });
        let label = match kind {
            Mode::Best => "Best",
            Mode::Latest => "Latest",
            Mode::Swarm => "Latest swarm",
        };
        Ok(format!(
            "{label} replay loop enabled for the latest managed experiment."
        ))
    }

    pub fn stop(&mut self) {
        self.mode = None;
        self.request += 1;
        self.next_poll = None;
        self.tried_boundary = None;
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

    pub fn is_swarm(&self) -> bool {
        self.mode
            .as_ref()
            .is_some_and(|mode| mode.playback.kind == Mode::Swarm)
    }

    pub fn client_tick(&mut self, in_overworld: bool) {
        if in_overworld && let Some(mode) = &mut self.mode {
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
            if let Some(run) = &mode.run {
                lines.push(format!(
                    "Experiment {}",
                    crate::training::experiment_id(run)
                ));
            }
            if let Some(error) = &mode.error {
                lines.push(error.clone());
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
        if let Some((_, course, m)) = &self.metrics {
            // M1 IDs are validated ASCII, so truncation stays on a character boundary.
            let course = if course.len() > 25 {
                format!("{}…", &course[..24])
            } else {
                course.clone()
            };
            let stale = if m.stale { " | stale" } else { "" };
            lines.push(format!(
                "PPO {course} | {} | {} ticks | {}s{stale}",
                m.status,
                count(m.ticks),
                number(m.seconds, 1),
            ));
            lines.push(format!(
                "Episodes {} | Successes {} | Best reward {} | Progress {}%",
                count(m.training_episodes),
                count(m.training_successes),
                number(m.best_training_reward, 3),
                number(m.best_training_progress.map(|p| p * 100.0), 1),
            ));
        }
        if let Some(mode) = &self.mode {
            let kind = mode.playback.kind;
            if kind == Mode::Swarm {
                let playback = &mode.playback;
                let (tick, end) = playback.longest().map_or((0, 0), |run| {
                    (run.replay.current().tick, run.replay.last_tick())
                });
                lines.push(format!(
                    "Latest swarm | {} ghosts | {tick}/{end} | {} queued",
                    playback.current.len(),
                    playback.queued.len()
                ));
                if let Some(error) = &mode.error {
                    lines.push(crate::training::clean_line(error, 90));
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
                    " | Latest unavailable"
                } else {
                    ""
                };
                lines.push(format!(
                    "{}Ghost {} @ {} env ticks | {}/{}{queued}",
                    if kind == Mode::Latest { "Latest " } else { "" },
                    m.id,
                    m.env_ticks,
                    run.replay.current().tick,
                    m.ticks
                ));
                lines.push(format!(
                    "Ghost {:?} | Reward {:.3} | Progress {:.1}%",
                    m.outcome,
                    m.reward,
                    m.progress * 100.0
                ));
            } else {
                let message = mode
                    .error
                    .as_deref()
                    .unwrap_or("Waiting for a complete training recording.");
                lines.push(format!(
                    "{} ghost | {}",
                    if kind == Mode::Best { "Best" } else { "Latest" },
                    crate::training::clean_line(message, 90)
                ));
            }
        }
        lines
    }

    pub fn server_tick(&mut self, host: &dyn Host, level: LevelRef, owner: Option<u128>) {
        if self.player != owner {
            self.stop();
            self.metrics = None;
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
        if self
            .poll
            .as_ref()
            .is_some_and(|poll| poll.worker.is_finished())
        {
            let poll = self.poll.take().unwrap();
            if self.request == poll.request {
                let result = poll
                    .worker
                    .join()
                    .unwrap_or_else(|_| Err("Live training read failed.".into()));
                self.receive(host, level, poll.boundary, result);
            }
        }

        let boundary = self
            .mode
            .as_ref()
            .and_then(|mode| mode.playback.boundary(mode.hold))
            .filter(|cycle| Some(*cycle) != self.tried_boundary);
        let now = Instant::now();
        if self.poll.is_none()
            && (boundary.is_some() || self.next_poll.is_none_or(|next| now >= next))
            && let Some(height) = level.height(host)
        {
            let standing = horizon_client::pose::Pose::Standing.dimensions(1.0);
            let selected = self.mode.as_ref().and_then(|mode| mode.run.clone());
            let known = self.mode.as_ref().map_or(0, |mode| mode.playback.known());
            let kind = self.mode.as_ref().map(|mode| mode.playback.kind);
            let worker = thread::Builder::new()
                .name("parkour-live-training".into())
                .spawn(move || {
                    best_files::sample(
                        selected,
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
        result: Result<best_files::Sample, String>,
    ) {
        match result {
            Ok(sample) => {
                match sample.metrics {
                    Ok(metrics) => {
                        self.metrics = Some((sample.run.clone(), sample.course, metrics))
                    }
                    Err(error) => {
                        log::debug!("Parkour training metrics unavailable: {error}");
                        if let Some((run, _, metrics)) = &mut self.metrics {
                            if *run == sample.run {
                                metrics.stale = true;
                            } else {
                                self.metrics = None;
                            }
                        }
                    }
                }
                if let Some(mode) = &mut self.mode {
                    mode.run = Some(sample.run);
                    match sample.candidates {
                        Ok(candidates) => {
                            for candidate in candidates {
                                mode.playback.queue(candidate);
                            }
                            mode.error = None;
                        }
                        Err(error) => mode.error = Some(error),
                    }
                }
            }
            Err(error) => {
                if let Some((_, _, metrics)) = &mut self.metrics {
                    metrics.stale = true;
                }
                if let Some(mode) = &mut self.mode {
                    mode.error = Some(error);
                }
            }
        }
        if let Some(mode) = &mut self.mode
            && mode.playback.ready(boundary, mode.hold)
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
}

#[cfg(test)]
mod m8c3_tests {
    use super::*;
    use crate::best_files::m8c3_tests::example;

    fn visible(playback: &Playback) -> (u64, u32) {
        let current = playback.current.first().unwrap();
        (current.manifest.episode, current.replay.current().tick)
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
        let (course, original) = crate::m8b_tests::recording();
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
