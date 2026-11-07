use crate::{
    best_files::{self, Candidate, Metrics},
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
const USAGES: [&str; 3] = ["loop", "stop", "status"];

#[derive(Default)]
struct Playback {
    current: Option<Candidate>,
    queued: Option<Candidate>,
    terminal_ticks: u32,
    first_tick: bool,
    cycle: u64,
}

impl Playback {
    fn known(&self) -> u64 {
        self.queued
            .as_ref()
            .or(self.current.as_ref())
            .map_or(0, |run| run.manifest.episode)
    }

    fn queue(&mut self, candidate: Candidate) {
        if candidate.manifest.episode > self.known() {
            self.queued = Some(candidate);
        }
    }

    fn boundary(&self, hold: u32) -> Option<u64> {
        let current = self.current.as_ref()?;
        (current.replay.current().tick == current.replay.last_tick() && self.terminal_ticks >= hold)
            .then_some(self.cycle)
    }

    fn ready(&self, boundary: Option<u64>, hold: u32) -> bool {
        if self.current.is_none() {
            return self.queued.is_some();
        }
        boundary.is_some() && boundary == self.boundary(hold)
    }

    fn restart(
        &mut self,
        validate: impl FnOnce(&ReplayGeometry) -> Result<(), String>,
    ) -> Result<(), String> {
        let previous = self
            .current
            .as_ref()
            .map(|run| (&run.manifest.id, run.replay.current().tick));
        let mut error = None;
        if let Some(next) = self.queued.take() {
            match validate(&next.geometry) {
                Ok(()) => {
                    log::info!(
                        "Parkour best replay {} -> {} tick 0/{} (recorded at environment tick {})",
                        previous.map_or_else(
                            || "initial".into(),
                            |(id, tick)| format!("{id} tick {tick}")
                        ),
                        next.manifest.id,
                        next.manifest.ticks,
                        next.manifest.env_ticks,
                    );
                    self.current = Some(next);
                }
                Err(message) => error = Some(message),
            }
        }
        if let Some(run) = &mut self.current {
            run.replay.seek(0);
        }
        self.cycle += 1;
        self.first_tick = true;
        self.terminal_ticks = 0;
        error.map_or(Ok(()), Err)
    }

    fn tick(&mut self, hold: u32) {
        let Some(current) = &mut self.current else {
            return;
        };
        if std::mem::take(&mut self.first_tick) {
            return;
        }
        let tick = current.replay.current().tick;
        if tick < current.replay.last_tick() {
            current.replay.seek(tick + 1);
            return;
        }
        self.terminal_ticks += 1;
        if self.terminal_ticks >= hold + BOUNDARY_WAIT {
            // The next completed read remains eligible for the following boundary.
            current.replay.seek(0);
            self.cycle += 1;
            self.first_tick = true;
            self.terminal_ticks = 0;
        }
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
                .map(|usage| NativeCommand::op(&format!("parkour best {usage}"), 4)),
        );
    }

    pub fn start(&mut self, player: u128) -> Result<String, String> {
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
            playback: Playback::default(),
            hold,
            error: None,
        });
        Ok("Best replay loop enabled for the latest managed experiment.".into())
    }

    pub fn stop(&mut self) {
        self.mode = None;
        self.request += 1;
        self.next_poll = None;
        self.tried_boundary = None;
    }

    pub fn block_changed(&mut self, cell: [i32; 3]) {
        if self
            .current()
            .is_some_and(|run| run.geometry.contains(cell))
        {
            // Drop the pose immediately. The next poll may load it again if geometry matches.
            if let Some(mode) = &mut self.mode {
                mode.playback.current = None;
                mode.playback.queued = None;
                mode.error = Some("Course geometry changed.".into());
            }
        }
    }

    fn current(&self) -> Option<&Candidate> {
        self.mode.as_ref()?.playback.current.as_ref()
    }

    pub fn client_tick(&mut self, in_overworld: bool) {
        if in_overworld && let Some(mode) = &mut self.mode {
            mode.playback.tick(mode.hold);
        }
    }

    pub fn pose(&self) -> Option<(Frame, [f32; 2])> {
        let replay = &self.current()?.replay;
        Some((replay.current(), replay.current_orientation()))
    }

    pub fn status(&self) -> String {
        let mut lines = self.hud();
        if let Some((frame, [yaw, pitch])) = self.pose() {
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
            lines.push("Best replay loop is off.".into());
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
            if let Some(run) = &mode.playback.current {
                let m = &run.manifest;
                let queued = if mode.playback.queued.is_some() {
                    " | New best queued"
                } else if mode.error.is_some() {
                    " | Latest unavailable"
                } else {
                    ""
                };
                lines.push(format!(
                    "Ghost {} @ {} env ticks | {}/{}{queued}",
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
                    "Best ghost | {}",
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
            && let Some(run) = &mode.playback.current
            && let Err(error) = run
                .geometry
                .check_loaded(|cell| level.is_loaded(host, cell))
        {
            mode.playback.current = None;
            mode.playback.queued = None;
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
            let looping = self.mode.is_some();
            let worker = thread::Builder::new()
                .name("parkour-live-training".into())
                .spawn(move || {
                    best_files::sample(
                        selected,
                        looping,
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
                    match sample.best {
                        Ok(Some(candidate)) => {
                            mode.playback.queue(candidate);
                            mode.error = None;
                        }
                        Ok(None) => mode.error = None,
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
        let current = playback.current.as_ref().unwrap();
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
}
