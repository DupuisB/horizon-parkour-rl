//! Bounded single-jump search and exact replay through the parkour environment.

use crate::{
    course::Course,
    environment::{
        EnvironmentError, EpisodeConfig, EpisodeStatus, HorizonResources, Observation,
        ParkourEnvironment, PlayerAction, StepResult,
    },
    generator::SplitMix64,
};
use serde::{Deserialize, Serialize};
use std::{error::Error, fmt, num::NonZeroUsize};

const WITNESS_VERSION: u32 = 1;
pub(crate) const HORIZON_REVISION: &str = "41f822b659789780f58d32c63ddfb6887ea1b8bf";
pub(crate) const MINECRAFT_VERSION: &str = "26.3";
const SETTLE_TICKS: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchConfig {
    pub attempt_budget: NonZeroUsize,
    pub search_seed: u64,
    pub world_seed: i64,
    pub episode: EpisodeConfig,
}

impl SearchConfig {
    pub fn single_jump(course: &Course, attempt_budget: NonZeroUsize, search_seed: u64) -> Self {
        Self {
            attempt_budget,
            search_seed,
            world_seed: 42,
            episode: EpisodeConfig {
                max_ticks: 40,
                fall_below_y: course.spawn.position[1].min(f64::from(course.goal.min.y) + 1.0)
                    - 4.0,
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Witness {
    format_version: u32,
    horizon_revision: String,
    minecraft_version: String,
    pub course: Course,
    pub search: SearchConfig,
    pub attempt: usize,
    pub initial: Observation,
    pub frames: Vec<Frame>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub action: PlayerAction,
    pub result: StepResult,
}

#[derive(Debug, PartialEq)]
pub struct SearchResult {
    pub attempts: usize,
    pub witness: Option<Witness>,
}

#[derive(Debug)]
pub enum ReachabilityError {
    Environment(EnvironmentError),
    ReplayMismatch(&'static str),
}

impl fmt::Display for ReachabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Environment(error) => error.fmt(f),
            Self::ReplayMismatch(reason) => write!(f, "witness replay failed: {reason}"),
        }
    }
}

impl Error for ReachabilityError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Environment(error) => Some(error),
            Self::ReplayMismatch(_) => None,
        }
    }
}

impl From<EnvironmentError> for ReachabilityError {
    fn from(error: EnvironmentError) -> Self {
        Self::Environment(error)
    }
}

/// A witness is returned only after replay in a newly initialized environment.
/// Budget or candidate exhaustion returns an unresolved result.
pub fn search(
    course: &Course,
    resources: &HorizonResources,
    config: SearchConfig,
) -> Result<SearchResult, ReachabilityError> {
    let mut environment =
        ParkourEnvironment::with_seed(course, resources, config.episode, config.world_seed)?;
    let mut attempts = 0;
    for candidate in candidates(course, config.search_seed)
        .into_iter()
        .take(config.attempt_budget.get())
    {
        attempts += 1;
        let actions = (0..config.episode.max_ticks).map(|tick| candidate.action(tick));
        let (initial, frames) = run_attempt(&mut environment, actions)?;
        if landed(&frames) {
            let witness = Witness {
                format_version: WITNESS_VERSION,
                horizon_revision: HORIZON_REVISION.into(),
                minecraft_version: MINECRAFT_VERSION.into(),
                course: course.clone(),
                search: config,
                attempt: attempts,
                initial,
                frames,
            };
            witness.replay(resources)?;
            return Ok(SearchResult {
                attempts,
                witness: Some(witness),
            });
        }
    }
    Ok(SearchResult {
        attempts,
        witness: None,
    })
}

impl Witness {
    /// Reconstructs the initial state and verifies every recorded tick and the goal landing.
    pub fn replay(&self, resources: &HorizonResources) -> Result<(), ReachabilityError> {
        if self.format_version != WITNESS_VERSION
            || self.horizon_revision != HORIZON_REVISION
            || self.minecraft_version != MINECRAFT_VERSION
        {
            return Err(ReachabilityError::ReplayMismatch(
                "unsupported evidence version or simulator",
            ));
        }

        let mut environment = ParkourEnvironment::with_seed(
            &self.course,
            resources,
            self.search.episode,
            self.search.world_seed,
        )?;
        let actions = self.frames.iter().map(|frame| frame.action);
        let (initial, frames) = run_attempt(&mut environment, actions)?;
        if initial != self.initial {
            return Err(ReachabilityError::ReplayMismatch("initial state changed"));
        }
        if frames != self.frames {
            return Err(ReachabilityError::ReplayMismatch(
                "recorded tick trace changed",
            ));
        }
        if !landed(&frames) {
            return Err(ReachabilityError::ReplayMismatch(
                "no terminal goal landing",
            ));
        }
        Ok(())
    }
}

pub(crate) fn run_attempt(
    environment: &mut ParkourEnvironment<'_>,
    actions: impl IntoIterator<Item = PlayerAction>,
) -> Result<(Observation, Vec<Frame>), EnvironmentError> {
    let initial = environment.reset();
    let mut frames = Vec::new();
    for action in actions {
        let result = environment.step(action)?;
        frames.push(Frame { action, result });
        if result.status != EpisodeStatus::Running {
            break;
        }
    }
    Ok((initial, frames))
}

pub(crate) fn landed(frames: &[Frame]) -> bool {
    frames
        .last()
        .is_some_and(|frame| frame.result.status == EpisodeStatus::Success)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Candidate {
    run_up: u32,
    walk: u32,
    approach_yaw: f32,
    jump_yaw: f32,
    coast: bool,
}

impl Candidate {
    fn action(self, tick: u32) -> PlayerAction {
        if tick < SETTLE_TICKS {
            return PlayerAction::default();
        }

        let moving_tick = tick - SETTLE_TICKS;
        let forward = !self.coast || moving_tick < self.run_up + 4;
        PlayerAction {
            forward,
            sprint: forward && moving_tick >= self.walk,
            jump: moving_tick == self.run_up,
            yaw: match moving_tick {
                0 => Some(self.approach_yaw),
                t if t == self.run_up => Some(self.jump_yaw),
                _ => None,
            },
            ..PlayerAction::default()
        }
    }
}

pub(crate) fn candidate_headings(course: &Course) -> [f32; 5] {
    let [x, _, z] = course.spawn.position;
    let left = f64::from(course.goal.min.x) + 0.5;
    let right = f64::from(course.goal.max.x) + 0.5;
    let goal_z = (f64::from(course.goal.min.z) + f64::from(course.goal.max.z) + 1.0) / 2.0;
    let aim = |target_x: f64| (x - target_x).atan2(goal_z - z).to_degrees();
    let near = aim(x.clamp(left, right));
    [
        near,
        near - 10.0,
        near + 10.0,
        aim((left + right) / 2.0),
        course.spawn.yaw,
    ]
    .map(|yaw| ((yaw + 180.0).rem_euclid(360.0) - 180.0) as f32)
    .map(|yaw| if yaw == 180.0 { -180.0 } else { yaw })
}

fn candidates(course: &Course, seed: u64) -> Vec<Candidate> {
    let mut headings = candidate_headings(course);
    let preferred_yaw = headings[0];
    headings.sort_by(f32::total_cmp);

    let preferred = Candidate {
        run_up: 6,
        walk: 3,
        approach_yaw: preferred_yaw,
        jump_yaw: preferred_yaw,
        coast: false,
    };
    let mut grid = Vec::new();
    for (index, jump_yaw) in headings.into_iter().enumerate() {
        if index > 0 && headings[index - 1] == jump_yaw {
            continue;
        }
        for approach_yaw in [jump_yaw, 0.0]
            .into_iter()
            .take(if jump_yaw == 0.0 { 1 } else { 2 })
        {
            for run_up in 1..=16 {
                for walk in (0..=run_up).filter(|&walk| walk == 0 || walk == 3 || walk == run_up) {
                    for coast in [false, true] {
                        let candidate = Candidate {
                            run_up,
                            walk,
                            approach_yaw,
                            jump_yaw,
                            coast,
                        };
                        if candidate != preferred {
                            grid.push(candidate);
                        }
                    }
                }
            }
        }
    }
    let mut rng = SplitMix64(seed);
    for index in (1..grid.len()).rev() {
        let swap_index = (rng.next() % (index as u64 + 1)) as usize;
        grid.swap(index, swap_index);
    }
    grid.insert(0, preferred);
    grid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_candidate_order_is_repeatable() {
        let course =
            Course::from_json(include_str!("../fixtures/courses/diagonal-jump.json")).unwrap();
        let first = candidates(&course, 20261106);
        assert_eq!(first, candidates(&course, 20261106));
        assert_ne!(first, candidates(&course, 20261107));
        for (index, candidate) in first.iter().enumerate() {
            assert!(!first[..index].contains(candidate));
        }
    }
}
