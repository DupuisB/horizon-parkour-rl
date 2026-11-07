//! Shared M7 trace validation and cursor for recorded playback.

use crate::course::Course;
use serde::Deserialize;
use std::{error::Error, fs::File, io::BufReader, path::Path, time::Duration};

pub const TICK: Duration = Duration::from_millis(50);
type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Running,
    Success,
    Fell,
    Truncated,
    InvalidPlayerState,
    PhysicsError,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Frame {
    pub tick: u32,
    pub position: [f64; 3],
    pub velocity: Option<[f64; 3]>,
    pub grounded: Option<bool>,
    pub jumped: Option<bool>,
    pub status: Status,
    pub action: Option<[u8; 4]>,
    pub crouch: Option<bool>,
    pub heading: Option<u8>,
    pub yaw: Option<f32>,
}

#[derive(Deserialize)]
pub struct Episode {
    pub course: String,
    pub action_version: Option<u8>,
    pub frames: Vec<Frame>,
}

pub struct Replay {
    frames: Vec<Frame>,
    cursor: usize,
    pub orientation: [f32; 2],
}

impl Replay {
    pub fn load(course: &Course, path: &Path) -> Result<Self> {
        Self::new(
            course,
            serde_json::from_reader(BufReader::new(File::open(path)?))?,
        )
    }

    pub fn new(course: &Course, episode: Episode) -> Result<Self> {
        let frames = episode.frames;
        if episode.course != course.id.0 || frames.len() < 2 {
            return Err("expected a full episode for the supplied course ID".into());
        }
        if frames[0].position != course.spawn.position
            || frames[0]
                .yaw
                .is_some_and(|yaw| yaw != orientation(course)[0])
        {
            return Err("trace tick 0 differs from the supplied course spawn".into());
        }
        for (index, frame) in frames.iter().enumerate() {
            if frame.tick as usize != index
                || frame.position.iter().any(|value| !value.is_finite())
                || frame
                    .velocity
                    .is_some_and(|velocity| velocity.iter().any(|value| !value.is_finite()))
                || frame.yaw.is_some_and(|yaw| !(-180.0..180.0).contains(&yaw))
                || frame
                    .heading
                    .is_some_and(|heading| index == 0 || heading > 6 || frame.yaw.is_none())
                || (episode.action_version == Some(5)
                    && (frame.yaw.is_none()
                        || (index > 0) != frame.heading.is_some()
                        || (index > 0) != frame.crouch.is_some()))
                || (frame.status == Status::Running) != (index + 1 < frames.len())
                || match frame.action {
                    None => index != 0,
                    Some([longitudinal, lateral, jump, sprint]) => {
                        index == 0 || longitudinal > 2 || lateral > 2 || jump > 1 || sprint > 1
                    }
                }
            {
                return Err(format!("invalid replay frame at index {index}").into());
            }
        }
        Ok(Self {
            frames,
            cursor: 0,
            orientation: orientation(course),
        })
    }

    pub fn current(&self) -> Frame {
        self.frames[self.cursor]
    }

    pub fn current_orientation(&self) -> [f32; 2] {
        [
            self.current().yaw.unwrap_or(self.orientation[0]),
            self.orientation[1],
        ]
    }

    pub fn frames(&self) -> &[Frame] {
        &self.frames
    }

    pub fn last(&self) -> Frame {
        self.frames[self.frames.len() - 1]
    }

    pub fn last_tick(&self) -> u32 {
        self.last().tick
    }

    pub fn seek(&mut self, tick: u32) {
        self.cursor = tick.min(self.last_tick()) as usize;
    }
}

pub fn orientation(course: &Course) -> [f32; 2] {
    let yaw = course.spawn.yaw as f32;
    [
        if yaw == 180.0 { -180.0 } else { yaw },
        course.spawn.pitch as f32,
    ]
}
