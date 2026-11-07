use flate2::read::GzDecoder;
use horizon_parkour_rl::{benchmark, course::Course};
use serde::Deserialize;
use std::{
    error::Error,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
    time::Duration,
};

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
    pub heading: Option<u8>,
    pub yaw: Option<f32>,
}

#[derive(Deserialize)]
pub struct Episode {
    pub course: String,
    pub frames: Vec<Frame>,
}

#[derive(Deserialize)]
struct LandingArchive {
    greedy: Vec<LandingEpisode>,
}

#[derive(Deserialize)]
struct LandingEpisode {
    initial: Frame,
    steps: Vec<Frame>,
}

#[derive(Deserialize)]
struct ComparisonEpisode {
    suite: String,
    variant: String,
    mode: String,
    action_seed: Option<u64>,
    #[serde(flatten)]
    episode: Episode,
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

    fn new(course: &Course, episode: Episode) -> Result<Self> {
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
                    .is_some_and(|heading| index == 0 || heading > 5 || frame.yaw.is_none())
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

pub fn example(root: &Path, name: &str) -> Result<(Course, Replay)> {
    let episode = match name {
        "m6a6" => {
            // Greedy episode 0 from the endpoint evaluation's one training course.
            let course = "m5a-straight-0000000000000011-n2-g1-1-l0-0-w1-5-d1-5";
            let archive = root.join("experiments/m6a6-evidence/final/movement-traces.json.gz");
            let archive: LandingArchive =
                serde_json::from_reader(BufReader::new(GzDecoder::new(File::open(archive)?)))?;
            let first = archive
                .greedy
                .into_iter()
                .next()
                .ok_or("empty M6a6 archive")?;
            Episode {
                course: course.into(),
                frames: std::iter::once(first.initial).chain(first.steps).collect(),
            }
        }
        "m6b3" => comparison_example(
            root,
            "m6b3",
            "training",
            "m5a-diagonal-000000000000001d-n2-g4-4-l2-2-w1-5-d1-5",
        )?,
        "m6b4-success" => comparison_example(
            root,
            "m6b4",
            "training",
            "m5a-diagonal-0000000000000014-n2-g4-4-l1-1-w1-5-d1-5",
        )?,
        "m6b4-lateral" => comparison_example(
            root,
            "m6b4",
            "validation",
            "m5a-diagonal-0000000000000007-n2-g1-1-l2-2-w1-5-d1-5",
        )?,
        _ => return Err("expected --example m6a6, m6b3, m6b4-success or m6b4-lateral".into()),
    };
    let course = benchmark::load_course(&root.join("benchmark/m5b2-v1"), &episode.course)?;
    let replay = Replay::new(&course, episode)?;
    Ok((course, replay))
}

fn comparison_example(root: &Path, run: &str, suite: &str, course: &str) -> Result<Episode> {
    let archive = root.join(format!(
        "experiments/{run}-evidence/after/trajectories.jsonl.gz"
    ));
    let reader = BufReader::new(GzDecoder::new(File::open(archive)?));
    for line in reader.lines() {
        let row: ComparisonEpisode = serde_json::from_str(&line?)?;
        if row.episode.course == course
            && row.suite == suite
            && row.variant == "original"
            && row.mode == "greedy"
            && row.action_seed.is_none()
        {
            return Ok(row.episode);
        }
    }
    Err(format!("missing {run} {suite} greedy episode for {course}").into())
}

#[cfg(test)]
mod tests;
