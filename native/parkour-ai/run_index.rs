//! The compact v1 index and its read-only links to archived courses and training runs.
use crate::{
    authoring::validate_name,
    course::Course,
    replay::{Replay, Status},
    replay_files::{ReplayDirectory, parse_recording, validate_path},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, path::Path};

pub const INDEX_NAME: &str = "parkour-runs.json";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Index {
    #[serde(rename = "version")]
    _version: u32,
    pub runs: Vec<Run>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub id: String,
    pub archive_id: String,
    pub course_id: String,
    pub course: Artifact,
    pub status: TrainingStatus,
    pub env_ticks: Option<u64>,
    pub elapsed_seconds: Option<f64>,
    pub best_progress: Option<f64>,
    pub seed: Option<u64>,
    pub started_utc: Option<String>,
    pub config: Option<String>,
    pub report: Option<String>,
    pub metrics: Vec<String>,
    pub best_checkpoint: Option<String>,
    pub latest_checkpoint: Option<String>,
    pub latest_evaluation: Option<Evaluation>,
    pub snapshots: Vec<Snapshot>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Snapshot {
    pub id: String,
    pub training_ticks: u64,
    pub outcome: Status,
    pub progress: Option<f64>,
    pub trajectory: Artifact,
    pub checkpoint: Option<String>,
    pub tags: Vec<Tag>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    pub path: String,
    pub sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Evaluation {
    pub training_ticks: u64,
    pub sampled: Option<Completions>,
    pub greedy: Option<Completions>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Completions {
    pub successes: u64,
    pub episodes: u64,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingStatus {
    Starting,
    Running,
    Finalizing,
    Completed,
    Stopped,
    Interrupted,
    Failed,
    Unavailable,
}

impl TrainingStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Running => "running",
            Self::Finalizing => "finalizing",
            Self::Completed => "completed",
            Self::Stopped => "stopped",
            Self::Interrupted => "interrupted",
            Self::Failed => "failed",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Hash, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Tag {
    Early,
    Best,
    Latest,
    Final,
}

impl Tag {
    pub fn label(self) -> &'static str {
        match self {
            Self::Early => "early",
            Self::Best => "best",
            Self::Latest => "latest",
            Self::Final => "final",
        }
    }
}

impl Index {
    pub fn parse(data: &str) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Version {
            version: u32,
        }
        let invalid = |error| format!("Invalid {INDEX_NAME}: {error}");
        let Version { version } = serde_json::from_str(data).map_err(invalid)?;
        if version != 1 {
            return Err(format!(
                "Unsupported experiment index version {version}; expected 1."
            ));
        }
        let mut index: Self = serde_json::from_str(data).map_err(invalid)?;
        if index.runs.len() > 128 {
            return Err("The experiment index exceeds 128 runs.".into());
        }
        let mut ids = HashSet::new();
        for run in &mut index.runs {
            if !ids.insert(run.id.clone()) {
                return Err(format!("Duplicate run ID {}.", run.id));
            }
            run.validate()
                .map_err(|error| format!("Run {}: {error}", run.id))?;
            run.snapshots.sort_unstable_by(|a, b| {
                a.training_ticks
                    .cmp(&b.training_ticks)
                    .then(a.id.cmp(&b.id))
            });
        }
        index.runs.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        Ok(index)
    }

    pub fn open(root: &Path) -> Result<(Self, ReplayDirectory), String> {
        let directory = ReplayDirectory::open(root)?;
        let index = Self::from_archive(&directory, &directory.read(INDEX_NAME)?)?;
        Ok((index, directory))
    }

    pub fn from_archive(directory: &ReplayDirectory, data: &str) -> Result<Self, String> {
        let mut index = Self::parse(data)?;
        for run in &mut index.runs {
            let course_available = directory.available(&run.course.path);
            run.snapshots.retain(|snapshot| {
                course_available && directory.available(&snapshot.trajectory.path)
            });
            if run
                .report
                .as_ref()
                .is_some_and(|path| !directory.available(path))
            {
                run.report = None;
            }
        }
        Ok(index)
    }

    #[cfg(test)]
    pub fn run(&self, id: &str) -> Result<&Run, String> {
        validate_name(id)?;
        self.runs
            .iter()
            .find(|run| run.id == id)
            .ok_or_else(|| format!("Experiment {id} is unavailable. Use /parkour runs list."))
    }
}

impl Run {
    fn validate(&self) -> Result<(), String> {
        validate_name(&self.id)?;
        validate_name(&self.course_id)?;
        if self.archive_id.contains('/') {
            return Err("Expected a single archive ID.".into());
        }
        validate_path(&self.archive_id)?;
        self.course.validate()?;
        if self.elapsed_seconds.is_some_and(|seconds| seconds < 0.0) {
            return Err("Expected nonnegative elapsed seconds.".into());
        }
        if self.started_utc.as_ref().is_some_and(|stamp| {
            stamp.len() > 32
                || !stamp
                    .bytes()
                    .all(|b| b.is_ascii_digit() || b"-T:.Z".contains(&b))
        }) {
            return Err("Invalid UTC start timestamp.".into());
        }
        validate_progress(self.best_progress)?;
        for path in self
            .metrics
            .iter()
            .chain(self.config.iter())
            .chain(self.report.iter())
            .chain(self.best_checkpoint.iter())
            .chain(self.latest_checkpoint.iter())
        {
            validate_path(path)?;
        }
        if let Some(evaluation) = &self.latest_evaluation {
            validate_ticks(self.env_ticks, evaluation.training_ticks)?;
            for result in evaluation.sampled.iter().chain(evaluation.greedy.iter()) {
                if result.episodes == 0 || result.successes > result.episodes {
                    return Err("Invalid evaluation completion counts.".into());
                }
            }
        }
        if self.snapshots.len() > 1024 {
            return Err("The experiment exceeds 1,024 snapshots.".into());
        }
        let mut ids = HashSet::new();
        let mut tags = HashSet::new();
        for snapshot in &self.snapshots {
            validate_name(&snapshot.id)?;
            validate_ticks(self.env_ticks, snapshot.training_ticks)?;
            validate_progress(snapshot.progress)?;
            snapshot.trajectory.validate()?;
            if let Some(path) = &snapshot.checkpoint {
                validate_path(path)?;
            }
            if snapshot.outcome == Status::Running
                || !ids.insert(&snapshot.id)
                || !snapshot.tags.iter().all(|tag| tags.insert(*tag))
                || [Tag::Early, Tag::Best, Tag::Latest, Tag::Final]
                    .iter()
                    .any(|tag| tag.label() == snapshot.id)
            {
                return Err(format!(
                    "Invalid or duplicate snapshot ID or tag: {}.",
                    snapshot.id
                ));
            }
        }
        Ok(())
    }

    pub fn snapshot(&self, id: &str) -> Result<&Snapshot, String> {
        validate_name(id)?;
        self.snapshots.iter().find(|snapshot| {
            snapshot.id == id || snapshot.tags.iter().any(|tag| tag.label() == id)
        }).ok_or_else(|| format!("Snapshot {id} has no available recorded trace for {}. Use /parkour runs snapshots {}.", self.id, self.id))
    }

    pub fn summary(&self) -> String {
        format!(
            "{} | {} | {} | Duration {} | Environment ticks {} | Best progress {}",
            self.id,
            self.course_id,
            self.status.label(),
            self.elapsed_seconds
                .map_or("unavailable".into(), |value| format!(
                    "{:.0}m {:04.1}s",
                    (value / 60.0).floor(),
                    value % 60.0
                )),
            ticks(self.env_ticks),
            progress(self.best_progress)
        )
    }

    pub fn completion_summary(&self) -> String {
        let Some(evaluation) = &self.latest_evaluation else {
            return "Full-course completion unavailable".into();
        };
        format!(
            "Full-course completion at step {} | Sampled {} | Greedy {}",
            evaluation.training_ticks,
            completions(evaluation.sampled.as_ref()),
            completions(evaluation.greedy.as_ref())
        )
    }

    pub fn evaluation_summary(&self) -> String {
        let Some(evaluation) = &self.latest_evaluation else {
            return "Evaluation success rate unavailable".into();
        };
        format!(
            "Evaluation success rate at {} optimized ticks | Sampled {} | Greedy {}",
            evaluation.training_ticks,
            completions(evaluation.sampled.as_ref()),
            completions(evaluation.greedy.as_ref())
        )
    }
}

impl Artifact {
    fn validate(&self) -> Result<(), String> {
        validate_path(&self.path)?;
        if self.sha256.len() != 64
            || !self
                .sha256
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return Err(format!("Invalid SHA-256 for {}.", self.path));
        }
        Ok(())
    }

    fn read(&self, directory: &ReplayDirectory) -> Result<String, String> {
        let data = directory.read(&self.path)?;
        if format!("{:x}", Sha256::digest(data.as_bytes())) != self.sha256 {
            return Err(format!(
                "{} differs from its indexed SHA-256. Rebuild and refresh the index.",
                self.path
            ));
        }
        Ok(data)
    }
}

pub fn load_snapshot(
    directory: &ReplayDirectory,
    course: &Artifact,
    course_id: &str,
    snapshot: &Snapshot,
) -> Result<(Course, Replay), String> {
    let course = Course::from_json(&course.read(directory)?)
        .map_err(|error| format!("Invalid indexed course: {error}"))?;
    if course.id.0 != course_id {
        return Err("Indexed course ID differs from the archived course.".into());
    }
    let data = snapshot.trajectory.read(directory)?;
    let (replay, metadata) = parse_recording(&course, &data)
        .map_err(|error| format!("Invalid recorded trace: {error}"))?;
    if replay.last().status != snapshot.outcome
        || metadata
            .trained_ticks
            .is_some_and(|ticks| ticks != snapshot.training_ticks)
    {
        return Err("Recorded trace differs from the indexed snapshot metadata.".into());
    }
    Ok((course, replay))
}

fn validate_ticks(total: Option<u64>, step: u64) -> Result<(), String> {
    if total.is_some_and(|total| step > total) {
        return Err("A training step exceeds total environment ticks.".into());
    }
    Ok(())
}

fn validate_progress(value: Option<f64>) -> Result<(), String> {
    if value.is_some_and(|value| !(0.0..=1.0).contains(&value)) {
        return Err("Route progress must be between 0 and 1.".into());
    }
    Ok(())
}

pub fn progress(value: Option<f64>) -> String {
    value.map_or("unavailable".into(), |value| {
        format!("{:.1}%", 100.0 * value)
    })
}

pub fn ticks(value: Option<u64>) -> String {
    value.map_or("unavailable".into(), |value| value.to_string())
}

fn completions(value: Option<&Completions>) -> String {
    value.map_or("unavailable".into(), |value| {
        format!(
            "{}/{} ({:.1}%)",
            value.successes,
            value.episodes,
            100.0 * value.successes as f64 / value.episodes as f64
        )
    })
}
