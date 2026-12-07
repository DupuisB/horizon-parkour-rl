use crate::{
    archived_config,
    authoring::validate_name,
    course::Course,
    replay::{Replay, Status},
    replay_files::{ReplayDirectory, parse_recording, validate_path},
    replay_geometry::ReplayGeometry,
    training::{LAUNCH_GUIDANCE, managed_root},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{env, fs::TryLockError, path::Path};

const METADATA_BYTES: u64 = 16 * 1024;
const TAIL_BYTES: u64 = 32 * 1024;
const MAX_SCAN_RUNS: usize = 16;

// Fixed live-display budgets, independent of archive size. See docs/R4A_SWARM.md.
pub const SWARM_READS: usize = 8;
pub const SWARM_TRACE_BYTES: u64 = 1024 * 1024;
pub const SWARM_QUEUED: usize = 16;
pub const SWARM_VISIBLE: usize = 8;
pub const SWARM_RETAINED_BYTES: usize = 16 * 1024 * 1024;
pub const SWARM_RETAINED_FRAMES: usize = 16_384;
pub const SWARM_VALIDATION_CELLS: usize = 65_536;
pub const SWARM_GEOMETRY_RETRIES: u8 = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Best,
    Latest,
    Swarm,
}

#[derive(Deserialize)]
struct Config {
    course_id: String,
    course_sha256: Option<String>,
    geometry_sha256: Option<String>,
    #[serde(default)]
    record_attempts: bool,
    replay_retention: Option<Retention>,
}

#[derive(Deserialize)]
struct Retention {
    version: u32,
    recent_attempts: u32,
}

#[derive(Deserialize)]
struct Association {
    run: String,
    world_id: String,
    course_sha256: String,
}

fn bound_world(
    root: &Path,
    directory: &ReplayDirectory,
    run: &str,
    config: &Config,
) -> Result<Option<String>, String> {
    let file = format!("{run}/save-association.json");
    if !root
        .join(&file)
        .try_exists()
        .map_err(|error| error.to_string())?
    {
        return Ok(None);
    }
    let binding: Association = read_json(directory, &file)?;
    let is_digest = |value: &str| {
        value.len() == 64
            && value
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    };
    if binding.run != run
        || !is_digest(&binding.world_id)
        || !is_digest(&binding.course_sha256)
        || config.course_sha256.as_deref() != Some(&binding.course_sha256)
    {
        return Err("Invalid save association metadata.".into());
    }
    Ok(Some(binding.world_id))
}

#[derive(Default, Deserialize)]
pub struct Metrics {
    pub status: String,
    pub ticks: Option<u64>,
    pub trained_ticks: Option<u64>,
    pub seconds: Option<f64>,
    pub training_episodes: Option<u64>,
    pub training_successes: Option<u64>,
    pub best_training_reward: Option<f64>,
    pub best_training_progress: Option<f64>,
    pub highest_landed: Option<u64>,
    pub max_progress: Option<f64>,
    pub latest_evaluation: Option<Evaluation>,
    #[serde(skip)]
    pub stale: bool,
    #[serde(skip)]
    pub ordered_route: bool,
    #[serde(skip)]
    pub autonomous: bool,
    #[serde(skip)]
    pub effective: Vec<String>,
    #[serde(skip)]
    pub profile_id: Option<&'static str>,
    #[serde(skip)]
    pub profile_label: Option<&'static str>,
    #[serde(skip)]
    pub latest_mean_reward: Option<f64>,
    #[serde(skip)]
    pub latest_landed_rates: Vec<Option<f64>>,
    #[serde(skip)]
    pub target_count: Option<usize>,
}

#[derive(Clone, Deserialize)]
pub struct Evaluation {
    pub trained_ticks: u64,
    pub sampled_success_rate: f64,
    pub greedy_success_rate: f64,
    #[serde(default)]
    pub best_attempt_landed: Option<u64>,
}

#[derive(Deserialize)]
pub struct Manifest {
    version: u32,
    stream: String,
    pub episode: u64,
    pub id: String,
    pub env_ticks: u64,
    pub reward: f64,
    pub ticks: u32,
    pub outcome: Status,
    success: bool,
    pub progress: f64,
    pub course_id: String,
    course_sha256: String,
    geometry_sha256: String,
    trace: String,
    trace_sha256: String,
    retired_through: Option<u64>,
    available_attempts: Option<u32>,
}

pub struct Candidate {
    pub manifest: Manifest,
    pub replay: Replay,
    pub geometry: ReplayGeometry,
    pub source_bytes: usize,
    pub geometry_retries: u8,
}

#[derive(Default)]
pub struct Batch {
    pub recordings: Vec<Candidate>,
    // Cursor includes skipped records, even when no candidate survived validation.
    pub through: u64,
    pub skipped: u64,
    pub attempted: usize,
    pub diagnostic: Option<String>,
}

pub struct BackgroundRun {
    pub run: String,
    pub course: String,
    pub origin: &'static str,
    pub metrics: Metrics,
}

pub struct Sample {
    pub run: String,
    pub course: String,
    pub custom_course: bool,
    pub background: Option<String>,
    pub background_run: Option<Box<BackgroundRun>>,
    pub metrics: Result<Metrics, String>,
    pub candidates: Result<Batch, String>,
}

pub enum Discovery {
    Associated(Sample),
    Unassociated {
        notice: Option<String>,
        background_run: Option<Box<BackgroundRun>>,
    },
}

fn read_json<T: serde::de::DeserializeOwned>(
    directory: &ReplayDirectory,
    file: &str,
) -> Result<T, String> {
    serde_json::from_str(&directory.read_bounded(file, METADATA_BYTES)?)
        .map_err(|error| format!("{file}: {error}"))
}

fn pointer(control: &Path, file: &str) -> Result<Option<String>, String> {
    if !control
        .join(file)
        .try_exists()
        .map_err(|error| error.to_string())?
    {
        return Ok(None);
    }
    let run: String = read_json(&ReplayDirectory::open(control)?, file)?;
    validate_path(&run)?;
    if !run.starts_with("run-") || run.contains('/') {
        return Err("Invalid managed run directory.".into());
    }
    Ok(Some(run))
}

fn digest(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn geometry_hash(course: &Course) -> Result<String, String> {
    // Course::from_json orders the blocks before this benchmark-compatible encoding.
    serde_json::to_vec(&(course.format_version, &course.blocks, course.goal))
        .map(digest)
        .map_err(|error| error.to_string())
}

fn worker_active(directory: &ReplayDirectory, run: &str) -> Result<bool, String> {
    let lock = directory.open_file(&format!("{run}/worker.lock"))?;
    match lock.try_lock() {
        Ok(()) => Ok(false),
        Err(TryLockError::WouldBlock) => Ok(true),
        Err(TryLockError::Error(error)) => Err(error.to_string()),
    }
}

fn metrics(directory: &ReplayDirectory, run: &str) -> Result<Metrics, String> {
    let active = worker_active(directory, run)?;
    let state = format!("{run}/state.json");
    let mut metrics: Metrics = read_json(directory, &state)?;
    let freshness = directory
        .open_file(&state)
        .and_then(|file| file.metadata().map_err(|e| e.to_string()))
        .ok()
        .and_then(|meta| meta.modified().ok())
        .and_then(|modified| modified.elapsed().ok());
    metrics.stale = active && freshness.is_none_or(|age| age.as_secs() >= 10);
    metrics.status = match metrics.status.as_str() {
        "starting" | "running" | "finalizing" if !active => "interrupted",
        "starting" | "running" | "finalizing" | "stopped" | "completed" | "failed" => {
            &metrics.status
        }
        _ => return Err("Unrecognized training status.".into()),
    }
    .into();
    if metrics.seconds.is_some_and(|value| value < 0.0)
        || metrics
            .best_training_progress
            .is_some_and(|value| !(0.0..=1.0).contains(&value))
        || metrics
            .max_progress
            .is_some_and(|value| !(0.0..=1.0).contains(&value))
        || metrics.latest_evaluation.as_ref().is_some_and(|eval| {
            ![eval.sampled_success_rate, eval.greedy_success_rate]
                .into_iter()
                .all(|rate| (0.0..=1.0).contains(&rate))
        })
    {
        return Err("Invalid training metrics.".into());
    }
    Ok(metrics)
}

fn enrich_metrics(
    directory: &ReplayDirectory,
    run: &str,
    archive: &archived_config::Display,
    metrics: &mut Metrics,
) {
    metrics.ordered_route = archive.reward.as_deref() == Some("m1_ordered_route_v1");
    metrics.autonomous = archive.autonomous;
    metrics.effective = archive.rows.clone();
    metrics.profile_id = archive.profile_id;
    metrics.profile_label = archive.profile_label;

    #[derive(Deserialize)]
    struct UpdateRow {
        mean_reward: Option<f64>,
        max_progress: Option<f64>,
        highest_landed: Option<u64>,
        #[serde(default)]
        landed_rates: Vec<Option<f64>>,
    }
    if let Ok(tail) = directory.read_tail(&format!("{run}/training-updates.jsonl"), TAIL_BYTES) {
        let mut got_rates = false;
        for line in tail.lines().rev() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(row) = serde_json::from_str::<UpdateRow>(trimmed) else {
                continue;
            };
            if metrics.latest_mean_reward.is_none()
                && let Some(mean) = row.mean_reward.filter(|v| v.is_finite())
            {
                metrics.latest_mean_reward = Some(mean);
            }
            if !got_rates {
                if !row.landed_rates.is_empty() {
                    let rates = row
                        .landed_rates
                        .into_iter()
                        .map(|rate| rate.filter(|v| (0.0..=1.0).contains(v)))
                        .collect::<Vec<_>>();
                    metrics.target_count = Some(rates.len());
                    metrics.latest_landed_rates = rates;
                    got_rates = true;
                }
                if metrics.max_progress.is_none() {
                    metrics.max_progress = row.max_progress.filter(|v| (0.0..=1.0).contains(v));
                }
                if metrics.highest_landed.is_none() {
                    metrics.highest_landed = row.highest_landed;
                }
            }
            if metrics.latest_mean_reward.is_some() && got_rates {
                break;
            }
        }
    }

    #[derive(Deserialize)]
    struct EvalRow {
        summary: Option<EvalSummary>,
    }
    #[derive(Deserialize)]
    struct EvalSummary {
        best_attempt_landed: Option<u64>,
        sampled: Option<EvalModeStats>,
        greedy: Option<EvalModeStats>,
    }
    #[derive(Deserialize)]
    struct EvalModeStats {
        #[serde(default)]
        landed_rates: Vec<Option<f64>>,
    }
    if let Ok(tail) = directory.read_tail(&format!("{run}/evaluations.jsonl"), TAIL_BYTES) {
        for line in tail.lines().rev() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(row) = serde_json::from_str::<EvalRow>(trimmed) else {
                continue;
            };
            if let Some(summary) = row.summary {
                if let Some(eval) = &mut metrics.latest_evaluation
                    && eval.best_attempt_landed.is_none()
                {
                    eval.best_attempt_landed = summary.best_attempt_landed;
                }
                let rates = summary
                    .sampled
                    .filter(|s| !s.landed_rates.is_empty())
                    .or(summary.greedy)
                    .map(|s| {
                        s.landed_rates
                            .into_iter()
                            .map(|rate| rate.filter(|v| (0.0..=1.0).contains(v)))
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                if !rates.is_empty() {
                    if metrics.target_count.is_none() {
                        metrics.target_count = Some(rates.len());
                    }
                    if metrics.latest_landed_rates.is_empty() {
                        metrics.latest_landed_rates = rates;
                    }
                }
            }
            break;
        }
    }
}

fn validate_manifest(manifest: &Manifest, config: &Config) -> Result<(), String> {
    if manifest.version != 1
        || manifest.stream != "training"
        || manifest.episode == 0
        || manifest.id != format!("train-{:08}", manifest.episode)
        || manifest.trace != format!("replays/{}.json", manifest.id)
        || manifest.course_id != config.course_id
        || Some(&manifest.course_sha256) != config.course_sha256.as_ref()
        || Some(&manifest.geometry_sha256) != config.geometry_sha256.as_ref()
        || !(1..=1200).contains(&manifest.ticks)
        || manifest.env_ticks < u64::from(manifest.ticks)
        || !(0.0..=1.0).contains(&manifest.progress)
        || !matches!(
            manifest.outcome,
            Status::Success | Status::Fell | Status::Truncated
        )
        || manifest.success != (manifest.outcome == Status::Success)
        || match (
            &config.replay_retention,
            manifest.retired_through,
            manifest.available_attempts,
        ) {
            (None, None, None) => false,
            (Some(policy), Some(retired), Some(mask)) => {
                policy.version != 1
                    || policy.recent_attempts != u32::BITS
                    || retired
                        != manifest
                            .episode
                            .saturating_sub(u64::from(policy.recent_attempts))
                    || mask & 1 == 0
                    || (manifest.episode < u64::from(u32::BITS) && mask >> manifest.episode != 0)
            }
            _ => true,
        }
    {
        return Err("Invalid replay manifest or mismatched course hash.".into());
    }
    Ok(())
}

fn read_candidate(
    directory: &ReplayDirectory,
    run: &str,
    course: &Course,
    manifest: Manifest,
    max_bytes: u64,
    geometry_for: impl FnOnce(&Replay) -> Result<ReplayGeometry, String>,
) -> Result<Candidate, String> {
    let trace = directory.read_bounded(&format!("{run}/{}", manifest.trace), max_bytes)?;
    if digest(&trace) != manifest.trace_sha256 {
        return Err(format!("{} replay SHA-256 mismatch.", manifest.id));
    }
    let (replay, _) = parse_recording(course, &trace)?;
    if replay.last_tick() != manifest.ticks
        || replay.last().status != manifest.outcome
        || replay.frames().iter().any(|frame| frame.yaw.is_none())
    {
        return Err(format!(
            "{} replay disagrees with its manifest.",
            manifest.id
        ));
    }
    let geometry = geometry_for(&replay)?;
    Ok(Candidate {
        manifest,
        replay,
        geometry,
        source_bytes: trace.len(),
        geometry_retries: 0,
    })
}

fn candidates(
    directory: &ReplayDirectory,
    run: &str,
    config: &Config,
    mode: Mode,
    known: u64,
    height: (i32, i32),
    standing: [f64; 2],
) -> Result<Batch, String> {
    let path = if mode == Mode::Best {
        format!("{run}/latest-best.json")
    } else {
        if !config.record_attempts {
            return Err("This experiment has no attempt feed. Start a new training run.".into());
        }
        format!("{run}/latest-attempt.json")
    };
    if !directory.available(&path) {
        return Err("Waiting for a complete training recording.".into());
    }
    let head: Manifest = read_json(directory, &path)?;
    validate_manifest(&head, config)?;
    if head.episode <= known {
        return Ok(Batch::default());
    }
    let definition = directory.read(&format!("{run}/course.json"))?;
    if digest(&definition) != head.course_sha256 {
        return Err("Frozen course SHA-256 mismatch.".into());
    }
    let course =
        Course::from_json(&definition).map_err(|error| format!("Invalid course v1: {error}"))?;
    if course.id.0 != head.course_id || geometry_hash(&course)? != head.geometry_sha256 {
        return Err("Frozen course identity or geometry SHA-256 mismatch.".into());
    }
    let course_geometry = ReplayGeometry::live_course(&course, height)?;
    let load = |manifest| {
        let limit = if mode == Mode::Swarm {
            SWARM_TRACE_BYTES
        } else {
            4 * 1024 * 1024
        };
        read_candidate(directory, run, &course, manifest, limit, |replay| {
            course_geometry.with_live_clearance(&course, Some(replay), height, standing)
        })
    };
    let mut batch = Batch {
        through: head.episode,
        ..Batch::default()
    };
    if mode == Mode::Swarm && known > 0 {
        // Coalesce overload into the newest bounded window. Never enumerate the gap.
        let start = (known + 1).max(head.episode.saturating_sub(SWARM_READS as u64 - 1));
        batch.skipped = start - (known + 1);
        for episode in start..head.episode {
            if head.retired_through.is_some_and(|cutoff| episode <= cutoff)
                || head
                    .available_attempts
                    .is_some_and(|mask| mask & (1 << (head.episode - episode)) == 0)
            {
                batch.skipped += 1;
                continue;
            }
            batch.attempted += 1;
            let path = format!("{run}/attempts/train-{episode:08}.json");
            let candidate = (|| {
                let manifest: Manifest = read_json(directory, &path)?;
                validate_manifest(&manifest, config)?;
                if manifest.episode != episode {
                    return Err(format!("{path} has the wrong episode number."));
                }
                load(manifest)
            })();
            match candidate {
                Ok(candidate) => batch.recordings.push(candidate),
                Err(error) => {
                    batch.skipped += 1;
                    log::warn!("Parkour swarm skipped episode {episode}: {error}");
                    batch.diagnostic = Some(format!("Skipped episode {episode}: {error}"));
                }
            }
        }
    }
    batch.attempted += 1;
    match load(head) {
        Ok(candidate) => batch.recordings.push(candidate),
        Err(error) if mode == Mode::Swarm => {
            batch.skipped += 1;
            log::warn!("Parkour swarm skipped head {}: {error}", batch.through);
            batch.diagnostic = Some(error);
        }
        Err(error) => return Err(error),
    }
    if batch.skipped > 0 {
        log::warn!(
            "Parkour swarm skipped {} records through {}",
            batch.skipped,
            batch.through
        );
    }
    Ok(batch)
}

pub fn sample(
    world: &str,
    previous: Option<&str>,
    mode: Option<Mode>,
    known: u64,
    height: (i32, i32),
    standing: [f64; 2],
) -> Result<Discovery, String> {
    let control = env::var_os("PARKOUR_TRAIN_CONTROL").ok_or(LAUNCH_GUIDANCE)?;
    let root = managed_root().ok_or(LAUNCH_GUIDANCE)?;
    discover(
        Path::new(&control),
        &root,
        world,
        previous,
        mode,
        known,
        height,
        standing,
    )
}

fn find_background_run(
    root: &Path,
    directory: &ReplayDirectory,
    world: &str,
    own: Option<&str>,
    latest: Option<&str>,
) -> Option<Box<BackgroundRun>> {
    let mut candidates = Vec::new();
    if let Some(run) = latest.filter(|run| Some(*run) != own) {
        candidates.push(run.to_owned());
    }
    if let Ok(scanned) = directory.list_subdirs("run-", MAX_SCAN_RUNS) {
        for run in scanned {
            if Some(run.as_str()) != own && !candidates.iter().any(|c| c == &run) {
                candidates.push(run);
            }
        }
    }
    for run in candidates {
        if !worker_active(directory, &run).unwrap_or(false) {
            continue;
        }
        let file = format!("{run}/config.json");
        let Ok(raw_config) = directory.read_bounded(&file, METADATA_BYTES) else {
            continue;
        };
        let Ok(config) = serde_json::from_str::<Config>(&raw_config) else {
            continue;
        };
        if validate_name(&config.course_id).is_err() {
            continue;
        }
        let owner = bound_world(root, directory, &run, &config).ok().flatten();
        let origin = match owner.as_deref() {
            Some(owner) if owner == world => "Unlinked save",
            Some(_) => "Other save",
            None => "Background",
        };
        let archive = archived_config::read(root, directory, &run, &raw_config);
        let Ok(mut run_metrics) = metrics(directory, &run) else {
            continue;
        };
        if !matches!(
            run_metrics.status.as_str(),
            "starting" | "running" | "finalizing"
        ) {
            continue;
        }
        enrich_metrics(directory, &run, &archive, &mut run_metrics);
        return Some(Box::new(BackgroundRun {
            run,
            course: config.course_id,
            origin,
            metrics: run_metrics,
        }));
    }
    None
}

fn discover(
    control: &Path,
    root: &Path,
    world: &str,
    previous: Option<&str>,
    mode: Option<Mode>,
    known: u64,
    height: (i32, i32),
    standing: [f64; 2],
) -> Result<Discovery, String> {
    let own = pointer(control, &format!("world-{world}.json"))?;
    let latest = match pointer(control, "latest.json") {
        Ok(run) => run,
        Err(error) => {
            log::warn!("Parkour background pointer unavailable: {error}");
            None
        }
    };
    if !root.is_dir() && own.is_none() && latest.is_none() {
        return Ok(Discovery::Unassociated {
            notice: None,
            background_run: None,
        });
    }
    let directory = ReplayDirectory::open(root)?;
    let background = latest
        .as_ref()
        .filter(|run| Some(*run) != own.as_ref())
        .and_then(|run| {
            let config: Config = read_json(&directory, &format!("{run}/config.json")).ok()?;
            let owner = bound_world(root, &directory, run, &config).ok()?;
            let active = worker_active(&directory, run).unwrap_or(false);
            if own.is_some() && !active {
                return None;
            }
            Some(
                match (owner.as_deref(), active) {
                    (Some(owner), _) if owner == world => {
                        "Latest run has no verified save association"
                    }
                    (Some(_), true) => "Worker active in another save",
                    (Some(_), false) => "Latest run belongs to another save",
                    (None, true) => "Active worker has no save association",
                    (None, false) => "Latest run has no save association",
                }
                .to_owned(),
            )
        });
    let background_run =
        find_background_run(root, &directory, world, own.as_deref(), latest.as_deref());
    let Some(run) = own else {
        return Ok(Discovery::Unassociated {
            notice: background,
            background_run,
        });
    };
    let file = format!("{run}/config.json");
    let raw_config = directory.read_bounded(&file, METADATA_BYTES)?;
    let config: Config =
        serde_json::from_str(&raw_config).map_err(|error| format!("{file}: {error}"))?;
    if bound_world(root, &directory, &run, &config)?.as_deref() != Some(world) {
        return Ok(Discovery::Unassociated {
            notice: Some("Run association does not match this save".into()),
            background_run,
        });
    }
    validate_name(&config.course_id)?;
    let archive = archived_config::read(root, &directory, &run, &raw_config);
    let custom_course = archive
        .reward
        .as_deref()
        .is_some_and(|reward| reward.starts_with("m1_goal_distance_"));
    let metrics = metrics(&directory, &run).map(|mut metrics| {
        enrich_metrics(&directory, &run, &archive, &mut metrics);
        metrics
    });
    let known = if previous == Some(run.as_str()) {
        known
    } else {
        0
    };
    let candidates = mode.map_or_else(
        || Ok(Batch::default()),
        |mode| candidates(&directory, &run, &config, mode, known, height, standing),
    );
    Ok(Discovery::Associated(Sample {
        run,
        course: config.course_id,
        custom_course,
        background,
        background_run,
        metrics,
        candidates,
    }))
}

#[cfg(test)]
pub mod parkour_replay_tests {
    use super::*;
    use crate::parkour_replay_fixtures::{COURSE, TRACE};
    use serde_json::{Value, json};
    use std::{
        fs,
        path::PathBuf,
        time::{SystemTime, UNIX_EPOCH},
    };

    const RUN: &str = "run-20261107T000000.000000Z-fixture";
    const HEIGHT: (i32, i32) = (-64, 384);
    const STANDING: [f64; 2] = [0.6, 1.8];

    fn manifest(episode: u64) -> Value {
        let course = Course::from_json(COURSE).unwrap();
        let id = format!("train-{episode:08}");
        json!({
            "version": 1, "stream": "training", "episode": episode, "id": id, "env_ticks": episode * 8,
            "reward": 10.0, "ticks": 2, "outcome": "success", "success": true, "progress": 1.0,
            "course_id": course.id, "course_sha256": digest(COURSE), "geometry_sha256": geometry_hash(&course).unwrap(),
            "trace": format!("replays/{id}.json"), "trace_sha256": digest(TRACE),
        })
    }

    pub fn example(episode: u64) -> Candidate {
        let course = Course::from_json(COURSE).unwrap();
        let (replay, _) = parse_recording(&course, TRACE).unwrap();
        Candidate {
            geometry: ReplayGeometry::for_live(&course, Some(&replay), HEIGHT, STANDING).unwrap(),
            manifest: serde_json::from_value(manifest(episode)).unwrap(),
            replay,
            source_bytes: TRACE.len(),
            geometry_retries: 0,
        }
    }

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = env::temp_dir().join(format!("parkour-best-{}-{stamp}", std::process::id()));
            fs::create_dir_all(path.join(RUN).join("replays")).unwrap();
            Self(path)
        }

        fn put(&self, file: &str, data: impl AsRef<[u8]>) {
            fs::write(self.0.join(RUN).join(file), data).unwrap();
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    // Return the production reader's rows so the Studio test can exercise
    // what the menu displays, using the actual save pointer and replay reader.
    pub(crate) fn studio_archive_rows(task: &str, reward: &str) -> (Vec<String>, Vec<String>) {
        use crate::resolved_config::ResolvedConfig;

        let temp = Temp::new();
        let control = temp.0.join("control");
        fs::create_dir(&control).unwrap();
        let world = "a".repeat(64);
        fs::write(
            control.join(format!("world-{world}.json")),
            json!(RUN).to_string(),
        )
        .unwrap();
        temp.put(
            "save-association.json",
            json!({
                "run": RUN, "world_id": world, "course_sha256": digest(COURSE),
            })
            .to_string(),
        );
        temp.put("worker.lock", "");
        temp.put("state.json", r#"{"status":"stopped","ticks":16}"#);
        temp.put("course.json", COURSE);
        temp.put("latest-best.json", manifest(1).to_string());
        temp.put("replays/train-00000001.json", TRACE);
        let staged = task == "staged_parkour_v1";
        let (observation, policy, max_ticks, n_steps, batch_size, envs, every_ticks, sampled) =
            if staged {
                (7, "sb3_ppo_staged_v1", 80, 64, 256, 4, 32768, 15)
            } else {
                (6, "sb3_ppo_full_map_v2", 600, 4, 8, 2, 100, 1)
            };
        let ppo = json!({
            "n_steps": n_steps, "batch_size": batch_size, "n_epochs": 1, "learning_rate": 0.0003,
            "gamma": 0.995, "gae_lambda": 0.95, "clip_range": 0.2, "ent_coef": 0.015,
        });
        let training = json!({
            "seed": 1, "envs": envs, "seconds": 30, "steps": null, "record_attempts": true,
            "evaluation": {"every_ticks": every_ticks, "every_seconds": 30, "sampled_episodes": sampled,
                           "policy_seed": 2, "world_seed": 3},
        });
        let episode = json!({"max_ticks": max_ticks, "fall_below_y": 59.0});
        let termination = "scored_deadline_v1";
        let mut canonical_policy = ppo.clone();
        canonical_policy["version"] = json!(policy);
        canonical_policy["net_arch"] = json!([128, 128]);
        let mut canonical_task = episode.clone();
        canonical_task["version"] = json!(task);
        let resolved = ResolvedConfig::canonicalize(&serde_json::to_vec(&json!({
            "schema": 1, "action": {"version": 7}, "observation": {"version": observation},
            "reward": {"version": reward, "coefficients": {}}, "task": canonical_task,
            "policy": canonical_policy, "termination": {"version": termination}, "training": training,
        })).unwrap()).unwrap();
        let identity = digest(&resolved);
        temp.put("resolved-config.json", resolved);

        let mut config = manifest(1);
        config
            .as_object_mut()
            .unwrap()
            .extend(training.as_object().unwrap().clone());
        config["episode"] = episode;
        config["ppo"] = ppo;
        config["ppo"]["policy_kwargs"] = json!({"net_arch": [128, 128]});
        config["action_version"] = json!(7);
        config["observation_version"] = json!(observation);
        config["reward_version"] = json!(reward);
        config["reward"] = json!({});
        config["task_version"] = json!(task);
        config["policy_version"] = json!(policy);
        config["termination_version"] = json!(termination);
        config["resolved_config_sha256"] = json!(identity);
        let load = || {
            let Discovery::Associated(sample) = discover(
                &control,
                &temp.0,
                &world,
                None,
                Some(Mode::Best),
                0,
                HEIGHT,
                STANDING,
            )
            .unwrap() else {
                panic!("expected a save-scoped run after reopening");
            };
            assert_eq!(sample.candidates.unwrap().recordings.len(), 1);
            sample.metrics.unwrap().effective
        };
        temp.put("config.json", config.to_string());
        let verified = load();
        assert!(verified.iter().any(|row| row == &identity[..32]));
        let original = config.clone();
        config["observation_version"] = json!(4);
        temp.put("config.json", config.to_string());
        let tampered = load();
        assert_eq!(tampered, [archived_config::UNAVAILABLE]);

        let needle = format!("\"observation_version\":{observation}");
        let duplicate = original.to_string().replacen(
            &needle,
            &format!("\"observation_version\":4,{needle}"),
            1,
        );
        assert_ne!(duplicate, original.to_string());
        temp.put("config.json", duplicate);
        assert_eq!(load(), tampered);

        let mut orphaned = original.clone();
        orphaned
            .as_object_mut()
            .unwrap()
            .remove("resolved_config_sha256");
        temp.put("config.json", orphaned.to_string());
        assert_eq!(load(), tampered);

        fs::remove_file(temp.0.join(RUN).join("resolved-config.json")).unwrap();
        temp.put("config.json", original.to_string());
        assert_eq!(load(), tampered);
        (verified, tampered)
    }

    #[test]
    fn live_discovery_requires_a_matching_save_binding_even_for_a_valid_recording() {
        let temp = Temp::new();
        let control = temp.0.join("control");
        fs::create_dir(&control).unwrap();
        let world_a = "a".repeat(64);
        let world_b = "b".repeat(64);
        let head = json!(RUN).to_string();
        fs::write(control.join("latest.json"), &head).unwrap();
        let load = |world: &str| {
            discover(
                &control,
                &temp.0,
                world,
                None,
                Some(Mode::Best),
                200,
                HEIGHT,
                STANDING,
            )
            .unwrap()
        };
        let mut config = manifest(1);
        config["record_attempts"] = json!(true);
        temp.put("config.json", config.to_string());
        temp.put("worker.lock", "");
        temp.put("state.json", r#"{"status":"stopped","ticks":16}"#);
        temp.put("course.json", COURSE);
        temp.put("latest-best.json", manifest(1).to_string());
        temp.put("replays/train-00000001.json", TRACE);
        assert!(
            matches!(load(&world_a), Discovery::Unassociated { notice: Some(msg), .. } if msg.contains("no save association"))
        );
        temp.put(
            "save-association.json",
            json!({
                "run": RUN, "world_id": world_a, "course_sha256": digest(COURSE),
            })
            .to_string(),
        );
        fs::write(control.join(format!("world-{world_a}.json")), &head).unwrap();
        assert!(
            matches!(load(&world_b), Discovery::Unassociated { notice: Some(msg), .. } if msg.contains("another save"))
        );
        fs::write(control.join(format!("world-{world_b}.json")), &head).unwrap();
        assert!(
            matches!(load(&world_b), Discovery::Unassociated { notice: Some(msg), .. } if msg.contains("does not match"))
        );
        let Discovery::Associated(sample) = load(&world_a) else {
            panic!("own save did not reconnect")
        };
        let metrics = sample.metrics.unwrap();
        assert_eq!(metrics.ticks, Some(16));
        assert_eq!(
            metrics.effective,
            ["Archived effective configuration unavailable"]
        );
        assert_eq!(sample.candidates.unwrap().recordings[0].manifest.episode, 1);
    }

    #[test]
    fn requires_complete_matching_immutable_artifacts() {
        let temp = Temp::new();
        let dir = ReplayDirectory::open(&temp.0).unwrap();
        let original = manifest(1);
        let config: Config = serde_json::from_value(original.clone()).unwrap();
        let load = |known| candidates(&dir, RUN, &config, Mode::Best, known, HEIGHT, STANDING);
        assert!(load(0).is_err());
        temp.put("latest-best.json", "{");
        assert!(load(0).is_err());
        temp.put("latest-best.json", original.to_string());
        assert!(load(0).is_err()); // Missing course.
        temp.put("course.json", COURSE);
        assert!(load(0).is_err()); // Missing trace.
        temp.put("replays/train-00000001.json", "{");
        assert!(matches!(load(0), Err(e) if e.contains("replay SHA-256")));
        temp.put("replays/train-00000001.json", TRACE);
        let mut recordings = load(0).unwrap().recordings;
        assert_eq!(recordings.len(), 1);
        let recording = recordings.pop().unwrap();
        assert_eq!(recording.replay.current().tick, 0);
        assert_eq!(recording.replay.last().status, Status::Success);
        assert!(load(1).unwrap().recordings.is_empty());

        let mut wrong = original.clone();
        wrong["geometry_sha256"] = json!("wrong");
        temp.put("latest-best.json", wrong.to_string());
        assert!(matches!(load(0), Err(e) if e.contains("course hash")));
        temp.put("latest-best.json", original.to_string());
        temp.put("course.json", COURSE.replace("cobblestone", "stone"));
        assert!(matches!(load(0), Err(e) if e.contains("course SHA-256")));
    }

    #[test]
    fn swarm_distinguishes_managed_gaps_from_advertised_corruption() {
        let temp = Temp::new();
        fs::create_dir(temp.0.join(RUN).join("attempts")).unwrap();
        let dir = ReplayDirectory::open(&temp.0).unwrap();
        let mut head = manifest(40);
        head["record_attempts"] = json!(true);
        head["replay_retention"] = json!({"version": 1, "recent_attempts": 32});
        head["retired_through"] = json!(8);
        // Episode 38 was advertised but is missing. Episode 39 was dropped.
        head["available_attempts"] = json!(0b101);
        let config: Config = serde_json::from_value(head.clone()).unwrap();
        temp.put("course.json", COURSE);
        temp.put("latest-attempt.json", head.to_string());
        temp.put("replays/train-00000040.json", TRACE);
        let read = |known| candidates(&dir, RUN, &config, Mode::Swarm, known, HEIGHT, STANDING);
        let batch = read(1).unwrap();
        assert_eq!((batch.through, batch.attempted, batch.skipped), (40, 2, 38));
        assert_eq!(batch.recordings.len(), 1);
        assert!(batch.diagnostic.unwrap().contains("episode 38"));
        let batch = read(38).unwrap();
        assert_eq!((batch.attempted, batch.skipped), (1, 1));
        assert!(batch.diagnostic.is_none());
    }

    #[test]
    fn latest_reads_only_the_head_while_swarm_skips_invalid_intermediates() {
        let temp = Temp::new();
        let dir = ReplayDirectory::open(&temp.0).unwrap();
        let mut config: Config = serde_json::from_value(manifest(1)).unwrap();
        let load = |config: &Config, mode, known| {
            candidates(&dir, RUN, config, mode, known, HEIGHT, STANDING)
        };
        assert!(
            matches!(load(&config, Mode::Latest, 0), Err(error) if error.contains("no attempt feed"))
        );
        config.record_attempts = true;
        fs::create_dir(temp.0.join(RUN).join("attempts")).unwrap();
        temp.put("course.json", COURSE);
        for episode in 1..=4 {
            let entry = manifest(episode);
            temp.put(
                &format!("attempts/train-{episode:08}.json"),
                entry.to_string(),
            );
            temp.put(entry["trace"].as_str().unwrap(), TRACE);
        }
        temp.put("latest-best.json", manifest(1).to_string());
        temp.put("latest-attempt.json", manifest(4).to_string());
        let episodes = |mode, known| {
            load(&config, mode, known)
                .unwrap()
                .recordings
                .into_iter()
                .map(|r| r.manifest.episode)
                .collect::<Vec<_>>()
        };
        assert_eq!(episodes(Mode::Best, 0), [1]);
        assert_eq!(episodes(Mode::Latest, 1), [4]);
        assert_eq!(episodes(Mode::Swarm, 0), [4]);
        assert_eq!(episodes(Mode::Swarm, 1), [2, 3, 4]);
        assert!(episodes(Mode::Swarm, 4).is_empty());
        temp.put("attempts/train-00000003.json", manifest(2).to_string());
        let recovered = load(&config, Mode::Swarm, 1).unwrap();
        assert_eq!(recovered.through, 4);
        assert_eq!(recovered.skipped, 1);
        assert!(recovered.diagnostic.unwrap().contains("wrong episode"));
        assert_eq!(
            recovered
                .recordings
                .iter()
                .map(|c| c.manifest.episode)
                .collect::<Vec<_>>(),
            [2, 4]
        );
        temp.put("replays/train-00000004.json", "corrupt");
        assert!(
            matches!(load(&config, Mode::Latest, 1), Err(error) if error.contains("SHA-256 mismatch"))
        );
        // Best's different head still resolves to its original single recording.
        assert_eq!(episodes(Mode::Best, 0), [1]);
    }

    #[test]
    fn swarm_bounds_ten_thousand_references_and_advances_past_missing_and_corrupt_records() {
        let temp = Temp::new();
        let dir = ReplayDirectory::open(&temp.0).unwrap();
        let mut config: Config = serde_json::from_value(manifest(1)).unwrap();
        config.record_attempts = true;
        fs::create_dir(temp.0.join(RUN).join("attempts")).unwrap();
        temp.put("course.json", COURSE);
        // Real lightweight references; only the final bounded window needs traces.
        for episode in 1..=10_000 {
            temp.put(
                &format!("attempts/train-{episode:08}.json"),
                manifest(episode).to_string(),
            );
        }
        for episode in 9_993..=10_000 {
            temp.put(&format!("replays/train-{episode:08}.json"), TRACE);
        }
        fs::remove_file(temp.0.join(RUN).join("attempts/train-00009994.json")).unwrap();
        temp.put("replays/train-00009996.json", "corrupt");
        temp.put("latest-attempt.json", manifest(10_000).to_string());
        let load =
            |known| candidates(&dir, RUN, &config, Mode::Swarm, known, HEIGHT, STANDING).unwrap();
        let batch = load(1);
        assert_eq!(batch.attempted, SWARM_READS);
        assert_eq!(batch.through, 10_000);
        assert_eq!(batch.skipped, 9_991 + 2);
        assert_eq!(
            batch
                .recordings
                .iter()
                .map(|c| c.manifest.episode)
                .collect::<Vec<_>>(),
            [9_993, 9_995, 9_997, 9_998, 9_999, 10_000]
        );
        assert!(
            batch
                .recordings
                .iter()
                .map(|c| c.source_bytes)
                .sum::<usize>()
                <= SWARM_READS * SWARM_TRACE_BYTES as usize
        );
        assert!(
            batch
                .recordings
                .iter()
                .map(|c| c.replay.frames().len())
                .sum::<usize>()
                <= SWARM_READS * 1201
        );
        assert_eq!(load(batch.through).attempted, 0); // Failed range is never reread.
        for head in [20_000, 30_000, 40_000] {
            temp.put("latest-attempt.json", manifest(head).to_string());
            temp.put(&format!("replays/train-{head:08}.json"), TRACE);
            let next = load(head - 10_000);
            assert_eq!(next.attempted, SWARM_READS);
            assert_eq!(next.through, head);
            assert_eq!(next.recordings.last().unwrap().manifest.episode, head);
        }
        // Oversized traces and bad heads are skipped without relaxing any hash guard.
        let padded = format!(
            "{TRACE}{}",
            " ".repeat(SWARM_TRACE_BYTES as usize + 1 - TRACE.len())
        );
        let mut oversized_manifest = manifest(40_001);
        oversized_manifest["trace_sha256"] = json!(digest(&padded));
        temp.put("latest-attempt.json", oversized_manifest.to_string());
        temp.put("replays/train-00040001.json", padded);
        let oversized = load(40_000);
        assert_eq!(oversized.through, 40_001);
        assert_eq!(oversized.skipped, 1);
        assert!(oversized.recordings.is_empty());
        assert!(oversized.diagnostic.unwrap().contains("exceeds 1048576"));
        assert_eq!(load(40_001).attempted, 0);
    }

    #[test]
    fn distinguishes_active_worker_stopped_run_and_crash() {
        let temp = Temp::new();
        let dir = ReplayDirectory::open(&temp.0).unwrap();
        temp.put("worker.lock", "");
        let lock = dir.open_file(&format!("{RUN}/worker.lock")).unwrap();
        lock.try_lock().unwrap();
        temp.put(
            "state.json",
            r#"{"status":"running","ticks":8,"seconds":0.4}"#,
        );
        let active = metrics(&dir, RUN).unwrap();
        assert_eq!(active.status, "running");
        assert_eq!(active.ticks, Some(8));
        assert_eq!(active.best_training_reward, None);
        fs::OpenOptions::new()
            .write(true)
            .open(temp.0.join(RUN).join("state.json"))
            .unwrap()
            .set_times(
                fs::FileTimes::new()
                    .set_modified(SystemTime::now() - std::time::Duration::from_secs(11)),
            )
            .unwrap();
        assert!(metrics(&dir, RUN).unwrap().stale);
        drop(lock);
        assert_eq!(metrics(&dir, RUN).unwrap().status, "interrupted");
        temp.put("state.json", r#"{"status":"stopped","ticks":16}"#);
        assert_eq!(metrics(&dir, RUN).unwrap().status, "stopped");
        temp.put("state.json", r#"{"status":"failed","ticks":16}"#);
        assert_eq!(metrics(&dir, RUN).unwrap().status, "failed");
        temp.put("state.json", r#"{"status":"completed","ticks":16}"#);
        assert_eq!(metrics(&dir, RUN).unwrap().status, "completed");
        temp.put("state.json", "{");
        assert!(metrics(&dir, RUN).is_err());
    }

    #[test]
    fn enriches_metrics_from_large_jsonl_tails_and_discovers_active_background_runs() {
        let temp = Temp::new();
        let control = temp.0.join("control");
        fs::create_dir(&control).unwrap();
        let dir = ReplayDirectory::open(&temp.0).unwrap();
        let mut config = manifest(1);
        config["action_version"] = json!(7);
        config["observation_version"] = json!(7);
        config["reward_version"] = json!("staged_v1");
        config["task_version"] = json!("staged_parkour_v1");
        config["policy_version"] = json!("sb3_ppo_staged_v1");
        config["termination_version"] = json!("scored_deadline_v1");
        temp.put("config.json", config.to_string());
        temp.put("worker.lock", "");
        let lock = dir.open_file(&format!("{RUN}/worker.lock")).unwrap();
        lock.try_lock().unwrap();
        temp.put(
            "state.json",
            json!({
                "status": "running",
                "ticks": 2048,
                "trained_ticks": 1024,
                "seconds": 12.5,
                "training_episodes": 24,
                "training_successes": 2,
                "best_training_reward": 5.5,
                "best_training_progress": 0.75,
                "highest_landed": 3,
                "max_progress": 0.75,
                "latest_evaluation": {
                    "trained_ticks": 1024,
                    "sampled_success_rate": 0.33,
                    "greedy_success_rate": 0.0
                }
            })
            .to_string(),
        );
        // Exceed 4 MiB so training-updates.jsonl exercises bounded tail reads.
        let filler = " ".repeat(1024);
        let mut updates = String::new();
        for i in 0..4200 {
            updates.push_str(&format!(
                "{{\"episodes\":1,\"mean_reward\":1.25,\"max_progress\":0.5,\"landed_rates\":[1.0,0.5,0.0],\"pad\":\"{i}{filler}\"}}\n"
            ));
        }
        updates.push_str(
            "{\"episodes\":12,\"mean_reward\":4.25,\"max_progress\":0.75,\"landed_rates\":[1.0,0.8,0.4,0.0]}\n",
        );
        updates.push_str("{\"episodes\":0,\"mean_reward\":null,\"landed_rates\":[]}\n");
        temp.put("training-updates.jsonl", updates);
        temp.put(
            "evaluations.jsonl",
            "{\"trained_ticks\":1024,\"summary\":{\"best_attempt_landed\":3,\"sampled\":{\"landed_rates\":[1.0,1.0,0.6,0.0]}}}\n",
        );

        let world_other = "b".repeat(64);
        let Discovery::Unassociated {
            notice,
            background_run,
        } = discover(
            &control,
            &temp.0,
            &world_other,
            None,
            None,
            0,
            HEIGHT,
            STANDING,
        )
        .unwrap()
        else {
            panic!("expected unassociated discovery with active background run");
        };
        assert!(notice.is_none());
        let bg = background_run.expect("active run in root should be surfaced without pointers");
        assert_eq!(bg.run, RUN);
        assert_eq!(bg.course, "native-test");
        assert_eq!(bg.origin, "Background");
        assert_eq!(bg.metrics.profile_id, Some("S1"));
        assert_eq!(bg.metrics.profile_label, Some("Staged S1"));
        assert_eq!(bg.metrics.latest_mean_reward, Some(4.25));
        assert_eq!(
            bg.metrics.latest_landed_rates,
            vec![Some(1.0), Some(0.8), Some(0.4), Some(0.0)]
        );
        assert_eq!(bg.metrics.target_count, Some(4));
        assert_eq!(
            bg.metrics
                .latest_evaluation
                .as_ref()
                .unwrap()
                .best_attempt_landed,
            Some(3)
        );
    }
}
