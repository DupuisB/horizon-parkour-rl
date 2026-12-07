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

// Fixed live-display budgets, independent of archive size.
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
#[path = "best_files_tests.rs"]
pub mod parkour_replay_tests;
