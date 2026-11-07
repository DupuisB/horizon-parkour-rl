use crate::{
    authoring::validate_name,
    course::Course,
    replay::{Replay, Status},
    replay_files::{ReplayDirectory, parse_recording, validate_path},
    replay_geometry::ReplayGeometry,
    training::managed_root,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{env, fs::TryLockError, path::Path};

const METADATA_BYTES: u64 = 16 * 1024;

#[derive(Deserialize)]
struct Config {
    course_id: String,
    course_sha256: Option<String>,
    geometry_sha256: Option<String>,
}

#[derive(Deserialize)]
pub struct Metrics {
    pub status: String,
    pub ticks: Option<u64>,
    pub seconds: Option<f64>,
    pub training_episodes: Option<u64>,
    pub training_successes: Option<u64>,
    pub best_training_reward: Option<f64>,
    pub best_training_progress: Option<f64>,
    #[serde(skip)]
    pub stale: bool,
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
    course_id: String,
    course_sha256: String,
    geometry_sha256: String,
    trace: String,
    trace_sha256: String,
}

pub struct Candidate {
    pub manifest: Manifest,
    pub replay: Replay,
    pub geometry: ReplayGeometry,
}

pub struct Sample {
    pub run: String,
    pub course: String,
    pub metrics: Result<Metrics, String>,
    pub best: Result<Option<Candidate>, String>,
}

fn read_json<T: serde::de::DeserializeOwned>(
    directory: &ReplayDirectory,
    file: &str,
) -> Result<T, String> {
    serde_json::from_str(&directory.read_bounded(file, METADATA_BYTES)?)
        .map_err(|error| format!("{file}: {error}"))
}

fn latest() -> Result<String, String> {
    let control =
        env::var_os("PARKOUR_TRAIN_CONTROL").ok_or("Launch via scripts/native-client.sh.")?;
    let control = ReplayDirectory::open(Path::new(&control))?;
    read_json(&control, "latest.json").map_err(|error| format!("No readable managed run. {error}"))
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

fn metrics(directory: &ReplayDirectory, run: &str) -> Result<Metrics, String> {
    let lock = directory.open_file(&format!("{run}/worker.lock"))?;
    let active = match lock.try_lock() {
        Ok(()) => false,
        Err(TryLockError::WouldBlock) => true,
        Err(TryLockError::Error(error)) => return Err(error.to_string()),
    };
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
    {
        return Err("Invalid training metrics.".into());
    }
    Ok(metrics)
}

fn candidate(
    directory: &ReplayDirectory,
    run: &str,
    config: &Config,
    known: u64,
    height: (i32, i32),
    standing: [f64; 2],
) -> Result<Option<Candidate>, String> {
    let path = format!("{run}/latest-best.json");
    if !directory.available(&path) {
        return Err("Waiting for a complete training recording.".into());
    }
    let manifest: Manifest = read_json(directory, &path)?;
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
    {
        return Err("Invalid latest-best manifest or mismatched course hash.".into());
    }
    if manifest.episode <= known {
        return Ok(None);
    }
    let definition = directory.read(&format!("{run}/course.json"))?;
    if digest(&definition) != manifest.course_sha256 {
        return Err("Frozen course SHA-256 mismatch.".into());
    }
    let course =
        Course::from_json(&definition).map_err(|error| format!("Invalid M1 course: {error}"))?;
    if course.id.0 != manifest.course_id || geometry_hash(&course)? != manifest.geometry_sha256 {
        return Err("Frozen course identity or geometry SHA-256 mismatch.".into());
    }
    let trace = directory.read(&format!("{run}/{}", manifest.trace))?;
    if digest(&trace) != manifest.trace_sha256 {
        return Err("Best replay SHA-256 mismatch.".into());
    }
    let (replay, _) = parse_recording(&course, &trace)?;
    if replay.last_tick() != manifest.ticks
        || replay.last().status != manifest.outcome
        || replay.frames().iter().any(|frame| frame.yaw.is_none())
    {
        return Err("Best replay disagrees with its manifest.".into());
    }
    let geometry = ReplayGeometry::for_live(&course, Some(&replay), height, standing)?;
    Ok(Some(Candidate {
        manifest,
        replay,
        geometry,
    }))
}

pub fn sample(
    selected: Option<String>,
    looping: bool,
    known: u64,
    height: (i32, i32),
    standing: [f64; 2],
) -> Result<Sample, String> {
    let run = match selected {
        Some(run) => run,
        None => latest()?,
    };
    validate_path(&run)?;
    if !run.starts_with("run-") || run.contains('/') {
        return Err("Invalid managed run directory.".into());
    }
    let root = managed_root().ok_or("Missing PARKOUR_TRAIN_DIR.")?;
    let directory = ReplayDirectory::open(&root)?;
    let config: Config = read_json(&directory, &format!("{run}/config.json"))?;
    validate_name(&config.course_id)?;
    let metrics = metrics(&directory, &run);
    let best = if looping {
        candidate(&directory, &run, &config, known, height, standing)
    } else {
        Ok(None)
    };
    Ok(Sample {
        run,
        course: config.course_id,
        metrics,
        best,
    })
}

#[cfg(test)]
pub mod m8c3_tests {
    use super::*;
    use crate::m8b_tests::{COURSE, TRACE};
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

    #[test]
    fn requires_complete_matching_immutable_artifacts() {
        let temp = Temp::new();
        let dir = ReplayDirectory::open(&temp.0).unwrap();
        let original = manifest(1);
        let config: Config = serde_json::from_value(original.clone()).unwrap();
        let load = |known| candidate(&dir, RUN, &config, known, HEIGHT, STANDING);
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
        let recording = load(0).unwrap().unwrap();
        assert_eq!(recording.replay.current().tick, 0);
        assert_eq!(recording.replay.last().status, Status::Success);
        assert!(load(1).unwrap().is_none());

        let mut wrong = original.clone();
        wrong["geometry_sha256"] = json!("wrong");
        temp.put("latest-best.json", wrong.to_string());
        assert!(matches!(load(0), Err(e) if e.contains("course hash")));
        temp.put("latest-best.json", original.to_string());
        temp.put("course.json", COURSE.replace("cobblestone", "stone"));
        assert!(matches!(load(0), Err(e) if e.contains("course SHA-256")));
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
}
