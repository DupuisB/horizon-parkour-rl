use crate::{
    parkour_replay_fixtures::{COURSE, TRACE},
    replay::{Replay, Status},
    run_index::{INDEX_NAME, Index, load_snapshot},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

#[cfg(unix)]
use std::os::unix::fs::symlink;
#[cfg(windows)]
use std::os::windows::fs::symlink_file as symlink;

struct Archive(PathBuf);

impl Archive {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "parkour-index-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        fs::create_dir(path.join("run")).unwrap();
        fs::write(path.join("run/course.json"), COURSE).unwrap();
        fs::write(path.join("run/trace.json"), TRACE).unwrap();
        Self(path)
    }

    fn write_index(&self, index: &Value) {
        fs::write(self.0.join(INDEX_NAME), index.to_string()).unwrap();
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Archive {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn digest(data: &str) -> String {
    format!("{:x}", Sha256::digest(data.as_bytes()))
}

fn index() -> Value {
    json!({
        "version": 1,
        "runs": [{
            "id": "archived",
            "archive_id": "run-20261107T053840.721748Z-oj27eiqq",
            "course_id": "native-test",
            "course": {"path": "run/course.json", "sha256": digest(COURSE)},
            "status": "stopped",
            "env_ticks": 300,
            "elapsed_seconds": 62.5,
            "best_progress": 0.625,
            "latest_evaluation": {
                "training_ticks": 256,
                "sampled": {"episodes": 15, "successes": 5},
                "greedy": {"episodes": 1, "successes": 0}
            },
            "metrics": [],
            "snapshots": [
                {
                    "id": "later", "training_ticks": 256, "outcome": "success",
                    "trajectory": {"path": "run/trace.json", "sha256": digest(TRACE)},
                    "tags": ["best", "latest"]
                },
                {
                    "id": "initial", "training_ticks": 0, "outcome": "success",
                    "trajectory": {"path": "run/trace.json", "sha256": digest(TRACE)},
                    "tags": ["early"]
                }
            ]
        }]
    })
}

#[test]
fn version_order_aliases_and_completion_counts_are_explicit() {
    let mut manifest = index();
    let index = Index::parse(&manifest.to_string()).unwrap();
    let run = index.run("archived").unwrap();
    assert_eq!(
        run.snapshots
            .iter()
            .map(|entry| entry.training_ticks)
            .collect::<Vec<_>>(),
        [0, 256]
    );
    assert_eq!(run.snapshot("early").unwrap().id, "initial");
    assert_eq!(run.snapshot("best").unwrap().id, "later");
    assert!(run.snapshot("final").is_err());
    assert_eq!(
        run.summary(),
        "archived | native-test | stopped | Duration 1m 02.5s | Environment ticks 300 | Best progress 62.5%"
    );
    assert_eq!(
        run.completion_summary(),
        "Full-course completion at step 256 | Sampled 5/15 (33.3%) | Greedy 0/1 (0.0%)"
    );
    manifest["runs"][0]["latest_evaluation"]["sampled"]["successes"] = json!(16);
    assert!(Index::parse(&manifest.to_string()).is_err());
    manifest["runs"][0]["latest_evaluation"] = Value::Null;
    let index = Index::parse(&manifest.to_string()).unwrap();
    assert_eq!(
        index.run("archived").unwrap().completion_summary(),
        "Full-course completion unavailable"
    );
    manifest["version"] = json!(2);
    assert!(
        matches!(Index::parse(&manifest.to_string()), Err(error) if error.contains("version 2"))
    );
}

fn select(archive: &Archive, id: &str) -> Result<Replay, String> {
    let (index, directory) = Index::open(archive.path())?;
    let run = index.run("archived")?;
    load_snapshot(&directory, &run.course, &run.course_id, run.snapshot(id)?)
        .map(|(_, replay)| replay)
}

#[test]
fn selection_checks_course_identity_trace_integrity_and_terminal_outcome() {
    let archive = Archive::new();
    let mut manifest = index();
    archive.write_index(&manifest);
    let mut replay = select(&archive, "best").unwrap();
    assert_eq!(replay.current().position, [-0.5, 64.0, 0.5]);
    replay.seek(replay.last_tick());
    assert_eq!(replay.current().status, Status::Success);
    assert_eq!(replay.current().position, [1.5000000000000002, 64.0, 2.5]);
    assert_eq!(replay.current_orientation(), [-22.5, -15.0]);

    manifest["runs"][0]["course_id"] = json!("different");
    archive.write_index(&manifest);
    assert!(matches!(select(&archive, "best"), Err(error) if error.contains("course ID")));
    manifest["runs"][0]["course_id"] = json!("native-test");
    manifest["runs"][0]["snapshots"][0]["outcome"] = json!("fell");
    archive.write_index(&manifest);
    assert!(matches!(select(&archive, "best"), Err(error) if error.contains("snapshot metadata")));
    fs::write(archive.0.join("run/course.json"), format!("{COURSE}\n")).unwrap();
    assert!(matches!(select(&archive, "best"), Err(error) if error.contains("SHA-256")));
}

#[test]
fn missing_partial_and_legacy_traces_follow_the_same_selection_path() {
    let archive = Archive::new();
    let mut manifest = index();
    archive.write_index(&manifest);
    let trace = archive.0.join("run/trace.json");
    fs::remove_file(&trace).unwrap();
    assert!(
        matches!(select(&archive, "early"), Err(error) if error.contains("no available recorded trace"))
    );
    fs::write(&trace, "{").unwrap();
    assert!(matches!(select(&archive, "early"), Err(error) if error.contains("SHA-256")));

    let mut legacy: Value = serde_json::from_str(TRACE).unwrap();
    legacy.as_object_mut().unwrap().remove("action_version");
    for frame in legacy["frames"].as_array_mut().unwrap() {
        frame.as_object_mut().unwrap().remove("heading");
        frame.as_object_mut().unwrap().remove("yaw");
    }
    let legacy = legacy.to_string();
    manifest["runs"][0]["snapshots"][1]["trajectory"]["sha256"] = json!(digest(&legacy));
    fs::write(trace, legacy).unwrap();
    archive.write_index(&manifest);
    let mut replay = select(&archive, "early").unwrap();
    replay.seek(1);
    assert_eq!(replay.current_orientation(), [90.0, -15.0]);
}

#[test]
fn traversal_absolute_links_and_nonregular_files_are_rejected() {
    let archive = Archive::new();
    let other = Archive::new();
    let mut manifest = index();
    for path in [
        "../course.json",
        "run/../course.json",
        "/etc/passwd",
        "run//trace.json",
        "run\\trace.json",
    ] {
        manifest["runs"][0]["snapshots"][0]["trajectory"]["path"] = json!(path);
        assert!(Index::parse(&manifest.to_string()).is_err());
    }
    manifest["runs"][0]["snapshots"][0]["trajectory"]["path"] = json!("link/trace.json");
    #[cfg(unix)]
    symlink(other.path().join("run"), archive.0.join("link")).unwrap();
    #[cfg(windows)]
    std::os::windows::fs::symlink_dir(other.path().join("run"), archive.0.join("link")).unwrap();
    archive.write_index(&manifest);
    assert!(select(&archive, "best").is_err());
    assert!(select(&archive, "../trace").is_err());

    let file = archive.0.join("run/trace.json");
    fs::remove_file(&file).unwrap();
    symlink(other.0.join("run/trace.json"), &file).unwrap();
    assert!(select(&archive, "early").is_err());
    fs::remove_file(&file).unwrap();
    fs::create_dir(&file).unwrap();
    assert!(select(&archive, "early").is_err());
}
