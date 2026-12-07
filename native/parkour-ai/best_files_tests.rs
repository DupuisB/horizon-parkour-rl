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
    let duplicate =
        original
            .to_string()
            .replacen(&needle, &format!("\"observation_version\":4,{needle}"), 1);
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
    let load =
        |config: &Config, mode, known| candidates(&dir, RUN, config, mode, known, HEIGHT, STANDING);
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
