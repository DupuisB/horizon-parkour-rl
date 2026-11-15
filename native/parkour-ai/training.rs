use crate::{
    authoring::{Cell, validate_name},
    commands::feedback,
    course::Course,
    replay_files::ReplayDirectory,
    replay_geometry::ReplayGeometry,
    run_index::{Index, Run, load_snapshot},
    studio_profiles::Profile,
    world_identity,
};
use horizon_client::mod_api::{
    Host, LevelRef, NativeCommand, NativeServerPlayer, NativeWorldEpoch, RegisterCommandsEvent,
    ServerTickEvent, ServerTickPhase,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env,
    path::PathBuf,
    process::{Command, Stdio},
    thread::{self, JoinHandle},
};

const PRESETS: &str = include_str!("training-presets.json");
#[cfg(windows)]
pub const LAUNCH_GUIDANCE: &str =
    "Relaunch with launch-minecraft.ps1. If needed, run setup-windows.ps1 and build-windows.ps1.";
#[cfg(not(windows))]
pub const LAUNCH_GUIDANCE: &str =
    "Relaunch with scripts/native-client.sh launch. If needed, run its build command.";
const USAGES: [&str; 7] = [
    "presets",
    "start <name:word>",
    "start custom <course:word>",
    "start route <course:word>",
    "status",
    "stop",
    "logs",
];

#[derive(Deserialize)]
struct Preset {
    course: String,
    sha256: String,
    min: Cell,
    max: Cell,
    seconds: u64,
    steps: u64,
}

struct Pending {
    epoch: NativeWorldEpoch,
    player: u128,
    worker: JoinHandle<Result<String, String>>,
}

#[derive(Default)]
pub struct Training {
    pending: Option<Pending>,
}

impl Training {
    pub fn register(event: &mut RegisterCommandsEvent<'_>) {
        event.commands.extend(
            USAGES
                .iter()
                .map(|usage| NativeCommand::op(&format!("parkour train {usage}"), 4)),
        );
    }

    pub fn command(
        &mut self,
        host: &dyn Host,
        player: &NativeServerPlayer,
        level: LevelRef,
        world: Option<&str>,
        args: &[&str],
        selection: Option<(&str, Profile)>,
    ) -> Result<String, String> {
        let presets = || {
            serde_json::from_str::<BTreeMap<String, Preset>>(PRESETS)
                .map_err(|error| format!("Invalid bundled training presets: {error}"))
        };
        if args == ["presets"] {
            let mut lines = vec!["Training presets (first of wall time or tick limit):".into()];
            lines.extend(presets()?.into_iter().map(|(name, preset)| {
                format!(
                    "{name} | {} seconds / {} environment ticks",
                    preset.seconds, preset.steps
                )
            }));
            lines.push("Custom exports: start custom COURSE (M9a) or start route COURSE (Six-jump-style route).".into());
            return Ok(lines.join("\n"));
        }

        if self.pending.is_some() {
            return Err("A training request is already running. Wait for its result.".into());
        }
        let world = world.ok_or(world_identity::UNAVAILABLE)?;
        let operation = match args {
            ["start", name] if presets()?.contains_key(*name) => {
                let presets = presets()?;
                let preset = presets
                    .get(*name)
                    .ok_or("Unknown preset. Use /parkour train presets.")?;
                let definition = match preset.course.as_str() {
                    "six-jump" => include_str!("six-jump.json"),
                    "ceiling-two-jump" => include_str!("ceiling-two-jump.json"),
                    _ => return Err("Preset course is unavailable.".into()),
                };
                let course = Course::from_json(definition)
                    .map_err(|error| format!("Invalid preset course: {error}"))?;
                if course.id.0 != preset.course
                    || format!("{:x}", Sha256::digest(definition)) != preset.sha256
                {
                    return Err(
                        "Preset course differs from the verified training configuration.".into(),
                    );
                }
                if selection.is_some_and(|(digest, profile)| {
                    digest != preset.sha256
                        || profile != Profile::LEGACY
                        || *name != "six-jump-smoke"
                }) {
                    return Err(
                        "The original six-jump smoke selection changed. Select it again.".into(),
                    );
                }
                let height = level
                    .height(host)
                    .ok_or("The training level is unavailable.")?;
                ReplayGeometry::for_course(&course, height, preset.min, preset.max)?
                    .validate(
                        |cell| level.is_loaded(host, cell),
                        |cell| level.block_state(host, cell),
                    )
                    .map_err(|error| format!("Restore {} in this save. {error}", preset.course))?;
                if let Some((_, profile)) = selection {
                    studio_operation(&preset.course, &preset.sha256, profile, preset.seconds)
                } else {
                    vec!["start".into(), (*name).into(), preset.sha256.clone()]
                }
            }
            ["start", name] | ["start", "custom" | "route", name, ..] => {
                let route = args.get(1) == Some(&"route");
                let seconds = match args.get(3..) {
                    None | Some([]) => None,
                    Some([seconds]) => Some(
                        seconds
                            .parse::<u64>()
                            .ok()
                            .filter(|value| (15..=600).contains(value))
                            .ok_or("Use a training duration of 15 to 600 seconds.")?,
                    ),
                    _ => return Err("Enter one training duration in seconds.".into()),
                };
                validate_name(name)?;
                let directory = world_identity::export_dir(world)?;
                let filename = format!("{name}.json");
                if !directory.join(&filename).is_file() {
                    return Err(format!(
                        "Export {name} in this save with /parkour export {name} first."
                    ));
                }
                let definition = ReplayDirectory::open(&directory)
                    .and_then(|dir| dir.read(&format!("{name}.json")))
                    .map_err(|error| {
                        log::warn!("Parkour export {name} unavailable: {error}");
                        format!("Cannot read {filename}. Check the export and the Horizon log.")
                    })?;
                let digest = format!("{:x}", Sha256::digest(&definition));
                if selection.is_some_and(|(expected, _)| expected != digest) {
                    return Err("Course changed since preview. Select it again.".into());
                }
                let course = Course::from_json(&definition).map_err(|error| {
                    log::warn!("Invalid Parkour M1 course {name}: {error}");
                    format!("Invalid course {filename}. Export the selection with a new name.")
                })?;
                if course.id.0 != *name {
                    return Err(format!(
                        "Export ID must match the selected course name {name}."
                    ));
                }
                if (route
                    || selection.is_some_and(|(_, profile)| profile.definition().requires_route))
                    && course.route.is_none()
                {
                    return Err("Add intermediate targets with /parkour route add X Y Z and export with a new name.".into());
                }
                let height = level
                    .height(host)
                    .ok_or("The training level is unavailable.")?;
                let standing = horizon_client::pose::Pose::Standing.dimensions(1.0);
                ReplayGeometry::for_live(
                    &course,
                    None,
                    height,
                    [f64::from(standing.width), f64::from(standing.height)],
                )?
                .validate(
                    |cell| level.is_loaded(host, cell),
                    |cell| level.block_state(host, cell),
                )
                .map_err(|error| format!("Restore {name} or export the new geometry. {error}"))?;
                if let Some((_, profile)) = selection {
                    if profile == Profile::LEGACY {
                        return Err("Select the built-in six-jump course for this mode.".into());
                    }
                    studio_operation(
                        name,
                        &digest,
                        profile,
                        seconds.ok_or("Choose a training duration.")?,
                    )
                } else {
                    let mut operation = vec!["start-custom".into(), (*name).into(), digest];
                    if let Some(seconds) = seconds {
                        operation.push(if route { "six-jump-route" } else { "m9a" }.into());
                        operation.push(seconds.to_string());
                    } else if route {
                        operation.push("six-jump-route".into());
                    }
                    operation
                }
            }
            [action @ ("status" | "stop" | "logs")] => vec![(*action).to_owned()],
            _ => {
                return Err(
                    "Use /parkour train presets, start NAME, start custom COURSE, start route COURSE, status, stop or logs.".into(),
                );
            }
        };
        let mut words = vec!["--world".into(), world.to_owned()];
        let status = operation[0] == "status";
        words.extend(operation);
        let worker = thread::Builder::new()
            .name("parkour-training".into())
            .spawn(move || {
                let output = helper(&words)?;
                if status {
                    describe_status(&output)
                } else {
                    Ok(output)
                }
            })
            .map_err(|error| format!("Could not start training request: {error}"))?;
        self.pending = Some(Pending {
            epoch: level.epoch(),
            player: player.uuid,
            worker,
        });
        Ok("Checking training request…".into())
    }

    pub fn finish(
        &mut self,
        host: &mut dyn Host,
        event: &ServerTickEvent<'_>,
    ) -> Option<(u128, Result<String, String>)> {
        if !matches!(event.phase, ServerTickPhase::ServerTickEnd { .. })
            || !self
                .pending
                .as_ref()
                .is_some_and(|pending| pending.worker.is_finished())
        {
            return None;
        }
        let pending = self.pending.take().unwrap();
        let result = pending
            .worker
            .join()
            .unwrap_or_else(|_| Err("Training request failed.".into()));
        if pending.epoch == event.context.epoch {
            match &result {
                Ok(message) => {
                    for line in message.lines() {
                        host.tell(pending.player, feedback(Ok(line.into())));
                    }
                }
                Err(error) => {
                    host.tell(pending.player, feedback(Err(error.clone())));
                }
            }
            return Some((pending.player, result));
        }
        None
    }
}

fn studio_operation(name: &str, digest: &str, profile: Profile, seconds: u64) -> Vec<String> {
    vec![
        "start-studio".into(),
        name.into(),
        digest.into(),
        profile.0.into(),
        seconds.to_string(),
    ]
}

pub fn helper(words: &[impl AsRef<std::ffi::OsStr>]) -> Result<String, String> {
    let python = env::var_os("PARKOUR_TRAIN_PYTHON").ok_or(LAUNCH_GUIDANCE)?;
    let helper = env::var_os("PARKOUR_TRAIN_HELPER").ok_or(LAUNCH_GUIDANCE)?;
    let output = Command::new(python)
        .arg(helper)
        .args(words)
        .stdin(Stdio::null())
        .output()
        .map_err(|error| {
            log::warn!("Could not run the Parkour training helper: {error}");
            LAUNCH_GUIDANCE.to_owned()
        })?;
    if !output.status.success() {
        log::warn!(
            "Parkour training helper failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
        let message = clean_line(&String::from_utf8_lossy(&output.stdout), 155);
        return Err(if message.is_empty() {
            "Training request failed. See the Horizon log.".into()
        } else {
            message
        });
    }
    let details = String::from_utf8_lossy(&output.stderr);
    if !details.trim().is_empty() {
        log::info!("{}", details.trim());
    }
    let message = String::from_utf8(output.stdout).map_err(|error| error.to_string())?;
    Ok(message.trim_end().into())
}

pub fn experiment_id(run: &str) -> String {
    format!(
        "horizon-{}",
        run.trim_start_matches("run-")
            .to_ascii_lowercase()
            .replace('.', "-")
    )
}

pub fn managed_root() -> Option<PathBuf> {
    env::var_os("PARKOUR_TRAIN_DIR").map(PathBuf::from)
}

pub fn clean_line(text: &str, limit: usize) -> String {
    text.chars()
        .filter(|ch| !ch.is_control())
        .take(limit)
        .collect()
}

pub fn validate_snapshots(directory: &ReplayDirectory, run: &mut Run) -> usize {
    let count = run.snapshots.len();
    run.snapshots
        .retain(|snapshot| load_snapshot(directory, &run.course, &run.course_id, snapshot).is_ok());
    count - run.snapshots.len()
}

fn describe_status(data: &str) -> Result<String, String> {
    #[derive(Deserialize)]
    struct Reward {
        mean: f64,
        ticks: u64,
        age: f64,
    }
    #[derive(Deserialize)]
    struct Status {
        run: Option<serde_json::Value>,
        notice: Option<String>,
        background: Option<String>,
        #[serde(default)]
        active: bool,
        #[serde(default)]
        heartbeat_age: f64,
        #[serde(default)]
        stop_requested: bool,
        #[serde(default)]
        stale: bool,
        profile: Option<String>,
        optimized_ticks: Option<u64>,
        native_successes: Option<u64>,
        training_episodes: Option<u64>,
        best_return: Option<f64>,
        training_proximity: Option<f64>,
        #[serde(default)]
        custom_course: bool,
        task_version: Option<String>,
        reward: Option<Reward>,
        error: Option<String>,
        warning: Option<String>,
    }
    let status: Status =
        serde_json::from_str(data).map_err(|error| format!("Invalid training status: {error}"))?;
    let Some(entry) = status.run else {
        return Ok([status
            .notice
            .unwrap_or_else(|| "No training run for this save.".into())]
        .into_iter()
        .chain(status.background)
        .collect::<Vec<_>>()
        .join("\n"));
    };
    let mut run = Index::parse(&serde_json::json!({"version": 1, "runs": [entry]}).to_string())?
        .runs
        .remove(0);
    if !run.snapshots.is_empty()
        && let Some(root) = managed_root()
    {
        match ReplayDirectory::open(&root) {
            Ok(directory) => {
                validate_snapshots(&directory, &mut run);
            }
            Err(error) => {
                log::warn!("Could not verify Parkour status replays: {error}");
                run.snapshots.clear();
            }
        }
    }
    let latest_snapshot = run
        .snapshots
        .last()
        .map_or("unavailable", |snapshot| snapshot.id.as_str());
    let latest_checkpoint = run
        .latest_checkpoint
        .as_deref()
        .and_then(|path| path.rsplit('/').next())
        .unwrap_or("unavailable");
    let reward = status.reward.map_or("unavailable".into(), |reward| {
        format!(
            "{:.3} at tick {} ({:.1}s old)",
            reward.mean, reward.ticks, reward.age
        )
    });
    let activity = if status.stale {
        "stale"
    } else if status.active {
        "active"
    } else {
        "inactive"
    };
    let count = crate::run_index::ticks;
    let proximity = if status.custom_course {
        "Grounded goal proximity"
    } else if status.task_version.as_deref() == Some("autonomous_parkour_v1") {
        "Native finish indicator"
    } else {
        "Route progress"
    };
    let mut lines = vec![
        format!("{} | {} | {}", run.id, run.course_id, run.status.label()),
        status
            .profile
            .unwrap_or_else(|| "Training profile unavailable".into()),
        format!(
            "Applied ticks {} | Optimized ticks {}",
            count(run.env_ticks),
            count(status.optimized_ticks)
        ),
        format!(
            "Worker {activity} | Heartbeat {:.1}s old{}",
            status.heartbeat_age,
            if status.stop_requested && status.active {
                " | Stop requested"
            } else {
                ""
            }
        ),
        format!(
            "Native completions {} / {} episodes | {proximity} {}",
            count(status.native_successes),
            count(status.training_episodes),
            status
                .training_proximity
                .map_or("—".into(), |p| format!("{:.1}%", 100.0 * p))
        ),
        format!(
            "Best shaped return {} | Mean training reward {reward}",
            status
                .best_return
                .map_or("—".into(), |value| format!("{value:.3}"))
        ),
        run.evaluation_summary(),
        format!("Checkpoint {latest_checkpoint} | Latest replay {latest_snapshot}"),
    ];
    for diagnostic in [status.error.as_ref(), status.warning.as_ref()]
        .into_iter()
        .flatten()
    {
        log::warn!("Parkour training {}: {diagnostic}", run.id);
    }
    if status.stale {
        lines.push("Heartbeat is stale. Check /parkour train logs.".into());
    } else if run.status.label() == "interrupted" {
        lines.push("Worker exited before finalizing. Check /parkour train logs.".into());
    } else if status.error.is_some() || status.warning.is_some() || run.status.label() == "failed" {
        lines.push("Check /parkour train logs for worker details.".into());
    }
    lines.extend(status.background);
    Ok(lines.join("\n"))
}

#[cfg(test)]
mod m8_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn every_studio_profile_dispatches_only_its_allowlisted_id_and_course_binding() {
        for definition in crate::studio_profiles::definitions() {
            let profile = definition.profile();
            assert_eq!(
                studio_operation("six-jump", &"a".repeat(64), profile, 60),
                ["start-studio", "six-jump", &"a".repeat(64), profile.0, "60"]
            );
        }
    }

    #[test]
    fn chat_reports_effective_profile_and_lifecycle_without_confusing_metrics() {
        let mut data = json!({
            "run": {
                "id": "horizon-20261107t053840-721748z-abc",
                "archive_id": "run-20261107T053840.721748Z-abc",
                "course_id": "course-a",
                "course": {"path":"run/course.json", "sha256":"a".repeat(64)},
                "status": "running",
                "env_ticks": 4120,
                "metrics": [],
                "snapshots": [],
            },
            "profile": "M9a | Action v5 | Observation v4\nReward m1_goal_distance_v4",
            "active": true, "stale": true, "heartbeat_age": 11,
            "optimized_ticks": 4096, "native_successes": 0, "training_episodes": 8,
            "training_proximity": 0.99, "custom_course": true,
        });
        let status = describe_status(&data.to_string()).unwrap();
        assert!(status.contains("course-a | running"));
        assert!(status.contains("M9a | Action v5 | Observation v4\nReward m1_goal_distance_v4"));
        assert!(status.contains("Applied ticks 4120 | Optimized ticks 4096"));
        assert!(
            status.contains("Native completions 0 / 8 episodes | Grounded goal proximity 99.0%")
        );
        assert!(status.contains("Heartbeat is stale. Check /parkour train logs."));

        data["custom_course"] = json!(false);
        data["task_version"] = json!("autonomous_parkour_v1");
        data["training_proximity"] = json!(1.0);
        let status = describe_status(&data.to_string()).unwrap();
        assert!(status.contains("Native finish indicator 100.0%"));

        data["run"]["status"] = json!("interrupted");
        data["active"] = json!(false);
        data["stale"] = json!(false);
        data["error"] = json!(r"C:\hidden\path\train.log");
        let status = describe_status(&data.to_string()).unwrap();
        assert!(status.contains("Worker exited before finalizing"));
        assert!(!status.contains(r"C:\hidden"));
    }
}
