use crate::{
    authoring::{Cell, validate_name},
    commands::feedback,
    course::Course,
    replay_files::ReplayDirectory,
    replay_geometry::ReplayGeometry,
    run_index::{Index, Run, load_snapshot},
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
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread::{self, JoinHandle},
};

const PRESETS: &str = include_str!("training-presets.json");
const USAGES: [&str; 6] = [
    "presets",
    "start <name:word>",
    "start custom <course:word>",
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
        args: &[&str],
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
            return Ok(lines.join("\n"));
        }

        if self.pending.is_some() {
            return Err("A training request is already running. Wait for its result.".into());
        }
        let words = match args {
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
                let height = level
                    .height(host)
                    .ok_or("The training level is unavailable.")?;
                ReplayGeometry::for_course(&course, height, preset.min, preset.max)?
                    .validate(
                        |cell| level.is_loaded(host, cell),
                        |cell| level.block_state(host, cell),
                    )
                    .map_err(|error| format!("Course {}: {error}", preset.course))?;
                vec![
                    "start".to_owned(),
                    (*name).to_owned(),
                    preset.sha256.clone(),
                ]
            }
            ["start", name] | ["start", "custom", name] => {
                validate_name(name)
                    .map_err(|error| format!("Unknown preset or invalid export. {error}"))?;
                let directory =
                    env::var_os("PARKOUR_EXPORT_DIR").ok_or("Missing PARKOUR_EXPORT_DIR.")?;
                let definition = ReplayDirectory::open(Path::new(&directory))
                    .and_then(|dir| dir.read(&format!("{name}.json")))
                    .map_err(|error| format!("Exported course {name} unavailable: {error}"))?;
                let course = Course::from_json(&definition)
                    .map_err(|error| format!("Invalid M1 course {name}: {error}"))?;
                if course.id.0 != *name {
                    return Err(format!(
                        "Export ID must match the selected course name {name}."
                    ));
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
                .map_err(|error| format!("Course {name}: {error}"))?;
                vec![
                    "start-custom".into(),
                    (*name).into(),
                    format!("{:x}", Sha256::digest(definition)),
                ]
            }
            [action @ ("status" | "stop" | "logs")] => vec![(*action).to_owned()],
            _ => {
                return Err(
                    "Use /parkour train presets, start NAME, start custom COURSE, status, stop or logs.".into(),
                );
            }
        };
        let worker = thread::Builder::new()
            .name("parkour-training".into())
            .spawn(move || {
                let output = helper(&words)?;
                if words[0] == "status" {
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

    pub fn finish(&mut self, host: &mut dyn Host, event: &ServerTickEvent<'_>) {
        if !matches!(event.phase, ServerTickPhase::ServerTickEnd { .. })
            || !self
                .pending
                .as_ref()
                .is_some_and(|pending| pending.worker.is_finished())
        {
            return;
        }
        let pending = self.pending.take().unwrap();
        let result = pending
            .worker
            .join()
            .unwrap_or_else(|_| Err("Training request failed.".into()));
        if pending.epoch == event.context.epoch {
            match result {
                Ok(message) => {
                    for line in message.lines() {
                        host.tell(pending.player, feedback(Ok(line.into())));
                    }
                }
                Err(error) => {
                    host.tell(pending.player, feedback(Err(error)));
                }
            }
        }
    }
}

pub fn helper(words: &[impl AsRef<std::ffi::OsStr>]) -> Result<String, String> {
    let python =
        env::var_os("PARKOUR_TRAIN_PYTHON").ok_or("Launch via scripts/native-client.sh.")?;
    let helper =
        env::var_os("PARKOUR_TRAIN_HELPER").ok_or("Launch via scripts/native-client.sh.")?;
    let output = Command::new(python)
        .arg(helper)
        .args(words)
        .stdin(Stdio::null())
        .output()
        .map_err(|error| {
            format!("Could not run the training helper. Check the repository's .venv: {error}")
        })?;
    if !output.status.success() {
        return Err(format!(
            "Training helper failed ({}) {}",
            output.status,
            clean_line(&String::from_utf8_lossy(&output.stderr), 300)
        ));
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
        run: serde_json::Value,
        active: bool,
        heartbeat_age: f64,
        stop_requested: bool,
        reward: Option<Reward>,
        error: Option<String>,
        warning: Option<String>,
    }
    let status: Status =
        serde_json::from_str(data).map_err(|error| format!("Invalid training status: {error}"))?;
    let mut run =
        Index::parse(&serde_json::json!({"version": 1, "runs": [status.run]}).to_string())?
            .runs
            .remove(0);
    if let Some(root) = managed_root() {
        let directory = ReplayDirectory::open(&root)?;
        validate_snapshots(&directory, &mut run);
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
    let activity = if status.active { "active" } else { "inactive" };
    let mut lines = vec![
        run.summary(),
        format!(
            "Worker {activity} | Heartbeat {:.1}s old{}",
            status.heartbeat_age,
            if status.stop_requested && status.active {
                " | Stop requested"
            } else {
                ""
            }
        ),
        format!("Mean training reward {reward}"),
        run.completion_summary(),
        format!("Checkpoint {latest_checkpoint}"),
        format!("Latest replay {latest_snapshot}"),
    ];
    lines.extend(
        [status.error, status.warning]
            .into_iter()
            .flatten()
            .map(|line| clean_line(&line, 240)),
    );
    Ok(lines.join("\n"))
}
