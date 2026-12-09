use crate::{
    authoring::validate_name,
    commands::feedback,
    course::Course,
    replay_files::ReplayDirectory,
    replay_geometry::ReplayGeometry,
    run_index::{Index, Run, load_snapshot},
    studio_profiles::{Profile, definitions},
    world_identity,
};
use horizon_client::mod_api::{
    Host, LevelRef, NativeCommand, NativeServerPlayer, NativeWorldEpoch, RegisterCommandsEvent,
    ServerTickEvent, ServerTickPhase,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    env,
    ffi::OsStr,
    io::{BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{Arc, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

pub const LAUNCH_GUIDANCE: &str = "Relaunch with scripts/launch-minecraft.ps1. If needed, run setup-windows.ps1 and build-windows.ps1.";
const USAGES: [&str; 7] = [
    "profiles",
    "start <course:word>",
    "start <course:word> <profile:word>",
    "start <course:word> <profile:word> <duration:word>",
    "status",
    "stop",
    "logs",
];

const EVAL_MODEL_NAMES: [&str; 6] = [
    "diverse-voxel",
    "diverse-voxel-best",
    "diverse-runway",
    "voxel",
    "runway",
    "clearance",
];

const EVAL_MAX_SAMPLES: u32 = 4096;

const EVAL_USAGES: [&str; 4] = [
    "models",
    "<model:word> greedy <course:word>",
    "<model:word> sample <course:word>",
    "<model:word> sample <course:word> <samples:word>",
];

const LEGACY_EVAL_USAGES: [&str; 3] = [
    "greedy <course:word>",
    "sample <course:word>",
    "sample <course:word> <samples:word>",
];

fn parse_evaluation<'a>(
    command: &str,
    args: &'a [&'a str],
) -> Result<(&'a str, &'a str, &'a str, u32), String> {
    let (model, args) = match command {
        "eval2" => ("runway", args),
        "eval3" => ("voxel", args),
        _ if matches!(args.first(), Some(&("greedy" | "sample"))) => ("clearance", args),
        _ => args
            .split_first()
            .map(|(model, rest)| (*model, rest))
            .unwrap_or(("", args)),
    };
    let (mode, course, samples) = match args {
        ["greedy", course] => ("greedy", *course, 0),
        ["sample", course] => ("sample", *course, 64),
        ["sample", course, count] => {
            let samples = count.parse::<u32>().ok()
                .filter(|value| (1..=EVAL_MAX_SAMPLES).contains(value))
                .ok_or("Choose between 1 and 4096 sampled attempts.")?;
            ("sample", *course, samples)
        }
        _ => return Err("Use /parkour eval models, /parkour eval MODEL greedy COURSE, or /parkour eval MODEL sample COURSE [SAMPLES]. Models: diverse-voxel, diverse-voxel-best, diverse-runway, voxel, runway, clearance, PATH.pt, or LAYOUT=PATH.pt.".into()),
    };
    Ok((model, mode, course, samples))
}

fn parse_duration(text: &str) -> Result<u64, String> {
    if text.eq_ignore_ascii_case("unlimited") {
        return Ok(0);
    }
    text.parse::<u64>()
        .ok()
        .filter(|value| matches!(value, 0 | 30 | 60 | 180 | 600))
        .ok_or_else(|| {
            "Choose a duration of 30, 60, 180, 600 seconds, 0, or unlimited.".to_string()
        })
}

struct Pending {
    epoch: NativeWorldEpoch,
    player: u128,
    worker: JoinHandle<Result<String, String>>,
    is_eval: bool,
}

#[derive(Deserialize)]
struct EvalResponse {
    replay: Option<String>,
    message: String,
}

#[derive(Serialize)]
struct EvalRequest<'a> {
    world: &'a str,
    selection: &'a str,
    name: &'a str,
    sha256: &'a str,
    mode: &'a str,
    samples: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct EvalModel {
    pub id: String,
    pub label: String,
    pub path: String,
    pub layout: String,
}

#[derive(Deserialize)]
struct EvalServerResponse {
    ok: bool,
    replay: Option<String>,
    message: Option<String>,
    models: Option<Vec<EvalModel>>,
    error: Option<String>,
}

struct EvalProcess {
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
    stdout: BufReader<ChildStdout>,
}

impl EvalProcess {
    fn spawn(python: &OsStr, helper: &OsStr) -> Result<Self, String> {
        let mut child = Command::new(python)
            .arg(helper)
            .arg("eval-server")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| {
                log::warn!("Could not start the Parkour eval worker: {error}");
                LAUNCH_GUIDANCE.to_owned()
            })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Parkour eval worker stdin unavailable.".to_owned())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Parkour eval worker stdout unavailable.".to_owned())?;
        Ok(Self {
            child,
            stdin: Some(BufWriter::new(stdin)),
            stdout: BufReader::new(stdout),
        })
    }

    fn round_trip(&mut self, payload: &str) -> Result<String, std::io::Error> {
        let stdin = self.stdin.as_mut().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::BrokenPipe, "eval worker stdin closed")
        })?;
        stdin.write_all(payload.as_bytes())?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        let mut response = String::new();
        let read = self.stdout.read_line(&mut response)?;
        if read == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "eval worker closed stdout",
            ));
        }
        Ok(response)
    }
}

impl Drop for EvalProcess {
    fn drop(&mut self) {
        drop(self.stdin.take());
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(10));
                }
                Ok(None) | Err(_) => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    return;
                }
            }
        }
    }
}

#[derive(Default)]
struct EvalWorker {
    process: Option<EvalProcess>,
}

impl EvalWorker {
    fn evaluate(
        &mut self,
        python: &OsStr,
        helper: &OsStr,
        request: &EvalRequest<'_>,
    ) -> Result<String, String> {
        let payload = serde_json::to_string(request)
            .map_err(|error| format!("Could not encode evaluation request: {error}"))?;
        for attempt in 0..2 {
            if self.process.is_none() {
                self.process = Some(EvalProcess::spawn(python, helper)?);
            }
            let response = match self.process.as_mut().unwrap().round_trip(&payload) {
                Ok(line) => line,
                Err(error) => {
                    log::warn!(
                        "Parkour eval worker disconnected on attempt {}: {error}",
                        attempt + 1
                    );
                    self.process = None;
                    if attempt == 0 {
                        continue;
                    }
                    return Err(
                        "Evaluation worker exited unexpectedly. See the Horizon log.".into(),
                    );
                }
            };
            let parsed: EvalServerResponse = match serde_json::from_str(response.trim_end()) {
                Ok(parsed) => parsed,
                Err(error) => {
                    log::warn!("Invalid Parkour eval worker response: {error}");
                    self.process = None;
                    return Err("Invalid evaluation response. See the Horizon log.".into());
                }
            };
            if !parsed.ok {
                let message = clean_line(
                    parsed
                        .error
                        .as_deref()
                        .unwrap_or("Evaluation failed. See the Horizon log."),
                    155,
                );
                return Err(if message.is_empty() {
                    "Evaluation failed. See the Horizon log.".into()
                } else {
                    message
                });
            }
            let reply = serde_json::json!({
                "replay": parsed.replay,
                "message": parsed.message.unwrap_or_default(),
            });
            return Ok(reply.to_string());
        }
        Err("Evaluation worker exited unexpectedly. See the Horizon log.".into())
    }

    fn list_models(&mut self, python: &OsStr, helper: &OsStr) -> Result<Vec<EvalModel>, String> {
        let payload = r#"{"action":"list-models"}"#;
        for attempt in 0..2 {
            if self.process.is_none() {
                self.process = Some(EvalProcess::spawn(python, helper)?);
            }
            let response = match self.process.as_mut().unwrap().round_trip(payload) {
                Ok(line) => line,
                Err(error) => {
                    log::warn!(
                        "Parkour eval worker disconnected while listing models on attempt {}: {error}",
                        attempt + 1
                    );
                    self.process = None;
                    if attempt == 0 {
                        continue;
                    }
                    return Err(
                        "Evaluation worker exited unexpectedly. See the Horizon log.".into(),
                    );
                }
            };
            let parsed: EvalServerResponse = match serde_json::from_str(response.trim_end()) {
                Ok(parsed) => parsed,
                Err(error) => {
                    log::warn!("Invalid Parkour eval worker model list response: {error}");
                    self.process = None;
                    return Err("Invalid checkpoint list response. See the Horizon log.".into());
                }
            };
            if !parsed.ok {
                let message = clean_line(
                    parsed
                        .error
                        .as_deref()
                        .unwrap_or("Could not list checkpoints. See the Horizon log."),
                    155,
                );
                return Err(if message.is_empty() {
                    "Could not list checkpoints. See the Horizon log.".into()
                } else {
                    message
                });
            }
            return Ok(parsed.models.unwrap_or_default());
        }
        Err("Evaluation worker exited unexpectedly. See the Horizon log.".into())
    }
}

#[derive(Default)]
pub struct Training {
    pending: Option<Pending>,
    eval_worker: Arc<Mutex<EvalWorker>>,
}

impl Training {
    pub fn register(event: &mut RegisterCommandsEvent<'_>) {
        event.commands.extend(
            USAGES
                .iter()
                .map(|usage| NativeCommand::op(&format!("parkour train {usage}"), 4)),
        );
        event.commands.extend(
            EVAL_USAGES
                .iter()
                .map(|usage| NativeCommand::op(&format!("parkour eval {usage}"), 2)),
        );
        for model in EVAL_MODEL_NAMES {
            for usage in LEGACY_EVAL_USAGES {
                event.commands.push(NativeCommand::op(
                    &format!("parkour eval {model} {usage}"),
                    2,
                ));
            }
        }
        for command in ["eval", "eval2", "eval3"] {
            event.commands.extend(
                LEGACY_EVAL_USAGES
                    .iter()
                    .map(|usage| NativeCommand::op(&format!("parkour {command} {usage}"), 2)),
            );
        }
    }

    fn validate_live_course(
        host: &dyn Host,
        level: LevelRef,
        world: &str,
        name: &str,
        expected_digest: Option<&str>,
        require_route: bool,
    ) -> Result<String, String> {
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
        if expected_digest.is_some_and(|expected| expected != digest) {
            return Err("Course changed since preview. Select it again.".into());
        }
        let course = Course::from_json(&definition).map_err(|error| {
            log::warn!("Invalid Parkour course v1 {name}: {error}");
            format!("Invalid course {filename}. Export the selection with a new name.")
        })?;
        if course.id.0 != *name {
            return Err(format!(
                "Export ID must match the selected course name {name}."
            ));
        }
        if require_route && course.route.is_none() {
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
        Ok(digest)
    }

    pub fn list_models(&mut self) -> Result<Vec<EvalModel>, String> {
        let python = env::var_os("PARKOUR_TRAIN_PYTHON").ok_or(LAUNCH_GUIDANCE)?;
        let helper_script = env::var_os("PARKOUR_TRAIN_HELPER").ok_or(LAUNCH_GUIDANCE)?;
        let mut guard = self
            .eval_worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.list_models(&python, &helper_script)
    }

    pub fn eval_command(
        &mut self,
        host: &dyn Host,
        player: &NativeServerPlayer,
        level: LevelRef,
        world: Option<&str>,
        command: &str,
        args: &[&str],
    ) -> Result<String, String> {
        if command == "eval" && args == ["models"] {
            let models = self.list_models()?;
            if models.is_empty() {
                return Ok("No policy checkpoints found under artifacts/.".into());
            }
            let mut lines = vec![
                "Available checkpoints (use /parkour eval MODEL greedy|sample COURSE):".into(),
            ];
            lines.extend(
                models
                    .iter()
                    .map(|m| format!("{} ({}) | {}", m.id, m.layout, m.label)),
            );
            return Ok(lines.join("\n"));
        }
        if self.pending.is_some() {
            return Err(
                "A training or evaluation request is already running. Wait for its result.".into(),
            );
        }
        let world = world.ok_or(world_identity::UNAVAILABLE)?;
        let (model, mode, name, samples) = parse_evaluation(command, args)?;
        let digest = Self::validate_live_course(host, level, world, name, None, true)?;
        let python = env::var_os("PARKOUR_TRAIN_PYTHON").ok_or(LAUNCH_GUIDANCE)?;
        let helper_script = env::var_os("PARKOUR_TRAIN_HELPER").ok_or(LAUNCH_GUIDANCE)?;
        let eval_worker = Arc::clone(&self.eval_worker);
        let world = world.to_owned();
        let selection = model.to_owned();
        let course_name = name.to_owned();
        let mode_owned = mode.to_owned();
        let worker = thread::Builder::new()
            .name("parkour-eval".into())
            .spawn(move || {
                let request = EvalRequest {
                    world: &world,
                    selection: &selection,
                    name: &course_name,
                    sha256: &digest,
                    mode: &mode_owned,
                    samples,
                };
                let mut guard = eval_worker
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                guard.evaluate(&python, &helper_script, &request)
            })
            .map_err(|error| format!("Could not start evaluation request: {error}"))?;
        self.pending = Some(Pending {
            epoch: level.epoch(),
            player: player.uuid,
            worker,
            is_eval: true,
        });
        Ok(format!("Evaluating {model} on {name} ({mode})…"))
    }

    pub fn command(
        &mut self,
        host: &dyn Host,
        player: &NativeServerPlayer,
        level: LevelRef,
        world: Option<&str>,
        args: &[&str],
        selection: Option<(&str, Profile, &str)>,
    ) -> Result<String, String> {
        if args == ["profiles"] {
            let mut lines = vec!["Training profiles (Action v7 · Observation v6/v7):".into()];
            lines.extend(
                definitions()
                    .iter()
                    .map(|def| format!("{} ({}) | {}", def.id, def.label, def.description)),
            );
            return Ok(lines.join("\n"));
        }

        if self.pending.is_some() {
            return Err("A training request is already running. Wait for its result.".into());
        }
        let world = world.ok_or(world_identity::UNAVAILABLE)?;
        let operation = match args {
            ["start", name, rest @ ..] => {
                let (profile, seconds) = if let Some((_, profile, _)) = selection {
                    let seconds = match rest {
                        [_, seconds] | [seconds] => parse_duration(seconds)?,
                        _ => return Err("Choose a training duration.".into()),
                    };
                    (profile, seconds)
                } else {
                    let (profile_id, seconds_str) = match rest {
                        [] => (Profile::DEFAULT.0, None),
                        [id] => (*id, None),
                        [id, seconds] => (*id, Some(*seconds)),
                        _ => {
                            return Err(
                                "Use /parkour train start COURSE [PROFILE] [SECONDS|unlimited]."
                                    .into(),
                            );
                        }
                    };
                    let def = definitions()
                        .iter()
                        .find(|def| {
                            def.id
                                == if profile_id == "A1Z" {
                                    "A1Forward"
                                } else {
                                    profile_id
                                }
                        })
                        .ok_or("Unknown profile. Use /parkour train profiles.")?;
                    let seconds = match seconds_str {
                        None => 0,
                        Some(text) => parse_duration(text)?,
                    };
                    (def.profile(), seconds)
                };
                let digest = Self::validate_live_course(
                    host,
                    level,
                    world,
                    name,
                    selection.map(|(expected, _, _)| expected),
                    profile.definition().requires_route,
                )?;
                let mut operation = studio_operation(name, &digest, profile, seconds);
                if let Some((_, _, rewards)) = selection {
                    operation.push(rewards.into());
                }
                operation
            }
            [action @ ("status" | "stop" | "logs")] => vec![(*action).to_owned()],
            _ => {
                return Err(
                    "Use /parkour train profiles, start COURSE [PROFILE], status, stop or logs."
                        .into(),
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
            is_eval: false,
        });
        Ok("Checking training request…".into())
    }

    pub fn finish(
        &mut self,
        host: &mut dyn Host,
        event: &ServerTickEvent<'_>,
    ) -> Option<(u128, Result<String, String>, Option<String>)> {
        if !matches!(event.phase, ServerTickPhase::ServerTickEnd { .. })
            || !self
                .pending
                .as_ref()
                .is_some_and(|pending| pending.worker.is_finished())
        {
            return None;
        }
        let pending = self.pending.take().unwrap();
        let raw_result = pending
            .worker
            .join()
            .unwrap_or_else(|_| Err("Training request failed.".into()));
        let (result, auto_replay) = if pending.is_eval {
            match raw_result {
                Ok(json_str) => match serde_json::from_str::<EvalResponse>(&json_str) {
                    Ok(parsed) => (Ok(parsed.message), parsed.replay),
                    Err(_) => (Ok(json_str), None),
                },
                Err(err) => (Err(err), None),
            }
        } else {
            (raw_result, None)
        };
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
            return Some((pending.player, result, auto_replay));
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
mod parkour_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn evaluation_accepts_named_models_paths_and_legacy_commands() {
        use super::parse_evaluation;

        assert_eq!(
            parse_evaluation("eval", &["voxel", "greedy", "course"]).unwrap(),
            ("voxel", "greedy", "course", 0)
        );
        assert_eq!(
            parse_evaluation("eval", &["voxel=artifacts/model.pt", "sample", "course"]).unwrap(),
            ("voxel=artifacts/model.pt", "sample", "course", 64)
        );
        assert_eq!(
            parse_evaluation("eval", &["greedy", "course"]).unwrap(),
            ("clearance", "greedy", "course", 0)
        );
        assert_eq!(
            parse_evaluation("eval2", &["sample", "course", "1"]).unwrap(),
            ("runway", "sample", "course", 1)
        );
        assert_eq!(
            parse_evaluation("eval3", &["greedy", "course"]).unwrap(),
            ("voxel", "greedy", "course", 0)
        );
        assert_eq!(
            parse_evaluation("eval", &["diverse-voxel", "sample", "course", "512"]).unwrap(),
            ("diverse-voxel", "sample", "course", 512)
        );
        assert!(parse_evaluation("eval", &["runway", "sample", "course", "4097"]).is_err());
    }

    #[test]
    fn every_studio_profile_dispatches_only_its_allowlisted_id_and_course_binding() {
        for definition in crate::studio_profiles::definitions() {
            let profile = definition.profile();
            assert_eq!(
                studio_operation("six-jump", &"a".repeat(64), profile, 60),
                ["start-studio", "six-jump", &"a".repeat(64), profile.0, "60"]
            );
            assert_eq!(
                studio_operation("six-jump", &"a".repeat(64), profile, 0),
                ["start-studio", "six-jump", &"a".repeat(64), profile.0, "0"]
            );
        }
        assert_eq!(parse_duration("unlimited"), Ok(0));
        assert_eq!(parse_duration("UNLIMITED"), Ok(0));
        assert_eq!(parse_duration("0"), Ok(0));
        assert_eq!(parse_duration("600"), Ok(600));
        assert!(parse_duration("45").is_err());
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
            "profile": "Autonomous A1 | Action v7 | Observation v6\nReward goal_potential_v1",
            "active": true, "stale": true, "heartbeat_age": 11,
            "optimized_ticks": 4096, "native_successes": 0, "training_episodes": 8,
            "training_proximity": 1.0, "custom_course": false,
            "task_version": "autonomous_parkour_v1",
        });
        let status = describe_status(&data.to_string()).unwrap();
        assert!(status.contains("course-a | running"));
        assert!(
            status.contains("Autonomous A1 | Action v7 | Observation v6\nReward goal_potential_v1")
        );
        assert!(status.contains("Applied ticks 4120 | Optimized ticks 4096"));
        assert!(
            status.contains("Native completions 0 / 8 episodes | Native finish indicator 100.0%")
        );
        assert!(status.contains("Heartbeat is stale. Check /parkour train logs."));

        data["run"]["status"] = json!("interrupted");
        data["active"] = json!(false);
        data["stale"] = json!(false);
        data["error"] = json!(r"C:\hidden\path\train.log");
        let status = describe_status(&data.to_string()).unwrap();
        assert!(status.contains("Worker exited before finalizing"));
        assert!(!status.contains(r"C:\hidden"));
    }

    #[test]
    fn eval_worker_reuses_warm_process_handles_errors_respawns_and_drops_cleanly() {
        let python = env::var_os("PYO3_PYTHON")
            .or_else(|| env::var_os("PARKOUR_TRAIN_PYTHON"))
            .unwrap_or_else(|| "python".into());
        let unique = format!(
            "parkour-eval-worker-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = env::temp_dir().join(unique);
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("stub_eval.py");
        let exit_marker = dir.join("exited.txt");
        let crash_flag = dir.join("crashed.flag");
        let script_body = format!(
            r#"import json, os, sys
from pathlib import Path
assert sys.argv[1:] == ["eval-server"], sys.argv
exit_marker = Path({exit_marker:?})
crash_flag = Path({crash_flag:?})
for line in sys.stdin:
    req = json.loads(line)
    mode = req["mode"]
    if mode == "fail":
        resp = {{"ok": False, "error": f"bad course pid={{os.getpid()}}"}}
    elif mode == "crash-once" and not crash_flag.exists():
        crash_flag.write_text("1", encoding="utf-8")
        sys.exit(2)
    elif mode == "corrupt":
        sys.stdout.write("not-json\n")
        sys.stdout.flush()
        continue
    else:
        resp = {{
            "ok": True,
            "replay": f"replay-{{req['name']}}-{{os.getpid()}}",
            "message": f"ok pid={{os.getpid()}} samples={{req['samples']}}",
        }}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
exit_marker.write_text(str(os.getpid()), encoding="utf-8")
"#,
            exit_marker = exit_marker.to_string_lossy(),
            crash_flag = crash_flag.to_string_lossy(),
        );
        std::fs::write(&script, script_body).unwrap();

        let make_req = |mode: &'static str, samples: u32| EvalRequest {
            world: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            selection: "voxel",
            name: "six-jump",
            sha256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            mode,
            samples,
        };

        {
            let mut worker = EvalWorker::default();

            let first: EvalResponse = serde_json::from_str(
                &worker
                    .evaluate(&python, script.as_os_str(), &make_req("greedy", 0))
                    .unwrap(),
            )
            .unwrap();
            let first_child_id = worker.process.as_ref().unwrap().child.id();
            assert!(
                first
                    .replay
                    .as_deref()
                    .is_some_and(|replay| replay.starts_with("replay-six-jump-"))
            );
            assert!(first.message.contains("samples=0"));

            // Second request reuses the exact same warm child process (and Python interpreter PID).
            let second: EvalResponse = serde_json::from_str(
                &worker
                    .evaluate(&python, script.as_os_str(), &make_req("sample", 16))
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(worker.process.as_ref().unwrap().child.id(), first_child_id);
            assert_eq!(second.replay, first.replay);
            assert!(second.message.contains("samples=16"));

            // Application error keeps the warm worker alive.
            let err = worker
                .evaluate(&python, script.as_os_str(), &make_req("fail", 0))
                .unwrap_err();
            assert!(err.contains("bad course"));
            assert_eq!(worker.process.as_ref().unwrap().child.id(), first_child_id);

            // Unexpected crash triggers a single transparent respawn and succeeds.
            let recovered: EvalResponse = serde_json::from_str(
                &worker
                    .evaluate(&python, script.as_os_str(), &make_req("crash-once", 4))
                    .unwrap(),
            )
            .unwrap();
            let second_child_id = worker.process.as_ref().unwrap().child.id();
            assert_ne!(second_child_id, first_child_id);
            assert_ne!(recovered.replay, first.replay);
            assert!(
                recovered
                    .replay
                    .as_deref()
                    .is_some_and(|replay| replay.starts_with("replay-six-jump-"))
            );

            // Corrupt protocol line resets the worker so a subsequent call respawns cleanly.
            let corrupt_err = worker
                .evaluate(&python, script.as_os_str(), &make_req("corrupt", 0))
                .unwrap_err();
            assert!(corrupt_err.contains("Invalid evaluation response"));
            assert!(worker.process.is_none());

            let after_corrupt = worker
                .evaluate(&python, script.as_os_str(), &make_req("greedy", 0))
                .unwrap();
            assert!(after_corrupt.contains("ok pid="));
        }

        // Dropping EvalWorker closed stdin so the warm child exited cleanly on EOF.
        assert!(exit_marker.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
