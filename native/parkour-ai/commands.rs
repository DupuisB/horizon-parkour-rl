use crate::{
    authoring::{Cell, Region, Snapshot, SpawnMarker, validate_name},
    course::MAX_ROUTE_TARGETS,
    training::LAUNCH_GUIDANCE,
    world_identity,
};
use horizon_client::{
    mod_api::{
        Flow, Host, LevelRef, NativeAuthority, NativeCommand, NativeServerPlayer, NativeWorldEpoch,
        PerformCommandEvent, RegisterCommandsEvent, ServerTickEvent, ServerTickPhase,
        WorldLifecycleEvent, WorldPhase,
    },
    pose::Pose,
    text::{RED, Text},
};
use std::{
    collections::HashMap,
    env,
    io::Write,
    path::Path,
    process::{Command, Stdio},
    thread::{self, JoinHandle},
};

const USAGES: [&str; 9] = [
    "pos1 <x:integer> <y:integer> <z:integer>",
    "pos2 <x:integer> <y:integer> <z:integer>",
    "spawn",
    "goal <x:integer> <y:integer> <z:integer>",
    "route add <x:integer> <y:integer> <z:integer>",
    "route clear",
    "status",
    "clear",
    "export <name:word>",
];

#[derive(Default)]
struct Selection {
    pos1: Option<Cell>,
    pos2: Option<Cell>,
    spawn: Option<SpawnMarker>,
    goal: Option<Cell>,
    route: Vec<Cell>,
}

impl Selection {
    fn status(&self, exporting: bool) -> String {
        let cell = |cell: Option<Cell>| cell.map_or("missing".into(), |cell| format!("{cell:?}"));
        let spawn = self.spawn.map_or("missing".into(), |spawn| {
            format!(
                "{:?} yaw {:.2} pitch {:.2}",
                spawn.position, spawn.yaw, spawn.pitch
            )
        });
        format!(
            "pos1 {} | pos2 {} | spawn {} | goal {} | route targets {}{}{}",
            cell(self.pos1),
            cell(self.pos2),
            spawn,
            cell(self.goal),
            self.route.len(),
            self.pos1.zip(self.pos2).map_or(String::new(), |(a, b)| {
                let [x, y, z] = std::array::from_fn(|i| i64::from(a[i].abs_diff(b[i])) + 1);
                format!(" | {x}×{y}×{z} blocks")
            }),
            if exporting { " | export pending" } else { "" },
        )
    }
}

struct Pending {
    epoch: NativeWorldEpoch,
    player: u128,
    worker: JoinHandle<Result<String, String>>,
}

#[derive(Default)]
pub struct Authoring {
    epoch: Option<NativeWorldEpoch>,
    world: Option<String>,
    selections: HashMap<(u128, LevelRef), Selection>,
    pending: Option<Pending>,
}

impl Authoring {
    pub fn register(event: &mut RegisterCommandsEvent<'_>) {
        event.commands.extend(
            USAGES
                .iter()
                .map(|usage| NativeCommand::op(&format!("parkour {usage}"), 2)),
        );
    }

    pub fn lifecycle(&mut self, event: &WorldLifecycleEvent<'_>, world: Option<String>) {
        if event.context.authority != NativeAuthority::IntegratedServer {
            return;
        }
        match event.phase {
            WorldPhase::WorldOpenReady => {
                self.epoch = Some(event.context.epoch);
                self.world = world;
                self.selections.clear();
            }
            WorldPhase::WorldCloseFinal | WorldPhase::WorldCloseFailed
                if self.epoch == Some(event.context.epoch) =>
            {
                self.epoch = None;
                self.world = None;
                self.selections.clear();
            }
            _ => {}
        }
    }

    pub fn finish_export(&mut self, host: &mut dyn Host, event: &ServerTickEvent<'_>) {
        if self.epoch != Some(event.context.epoch)
            || !matches!(event.phase, ServerTickPhase::ServerTickEnd { .. })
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
            .unwrap_or_else(|_| Err("The export worker stopped unexpectedly.".into()));
        if pending.epoch == event.context.epoch {
            host.tell(pending.player, feedback(result));
        }
    }

    pub fn command(&mut self, host: &mut dyn Host, event: &PerformCommandEvent<'_>) -> Flow {
        let mut words = event.command.split_ascii_whitespace();
        if words.next() != Some("parkour") {
            return Flow::Continue;
        }
        let args = words.collect::<Vec<_>>();
        let result = self.handle(host, event.player, &args);
        host.feedback(feedback(result));
        Flow::Cancel
    }

    fn handle(
        &mut self,
        host: &dyn Host,
        player: &NativeServerPlayer,
        args: &[&str],
    ) -> Result<String, String> {
        if player.permission < 2 || player.game_mode != 1 {
            return Err("Parkour authoring requires Creative mode and commands enabled.".into());
        }
        let level = host
            .level(&player.dimension)
            .filter(|level| self.epoch == Some(level.epoch()))
            .ok_or("Parkour authoring requires a local integrated world.")?;
        if level.dimension() != "minecraft:overworld" {
            return Err("Parkour authoring is available in the Overworld.".into());
        }

        let key = (player.uuid, level);
        let exporting = self.pending.is_some();
        if args == ["clear"] {
            self.selections.remove(&key);
            return Ok("Selection cleared.".into());
        }

        let selection = self.selections.entry(key).or_default();
        match args {
            ["pos1", x, y, z] => selection.pos1 = Some(parse_cell([x, y, z])?),
            ["pos2", x, y, z] => selection.pos2 = Some(parse_cell([x, y, z])?),
            ["spawn"] => {
                selection.spawn = Some(SpawnMarker::standing(player.position, player.yaw, player.pitch)?);
            }
            ["goal", x, y, z] => selection.goal = Some(parse_cell([x, y, z])?),
            ["route", "add", x, y, z] => {
                let target = parse_cell([x, y, z])?;
                if selection.route.contains(&target) {
                    return Err(format!("Route already contains {target:?}."));
                }
                if selection.route.len() == MAX_ROUTE_TARGETS {
                    return Err(format!("A route can have at most {MAX_ROUTE_TARGETS} targets."));
                }
                selection.route.push(target);
                return Ok(format!("Route target {} added at {target:?}.", selection.route.len()));
            }
            ["route", "clear"] => selection.route.clear(),
            ["status"] => {}
            ["export", name] => {
                validate_name(name)?;
                if exporting {
                    return Err("An export is already running. Wait for its result.".into());
                }
                let (Some(pos1), Some(pos2), Some(spawn), Some(goal)) =
                    (selection.pos1, selection.pos2, selection.spawn, selection.goal)
                else {
                    let missing = [
                        ("pos1", selection.pos1.is_none()),
                        ("pos2", selection.pos2.is_none()),
                        ("spawn", selection.spawn.is_none()),
                        ("goal", selection.goal.is_none()),
                    ]
                    .into_iter()
                    .filter_map(|(name, missing)| missing.then_some(name))
                    .collect::<Vec<_>>()
                    .join(", ");
                    return Err(format!("Set missing selection markers with /parkour: {missing}."));
                };
                let directory = world_identity::export_dir(
                    self.world.as_deref().ok_or(world_identity::UNAVAILABLE)?,
                )?;
                let height = level.height(host).ok_or("The selected level is unavailable.")?;
                let region = Region::new(pos1, pos2, height)?;
                let standing = Pose::Standing.dimensions(1.0);
                let mut snapshot = region.capture(
                    spawn,
                    goal,
                    [f64::from(standing.width), f64::from(standing.height)],
                    |cell| level.is_loaded(host, cell),
                    |cell| level.block_state(host, cell),
                )?;
                snapshot.route.clone_from(&selection.route);
                let id = name.to_string();
                let worker = thread::Builder::new()
                    .name("parkour-export".into())
                    .spawn(move || write_export(&directory, &id, &snapshot))
                    .map_err(|error| format!("Could not start export: {error}"))?;
                self.pending = Some(Pending {
                    epoch: level.epoch(),
                    player: player.uuid,
                    worker,
                });
                return Ok(format!("Exporting {name}…"));
            }
            _ => return Err("Use /parkour pos1 X Y Z, pos2 X Y Z, spawn, goal X Y Z, route add X Y Z, route clear, status, clear or export NAME.".into()),
        }
        Ok(selection.status(exporting))
    }
}

fn parse_cell(words: [&str; 3]) -> Result<Cell, String> {
    let [x, y, z] = words.map(str::parse::<i32>);
    match (x, y, z) {
        (Ok(x), Ok(y), Ok(z)) => Ok([x, y, z]),
        _ => Err("Enter three absolute integer block coordinates (X Y Z).".into()),
    }
}

pub fn feedback(result: Result<String, String>) -> Text {
    match result {
        Ok(message) => Text::literal(format!("Parkour AI | {message}")),
        Err(message) => Text::literal(format!("Parkour AI | {message}")).with_color(RED),
    }
}

fn write_export(directory: &Path, name: &str, snapshot: &Snapshot) -> Result<String, String> {
    let binary = env::var_os("PARKOUR_EXPORTER").ok_or(LAUNCH_GUIDANCE)?;
    let payload = serde_json::to_vec(snapshot).map_err(|error| error.to_string())?;
    let mut child = Command::new(binary)
        .arg(directory)
        .arg(name)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            log::warn!("Could not start the Parkour course writer: {error}");
            LAUNCH_GUIDANCE.to_owned()
        })?;
    let sent = child.stdin.take().unwrap().write_all(&payload);
    let output = child
        .wait_with_output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        let error = String::from_utf8_lossy(&output.stderr);
        log::warn!(
            "Parkour export {name} failed ({}): {}",
            output.status,
            error.trim()
        );
        if error.contains("already exists. Choose a different name.") {
            return Err(format!(
                "Export {name}.json already exists. Choose a new name."
            ));
        }
        if error.starts_with("Invalid route: ") {
            return Err(error.trim().to_owned());
        }
        return Err(format!("Could not save {name}.json. See the Horizon log."));
    }
    sent.map_err(|error| format!("Could not send the course snapshot: {error}"))?;
    log::info!("{}", String::from_utf8_lossy(&output.stdout).trim());
    Ok(format!(
        "Saved {} blocks to {name}.json in this save's exports.",
        snapshot.blocks.len()
    ))
}
