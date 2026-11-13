use crate::{
    authoring::{Cell, Snapshot, SpawnMarker, validate_name},
    course::MAX_ROUTE_TARGETS,
    studio_editor::{Click, Draft, Mode, ObjectiveEdit, check_support},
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

const USAGES: [&str; 12] = [
    "help",
    "pos1",
    "pos2",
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

impl Draft {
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
                format!(
                    " | {x}×{y}×{z} ({} cells)",
                    i128::from(x) * i128::from(y) * i128::from(z)
                )
            }),
            if exporting { " | export pending" } else { "" },
        )
    }
}

struct Pending {
    epoch: NativeWorldEpoch,
    player: u128,
    level: LevelRef,
    draft: Draft,
    worker: JoinHandle<Result<String, String>>,
}

#[derive(Default)]
pub struct Authoring {
    epoch: Option<NativeWorldEpoch>,
    world: Option<String>,
    selections: HashMap<(u128, LevelRef), Draft>,
    pending: Option<Pending>,
}

impl Authoring {
    pub fn register(event: &mut RegisterCommandsEvent<'_>) {
        event.commands.push(NativeCommand::new("parkour"));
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

    pub fn finish_export(
        &mut self,
        host: &mut dyn Host,
        event: &ServerTickEvent<'_>,
    ) -> Option<(u128, Result<String, String>)> {
        if self.epoch != Some(event.context.epoch)
            || !matches!(event.phase, ServerTickPhase::ServerTickEnd { .. })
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
            .unwrap_or_else(|_| Err("The export worker stopped unexpectedly.".into()));
        if pending.epoch == event.context.epoch {
            if result.is_ok()
                && let Some(draft) = self.selections.get_mut(&(pending.player, pending.level))
                && *draft == pending.draft
            {
                draft.dirty = false;
            }
            host.tell(pending.player, feedback(result.clone()));
            return Some((pending.player, result));
        }
        None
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

    pub fn level_for(
        &self,
        host: &dyn Host,
        player: &NativeServerPlayer,
    ) -> Result<LevelRef, String> {
        if player.permission < 2 || player.game_mode != 1 {
            return Err("Parkour authoring requires Creative mode and commands enabled.".into());
        }
        host.level(&player.dimension)
            .filter(|level| {
                self.epoch == Some(level.epoch()) && level.dimension() == "minecraft:overworld"
            })
            .ok_or_else(|| "Parkour authoring requires a local integrated Overworld.".into())
    }

    pub fn world(&self) -> Result<&str, String> {
        self.world
            .as_deref()
            .ok_or_else(|| world_identity::UNAVAILABLE.into())
    }

    pub fn set_draft(&mut self, player: u128, level: LevelRef, draft: Draft) {
        self.selections.insert((player, level), draft);
    }

    pub fn draft(&self, player: u128, level: LevelRef) -> Draft {
        self.selections
            .get(&(player, level))
            .cloned()
            .unwrap_or_default()
    }

    pub fn pick(
        &mut self,
        host: &dyn Host,
        player: &NativeServerPlayer,
        click: Click,
        target: Option<Cell>,
    ) -> Result<String, String> {
        let level = self.level_for(host, player)?;
        let height = level
            .height(host)
            .ok_or("The selected level is unavailable.")?;
        self.selections
            .entry((player.uuid, level))
            .or_default()
            .pick(click, target, player.yaw, height, |cell| {
                level.block_state(host, cell)
            })
    }

    pub fn handle(
        &mut self,
        host: &dyn Host,
        player: &NativeServerPlayer,
        args: &[&str],
    ) -> Result<String, String> {
        if args == ["help"] || args.is_empty() {
            return Ok("Open /parkour or press J. Editing shortcuts: pos1 [X Y Z], pos2 [X Y Z], status, export NAME. Advanced groups: route, train, runs, replay, best, latest.".into());
        }
        let level = self.level_for(host, player)?;
        let height = level
            .height(host)
            .ok_or("The selected level is unavailable.")?;
        let key = (player.uuid, level);
        let exporting = self.pending.is_some();
        if args == ["clear"] {
            self.selections.remove(&key);
            return Ok("Selection cleared.".into());
        }

        let selection = self.selections.entry(key).or_default();
        match args {
            [corner @ ("pos1" | "pos2"), coords @ ..] => {
                let cell = match coords {
                    [] => player.position.map(|v| v.floor() as i32),
                    [x, y, z] => parse_cell([x, y, z])?,
                    _ => return Err("Enter all three coordinates or leave them blank.".into()),
                };
                selection.set_corner(*corner == "pos1", cell, height)?;
                return Ok(format!("{corner} {cell:?}. {} {}", selection.status(exporting), selection.guidance()));
            }
            [operation @ ("spawn" | "studio-spawn")] => {
                let mut next = selection.clone();
                let spawn = SpawnMarker::standing(player.position, player.yaw, player.pitch)?;
                next.spawn = Some(spawn);
                let from_studio = *operation == "studio-spawn";
                if from_studio {
                    let start = next.start_cell().unwrap();
                    if next.route.contains(&start) || next.goal_contains(start) {
                        return Err(format!("Block {start:?} is already a route marker."));
                    }
                    let region = if !next.auto_bounds && next.pos1.zip(next.pos2).is_some() {
                        next.region(height)?
                    } else {
                        crate::authoring::Region::new(start, start, height)?
                    };
                    check_support(&region, start, height, &|cell| level.block_state(host, cell))?;
                    next.auto_bounds |= next.pos1.is_none() && next.pos2.is_none();
                    next.mode = Mode::Route;
                }
                next.update_auto_bounds(height)?;
                next.dirty = true;
                *selection = next;
                if from_studio {
                    return Ok(format!(
                        "Start set to your position and facing. Yaw {:.1}°  Pitch {:.1}°",
                        spawn.yaw, spawn.pitch
                    ));
                }
                return Ok(selection.status(exporting));
            }
            ["goal", x, y, z] => {
                let mut next = selection.clone();
                next.goal = Some(parse_cell([x, y, z])?);
                next.goal_max = None;
                next.update_auto_bounds(height)?;
                *selection = next;
            }
            ["studio-start"] => {
                if !selection.auto_bounds { selection.region(height)?; }
                selection.mode = Mode::ChangeStart;
                return Ok(selection.guidance().into());
            }
            ["studio-finish"] => {
                if !selection.auto_bounds { selection.region(height)?; }
                if selection.spawn.is_none() {
                    return Err("Choose a start first.".into());
                }
                selection.mode = Mode::ChangeFinish;
                return Ok(selection.guidance().into());
            }
            ["studio-extend"] => {
                selection.goal = None;
                selection.goal_max = None;
                selection.mode = Mode::Route;
                selection.dirty = true;
                return Ok(selection.guidance().into());
            }
            ["studio-undo"] => selection.undo()?,
            [operation @ ("studio-remove" | "studio-up" | "studio-down"), index] => {
                let index = index.parse::<usize>().map_err(|_| "Invalid objective number.")?;
                let action = match *operation {
                    "studio-up" => ObjectiveEdit::Up,
                    "studio-down" => ObjectiveEdit::Down,
                    _ => ObjectiveEdit::Remove,
                };
                selection.edit_objective(index, action)?;
            }
            ["studio-preview"] => {
                let snapshot = capture(selection, level, host)?;
                return Ok(format!("Validated {} blocks and {} intermediate objectives.", snapshot.blocks.len(), snapshot.route.len()));
            }
            ["route", "add", x, y, z] => {
                let target = parse_cell([x, y, z])?;
                if selection.route.contains(&target) {
                    return Err(format!("Route already contains {target:?}."));
                }
                if selection.route.len() == MAX_ROUTE_TARGETS {
                    return Err(format!("A route can have at most {MAX_ROUTE_TARGETS} targets."));
                }
                let mut next = selection.clone();
                next.route.push(target);
                next.update_auto_bounds(height)?;
                next.dirty = true;
                *selection = next;
                return Ok(format!("Route target {} added at {target:?}.", selection.route.len()));
            }
            ["route", "clear"] => {
                selection.route.clear();
                selection.platform.clear();
            }
            ["status"] => return Ok(selection.status(exporting)),
            ["export", name] => {
                validate_name(name)?;
                if exporting {
                    return Err("An export is already running. Wait for its result.".into());
                }
                let directory = world_identity::export_dir(
                    self.world.as_deref().ok_or(world_identity::UNAVAILABLE)?,
                )?;
                let snapshot = capture(selection, level, host)?;
                let id = name.to_string();
                let worker = thread::Builder::new()
                    .name("parkour-export".into())
                    .spawn(move || write_export(&directory, &id, &snapshot))
                    .map_err(|error| format!("Could not start export: {error}"))?;
                self.pending = Some(Pending {
                    epoch: level.epoch(),
                    player: player.uuid,
                    level,
                    draft: selection.clone(),
                    worker,
                });
                return Ok(format!("Exporting {name}…"));
            }
            _ => return Err("Use /parkour pos1 X Y Z, pos2 X Y Z, spawn, goal X Y Z, route add X Y Z, route clear, status, clear or export NAME.".into()),
        }
        selection.update_auto_bounds(height)?;
        selection.dirty = true;
        Ok(selection.status(exporting))
    }
}

fn capture(selection: &Draft, level: LevelRef, host: &dyn Host) -> Result<Snapshot, String> {
    let height = level
        .height(host)
        .ok_or("The selected level is unavailable.")?;
    let region = selection.region(height)?;
    let spawn = selection.spawn.ok_or("Set the starting block first.")?;
    let goal = selection.goal.ok_or("Set the finish block first.")?;
    let standing = Pose::Standing.dimensions(1.0);
    let read = |cell| level.block_state(host, cell);
    let mut snapshot = region.capture(
        spawn,
        goal,
        [f64::from(standing.width), f64::from(standing.height)],
        |cell| level.is_loaded(host, cell),
        read,
    )?;
    for &target in &selection.route {
        check_support(&region, target, height, &read)?;
        if selection.start_cell() == Some(target) || selection.goal_contains(target) {
            return Err(format!(
                "Route objective {target:?} overlaps the start or finish."
            ));
        }
    }
    if let Some([x, y, z]) = selection.goal_max {
        for gx in goal[0]..=x {
            for gz in goal[2]..=z {
                check_support(&region, [gx, y, gz], height, &read)?;
            }
        }
    }
    snapshot.goal_max = selection.goal_max;
    snapshot.route.clone_from(&selection.route);
    Ok(snapshot)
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
