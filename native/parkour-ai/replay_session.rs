use crate::{
    best_files::Mode,
    best_loop::{BestLoop, ReplayView, TrainingView},
    commands::feedback,
    course::Course,
    replay::{Frame, Replay},
    replay_files::{Metadata, ReplayDirectory},
    replay_geometry::ReplayGeometry,
    run_browser::{Browser, Loaded, SnapshotLabel, StudioRun},
    world_identity,
};
use horizon_client::{
    mod_api::{
        Host, LevelRef, NativeAuthority, NativeCommand, NativeServerPlayer, NativeWorldEpoch,
        RegisterCommandsEvent, ServerTickEvent, ServerTickPhase, WorldLifecycleEvent, WorldPhase,
    },
    pose::Pose,
};

pub const OVERWORLD: &str = "minecraft:overworld";

fn replay_game_mode(game_mode: i32) -> bool {
    matches!(game_mode, 1 | 3)
}

const USAGES: [&str; 8] = [
    "list",
    "load <name:word>",
    "play",
    "pause",
    "step",
    "reset",
    "restart",
    "stop",
];

#[derive(Default)]
pub struct ReplaySession {
    epoch: Option<NativeWorldEpoch>,
    world: Option<String>,
    active: Option<Active>,
    invalidated: Option<u128>,
    browser: Browser,
    best: BestLoop,
}

struct Active {
    name: String,
    course: String,
    owner: u128,
    level: LevelRef,
    geometry: ReplayGeometry,
    playback: Playback,
    source: Source,
}

enum Source {
    Standalone(Metadata),
    Experiment(SnapshotLabel),
}

struct Playback {
    replay: Replay,
    playing: bool,
}

impl Playback {
    fn play(&mut self) {
        if self.replay.current().tick == self.replay.last_tick() {
            self.replay.seek(0);
        }
        self.playing = true;
    }

    fn advance(&mut self) {
        self.replay.seek(self.replay.current().tick + 1);
        if self.replay.current().tick == self.replay.last_tick() {
            self.playing = false;
        }
    }

    fn control(&mut self, command: &str) -> Result<(), String> {
        match command {
            "play" => self.play(),
            "restart" => {
                self.replay.seek(0);
                self.play();
            }
            "pause" => self.playing = false,
            "step" => {
                self.playing = false;
                self.advance();
            }
            "reset" => {
                self.playing = false;
                self.replay.seek(0);
            }
            _ => {
                return Err(
                    "Use /parkour replay list, load NAME, play, pause, step, reset, restart or stop.".into(),
                );
            }
        }
        Ok(())
    }

    fn state(&self) -> &'static str {
        if self.playing { "Playing" } else { "Paused" }
    }

    fn pose(&self) -> (Frame, [f32; 2]) {
        (self.replay.current(), self.replay.current_orientation())
    }
}

impl ReplaySession {
    pub fn register(event: &mut RegisterCommandsEvent<'_>) {
        BestLoop::register(event);
        event.commands.extend(
            USAGES
                .iter()
                .map(|usage| NativeCommand::op(&format!("parkour replay {usage}"), 2)),
        );
    }

    pub fn lifecycle(&mut self, event: &WorldLifecycleEvent<'_>, world: Option<String>) {
        if event.context.authority != NativeAuthority::IntegratedServer {
            return;
        }
        match event.phase {
            WorldPhase::WorldOpenReady => {
                *self = Self {
                    epoch: Some(event.context.epoch),
                    world,
                    ..Self::default()
                };
            }
            WorldPhase::WorldCloseFinal | WorldPhase::WorldCloseFailed
                if self.epoch == Some(event.context.epoch) =>
            {
                *self = Self::default();
            }
            _ => {}
        }
    }

    pub fn training_context(
        &self,
        host: &dyn Host,
        player: &NativeServerPlayer,
    ) -> Result<(LevelRef, Option<String>), String> {
        self.level_for(host, player)
            .map(|level| (level, self.world.clone()))
    }

    pub(crate) fn level_for(
        &self,
        host: &dyn Host,
        player: &NativeServerPlayer,
    ) -> Result<LevelRef, String> {
        if player.permission < 2
            || !replay_game_mode(player.game_mode)
            || player.address != "127.0.0.1"
        {
            return Err(
                "Parkour replay and runs require a local Creative or Spectator player with commands enabled."
                    .into(),
            );
        }
        host.level(&player.dimension)
            .filter(|level| self.epoch == Some(level.epoch()) && level.dimension() == OVERWORLD)
            .ok_or("Parkour replay and runs require a local integrated Overworld.".into())
    }

    fn check_owner(&self, player: u128) -> Result<(), String> {
        if self
            .active
            .as_ref()
            .is_some_and(|active| active.owner != player)
        {
            return Err("The replay is controlled by the player who loaded it.".into());
        }
        Ok(())
    }

    pub fn command(
        &mut self,
        host: &dyn Host,
        player: &NativeServerPlayer,
        group: &str,
        args: &[&str],
    ) -> Result<String, String> {
        let level = self.level_for(host, player)?;
        if matches!(group, "best" | "latest") {
            if !player.local_owner || player.permission < 4 {
                return Err("Live replay requires the local owner with commands enabled.".into());
            }
            return match (group, args) {
                (_, ["loop"]) | ("latest", ["swarm", "loop"]) => {
                    if self.world.is_none() {
                        return Err(world_identity::UNAVAILABLE.into());
                    }
                    self.check_owner(player.uuid)?;
                    let kind = match (group, args) {
                        ("best", _) => Mode::Best,
                        ("latest", ["swarm", "loop"]) => Mode::Swarm,
                        _ => Mode::Latest,
                    };
                    let message = self.best.start(player.uuid, kind)?;
                    self.active = None;
                    self.browser.cancel_selection();
                    Ok(message)
                }
                (_, ["stop"]) => {
                    self.best.stop();
                    Ok("Replay loop stopped and ghost cleared.".into())
                }
                (_, ["status"]) => Ok(self.best.status()),
                _ => Err("Use /parkour best loop, latest loop, latest swarm loop, latest stop or latest status.".into()),
            };
        }
        if group == "runs" {
            if matches!(args, ["play", ..]) {
                self.check_owner(player.uuid)?;
            }
            return self.browser.command(
                player.uuid,
                player.local_owner && player.permission >= 4,
                args,
            );
        }
        self.check_owner(player.uuid)?;

        match args {
            ["list"] => {
                let names = ReplayDirectory::configured()?.list()?;
                if names.is_empty() {
                    return Ok("No replay pairs found in PARKOUR_REPLAY_DIR.".into());
                }
                return Ok(format!("Replays ({}) | {}", names.len(), names.join(", ")));
            }
            ["load", name] => {
                let (course, replay, metadata) = ReplayDirectory::configured()?.load(name)?;
                self.activate(
                    host,
                    level,
                    player.uuid,
                    (course, replay),
                    Source::Standalone(metadata),
                    (*name).into(),
                )?;
                self.browser.cancel_selection();
            }
            ["stop"] => {
                self.clear_studio();
                return Ok("Replay stopped and ghost cleared.".into());
            }
            [command @ ("play" | "restart")] => {
                let active = self.active.as_mut().ok_or("Load a replay first.")?;
                if let Err(error) = active.geometry.validate(
                    |cell| level.is_loaded(host, cell),
                    |cell| level.block_state(host, cell),
                ) {
                    self.active = None;
                    return Err(error);
                }
                active.playback.control(command)?;
            }
            [command] => {
                let active = self.active.as_mut().ok_or("Load a replay first.")?;
                active.playback.control(command)?;
            }
            _ => {
                return Err(
                    "Use /parkour replay list, load NAME, play, pause, step, reset, restart or stop.".into(),
                );
            }
        }

        Ok(self.describe_pose())
    }

    fn activate(
        &mut self,
        host: &dyn Host,
        level: LevelRef,
        owner: u128,
        (course, replay): (Course, Replay),
        source: Source,
        name: String,
    ) -> Result<(), String> {
        let height = level
            .height(host)
            .ok_or("The replay level is unavailable.")?;
        let standing = Pose::Standing.dimensions(1.0);
        let geometry = ReplayGeometry::new(
            &course,
            &replay,
            height,
            [f64::from(standing.width), f64::from(standing.height)],
        )?;
        geometry.validate(
            |cell| level.is_loaded(host, cell),
            |cell| level.block_state(host, cell),
        )?;
        self.best.stop();
        self.active = Some(Active {
            name,
            course: course.id.0,
            owner,
            level,
            geometry,
            playback: Playback {
                replay,
                playing: matches!(source, Source::Experiment(_)),
            },
            source,
        });
        Ok(())
    }

    fn finish_experiment(
        &mut self,
        host: &dyn Host,
        owner: u128,
        loaded: Loaded,
    ) -> Result<String, String> {
        let selection = match loaded {
            Loaded::Refreshed(message) => return Ok(message),
            Loaded::Snapshot(selection) => selection,
        };
        let player = host
            .server_players()
            .into_iter()
            .find(|player| player.uuid == owner)
            .ok_or("The requesting player left the world.")?;
        let level = self.level_for(host, &player)?;
        self.check_owner(owner)?;
        let name = format!(
            "{} | {} | Step {} | {}",
            selection.course.id.0,
            selection.label.run,
            selection.label.training_ticks,
            selection.label.id
        );
        self.activate(
            host,
            level,
            owner,
            (selection.course, selection.replay),
            Source::Experiment(selection.label),
            name,
        )?;
        Ok(self.describe_pose())
    }

    fn describe_pose(&self) -> String {
        let active = self.active.as_ref().unwrap();
        let playback = &active.playback;
        let (frame, [yaw, pitch]) = playback.pose();
        format!(
            "{} | {} tick {}/{} | XYZ {:?} yaw {yaw} pitch {pitch}",
            active.name,
            playback.state(),
            frame.tick,
            playback.replay.last_tick(),
            frame.position,
        )
    }

    pub fn studio_runs(&self) -> Vec<StudioRun> {
        self.browser.studio_runs()
    }

    pub fn studio_controls(
        &mut self,
        host: &dyn Host,
        player: &NativeServerPlayer,
        control: &str,
    ) -> Result<String, String> {
        if control == "status" {
            self.level_for(host, player)?;
            return Ok(self
                .hud()
                .into_iter()
                .flatten()
                .chain(self.best.status().lines().map(str::to_owned))
                .collect::<Vec<_>>()
                .join("\n"));
        }
        if self.best.active() && control != "stop" {
            let level = self.level_for(host, player)?;
            if !player.local_owner {
                return Err("The local owner controls live ghosts.".into());
            }
            return self.best.control(host, level, control);
        }
        self.command(host, player, "replay", &[control])
    }

    pub fn clear_studio(&mut self) {
        self.browser.cancel_selection();
        self.active = None;
        self.best.stop();
    }

    pub fn block_changed(&mut self, cell: [i32; 3]) {
        self.best.block_changed(cell);
        if let Some(active) = &self.active
            && active.geometry.contains(cell)
        {
            self.invalidated = self.active.take().map(|active| active.owner);
        }
    }

    pub fn server_tick(
        &mut self,
        host: &mut dyn Host,
        event: &ServerTickEvent<'_>,
    ) -> Option<(u128, Result<String, String>)> {
        if self.epoch != Some(event.context.epoch)
            || !matches!(event.phase, ServerTickPhase::ServerTickEnd { .. })
        {
            return None;
        }
        if let Some(world) = &self.world
            && let Some(level) = host
                .level(OVERWORLD)
                .filter(|level| self.epoch == Some(level.epoch()))
        {
            let owner = host
                .server_players()
                .into_iter()
                .find(|player| {
                    player.local_owner
                        && player.permission >= 4
                        && replay_game_mode(player.game_mode)
                        && player.dimension == OVERWORLD
                })
                .map(|player| player.uuid);
            self.best.server_tick(host, level, owner, world);
        }
        if let Some(owner) = self.invalidated.take() {
            host.tell(owner, feedback(Err("Replay cleared because the course geometry changed. Load it again to revalidate.".into())));
        }
        let finished = self.browser.finish().map(|(owner, result)| {
            let result = result.and_then(|loaded| self.finish_experiment(host, owner, loaded));
            host.tell(owner, feedback(result.clone()));
            (owner, result)
        });
        if let Some(active) = &self.active
            && let Err(error) = active
                .geometry
                .check_loaded(|cell| active.level.is_loaded(host, cell))
        {
            host.tell(
                active.owner,
                feedback(Err(format!("Replay cleared. {error}"))),
            );
            self.active = None;
        }
        finished
    }

    pub fn client_tick(&mut self, in_overworld: bool) {
        self.best.client_tick(in_overworld);
        if let Some(active) = &mut self.active {
            if !in_overworld {
                active.playback.playing = false;
            } else if active.playback.playing {
                active.playback.advance();
            }
        }
    }

    pub fn pose(&self) -> Option<(Frame, [f32; 2])> {
        if self.best.is_swarm() {
            return None; // A floating label on every overlapping ghost would obscure the swarm.
        }
        self.poses().next()
    }

    pub fn poses(&self) -> impl Iterator<Item = (Frame, [f32; 2])> + '_ {
        self.active
            .as_ref()
            .into_iter()
            .map(|active| active.playback.pose())
            .chain(self.best.poses())
    }

    pub fn poses_with_state(&self) -> impl Iterator<Item = (Frame, [f32; 2], bool)> + '_ {
        let best_playing = self.best.is_playing();
        self.active
            .as_ref()
            .into_iter()
            .map(|active| {
                let (frame, angles) = active.playback.pose();
                (frame, angles, active.playback.playing)
            })
            .chain(
                self.best
                    .poses()
                    .map(move |(frame, angles)| (frame, angles, best_playing)),
            )
    }

    pub fn training_view(&self) -> Option<TrainingView> {
        self.best.training_view()
    }

    pub fn background_training_view(&self) -> Option<TrainingView> {
        self.best.background_training_view()
    }

    pub fn replay_view(&self) -> Option<ReplayView> {
        let Some(active) = &self.active else {
            return self.best.replay_view();
        };
        let replay = &active.playback.replay;
        let cursor = replay.current().tick;
        let end = replay.last_tick();
        let (source, run, recording, model_ticks) = match &active.source {
            Source::Experiment(label) => (
                "Archive",
                Some(label.run.clone()),
                label.id.clone(),
                Some(label.training_ticks),
            ),
            Source::Standalone(_) => ("Replay", None, active.name.clone(), None),
        };
        Some(ReplayView {
            source,
            run,
            course: Some(active.course.clone()),
            recording: Some(recording),
            model_ticks,
            state: if cursor == end && !active.playback.playing {
                "Finished"
            } else {
                active.playback.state()
            },
            cursor: Some((cursor, end)),
            outcome: Some(replay.last().status),
        })
    }

    pub fn hud(&self) -> Option<[String; 2]> {
        let active = self.active.as_ref()?;
        let playback = &active.playback;
        let frame = playback.replay.current();
        if let Source::Experiment(label) = &active.source {
            return Some([
                format!(
                    "{} | Step {} | {:?}",
                    label.run, label.training_ticks, label.outcome
                ),
                format!(
                    "{} | {} tick {}/{}",
                    label.id,
                    playback.state(),
                    frame.tick,
                    playback.replay.last_tick()
                ),
            ]);
        }
        let Source::Standalone(metadata) = &active.source else {
            unreachable!()
        };
        Some([
            format!(
                "Replay {} | {} {}/{} | Native {:?}",
                active.name,
                playback.state(),
                frame.tick,
                playback.replay.last_tick(),
                playback.replay.last().status
            ),
            format!(
                "{} | Ground {} | Velocity {}",
                metadata.label(),
                frame
                    .grounded
                    .map_or("unavailable", |grounded| if grounded {
                        "yes"
                    } else {
                        "no"
                    }),
                frame.velocity.map_or_else(
                    || "unavailable".into(),
                    |[x, y, z]| format!("{x:.2}/{y:.2}/{z:.2}")
                )
            ),
        ])
    }
}

#[cfg(test)]
mod parkour_replay_tests {
    use super::*;
    use crate::{parkour_replay_fixtures::recording, replay::Status};

    #[test]
    fn replays_are_available_in_creative_and_spectator() {
        assert!(replay_game_mode(1));
        assert!(replay_game_mode(3));
        assert!(!replay_game_mode(0));
        assert!(!replay_game_mode(2));
    }

    #[test]
    fn play_pause_step_reset_and_restart_select_only_the_recorded_poses() {
        let (_, replay) = recording();
        let mut playback = Playback {
            replay,
            playing: false,
        };
        let spawn = playback.pose();
        assert_eq!(spawn.0.position, [-0.5, 64.0, 0.5]);
        assert_eq!(spawn.1, [90.0, -15.0]);
        playback.control("play").unwrap();
        assert!(playback.playing);
        playback.control("pause").unwrap();
        assert_eq!(playback.pose(), spawn);
        playback.control("step").unwrap();
        let airborne = playback.pose();
        assert_eq!(airborne.0.position, [0.5, 65.1, -0.1]);
        assert_eq!(airborne.1, [-22.5, -15.0]);
        assert!(!playback.playing);
        playback.control("play").unwrap();
        playback.advance();
        let landed = playback.pose();
        assert_eq!(landed.0.status, Status::Success);
        assert!(!playback.playing);
        playback.control("step").unwrap();
        assert_eq!(playback.pose(), landed);
        playback.control("play").unwrap();
        assert_eq!(playback.pose(), spawn);
        playback.advance();
        assert_eq!(playback.pose(), airborne);
        playback.control("restart").unwrap();
        assert_eq!(playback.pose(), spawn);
        assert!(playback.playing);
        playback.advance();
        assert_eq!(playback.pose(), airborne);
        playback.advance();
        assert_eq!(playback.pose(), landed);
        playback.control("reset").unwrap();
        assert_eq!(playback.pose(), spawn);
        assert!(!playback.playing);
    }

    #[test]
    fn client_tick_updates_the_draw_pose_and_course_edits_remove_it() {
        let (course, replay) = recording();
        let geometry = ReplayGeometry::new(&course, &replay, (-64, 384), [0.6, 1.8]).unwrap();
        let mut session = ReplaySession {
            active: Some(Active {
                name: "test".into(),
                course: "native-test".into(),
                owner: 42,
                level: LevelRef::new(NativeWorldEpoch::new(1), OVERWORLD),
                geometry,
                playback: Playback {
                    replay,
                    playing: true,
                },
                source: Source::Standalone(Metadata::default()),
            }),
            ..ReplaySession::default()
        };
        let [summary, telemetry] = session.hud().unwrap();
        let view = session.replay_view().unwrap();
        assert_eq!(view.course.as_deref(), Some("native-test"));
        assert_eq!(view.cursor, Some((0, 2)));
        assert_eq!(view.outcome, Some(Status::Success));
        assert_eq!(summary, "Replay test | Playing 0/2 | Native Success");
        assert_eq!(
            telemetry,
            "Checkpoint unavailable | Ground unavailable | Velocity unavailable"
        );
        session.client_tick(true);
        let pose = session.pose().unwrap();
        assert_eq!(
            (pose.0.tick, pose.0.position, pose.1),
            (1, [0.5, 65.1, -0.1], [-22.5, -15.0])
        );
        session.client_tick(false);
        session.client_tick(true);
        assert_eq!(session.pose(), Some(pose));
        session.block_changed([10, 64, 10]);
        assert_eq!(session.pose(), Some(pose));
        session.block_changed([0, 64, 1]);
        assert!(session.pose().is_none());
        assert!(session.hud().is_none());
        assert!(session.replay_view().is_none());
        assert_eq!(session.invalidated, Some(42));
    }
}
