use crate::{
    commands::feedback,
    replay::{Frame, Replay},
    replay_files::{Metadata, ReplayDirectory},
    replay_geometry::ReplayGeometry,
};
use horizon_client::{
    mod_api::{
        Host, LevelRef, NativeAuthority, NativeCommand, NativeServerPlayer, NativeWorldEpoch,
        RegisterCommandsEvent, ServerTickEvent, ServerTickPhase, WorldLifecycleEvent, WorldPhase,
    },
    pose::Pose,
};

pub const OVERWORLD: &str = "minecraft:overworld";

const USAGES: [&str; 7] = [
    "list",
    "load <name:word>",
    "play",
    "pause",
    "step",
    "reset",
    "stop",
];

#[derive(Default)]
pub struct ReplaySession {
    epoch: Option<NativeWorldEpoch>,
    active: Option<Active>,
    invalidated: Option<u128>,
}

struct Active {
    name: String,
    owner: u128,
    level: LevelRef,
    geometry: ReplayGeometry,
    playback: Playback,
    metadata: Metadata,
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
                    "Use /parkour replay list, load NAME, play, pause, step, reset or stop.".into(),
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
        event.commands.extend(
            USAGES
                .iter()
                .map(|usage| NativeCommand::op(&format!("parkour replay {usage}"), 2)),
        );
    }

    pub fn lifecycle(&mut self, event: &WorldLifecycleEvent<'_>) {
        if event.context.authority != NativeAuthority::IntegratedServer {
            return;
        }
        match event.phase {
            WorldPhase::WorldOpenReady => {
                *self = Self {
                    epoch: Some(event.context.epoch),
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

    pub fn command(
        &mut self,
        host: &dyn Host,
        player: &NativeServerPlayer,
        args: &[&str],
    ) -> Result<String, String> {
        if player.permission < 2 || player.game_mode != 1 || player.address != "127.0.0.1" {
            return Err(
                "Parkour replay requires a local Creative player with commands enabled.".into(),
            );
        }
        let level = host
            .level(&player.dimension)
            .filter(|level| self.epoch == Some(level.epoch()) && level.dimension() == OVERWORLD)
            .ok_or("Parkour replay requires a local integrated Overworld.")?;

        if self
            .active
            .as_ref()
            .is_some_and(|active| active.owner != player.uuid)
        {
            return Err("The replay is controlled by the Creative player who loaded it.".into());
        }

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
                self.active = Some(Active {
                    name: (*name).into(),
                    owner: player.uuid,
                    level,
                    geometry,
                    playback: Playback {
                        replay,
                        playing: false,
                    },
                    metadata,
                });
            }
            ["stop"] => {
                self.active = None;
                return Ok("Replay stopped and ghost cleared.".into());
            }
            ["play"] => {
                let active = self.active.as_mut().ok_or("Load a replay first.")?;
                if let Err(error) = active.geometry.validate(
                    |cell| level.is_loaded(host, cell),
                    |cell| level.block_state(host, cell),
                ) {
                    self.active = None;
                    return Err(error);
                }
                active.playback.control("play")?;
            }
            [command] => {
                let active = self.active.as_mut().ok_or("Load a replay first.")?;
                active.playback.control(command)?;
            }
            _ => {
                return Err(
                    "Use /parkour replay list, load NAME, play, pause, step, reset or stop.".into(),
                );
            }
        }

        let active = self.active.as_ref().unwrap();
        let playback = &active.playback;
        let (frame, [yaw, pitch]) = playback.pose();
        Ok(format!(
            "{} | {} tick {}/{} | XYZ {:?} yaw {yaw} pitch {pitch}",
            active.name,
            playback.state(),
            frame.tick,
            playback.replay.last_tick(),
            frame.position,
        ))
    }

    pub fn block_changed(&mut self, cell: [i32; 3]) {
        if let Some(active) = &self.active
            && active.geometry.contains(cell)
        {
            self.invalidated = self.active.take().map(|active| active.owner);
        }
    }

    pub fn server_tick(&mut self, host: &mut dyn Host, event: &ServerTickEvent<'_>) {
        if self.epoch != Some(event.context.epoch)
            || !matches!(event.phase, ServerTickPhase::ServerTickEnd { .. })
        {
            return;
        }
        if let Some(owner) = self.invalidated.take() {
            host.tell(owner, feedback(Err("Replay cleared because the course geometry changed. Load it again to revalidate.".into())));
        }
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
    }

    pub fn client_tick(&mut self, in_overworld: bool) {
        if let Some(active) = &mut self.active {
            if !in_overworld {
                active.playback.playing = false;
            } else if active.playback.playing {
                active.playback.advance();
            }
        }
    }

    pub fn pose(&self) -> Option<(Frame, [f32; 2])> {
        self.active.as_ref().map(|active| active.playback.pose())
    }

    pub fn hud(&self) -> Option<[String; 2]> {
        let active = self.active.as_ref()?;
        let playback = &active.playback;
        let frame = playback.replay.current();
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
                active.metadata.label(),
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
mod m8b_tests {
    use super::*;
    use crate::{m8b_tests::recording, replay::Status};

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
                owner: 42,
                level: LevelRef::new(NativeWorldEpoch::new(1), OVERWORLD),
                geometry,
                playback: Playback {
                    replay,
                    playing: true,
                },
                metadata: Metadata::default(),
            }),
            ..ReplaySession::default()
        };
        let [summary, telemetry] = session.hud().unwrap();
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
        assert_eq!(session.invalidated, Some(42));
    }
}
