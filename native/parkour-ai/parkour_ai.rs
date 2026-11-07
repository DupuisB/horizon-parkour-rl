use crate::{
    commands::{Authoring, feedback},
    ghost::Ghost,
    replay_session::{OVERWORLD, ReplaySession},
    run_browser::Browser,
    training::Training,
};
use horizon_client::mod_api::{
    BlockChangedEvent, ClientTickPostEvent, Corner, Flow, Hooks, Host, HudEvent, LevelHost,
    PerformCommandEvent, RegisterCommandsEvent, ServerTickEvent, WorldLifecycleEvent,
    WorldPrimitivesEvent, WorldSubmitEvent,
};
use std::sync::Mutex;

pub fn hooks() -> Box<dyn Hooks> {
    Box::<ParkourAi>::default()
}

#[derive(Default)]
struct ParkourAi {
    authoring: Mutex<Authoring>,
    replay: Mutex<ReplaySession>,
    ghost: Ghost,
    training: Mutex<Training>,
}

fn in_overworld(host: &dyn Host) -> bool {
    host.player()
        .is_some_and(|player| player.dimension == OVERWORLD)
}

impl Hooks for ParkourAi {
    fn register_commands(&self, _: &mut dyn Host, event: &mut RegisterCommandsEvent<'_>) {
        Authoring::register(event);
        ReplaySession::register(event);
        Browser::register(event);
        Training::register(event);
    }

    fn perform_command(&self, host: &mut dyn Host, event: &mut PerformCommandEvent<'_>) -> Flow {
        let mut words = event.command.split_ascii_whitespace();
        if words.next() == Some("parkour")
            && let Some(group @ ("replay" | "runs" | "train" | "best" | "latest")) = words.next()
        {
            let args = words.collect::<Vec<_>>();
            let result = if group == "train" {
                if !event.player.local_owner
                    || event.player.permission < 4
                    || event.player.game_mode != 1
                {
                    Err("Training requires the local Creative owner with commands enabled.".into())
                } else {
                    self.replay
                        .lock()
                        .unwrap()
                        .level_for(host, event.player)
                        .and_then(|level| {
                            self.training
                                .lock()
                                .unwrap()
                                .command(host, event.player, level, &args)
                        })
                }
            } else {
                self.replay
                    .lock()
                    .unwrap()
                    .command(host, event.player, group, &args)
            };
            match result {
                Ok(message) => {
                    for line in message.lines() {
                        host.feedback(feedback(Ok(line.into())));
                    }
                }
                Err(error) => host.feedback(feedback(Err(error))),
            }
            return Flow::Cancel;
        }
        self.authoring.lock().unwrap().command(host, event)
    }

    fn world_lifecycle(&self, _: &mut dyn Host, event: &mut WorldLifecycleEvent<'_>) {
        self.authoring.lock().unwrap().lifecycle(event);
        self.replay.lock().unwrap().lifecycle(event);
    }

    fn server_tick(&self, host: &mut dyn Host, event: &mut ServerTickEvent<'_>) {
        self.authoring.lock().unwrap().finish_export(host, event);
        self.replay.lock().unwrap().server_tick(host, event);
        self.training.lock().unwrap().finish(host, event);
    }

    fn block_changed(&self, _: &dyn LevelHost, event: &mut BlockChangedEvent) {
        if event.dimension == horizon_world::level::Dimension::Overworld {
            let pos = event.pos;
            self.replay
                .lock()
                .unwrap()
                .block_changed([pos.x, pos.y, pos.z]);
        }
    }

    fn client_tick_post(&self, host: &mut dyn Host, _: &mut ClientTickPostEvent) {
        self.replay.lock().unwrap().client_tick(in_overworld(host));
    }

    fn world_submit(&self, host: &dyn Host, event: &mut WorldSubmitEvent<'_>) {
        if in_overworld(host) {
            let poses = self.replay.lock().unwrap().poses().collect::<Vec<_>>();
            let colors = [0x28ffff, 0xffaf54, 0xd79aff, 0x9cff6b, 0xff87b4, 0x83aaff];
            for (index, (frame, angles)) in poses.into_iter().enumerate() {
                self.ghost.draw(
                    host,
                    event.draw,
                    frame,
                    angles,
                    colors[index % colors.len()],
                );
            }
        }
    }

    fn world_primitives(&self, host: &dyn Host, event: &mut WorldPrimitivesEvent<'_>) {
        if in_overworld(host)
            && let Some((frame, _)) = self.replay.lock().unwrap().pose()
        {
            let [x, y, z] = frame.position;
            event
                .primitives
                .text([x, y + 2.05, z], "REPLAY GHOST", 0xff5bffff, 0.8)
                .background();
        }
    }

    fn hud(&self, host: &mut dyn Host, event: &mut HudEvent<'_>) {
        let Some(player) = host.player() else { return };
        let label = format!(
            "Parkour AI loaded | XYZ {:.2} / {:.2} / {:.2}",
            player.x, player.y, player.z
        );
        hud_line(host, event, &label, 0xffffff);
        if player.dimension == OVERWORLD {
            let replay = self.replay.lock().unwrap();
            for line in replay.hud().into_iter().flatten().chain(replay.live_hud()) {
                hud_line(host, event, &line, 0x8affff);
            }
        }
    }
}

fn hud_line(host: &mut dyn Host, event: &mut HudEvent<'_>, label: &str, color: u32) {
    let width = host.text_width(label) + 8.0;
    let height = 15.0;
    let (x, y) = event.corners.place(Corner::TopLeft, width, height);
    host.fill(event.batch, [x, y, width, height], 0xb0000000);
    host.text(event.batch, label, [x + 4.0, y + 4.0], color, true);
}
