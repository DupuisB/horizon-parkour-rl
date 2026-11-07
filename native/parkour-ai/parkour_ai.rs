use crate::commands::Authoring;
use horizon_client::mod_api::{
    Corner, Flow, Hooks, Host, HudEvent, PerformCommandEvent, RegisterCommandsEvent,
    ServerTickEvent, WorldLifecycleEvent,
};
use std::sync::Mutex;

pub fn hooks() -> Box<dyn Hooks> {
    Box::new(ParkourAi(Mutex::default()))
}

struct ParkourAi(Mutex<Authoring>);

impl Hooks for ParkourAi {
    fn register_commands(&self, _: &mut dyn Host, event: &mut RegisterCommandsEvent<'_>) {
        Authoring::register(event);
    }

    fn perform_command(&self, host: &mut dyn Host, event: &mut PerformCommandEvent<'_>) -> Flow {
        self.0.lock().unwrap().command(host, event)
    }

    fn world_lifecycle(&self, _: &mut dyn Host, event: &mut WorldLifecycleEvent<'_>) {
        self.0.lock().unwrap().lifecycle(event);
    }

    fn server_tick(&self, host: &mut dyn Host, event: &mut ServerTickEvent<'_>) {
        self.0.lock().unwrap().finish_export(host, event);
    }

    fn hud(&self, host: &mut dyn Host, event: &mut HudEvent<'_>) {
        let Some(player) = host.player() else {
            return;
        };
        let label = format!(
            "Parkour AI loaded | XYZ {:.2} / {:.2} / {:.2}",
            player.x, player.y, player.z
        );
        let width = host.text_width(&label) + 8.0;
        let height = 15.0;
        let (x, y) = event.corners.place(Corner::TopLeft, width, height);
        host.fill(event.batch, [x, y, width, height], 0xb0000000);
        host.text(event.batch, &label, [x + 4.0, y + 4.0], 0xffffff, true);
    }
}
