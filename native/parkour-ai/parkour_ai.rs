use horizon_client::mod_api::{Corner, Hooks, Host, HudEvent};

pub fn hooks() -> Box<dyn Hooks> {
    Box::new(ParkourAi)
}

struct ParkourAi;

impl Hooks for ParkourAi {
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
