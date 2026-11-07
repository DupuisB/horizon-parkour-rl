use crate::replay::Frame;
use horizon_client::mod_api::{Host, ModelPart, NativeWorldDraw};
use std::sync::{Mutex, OnceLock};

const MODEL: &str = "minecraft:player#main";
const SKIN: &str = "entity/player/wide/steve";

#[derive(Default)]
pub struct Ghost {
    model: OnceLock<Mutex<Option<ModelPart>>>,
    missing_skin: OnceLock<()>,
}

impl Ghost {
    pub fn draw(
        &self,
        host: &dyn Host,
        draw: &mut NativeWorldDraw,
        frame: Frame,
        [yaw, pitch]: [f32; 2],
        color: u32,
    ) {
        let mut model = self
            .model
            .get_or_init(|| {
                let model = host.bake_layer(MODEL);
                if model.is_none() {
                    log::warn!("Parkour AI ghost could not bake {MODEL}");
                }
                Mutex::new(model)
            })
            .lock()
            .unwrap();
        let Some(model) = model.as_mut() else { return };
        if let Some(head) = model.get_child_mut("head") {
            head.x_rot = pitch.to_radians();
        }
        draw.push();
        if draw.translate_world(frame.position) {
            // LivingEntityRenderer's standing transform, also used by the M7 viewer.
            draw.rotate_about([0.0, 1.0, 0.0], 180.0 - yaw, [0.0; 3]);
            draw.scale([-1.0, -1.0, 1.0]);
            draw.translate([0.0, -1.501, 0.0]);
            if !host.draw_model_part(draw, model, SKIN, color) {
                self.missing_skin
                    .get_or_init(|| log::warn!("Parkour AI ghost could not find {SKIN}"));
            }
        }
        draw.pop();
    }
}
