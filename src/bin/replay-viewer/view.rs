use crate::replay::Replay;
use glam::DVec3;
use horizon_parkour_rl::course::Course;
use winit::keyboard::KeyCode;

#[derive(Clone, Copy)]
pub enum CameraMode {
    Follow,
    Fixed,
}

impl CameraMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Follow => "Follow",
            Self::Fixed => "Fixed",
        }
    }
}

pub struct View {
    pub mode: CameraMode,
    pub overlay: bool,
    course_min: DVec3,
    course_max: DVec3,
    fixed_min: DVec3,
    fixed_max: DVec3,
    azimuth: f64,
    elevation: f64,
    zoom: f64,
}

pub struct Camera {
    pub position: DVec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
}

impl View {
    pub fn new(course: &Course, replay: Option<&Replay>) -> Self {
        let spawn = DVec3::from_array(course.spawn.position);
        let (mut course_min, mut course_max) = (spawn, spawn);
        for block in &course.blocks {
            let p = block.position;
            let corner = DVec3::new(p.x.into(), p.y.into(), p.z.into());
            course_min = course_min.min(corner);
            course_max = course_max.max(corner + DVec3::ONE);
        }
        let (mut fixed_min, mut fixed_max) = (course_min, course_max);
        if let Some(replay) = replay {
            for frame in replay.frames() {
                let feet = DVec3::from_array(frame.position);
                fixed_min = fixed_min.min(feet);
                fixed_max = fixed_max.max(feet + DVec3::Y * 1.8);
            }
        }
        Self {
            mode: CameraMode::Follow,
            overlay: true,
            course_min,
            course_max,
            fixed_min,
            fixed_max,
            azimuth: 0.84_f64.atan2(0.42),
            elevation: 0.53_f64.atan2(0.84_f64.hypot(0.42)),
            zoom: 1.2,
        }
    }

    pub fn camera(&self, feet: DVec3) -> Camera {
        let (focus, extent) = match self.mode {
            CameraMode::Follow => {
                let mut focus = (self.course_min + self.course_max) * 0.5 + DVec3::Y * 0.55;
                // Match M7a: keep the course centered and pan down during a fall.
                focus.y = focus.y.min(feet.y + 1.8);
                (focus, self.course_max - self.course_min)
            }
            CameraMode::Fixed => (
                (self.fixed_min + self.fixed_max) * 0.5,
                self.fixed_max - self.fixed_min,
            ),
        };
        let distance = extent.length().max(6.0);
        let (sin_az, cos_az) = self.azimuth.sin_cos();
        let (sin_el, cos_el) = self.elevation.sin_cos();
        let offset = DVec3::new(sin_az * cos_el, sin_el, cos_az * cos_el) * distance * self.zoom;
        Camera {
            position: focus + offset,
            yaw: offset.x.atan2(-offset.z).to_degrees() as f32,
            pitch: self.elevation.to_degrees() as f32,
            distance: distance as f32,
        }
    }

    pub fn key(&mut self, code: KeyCode) -> bool {
        match code {
            KeyCode::KeyC => {
                self.mode = match self.mode {
                    CameraMode::Follow => CameraMode::Fixed,
                    CameraMode::Fixed => CameraMode::Follow,
                };
            }
            KeyCode::KeyJ => self.azimuth -= 15_f64.to_radians(),
            KeyCode::KeyL => self.azimuth += 15_f64.to_radians(),
            KeyCode::KeyI => {
                self.elevation = (self.elevation + 10_f64.to_radians()).min(85_f64.to_radians());
            }
            KeyCode::KeyK => {
                self.elevation = (self.elevation - 10_f64.to_radians()).max(5_f64.to_radians());
            }
            KeyCode::KeyU => self.zoom = (self.zoom / 1.15).max(0.35),
            KeyCode::KeyO => self.zoom = (self.zoom * 1.15).min(3.0),
            KeyCode::KeyV => self.overlay = !self.overlay,
            _ => return false,
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::example;
    use std::path::Path;

    #[test]
    fn fixed_camera_is_tick_independent_and_view_controls_preserve_samples() {
        let (course, mut replay) = example(Path::new(env!("CARGO_MANIFEST_DIR")), "m6b3").unwrap();
        let mut view = View::new(&course, Some(&replay));
        let start = replay.current();
        let start_feet = DVec3::from_array(start.position);
        let end_feet = DVec3::from_array(replay.last().position);
        assert!(view.camera(end_feet).position.y < view.camera(start_feet).position.y);

        assert!(view.key(KeyCode::KeyC));
        let fixed = view.camera(start_feet);
        replay.seek(replay.last_tick());
        let end = replay.current();
        assert_eq!(view.camera(end_feet).position, fixed.position);
        assert!(view.key(KeyCode::KeyJ));
        assert_ne!(view.camera(end_feet).yaw, fixed.yaw);
        assert!(view.key(KeyCode::KeyI));
        assert_ne!(view.camera(end_feet).pitch, fixed.pitch);
        let before_zoom = view.camera(end_feet).position;
        assert!(view.key(KeyCode::KeyU));
        assert_ne!(view.camera(end_feet).position, before_zoom);
        assert!(view.key(KeyCode::KeyV));
        assert!(!view.overlay);
        assert_eq!(replay.current(), end);
        replay.seek(0);
        assert_eq!(replay.current(), start);
    }
}
