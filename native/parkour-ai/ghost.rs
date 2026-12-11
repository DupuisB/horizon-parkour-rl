use crate::replay::Frame;
use horizon_client::mod_api::{Host, NativeWorldDraw};
use std::sync::Mutex;

#[derive(Default)]
pub struct Ghost {
    actors: Mutex<Vec<GhostActor>>,
}

struct GhostActor {
    pos: [f64; 3],
    prev_pos: [f64; 3],
    yaw: f32,
    prev_yaw: f32,
    body_yaw: f32,
    prev_body_yaw: f32,
    pitch: f32,
    prev_pitch: f32,
    limb_position: f32,
    limb_speed: f32,
    prev_limb_speed: f32,
    age: u32,
    crouching: bool,
    last_tick: u32,
    last_pos: [f64; 3],
    playing: bool,
}

impl Ghost {
    /// Advance per-ghost animation state at 20 Hz from the current replay poses.
    pub fn sync(&self, _host: &dyn Host, poses: &[(Frame, [f32; 2], bool)]) {
        let mut actors = self.actors.lock().unwrap();
        sync_actors(&mut actors, poses, true);
    }

    /// Render every active ghost using Horizon's real humanoid/avatar renderer.
    pub fn draw_all(
        &self,
        host: &dyn Host,
        draw: &mut NativeWorldDraw,
        poses: &[(Frame, [f32; 2], bool)],
        colors: &[u32],
    ) {
        let mut actors = self.actors.lock().unwrap();
        // Catch up immediately if a user clicked Step/Reset/Load between client ticks.
        sync_actors(&mut actors, poses, false);
        for (index, actor) in actors.iter().enumerate() {
            let alpha = if actor.playing { draw.partial } else { 1.0 };
            host.draw_player_avatar(
                draw,
                actor.pos,
                actor.prev_pos,
                [actor.yaw, actor.prev_yaw],
                [actor.body_yaw, actor.prev_body_yaw],
                [actor.pitch, actor.prev_pitch],
                [actor.limb_position, actor.limb_speed, actor.prev_limb_speed],
                actor.age,
                actor.crouching,
                colors[index % colors.len()],
                alpha,
            );
        }
    }

    /// Interpolated world position of ghost `index`, if active.
    pub fn label_position(&self, index: usize, partial: f32) -> Option<[f64; 3]> {
        let actors = self.actors.lock().unwrap();
        let actor = actors.get(index)?;
        let alpha = if actor.playing {
            f64::from(partial)
        } else {
            1.0
        };
        let crouch_lift = if actor.crouching { 0.125 } else { 0.0 };
        let p = actor.prev_pos;
        let c = actor.pos;
        Some([
            p[0] + (c[0] - p[0]) * alpha,
            p[1] + (c[1] - p[1]) * alpha + crouch_lift,
            p[2] + (c[2] - p[2]) * alpha,
        ])
    }
}

fn sync_actors(
    actors: &mut Vec<GhostActor>,
    poses: &[(Frame, [f32; 2], bool)],
    advance_tick: bool,
) {
    actors.truncate(poses.len());
    for (index, &(frame, [yaw, pitch], playing)) in poses.iter().enumerate() {
        let crouching = frame.crouch.unwrap_or(false);
        let at = avatar_pos(frame.position, crouching);
        if let Some(actor) = actors.get_mut(index) {
            let jumped = (frame.tick == 0 && actor.last_tick != 0)
                || frame.tick < actor.last_tick
                || dist_sq(actor.last_pos, frame.position) > 16.0;
            if jumped {
                *actor = GhostActor::new(frame, yaw, pitch, playing);
            } else if (advance_tick && playing) || actor.last_tick != frame.tick {
                actor.step(frame, at, yaw, pitch, crouching, playing);
            } else {
                actor.playing = playing;
            }
        } else {
            actors.push(GhostActor::new(frame, yaw, pitch, playing));
        }
    }
}

impl GhostActor {
    fn new(frame: Frame, yaw: f32, pitch: f32, playing: bool) -> Self {
        let crouching = frame.crouch.unwrap_or(false);
        let at = avatar_pos(frame.position, crouching);
        Self {
            pos: at,
            prev_pos: at,
            yaw,
            prev_yaw: yaw,
            body_yaw: yaw,
            prev_body_yaw: yaw,
            pitch,
            prev_pitch: pitch,
            limb_position: 0.0,
            limb_speed: 0.0,
            prev_limb_speed: 0.0,
            age: 0,
            crouching,
            last_tick: frame.tick,
            last_pos: frame.position,
            playing,
        }
    }

    fn step(
        &mut self,
        frame: Frame,
        at: [f64; 3],
        yaw: f32,
        pitch: f32,
        crouching: bool,
        playing: bool,
    ) {
        let prev_at = avatar_pos(self.last_pos, self.crouching);
        self.prev_pos = prev_at;
        self.pos = at;
        self.prev_yaw = self.yaw;
        self.prev_body_yaw = self.body_yaw;
        self.prev_pitch = self.pitch;
        self.yaw = yaw;
        self.pitch = pitch;

        // Match Horizon's LivingEntity.tickHeadTurn / perspective.rs body yaw lag.
        let (dx, dz) = (at[0] - prev_at[0], at[2] - prev_at[2]);
        let mut target = self.body_yaw;
        if dx * dx + dz * dz > 0.002_500_000_2 {
            let walk = (dz.atan2(dx) as f32).to_degrees() - 90.0;
            let facing = wrap(yaw - walk).abs();
            target = if 95.0 < facing && facing < 265.0 {
                walk - 180.0
            } else {
                walk
            };
        }
        self.body_yaw += wrap(target - self.body_yaw) * 0.3;
        let diff = wrap(yaw - self.body_yaw);
        if diff.abs() > 50.0 {
            self.body_yaw += diff - diff.signum() * 50.0;
        }

        // Match WalkAnimationState.update(min(distance * 4, 1), 0.4).
        let walked = (dx * dx + dz * dz).sqrt() as f32;
        self.prev_limb_speed = self.limb_speed;
        self.limb_speed += ((walked * 4.0).min(1.0) - self.limb_speed) * 0.4;
        self.limb_position += self.limb_speed;
        self.age = self.age.wrapping_add(1);
        self.crouching = crouching;

        self.last_tick = frame.tick;
        self.last_pos = frame.position;
        self.playing = playing;
    }
}

fn avatar_pos(position: [f64; 3], crouching: bool) -> [f64; 3] {
    [
        position[0],
        position[1] - if crouching { 0.125 } else { 0.0 },
        position[2],
    ]
}

fn dist_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    dx * dx + dy * dy + dz * dz
}

fn wrap(degrees: f32) -> f32 {
    let mut d = degrees % 360.0;
    if d >= 180.0 {
        d -= 360.0;
    }
    if d < -180.0 {
        d += 360.0;
    }
    d
}

#[cfg(test)]
mod parkour_ghost_tests {
    use super::*;
    use crate::replay::Status;

    fn frame(tick: u32, z: f64) -> Frame {
        Frame {
            tick,
            position: [0.5, 64.0, z],
            velocity: None,
            grounded: Some(true),
            jumped: Some(false),
            status: Status::Running,
            action: None,
            crouch: Some(false),
            heading: None,
            yaw: Some(0.0),
        }
    }

    #[test]
    fn paused_stepping_matches_continuous_20hz_limb_animation() {
        let mut live = Vec::new();
        let mut stepped = Vec::new();
        let poses: Vec<_> = (0..12)
            .map(|t| (frame(t, f64::from(t) * 0.28), [0.0_f32, 0.0]))
            .collect();

        for &(f, angles) in &poses {
            sync_actors(&mut live, &[(f, angles, true)], true);

            // Simulate /parkour replay step followed by several idle 20 Hz client ticks
            // (e.g. camera moves and screenshot capture while paused).
            sync_actors(&mut stepped, &[(f, angles, false)], false);
            for _ in 0..5 {
                sync_actors(&mut stepped, &[(f, angles, false)], true);
            }
            sync_actors(&mut stepped, &[(f, angles, false)], false);

            let (a, b) = (&live[0], &stepped[0]);
            assert_eq!(a.limb_position, b.limb_position);
            assert_eq!(a.limb_speed, b.limb_speed);
            assert_eq!(a.prev_limb_speed, b.prev_limb_speed);
            assert_eq!(a.body_yaw, b.body_yaw);
            assert_eq!(a.age, b.age);
        }
        assert!(stepped[0].limb_speed > 0.9);
        assert!(stepped[0].limb_position > 5.0);
    }

    #[test]
    fn live_hold_at_terminal_tick_still_settles_limb_speed() {
        let mut actors = Vec::new();
        for t in 0..6 {
            sync_actors(
                &mut actors,
                &[(frame(t, f64::from(t) * 0.28), [0.0, 0.0], true)],
                true,
            );
        }
        let peak = actors[0].limb_speed;
        assert!(peak > 0.8);
        let terminal = (frame(5, 5.0 * 0.28), [0.0, 0.0], true);
        for _ in 0..4 {
            sync_actors(&mut actors, &[terminal], true);
        }
        assert!(actors[0].limb_speed < peak * 0.25);
    }
}
