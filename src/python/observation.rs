use crate::{course::Course, environment::Observation};
use horizon_client_lib::{pose::Pose, sprint::Keys};

const XZ_RADIUS: i32 = 4;
const XZ_SIDE: usize = (2 * XZ_RADIUS + 1) as usize;
pub(super) const STATE_WIDTH: usize = 18;
const Y_MIN: i32 = -3;
const Y_LAYERS: usize = 7;
pub(super) const WIDTH: usize = STATE_WIDTH + Y_LAYERS * XZ_SIDE * XZ_SIDE;

fn normalized(value: f64) -> f32 {
    if value.is_finite() {
        value.clamp(-1.0, 1.0) as f32
    } else {
        0.0
    }
}

pub(super) fn encode(
    observation: Observation,
    course: &Course,
    max_ticks: u32,
    keys: Keys,
    (ready, delay, pose): (bool, i32, Pose),
    output: &mut Vec<u8>,
) {
    let mut row = [0.0_f32; WIDTH];
    let (sin, cos) = f64::from(observation.yaw).to_radians().sin_cos();
    let [vx, vy, vz] = observation.velocity;
    row[..15].copy_from_slice(&[
        normalized(vx * cos + vz * sin),
        normalized(vy),
        normalized(-vx * sin + vz * cos),
        f32::from(observation.grounded),
        f32::from(observation.sprinting),
        normalized(sin),
        normalized(cos),
        f32::from(pose == Pose::Crouching),
        f32::from(ready),
        f32::from(observation.supporting_block.is_some()),
        delay.clamp(0, 10) as f32 / 10.0,
        f32::from(keys.jump),
        f32::from(keys.sprint),
        f32::from(keys.shift),
        (1.0 - observation.tick as f32 / max_ticks as f32).clamp(0.0, 1.0),
    ]);
    let position = observation.position;
    if position.iter().all(|value| value.is_finite()) {
        let base = position.map(f64::floor);
        for axis in 0..3 {
            row[15 + axis] = normalized(position[axis] - base[axis]);
        }
        occupancy(course, base, &mut row[STATE_WIDTH..]);
    }
    output.extend(row.into_iter().flat_map(f32::to_le_bytes));
}

fn occupancy(course: &Course, base: [f64; 3], cells: &mut [f32]) {
    let layers = cells.len() / (XZ_SIDE * XZ_SIDE);
    let [x, y, z] = base.map(|value| value as i64);
    let x_start = x.saturating_sub(i64::from(XZ_RADIUS));
    let x_end = x.saturating_add(i64::from(XZ_RADIUS));
    // Course::from_json sorts blocks by X, Y, Z.
    let start = course
        .blocks
        .partition_point(|block| i64::from(block.position.x) < x_start);
    for block in &course.blocks[start..] {
        let pos = block.position;
        if i64::from(pos.x) > x_end {
            break;
        }
        let dy = i64::from(pos.y).saturating_sub(y);
        let dz = i64::from(pos.z).saturating_sub(z);
        if (i64::from(Y_MIN)..i64::from(Y_MIN) + layers as i64).contains(&dy)
            && (-i64::from(XZ_RADIUS)..=i64::from(XZ_RADIUS)).contains(&dz)
        {
            let ix = (i64::from(pos.x) - x_start) as usize;
            let iy = (dy - i64::from(Y_MIN)) as usize;
            let iz = (dz + i64::from(XZ_RADIUS)) as usize;
            cells[(iy * XZ_SIDE + iz) * XZ_SIDE + ix] = 1.0;
        }
    }
}
