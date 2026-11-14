use crate::{course::Course, environment::Observation};
use horizon_client_lib::{pose::Pose, sprint::Keys};

const XZ_RADIUS: i32 = 4;
const XZ_SIDE: usize = (2 * XZ_RADIUS + 1) as usize;
const Y_MIN: i32 = -3;
const Y_LAYERS: usize = 5;
const SCALARS: usize = 16;
pub(super) const WIDTH: usize = SCALARS + Y_LAYERS * XZ_SIDE * XZ_SIDE;
pub(super) const HELD_STATE_WIDTH: usize = 18;
const HELD_Y_MIN: i32 = -3;
const HELD_Y_LAYERS: usize = 7;
pub(super) const HELD_WIDTH: usize = HELD_STATE_WIDTH + HELD_Y_LAYERS * XZ_SIDE * XZ_SIDE;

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
    output: &mut Vec<u8>,
) {
    let mut row = [0.0_f32; WIDTH];
    row[..3].copy_from_slice(&observation.velocity.map(normalized));
    row[3] = f32::from(observation.grounded);
    row[4] = f32::from(observation.sprinting);
    let (sin, cos) = f64::from(observation.yaw).to_radians().sin_cos();
    row[5] = normalized(sin);
    row[6] = normalized(cos);
    row[7..10].copy_from_slice(
        &observation
            .goal_offset
            .map(|offset| normalized(offset / 16.0)),
    );
    row[10] = normalized(f64::from(course.goal.max.x - course.goal.min.x + 1) / 8.0);
    row[11] = normalized(f64::from(course.goal.max.z - course.goal.min.z + 1) / 8.0);
    row[15] = 1.0 - observation.tick as f32 / max_ticks as f32;

    let position = observation.position;
    if position.iter().all(|value| value.is_finite()) {
        let base = position.map(f64::floor);
        for axis in 0..3 {
            row[12 + axis] = normalized(position[axis] - base[axis]);
        }
        occupancy(course, base, Y_MIN, &mut row[SCALARS..]);
    }
    output.extend(row.into_iter().flat_map(f32::to_le_bytes));
}

pub(super) fn encode_held(
    observation: Observation,
    course: &Course,
    max_ticks: u32,
    keys: Keys,
    ready: bool,
    pose: Pose,
    output: &mut Vec<u8>,
) {
    let mut row = [0.0_f32; HELD_WIDTH];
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
        f32::from(keys.forward) - f32::from(keys.backward),
        f32::from(keys.left) - f32::from(keys.right),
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
        occupancy(course, base, HELD_Y_MIN, &mut row[HELD_STATE_WIDTH..]);
    }
    output.extend(row.into_iter().flat_map(f32::to_le_bytes));
}

fn occupancy(course: &Course, base: [f64; 3], y_min: i32, cells: &mut [f32]) {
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
        if (i64::from(y_min)..i64::from(y_min) + layers as i64).contains(&dy)
            && (-i64::from(XZ_RADIUS)..=i64::from(XZ_RADIUS)).contains(&dz)
        {
            let ix = (i64::from(pos.x) - x_start) as usize;
            let iy = (dy - i64::from(y_min)) as usize;
            let iz = (dz + i64::from(XZ_RADIUS)) as usize;
            cells[(iy * XZ_SIDE + iz) * XZ_SIDE + ix] = 1.0;
        }
    }
}
