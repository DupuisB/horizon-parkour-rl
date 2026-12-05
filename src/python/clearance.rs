use horizon_client_lib::pose::Pose;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::{collections::HashSet, ops::Range};

const BANDS: usize = 3;
const LOCAL_PROBES: usize = 9;
const PATH_DEPTHS: usize = 2;
const PATH_PROBES: usize = 3;
pub(super) const WIDTH: usize = BANDS * (LOCAL_PROBES + PATH_DEPTHS * PATH_PROBES);
const PROFILE_DEPTHS: [f64; 6] = [0.0, 0.45, 0.9, 1.35, 1.8, 2.7];
const PROFILE_LANES: [f64; 3] = [0.0, 0.65, -0.65];
const PROFILE_STRIDE: usize = 8;
const PROFILE_LENGTH: usize = PROFILE_DEPTHS.len() * PROFILE_STRIDE;
const REAR_DEPTHS: [f64; 5] = [0.45, 0.9, 1.35, 1.8, 2.7];
const REAR_LENGTH: usize = REAR_DEPTHS.len() * 6;
const LANDING_DEPTHS: [f64; 4] = [2.1, 2.9, 3.7, 4.5];
pub(super) const RUNWAY_WIDTH: usize = PROFILE_LENGTH + 4 + REAR_LENGTH + LANDING_DEPTHS.len() * 3;
const FLANK_DEPTHS: [f64; 6] = [0., 0.6, 1.2, 1.8, 2.4, 3.0];
const FLANK_LANES: [f64; 4] = [1.2, -1.2, 1.8, -1.8];
const FLANK_STRIDE: usize = 3 * FLANK_LANES.len();
pub(super) const FLANK_WIDTH: usize = FLANK_DEPTHS.len() * FLANK_STRIDE;
const HEADROOM: f64 = 1.25;
const WALL_REACH: f64 = 0.95;
const FLOOR_DEPTH: f64 = 0.025;

const YAW_BYTES: usize = size_of::<f32>();
const POSITION_BYTES: usize = size_of::<[f64; 3]>();
const CONTACT_EPSILON: f64 = 1.0e-7;

#[pyclass(module = "horizon_parkour._native")]
pub(super) struct ClearanceGeometry {
    blocks: HashSet<(i32, i32, i32)>,
    half_width: f64,
    band_heights: [f64; BANDS + 1],
}

#[pymethods]
impl ClearanceGeometry {
    #[new]
    fn new(blocks: Vec<(i32, i32, i32)>) -> Self {
        let standing = Pose::Standing.dimensions(1.0);
        let crouching = Pose::Crouching.dimensions(1.0);
        Self {
            blocks: blocks.into_iter().collect(),
            half_width: f64::from(standing.width / 2.0),
            band_heights: [
                0.0,
                f64::from(crouching.height),
                f64::from(standing.height),
                f64::from(standing.height) + 1.25,
            ],
        }
    }

    /// Pack unsigned occupancy bits from float64 position/target and float32 yaw buffers.
    fn encode<'py>(
        &self,
        py: Python<'py>,
        positions: &[u8],
        yaws: &[u8],
        targets: &[u8],
    ) -> PyResult<Bound<'py, PyBytes>> {
        encode_rows::<WIDTH>(py, positions, yaws, targets, |feet, yaw, target, row| {
            *row = self.probe(feet, yaw, target);
        })
    }

    /// Pack little-endian float32 runway and obstacle clearance features.
    fn encode_runway<'py>(
        &self,
        py: Python<'py>,
        positions: &[u8],
        yaws: &[u8],
        targets: &[u8],
    ) -> PyResult<Bound<'py, PyBytes>> {
        const BYTES: usize = RUNWAY_WIDTH * size_of::<f32>();
        encode_rows::<BYTES>(py, positions, yaws, targets, |feet, yaw, target, row| {
            encode_floats(row, &self.runway(feet, yaw, target));
        })
    }

    /// Pack support, standing clearance and headroom on the distant target-relative flanks.
    fn encode_flanks<'py>(
        &self,
        py: Python<'py>,
        positions: &[u8],
        yaws: &[u8],
        targets: &[u8],
    ) -> PyResult<Bound<'py, PyBytes>> {
        const BYTES: usize = FLANK_WIDTH * size_of::<f32>();
        encode_rows::<BYTES>(py, positions, yaws, targets, |feet, yaw, target, row| {
            encode_floats(row, &self.flanks(feet, yaw, target));
        })
    }
}

fn encode_floats(row: &mut [u8], values: &[f32]) {
    for (value, bytes) in values
        .iter()
        .zip(row.as_chunks_mut::<{ size_of::<f32>() }>().0)
    {
        *bytes = value.to_le_bytes();
    }
}

pub(super) fn encode_rows<'py, const STRIDE: usize>(
    py: Python<'py>,
    positions: &[u8],
    yaws: &[u8],
    targets: &[u8],
    mut write: impl FnMut([f64; 3], f32, [f64; 3], &mut [u8; STRIDE]),
) -> PyResult<Bound<'py, PyBytes>> {
    let (yaws, yaw_tail) = yaws.as_chunks::<YAW_BYTES>();
    let (positions, position_tail) = positions.as_chunks::<POSITION_BYTES>();
    let (targets, target_tail) = targets.as_chunks::<POSITION_BYTES>();
    if !yaw_tail.is_empty()
        || !position_tail.is_empty()
        || !target_tail.is_empty()
        || positions.len() != yaws.len()
        || targets.len() != yaws.len()
    {
        return Err(PyValueError::new_err(
            "invalid clearance probe buffer lengths",
        ));
    }
    PyBytes::new_with(py, yaws.len() * STRIDE, |output| {
        for (((feet, &yaw), target), row) in positions
            .iter()
            .zip(yaws)
            .zip(targets)
            .zip(output.as_chunks_mut::<STRIDE>().0)
        {
            write(
                position(feet),
                f32::from_le_bytes(yaw),
                position(target),
                row,
            );
        }
        Ok(())
    })
}

fn position(bytes: &[u8; POSITION_BYTES]) -> [f64; 3] {
    let coordinates = bytes.as_chunks::<{ size_of::<f64>() }>().0;
    std::array::from_fn(|axis| f64::from_le_bytes(coordinates[axis]))
}

fn overlapping_cells(low: f64, high: f64) -> Range<i32> {
    // A face exactly touching the player's box is unobstructed.
    (low + CONTACT_EPSILON).floor() as i32..(high - CONTACT_EPSILON).ceil() as i32
}

fn offset(point: [f64; 2], direction: [f64; 2], depth: f64) -> [f64; 2] {
    [
        point[0] + direction[0] * depth,
        point[1] + direction[1] * depth,
    ]
}

pub(super) fn axes(feet: [f64; 3], yaw: f32, target: [f64; 3]) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let (sin, cos) = f64::from(yaw).to_radians().sin_cos();
    let heading = [-sin, cos];
    let dx = target[0] - feet[0];
    let dz = target[2] - feet[2];
    let distance = dx.hypot(dz);
    let forward = if distance.is_finite() && distance > CONTACT_EPSILON {
        [dx / distance, dz / distance]
    } else {
        heading
    };
    (heading, forward, [forward[1], -forward[0]])
}

fn ray_interval(origin: f64, direction: f64, low: f64, high: f64) -> (f64, f64) {
    if direction.abs() < CONTACT_EPSILON {
        return if origin > low + CONTACT_EPSILON && origin < high - CONTACT_EPSILON {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            (f64::INFINITY, f64::NEG_INFINITY)
        };
    }
    let a = (low - origin) / direction;
    let b = (high - origin) / direction;
    (a.min(b), a.max(b))
}

impl ClearanceGeometry {
    fn supported(&self, [x, z]: [f64; 2], floor: i32) -> bool {
        overlapping_cells(x - self.half_width, x + self.half_width).any(|x| {
            overlapping_cells(z - self.half_width, z + self.half_width)
                .any(|z| self.blocks.contains(&(x, floor, z)))
        })
    }

    fn center_supported(&self, [x, z]: [f64; 2], floor: i32) -> f32 {
        let xs = overlapping_cells(x - CONTACT_EPSILON * 2., x + CONTACT_EPSILON * 2.);
        let zs = overlapping_cells(z - CONTACT_EPSILON * 2., z + CONTACT_EPSILON * 2.);
        f32::from(u8::from(xs.into_iter().any(|x| {
            zs.clone().any(|z| self.blocks.contains(&(x, floor, z)))
        })))
    }

    fn headroom(&self, [x, z]: [f64; 2], feet_y: f64) -> f32 {
        let head = feet_y + self.band_heights[2];
        let eye = feet_y + self.band_heights[1];
        let xs = overlapping_cells(x - self.half_width, x + self.half_width);
        let zs = overlapping_cells(z - self.half_width, z + self.half_width);
        for y in overlapping_cells(eye, head + HEADROOM) {
            if xs
                .clone()
                .any(|x| zs.clone().any(|z| self.blocks.contains(&(x, y, z))))
            {
                return ((f64::from(y) - head) / HEADROOM).max(0.0) as f32;
            }
        }
        1.0
    }

    fn wall_distance(&self, origin: [f64; 2], side: [f64; 2], feet_y: f64) -> f32 {
        let [x, z] = origin;
        let [end_x, end_z] = offset(origin, side, WALL_REACH);
        let width = self.half_width;
        let xs = overlapping_cells(x.min(end_x) - width, x.max(end_x) + width);
        let zs = overlapping_cells(z.min(end_z) - width, z.max(end_z) + width);
        let body = overlapping_cells(feet_y, feet_y + self.band_heights[2]);
        let mut nearest = WALL_REACH;
        for bx in xs {
            let x_low = f64::from(bx) - width;
            let x_high = f64::from(bx) + 1.0 + width;
            let (x_enter, x_exit) = ray_interval(x, side[0], x_low, x_high);
            for bz in zs.clone() {
                let z_low = f64::from(bz) - width;
                let z_high = f64::from(bz) + 1.0 + width;
                let (z_enter, z_exit) = ray_interval(z, side[1], z_low, z_high);
                let entry = x_enter.max(z_enter).max(0.0);
                if entry < nearest
                    && entry + CONTACT_EPSILON < x_exit.min(z_exit)
                    && body.clone().any(|y| self.blocks.contains(&(bx, y, bz)))
                {
                    nearest = entry;
                }
            }
        }
        (nearest / WALL_REACH) as f32
    }

    fn floor_span(&self, origin: [f64; 2], direction: [f64; 2], floor: i32) -> f32 {
        const STEPS: usize = 12;
        const LIMIT: f64 = 2.7;
        let mut low = 0.0;
        for step in 1..=STEPS {
            let mut high = LIMIT * step as f64 / STEPS as f64;
            if !self.supported(offset(origin, direction, high), floor) {
                for _ in 0..4 {
                    let midpoint = (low + high) * 0.5;
                    if self.supported(offset(origin, direction, midpoint), floor) {
                        low = midpoint;
                    } else {
                        high = midpoint;
                    }
                }
                return (low / LIMIT) as f32;
            }
            low = high;
        }
        1.0
    }

    fn runway(&self, feet: [f64; 3], yaw: f32, target: [f64; 3]) -> [f32; RUNWAY_WIDTH] {
        let mut row = [0.0; RUNWAY_WIDTH];
        if !feet.into_iter().all(f64::is_finite) || !yaw.is_finite() {
            return row;
        }
        let [x, y, z] = feet;
        let (heading, forward, left) = axes(feet, yaw, target);
        let right = [-left[0], -left[1]];
        let surface = y.round();
        let floor = surface as i32 - 1;
        let at_floor_height = (y - surface).abs() <= FLOOR_DEPTH;
        let (profile, remaining) = row.split_at_mut(PROFILE_LENGTH);
        let (spans, remaining) = remaining.split_at_mut(4);
        let (rear, landing) = remaining.split_at_mut(REAR_LENGTH);
        for (depth, profile) in PROFILE_DEPTHS
            .into_iter()
            .zip(profile.as_chunks_mut::<PROFILE_STRIDE>().0)
        {
            let center = offset([x, z], forward, depth);
            for (lane, side) in PROFILE_LANES.into_iter().enumerate() {
                let point = offset(center, left, side);
                profile[lane] =
                    f32::from(u8::from(at_floor_height && self.supported(point, floor)));
                profile[lane + 3] = self.headroom(point, y);
            }
            profile[6] = self.wall_distance(center, left, y);
            profile[7] = self.wall_distance(center, right, y);
        }
        if profile[0] == 1.0 {
            for (span, direction) in spans.iter_mut().zip([heading, forward, left, right]) {
                *span = self.floor_span([x, z], direction, floor);
            }
        }
        for (depth, profile) in REAR_DEPTHS.into_iter().zip(rear.as_chunks_mut::<6>().0) {
            let center = offset([x, z], forward, -depth);
            for (lane, side) in PROFILE_LANES.into_iter().enumerate() {
                let point = offset(center, left, side);
                if at_floor_height {
                    profile[lane] = self.center_supported(point, floor);
                }
                profile[lane + 3] = self.headroom(point, y);
            }
        }
        if target[1].is_finite() {
            let landing_floor = target[1].round() as i32 - 1;
            for (depth, profile) in LANDING_DEPTHS
                .into_iter()
                .zip(landing.as_chunks_mut::<3>().0)
            {
                let center = offset([x, z], forward, depth);
                for (lane, side) in PROFILE_LANES.into_iter().enumerate() {
                    profile[lane] =
                        self.center_supported(offset(center, left, side), landing_floor);
                }
            }
        }
        row
    }

    fn flanks(&self, feet: [f64; 3], yaw: f32, target: [f64; 3]) -> [f32; FLANK_WIDTH] {
        let mut row = [0.; FLANK_WIDTH];
        if !feet.into_iter().all(f64::is_finite) || !yaw.is_finite() {
            return row;
        }
        let [x, y, z] = feet;
        let (_, forward, left) = axes(feet, yaw, target);
        let surface = y.round();
        let floor = surface as i32 - 1;
        let at_floor_height = (y - surface).abs() <= FLOOR_DEPTH;
        let bands = self.bands(y);
        for (depth, profile) in FLANK_DEPTHS
            .into_iter()
            .zip(row.as_chunks_mut::<FLANK_STRIDE>().0)
        {
            let center = offset([x, z], forward, depth);
            for (lane, side) in FLANK_LANES.into_iter().enumerate() {
                let [px, pz] = offset(center, left, side);
                if at_floor_height {
                    profile[lane] = self.center_supported([px, pz], floor);
                }
                let [body, head, _] = self.occupancy(px, pz, &bands);
                profile[FLANK_LANES.len() + lane] = f32::from(1 - (body | head));
                profile[2 * FLANK_LANES.len() + lane] = self.headroom([px, pz], y);
            }
        }
        row
    }

    fn bands(&self, feet_y: f64) -> [Range<i32>; BANDS] {
        std::array::from_fn(|band| {
            overlapping_cells(
                feet_y + self.band_heights[band],
                feet_y + self.band_heights[band + 1],
            )
        })
    }

    fn occupancy(&self, x: f64, z: f64, bands: &[Range<i32>; BANDS]) -> [u8; BANDS] {
        let xs = overlapping_cells(x - self.half_width, x + self.half_width);
        let zs = overlapping_cells(z - self.half_width, z + self.half_width);
        std::array::from_fn(|band| {
            u8::from(xs.clone().any(|x| {
                zs.clone().any(|z| {
                    bands[band]
                        .clone()
                        .any(|y| self.blocks.contains(&(x, y, z)))
                })
            }))
        })
    }

    fn probe(&self, feet: [f64; 3], yaw: f32, target: [f64; 3]) -> [u8; WIDTH] {
        let mut row = [0; WIDTH];
        if !feet.into_iter().all(f64::is_finite) || !yaw.is_finite() {
            return row;
        }
        let [x, y, z] = feet;
        let bands = self.bands(y);
        let (sin, cos) = f64::from(yaw).to_radians().sin_cos();
        let directions = [(-sin, cos), (cos, sin), (sin, -cos), (-cos, -sin)];
        let local_probes =
            std::iter::once((x, z)).chain([0.45, 0.90].into_iter().flat_map(|distance| {
                directions
                    .into_iter()
                    .map(move |(dx, dz)| (x + dx * distance, z + dz * distance))
            }));
        for (probe, (px, pz)) in local_probes.enumerate() {
            for (band, value) in self.occupancy(px, pz, &bands).into_iter().enumerate() {
                row[band * LOCAL_PROBES + probe] = value;
            }
        }

        let [tx, ty, tz] = target;
        let (dx, dy, dz) = (tx - x, ty - y, tz - z);
        let distance = dx.hypot(dz);
        if distance <= CONTACT_EPSILON || !distance.is_finite() || !dy.is_finite() {
            return row;
        }
        let left = (dz / distance, -dx / distance);
        for depth in 0..PATH_DEPTHS {
            let fraction = (depth + 1) as f64 / (PATH_DEPTHS + 1) as f64;
            let t = fraction * distance.min(6.0) / distance;
            let bands = self.bands(y + t * dy);
            for (probe, side) in [0.0, 0.65, -0.65].into_iter().enumerate() {
                let px = x + t * dx + left.0 * side;
                let pz = z + t * dz + left.1 * side;
                for (band, value) in self.occupancy(px, pz, &bands).into_iter().enumerate() {
                    row[BANDS * LOCAL_PROBES + (depth * BANDS + band) * PATH_PROBES + probe] =
                        value;
                }
            }
        }
        row
    }
}
