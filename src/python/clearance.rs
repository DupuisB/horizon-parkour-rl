use horizon_client_lib::pose::Pose;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use std::{collections::HashSet, ops::Range};

const BANDS: usize = 3;
const LOCAL_PROBES: usize = 9;
const PATH_DEPTHS: usize = 2;
const PATH_PROBES: usize = 3;
pub(super) const WIDTH: usize = BANDS * (LOCAL_PROBES + PATH_DEPTHS * PATH_PROBES);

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
        PyBytes::new_with(py, yaws.len() * WIDTH, |output| {
            for (((feet, &yaw), target), row) in positions
                .iter()
                .zip(yaws)
                .zip(targets)
                .zip(output.as_chunks_mut::<WIDTH>().0)
            {
                *row = self.probe(position(feet), f32::from_le_bytes(yaw), position(target));
            }
            Ok(())
        })
    }
}

fn position(bytes: &[u8; POSITION_BYTES]) -> [f64; 3] {
    let coordinates = bytes.as_chunks::<{ size_of::<f64>() }>().0;
    std::array::from_fn(|axis| f64::from_le_bytes(coordinates[axis]))
}

fn overlapping_cells(low: f64, high: f64) -> Range<i32> {
    // A face exactly touching the player's box is unobstructed.
    (low + CONTACT_EPSILON).floor() as i32..(high - CONTACT_EPSILON).ceil() as i32
}

impl ClearanceGeometry {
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
