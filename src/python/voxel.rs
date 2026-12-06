use std::collections::HashMap;

use pyo3::{prelude::*, types::PyBytes};

use super::clearance::{axes, encode_rows};

const HEIGHT: usize = 8;
const DEPTH: usize = 17;
const LATERAL: usize = 11;
const WIDTH: usize = HEIGHT * DEPTH * LATERAL;
const PLANE: usize = DEPTH * LATERAL;
pub(super) const SHAPE: (usize, usize, usize) = (HEIGHT, DEPTH, LATERAL);
const BOUNDARY_EPSILON: f64 = 1e-8;

#[pyclass(module = "horizon_parkour._native")]
pub(super) struct VoxelGeometry {
    columns: HashMap<(i32, i32), Vec<i32>>,
}

#[pymethods]
impl VoxelGeometry {
    #[new]
    fn new(blocks: Vec<(i32, i32, i32)>) -> Self {
        let mut columns = HashMap::<_, Vec<_>>::new();
        for (x, y, z) in blocks {
            columns.entry((x, z)).or_default().push(y);
        }
        for heights in columns.values_mut() {
            heights.sort_unstable();
            heights.dedup();
        }
        Self { columns }
    }

    /// Pack binary occupancy from float64 position/target and float32 yaw buffers.
    fn encode<'py>(
        &self,
        py: Python<'py>,
        positions: &[u8],
        yaws: &[u8],
        targets: &[u8],
    ) -> PyResult<Bound<'py, PyBytes>> {
        encode_rows::<WIDTH>(py, positions, yaws, targets, |feet, yaw, target, row| {
            self.encode_pose(feet, yaw, target, row);
        })
    }
}

fn boundary_cells(value: f64) -> std::ops::RangeInclusive<i32> {
    // At a horizontal block face, consult both cells so the tie rule survives reflection.
    let lo = (value - BOUNDARY_EPSILON).floor() as i32;
    let hi = (value + BOUNDARY_EPSILON).floor() as i32;
    lo..=hi
}

impl VoxelGeometry {
    fn encode_pose(&self, feet: [f64; 3], yaw: f32, target: [f64; 3], row: &mut [u8; WIDTH]) {
        row.fill(0);
        if !feet.iter().all(|value| value.is_finite()) || !yaw.is_finite() {
            return;
        }
        let (_, forward, side) = axes(feet, yaw, target);
        let levels = std::array::from_fn::<_, HEIGHT, _>(|layer| {
            (feet[1] + 0.75 * (layer as f64 - 3.0)).floor() as i32
        });
        for depth in 0..DEPTH {
            let distance = 0.5 * (depth as f64 - 5.0);
            let center_x = feet[0] + forward[0] * distance;
            let center_z = feet[2] + forward[1] * distance;
            for lateral in 0..LATERAL {
                let across = 0.5 * (lateral as f64 - 5.0);
                let x = center_x + side[0] * across;
                let z = center_z + side[1] * across;
                let index = depth * LATERAL + lateral;
                let z_cells = boundary_cells(z);
                for bx in boundary_cells(x) {
                    for bz in z_cells.clone() {
                        if let Some(heights) = self.columns.get(&(bx, bz)) {
                            for (layer, height) in levels.iter().enumerate() {
                                row[layer * PLANE + index] |=
                                    u8::from(heights.binary_search(height).is_ok());
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(grid: &VoxelGeometry, feet: [f64; 3], yaw: f32, target: [f64; 3]) -> [u8; WIDTH] {
        let mut row = [0; WIDTH];
        grid.encode_pose(feet, yaw, target, &mut row);
        row
    }

    #[test]
    fn samples_floor_flank_ceiling_and_far_landing() {
        let grid = VoxelGeometry::new(vec![(0, 63, 0), (2, 64, 0), (0, 66, 0), (0, 63, 5)]);
        let row = encode(&grid, [0.5, 64., 0.5], 90., [0.5, 64., 5.5]);
        let at = |height, depth, lateral| row[(height * DEPTH + depth) * LATERAL + lateral];
        assert_eq!(at(2, 5, 5), 1);
        assert_eq!(at(3, 5, 5), 0);
        assert_eq!(at(3, 5, 9), 1);
        assert_eq!(at(6, 5, 5), 1);
        assert_eq!(at(2, 15, 5), 1);
        assert_eq!(at(2, 12, 5), 0);
    }

    #[test]
    fn left_right_reflection_is_bit_exact_at_faces_and_rotated_poses() {
        let blocks = vec![(0, 63, 0), (1, 64, 1), (-2, 66, -1), (0, 63, 5), (3, 65, 3)];
        let reflected =
            VoxelGeometry::new(blocks.iter().map(|&(x, y, z)| (-x - 1, y, z)).collect());
        let grid = VoxelGeometry::new(blocks);
        for (feet, yaw, target) in [
            ([0., 64., 0.], 0., [0., 64., 5.]),
            ([-0.5, 64.3, 2.5], 37., [3., 65., 3.]),
            ([0.5, 66., 1.5], 90., [0.5, 65., 1.5]),
            ([0.5, 66., 1.5], 180., [0.5, 65., 1.5]),
        ] {
            let left = encode(&grid, feet, yaw, target);
            let right = encode(
                &reflected,
                [-feet[0], feet[1], feet[2]],
                -yaw,
                [-target[0], target[1], target[2]],
            );
            assert!(left.iter().any(|&value| value != 0));
            let (left_rows, _) = left.as_chunks::<LATERAL>();
            let (right_rows, _) = right.as_chunks::<LATERAL>();
            for (l, r) in left_rows.iter().zip(right_rows) {
                assert!(l.iter().eq(r.iter().rev()));
            }
        }
    }
}
