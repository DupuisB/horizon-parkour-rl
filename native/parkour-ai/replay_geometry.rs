use crate::{
    authoring::{Cell, Region, is_air},
    course::{BlockId, Course},
    replay::Replay,
};
use std::collections::HashMap;

pub struct ReplayGeometry {
    region: Region,
    blocks: HashMap<Cell, BlockId>,
}

impl ReplayGeometry {
    pub fn new(
        course: &Course,
        replay: &Replay,
        height: (i32, i32),
        standing: [f64; 2],
    ) -> Result<Self, String> {
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        let mut include = |low: Cell, high: Cell| {
            for axis in 0..3 {
                min[axis] = min[axis].min(low[axis]);
                max[axis] = max[axis].max(high[axis]);
            }
        };
        for block in &course.blocks {
            let p = block.position;
            include([p.x, p.y, p.z], [p.x, p.y, p.z]);
        }
        // The box also covers the air between samples, standing clearance and support.
        let [width, height_above_feet] = standing;
        let half = width / 2.0;
        let bottom = height.0;
        let top = bottom + height.1 - 1;
        for frame in replay.frames() {
            let [x, y, z] = frame.position;
            if !(-30_000_000.0..30_000_000.0).contains(&x)
                || !(-30_000_000.0..30_000_000.0).contains(&z)
                || !(-30_000_000.0..30_000_000.0).contains(&y)
            {
                return Err(format!(
                    "Tick {} is outside the supported Overworld coordinates.",
                    frame.tick
                ));
            }
            include(
                [
                    (x - half).floor() as i32,
                    (y.floor() as i32 - 1).clamp(bottom, top),
                    (z - half).floor() as i32,
                ],
                [
                    (x + half).ceil() as i32 - 1,
                    ((y + height_above_feet).ceil() as i32 - 1).clamp(bottom, top),
                    (z + half).ceil() as i32 - 1,
                ],
            );
        }
        // The top of the whole M1 goal rectangle must be clear, even if the attempt missed it.
        if course.goal.max.y < top {
            let min = course.goal.min;
            let max = course.goal.max;
            include([min.x, min.y + 1, min.z], [max.x, max.y + 1, max.z]);
        }
        Self::for_course(course, height, min, max)
            .map_err(|error| format!("Replay volume: {error}"))
    }

    pub fn for_course(
        course: &Course,
        height: (i32, i32),
        min: Cell,
        max: Cell,
    ) -> Result<Self, String> {
        let region = Region::new(min, max, height)?;
        let blocks = course
            .blocks
            .iter()
            .map(|block| {
                let p = block.position;
                ([p.x, p.y, p.z], block.id)
            })
            .collect();
        Ok(Self { region, blocks })
    }

    pub fn contains(&self, cell: Cell) -> bool {
        self.region.contains(cell)
    }

    pub fn check_loaded(&self, loaded: impl Fn(Cell) -> bool) -> Result<(), String> {
        self.region.check_loaded(loaded)
    }

    pub fn validate(
        &self,
        loaded: impl Fn(Cell) -> bool,
        read: impl Fn(Cell) -> Option<String>,
    ) -> Result<(), String> {
        self.check_loaded(loaded)?;
        for cell in self.region.cells() {
            let actual =
                read(cell).ok_or_else(|| format!("Replay block {cell:?} is unavailable."))?;
            let expected = match self.blocks.get(&cell) {
                Some(BlockId::Stone) => "minecraft:stone",
                Some(BlockId::Cobblestone) => "minecraft:cobblestone",
                None if is_air(&actual) => continue,
                None => "minecraft:air",
            };
            if actual != expected {
                return Err(format!(
                    "Replay geometry mismatch at {cell:?}: expected {expected}, found {actual}."
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod m8b_tests {
    use super::*;
    use crate::m8b_tests::{COURSE, TRACE, recording};

    #[test]
    fn exact_cells_cover_negative_coordinates_support_and_air_along_the_trace() {
        let (course, replay) = recording();
        let geometry = ReplayGeometry::new(&course, &replay, (-64, 384), [0.6, 1.8]).unwrap();
        assert!(geometry.contains([0, 65, -1]));
        assert!(geometry.contains([1, 64, 2]));
        assert!(!geometry.contains([0, 65, -2]));
        let read = |cell: Cell| {
            Some(
                match cell {
                    [-1, 63, 0] => "minecraft:stone",
                    [1, 63, 2] => "minecraft:cobblestone",
                    _ => "minecraft:cave_air",
                }
                .into(),
            )
        };
        geometry.validate(|_| true, read).unwrap();
        assert!(
            geometry
                .validate(|[_, _, z]| z >= 0, read)
                .unwrap_err()
                .contains("unloaded")
        );
        for (wrong_cell, state) in [
            ([-1, 63, 0], "minecraft:cobblestone"),
            ([1, 63, 2], "minecraft:air"),
            ([0, 65, -1], "minecraft:water"),
        ] {
            let error = geometry
                .validate(
                    |_| true,
                    |cell| {
                        if cell == wrong_cell {
                            Some(state.into())
                        } else {
                            read(cell)
                        }
                    },
                )
                .unwrap_err();
            assert!(error.contains(&format!("{wrong_cell:?}")), "{error}");
        }
        let distant = TRACE.replace("1.5000000000000002", "1000");
        let distant = Replay::new(&course, serde_json::from_str(&distant).unwrap()).unwrap();
        assert!(
            matches!(ReplayGeometry::new(&course, &distant, (-64,384), [0.6,1.8]),
            Err(message) if message.contains("exceeds"))
        );
    }

    #[test]
    fn falling_below_build_height_does_not_change_the_recorded_pose() {
        let course = Course::from_json(
            &COURSE
                .replace("[-0.5,64,", "[-0.5,-63,")
                .replace(":63,", ":-64,"),
        )
        .unwrap();
        let trace = TRACE
            .replace("64,", "-63,")
            .replace("65.1", "-62.1")
            .replace("1.5000000000000002,-63,", "1.5000000000000002,-65.1,")
            .replace("success", "fell");
        let replay = Replay::new(&course, serde_json::from_str(&trace).unwrap()).unwrap();
        let geometry = ReplayGeometry::new(&course, &replay, (-64, 384), [0.6, 1.8]).unwrap();
        assert_eq!(replay.last().position[1], -65.1);
        assert!(geometry.contains([1, -64, 2]));
        assert!(!geometry.contains([1, -65, 2]));
    }
}
