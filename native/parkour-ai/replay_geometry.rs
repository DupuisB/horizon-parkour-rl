use crate::{
    authoring::{Cell, Region, is_air},
    course::{BlockId, Course},
    replay::Replay,
};
use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

struct CourseGeometry {
    region: Region,
    blocks: HashMap<Cell, BlockId>,
    cells: usize,
}

pub struct ReplayGeometry {
    course: Arc<CourseGeometry>,
    extra: Vec<Cell>,
    extra_chunks: Vec<Cell>,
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
        // The top of the whole course goal rectangle must be clear, even if the attempt missed it.
        if course.goal.max.y < top {
            let min = course.goal.min;
            let max = course.goal.max;
            include([min.x, min.y + 1, min.z], [max.x, max.y + 1, max.z]);
        }
        // Keep the replay volume bounded, while validating geometry only inside the course box.
        let volume =
            Region::new(min, max, height).map_err(|error| format!("Replay volume: {error}"))?;
        let base =
            Self::live_course(course, height).map_err(|error| format!("Replay volume: {error}"))?;
        let extra: Vec<Cell> = volume
            .cells()
            .filter(|&cell| !base.course.region.contains(cell))
            .collect();
        let extra_chunks = extra
            .iter()
            .map(|&[x, _, z]| [x & !15, height.0, z & !15])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        Ok(Self {
            course: base.course,
            extra,
            extra_chunks,
        })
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
        let cells = region.cells().count();
        Ok(Self {
            course: Arc::new(CourseGeometry {
                region,
                blocks,
                cells,
            }),
            extra: Vec::new(),
            extra_chunks: Vec::new(),
        })
    }

    /// Validate the exported block box and the swept player space outside it.
    /// Course v1 stores the placed blocks, so the original selection box is unavailable.
    pub fn for_live(
        course: &Course,
        replay: Option<&Replay>,
        height: (i32, i32),
        standing: [f64; 2],
    ) -> Result<Self, String> {
        Self::live_course(course, height)?.with_live_clearance(course, replay, height, standing)
    }

    pub fn live_course(course: &Course, height: (i32, i32)) -> Result<Self, String> {
        let mut min = [i32::MAX; 3];
        let mut max = [i32::MIN; 3];
        for block in &course.blocks {
            for (axis, value) in [block.position.x, block.position.y, block.position.z]
                .into_iter()
                .enumerate()
            {
                min[axis] = min[axis].min(value);
                max[axis] = max[axis].max(value);
            }
        }
        Self::for_course(course, height, min, max)
    }

    pub fn with_live_clearance(
        &self,
        course: &Course,
        replay: Option<&Replay>,
        height: (i32, i32),
        [width, standing_height]: [f64; 2],
    ) -> Result<Self, String> {
        let mut extra = BTreeSet::new();
        let mut include = |min: Cell, max: Cell| -> Result<(), String> {
            for x in min[0]..=max[0] {
                for y in min[1].max(height.0)..=max[1].min(height.0 + height.1 - 1) {
                    for z in min[2]..=max[2] {
                        let cell = [x, y, z];
                        if !(-30_000_000..30_000_000).contains(&x)
                            || !(-30_000_000..30_000_000).contains(&z)
                        {
                            return Err(
                                "Replay clearance is outside the Overworld coordinates.".into()
                            );
                        }
                        if !self.course.region.contains(cell) {
                            extra.insert(cell);
                        }
                        if extra.len() > 16_384 {
                            return Err(
                                "Replay clearance exceeds 16384 cells outside the course.".into()
                            );
                        }
                    }
                }
            }
            Ok(())
        };
        let goal = course.goal;
        include(
            [goal.min.x, goal.min.y + 1, goal.min.z],
            [goal.max.x, goal.max.y + 1, goal.max.z],
        )?;
        let mut previous = course.spawn.position;
        let poses = std::iter::once(previous).chain(
            replay
                .into_iter()
                .flat_map(|replay| replay.frames().iter().map(|frame| frame.position)),
        );
        let half = width / 2.0;
        for position in poses {
            if position
                .iter()
                .any(|&value| !(-30_000_000.0..30_000_000.0).contains(&value))
            {
                return Err("Replay pose is outside supported Overworld coordinates.".into());
            }
            if position
                .into_iter()
                .zip(previous)
                .any(|(a, b)| (a - b).abs() > 8.0)
            {
                return Err("Replay moves more than eight blocks in one tick.".into());
            }
            let low: [f64; 3] = std::array::from_fn(|axis| previous[axis].min(position[axis]));
            let high: [f64; 3] = std::array::from_fn(|axis| previous[axis].max(position[axis]));
            include(
                [
                    (low[0] - half).floor() as i32,
                    low[1].floor() as i32 - 1,
                    (low[2] - half).floor() as i32,
                ],
                [
                    (high[0] + half).ceil() as i32 - 1,
                    (high[1] + standing_height).ceil() as i32 - 1,
                    (high[2] + half).ceil() as i32 - 1,
                ],
            )?;
            previous = position;
        }
        let extra_chunks = extra
            .iter()
            .map(|&[x, _, z]| [x & !15, height.0, z & !15])
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        Ok(Self {
            course: Arc::clone(&self.course),
            extra: extra.into_iter().collect(),
            extra_chunks,
        })
    }

    pub fn contains(&self, cell: Cell) -> bool {
        self.course.region.contains(cell) || self.extra.binary_search(&cell).is_ok()
    }

    /// Upper bound on block reads for a complete validation; never partially adopt.
    pub fn validation_cells(&self) -> usize {
        self.course.cells + self.extra.len()
    }

    #[cfg(test)]
    pub fn ownership_probe(&self) -> impl Fn() -> usize + use<> {
        let weak = Arc::downgrade(&self.course);
        move || weak.strong_count()
    }

    pub fn check_loaded(&self, loaded: impl Fn(Cell) -> bool) -> Result<(), String> {
        self.course.region.check_loaded(&loaded)?;
        if let Some(cell) = self.extra_chunks.iter().find(|&&cell| !loaded(cell)) {
            return Err(format!(
                "Replay chunk at {cell:?} is unloaded. Move closer and retry."
            ));
        }
        Ok(())
    }

    pub(crate) fn cells(&self) -> impl Iterator<Item = Cell> + '_ {
        self.course.region.cells().chain(self.extra.iter().copied())
    }

    pub(crate) fn course_cells(&self) -> impl Iterator<Item = Cell> + '_ {
        self.course.region.cells()
    }

    pub(crate) fn expected(&self, cell: Cell) -> &'static str {
        match self.course.blocks.get(&cell) {
            Some(BlockId::Stone) => "minecraft:stone",
            Some(BlockId::Cobblestone) => "minecraft:cobblestone",
            None => "minecraft:air",
        }
    }

    pub fn validate(
        &self,
        loaded: impl Fn(Cell) -> bool,
        read: impl Fn(Cell) -> Option<String>,
    ) -> Result<(), String> {
        self.check_loaded(loaded)?;
        for cell in self.course_cells() {
            let actual =
                read(cell).ok_or_else(|| format!("Replay block {cell:?} is unavailable."))?;
            let expected = self.expected(cell);
            if expected == "minecraft:air" && is_air(&actual) {
                continue;
            }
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
mod parkour_replay_tests {
    use super::*;
    use crate::parkour_replay_fixtures::{COURSE, TRACE, recording};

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
            ([0, 63, 1], "minecraft:water"),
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
        // Blocks outside the course boundary (e.g. adjacent world blocks) are ignored.
        geometry
            .validate(
                |_| true,
                |cell| {
                    if cell == [0, 65, -1] {
                        Some("minecraft:stone".into())
                    } else {
                        read(cell)
                    }
                },
            )
            .unwrap();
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
