use crate::authoring::{Cell, Region, SpawnMarker, is_air, is_platform};
use crate::course::MAX_ROUTE_TARGETS;
use horizon_client::world_primitives::WorldPrimitives;
use std::collections::{HashSet, VecDeque};

pub const WAND: &str = "minecraft:stick";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Click {
    Left,
    Right,
}

pub fn wand_click(armed: bool, playing: bool, held: Option<&str>, button: i32) -> Option<Click> {
    if !(armed && playing && held == Some(WAND)) {
        return None;
    }
    match button {
        0 => Some(Click::Left),
        1 => Some(Click::Right),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Route,
    ChangeStart,
    ChangeFinish,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Region,
    WaitingForStart,
    AddingObjectives,
    CourseComplete,
}

#[derive(Clone, Copy)]
pub enum ObjectiveEdit {
    Remove,
    Up,
    Down,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Draft {
    pub pos1: Option<Cell>,
    pub pos2: Option<Cell>,
    pub spawn: Option<SpawnMarker>,
    pub goal: Option<Cell>,
    pub goal_max: Option<Cell>,
    pub route: Vec<Cell>,
    pub dirty: bool,
    pub mode: Mode,
    pub platform: Vec<Cell>,
}

impl Draft {
    pub fn step(&self) -> Step {
        match (self.pos1.zip(self.pos2), self.spawn, self.goal) {
            (None, _, _) => Step::Region,
            (_, None, _) => Step::WaitingForStart,
            (_, _, None) => Step::AddingObjectives,
            _ => Step::CourseComplete,
        }
    }

    pub fn guidance(&self) -> &'static str {
        match (self.mode, self.step()) {
            (_, Step::Region) => "Set both region corners in Course Editor.",
            (Mode::ChangeStart, _) | (_, Step::WaitingForStart) => "Left-click the starting block.",
            (Mode::ChangeFinish, _) => "Left-click the final block.",
            (_, Step::AddingObjectives) => {
                "Right-click intermediate platforms. Left-click the final block."
            }
            (_, Step::CourseComplete) => "Course complete. Open Studio to preview, edit or save.",
        }
    }

    pub fn region(&self, height: (i32, i32)) -> Result<Region, String> {
        let (a, b) = self
            .pos1
            .zip(self.pos2)
            .ok_or("Set both region corners first.")?;
        Region::new(a, b, height)
    }

    pub fn set_corner(
        &mut self,
        first: bool,
        cell: Cell,
        height: (i32, i32),
    ) -> Result<(), String> {
        let other = if first { self.pos2 } else { self.pos1 };
        Region::new(cell, other.unwrap_or(cell), height)?;
        if first {
            self.pos1 = Some(cell)
        } else {
            self.pos2 = Some(cell)
        };
        self.dirty = true;
        Ok(())
    }

    pub fn start_cell(&self) -> Option<Cell> {
        self.spawn.map(|spawn| {
            let [x, y, z] = spawn.position.map(|coordinate| coordinate.floor() as i32);
            [x, y - 1, z]
        })
    }

    pub fn pick(
        &mut self,
        click: Click,
        target: Option<Cell>,
        yaw: f32,
        height: (i32, i32),
        read: impl Fn(Cell) -> Option<String>,
    ) -> Result<String, String> {
        if self.mode == Mode::Route && self.step() == Step::CourseComplete && click == Click::Left {
            if self.dirty {
                return Err("Unsaved course. Confirm Restart in Course Editor.".into());
            }
            *self = Self::default();
            return Ok(self.guidance().into());
        }
        let region = self.region(height)?;
        let choose_start = self.mode == Mode::ChangeStart || self.step() == Step::WaitingForStart;
        if click == Click::Right
            && (choose_start || self.mode != Mode::Route || self.goal.is_some())
        {
            return Err(self.guidance().into());
        }
        let target = target.ok_or("Aim at a stone or cobblestone landing block within reach.")?;
        check_support(&region, target, height, &read)?;
        if self.route.contains(&target) {
            return Err(format!("A route objective already uses {target:?}."));
        }
        let message = if choose_start {
            if self.goal_contains(target) {
                return Err(format!("Start overlaps the finish at {target:?}."));
            }
            self.spawn = Some(SpawnMarker::standing(center(target, 1.0), yaw, 0.0)?);
            format!("Start {target:?}. {}", self.guidance())
        } else {
            if self.start_cell() == Some(target) {
                return Err(format!("Target {target:?} is already the start."));
            }
            if click == Click::Left {
                self.goal = Some(target);
                self.goal_max = None;
                format!(
                    "Finish {target:?}. {} intermediate objectives.",
                    self.route.len()
                )
            } else {
                if self.route.len() >= MAX_ROUTE_TARGETS {
                    return Err(format!(
                        "At most {MAX_ROUTE_TARGETS} objectives are supported."
                    ));
                }
                self.platform = surface(&region, target, height, &read);
                self.route.push(target);
                format!(
                    "Objective {} at {target:?} (exact landing cell).",
                    self.route.len()
                )
            }
        };
        self.mode = Mode::Route;
        self.dirty = true;
        Ok(message)
    }

    pub fn undo(&mut self) -> Result<(), String> {
        let index = self
            .route
            .len()
            .checked_sub(1)
            .ok_or("There are no intermediate objectives.")?;
        self.edit_objective(index, ObjectiveEdit::Remove)
    }

    pub fn edit_objective(&mut self, index: usize, action: ObjectiveEdit) -> Result<(), String> {
        if index >= self.route.len() {
            return Err("Select an existing objective.".into());
        }
        match action {
            ObjectiveEdit::Remove => {
                self.route.remove(index);
            }
            ObjectiveEdit::Up if index > 0 => self.route.swap(index, index - 1),
            ObjectiveEdit::Down if index + 1 < self.route.len() => {
                self.route.swap(index, index + 1)
            }
            _ => return Err("The objective is already at that end of the route.".into()),
        }
        self.platform.clear();
        self.dirty = true;
        Ok(())
    }

    pub fn goal_contains(&self, [x, y, z]: Cell) -> bool {
        self.goal.is_some_and(|[a, b, c]| {
            let [d, _, f] = self.goal_max.unwrap_or([a, b, c]);
            y == b && (a..=d).contains(&x) && (c..=f).contains(&z)
        })
    }

    pub fn draw(&self, primitives: &mut WorldPrimitives) {
        if let Ok(region) = self.region((-64, 384)) {
            let (min, max) = region.bounds();
            outline(primitives, min, max, 0x99f8dc7d);
        }
        for &cell in &self.platform {
            outline(primitives, cell, cell, 0x7761d8ff);
        }
        let mut previous = None;
        let markers = self
            .start_cell()
            .map(|c| (c, "START".into(), 0xff70ec77))
            .into_iter()
            .chain(
                self.route
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| (c, (i + 1).to_string(), 0xff61d8ff)),
            )
            .chain(self.goal.map(|c| (c, "FINISH".into(), 0xfffa625d)));
        for (cell, text, color) in markers {
            let end = if self.goal == Some(cell) {
                self.goal_max.unwrap_or(cell)
            } else {
                cell
            };
            outline(primitives, cell, end, color);
            let at = center(cell, 1.15);
            primitives
                .text(center(cell, 1.5), text, color, 0.85)
                .background();
            if let Some(from) = previous {
                primitives.line(from, at, 0xcc61d8ff, 2.0);
            }
            previous = Some(at);
        }
    }
}

fn outline(primitives: &mut WorldPrimitives, min: Cell, max: Cell, color: u32) {
    primitives.box_outline(
        min.map(|v| f64::from(v) - 0.003),
        max.map(|v| f64::from(v) + 1.003),
        color,
        1.5,
    );
}

fn center([x, y, z]: Cell, above: f64) -> [f64; 3] {
    [f64::from(x) + 0.5, f64::from(y) + above, f64::from(z) + 0.5]
}

pub fn check_support(
    region: &Region,
    cell: Cell,
    (bottom, height): (i32, i32),
    read: &impl Fn(Cell) -> Option<String>,
) -> Result<(), String> {
    if !region.contains(cell) {
        return Err(format!("Block {cell:?} is outside the selected region."));
    }
    if !read(cell).is_some_and(|state| is_platform(&state)) {
        return Err(format!("Need loaded stone or cobblestone at {cell:?}."));
    }
    let [x, y, z] = cell;
    for offset in 1..=2 {
        let above = [x, y + offset, z];
        if above[1] >= bottom + height || !read(above).is_some_and(|state| is_air(&state)) {
            return Err(format!(
                "Need two clear blocks above the landing. Check {above:?}."
            ));
        }
    }
    Ok(())
}

/// Contiguous standable cells at the same elevation. The cap bounds both reads and rendering.
fn surface(
    region: &Region,
    origin: Cell,
    height: (i32, i32),
    read: &impl Fn(Cell) -> Option<String>,
) -> Vec<Cell> {
    const MAX_PREVIEW_CELLS: usize = 96;
    let mut queue = VecDeque::from([origin]);
    let mut seen = HashSet::from([origin]);
    let mut result = Vec::new();
    while let Some(cell @ [x, y, z]) = queue.pop_front() {
        if check_support(region, cell, height, read).is_err() {
            continue;
        }
        result.push(cell);
        if result.len() == MAX_PREVIEW_CELLS {
            break;
        }
        for neighbor in [[x - 1, y, z], [x + 1, y, z], [x, y, z - 1], [x, y, z + 1]] {
            if seen.insert(neighbor) {
                queue.push_back(neighbor);
            }
        }
    }
    result
}

#[cfg(test)]
mod m8_editor_tests {
    use super::*;
    const HEIGHT: (i32, i32) = (-64, 384);
    fn read([x, y, z]: Cell) -> Option<String> {
        Some(
            if y == 63 && z == 0 && [0, 2, 3, 5].contains(&x) {
                "minecraft:stone"
            } else {
                "minecraft:air"
            }
            .into(),
        )
    }

    #[test]
    fn raw_buttons_only_capture_with_the_wand_and_explicit_mode() {
        assert_eq!(wand_click(false, true, Some(WAND), 0), None);
        assert_eq!(wand_click(true, false, Some(WAND), 1), None);
        assert_eq!(wand_click(true, true, Some("minecraft:stone"), 1), None);
        assert_eq!(wand_click(true, true, Some(WAND), 2), None);
        assert_eq!(wand_click(true, true, Some(WAND), 0), Some(Click::Left));
        assert_eq!(wand_click(true, true, Some(WAND), 1), Some(Click::Right));
    }

    #[test]
    fn edits_keep_order_and_invalid_requests_leave_the_draft_intact() {
        let mut draft = Draft {
            route: vec![[1, 63, 0], [2, 63, 0], [3, 63, 0]],
            platform: vec![[3, 63, 0]],
            ..Draft::default()
        };
        let initial = draft.clone();
        assert!(draft.edit_objective(0, ObjectiveEdit::Up).is_err());
        assert!(draft.edit_objective(3, ObjectiveEdit::Remove).is_err());
        assert_eq!(draft, initial);
        draft.edit_objective(2, ObjectiveEdit::Up).unwrap();
        assert_eq!(draft.route, [[1, 63, 0], [3, 63, 0], [2, 63, 0]]);
        draft.edit_objective(0, ObjectiveEdit::Down).unwrap();
        draft.undo().unwrap();
        assert_eq!(draft.route, [[3, 63, 0], [1, 63, 0]]);
        assert!(draft.dirty && draft.platform.is_empty());
    }

    #[test]
    fn validates_clicks_and_keeps_exact_order_and_unsaved_work() {
        let mut draft = Draft::default();
        draft.set_corner(true, [5, 64, 0], HEIGHT).unwrap();
        draft.set_corner(false, [0, 63, 0], HEIGHT).unwrap();
        assert_eq!(draft.region(HEIGHT).unwrap().dimensions(), [6, 2, 1]);
        assert!(draft.set_corner(false, [-100, 63, 0], HEIGHT).is_err());
        assert_eq!(draft.step(), Step::WaitingForStart);
        let pick = |d: &mut Draft, click, target| d.pick(click, target, 270.0, HEIGHT, read);
        assert!(pick(&mut draft, Click::Left, None).is_err());
        assert!(pick(&mut draft, Click::Left, Some([1, 63, 0])).is_err());
        assert!(pick(&mut draft, Click::Right, Some([0, 63, 0])).is_err());
        pick(&mut draft, Click::Left, Some([0, 63, 0])).unwrap();
        assert_eq!(draft.spawn.unwrap().yaw, -90.0);
        pick(&mut draft, Click::Right, Some([3, 63, 0])).unwrap();
        assert_eq!(draft.platform, [[3, 63, 0], [2, 63, 0]]);
        pick(&mut draft, Click::Right, Some([2, 63, 0])).unwrap();
        assert_eq!(draft.route, [[3, 63, 0], [2, 63, 0]]);
        assert!(pick(&mut draft, Click::Left, Some([2, 63, 0])).is_err());
        pick(&mut draft, Click::Left, Some([5, 63, 0])).unwrap();
        assert_eq!(draft.step(), Step::CourseComplete);
        assert!(pick(&mut draft, Click::Left, None).is_err());
        assert_eq!(draft.step(), Step::CourseComplete);
        draft.dirty = false;
        pick(&mut draft, Click::Left, None).unwrap();
        assert_eq!(draft.step(), Step::Region);
    }
}
