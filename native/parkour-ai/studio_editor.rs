use crate::authoring::{Cell, Region, SpawnMarker, is_air, is_platform};
use crate::course::MAX_ROUTE_TARGETS;
use horizon_client::world_primitives::WorldPrimitives;
use std::collections::{HashSet, VecDeque};

pub const WAND: &str = "minecraft:stick";
pub const UNSAVED_DRAFT: &str = "Confirm replacing this unsaved draft.";
const START_MARKER: u32 = 0xffb8d792;
const OBJECTIVE_MARKER: u32 = 0xffb8dbe4;
const FINISH_MARKER: u32 = 0xfff4ca83;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Click {
    Left,
    Right,
    Finish,
    Restart,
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
    pub auto_bounds: bool,
    pub mode: Mode,
    pub platform: Vec<Cell>,
}

impl Draft {
    pub fn step(&self) -> Step {
        match (self.spawn, self.goal) {
            (Some(_), Some(_)) => Step::CourseComplete,
            (Some(_), None) => Step::AddingObjectives,
            _ if self.pos1.zip(self.pos2).is_some() => Step::WaitingForStart,
            _ => Step::Region,
        }
    }

    pub fn guidance(&self) -> &'static str {
        match (self.mode, self.step()) {
            (Mode::ChangeStart, _) => "Left-click a new start.",
            (Mode::ChangeFinish, _) => "Left-click a new finish.",
            (_, Step::AddingObjectives) => {
                "Right-click to add an objective. Shift+left-click to set the finish."
            }
            (_, Step::CourseComplete) => "Open Studio to review the finished route.",
            _ => "Hold a stick and left-click a starting block.",
        }
    }

    pub fn step_label(&self) -> &'static str {
        match (self.mode, self.step()) {
            (Mode::ChangeStart, _) => "Move the start",
            (Mode::ChangeFinish, _) => "Move the finish",
            (_, Step::Region | Step::WaitingForStart) => "1 / 3   Mark the start",
            (_, Step::AddingObjectives) => "2 / 3   Mark the route",
            (_, Step::CourseComplete) => "3 / 3   Review & save",
        }
    }

    pub fn objective_count(&self) -> String {
        let count = self.route.len();
        let plural = if count == 1 { "" } else { "s" };
        format!("{count} objective{plural}")
    }

    pub fn world_instructions(&self) -> Vec<String> {
        match (self.mode, self.step()) {
            (Mode::ChangeStart | Mode::ChangeFinish, _) => {
                vec![
                    "Left-click a landing block.".into(),
                    "Open Studio for options.".into(),
                ]
            }
            (_, Step::Region | Step::WaitingForStart) => {
                vec!["Left-click the starting block.".into()]
            }
            (_, Step::AddingObjectives) => vec![
                format!("{} marked", self.objective_count()),
                "Right-click to add an objective.".into(),
                "Shift+left-click to set the finish.".into(),
            ],
            (_, Step::CourseComplete) => vec!["Open Studio to review your route.".into()],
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
        self.auto_bounds = false;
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
        let target = target.ok_or("Aim at a stone or cobblestone landing block within reach.")?;
        let objective = self.route.iter().position(|&cell| cell == target);
        let restart = click == Click::Finish
            && self.mode == Mode::Route
            && self.step() == Step::CourseComplete
            && objective.is_none()
            && self.start_cell() != Some(target)
            && !self.goal_contains(target);
        if restart || click == Click::Restart || click == Click::Left && self.mode == Mode::Route {
            let point = Region::new(target, target, height)?;
            check_support(&point, target, height, &read)?;
            if click != Click::Restart && self.needs_restart_confirmation(click) {
                return Err(UNSAVED_DRAFT.into());
            }
            *self = Self {
                spawn: Some(SpawnMarker::standing(center(target, 1.0), yaw, 0.0)?),
                dirty: true,
                auto_bounds: true,
                ..Self::default()
            };
            return Ok(format!("Start marked at {target:?}."));
        }

        let start = self
            .start_cell()
            .ok_or("Left-click a starting block first.")?;
        let mut next = self.clone();
        let finish =
            click == Click::Finish || click == Click::Left && self.mode == Mode::ChangeFinish;
        let changing_start = click == Click::Left && self.mode == Mode::ChangeStart;
        if !(finish
            || changing_start
            || click == Click::Right && self.mode == Mode::Route && self.goal.is_none())
        {
            return Err(self.guidance().into());
        }

        let point = Region::new(target, target, height)?;
        check_support(&point, target, height, &read)?;
        if (objective.is_some() && !finish)
            || (!changing_start && start == target)
            || (changing_start && self.goal_contains(target))
        {
            return Err(format!("Block {target:?} is already a route marker."));
        }
        let message = if changing_start {
            next.spawn = Some(SpawnMarker::standing(center(target, 1.0), yaw, 0.0)?);
            format!("Start moved to {target:?}.")
        } else if finish {
            if click == Click::Finish && self.mode == Mode::Route && self.goal_contains(target) {
                return Ok("This block is already the finish.".into());
            }
            if let Some(index) = objective {
                next.route.remove(index);
            }
            next.platform.clear();
            next.goal = Some(target);
            next.goal_max = None;
            format!("Finish marked. {}.", next.objective_count())
        } else {
            if next.route.len() >= MAX_ROUTE_TARGETS {
                return Err(format!(
                    "At most {MAX_ROUTE_TARGETS} objectives are supported."
                ));
            }
            next.route.push(target);
            format!("Objective {} at {target:?}.", next.route.len())
        };

        let region = if next.auto_bounds {
            let region = next.marker_bounds(height)?;
            if next.goal.is_some() {
                let (min, max) = region.bounds();
                next.pos1 = Some(min);
                next.pos2 = Some(max);
            }
            region
        } else {
            let region = next.region(height)?;
            check_support(&region, target, height, &read)?;
            region
        };
        if click == Click::Right {
            next.platform = surface(&region, target, height, &read);
        }
        next.mode = Mode::Route;
        next.dirty = true;
        *self = next;
        Ok(message)
    }

    fn needs_restart_confirmation(&self, click: Click) -> bool {
        click == Click::Left && self.mode == Mode::Route && self.dirty && self.spawn.is_some()
    }

    pub fn update_auto_bounds(&mut self, height: (i32, i32)) -> Result<(), String> {
        if self.auto_bounds && self.goal.is_some() {
            let (min, max) = self.marker_bounds(height)?.bounds();
            self.pos1 = Some(min);
            self.pos2 = Some(max);
        }
        Ok(())
    }

    fn marker_bounds(&self, height: (i32, i32)) -> Result<Region, String> {
        let start = self
            .start_cell()
            .ok_or("Left-click a starting block first.")?;
        let (mut min, mut max) = (start, start);
        for cell in self
            .route
            .iter()
            .copied()
            .chain(self.goal)
            .chain(self.goal_max)
        {
            for axis in 0..3 {
                min[axis] = min[axis].min(cell[axis]);
                max[axis] = max[axis].max(cell[axis]);
            }
        }
        Region::new(
            min.map(|v| v.saturating_sub(3)),
            max.map(|v| v.saturating_add(3)),
            height,
        )
        .map_err(|error| format!("Automatic bounds need a three-block margin. {error}"))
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
            outline(primitives, min, max, 0x70f4ca83);
        }
        for &cell in &self.platform {
            outline(primitives, cell, cell, 0x66b8dbe4);
        }
        let mut previous = None;
        let markers = self
            .start_cell()
            .map(|c| (c, "START".into(), START_MARKER))
            .into_iter()
            .chain(
                self.route
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| (c, (i + 1).to_string(), OBJECTIVE_MARKER)),
            )
            .chain(self.goal.map(|c| (c, "FINISH".into(), FINISH_MARKER)));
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
                primitives.line(from, at, 0xa0b8dbe4, 1.5);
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
mod parkour_editor_tests {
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
    fn shift_click_promotes_an_objective_and_restarts_only_on_a_new_valid_block() {
        let mut draft = Draft::default();
        let pick = |d: &mut Draft, click, x| d.pick(click, Some([x, 63, 0]), 0.0, HEIGHT, read);
        pick(&mut draft, Click::Left, 0).unwrap();
        for x in [2, 3] {
            pick(&mut draft, Click::Right, x).unwrap();
        }
        pick(&mut draft, Click::Finish, 2).unwrap();
        assert_eq!(draft.goal, Some([2, 63, 0]));
        assert_eq!(draft.route, [[3, 63, 0]]);
        assert!(draft.platform.is_empty());
        pick(&mut draft, Click::Finish, 3).unwrap();
        assert_eq!(draft.goal, Some([3, 63, 0]));
        assert!(draft.route.is_empty());

        let finished = draft.clone();
        pick(&mut draft, Click::Finish, 3).unwrap();
        assert!(pick(&mut draft, Click::Finish, 0).is_err());
        assert!(pick(&mut draft, Click::Finish, 1).is_err());
        assert_eq!(draft, finished);
        pick(&mut draft, Click::Finish, 5).unwrap();
        assert_eq!(draft.start_cell(), Some([5, 63, 0]));
        assert_eq!(draft.step(), Step::AddingObjectives);
        assert!(draft.goal.is_none() && draft.pos1.is_none() && draft.pos2.is_none());
    }

    #[test]
    fn wand_starts_immediately_and_finishes_with_three_blocks_of_margin() {
        let mut draft = Draft::default();
        let pick = |d: &mut Draft, click, target| d.pick(click, target, 270.0, HEIGHT, read);
        assert!(pick(&mut draft, Click::Left, None).is_err());
        assert!(pick(&mut draft, Click::Right, Some([0, 63, 0])).is_err());
        pick(&mut draft, Click::Left, Some([0, 63, 0])).unwrap();
        assert_eq!(draft.spawn.unwrap().yaw, -90.0);
        assert!(draft.pos1.is_none() && draft.pos2.is_none());
        pick(&mut draft, Click::Right, Some([3, 63, 0])).unwrap();
        pick(&mut draft, Click::Right, Some([2, 63, 0])).unwrap();
        assert_eq!(draft.route, [[3, 63, 0], [2, 63, 0]]);
        pick(&mut draft, Click::Finish, Some([5, 63, 0])).unwrap();
        assert_eq!(draft.step(), Step::CourseComplete);
        assert_eq!(
            draft.region(HEIGHT).unwrap().bounds(),
            ([-3, 60, -3], [8, 66, 3])
        );
        assert!(pick(&mut draft, Click::Left, Some([3, 63, 0])).is_err());
        pick(&mut draft, Click::Restart, Some([3, 63, 0])).unwrap();
        assert_eq!(draft.start_cell(), Some([3, 63, 0]));
        assert!(draft.route.is_empty() && draft.goal.is_none());
    }
}
