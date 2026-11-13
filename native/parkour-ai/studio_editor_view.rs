use super::*;
use crate::studio_editor::Mode;

impl Studio {
    pub(super) fn editor_rows(&self) -> Vec<Row> {
        if !self.creative {
            return vec![Row::label(
                "Switch to Creative to edit courses in this world.",
            )];
        }

        let draft = &self.draft;
        let command =
            |label, words: &[&str]| Control::new(label, Action::Request(Request::author(words)));
        let confirm = |label, prompt: &str, words: &[&str]| {
            Control::new(
                label,
                Action::Confirm(prompt.into(), Request::author(words)),
            )
        };
        let mut rows = vec![Row::heading(draft.step_label())];
        match (draft.mode, draft.step()) {
            (Mode::ChangeStart | Mode::ChangeFinish, _) => {
                rows.push(Row::label(
                    "Hold a stick and left-click the new landing block.",
                ));
            }
            (_, Step::Region | Step::WaitingForStart) => {
                rows.push(Row::label(
                    "Hold a stick and left-click the starting block.",
                ));
                rows.push(Row::label(
                    "Use stone or cobblestone with two clear blocks above.",
                ));
            }
            (_, Step::AddingObjectives) => {
                rows.push(Row::label("Right-click landing blocks in route order."));
                rows.push(Row::label("Shift+left-click to mark the finish."));
            }
            (_, Step::CourseComplete) => {
                rows.push(Row::label(if draft.dirty {
                    "Review your route, then save it to Courses."
                } else {
                    "Review the loaded route or save a new copy."
                }));
            }
        }

        rows.push(Row::controls(command("Set start here", &["studio-spawn"])));

        let start = draft.start_cell();
        let undo = || command("Undo objective", &["studio-undo"]);
        if draft.goal.is_some() {
            rows.push(Row::pair(
                command("Validate", &["studio-preview"]),
                confirm(
                    "Add objectives",
                    "Clear the finish so you can extend the route?",
                    &["studio-extend"],
                ),
            ));
        } else if !draft.route.is_empty() {
            rows.push(Row::controls(undo()));
        }

        if let Some(spawn) = draft.spawn {
            rows.push(Row::heading(format!(
                "Route  ·  {}",
                draft.objective_count()
            )));
            let [x, y, z] = spawn.position;
            rows.push(Row::label(format!(
                "Start  ({x:.2}, {y:.2}, {z:.2})  ·  Yaw {:.1}°  Pitch {:.1}°",
                spawn.yaw, spawn.pitch
            )));
            if let Some(finish) = draft.goal {
                rows.push(Row::label(format!("Finish  {}", cell_label(finish))));
            }
        }

        rows.push(Row::heading("Course region"));
        if let Ok(region) = draft.region((-64, 384)) {
            let [x, y, z] = region.dimensions();
            let kind = if draft.auto_bounds {
                "Automatic"
            } else {
                "Manual"
            };
            rows.push(Row::label(format!(
                "{kind} bounds  ·  {x} × {y} × {z} blocks"
            )));
        } else {
            rows.push(Row::label(
                "The region follows the route when you set the finish.",
            ));
        }

        let has_draft = start.is_some() || draft.pos1.is_some() || draft.pos2.is_some();
        if has_draft || self.armed {
            rows.push(Row::heading("Draft tools"));
            if draft.goal.is_some() {
                rows.push(Row::pair(
                    Control::new("Move start", Action::PickMode("studio-start")),
                    Control::new("Move finish", Action::PickMode("studio-finish")),
                ));
            } else if start.is_some() {
                rows.push(Row::button("Move start", Action::PickMode("studio-start")));
            }
            if !draft.route.is_empty() {
                let clear = confirm(
                    "Clear objectives",
                    "Remove all intermediate objectives?",
                    &["route", "clear"],
                );
                rows.push(if draft.goal.is_some() {
                    Row::pair(undo(), clear)
                } else {
                    Row::controls(clear)
                });
            }
            match (has_draft, self.armed) {
                (true, true) => rows.push(Row::pair(
                    confirm(
                        "Restart draft",
                        "Discard this draft and start over?",
                        &["clear"],
                    ),
                    Control::new("Disable wand", Action::CancelEditing),
                )),
                (true, false) => rows.push(Row::button(
                    "Restart draft",
                    Action::Confirm(
                        "Discard this draft and start over?".into(),
                        Request::author(&["clear"]),
                    ),
                )),
                (false, true) => rows.push(Row::button("Disable wand", Action::CancelEditing)),
                (false, false) => {}
            }
        }

        if !draft.route.is_empty() {
            rows.push(Row::heading("Objectives in order"));
            rows.extend(draft.route.iter().enumerate().map(|(i, cell)| {
                Row::entry(
                    format!("Objective {}", i + 1),
                    cell_label(*cell),
                    Action::Objective(i),
                )
            }));
        }
        rows
    }

    pub(super) fn editor_primary(&self) -> Option<Control> {
        if !self.creative {
            return None;
        }
        let control = match (self.draft.mode, self.draft.step()) {
            (Mode::ChangeStart | Mode::ChangeFinish, _) => {
                Control::new("Move marker in world", Action::Arm)
            }
            (_, Step::CourseComplete) => Control::new("Save course", Action::Page(Page::Save)),
            (_, Step::AddingObjectives) => Control::new("Mark route in world", Action::Arm),
            (_, Step::Region | Step::WaitingForStart) => {
                Control::new("Mark start in world", Action::Arm)
            }
        };
        Some(control)
    }
}
