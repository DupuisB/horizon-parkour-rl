use crate::{
    authoring::Cell,
    parkour_library::{Detail, Entry, Source},
    studio_editor::{Click, Draft, Step},
};
use horizon_client::mod_api::{
    Flow, Host, HudBatch, NativeMod, NativeWorldEpoch, ScreenKeyPressedPreEvent,
    ScreenMouseButtonPressedPreEvent, ScreenRenderPostEvent,
};
use std::sync::Arc;

pub const ID: &str = "parkour-ai";
pub const KEY: &str = "studio";
pub const DEFAULT_KEY: &str = "key.keyboard.j";

pub fn mod_info() -> NativeMod {
    NativeMod {
        id: ID.into(),
        title: "Parkour Studio".into(),
        description: "Build courses, train agents and watch ghosts in a local Creative world."
            .into(),
        keys: vec![[KEY.into(), "Open Parkour Studio".into(), DEFAULT_KEY.into()]],
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Page {
    #[default]
    Home,
    Courses,
    Course,
    Editor,
    Training,
    Replays,
    Settings,
    Objective,
    Save,
    Confirm,
}

impl Page {
    fn title(self) -> &'static str {
        match self {
            Self::Home => "Parkour Studio",
            Self::Courses => "My Courses",
            Self::Course => "Course Preview",
            Self::Editor => "Course Editor",
            Self::Training => "AI Training",
            Self::Replays => "Replays & Ghosts",
            Self::Settings => "Settings",
            Self::Objective => "Route Objective",
            Self::Save => "Save a Course Copy",
            Self::Confirm => "Confirm Edit",
        }
    }
}

#[derive(Clone)]
pub enum Action {
    Page(Page),
    Back,
    Previous,
    Next,
    ToggleGuidance,
    Arm,
    CancelEditing,
    PickMode(&'static str),
    Request(Request),
    Confirm(String, Request),
    Objective(usize),
    Course(Entry),
    Copy(Entry, bool),
    Save,
}

#[derive(Clone)]
pub enum Request {
    Author(Vec<String>),
    Pick(Click, Option<Cell>),
    Library,
    Inspect(Entry),
    Load(Entry, String),
    Copy(Entry, String, bool),
    Delete(Entry, String),
}

impl Request {
    fn author(words: &[&str]) -> Self {
        Self::Author(words.iter().map(|word| (*word).into()).collect())
    }
}

pub struct Row {
    pub label: String,
    pub action: Option<Action>,
}

impl Row {
    pub fn label(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            action: None,
        }
    }

    pub fn button(label: impl Into<String>, action: Action) -> Self {
        Self {
            label: label.into(),
            action: Some(action),
        }
    }
}

#[derive(Default)]
pub struct Studio {
    pub page: Page,
    pub hide_guidance: bool,
    pub message: String,
    pub epoch: Option<NativeWorldEpoch>,
    pub owner: Option<u128>,
    pub draft: Draft,
    pub entries: Vec<Entry>,
    pub detail: Option<Arc<Detail>>,
    pub loaded: Option<Entry>,
    pub placed: std::collections::HashSet<Cell>,
    copy: Option<(Entry, bool)>,
    pub armed: bool,
    pub request: Option<Request>,
    name: String,
    objective: usize,
    confirm: Option<(String, Request, Page)>,
    open: bool,
    close: bool,
    offset: usize,
    focus: Option<usize>,
}

impl Studio {
    pub fn request_open(&mut self) {
        self.navigate(if self.armed { Page::Editor } else { Page::Home });
        self.open = true;
    }

    pub fn reset_world(&mut self, epoch: Option<NativeWorldEpoch>) {
        let hide_guidance = self.hide_guidance;
        *self = Self {
            epoch,
            hide_guidance,
            close: true,
            ..Self::default()
        };
    }

    pub fn post(&mut self, result: Result<String, String>) {
        self.message = result.unwrap_or_else(|message| message);
    }

    pub fn queue(&mut self, request: Request) {
        if self.owner.is_none() {
            self.message = "Open a local Creative Overworld with commands enabled.".into();
        } else if self.request.is_none() {
            self.request = Some(request);
            self.message = "Working…".into();
        }
    }

    pub fn navigate(&mut self, page: Page) {
        self.page = page;
        self.offset = 0;
        self.focus = None;
    }

    pub fn tick(&mut self, host: &mut dyn Host) {
        if std::mem::take(&mut self.close) {
            host.mod_screen_close(ID);
        }
        if self.open && host.playing() {
            self.open = false;
            host.mod_screen_open(ID);
        }
    }

    fn rows(&self) -> Vec<Row> {
        use Page::*;
        match self.page {
            Home => [Courses, Editor, Training, Replays, Settings]
                .map(|page| Row::button(page.title(), Action::Page(page)))
                .into(),
            Courses => {
                let mut rows = vec![
                    Row::button("Refresh library", Action::Request(Request::Library)),
                    Row::label("Import by placing M1 JSON in courses/_imports."),
                ];
                if let Some(entry) = &self.loaded {
                    rows.push(Row::label(format!("Last loaded  {}", entry.name)));
                }
                rows.extend(self.entries.iter().map(|entry| {
                    Row::button(
                        format!("{}  |  {}", entry.source.label(), entry.name),
                        Action::Course(entry.clone()),
                    )
                }));
                rows
            }
            Course => self.course_rows(),
            Editor => self.editor_rows(),
            Objective => {
                let i = self.objective.to_string();
                let control =
                    |label, verb| Row::button(label, Action::Request(Request::author(&[verb, &i])));
                vec![
                    Row::label(format!(
                        "Objective {}  {:?}",
                        self.objective + 1,
                        self.draft.route.get(self.objective)
                    )),
                    control("Move earlier", "studio-up"),
                    control("Move later", "studio-down"),
                    control("Remove", "studio-remove"),
                ]
            }
            Save => vec![
                Row::label("Type a new name using lowercase letters, digits, - or _."),
                Row::label(format!("Name  {}_", self.name)),
                Row::button(
                    if self.copy.is_some() {
                        "Write copy"
                    } else {
                        "Save course"
                    },
                    Action::Save,
                ),
            ],
            Confirm => self
                .confirm
                .as_ref()
                .map_or_else(Vec::new, |(label, request, _)| {
                    vec![
                        Row::label(label.clone()),
                        Row::button("Confirm", Action::Request(request.clone())),
                    ]
                }),
            Training => vec![Row::label("Standard custom training (M9a)")],
            Replays => vec![Row::label("Browse runs and choose an episode.")],
            Settings => vec![
                Row::label("Change the Studio key in Options > Mods."),
                Row::label("New world > World > Superflat > Customize > Presets"),
                Row::label("Void Parkour World has a small stone staging pad."),
                Row::label("Sandstone Workshop has a sandstone staging pad."),
                Row::label("Both pads are at X/Z -42 to -38. Build away from them."),
                Row::button(
                    if self.hide_guidance {
                        "Show editor guidance"
                    } else {
                        "Hide editor guidance"
                    },
                    Action::ToggleGuidance,
                ),
            ],
        }
    }

    fn course_rows(&self) -> Vec<Row> {
        let Some(detail) = &self.detail else {
            return vec![Row::label("Reading course definition…")];
        };
        let entry = &detail.entry;
        let course = &detail.course;
        let (min, max) = crate::parkour_library::draft(course, (-64, 384))
            .ok()
            .and_then(|draft| draft.pos1.zip(draft.pos2))
            .unwrap_or_default();
        let [x, y, z] = course.spawn.position;
        let goal = crate::parkour_library::cell(course.goal.min);
        let count = course.route.as_ref().map_or(0, |route| route.targets.len());
        let mut rows = vec![
            Row::label(format!(
                "{}  |  {}  |  {} blocks",
                entry.source.label(),
                entry.name,
                course.blocks.len()
            )),
            Row::label(format!(
                "Start  [{x:.2}, {y:.2}, {z:.2}]  |  Finish  {goal:?}"
            )),
            Row::label(format!("{count} intermediate objectives")),
            Row::label(format!("Destination  {min:?} to {max:?}")),
            Row::button(
                "Load into World / Edit",
                Action::Confirm(
                    "Place missing blocks at this destination and replace the editor draft?".into(),
                    Request::Load(entry.clone(), detail.digest.clone()),
                ),
            ),
            Row::button(
                "Duplicate in My Courses",
                Action::Copy(entry.clone(), false),
            ),
            Row::button("Export a file copy", Action::Copy(entry.clone(), true)),
        ];
        if entry.source == Source::Owned {
            rows.push(Row::button(
                "Remove from My Courses",
                Action::Confirm(
                    "Move this saved course to a recoverable backup?".into(),
                    Request::Delete(entry.clone(), detail.digest.clone()),
                ),
            ));
        }
        rows
    }

    fn editor_rows(&self) -> Vec<Row> {
        let command =
            |label, words: &[&str]| Row::button(label, Action::Request(Request::author(words)));
        if self.owner.is_none() {
            return vec![Row::label(
                "Open a local Creative Overworld with commands enabled.",
            )];
        }
        let draft = &self.draft;
        let mut rows = vec![Row::label(draft.guidance())];
        if let Ok(region) = draft.region((-64, 384)) {
            let [x, y, z] = region.dimensions();
            rows.push(Row::label(format!(
                "Bounds {x} × {y} × {z}  |  {} cells",
                x * y * z
            )));
        }
        rows.push(command("Set pos1 at your feet", &["pos1"]));
        rows.push(command("Set pos2 at your feet", &["pos2"]));
        if let Some(a) = draft.pos1 {
            rows.push(Row::label(format!("Pos1  {a:?}")));
        }
        if let Some(b) = draft.pos2 {
            rows.push(Row::label(format!("Pos2  {b:?}")));
        }
        if draft.step() != Step::Region {
            rows.push(Row::button(
                "Return to world with wand capture",
                Action::Arm,
            ));
            rows.push(Row::label("Hold a stick. Other tools build normally."));
        }
        if let Some(start) = draft.start_cell() {
            rows.push(Row::label(format!("Start  {start:?}")));
            rows.push(Row::button(
                "Change start",
                Action::PickMode("studio-start"),
            ));
        }
        if let Some(goal) = draft.goal {
            rows.push(Row::label(format!(
                "Finish  {goal:?}  |  {} objectives",
                draft.route.len()
            )));
            rows.push(command("Validate course preview", &["studio-preview"]));
            rows.push(Row::button("Save / Export", Action::Page(Page::Save)));
            rows.push(Row::button(
                "Change finish",
                Action::PickMode("studio-finish"),
            ));
            rows.push(Row::button(
                "Resume adding objectives",
                Action::Confirm(
                    "Clear the finish and continue adding objectives?".into(),
                    Request::author(&["studio-extend"]),
                ),
            ));
        }
        if !draft.route.is_empty() {
            rows.push(command("Undo last objective", &["studio-undo"]));
            rows.push(Row::button(
                "Clear route",
                Action::Confirm(
                    "Remove all intermediate objectives?".into(),
                    Request::author(&["route", "clear"]),
                ),
            ));
        }
        rows.push(Row::button(
            "Restart selection",
            Action::Confirm(
                "Discard this draft and start over?".into(),
                Request::author(&["clear"]),
            ),
        ));
        if self.armed {
            rows.push(Row::button("Cancel editing mode", Action::CancelEditing));
        }
        rows.extend(draft.route.iter().enumerate().map(|(i, cell)| {
            Row::button(
                format!("Objective {}  {cell:?}", i + 1),
                Action::Objective(i),
            )
        }));
        rows
    }

    pub fn type_char(&mut self, c: char) -> Flow {
        if self.page == Page::Save
            && self.name.len() < 64
            && (c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '_'))
        {
            self.name.push(c);
        }
        Flow::Cancel
    }

    pub fn owns(host: &dyn Host, id: &str) -> bool {
        id == "mod" && host.mod_screen() == Some(ID)
    }

    pub fn render(&self, host: &dyn Host, event: &mut ScreenRenderPostEvent<'_>) {
        let layout = Layout::new(event.batch.width, event.batch.height);
        let [x, y, w, h] = layout.panel;
        host.fill(
            event.batch,
            [0.0, 0.0, event.batch.width, event.batch.height],
            0x65000000,
        );
        host.fill(event.batch, layout.panel, 0xff111317);
        host.fill(
            event.batch,
            [x + 1.0, y + 1.0, w - 2.0, h - 2.0],
            0xf02a2d32,
        );
        host.text(
            event.batch,
            self.page.title(),
            [x + 10.0, y + 8.0],
            0xffffff,
            true,
        );
        let widgets = self.widgets(layout);
        for (index, widget) in widgets.iter().enumerate() {
            let focused = self.focus == Some(index) || widget.contains(event.screen.mouse);
            widget.draw(host, event.batch, focused);
        }
        let status = if self.message.is_empty() {
            "Tab / arrows to focus   Enter to select   Esc to go back"
        } else {
            &self.message
        };
        draw_label(
            host,
            event.batch,
            status,
            [x + 10.0, y + h - 38.0, w - 20.0, 10.0],
            0xd2dbdc,
        );
    }

    pub fn click(&mut self, event: &ScreenMouseButtonPressedPreEvent<'_>) -> Flow {
        if event.button == 0 {
            let [_, _, w, h] = event.screen.rect;
            if let Some(action) = self
                .widgets(Layout::new(w, h))
                .into_iter()
                .filter(|widget| widget.contains(event.screen.mouse))
                .find_map(|widget| widget.row.action)
            {
                self.activate(action);
            }
        }
        Flow::Cancel
    }

    pub fn key(&mut self, event: &ScreenKeyPressedPreEvent<'_>) -> Flow {
        if !event.repeat {
            let [_, _, w, h] = event.screen.rect;
            let widgets = self.widgets(Layout::new(w, h));
            self.key_action(event.key, event.modifiers & 1 != 0, &widgets);
        }
        Flow::Cancel
    }

    fn key_action(&mut self, key: &str, shift: bool, widgets: &[Widget]) {
        match key {
            "key.keyboard.escape" => self.activate(Action::Back),
            "key.keyboard.backspace" if self.page == Page::Save => {
                self.name.pop();
            }
            "key.keyboard.enter" | "key.keyboard.keypad.enter" | "key.keyboard.space" => {
                if let Some(action) = self
                    .focus
                    .and_then(|i| widgets.get(i))
                    .and_then(|widget| widget.row.action.clone())
                {
                    self.activate(action);
                }
            }
            "key.keyboard.tab" | "key.keyboard.up" | "key.keyboard.down" => {
                let focusable = widgets
                    .iter()
                    .enumerate()
                    .filter_map(|(index, widget)| widget.row.action.as_ref().map(|_| index))
                    .collect::<Vec<_>>();
                if !focusable.is_empty() {
                    let step = if shift || key == "key.keyboard.up" {
                        -1
                    } else {
                        1
                    };
                    let current = self
                        .focus
                        .and_then(|focus| focusable.iter().position(|&i| i == focus));
                    let next = match current {
                        Some(i) => {
                            (i as isize + step).rem_euclid(focusable.len() as isize) as usize
                        }
                        None if step < 0 => focusable.len() - 1,
                        None => 0,
                    };
                    self.focus = Some(focusable[next]);
                }
            }
            _ => {}
        }
    }

    fn activate(&mut self, action: Action) {
        match action {
            Action::Page(page) => {
                self.navigate(page);
                if page == Page::Courses {
                    self.queue(Request::Library);
                }
                if page == Page::Save {
                    self.copy = None;
                    self.name.clear();
                }
            }
            Action::Back if self.page == Page::Home => self.close = true,
            Action::Back if self.page == Page::Confirm => {
                let parent = self
                    .confirm
                    .take()
                    .map_or(Page::Editor, |(_, _, parent)| parent);
                self.navigate(parent);
            }
            Action::Back if self.page == Page::Course => self.navigate(Page::Courses),
            Action::Back if self.page == Page::Save && self.copy.is_some() => {
                self.copy = None;
                self.navigate(Page::Course);
            }
            Action::Back if matches!(self.page, Page::Objective | Page::Save) => {
                self.navigate(Page::Editor)
            }
            Action::Back => self.navigate(Page::Home),
            Action::Previous => {
                self.offset = self.offset.saturating_sub(1);
                self.focus = None;
            }
            Action::Next => {
                self.offset += 1;
                self.focus = None;
            }
            Action::ToggleGuidance => self.hide_guidance = !self.hide_guidance,
            Action::Arm => {
                if self.owner.is_some() {
                    self.armed = true;
                    self.close = true;
                }
            }
            Action::CancelEditing => self.armed = false,
            Action::PickMode(mode) => {
                self.queue(Request::author(&[mode]));
                self.activate(Action::Arm);
            }
            Action::Confirm(label, request) => {
                self.confirm = Some((label, request, self.page));
                self.navigate(Page::Confirm);
            }
            Action::Request(request) => {
                if self.page == Page::Confirm {
                    self.activate(Action::Back);
                }
                if self.page == Page::Objective {
                    self.navigate(Page::Editor);
                }
                self.queue(request);
            }
            Action::Objective(index) => {
                self.objective = index;
                self.navigate(Page::Objective);
            }
            Action::Course(entry) => {
                self.detail = None;
                self.navigate(Page::Course);
                self.queue(Request::Inspect(entry));
            }
            Action::Copy(entry, export) => {
                self.name.clear();
                self.copy = Some((entry, export));
                self.navigate(Page::Save);
            }
            Action::Save => {
                if let Err(error) = crate::authoring::validate_name(&self.name) {
                    self.post(Err(error));
                } else if let Some((entry, export)) = self.copy.take() {
                    self.queue(Request::Copy(entry, self.name.clone(), export));
                    self.navigate(Page::Course);
                } else {
                    self.queue(Request::author(&["export", &self.name]));
                    self.navigate(Page::Editor);
                }
            }
        }
    }

    fn widgets(&self, layout: Layout) -> Vec<Widget> {
        let [x, y, w, h] = layout.panel;
        let rows = self.rows();
        let offset = self.offset.min(rows.len().saturating_sub(layout.capacity));
        let mut widgets = rows
            .into_iter()
            .skip(offset)
            .take(layout.capacity + 1)
            .enumerate()
            .map(|(i, row)| Widget {
                row,
                rect: [x + 10.0, y + 23.0 + i as f32 * 20.0, w - 20.0, 18.0],
            })
            .collect::<Vec<_>>();
        let more = widgets.len() > layout.capacity;
        widgets.truncate(layout.capacity);
        let footer = y + h - 24.0;
        let column = (w - 24.0) / 3.0;
        for (index, (label, action, enabled)) in [
            ("Previous", Action::Previous, offset > 0),
            (
                if self.page == Page::Home {
                    "Close"
                } else {
                    "Back"
                },
                Action::Back,
                true,
            ),
            ("Next", Action::Next, more),
        ]
        .into_iter()
        .enumerate()
        {
            widgets.push(Widget {
                row: Row {
                    label: label.into(),
                    action: enabled.then_some(action),
                },
                rect: [
                    x + 10.0 + index as f32 * (column + 2.0),
                    footer,
                    column,
                    18.0,
                ],
            });
        }
        widgets
    }
}

struct Widget {
    row: Row,
    rect: [f32; 4],
}

impl Widget {
    fn contains(&self, [px, py]: [f32; 2]) -> bool {
        let [x, y, w, h] = self.rect;
        (x..x + w).contains(&px) && (y..y + h).contains(&py)
    }

    fn draw(&self, host: &dyn Host, batch: &mut HudBatch, focus: bool) {
        let enabled = self.row.action.is_some();
        if enabled {
            let sprite = if focus {
                "gui/sprites/widget/button_highlighted"
            } else {
                "gui/sprites/widget/button"
            };
            host.fill(
                batch,
                self.rect,
                if focus { 0xff64778d } else { 0xff484c54 },
            );
            host.gui_nine_slice(batch, sprite, self.rect, u32::MAX);
        }
        draw_label(
            host,
            batch,
            &self.row.label,
            self.rect,
            if enabled { 0xffffff } else { 0xa6b5bb },
        );
    }
}

fn draw_label(
    host: &dyn Host,
    batch: &mut HudBatch,
    text: &str,
    [x, y, w, h]: [f32; 4],
    color: u32,
) {
    let limit = w - 8.0;
    let mut label = text.lines().next().unwrap_or("").to_owned();
    if host.text_width(&label) > limit {
        while !label.is_empty() && host.text_width(&format!("{label}…")) > limit {
            label.pop();
        }
        label.push('…');
    }
    host.text(batch, &label, [x + 4.0, y + (h - 8.0) / 2.0], color, true);
}

#[derive(Clone, Copy)]
struct Layout {
    panel: [f32; 4],
    capacity: usize,
}

impl Layout {
    fn new(width: f32, height: f32) -> Self {
        let w = (width - 12.0).clamp(1.0, 348.0);
        let h = (height - 12.0).clamp(1.0, 330.0);
        Self {
            panel: [(width - w) / 2.0, (height - h) / 2.0, w, h],
            capacity: ((h - 64.0) / 20.0).max(0.0) as usize,
        }
    }
}

#[cfg(test)]
mod m8_studio_tests {
    use super::*;

    #[test]
    fn layout_and_keyboard_navigation_at_audit_sizes() {
        for [w, h] in [
            [800, 540],
            [960, 640],
            [1280, 720],
            [1600, 1080],
            [1920, 1280],
            [2560, 1440],
        ] {
            let batch = HudBatch::new([w, h]);
            let layout = Layout::new(batch.width, batch.height);
            let mut studio = Studio::default();
            let widgets = studio.widgets(layout);
            for (i, widget) in widgets.iter().enumerate() {
                let [x, y, w, h] = widget.rect;
                assert!(x >= 0.0 && y >= 0.0 && x + w <= batch.width && y + h <= batch.height);
                assert!(widgets.iter().skip(i + 1).all(|other| {
                    let [ox, oy, ow, oh] = other.rect;
                    x >= ox + ow || ox >= x + w || y >= oy + oh || oy >= y + h
                }));
            }
            studio.key_action("key.keyboard.tab", false, &widgets);
            studio.key_action("key.keyboard.enter", false, &widgets);
            assert_eq!(studio.page, Page::Courses);
            studio.key_action("key.keyboard.escape", false, &[]);
            assert_eq!(studio.page, Page::Home);
            studio.key_action("key.keyboard.escape", false, &[]);
            assert!(studio.close);
        }
    }
}
