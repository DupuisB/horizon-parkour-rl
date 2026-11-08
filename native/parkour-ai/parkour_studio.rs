use crate::{
    authoring::Cell,
    parkour_library::{Detail, Entry, Source},
    run_browser::StudioRun,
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
    TrainingCourse,
    Replays,
    Run,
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
            Self::TrainingCourse => "Choose a Training Course",
            Self::Replays => "Replays & Ghosts",
            Self::Run => "Archived Episodes",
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
    ToggleGuidance,
    ToggleMarkers,
    Arm,
    CancelEditing,
    PickMode(&'static str),
    Request(Request),
    Confirm(String, Request),
    Objective(usize),
    Course(Entry),
    Copy(Entry, bool),
    TrainCourse,
    ChooseTrainingCourse(Entry),
    CycleDuration,
    Profile(Profile),
    BrowseCourseReplays,
    WorldPreview,
    Watch,
    Run(String),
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
    Train(Vec<String>),
    Start(Entry, String, Profile, u64),
    Replay(&'static str, Vec<String>),
    Playback(&'static str),
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Profile {
    #[default]
    M9a,
    Route,
    Legacy,
}

const DURATIONS: [u64; 4] = [30, 60, 180, 600];

impl Request {
    pub fn requires_creative(&self) -> bool {
        !matches!(
            self,
            Self::Library | Self::Inspect(_) | Self::Replay(..) | Self::Playback(_)
        )
    }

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
    pub hide_markers: bool,
    settings_loaded: bool,
    settings_dirty: bool,
    pub message: String,
    pub epoch: Option<NativeWorldEpoch>,
    pub owner: Option<u128>,
    pub creative: bool,
    pub draft: Draft,
    pub entries: Vec<Entry>,
    pub runs: Vec<StudioRun>,
    pub world_name: Option<String>,
    pub live_status: Vec<String>,
    pub training_status: Vec<String>,
    pub replay_status: Vec<String>,
    profile: Profile,
    duration: usize,
    run: Option<String>,
    replay_filter: Option<String>,
    pub detail: Option<Arc<Detail>>,
    pub loaded: Option<Entry>,
    pub placed: std::collections::HashSet<Cell>,
    pub preview_destination: bool,
    copy: Option<(Entry, bool)>,
    pub armed: bool,
    pub request: Option<Request>,
    name: String,
    objective: usize,
    confirm: Option<(String, Request, Page)>,
    open: bool,
    close: bool,
    offset: usize,
    drag: Option<f32>,
    wheel: f64,
    focus: Option<usize>,
}

impl Studio {
    pub fn request_open(&mut self) {
        let page = if std::mem::take(&mut self.preview_destination) {
            Page::Course
        } else {
            Page::Home
        };
        self.navigate(page);
        self.open = true;
    }

    pub fn reset_world(&mut self, epoch: Option<NativeWorldEpoch>) {
        let (hide_guidance, hide_markers, settings_loaded, settings_dirty) = (
            self.hide_guidance,
            self.hide_markers,
            self.settings_loaded,
            self.settings_dirty,
        );
        *self = Self {
            epoch,
            armed: epoch.is_some(),
            hide_guidance,
            hide_markers,
            settings_loaded,
            settings_dirty,
            close: true,
            ..Self::default()
        };
    }

    pub fn post(&mut self, result: Result<String, String>) {
        self.message = result.unwrap_or_else(|message| message);
    }

    pub fn queue(&mut self, request: Request) {
        if self.owner.is_none() {
            self.message =
                "Open a local Creative or Spectator Overworld with commands enabled.".into();
        } else if !self.creative && request.requires_creative() {
            self.message = "Switch to Creative for this action.".into();
        } else if self.request.is_none() {
            self.request = Some(request);
            self.message = "Working…".into();
        }
    }

    pub fn open_editor(&mut self) {
        self.navigate(Page::Editor);
        self.open = true;
    }

    pub fn confirm_restart(&mut self, target: Cell) {
        self.open_editor();
        self.activate(Action::Confirm(
            format!("Replace the unsaved draft and start at {target:?}?"),
            Request::Pick(Click::Restart, Some(target)),
        ));
    }

    pub fn navigate(&mut self, page: Page) {
        self.page = page;
        self.offset = 0;
        self.drag = None;
        self.wheel = 0.0;
        self.focus = None;
    }

    pub fn tick(&mut self, host: &mut dyn Host) {
        if !host.window() {
            return;
        }
        if !self.settings_loaded {
            self.hide_guidance = host.setting(ID, "hide-guidance").as_deref() == Some("true");
            self.hide_markers = host.setting(ID, "hide-markers").as_deref() == Some("true");
            self.settings_loaded = true;
        }
        if std::mem::take(&mut self.settings_dirty) {
            host.set_setting(
                ID,
                "hide-guidance",
                if self.hide_guidance { "true" } else { "false" },
            );
            host.set_setting(
                ID,
                "hide-markers",
                if self.hide_markers { "true" } else { "false" },
            );
        }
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
            Home => self.home_rows(),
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
            Training => self.training_rows(),
            TrainingCourse => self
                .entries
                .iter()
                .map(|entry| {
                    Row::button(
                        format!("{}  |  {}", entry.source.label(), entry.name),
                        Action::ChooseTrainingCourse(entry.clone()),
                    )
                })
                .collect(),
            Replays => self.replay_rows(),
            Run => self.run_rows(),
            Settings => vec![
                Row::label("Change the Studio key in Options > Mods."),
                Row::label("New world > World > Superflat > Customize > Presets"),
                Row::label("Void Parkour World has a small stone staging pad."),
                Row::label("Sandstone Workshop has a sandstone staging pad."),
                Row::button(
                    if self.hide_guidance {
                        "Show editor guidance"
                    } else {
                        "Hide editor guidance"
                    },
                    Action::ToggleGuidance,
                ),
                Row::button(
                    if self.hide_markers {
                        "Show world markers"
                    } else {
                        "Hide world markers"
                    },
                    Action::ToggleMarkers,
                ),
            ],
        }
    }

    fn home_rows(&self) -> Vec<Row> {
        let world = self.world_name.as_deref().unwrap_or("No local save");
        let course = self
            .loaded
            .as_ref()
            .map_or("None", |entry| entry.name.as_str());
        let draft = match self.draft.step() {
            Step::Region | Step::WaitingForStart => "Waiting for a start",
            Step::AddingObjectives => "Route in progress",
            Step::CourseComplete if self.draft.dirty => "Ready to save",
            Step::CourseComplete => "Ready to edit",
        };
        let mut rows = vec![
            Row::label(format!("World   {world}")),
            Row::label(format!("Loaded course   {course}")),
            Row::label(format!(
                "Editor   {draft}  |  {} objectives",
                self.draft.route.len()
            )),
        ];
        if self.live_status.is_empty() {
            rows.push(Row::label("Training   No associated run"));
        } else {
            rows.extend(self.live_status.iter().map(Row::label));
        }
        rows
    }

    fn course_rows(&self) -> Vec<Row> {
        let Some(detail) = &self.detail else {
            return vec![Row::label(if self.request.is_some() {
                "Reading course definition…"
            } else {
                "Select a valid course from My Courses."
            })];
        };
        let entry = &detail.entry;
        let course = &detail.course;
        let bounds = detail
            .destination
            .as_ref()
            .ok()
            .and_then(|draft| draft.pos1.zip(draft.pos2));
        let destination = match bounds {
            Some((min, max)) => format!("Destination  {min:?} to {max:?}"),
            None => "Course exceeds Studio placement bounds.".into(),
        };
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
            Row::label(destination),
            Row {
                label: "Preview destination in world".into(),
                action: bounds.map(|_| Action::WorldPreview),
            },
            Row {
                label: "Load into World / Edit".into(),
                action: bounds.map(|_| {
                    Action::Confirm(
                        "Place missing blocks here and replace the editor draft?".into(),
                        Request::Load(entry.clone(), detail.digest.clone()),
                    )
                }),
            },
            Row::button(
                "Duplicate in My Courses",
                Action::Copy(entry.clone(), false),
            ),
            Row::button("Export a file copy", Action::Copy(entry.clone(), true)),
            Row::button("Train this course", Action::TrainCourse),
            Row::button("View course replays", Action::BrowseCourseReplays),
        ];
        let runs = self
            .runs
            .iter()
            .filter(|run| run.course == entry.name)
            .count();
        rows.insert(
            3,
            Row::label(format!("Indexed runs for this course ID  {runs}")),
        );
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

    fn training_rows(&self) -> Vec<Row> {
        let mut rows = vec![
            Row::button("Choose course", Action::Page(Page::TrainingCourse)),
            Row::button(
                "Refresh training status",
                Action::Request(Request::Train(vec!["status".into()])),
            ),
            Row::button(
                "Stop this save's worker",
                Action::Confirm(
                    "Request a cooperative stop for the worker owned by this save?".into(),
                    Request::Train(vec!["stop".into()]),
                ),
            ),
        ];
        rows.extend(self.training_status.iter().map(Row::label));
        let Some(detail) = &self.detail else {
            return rows;
        };
        let route = detail.course.route.is_some();
        let legacy = detail.entry.source == Source::BuiltIn && detail.entry.name == "six-jump";
        rows.push(Row::label(format!(
            "Selected course  {}",
            detail.entry.name
        )));
        for (profile, label, enabled) in [
            (Profile::M9a, "Standard custom training (M9a)", true),
            (Profile::Route, "Classic six-jump-style route", route),
            (Profile::Legacy, "Original six-jump smoke preset", legacy),
        ] {
            rows.push(Row {
                label: format!(
                    "{}{}",
                    if profile == self.profile { "> " } else { "" },
                    label
                ),
                action: enabled.then_some(Action::Profile(profile)),
            });
        }
        let (action, obs, reward) = match self.profile {
            Profile::M9a => (5, 4, "m1_goal_distance_v4"),
            Profile::Route => (3, 2, "m1_ordered_route_v1"),
            Profile::Legacy => (3, 2, "six_jump_route_v1"),
        };
        rows.push(Row::label(format!(
            "Action v{action}  |  Observation v{obs}"
        )));
        rows.push(Row::label(format!("Reward  {reward}")));
        let seconds = if self.profile == Profile::Legacy {
            60
        } else {
            DURATIONS[self.duration]
        };
        rows.push(Row {
            label: format!("Duration  {seconds}s"),
            action: (self.profile != Profile::Legacy).then_some(Action::CycleDuration),
        });
        rows.push(Row::button(
            "Start fresh run",
            Action::Confirm(
                format!("Start a fresh {seconds}s run on {}?", detail.entry.name),
                Request::Start(
                    detail.entry.clone(),
                    detail.digest.clone(),
                    self.profile,
                    seconds,
                ),
            ),
        ));
        rows.push(Row::button(
            "Open run archive & replays",
            Action::BrowseCourseReplays,
        ));
        rows
    }

    fn replay_rows(&self) -> Vec<Row> {
        let replay = |label, group, args: &[&str]| {
            Row::button(
                label,
                Action::Request(Request::Replay(
                    group,
                    args.iter().map(|s| (*s).into()).collect(),
                )),
            )
        };
        let control =
            |label, action| Row::button(label, Action::Request(Request::Playback(action)));
        let mut rows = vec![
            Row::button("Watch in world", Action::Watch),
            replay("Best from this save", "best", &["loop"]),
            replay("Latest from this save", "latest", &["loop"]),
            replay("Latest swarm", "latest", &["swarm", "loop"]),
            control("Pause", "pause"),
            control("Play / Resume", "play"),
            control("Step one tick", "step"),
            control("Reset replay", "reset"),
            control("Clear ghosts", "stop"),
            control("Show playback status", "status"),
            replay("Refresh archived runs", "runs", &["refresh"]),
        ];
        rows.extend(self.replay_status.iter().map(Row::label));
        if let Some(course) = &self.replay_filter {
            rows.push(Row::label(format!("Showing indexed runs for {course}")));
        }
        let mut archived = self
            .runs
            .iter()
            .filter(|run| {
                self.replay_filter
                    .as_ref()
                    .is_none_or(|course| &run.course == course)
            })
            .peekable();
        if archived.peek().is_none() {
            rows.push(Row::label("No indexed runs available here."));
        }
        rows.extend(archived.map(|run| {
            Row::button(
                format!("{}  |  {}  |  {}", run.course, run.id, run.status),
                Action::Run(run.id.clone()),
            )
        }));
        rows
    }

    fn run_rows(&self) -> Vec<Row> {
        let Some(run) = self
            .runs
            .iter()
            .find(|run| Some(&run.id) == self.run.as_ref())
        else {
            return vec![Row::label("This run is unavailable. Refresh the archive.")];
        };
        let mut rows = vec![
            Row::label(format!("{}  |  {}", run.course, run.id)),
            Row::button("Watch in world", Action::Watch),
        ];
        if run.snapshots.is_empty() {
            rows.push(Row::label("No retained episodes."));
        }
        rows.extend(run.snapshots.iter().map(|snapshot| {
            Row::button(
                format!(
                    "{:?}  |  Step {}  |  {}",
                    snapshot.outcome, snapshot.ticks, snapshot.id
                ),
                Action::Request(Request::Replay(
                    "runs",
                    vec!["play".into(), run.id.clone(), snapshot.id.clone()],
                )),
            )
        }));
        rows
    }

    fn editor_rows(&self) -> Vec<Row> {
        let command =
            |label, words: &[&str]| Row::button(label, Action::Request(Request::author(words)));
        if !self.creative {
            return vec![Row::label("Switch to Creative to edit the course.")];
        }
        let draft = &self.draft;
        let mut rows = vec![
            Row::label("Hold a stick. Left-click a start, right-click objectives."),
            Row::label("Shift+left-click a finish or promote an objective."),
            Row::label("After finishing, Shift+left-click a new block to start over."),
            Row::button("Return to world with wand enabled", Action::Arm),
            Row::label(draft.guidance()),
        ];
        if let Ok(region) = draft.region((-64, 384)) {
            let (min, max) = region.bounds();
            let [x, y, z] = region.dimensions();
            rows.push(Row::label(format!(
                "Bounds {min:?} to {max:?}  |  {x} × {y} × {z}"
            )));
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
            rows.push(Row::button(
                "Disable stick wand for this session",
                Action::CancelEditing,
            ));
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
        if let Some(scroll) = self.scrollbar(layout) {
            host.fill(event.batch, scroll.track, 0xff17191d);
            host.fill(event.batch, scroll.thumb, 0xff7e9c9d);
        }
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
        let mut line = String::new();
        let mut row = 0;
        for word in status.split_whitespace() {
            if !line.is_empty() && host.text_width(&format!("{line} {word}")) > w - 28.0 {
                draw_label(
                    host,
                    event.batch,
                    &line,
                    [x + 10.0, y + h - 48.0 + row as f32 * 10.0, w - 20.0, 10.0],
                    0xd2dbdc,
                );
                row += 1;
                line.clear();
                if row == 2 {
                    break;
                }
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        if row < 2 {
            draw_label(
                host,
                event.batch,
                &line,
                [x + 10.0, y + h - 48.0 + row as f32 * 10.0, w - 20.0, 10.0],
                0xd2dbdc,
            );
        }
    }

    pub fn click(&mut self, event: &ScreenMouseButtonPressedPreEvent<'_>) -> Flow {
        if event.button == 0 {
            let [_, _, w, h] = event.screen.rect;
            let layout = Layout::new(w, h);
            let mouse = event.screen.mouse;
            self.drag = None;
            if let Some(scroll) = self.scrollbar(layout)
                && inside(scroll.track, mouse)
            {
                let grab = if inside(scroll.thumb, mouse) {
                    mouse[1] - scroll.thumb[1]
                } else {
                    scroll.thumb[3] / 2.0
                };
                self.drag = Some(grab);
                self.drag_scroll(layout, mouse[1]);
                return Flow::Cancel;
            }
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

    pub fn scroll(&mut self, rect: [f32; 4], amount: f64) {
        let [_, _, w, h] = rect;
        self.wheel -= amount * 3.0;
        let rows = self.wheel.trunc() as isize;
        self.wheel -= rows as f64;
        if rows != 0 {
            self.scroll_by(Layout::new(w, h), rows);
        }
    }

    pub fn drag_at(&mut self, rect: [f32; 4], y: f32) {
        let [_, _, w, h] = rect;
        self.drag_scroll(Layout::new(w, h), y);
    }

    pub fn end_drag(&mut self) {
        self.drag = None;
    }

    fn scroll_by(&mut self, layout: Layout, delta: isize) {
        let max = self.rows().len().saturating_sub(layout.capacity);
        self.offset = self.offset.min(max).saturating_add_signed(delta).min(max);
        self.focus = None;
    }

    fn drag_scroll(&mut self, layout: Layout, y: f32) {
        if let (Some(grab), Some(scroll)) = (self.drag, self.scrollbar(layout)) {
            let distance = scroll.track[3] - scroll.thumb[3];
            let ratio = ((y - scroll.track[1] - grab) / distance).clamp(0.0, 1.0);
            self.offset = (ratio * scroll.max as f32).round() as usize;
            self.focus = None;
        }
    }

    fn scrollbar(&self, layout: Layout) -> Option<Scrollbar> {
        let count = self.rows().len();
        let max = count.saturating_sub(layout.capacity);
        if max == 0 || layout.capacity == 0 {
            return None;
        }
        let [x, y, w, _] = layout.panel;
        let height = layout.capacity as f32 * 20.0 - 2.0;
        if height <= 8.0 {
            return None;
        }
        let thumb = (height * layout.capacity as f32 / count as f32).max(8.0);
        let top = y + 54.0;
        let left = x + w - 16.0;
        Some(Scrollbar {
            track: [left, top, 8.0, height],
            thumb: [
                left,
                top + (height - thumb) * self.offset.min(max) as f32 / max as f32,
                8.0,
                thumb,
            ],
            max,
        })
    }

    pub fn key(&mut self, event: &ScreenKeyPressedPreEvent<'_>) -> Flow {
        if !event.repeat {
            let [_, _, w, h] = event.screen.rect;
            let layout = Layout::new(w, h);
            match event.key {
                "key.keyboard.page.up" => self.scroll_by(layout, -(layout.capacity as isize)),
                "key.keyboard.page.down" => self.scroll_by(layout, layout.capacity as isize),
                _ => {}
            }
            let widgets = self.widgets(layout);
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
                match page {
                    Page::Courses | Page::TrainingCourse => self.queue(Request::Library),
                    Page::Training => self.queue(Request::Train(vec!["status".into()])),
                    Page::Replays => {
                        self.replay_filter = None;
                        self.queue(Request::Replay("runs", vec!["refresh".into()]));
                    }
                    _ => {}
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
            Action::Back if self.page == Page::Run => self.navigate(Page::Replays),
            Action::Back if self.page == Page::TrainingCourse => self.navigate(Page::Training),
            Action::Back if self.page == Page::Course => self.navigate(Page::Courses),
            Action::Back if self.page == Page::Save && self.copy.is_some() => {
                self.copy = None;
                self.navigate(Page::Course);
            }
            Action::Back if matches!(self.page, Page::Objective | Page::Save) => {
                self.navigate(Page::Editor)
            }
            Action::Back => self.navigate(Page::Home),
            Action::ToggleGuidance => {
                self.hide_guidance = !self.hide_guidance;
                self.settings_dirty = true;
            }
            Action::ToggleMarkers => {
                self.hide_markers = !self.hide_markers;
                self.settings_dirty = true;
            }
            Action::Arm => {
                if self.creative {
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
            Action::Watch => self.close = true,
            Action::WorldPreview => {
                self.preview_destination = true;
                self.close = true;
            }
            Action::TrainCourse => {
                self.profile = Profile::default();
                self.navigate(Page::Training);
                self.queue(Request::Train(vec!["status".into()]));
            }
            Action::ChooseTrainingCourse(entry) => {
                self.profile = Profile::default();
                self.detail = None;
                self.navigate(Page::Training);
                self.queue(Request::Inspect(entry));
            }
            Action::CycleDuration => self.duration = (self.duration + 1) % DURATIONS.len(),
            Action::Profile(profile) => self.profile = profile,
            Action::BrowseCourseReplays => {
                self.replay_filter = self.detail.as_ref().map(|detail| detail.entry.name.clone());
                self.navigate(Page::Replays);
                self.queue(Request::Replay("runs", vec!["refresh".into()]));
            }
            Action::Run(id) => {
                self.run = Some(id);
                self.navigate(Page::Run);
            }
            Action::Course(entry) => {
                self.profile = Profile::default();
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
        let tabs = [
            ("Home", Page::Home),
            ("Courses", Page::Courses),
            ("Editor", Page::Editor),
            ("Training", Page::Training),
            ("Replays", Page::Replays),
            ("Settings", Page::Settings),
        ];
        let tab_width = (w - 20.0) / tabs.len() as f32;
        let mut widgets = tabs
            .into_iter()
            .enumerate()
            .map(|(i, (label, page))| Widget {
                row: Row::button(label, Action::Page(page)),
                rect: [
                    x + 10.0 + i as f32 * tab_width,
                    y + 22.0,
                    tab_width - 2.0,
                    19.0,
                ],
                selected: self.active_tab() == page,
            })
            .collect::<Vec<_>>();
        widgets.extend(
            rows.into_iter()
                .skip(offset)
                .take(layout.capacity)
                .enumerate()
                .map(|(i, row)| Widget {
                    row,
                    rect: [x + 10.0, y + 54.0 + i as f32 * 20.0, w - 34.0, 18.0],
                    selected: false,
                }),
        );
        widgets.push(Widget {
            row: Row::button(
                if self.page == Page::Home {
                    "Close"
                } else {
                    "Back"
                },
                Action::Back,
            ),
            rect: [x + w - 70.0, y + h - 24.0, 60.0, 18.0],
            selected: false,
        });
        widgets
    }

    fn active_tab(&self) -> Page {
        let page = if self.page == Page::Confirm {
            self.confirm
                .as_ref()
                .map_or(Page::Editor, |(_, _, page)| *page)
        } else {
            self.page
        };
        match page {
            Page::Course => Page::Courses,
            Page::TrainingCourse => Page::Training,
            Page::Run => Page::Replays,
            Page::Save if self.copy.is_some() => Page::Courses,
            Page::Save | Page::Objective => Page::Editor,
            page => page,
        }
    }
}

struct Scrollbar {
    track: [f32; 4],
    thumb: [f32; 4],
    max: usize,
}

fn inside([x, y, w, h]: [f32; 4], [px, py]: [f32; 2]) -> bool {
    (x..x + w).contains(&px) && (y..y + h).contains(&py)
}

struct Widget {
    row: Row,
    rect: [f32; 4],
    selected: bool,
}

impl Widget {
    fn contains(&self, [px, py]: [f32; 2]) -> bool {
        let [x, y, w, h] = self.rect;
        (x..x + w).contains(&px) && (y..y + h).contains(&py)
    }

    fn draw(&self, host: &dyn Host, batch: &mut HudBatch, focus: bool) {
        let focus = focus || self.selected;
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
        let w = (width - 12.0).clamp(1.0, 460.0);
        let h = (height - 12.0).clamp(1.0, 330.0);
        Self {
            panel: [(width - w) / 2.0, (height - h) / 2.0, w, h],
            capacity: ((h - 104.0) / 20.0).max(0.0) as usize,
        }
    }
}

#[cfg(test)]
mod m8_studio_tests {
    use super::*;

    #[test]
    fn training_start_and_stop_require_an_explicit_confirmation() {
        let mut studio = Studio {
            page: Page::Training,
            owner: Some(7),
            creative: true,
            ..Studio::default()
        };
        let entry = Entry {
            source: Source::BuiltIn,
            name: "six-jump".into(),
        };
        let start = Request::Start(entry, "preview-digest".into(), Profile::M9a, 30);
        studio.activate(Action::Confirm("Start?".into(), start.clone()));
        assert_eq!(studio.page, Page::Confirm);
        assert!(studio.request.is_none());
        studio.activate(Action::Back);
        assert_eq!(studio.page, Page::Training);
        assert!(studio.request.is_none());
        studio.activate(Action::Confirm("Start?".into(), start.clone()));
        studio.activate(Action::Request(start));
        assert!(matches!(
            studio.request.take(),
            Some(Request::Start(_, _, Profile::M9a, 30))
        ));
        let stop = Request::Train(vec!["stop".into()]);
        studio.activate(Action::Confirm("Stop?".into(), stop.clone()));
        assert!(studio.request.is_none());
        studio.activate(Action::Request(stop));
        assert!(matches!(studio.request.take(), Some(Request::Train(words)) if words == ["stop"]));
    }

    #[test]
    fn switching_worlds_clears_capture_draft_and_queued_work() {
        let mut studio = Studio {
            owner: Some(7),
            creative: true,
            epoch: Some(NativeWorldEpoch::new(1)),
            armed: true,
            hide_guidance: true,
            ..Studio::default()
        };
        studio.draft.pos1 = Some([0, 64, 0]);
        studio.queue(Request::author(&["pos2"]));
        assert!(studio.request.is_some());
        studio.reset_world(Some(NativeWorldEpoch::new(2)));
        assert!(studio.armed);
        assert!(studio.owner.is_none() && studio.request.is_none());
        assert_eq!(studio.draft, Draft::default());
        assert!(studio.hide_guidance);
    }

    #[test]
    fn spectator_can_queue_replays_and_course_previews() {
        let mut studio = Studio {
            owner: Some(7),
            ..Studio::default()
        };
        studio.queue(Request::Playback("play"));
        assert!(matches!(
            studio.request.take(),
            Some(Request::Playback("play"))
        ));
        studio.queue(Request::Library);
        assert!(matches!(studio.request.take(), Some(Request::Library)));
        studio.queue(Request::Pick(Click::Left, Some([0, 0, 0])));
        assert!(studio.request.is_none());
        studio.queue(Request::Train(vec!["stop".into()]));
        assert!(studio.request.is_none());
    }

    #[test]
    fn scroll_wheel_and_thumb_reach_the_end_of_the_list() {
        let mut studio = Studio {
            page: Page::Courses,
            ..Studio::default()
        };
        for i in 0..30 {
            studio.entries.push(Entry {
                source: Source::Owned,
                name: format!("course-{i}"),
            });
        }
        let rect = [0.0, 0.0, 400.0, 270.0];
        let layout = Layout::new(rect[2], rect[3]);
        let scroll = studio.scrollbar(layout).unwrap();
        studio.scroll(rect, -1.0);
        assert_eq!(studio.offset, 3);
        studio.drag = Some(scroll.thumb[3] / 2.0);
        studio.drag_at(rect, scroll.track[1] + scroll.track[3]);
        assert_eq!(studio.offset, scroll.max);
        assert!(
            studio
                .widgets(layout)
                .iter()
                .any(|w| w.row.label.contains("course-29"))
        );
        studio.end_drag();
        studio.scroll(rect, 100.0);
        assert_eq!(studio.offset, 0);
    }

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
