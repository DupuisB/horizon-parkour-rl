use crate::resolved_config::{RewardParameter, reward_parameters, valid_reward_coefficient};
use crate::{
    authoring::Cell,
    best_loop::{ReplayView, TrainingView},
    parkour_library::{Detail, Entry, PlacementTarget, Source},
    run_browser::StudioRun,
    studio_editor::{Click, Draft, Step},
    studio_profiles::{Component, Profile, Version},
};
use horizon_client::mod_api::{Host, NativeMod, NativeWorldEpoch};
use serde_json::Number;
use std::{collections::BTreeMap, sync::Arc};

#[path = "studio_editor_view.rs"]
mod editor_view;
#[path = "studio_run_view.rs"]
mod run_view;
#[path = "studio_widgets.rs"]
mod widgets;
use widgets::{Control, Row};

pub const ID: &str = "parkour-ai";
pub const KEY: &str = "studio";
pub const DEFAULT_KEY: &str = "key.keyboard.j";

pub fn mod_info() -> NativeMod {
    NativeMod {
        id: ID.into(),
        title: "Parkour Studio".into(),
        description: "Build courses, train agents and watch ghosts in a local world.".into(),
        keys: vec![[KEY.into(), "Open Parkour Studio".into(), DEFAULT_KEY.into()]],
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Page {
    #[default]
    Home,
    Import,
    Course,
    CourseActions,
    Editor,
    Training,
    TrainingCourse,
    TrainingMode,
    RewardSettings,
    RewardValue(&'static str),
    EnvironmentVersions,
    Version(Component),
    Combinations(Version),
    TrainingConfig,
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
            Self::Home => "Course library",
            Self::Import => "Import a course",
            Self::Course => "Course",
            Self::CourseActions => "Manage course",
            Self::Editor => "Course editor",
            Self::Training => "AI training",
            Self::TrainingCourse => "Choose a course",
            Self::TrainingMode => "Training mode",
            Self::RewardSettings => "Reward settings",
            Self::RewardValue(_) => "Edit reward",
            Self::EnvironmentVersions => "Environment versions",
            Self::Version(component) => component.title(),
            Self::Combinations(_) => "Compatible combinations",
            Self::TrainingConfig => "Effective run configuration",
            Self::Replays => "Replays",
            Self::Run => "Recorded attempts",
            Self::Settings => "Studio settings",
            Self::Objective => "Route objective",
            Self::Save => "Save a course",
            Self::Confirm => "Confirm action",
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
enum Action {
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
    WorldTraining,
    BackgroundTraining,
    ChooseTrainingCourse(Entry),
    CycleDuration,
    Profile(Profile),
    EditReward(&'static str),
    ApplyReward(&'static str),
    ResetRewards,
    ToggleAdvanced,
    BrowseCourseReplays,
    WorldPreview,
    Watch,
    Run(String),
    Save,
}

type RewardOverrides = BTreeMap<&'static str, Number>;

#[derive(Clone, PartialEq, Eq)]
pub enum Request {
    Author(Vec<String>),
    Pick(Click, Option<Cell>),
    Library,
    Inspect(Entry),
    ChoosePlacement(Entry, String, PlacementTarget),
    Load(Entry, String, Cell),
    Copy(Entry, String, bool),
    SaveDraft(String),
    Delete(Entry, String),
    Train(Vec<String>),
    Start(Entry, String, Profile, u64, RewardOverrides),
    Replay(&'static str, Vec<String>),
    Playback(&'static str),
}

const DURATIONS: [u64; 5] = [30, 60, 180, 600, 0];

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

    fn confirmation(&self) -> (&'static str, &'static str) {
        match self {
            Self::Load(..) => ("Place course in this world?", "Place course"),
            Self::Delete(..) => ("Remove saved course?", "Move to backup"),
            Self::Start(..) => ("Start AI training?", "Start run"),
            Self::Train(_) => ("Stop training?", "Request stop"),
            _ => ("Change the draft?", "Confirm change"),
        }
    }
}

#[derive(Default, Clone, Copy)]
enum Notice {
    #[default]
    Idle,
    Pending,
    Success,
    Error,
}

struct Location {
    page: Page,
    offset: usize,
    focus: Option<Action>,
}

#[derive(Default)]
pub struct Studio {
    pub page: Page,
    pub hide_guidance: bool,
    pub hide_markers: bool,
    settings_loaded: bool,
    settings_dirty: bool,
    pub message: String,
    notice: Notice,
    pub epoch: Option<NativeWorldEpoch>,
    pub owner: Option<u128>,
    pub creative: bool,
    pub draft: Draft,
    pub entries: Vec<Entry>,
    pub runs: Vec<StudioRun>,
    pub world_name: Option<String>,
    pub training_view: Option<TrainingView>,
    pub background_run: Option<TrainingView>,
    pub replay_view: Option<ReplayView>,
    pub training_status: Vec<String>,
    pub replay_status: Vec<String>,
    profile: Profile,
    reward_overrides: BTreeMap<&'static str, RewardOverrides>,
    reward_input: String,
    duration: usize,
    advanced: bool,
    training_save_wide: bool,
    training_inspect_background: bool,
    run: Option<String>,
    replay_filter: Option<String>,
    selected: Option<Entry>,
    pub detail: Option<Arc<Detail>>,
    pub loaded: Option<Entry>,
    pub placed: std::collections::HashSet<Cell>,
    pub preview_destination: bool,
    copy: Option<(Entry, bool)>,
    pub armed: bool,
    request: Option<Request>,
    handling_request: bool,
    name: String,
    saving: bool,
    objective: usize,
    confirm: Option<(String, Request)>,
    history: Vec<Location>,
    return_from_world: bool,
    load_library_on_open: bool,
    open: bool,
    close: bool,
    offset: usize,
    drag: Option<f32>,
    wheel: f64,
    focus: Option<Action>,
}

impl Studio {
    pub fn request_open(&mut self) {
        let returning = std::mem::take(&mut self.preview_destination)
            | std::mem::take(&mut self.return_from_world);
        if !returning {
            self.home();
        }
        self.load_library_on_open = self.page == Page::Home;
        self.open = true;
    }

    pub fn reset_world(&mut self, epoch: Option<NativeWorldEpoch>) {
        *self = Self {
            epoch,
            armed: epoch.is_some(),
            hide_guidance: self.hide_guidance,
            hide_markers: self.hide_markers,
            settings_loaded: self.settings_loaded,
            settings_dirty: self.settings_dirty,
            close: true,
            ..Self::default()
        };
    }

    pub fn post(&mut self, result: Result<String, String>) {
        self.notice = if result.is_ok() {
            Notice::Success
        } else {
            Notice::Error
        };
        self.message = result.unwrap_or_else(|message| message);
    }

    pub fn clear_notice(&mut self) {
        self.message.clear();
        self.notice = Notice::Idle;
    }

    pub fn working(&mut self, message: String) {
        self.notice = Notice::Pending;
        self.message = message;
    }

    pub fn finish_save(&mut self, result: Result<String, String>) {
        if std::mem::take(&mut self.saving) && result.is_ok() && self.page == Page::Save {
            self.back();
        }
        self.post(result);
    }

    fn busy(&self) -> bool {
        self.request.is_some() || self.handling_request
    }

    pub fn take_request(&mut self) -> Option<Request> {
        let request = self.request.take();
        self.handling_request = request.is_some();
        request
    }

    pub fn finish_request(&mut self) {
        self.handling_request = false;
    }

    pub fn course_inspected(&mut self, detail: Detail) {
        if self.selected.as_ref() == Some(&detail.entry) {
            self.detail = Some(Arc::new(detail));
        }
    }

    pub fn queue(&mut self, request: Request) {
        if self.owner.is_none() {
            self.post(Err("Open a local Overworld with commands enabled.".into()));
        } else if !self.creative && request.requires_creative() {
            self.post(Err("Switch to Creative for this action.".into()));
        } else if !self.busy() {
            self.notice = Notice::Pending;
            self.message = match request {
                Request::Library => "Reading the course library…",
                Request::Inspect(_) => "Checking the course file…",
                Request::ChoosePlacement(..) => "Checking space for the course…",
                Request::Load(..) => "Checking the destination and placing blocks…",
                _ => "Working…",
            }
            .into();
            self.saving |= matches!(request, Request::SaveDraft(_) | Request::Copy(..));
            self.request = Some(request);
        }
    }

    pub fn open_editor(&mut self) {
        if self.page != Page::Editor {
            self.home();
            self.go(Page::Editor);
        }
        self.return_from_world = false;
        self.open = true;
    }

    pub fn course_loaded(&mut self, detail: Detail) {
        self.selected = Some(detail.entry.clone());
        self.loaded = Some(detail.entry.clone());
        self.detail = Some(Arc::new(detail));
        self.go(Page::Editor);
    }

    pub fn course_removed(&mut self) {
        self.detail = None;
        self.selected = None;
        self.home();
    }

    pub fn confirm_restart(&mut self, target: Cell) {
        self.open_editor();
        self.activate(Action::Confirm(
            format!(
                "Discard unsaved markers and start at {}?",
                cell_label(target)
            ),
            Request::Pick(Click::Restart, Some(target)),
        ));
    }

    fn home(&mut self) {
        self.history.clear();
        self.navigate(Page::Home);
    }

    fn navigate(&mut self, page: Page) {
        self.page = page;
        self.offset = 0;
        self.drag = None;
        self.wheel = 0.0;
        self.focus = None;
        self.message.clear();
        self.notice = Notice::Idle;
    }

    fn go(&mut self, page: Page) {
        if self.page != page {
            self.history.push(Location {
                page: self.page,
                offset: self.offset,
                focus: self.focus.clone(),
            });
            self.navigate(page);
        }
    }

    fn back(&mut self) {
        self.confirm = None;
        if self.page == Page::Save {
            self.copy = None;
        }
        if let Some(location) = self.history.pop() {
            self.navigate(location.page);
            self.offset = location.offset;
            self.focus = location.focus;
        } else if self.page == Page::Home {
            self.close = true;
        } else {
            self.home();
        }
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
            self.load_library_on_open &= self.open;
        }
        if self.open && host.playing() {
            self.open = false;
            host.mod_screen_open(ID);
        }
        if self.load_library_on_open && self.owner.is_some() && !self.busy() {
            self.load_library_on_open = false;
            self.queue(Request::Library);
        }
    }

    pub fn owns(host: &dyn Host, id: &str) -> bool {
        id == "mod" && host.mod_screen() == Some(ID)
    }

    fn title(&self) -> &str {
        match self.page {
            Page::Course => self
                .selected_entry()
                .map_or("Course", |entry| course_name(entry)),
            Page::Confirm => self
                .confirm
                .as_ref()
                .map_or("Confirm action", |(_, req)| req.confirmation().0),
            Page::Save if self.copy.as_ref().is_some_and(|(_, export)| *export) => {
                "Export a file copy"
            }
            Page::Save if self.copy.is_some() => "Duplicate course",
            _ => self.page.title(),
        }
    }

    fn context(&self) -> &str {
        match self.page {
            Page::Home | Page::Import | Page::Course | Page::Settings => {
                self.world_name.as_deref().unwrap_or("Local world")
            }
            Page::Training if self.training_inspect_background => self
                .background_run
                .as_ref()
                .map_or("Background run", |run| run.course.as_str()),
            Page::Training if self.training_save_wide => {
                self.world_name.as_deref().unwrap_or("This save")
            }
            Page::Replays | Page::Run => self
                .replay_filter
                .as_deref()
                .unwrap_or("This save & archive"),
            Page::Editor | Page::Objective => self.world_name.as_deref().unwrap_or("This world"),
            _ => self
                .selected_entry()
                .map_or("This world", |entry| course_name(entry)),
        }
    }

    fn selected_entry(&self) -> Option<&Entry> {
        self.detail
            .as_ref()
            .map(|detail| &detail.entry)
            .or(self.selected.as_ref())
    }

    fn training_detail(&self) -> Option<&Detail> {
        if self.training_save_wide {
            None
        } else {
            self.detail.as_deref()
        }
    }

    fn reward_fields(&self) -> &'static [RewardParameter] {
        reward_parameters(self.profile.definition().reward)
    }

    fn selected_reward_overrides(&self) -> Option<&RewardOverrides> {
        self.reward_overrides.get(self.profile.0)
    }

    fn reward_value(&self, parameter: &RewardParameter) -> f64 {
        self.selected_reward_overrides()
            .and_then(|values| values.get(parameter.key))
            .and_then(Number::as_f64)
            .unwrap_or(parameter.default)
    }

    fn edited_reward_value(&self) -> Option<f64> {
        self.reward_input
            .replace(',', ".")
            .parse::<f64>()
            .ok()
            .filter(|&value| valid_reward_coefficient(value))
    }

    fn apply_reward(&mut self, key: &'static str) {
        let Some(parameter) = self.reward_fields().iter().find(|field| field.key == key) else {
            return;
        };
        let Some(value) = self.edited_reward_value() else {
            self.post(Err("Enter a nonnegative number.".into()));
            return;
        };
        let overrides = self.reward_overrides.entry(self.profile.0).or_default();
        if value == parameter.default {
            overrides.remove(key);
        } else {
            overrides.insert(key, Number::from_f64(value).expect("finite reward setting"));
        }
        self.back();
        self.post(Ok("Reward settings saved for the next run.".into()));
    }

    fn rows(&self) -> Vec<Row> {
        match self.page {
            Page::Home => self.library_rows(false),
            Page::Import => self.library_rows(true),
            Page::Course => self.course_rows(),
            Page::CourseActions => self.course_actions(),
            Page::Editor => self.editor_rows(),
            Page::Objective => self.objective_rows(),
            Page::Training => self.training_rows(),
            Page::TrainingMode => self.mode_rows(None),
            Page::RewardSettings => self.reward_settings_rows(),
            Page::RewardValue(key) => self.reward_value_rows(key),
            Page::EnvironmentVersions => self.environment_rows(),
            Page::Version(component) => self.version_choices(component),
            Page::Combinations(version) => self.mode_rows(Some(version)),
            Page::TrainingConfig => self.archived_config_rows(),
            Page::TrainingCourse if self.entries.is_empty() => {
                vec![Row::label("No courses found.")]
            }
            Page::TrainingCourse => self
                .entries
                .iter()
                .map(|entry| {
                    Row::entry(
                        course_name(entry),
                        entry.source.label(),
                        Action::ChooseTrainingCourse(entry.clone()),
                    )
                })
                .collect(),
            Page::Replays => self.replay_rows(),
            Page::Run => self.run_rows(),
            Page::Save => vec![
                Row::heading("Course name"),
                Row::field(format!("{}_", self.name)),
                Row::label("Lowercase a-z, 0-9, - or _."),
            ],
            Page::Confirm => self
                .confirm
                .as_ref()
                .map_or_else(Vec::new, |(label, request)| {
                    let mut rows = Vec::new();
                    if let Request::Load(entry, _, _) = request
                        && let Some((min, max)) = self
                            .detail
                            .as_ref()
                            .and_then(|detail| detail.destination.as_ref().ok())
                            .and_then(|draft| draft.pos1.zip(draft.pos2))
                    {
                        rows.push(Row::heading(course_name(entry)));
                        rows.push(Row::label(format!(
                            "{}  to  {}",
                            cell_label(min),
                            cell_label(max)
                        )));
                    }
                    if let Request::Start(entry, digest, profile, seconds, overrides) = request {
                        rows.extend(
                            self.start_config_rows(entry, digest, *profile, *seconds, overrides),
                        );
                    } else {
                        rows.push(Row::label(label));
                    }
                    rows
                }),
            Page::Settings => vec![
                Row::heading("In the world"),
                Row::button(
                    if self.hide_guidance {
                        "Editor guidance: off"
                    } else {
                        "Editor guidance: on"
                    },
                    Action::ToggleGuidance,
                ),
                Row::button(
                    if self.hide_markers {
                        "Course markers: off"
                    } else {
                        "Course markers: on"
                    },
                    Action::ToggleMarkers,
                ),
                Row::heading("Minecraft options"),
                Row::label("Shortcut: Options > Mods"),
                Row::label("Superflat: Void Parkour World, Sandstone Workshop"),
            ],
        }
    }

    fn primary(&self) -> Option<Control> {
        let control = match self.page {
            Page::Home if self.draft.start_cell().is_some() => {
                self.creative_control("Open editor", Action::Page(Page::Editor))
            }
            Page::Home => self.creative_control("New course", Action::Page(Page::Editor)),
            Page::Import => Control::new("Check for files", Action::Request(Request::Library)),
            Page::Course => {
                let detail = self.detail.as_ref()?;
                if detail.offset == [0; 3]
                    && self.loaded.as_ref() == Some(&detail.entry)
                    && detail.destination.as_ref().is_ok_and(|draft| {
                        self.draft.start_cell() == draft.start_cell()
                            && self.draft.goal == draft.goal
                    })
                {
                    self.creative_control("Open editor", Action::Page(Page::Editor))
                } else {
                    let label = if detail.offset != [0; 3] {
                        if self.draft.dirty {
                            "Save a new placed copy and replace the unsaved draft?"
                        } else {
                            "Place the course here and save a new copy in My Courses?"
                        }
                    } else if self.draft.dirty {
                        "Place the missing blocks and replace the unsaved draft?"
                    } else {
                        "Place missing course blocks here? Conflicting blocks will prevent placement."
                    };
                    if detail.destination.is_ok() {
                        self.creative_control(
                            "Load into world",
                            Action::Confirm(
                                label.into(),
                                Request::Load(
                                    detail.entry.clone(),
                                    detail.digest.clone(),
                                    detail.offset,
                                ),
                            ),
                        )
                    } else {
                        Control::disabled("Load into world")
                    }
                }
            }
            Page::Editor => return self.editor_primary(),
            Page::Training => return self.training_primary(),
            Page::RewardSettings => {
                if self
                    .selected_reward_overrides()
                    .is_some_and(|values| !values.is_empty())
                {
                    Control::new("Reset defaults", Action::ResetRewards)
                } else {
                    Control::disabled("Reset defaults")
                }
            }
            Page::RewardValue(key) => {
                if self.edited_reward_value().is_some() {
                    Control::new("Apply value", Action::ApplyReward(key))
                } else {
                    Control::disabled("Apply value")
                }
            }
            Page::Replays => return self.replay_primary(),
            Page::Run => return self.run_primary(),
            Page::Save if self.name.is_empty() || self.saving => Control::disabled("Save course"),
            Page::Save => Control::new(
                if self.copy.as_ref().is_some_and(|(_, export)| *export) {
                    "Export file"
                } else {
                    "Save course"
                },
                Action::Save,
            ),
            Page::Confirm => {
                let (_, request) = self.confirm.as_ref()?;
                if self.busy() {
                    Control::disabled(request.confirmation().1)
                } else {
                    Control::new(request.confirmation().1, Action::Request(request.clone()))
                }
            }
            _ => return None,
        };
        Some(control)
    }

    fn creative_control(&self, label: &str, action: Action) -> Control {
        if self.creative {
            Control::new(label, action)
        } else {
            Control::disabled(label)
        }
    }

    fn library_rows(&self, imports_only: bool) -> Vec<Row> {
        let mut rows = Vec::new();
        if imports_only {
            rows.push(Row::label(
                "Place .json files in artifacts/courses/_imports.",
            ));
        } else {
            if self.owner.is_none() {
                rows.push(Row::label("Open a local Creative or Spectator world."));
            } else if self.entries.is_empty() {
                rows.push(Row::label(if self.busy() || self.load_library_on_open {
                    "Loading courses…"
                } else {
                    "No courses found."
                }));
                rows.push(Row::button(
                    "Refresh library",
                    Action::Request(Request::Library),
                ));
            }
            rows.extend(self.active_run_section(false));
        }
        for (source, label) in [
            (Source::BuiltIn, "Built-in courses"),
            (Source::Owned, "Saved in this world"),
            (Source::Import, "Imported courses"),
        ] {
            if imports_only && source != Source::Import {
                continue;
            }
            let mut entries = self
                .entries
                .iter()
                .filter(|entry| entry.source == source)
                .peekable();
            if entries.peek().is_none() {
                if imports_only {
                    rows.push(Row::heading(label));
                    rows.push(Row::label("None found."));
                }
                continue;
            }
            rows.push(Row::heading(label));
            rows.extend(entries.map(|entry| {
                let meta = if self.loaded.as_ref() == Some(entry) {
                    "Loaded in this session"
                } else {
                    match (entry.source, entry.name.as_str()) {
                        (Source::BuiltIn, "six-jump") => "Original course · Six jumps",
                        (Source::BuiltIn, "ceiling-two-jump") => "Low ceiling · Two jumps",
                        _ => entry.source.label(),
                    }
                };
                Row::entry(course_name(entry), meta, Action::Course(entry.clone()))
            }));
            if source == Source::BuiltIn && !imports_only {
                rows.push(Row::pair(
                    Control::new("All replays", Action::Page(Page::Replays)),
                    self.creative_control("Training in this save", Action::WorldTraining),
                ));
            }
        }
        if !imports_only
            && !self
                .entries
                .iter()
                .any(|entry| entry.source == Source::BuiltIn)
        {
            rows.push(Row::button("All replays", Action::Page(Page::Replays)));
        }
        rows
    }

    fn course_rows(&self) -> Vec<Row> {
        let Some(detail) = &self.detail else {
            return vec![Row::label(if self.busy() {
                "Loading course…"
            } else {
                "Could not open course."
            })];
        };
        let entry = &detail.entry;
        let course = &detail.course;
        let relocated = detail.offset != [0; 3];
        let placement = |label, target| {
            self.creative_control(
                label,
                Action::Request(Request::ChoosePlacement(
                    entry.clone(),
                    detail.digest.clone(),
                    target,
                )),
            )
        };
        let count = course.route.as_ref().map_or(0, |route| route.targets.len());
        let goal = crate::parkour_library::cell(course.goal.min);
        let [sx, sy, sz] = course.spawn.position;
        let mut rows = vec![
            Row::label(format!(
                "{}  /  {} blocks  /  {} objectives",
                entry.source.label(),
                course.blocks.len(),
                count
            )),
            Row::heading(if relocated {
                "New placement"
            } else {
                "Original placement"
            }),
            Row::pair(
                placement("At my position", PlacementTarget::Player),
                placement("Random free spot", PlacementTarget::Random),
            ),
        ];
        if relocated {
            rows.push(Row::button(
                "Use original position",
                Action::Request(Request::Inspect(entry.clone())),
            ));
        }
        match &detail.destination {
            Ok(draft) => {
                if let Some((min, max)) = draft.pos1.zip(draft.pos2) {
                    rows.push(Row::label(format!(
                        "{}  to  {}",
                        cell_label(min),
                        cell_label(max)
                    )));
                }
                rows.push(Row::pair(
                    Control::new("Preview placement", Action::WorldPreview),
                    Control::new("View replays", Action::BrowseCourseReplays),
                ));
            }
            Err(reason) => {
                rows.push(Row::label(reason));
                rows.push(Row::button("View replays", Action::BrowseCourseReplays));
            }
        }
        rows.push(Row::pair(
            if relocated {
                Control::disabled("Train AI")
            } else {
                self.creative_control("Train AI", Action::TrainCourse)
            },
            Control::new("Manage course", Action::Page(Page::CourseActions)),
        ));
        if relocated {
            rows.push(Row::label("Load the placed copy before training."));
        } else if !self.creative {
            rows.push(Row::label("Creative mode required to edit or train."));
        }
        rows.push(Row::heading("Route markers"));
        rows.push(Row::label(format!(
            "Start  ({sx:.1}, {sy:.1}, {sz:.1})   /   Finish  {}",
            cell_label(goal)
        )));
        rows
    }

    fn course_actions(&self) -> Vec<Row> {
        let Some(detail) = &self.detail else {
            return Vec::new();
        };
        let entry = &detail.entry;
        let mut rows = vec![
            Row::label(format!("{}  /  {}", entry.name, entry.source.label())),
            Row::controls(
                self.creative_control("Duplicate in this save", Action::Copy(entry.clone(), false)),
            ),
            Row::controls(
                self.creative_control("Export a file copy", Action::Copy(entry.clone(), true)),
            ),
        ];
        if entry.source == Source::Owned {
            rows.push(Row::controls(self.creative_control("Remove saved course", Action::Confirm(
                "Move the course file to a recoverable backup? Placed blocks will stay in the world.".into(),
                Request::Delete(entry.clone(), detail.digest.clone()),
            ))));
        }
        rows
    }

    fn objective_rows(&self) -> Vec<Row> {
        let i = self.objective;
        let Some(cell) = self.draft.route.get(i) else {
            return vec![Row::label("Objective removed.")];
        };
        let index = i.to_string();
        let move_control = |label, verb, enabled| {
            if enabled {
                Control::new(label, Action::Request(Request::author(&[verb, &index])))
            } else {
                Control::disabled(label)
            }
        };
        vec![
            Row::heading(format!("Objective {} of {}", i + 1, self.draft.route.len())),
            Row::label(cell_label(*cell)),
            Row::pair(
                move_control("Move earlier", "studio-up", i > 0),
                move_control("Move later", "studio-down", i + 1 < self.draft.route.len()),
            ),
            Row::button(
                "Remove objective",
                Action::Request(Request::author(&["studio-remove", &index])),
            ),
        ]
    }

    fn select(&mut self, entry: Entry) {
        self.profile = Profile::default();
        self.advanced = false;
        self.detail = None;
        self.selected = Some(entry.clone());
        self.queue(Request::Inspect(entry));
    }

    fn activate(&mut self, action: Action) {
        match action {
            Action::Page(Page::Save) if self.saving => {}
            Action::Page(page) => {
                self.go(page);
                match page {
                    Page::Import | Page::TrainingCourse => self.queue(Request::Library),
                    Page::Replays => {
                        if self.replay_filter.take().is_some() {
                            self.navigate(Page::Replays);
                        }
                        self.queue(Request::Replay("runs", vec!["refresh".into()]));
                    }
                    Page::Save => {
                        self.copy = None;
                        self.name.clear();
                    }
                    _ => {}
                }
            }
            Action::Back => self.back(),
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
                    self.return_from_world = true;
                    self.close = true;
                }
            }
            Action::CancelEditing => {
                self.armed = false;
                self.post(Ok(
                    "Wand paused. A stick now uses normal Minecraft controls.".into(),
                ));
            }
            Action::PickMode(mode) if !self.busy() => {
                self.queue(Request::author(&[mode]));
                self.activate(Action::Arm);
            }
            Action::PickMode(_) => {}
            Action::Confirm(label, request) if !self.busy() => {
                self.confirm = Some((label, request));
                self.go(Page::Confirm);
            }
            Action::Confirm(..) => {}
            Action::Request(request) => {
                if matches!(self.page, Page::Confirm | Page::Objective) {
                    self.back();
                }
                self.queue(request);
            }
            Action::Objective(index) => {
                self.objective = index;
                self.go(Page::Objective);
            }
            Action::Watch => {
                self.return_from_world = true;
                self.close = true;
            }
            Action::WorldPreview => {
                self.preview_destination = true;
                self.close = true;
            }
            Action::TrainCourse => {
                self.training_save_wide = false;
                self.training_inspect_background = false;
                self.go(Page::Training);
                self.queue(Request::Train(vec!["status".into()]));
            }
            Action::WorldTraining => {
                self.training_save_wide = true;
                self.training_inspect_background = false;
                self.go(Page::Training);
                self.queue(Request::Train(vec!["status".into()]));
            }
            Action::BackgroundTraining => {
                self.training_save_wide = true;
                self.training_inspect_background = true;
                self.go(Page::Training);
                self.queue(Request::Train(vec!["status".into()]));
            }
            Action::ChooseTrainingCourse(entry) if !self.busy() => {
                self.back();
                self.training_save_wide = false;
                self.training_inspect_background = false;
                self.select(entry);
            }
            Action::ChooseTrainingCourse(_) => {}
            Action::CycleDuration => self.duration = (self.duration + 1) % DURATIONS.len(),
            Action::Profile(profile) => self.choose_profile(profile),
            Action::EditReward(key) => {
                self.reward_input.clear();
                self.go(Page::RewardValue(key));
            }
            Action::ApplyReward(key) => self.apply_reward(key),
            Action::ResetRewards => {
                self.reward_overrides.remove(self.profile.0);
                self.post(Ok("Default reward settings restored.".into()));
            }
            Action::ToggleAdvanced => self.advanced = !self.advanced,
            Action::BrowseCourseReplays => {
                self.replay_filter = self.selected_entry().map(|entry| entry.name.clone());
                self.go(Page::Replays);
                self.queue(Request::Replay("runs", vec!["refresh".into()]));
            }
            Action::Run(id) => {
                self.run = Some(id);
                self.go(Page::Run);
            }
            Action::Course(entry) if !self.busy() => {
                self.go(Page::Course);
                self.select(entry);
            }
            Action::Course(_) => {}
            Action::Copy(_, _) if self.saving => {}
            Action::Copy(entry, export) => {
                self.name.clear();
                self.copy = Some((entry, export));
                self.go(Page::Save);
            }
            Action::Save if self.saving => {}
            Action::Save => {
                if let Err(error) = crate::authoring::validate_name(&self.name) {
                    self.post(Err(error));
                } else if !self.busy() {
                    let request = self.copy.as_ref().map_or_else(
                        || Request::SaveDraft(self.name.clone()),
                        |(entry, export)| Request::Copy(entry.clone(), self.name.clone(), *export),
                    );
                    self.queue(request);
                }
            }
        }
    }
}

fn course_name(entry: &Entry) -> &str {
    match (entry.source, entry.name.as_str()) {
        (Source::BuiltIn, "six-jump") => "Six-jump",
        (Source::BuiltIn, "ceiling-two-jump") => "Ceiling two-jump",
        _ => &entry.name,
    }
}

fn cell_label([x, y, z]: Cell) -> String {
    format!("({x}, {y}, {z})")
}

#[cfg(test)]
mod parkour_studio_tests {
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
        let start = Request::Start(
            entry,
            "preview-digest".into(),
            Profile::DEFAULT,
            30,
            RewardOverrides::new(),
        );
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
            Some(Request::Start(_, _, Profile::DEFAULT, 30, _))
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
    fn course_library_keeps_the_selected_entry_and_restores_back_focus() {
        let mut studio = Studio {
            owner: Some(7),
            creative: true,
            ..Studio::default()
        };
        let entry = Entry {
            source: Source::Import,
            name: "example-route".into(),
        };
        let action = Action::Course(entry.clone());
        studio.offset = 12;
        studio.focus = Some(action.clone());
        studio.activate(action.clone());
        assert_eq!(studio.page, Page::Course);
        assert_eq!(studio.selected_entry(), Some(&entry));
        assert!(matches!(studio.request.take(), Some(Request::Inspect(chosen)) if chosen == entry));
        studio.activate(Action::Back);
        assert_eq!(studio.page, Page::Home);
        assert_eq!(studio.offset, 12);
        assert!(studio.focus == Some(action));
    }

    #[test]
    fn save_errors_leave_the_name_and_parent_available() {
        let mut studio = Studio {
            owner: Some(7),
            creative: true,
            ..Studio::default()
        };
        studio.go(Page::Editor);
        studio.activate(Action::Page(Page::Save));
        studio.name = "my-course".into();
        studio.activate(Action::Save);
        assert!(
            matches!(studio.take_request(), Some(Request::SaveDraft(name)) if name == "my-course")
        );
        studio.finish_request();
        studio.finish_save(Err("Name is already in use.".into()));
        assert_eq!(studio.page, Page::Save);
        assert_eq!(studio.name, "my-course");
        assert!(!studio.saving);
        studio.activate(Action::Save);
        assert!(studio.take_request().is_some());
        studio.finish_request();
        studio.finish_save(Ok("Course saved.".into()));
        assert_eq!(studio.page, Page::Editor);
    }

    #[test]
    fn world_preview_returns_to_the_course_without_changing_navigation() {
        let mut studio = Studio::default();
        studio.go(Page::Course);
        studio.activate(Action::WorldPreview);
        assert!(studio.preview_destination);
        studio.request_open();
        assert!(!studio.preview_destination);
        assert_eq!(studio.page, Page::Course);
        studio.activate(Action::Back);
        assert_eq!(studio.page, Page::Home);
    }

    #[test]
    fn home_surfaces_own_and_background_active_runs_with_quick_actions() {
        use crate::best_loop::TrainingView;

        let studio = Studio {
            owner: Some(7),
            creative: true,
            training_view: Some(TrainingView {
                run: "horizon-own".into(),
                course: "six-jump".into(),
                profile_id: Some("S1"),
                profile_label: Some("Staged S1"),
                status: "running".into(),
                elapsed_seconds: Some(90.0),
                optimized_ticks: Some(4096),
                native_successes: Some(2),
                episodes: Some(40),
                ..TrainingView::default()
            }),
            background_run: Some(TrainingView {
                run: "horizon-bg".into(),
                course: "diagonal-jump".into(),
                profile_id: Some("A1"),
                profile_label: Some("Autonomous A1"),
                origin: Some("Other save"),
                status: "running".into(),
                elapsed_seconds: Some(12.0),
                optimized_ticks: Some(512),
                native_successes: Some(0),
                episodes: Some(4),
                ..TrainingView::default()
            }),
            ..Studio::default()
        };
        let rows = studio.rows();
        let text = rows
            .iter()
            .filter_map(|row| match row {
                Row::Heading(line) | Row::Text(line) => Some(line.as_str()),
                Row::Controls(a, b) => Some(if b.is_some() {
                    a.label.as_str()
                } else {
                    a.label.as_str()
                }),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let controls = rows
            .iter()
            .flat_map(|row| match row {
                Row::Controls(a, b) => [Some(a), b.as_ref()].into_iter().flatten().collect(),
                _ => Vec::new(),
            })
            .collect::<Vec<_>>();

        assert!(text.contains("Active training"));
        assert!(
            controls
                .iter()
                .any(|c| c.label.contains("[RUNNING] six-jump · S1"))
        );
        assert!(controls.iter().any(|c| {
            c.label
                .contains("[RUNNING] diagonal-jump · A1 (Other save)")
        }));
        assert!(controls.iter().any(|c| c.label == "Watch Best"));
        assert!(controls.iter().any(|c| c.label == "Watch Latest"));
        assert!(controls.iter().any(|c| c.label == "Inspect"));
        assert!(controls.iter().any(|c| c.label == "Stop training…"));
    }

    #[test]
    fn studio_pages_avoid_verbose_tutorial_prose() {
        let mut studio = Studio {
            owner: Some(7),
            creative: true,
            ..Studio::default()
        };
        for page in [
            Page::Home,
            Page::Editor,
            Page::Save,
            Page::Settings,
            Page::Replays,
        ] {
            studio.page = page;
            let labels = studio
                .rows()
                .into_iter()
                .filter_map(|row| match row {
                    Row::Text(line) => Some(line),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            assert!(!labels.contains("Hold a stick"));
            assert!(!labels.contains("Use stone or cobblestone"));
            assert!(!labels.contains("Each name creates"));
            assert!(!labels.contains("Load Best or Latest"));
        }
    }
}
