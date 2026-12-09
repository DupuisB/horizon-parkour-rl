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

#[path = "studio_course_view.rs"]
mod course_view;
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
    Evaluate,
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
            Self::Evaluate => "Evaluate AI",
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
    EvaluateCourse,
    CycleEvalMode,
    EvaluateModel(String),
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
    ListModels,
    Evaluate(Entry, String, String, String, u32),
    Replay(&'static str, Vec<String>),
    Playback(&'static str),
}

const DURATIONS: [u64; 5] = [30, 60, 180, 600, 0];

impl Request {
    pub fn requires_creative(&self) -> bool {
        !matches!(
            self,
            Self::Library
                | Self::Inspect(_)
                | Self::ListModels
                | Self::Evaluate(..)
                | Self::Replay(..)
                | Self::Playback(_)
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
    pub eval_models: Vec<crate::training::EvalModel>,
    eval_mode: usize,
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
                Request::ListModels => "Scanning policy checkpoints…",
                Request::Evaluate(..) => "Starting AI evaluation…",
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
            Action::EvaluateCourse => {
                self.go(Page::Evaluate);
                self.queue(Request::ListModels);
            }
            Action::CycleEvalMode => self.eval_mode = (self.eval_mode + 1) % 5,
            Action::EvaluateModel(model) if !self.busy() => {
                if let Some(detail) = self.detail.as_ref() {
                    let (mode, samples) = match self.eval_mode {
                        0 => ("sample", 16),
                        1 => ("sample", 64),
                        2 => ("sample", 256),
                        3 => ("sample", 512),
                        _ => ("greedy", 0),
                    };
                    self.queue(Request::Evaluate(
                        detail.entry.clone(),
                        detail.digest.clone(),
                        model,
                        mode.into(),
                        samples,
                    ));
                    self.return_from_world = true;
                    self.close = true;
                }
            }
            Action::EvaluateModel(_) => {}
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
#[path = "studio_tests.rs"]
mod parkour_studio_tests;
