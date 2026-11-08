use horizon_client::mod_api::{
    Flow, Host, HudBatch, NativeMod, ScreenKeyPressedPreEvent, ScreenMouseButtonPressedPreEvent,
    ScreenRenderPostEvent,
};

pub const ID: &str = "parkour-ai";
pub const KEY: &str = "studio";
pub const DEFAULT_KEY: &str = "key.keyboard.p";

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
    Editor,
    Training,
    Replays,
    Settings,
}

impl Page {
    fn title(self) -> &'static str {
        match self {
            Self::Home => "Parkour Studio",
            Self::Courses => "My Courses",
            Self::Editor => "Course Editor",
            Self::Training => "AI Training",
            Self::Replays => "Replays & Ghosts",
            Self::Settings => "Settings",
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
    open: bool,
    close: bool,
    offset: usize,
    focus: Option<usize>,
}

impl Studio {
    pub fn request_open(&mut self) {
        self.navigate(Page::Home);
        self.open = true;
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
            Courses => vec![Row::label("Browse courses for this save.")],
            Editor => vec![Row::label("Select a region to begin.")],
            Training => vec![Row::label("Standard custom training (M9a)")],
            Replays => vec![Row::label("Browse runs and choose an episode.")],
            Settings => vec![
                Row::label("Change the Studio key in Options > Mods."),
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
            Action::Page(page) => self.navigate(page),
            Action::Back if self.page == Page::Home => self.close = true,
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
            host.fill(batch, self.rect, if focus { 0xff64778d } else { 0xff484c54 });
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
