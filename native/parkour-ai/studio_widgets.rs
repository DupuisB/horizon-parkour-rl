use super::{Action, Notice, Page, Studio};
use horizon_client::mod_api::{
    Flow, Host, HudBatch, ScreenKeyPressedPreEvent, ScreenMouseButtonPressedPreEvent,
    ScreenRenderPostEvent,
};

const GUTTER: f32 = 12.0;
const ROW: f32 = 21.0;
const HEADER: f32 = 47.0;
const FOOTER: f32 = 51.0;
const TEXT: u32 = 0xf3f1e8;
const MUTED: u32 = 0xb8bdb1;
const MOSS: u32 = 0xb8d792;
const GOLD: u32 = 0xf4ca83;
const ERROR: u32 = 0xffaa9d;
const LINE: u32 = 0xff495044;
const SURFACE: u32 = 0xff21251f;
const INSET: u32 = 0xff191d18;

pub(super) struct Control {
    pub(super) label: String,
    meta: Option<String>,
    pub(super) action: Option<Action>,
    style: Style,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Style {
    Secondary,
    Primary,
    Entry,
    Selected,
}

impl Control {
    pub(super) fn new(label: impl Into<String>, action: Action) -> Self {
        Self {
            label: label.into(),
            meta: None,
            action: Some(action),
            style: Style::Secondary,
        }
    }

    pub(super) fn disabled(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            meta: None,
            action: None,
            style: Style::Secondary,
        }
    }

    fn primary(mut self) -> Self {
        self.style = Style::Primary;
        self
    }
}

pub(super) enum Row {
    Heading(String),
    Text(String),
    Field(String),
    Controls(Control, Option<Control>),
}

impl Row {
    pub(super) fn heading(text: impl Into<String>) -> Self {
        Self::Heading(text.into())
    }

    pub(super) fn label(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    pub(super) fn field(text: impl Into<String>) -> Self {
        Self::Field(text.into())
    }

    pub(super) fn controls(control: Control) -> Self {
        Self::Controls(control, None)
    }

    pub(super) fn button(label: impl Into<String>, action: Action) -> Self {
        Self::controls(Control::new(label, action))
    }

    pub(super) fn selected(label: impl Into<String>, action: Action) -> Self {
        let mut control = Control::new(label, action);
        control.style = Style::Selected;
        Self::controls(control)
    }

    pub(super) fn entry(label: impl Into<String>, meta: impl Into<String>, action: Action) -> Self {
        let mut control = Control::new(label, action);
        control.style = Style::Entry;
        control.meta = Some(meta.into());
        Self::controls(control)
    }

    pub(super) fn pair(left: Control, right: Control) -> Self {
        Self::Controls(left, Some(right))
    }
}

#[derive(Clone, Copy)]
struct Layout {
    panel: [f32; 4],
    capacity: usize,
}

impl Layout {
    fn new(width: f32, height: f32, page: Page) -> Self {
        let w = (width - 2.0 * GUTTER).clamp(1.0, 390.0);
        let max_height = match page {
            Page::Home => 256.0,
            Page::Save => 185.0,
            _ => 282.0,
        };
        let h = (height - 16.0).clamp(1.0, max_height);
        Self {
            panel: [
                ((width - w) / 2.0).floor(),
                ((height - h) / 2.0).floor(),
                w,
                h,
            ],
            capacity: ((h - HEADER - FOOTER) / ROW).max(0.0) as usize,
        }
    }

    fn body(self, slot: usize) -> [f32; 4] {
        let [x, y, w, _] = self.panel;
        [
            x + GUTTER,
            y + HEADER + slot as f32 * ROW,
            w - 2.0 * GUTTER - 8.0,
            ROW - 2.0,
        ]
    }

    fn footer(self) -> [f32; 4] {
        let [x, y, w, h] = self.panel;
        [x + GUTTER, y + h - FOOTER, w - 2.0 * GUTTER, FOOTER]
    }
}

struct Widget {
    control: Control,
    rect: [f32; 4],
    slot: Option<usize>,
}

impl Widget {
    fn new(control: Control, rect: [f32; 4], slot: Option<usize>) -> Self {
        Self {
            control,
            rect,
            slot,
        }
    }

    fn visible(&self, layout: Layout, offset: usize) -> bool {
        self.slot
            .is_none_or(|slot| (offset..offset + layout.capacity).contains(&slot))
    }

    fn drawn_rect(&self, offset: usize) -> [f32; 4] {
        let mut rect = self.rect;
        if self.slot.is_some() {
            rect[1] -= offset as f32 * ROW;
        }
        rect
    }

    fn draw(
        &self,
        host: &dyn Host,
        batch: &mut HudBatch,
        offset: usize,
        focus: bool,
        mouse: [f32; 2],
    ) {
        let rect @ [x, y, w, h] = self.drawn_rect(offset);
        let enabled = self.control.action.is_some();
        let hover = enabled && inside(rect, mouse);
        let style = self.control.style;
        let (base, top, bottom, ink) = match (enabled, style, hover) {
            (false, _, _) => (0xff252924, 0xff343a32, INSET, 0x9ea497),
            (true, Style::Primary, false) => (0xffb8d792, 0xffd1e7b3, 0xff77925a, 0x1b2618),
            (true, Style::Primary, true) => (0xffc9e3a6, 0xffe5f2d4, 0xff77925a, 0x1b2618),
            (true, Style::Entry, false) => (0xff292e27, 0xff3c4538, INSET, TEXT),
            (true, Style::Entry, true) => (0xff35422f, 0xff687e5e, INSET, TEXT),
            (true, Style::Selected, _) => (0xff3b4d33, 0xff667d55, INSET, TEXT),
            (true, Style::Secondary, false) => (0xff313730, 0xff485346, INSET, TEXT),
            (true, Style::Secondary, true) => (0xff434e3f, 0xff718468, INSET, TEXT),
        };
        host.fill(batch, rect, base);
        host.fill(batch, [x, y, w, 1.0], top);
        host.fill(batch, [x, y + h - 1.0, w, 1.0], bottom);
        if style == Style::Selected {
            host.fill(batch, [x, y + 1.0, 2.0, h - 2.0], 0xffb8d792);
        }
        if focus {
            outline(host, batch, rect, 0xfff3f1e8);
        }

        if let Some(meta) = &self.control.meta {
            fit_text(
                host,
                batch,
                &self.control.label,
                [x + 7.0, y + 1.0],
                w - 27.0,
                ink,
            );
            fit_text(host, batch, meta, [x + 7.0, y + 10.0], w - 27.0, MUTED);
            host.text(batch, ">", [x + w - 14.0, y + 6.0], MOSS, false);
        } else {
            let label = truncate(&self.control.label, w - 12.0, |value| {
                host.text_width(value)
            });
            let tx = if style == Style::Primary {
                x + ((w - host.text_width(&label)) / 2.0).floor()
            } else {
                x + 7.0
            };
            host.text(
                batch,
                &label,
                [tx, y + ((h - 8.0) / 2.0).floor()],
                ink,
                false,
            );
        }
    }
}

fn inside([x, y, w, h]: [f32; 4], [px, py]: [f32; 2]) -> bool {
    (x..x + w).contains(&px) && (y..y + h).contains(&py)
}

fn outline(host: &dyn Host, batch: &mut HudBatch, [x, y, w, h]: [f32; 4], ink: u32) {
    for rect in [
        [x, y, w, 1.0],
        [x, y + h - 1.0, w, 1.0],
        [x, y, 1.0, h],
        [x + w - 1.0, y, 1.0, h],
    ] {
        host.fill(batch, rect, ink);
    }
}

fn truncate(text: &str, limit: f32, measure: impl Fn(&str) -> f32) -> String {
    if measure(text) <= limit {
        return text.into();
    }
    let mut visible = String::from(text);
    while visible.pop().is_some() {
        visible.push('…');
        if measure(&visible) <= limit {
            return visible;
        }
        visible.pop();
    }
    String::new()
}

fn fit_text(host: &dyn Host, batch: &mut HudBatch, text: &str, at: [f32; 2], width: f32, ink: u32) {
    host.text(
        batch,
        &truncate(text, width, |value| host.text_width(value)),
        at,
        ink,
        false,
    );
}

fn wrapped(text: &str, width: f32, measure: impl Fn(&str) -> f32) -> Vec<String> {
    let mut rows = Vec::new();
    for paragraph in text.lines() {
        let mut remaining = paragraph.trim();
        while !remaining.is_empty() {
            if measure(remaining) <= width {
                rows.push(remaining.to_owned());
                break;
            }
            let mut end = 0;
            let mut space = None;
            for (i, ch) in remaining.char_indices() {
                if measure(&remaining[..i + ch.len_utf8()]) > width {
                    break;
                }
                if ch.is_whitespace() && i > 0 {
                    space = Some(i);
                }
                end = i + ch.len_utf8();
            }
            let split = space.unwrap_or(end);
            if split == 0 {
                break;
            }
            rows.push(remaining[..split].trim_end().to_owned());
            remaining = remaining[split..].trim_start();
        }
    }
    rows
}

fn text_block(
    host: &dyn Host,
    batch: &mut HudBatch,
    text: &str,
    at: [f32; 2],
    width: f32,
    ink: u32,
    lines: usize,
) {
    let wrapped = wrapped(text, width, |value| host.text_width(value));
    for (i, line) in wrapped.iter().take(lines).enumerate() {
        let point = [at[0], at[1] + i as f32 * 10.0];
        if i == lines - 1 && wrapped.len() > lines {
            fit_text(host, batch, &format!("{line}…"), point, width, ink);
        } else {
            host.text(batch, line, point, ink, false);
        }
    }
}

struct Scrollbar {
    track: [f32; 4],
    thumb: [f32; 4],
    max: usize,
}

impl Studio {
    pub fn render(&self, host: &dyn Host, event: &mut ScreenRenderPostEvent<'_>) {
        let batch = &mut *event.batch;
        let layout = Layout::new(batch.width, batch.height, self.page);
        let rows = self.rows();
        let offset = self.visible_offset(layout, rows.len());
        let [x, y, w, h] = layout.panel;
        let [fx, fy, fw, _] = layout.footer();

        host.fill(batch, [0.0, 0.0, batch.width, batch.height], 0x58000000);
        host.fill(batch, [x + 2.0, y + 3.0, w, h], 0xa0000000);
        host.fill(batch, layout.panel, SURFACE);
        outline(host, batch, layout.panel, LINE);
        host.fill(batch, [x + 1.0, y + 1.0, w - 2.0, HEADER - 8.0], INSET);
        host.fill(batch, [x + 1.0, y + HEADER - 7.0, w - 2.0, 1.0], LINE);
        host.fill(batch, [x + 1.0, y + 1.0, 2.0, HEADER - 8.0], 0xff8cab75);

        // A stepped block mark, drawn on the same GUI pixel grid as the text.
        for (dx, dy, color) in [
            (0.0, 4.0, 0xff678158),
            (5.0, 0.0, 0xff8cab75),
            (10.0, -4.0, 0xffb8d792),
        ] {
            host.fill(batch, [x + GUTTER + dx, y + 15.0 + dy, 4.0, 4.0], color);
        }
        host.text(
            batch,
            "Parkour Studio",
            [x + GUTTER + 21.0, y + 11.0],
            MOSS,
            false,
        );
        fit_text(
            host,
            batch,
            self.title(),
            [x + GUTTER, y + 27.0],
            w - 2.0 * GUTTER,
            TEXT,
        );
        if self.page != Page::Confirm {
            let context = self.context();
            let max = w * 0.42;
            let value = truncate(context, max, |label| host.text_width(label));
            let tx = x + w - GUTTER - host.text_width(&value);
            if tx > x + GUTTER + host.text_width(self.title()) + 12.0 {
                host.text(batch, &value, [tx, y + 27.0], MUTED, false);
            }
        }

        for (slot, row) in rows.iter().skip(offset).take(layout.capacity).enumerate() {
            let rect @ [rx, ry, rw, _] = layout.body(slot);
            match row {
                Row::Heading(text) => {
                    fit_text(host, batch, text, [rx, ry + 6.0], rw, MOSS);
                }
                Row::Text(text) => text_block(host, batch, text, [rx, ry + 1.0], rw, TEXT, 2),
                Row::Field(text) => {
                    host.fill(batch, rect, INSET);
                    outline(host, batch, rect, 0xff8cab75);
                    let mut tail = text.as_str();
                    while host.text_width(tail) > rw - 14.0 && !tail.is_empty() {
                        tail = &tail[tail.chars().next().unwrap().len_utf8()..];
                    }
                    host.text(batch, tail, [rx + 7.0, ry + 5.0], TEXT, false);
                }
                Row::Controls(..) => {}
            }
        }
        if let Some(scroll) = self.scrollbar(layout, rows.len()) {
            host.fill(batch, scroll.track, INSET);
            host.fill(batch, scroll.thumb, 0xff718468);
        }

        host.fill(batch, [fx, fy, fw, 1.0], LINE);
        let message = self.message.split('\n').next().unwrap_or_default();
        let (label, ink) = match self.notice {
            Notice::Pending => ("", GOLD),
            Notice::Success => ("", MOSS),
            Notice::Error => ("Error  ", ERROR),
            Notice::Idle => ("", MUTED),
        };
        let hint = if message.is_empty() {
            if self.page == Page::Save {
                "Type a name  /  Esc to cancel"
            } else {
                "Tab to move  /  Enter to select  /  Esc to go back"
            }
        } else {
            message
        };
        text_block(
            host,
            batch,
            &format!("{label}{hint}"),
            [fx, fy + 5.0],
            fw,
            ink,
            2,
        );

        let widgets = self.widgets(layout, rows);
        let mut tooltip = None;
        for widget in &widgets {
            if widget.visible(layout, offset) {
                let focus = self.focus.is_some() && self.focus == widget.control.action;
                widget.draw(host, batch, offset, focus, event.screen.mouse);
                let rect = widget.drawn_rect(offset);
                let hover = inside(rect, event.screen.mouse);
                if (focus || hover)
                    && let Some(meta) = &widget.control.meta
                    && (host.text_width(&widget.control.label) > rect[2] - 27.0
                        || host.text_width(meta) > rect[2] - 27.0)
                {
                    tooltip = Some((rect, &widget.control.label, meta));
                }
            }
        }
        if let Some(([tx, ty, tw, th], label, meta)) = tooltip {
            let text = format!("{label}\n{meta}");
            let lines = wrapped(&text, tw - 14.0, |value| host.text_width(value));
            let height = 10.0 * lines.len().min(4) as f32 + 10.0;
            let top = if ty + th + height + 2.0 <= fy {
                ty + th + 2.0
            } else {
                (ty - height - 2.0).max(y + HEADER)
            };
            let rect = [tx, top, tw, height];
            host.fill(batch, rect, INSET);
            outline(host, batch, rect, LINE);
            text_block(
                host,
                batch,
                &text,
                [tx + 7.0, top + 5.0],
                tw - 14.0,
                TEXT,
                4,
            );
        }
    }

    fn widgets(&self, layout: Layout, rows: Vec<Row>) -> Vec<Widget> {
        let mut widgets = Vec::new();
        for (i, row) in rows.into_iter().enumerate() {
            if let Row::Controls(left, right) = row {
                let mut rect = layout.body(i);
                if let Some(right) = right {
                    rect[2] = ((rect[2] - 6.0) / 2.0).floor();
                    let mut next = rect;
                    next[0] += rect[2] + 6.0;
                    widgets.push(Widget::new(left, rect, Some(i)));
                    widgets.push(Widget::new(right, next, Some(i)));
                } else {
                    widgets.push(Widget::new(left, rect, Some(i)));
                }
            }
        }

        let [x, y, w, h] = layout.footer();
        let bottom = y + h - 26.0;
        let back = if self.page == Page::Home {
            "Close"
        } else if matches!(self.page, Page::Save | Page::Confirm) {
            "Cancel"
        } else {
            "< Back"
        };
        widgets.push(Widget::new(
            Control::new(back, Action::Back),
            [x, bottom, 50.0, 20.0],
            None,
        ));

        if self.page == Page::Home {
            let [px, py, pw, _] = layout.panel;
            widgets.push(Widget::new(
                Control::new("Import course", Action::Page(Page::Import)),
                [x + 56.0, bottom, 84.0, 20.0],
                None,
            ));
            widgets.push(Widget::new(
                Control::new("Settings", Action::Page(Page::Settings)),
                [px + pw - GUTTER - 56.0, py + 5.0, 56.0, 18.0],
                None,
            ));
        }

        if let Some(primary) = self.primary() {
            widgets.push(Widget::new(
                primary.primary(),
                [x + w - 116.0, bottom, 116.0, 20.0],
                None,
            ));
        }
        widgets
    }

    pub fn click(&mut self, event: &ScreenMouseButtonPressedPreEvent<'_>) -> Flow {
        if event.button == 0 {
            let [_, _, w, h] = event.screen.rect;
            let layout = Layout::new(w, h, self.page);
            let mouse = event.screen.mouse;
            let rows = self.rows();
            self.drag = None;
            if let Some(scroll) = self.scrollbar(layout, rows.len())
                && inside(scroll.track, mouse)
            {
                self.drag = Some(if inside(scroll.thumb, mouse) {
                    mouse[1] - scroll.thumb[1]
                } else {
                    scroll.thumb[3] / 2.0
                });
                self.drag_scroll(layout, mouse[1]);
            } else {
                let offset = self.visible_offset(layout, rows.len());
                if let Some(action) = self
                    .widgets(layout, rows)
                    .into_iter()
                    .filter(|widget| {
                        widget.visible(layout, offset) && inside(widget.drawn_rect(offset), mouse)
                    })
                    .find_map(|widget| widget.control.action)
                {
                    self.focus = Some(action.clone());
                    self.activate(action);
                }
            }
        }
        Flow::Cancel
    }

    pub fn scroll(&mut self, rect: [f32; 4], amount: f64) {
        let [_, _, w, h] = rect;
        self.wheel -= amount * 3.0;
        let delta = self.wheel.trunc() as isize;
        self.wheel -= delta as f64;
        if delta != 0 {
            self.scroll_by(Layout::new(w, h, self.page), delta);
        }
    }

    pub fn drag_at(&mut self, rect: [f32; 4], y: f32) {
        self.drag_scroll(Layout::new(rect[2], rect[3], self.page), y);
    }

    pub fn end_drag(&mut self) {
        self.drag = None;
    }

    fn visible_offset(&self, layout: Layout, count: usize) -> usize {
        self.offset.min(count.saturating_sub(layout.capacity))
    }

    fn scroll_by(&mut self, layout: Layout, delta: isize) {
        let count = self.rows().len();
        self.offset = self
            .visible_offset(layout, count)
            .saturating_add_signed(delta)
            .min(count.saturating_sub(layout.capacity));
        self.focus = None;
    }

    fn drag_scroll(&mut self, layout: Layout, y: f32) {
        if let (Some(grab), Some(scroll)) = (self.drag, self.scrollbar(layout, self.rows().len())) {
            let travel = scroll.track[3] - scroll.thumb[3];
            let fraction = ((y - scroll.track[1] - grab) / travel).clamp(0.0, 1.0);
            self.offset = (fraction * scroll.max as f32).round() as usize;
            self.focus = None;
        }
    }

    fn scrollbar(&self, layout: Layout, count: usize) -> Option<Scrollbar> {
        let max = count.saturating_sub(layout.capacity);
        if max == 0 || layout.capacity == 0 {
            return None;
        }
        let [x, y, w, _] = layout.panel;
        let height = layout.capacity as f32 * ROW - 2.0;
        let thumb = (height * layout.capacity as f32 / count as f32).max(8.0);
        let top = y + HEADER;
        let left = x + w - GUTTER - 5.0;
        Some(Scrollbar {
            track: [left, top, 5.0, height],
            thumb: [
                left,
                top + (height - thumb) * self.visible_offset(layout, count) as f32 / max as f32,
                5.0,
                thumb,
            ],
            max,
        })
    }

    pub fn key(&mut self, event: &ScreenKeyPressedPreEvent<'_>) -> Flow {
        let [_, _, w, h] = event.screen.rect;
        if !event.repeat || (event.key == "key.keyboard.backspace" && self.page == Page::Save) {
            self.key_action(
                Layout::new(w, h, self.page),
                event.key,
                event.modifiers & 1 != 0,
            );
        }
        Flow::Cancel
    }

    fn key_action(&mut self, layout: Layout, key: &str, shift: bool) {
        match key {
            "key.keyboard.escape" => self.activate(Action::Back),
            "key.keyboard.backspace" if self.page == Page::Save && !self.saving => {
                self.name.pop();
            }
            "key.keyboard.backspace" if matches!(self.page, Page::RewardValue(_)) => {
                self.reward_input.pop();
            }
            "key.keyboard.page.up" => self.scroll_by(layout, -(layout.capacity as isize)),
            "key.keyboard.page.down" => self.scroll_by(layout, layout.capacity as isize),
            "key.keyboard.enter" | "key.keyboard.keypad.enter" | "key.keyboard.space" => {
                let rows = self.rows();
                let offset = self.visible_offset(layout, rows.len());
                if let Some(action) = self
                    .widgets(layout, rows)
                    .into_iter()
                    .find(|widget| {
                        widget.visible(layout, offset) && widget.control.action == self.focus
                    })
                    .and_then(|widget| widget.control.action)
                {
                    self.activate(action);
                } else if self.focus.is_none() && key != "key.keyboard.space" {
                    match self.page {
                        Page::Save => self.activate(Action::Save),
                        Page::RewardValue(key) => self.activate(Action::ApplyReward(key)),
                        _ => {}
                    }
                }
            }
            "key.keyboard.tab" | "key.keyboard.up" | "key.keyboard.down" | "key.keyboard.left"
            | "key.keyboard.right" => {
                let backwards = shift || matches!(key, "key.keyboard.up" | "key.keyboard.left");
                self.move_focus(layout, backwards);
            }
            _ => {}
        }
    }

    fn move_focus(&mut self, layout: Layout, backwards: bool) {
        let rows = self.rows();
        let offset = self.visible_offset(layout, rows.len());
        let targets = self
            .widgets(layout, rows)
            .into_iter()
            .filter(|widget| widget.control.action.is_some())
            .collect::<Vec<_>>();
        if targets.is_empty() {
            return;
        }
        let current = targets
            .iter()
            .position(|widget| widget.control.action == self.focus);
        let next = match (current, backwards) {
            (Some(i), false) => (i + 1) % targets.len(),
            (Some(i), true) => (i + targets.len() - 1) % targets.len(),
            (None, false) => targets
                .iter()
                .position(|widget| widget.visible(layout, offset))
                .unwrap_or(0),
            (None, true) => targets
                .iter()
                .rposition(|widget| widget.visible(layout, offset))
                .unwrap_or(targets.len() - 1),
        };
        let target = &targets[next];
        if let Some(slot) = target.slot {
            self.offset = offset
                .min(slot)
                .max((slot + 1).saturating_sub(layout.capacity));
        }
        self.focus = target.control.action.clone();
    }

    pub fn type_char(&mut self, c: char) -> Flow {
        if self.page == Page::Save
            && !self.saving
            && self.name.len() < 64
            && (c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '_'))
        {
            self.name.push(c);
        }
        if matches!(self.page, Page::RewardValue(_))
            && self.reward_input.len() < 24
            && (c.is_ascii_digit() || matches!(c, '.' | ',' | 'e' | 'E' | '-' | '+'))
        {
            self.reward_input.push(c);
        }
        Flow::Cancel
    }
}

#[cfg(test)]
mod parkour_studio_widget_tests {
    use super::*;
    use crate::parkour_library::{Entry, Source};

    #[test]
    fn keyboard_reaches_courses_beyond_the_viewport() {
        let layout = Layout::new(320.0, 240.0, Page::Home);
        let mut studio = Studio::default();
        studio.entries.extend((0..30).map(|i| Entry {
            source: Source::Owned,
            name: format!("course-{i}"),
        }));
        for _ in 0..30 {
            studio.key_action(layout, "key.keyboard.tab", false);
        }
        assert!(matches!(&studio.focus, Some(Action::Course(entry)) if entry.name == "course-29"));
        assert!(studio.offset > 0);
        let count = studio.rows().len();
        studio.scroll_by(layout, -100);
        assert_eq!(studio.offset, 0);
        let scroll = studio.scrollbar(layout, count).unwrap();
        studio.drag = Some(scroll.thumb[3] / 2.0);
        studio.drag_scroll(layout, scroll.track[1] + scroll.track[3]);
        assert_eq!(studio.offset, scroll.max);
    }

    #[test]
    fn studio_controls_fit_scaled_native_views() {
        for [w, h] in [
            [400.0, 270.0],
            [480.0, 320.0],
            [427.0, 240.0],
            [320.0, 240.0],
            [960.0, 640.0],
        ] {
            let layout = Layout::new(w, h, Page::Home);
            let studio = Studio {
                creative: true,
                ..Studio::default()
            };
            let widgets = studio.widgets(layout, studio.rows());
            for (i, widget) in widgets.iter().enumerate() {
                let [x, y, a, b] = widget.rect;
                assert!(x >= 0.0 && y >= 0.0 && x + a <= w && y + b <= h);
                assert!(widgets.iter().skip(i + 1).all(|other| {
                    let [ox, oy, oa, ob] = other.rect;
                    x >= ox + oa || ox >= x + a || y >= oy + ob || oy >= y + b
                }));
            }
        }
    }

    #[test]
    fn unicode_and_unbroken_ids_wrap_in_native_text_width() {
        let measure = |text: &str| text.chars().count() as f32;
        assert_eq!(wrapped("abcdef çéü", 4.0, measure), ["abcd", "ef", "çéü"]);
        assert_eq!(truncate("äöüñ", 3.0, measure), "äö…");
    }
}
