use crate::{
    commands::{Authoring, feedback},
    ghost::Ghost,
    parkour_library::{self, Detail},
    replay_session::{OVERWORLD, ReplaySession},
    run_browser::Browser,
    studio::{self, Request, Studio},
    studio_editor::{Click, Step, UNSAVED_DRAFT, wand_click},
    studio_profiles::Profile,
    training::Training,
    world_identity,
};
use horizon_client::mod_api::{
    BlockChangedEvent, ClientTickPostEvent, CommandEvent, Corner, Corners, Flow, Hooks, Host,
    HudEvent, InteractionKeyEvent, KeyEvent, LevelHost, LevelRef, ModsEvent, MouseButtonPreEvent,
    NativeAuthority, NativeServerPlayer, PerformCommandEvent, RegisterCommandsEvent,
    ScreenCharTypedPreEvent, ScreenKeyPressedPreEvent, ScreenMouseButtonPressedPreEvent,
    ScreenMouseButtonReleasedPreEvent, ScreenMouseDraggedPreEvent, ScreenMouseScrolledPreEvent,
    ScreenRenderPostEvent, ServerTickEvent, ServerTickPhase, WorldLifecycleEvent, WorldPhase,
    WorldPrimitivesEvent, WorldSubmitEvent,
};
use std::sync::Mutex;

pub fn hooks() -> Box<dyn Hooks> {
    Box::<ParkourAi>::default()
}

#[derive(Default)]
struct ParkourAi {
    authoring: Mutex<Authoring>,
    replay: Mutex<ReplaySession>,
    ghost: Ghost,
    training: Mutex<Training>,
    studio: Mutex<Studio>,
}

fn in_overworld(host: &dyn Host) -> bool {
    host.player()
        .is_some_and(|player| player.dimension == OVERWORLD)
}

fn status_rows(status: &str) -> Vec<String> {
    status
        .lines()
        .flat_map(|line| line.split(" | "))
        .map(str::to_owned)
        .collect()
}

impl ParkourAi {
    fn pick(&self, host: &dyn Host, button: i32, shift: bool) -> bool {
        if !host.window() || !in_overworld(host) {
            return false;
        }
        let mut studio = self.studio.lock().unwrap();
        let held = host.held();
        let Some(click) = wand_click(
            studio.armed && studio.creative && !studio.preview_destination,
            host.playing(),
            held.as_ref().map(|(item, _, _)| item.as_str()),
            button,
        ) else {
            return false;
        };
        let target = host
            .raycast(5.0)
            .map(|hit| [hit.block_x, hit.block_y, hit.block_z]);
        let click = if shift && click == Click::Left {
            Click::Finish
        } else {
            click
        };
        studio.queue(Request::Pick(click, target));
        true
    }

    fn studio_tick(&self, host: &mut dyn Host, event: &ServerTickEvent<'_>) {
        if event.context.authority != NativeAuthority::IntegratedServer
            || !matches!(event.phase, ServerTickPhase::ServerTickEnd { .. })
        {
            return;
        }
        let request = {
            let mut studio = self.studio.lock().unwrap();
            if studio.epoch != Some(event.context.epoch) {
                return;
            }
            studio.take_request()
        };
        let mut authoring = self.authoring.lock().unwrap();
        let owner = host
            .server_players()
            .into_iter()
            .find(|player| player.local_owner)
            .and_then(|player| {
                self.replay
                    .lock()
                    .unwrap()
                    .level_for(host, &player)
                    .ok()
                    .map(|level| (player, level))
            });
        let Some((player, level)) = owner else {
            let mut studio = self.studio.lock().unwrap();
            studio.finish_request();
            if matches!(request, Some(Request::SaveDraft(_) | Request::Copy(..))) {
                studio.finish_save(Err(
                    "Return to the local Overworld to save the course.".into()
                ));
            }
            studio.owner = None;
            studio.creative = false;
            studio.draft = Default::default();
            studio.training_view = None;
            studio.replay_view = None;
            return;
        };
        let pick = match &request {
            Some(Request::Pick(click, target)) => Some((*click, *target)),
            _ => None,
        };
        let draft_save = matches!(&request, Some(Request::SaveDraft(_)));
        let copy_save = matches!(&request, Some(Request::Copy(..)));
        let pending = draft_save
            || matches!(
                &request,
                Some(
                    Request::Train(_)
                        | Request::Start(..)
                        | Request::Replay("runs" | "best" | "latest", _)
                )
            );
        let result = request
            .map(|request| self.studio_request(host, &player, level, &mut authoring, request));
        if let Some((Click::Left, Some(target))) = pick
            && matches!(&result, Some(Err(message)) if message == UNSAVED_DRAFT)
        {
            let mut studio = self.studio.lock().unwrap();
            studio.finish_request();
            studio.confirm_restart(target);
            return;
        }
        let (training_view, replay_view) = {
            let replay = self.replay.lock().unwrap();
            (replay.training_view(), replay.replay_view())
        };
        let mut studio = self.studio.lock().unwrap();
        studio.finish_request();
        studio.owner = Some(player.uuid);
        studio.creative = player.game_mode == 1;
        studio.draft = authoring.draft(player.uuid, level);
        studio.training_view = training_view;
        studio.replay_view = replay_view;
        if let Some(result) = result {
            if pick.is_some() && result.is_ok() && studio.draft.step() == Step::CourseComplete {
                studio.open_editor();
            }
            if pick.is_some() {
                host.action_bar(player.uuid, feedback(result.clone()));
            }
            if copy_save || (draft_save && result.is_err()) {
                studio.finish_save(result);
            } else if pending && let Ok(message) = result {
                studio.working(message);
            } else {
                studio.post(result);
            }
        }
    }
    fn training_command(
        &self,
        host: &dyn Host,
        player: &NativeServerPlayer,
        args: &[&str],
        selection: Option<(&str, Profile)>,
    ) -> Result<String, String> {
        if !player.local_owner || player.permission < 4 || player.game_mode != 1 {
            return Err("Training requires the local Creative owner with commands enabled.".into());
        }
        let (level, world) = self.replay.lock().unwrap().training_context(host, player)?;
        self.training.lock().unwrap().command(
            host,
            player,
            level,
            world.as_deref(),
            args,
            selection,
        )
    }

    fn studio_request(
        &self,
        host: &mut dyn Host,
        player: &NativeServerPlayer,
        level: LevelRef,
        authoring: &mut Authoring,
        request: Request,
    ) -> Result<String, String> {
        if request.requires_creative() && player.game_mode != 1 {
            return Err("Switch to Creative for this action.".into());
        }
        match request {
            Request::Author(words) => {
                let args = words.iter().map(String::as_str).collect::<Vec<_>>();
                authoring.handle(host, player, &args)
            }
            Request::Pick(click, target) => authoring.pick(host, player, click, target),
            Request::Library => {
                self.studio.lock().unwrap().entries = parkour_library::entries(authoring.world()?)?;
                Ok("Course library updated.".into())
            }
            Request::Inspect(entry) => {
                let detail = Detail::read(entry, authoring.world()?)?;
                self.studio.lock().unwrap().course_inspected(detail);
                Ok("Course validated. Preview or load it into this world.".into())
            }
            Request::Load(entry, digest) => {
                let detail = Detail::read(entry.clone(), authoring.world()?)?;
                if detail.digest != digest {
                    return Err(
                        "Course changed since preview. Open it again before loading.".into(),
                    );
                }
                // Clear both the active ghost and pending archive adoption before a bulk edit.
                self.replay.lock().unwrap().clear_studio();
                let (draft, placed) =
                    parkour_library::place(&detail.course, host, level, player.position)?;
                authoring.set_draft(player.uuid, level, draft);
                let mut studio = self.studio.lock().unwrap();
                studio.placed.extend(placed.iter().copied());
                studio.loaded = Some(entry.clone());
                studio.course_loaded();
                Ok(format!(
                    "Loaded {}. Placed {} blocks. The editor has its start and finish.",
                    entry.name,
                    placed.len()
                ))
            }
            Request::SaveDraft(name) => authoring.handle(host, player, &["export", &name]),
            Request::Copy(entry, name, export) => {
                let world = authoring.world()?;
                let result = parkour_library::copy(&entry, world, &name, export)?;
                if let Ok(entries) = parkour_library::entries(world) {
                    self.studio.lock().unwrap().entries = entries;
                }
                Ok(result)
            }
            Request::Delete(entry, digest) => {
                let world = authoring.world()?;
                if Detail::read(entry.clone(), world)?.digest != digest {
                    return Err(
                        "Course changed since preview. Open it again before removing.".into(),
                    );
                }
                let result = entry.delete(world)?;
                let entries = parkour_library::entries(world)?;
                let mut studio = self.studio.lock().unwrap();
                studio.entries = entries;
                studio.course_removed();
                Ok(result)
            }
            Request::Train(words) => {
                let args = words.iter().map(String::as_str).collect::<Vec<_>>();
                self.training_command(host, player, &args, None)
            }
            Request::Start(entry, digest, profile, seconds) => {
                if !player.local_owner || player.permission < 4 {
                    return Err(
                        "Training requires the local Creative owner with commands enabled.".into(),
                    );
                }
                if profile == Profile::LEGACY {
                    if entry.source != parkour_library::Source::BuiltIn || entry.name != "six-jump"
                    {
                        return Err(
                            "Select the original built-in six-jump course for this preset.".into(),
                        );
                    }
                    return self.training_command(
                        host,
                        player,
                        &["start", "six-jump-smoke"],
                        Some((&digest, profile)),
                    );
                }
                let verified =
                    parkour_library::prepare_training(&entry, authoring.world()?, &digest)?;
                self.training_command(
                    host,
                    player,
                    &["start", "custom", &entry.name, &seconds.to_string()],
                    Some((&verified, profile)),
                )
            }
            Request::Replay(group, words) => {
                let args = words.iter().map(String::as_str).collect::<Vec<_>>();
                let result = self
                    .replay
                    .lock()
                    .unwrap()
                    .command(host, player, group, &args)?;
                if matches!(group, "best" | "latest") && args.last() == Some(&"loop") {
                    return Ok("Checking this save for a recording…".into());
                }
                Ok(result)
            }
            Request::Playback(action) => {
                let result = self
                    .replay
                    .lock()
                    .unwrap()
                    .studio_controls(host, player, action)?;
                self.studio.lock().unwrap().replay_status = status_rows(&result);
                Ok("Ghost controls updated.".into())
            }
        }
    }
}

impl Hooks for ParkourAi {
    fn mods(&self, _: &mut dyn Host, event: &mut ModsEvent<'_>) {
        event.mods.push(studio::mod_info());
    }

    fn command(&self, _: &mut dyn Host, event: &mut CommandEvent<'_>) -> Flow {
        if event.command.trim() != "parkour" {
            return Flow::Continue;
        }
        self.studio.lock().unwrap().request_open();
        Flow::Cancel
    }

    fn key(&self, host: &mut dyn Host, event: &mut KeyEvent<'_>) {
        if event.pressed
            && host.playing()
            && event.key == host.mod_key(studio::ID, studio::KEY, studio::DEFAULT_KEY)
        {
            self.studio.lock().unwrap().request_open();
        }
    }

    fn screen_render_post(&self, host: &dyn Host, event: &mut ScreenRenderPostEvent<'_>) {
        if Studio::owns(host, event.screen.id) {
            self.studio.lock().unwrap().render(host, event);
        }
    }

    fn screen_mouse_button_pressed_pre(
        &self,
        host: &dyn Host,
        event: &mut ScreenMouseButtonPressedPreEvent<'_>,
    ) -> Flow {
        if Studio::owns(host, event.screen.id) {
            return self.studio.lock().unwrap().click(event);
        }
        Flow::Continue
    }

    fn screen_mouse_scrolled_pre(
        &self,
        host: &dyn Host,
        event: &mut ScreenMouseScrolledPreEvent<'_>,
    ) -> Flow {
        if !Studio::owns(host, event.screen.id) {
            return Flow::Continue;
        }
        self.studio
            .lock()
            .unwrap()
            .scroll(event.screen.rect, event.scroll[1]);
        Flow::Cancel
    }

    fn screen_mouse_dragged_pre(
        &self,
        host: &dyn Host,
        event: &mut ScreenMouseDraggedPreEvent<'_>,
    ) -> Flow {
        if !Studio::owns(host, event.screen.id) {
            return Flow::Continue;
        }
        if event.button == 0 {
            self.studio
                .lock()
                .unwrap()
                .drag_at(event.screen.rect, event.screen.mouse[1]);
        }
        Flow::Cancel
    }

    fn screen_mouse_button_released_pre(
        &self,
        host: &dyn Host,
        event: &mut ScreenMouseButtonReleasedPreEvent<'_>,
    ) -> Flow {
        if !Studio::owns(host, event.screen.id) {
            return Flow::Continue;
        }
        if event.button == 0 {
            self.studio.lock().unwrap().end_drag();
        }
        Flow::Cancel
    }

    fn screen_key_pressed_pre(
        &self,
        host: &dyn Host,
        event: &mut ScreenKeyPressedPreEvent<'_>,
    ) -> Flow {
        if Studio::owns(host, event.screen.id) {
            return self.studio.lock().unwrap().key(event);
        }
        Flow::Continue
    }
    fn screen_char_typed_pre(
        &self,
        host: &dyn Host,
        event: &mut ScreenCharTypedPreEvent<'_>,
    ) -> Flow {
        if Studio::owns(host, event.screen.id) {
            return self.studio.lock().unwrap().type_char(event.c);
        }
        Flow::Continue
    }

    fn mouse_button_pre(&self, host: &mut dyn Host, event: &mut MouseButtonPreEvent) -> Flow {
        if event.pressed && self.pick(host, event.button, event.modifiers & 1 != 0) {
            Flow::Cancel
        } else {
            Flow::Continue
        }
    }

    fn interaction_key(&self, host: &mut dyn Host, event: &mut InteractionKeyEvent<'_>) -> Flow {
        if self.pick(host, event.button, false) {
            event.swing_hand = false;
            Flow::Cancel
        } else {
            Flow::Continue
        }
    }

    fn register_commands(&self, _: &mut dyn Host, event: &mut RegisterCommandsEvent<'_>) {
        Authoring::register(event);
        ReplaySession::register(event);
        Browser::register(event);
        Training::register(event);
    }

    fn perform_command(&self, host: &mut dyn Host, event: &mut PerformCommandEvent<'_>) -> Flow {
        let mut words = event.command.split_ascii_whitespace();
        if words.next() == Some("parkour")
            && let Some(group @ ("replay" | "runs" | "train" | "best" | "latest")) = words.next()
        {
            let args = words.collect::<Vec<_>>();
            let result = if group == "train" {
                self.training_command(host, event.player, &args, None)
            } else {
                self.replay
                    .lock()
                    .unwrap()
                    .command(host, event.player, group, &args)
            };
            match result {
                Ok(message) => {
                    for line in message.lines() {
                        host.feedback(feedback(Ok(line.into())));
                    }
                }
                Err(error) => host.feedback(feedback(Err(error))),
            }
            return Flow::Cancel;
        }
        self.authoring.lock().unwrap().command(host, event)
    }

    fn world_lifecycle(&self, host: &mut dyn Host, event: &mut WorldLifecycleEvent<'_>) {
        let identity = if event.context.authority == NativeAuthority::IntegratedServer
            && matches!(event.phase, WorldPhase::WorldOpenReady)
        {
            host.world_dir()
                .and_then(|save| match world_identity::identify(&save) {
                    Ok(id) => Some(id),
                    Err(error) => {
                        log::warn!("Parkour save identity at {}: {error}", save.display());
                        None
                    }
                })
        } else {
            None
        };
        if event.context.authority == NativeAuthority::IntegratedServer {
            let mut studio = self.studio.lock().unwrap();
            match event.phase {
                WorldPhase::WorldOpenReady => {
                    studio.reset_world(Some(event.context.epoch));
                    studio.world_name = host.world_dir().and_then(|path| {
                        path.file_name()
                            .map(|name| name.to_string_lossy().into_owned())
                    });
                }
                WorldPhase::WorldCloseFinal | WorldPhase::WorldCloseFailed
                    if studio.epoch == Some(event.context.epoch) =>
                {
                    studio.reset_world(None)
                }
                _ => {}
            }
        }
        self.authoring
            .lock()
            .unwrap()
            .lifecycle(event, identity.clone());
        self.replay.lock().unwrap().lifecycle(event, identity);
    }

    fn server_tick(&self, host: &mut dyn Host, event: &mut ServerTickEvent<'_>) {
        let export = {
            let mut authoring = self.authoring.lock().unwrap();
            authoring
                .finish_export(host, event)
                .map(|(player, result)| {
                    let entries = if result.is_ok() {
                        authoring.world().and_then(parkour_library::entries).ok()
                    } else {
                        None
                    };
                    (player, result, entries)
                })
        };
        if let Some((player, result, entries)) = export {
            let mut studio = self.studio.lock().unwrap();
            if studio.owner == Some(player) {
                if let Some(entries) = entries {
                    studio.entries = entries;
                }
                studio.finish_save(result);
            }
        }
        self.studio_tick(host, event);
        let replay = {
            let mut replay = self.replay.lock().unwrap();
            replay
                .server_tick(host, event)
                .map(|(player, result)| (player, result, replay.studio_runs()))
        };
        if let Some((player, result, runs)) = replay {
            let mut studio = self.studio.lock().unwrap();
            if studio.owner == Some(player) {
                studio.runs = runs;
                studio.post(result.and_then(|message| {
                    if message.starts_with("Experiment index ready") {
                        if let Some((_, warning)) = message.split_once(" Warning: ") {
                            return Err(format!("Archive refresh: {warning}"));
                        }
                        return Ok("Run archive refreshed.".into());
                    }
                    Ok("Recording loaded. Choose Watch in World to begin.".into())
                }));
            }
        }
        let training = self.training.lock().unwrap().finish(host, event);
        if let Some((player, result)) = training {
            let mut studio = self.studio.lock().unwrap();
            if studio.owner == Some(player) {
                studio.training_status = match &result {
                    Ok(status) | Err(status) => status_rows(status),
                };
                if result.as_deref() == Ok("No training run for this save.") {
                    studio.clear_notice();
                } else {
                    studio.post(result);
                }
            }
        }
    }

    fn block_changed(&self, _: &dyn LevelHost, event: &mut BlockChangedEvent) {
        if event.dimension == horizon_world::level::Dimension::Overworld {
            let pos = event.pos;
            self.replay
                .lock()
                .unwrap()
                .block_changed([pos.x, pos.y, pos.z]);
        }
    }

    fn client_tick_post(&self, host: &mut dyn Host, _: &mut ClientTickPostEvent) {
        self.studio.lock().unwrap().tick(host);
        if host.mod_screen() != Some(studio::ID) {
            self.replay.lock().unwrap().client_tick(in_overworld(host));
        }
    }

    fn world_submit(&self, host: &dyn Host, event: &mut WorldSubmitEvent<'_>) {
        if in_overworld(host) {
            let poses = self.replay.lock().unwrap().poses().collect::<Vec<_>>();
            let colors = [0x28ffff, 0xffaf54, 0xd79aff, 0x9cff6b, 0xff87b4, 0x83aaff];
            for (index, (frame, angles)) in poses.into_iter().enumerate() {
                self.ghost.draw(
                    host,
                    event.draw,
                    frame,
                    angles,
                    colors[index % colors.len()],
                );
            }
        }
    }

    fn world_primitives(&self, host: &dyn Host, event: &mut WorldPrimitivesEvent<'_>) {
        if in_overworld(host) {
            let studio = self.studio.lock().unwrap();
            if studio.preview_destination
                && let Some(detail) = &studio.detail
            {
                detail.draw_destination(event.primitives);
            } else if !studio.hide_markers {
                studio.draft.draw(event.primitives);
            }
        }
        if in_overworld(host)
            && let Some((frame, _)) = self.replay.lock().unwrap().pose()
        {
            let [x, y, z] = frame.position;
            event
                .primitives
                .text([x, y + 2.05, z], "Ghost", 0xffb8dbe4, 0.75)
                .background();
        }
    }

    fn hud(&self, host: &mut dyn Host, event: &mut HudEvent<'_>) {
        let Some(player) = host.player() else { return };
        if player.dimension != OVERWORLD || host.mod_screen() == Some(studio::ID) {
            return;
        }

        let notice = {
            let studio = self.studio.lock().unwrap();
            if studio.preview_destination {
                let mut body = Vec::new();
                if let Some(detail) = &studio.detail {
                    body.push(detail.entry.name.clone());
                }
                body.push("Open Studio to review placement.".into());
                Some(HudNotice::new("Placement preview", HUD_GOLD, body))
            } else if studio.armed
                && studio.creative
                && !studio.hide_guidance
                && host
                    .held()
                    .is_some_and(|(item, _, _)| item == crate::studio_editor::WAND)
            {
                Some(HudNotice::new(
                    studio.draft.step_label(),
                    HUD_MOSS,
                    studio.draft.world_instructions(),
                ))
            } else {
                None
            }
        };
        let notice = notice.or_else(|| {
            let replay = self.replay.lock().unwrap();
            let ghost = replay.replay_view();
            let training = replay.training_view();
            playback_or_training_notice(ghost.as_ref(), training.as_ref())
        });
        let Some(notice) = notice else { return };

        let (width, height) = (event.batch.width, event.batch.height);
        let (bounds, rows) = hud_panel(width, height, event.corners, notice, |line| {
            host.text_width(line)
        });
        if rows.is_empty() {
            return;
        }

        let [x, y, _, h] = bounds;
        host.fill(event.batch, bounds, HUD_SURFACE);
        host.fill(event.batch, [x, y, 2.0, h], rows[0].1 | 0xff000000);
        for (row, (label, color)) in rows.iter().enumerate() {
            host.text(
                event.batch,
                label,
                [x + HUD_PAD, y + HUD_PAD + row as f32 * HUD_ROW],
                *color,
                true,
            );
        }
    }
}

// The pinned tutorial toast is 160 GUI pixels wide even during animation.
const TOAST_WIDTH: f32 = 160.0;
const TOAST_GAP: f32 = 8.0;
const HUD_MAX_WIDTH: f32 = 230.0;
const HUD_PAD: f32 = 6.0;
const HUD_ROW: f32 = 11.0;
const HUD_SURFACE: u32 = 0xe821251f;
const HUD_TEXT: u32 = 0xf3f1e8;
const HUD_MOSS: u32 = 0xb8d792;
const HUD_GOLD: u32 = 0xf4ca83;
const HUD_BLUE: u32 = 0xb8dbe4;

type HudRow = (String, u32);

struct HudNotice {
    title: String,
    accent: u32,
    body: Vec<String>,
}

impl HudNotice {
    fn new(title: impl Into<String>, accent: u32, body: Vec<String>) -> Self {
        Self {
            title: title.into(),
            accent,
            body,
        }
    }
}

fn playback_or_training_notice(
    ghost: Option<&crate::best_loop::ReplayView>,
    training: Option<&crate::best_loop::TrainingView>,
) -> Option<HudNotice> {
    if let Some(ghost) = ghost
        && let Some((tick, end)) = ghost.cursor
    {
        let title = match ghost.source {
            "Best" => "Best ghost",
            "Latest" => "Latest ghost",
            "Swarm" => "Latest swarm",
            "Archive" => "Archived ghost",
            _ => "Replay ghost",
        };
        let mut body = vec![format!("{}  ·  Tick {tick}/{end}", ghost.state)];
        if ghost.outcome.is_some() {
            body.push(ghost.outcome_label().into());
        }
        body.push("Open Studio for controls.".into());
        return Some(HudNotice::new(title, HUD_BLUE, body));
    }
    let run = training.filter(|run| run.active())?;
    let status = if run.stale {
        "Updates delayed"
    } else {
        run.status_label()
    };
    let mut body = Vec::new();
    if let Some(ticks) = run.optimized_ticks {
        body.push(format!("{ticks} optimized ticks"));
    }
    if let (Some(successes), Some(episodes)) = (run.native_successes, run.episodes) {
        body.push(format!("{successes}/{episodes} native completions"));
    }
    if body.is_empty() {
        body.push("Waiting for the first update.".into());
    }
    Some(HudNotice::new(
        format!("Training  ·  {status}"),
        if run.stale { HUD_GOLD } else { HUD_MOSS },
        body,
    ))
}

fn hud_panel(
    width: f32,
    height: f32,
    corners: &mut Corners,
    notice: HudNotice,
    measure: impl Fn(&str) -> f32,
) -> ([f32; 4], Vec<HudRow>) {
    let available = (width - TOAST_WIDTH - TOAST_GAP).min(HUD_MAX_WIDTH) - 2.0 * HUD_PAD;
    if available < 16.0 {
        return ([0.0; 4], Vec::new());
    }
    let labels = std::iter::once((notice.title, notice.accent))
        .chain(notice.body.into_iter().map(|line| (line, HUD_TEXT)));
    let mut rows = Vec::new();
    for (label, color) in labels {
        let mut line = String::new();
        for word in label.split_whitespace() {
            let joined = if line.is_empty() {
                word.to_owned()
            } else {
                format!("{line} {word}")
            };
            if measure(&joined) <= available {
                line = joined;
                continue;
            }
            if !line.is_empty() {
                rows.push((std::mem::take(&mut line), color));
            }
            // Course IDs can be longer than the available width.
            for ch in word.chars() {
                line.push(ch);
                if measure(&line) > available {
                    line.pop();
                    if !line.is_empty() {
                        rows.push((std::mem::take(&mut line), color));
                    }
                    line.push(ch);
                }
            }
        }
        if !line.is_empty() {
            rows.push((line, color));
        }
    }
    let box_width = rows
        .iter()
        .map(|(line, _)| measure(line))
        .fold(0.0, f32::max)
        + 2.0 * HUD_PAD;
    let (x, y) = corners.place(
        Corner::TopLeft,
        box_width,
        rows.len() as f32 * HUD_ROW + 2.0 * HUD_PAD,
    );
    rows.truncate(((height - y - 2.0 * HUD_PAD - 2.0) / HUD_ROW) as usize);
    let box_height = rows.len() as f32 * HUD_ROW + 2.0 * HUD_PAD;
    ([x, y, box_width, box_height], rows)
}

#[cfg(test)]
mod m8_tests {
    use super::*;
    use horizon_client::mod_api::HudBatch;

    #[test]
    fn route_hud_stays_left_of_the_toast_at_audit_sizes() {
        let title = "2 / 3   Mark the route";
        let instructions = [
            "31 objectives marked",
            "Right-click to add an objective.",
            "Shift+left-click to set the finish.",
        ];
        let measure = |text: &str| text.chars().count() as f32 * 6.0;
        for (width, height) in [(800, 540), (960, 640), (1280, 720), (1600, 900)] {
            for dpi in [1, 2] {
                let batch = HudBatch::new([width * dpi, height * dpi]);
                let (width, height) = (batch.width, batch.height);
                let mut corners = Corners::new(width, height, 0.0);
                let ([x, y, w, h], rows) = hud_panel(
                    width,
                    height,
                    &mut corners,
                    HudNotice::new(title, HUD_MOSS, instructions.map(str::to_owned).into()),
                    measure,
                );
                assert!(x >= 0.0 && y >= 0.0 && y + h <= height);
                assert!(x + w < width - TOAST_WIDTH && w <= HUD_MAX_WIDTH);
                assert!(
                    rows.iter()
                        .all(|(line, _)| measure(line) + 2.0 * HUD_PAD <= w)
                );
                assert_eq!(
                    rows.iter()
                        .flat_map(|(line, _)| line.split_whitespace())
                        .collect::<Vec<_>>(),
                    std::iter::once(title)
                        .chain(instructions)
                        .flat_map(str::split_whitespace)
                        .collect::<Vec<_>>(),
                );
            }
        }
    }
}
