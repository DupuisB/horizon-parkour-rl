mod overlay;
mod replay;
mod scene;
mod view;

use horizon_client_lib::{
    Result,
    gfx::{Renderer, ScreenshotRequest},
};
use horizon_parkour_rl::course::Course;
use replay::{Replay, TICK};
use scene::Scene;
use std::{
    env,
    path::{Path, PathBuf},
    process::ExitCode,
    sync::Arc,
    time::Instant,
};
use view::{CameraMode, View};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

const USAGE: &str = "Usage: replay-viewer --example m6a6|m6b3|m6b4-success|m6b4-lateral
       replay-viewer --course COURSE.json [--trace EPISODE.json]
Append --camera follow|fixed to select the initial view (default follow).
Append --snapshot TICK OUTPUT.png to capture a frame and exit.
Space plays or pauses. Left/Right step. R resets to tick 0. Esc closes.
C switches cameras. J/L and I/K orbit. U/O zoom. V toggles trajectory and goal.";

struct Viewer {
    scene: Scene,
    course: Course,
    replay: Option<Replay>,
    view: View,
    next_tick: Option<Instant>,
    display: Option<(Arc<Window>, Renderer)>,
    snapshot: Option<PathBuf>,
    error: Option<Box<dyn std::error::Error>>,
}

impl Viewer {
    fn open(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let window = Arc::new(event_loop.create_window(
            Window::default_attributes().with_inner_size(LogicalSize::new(960, 640)),
        )?);
        let mut renderer = self.scene.renderer(window.clone())?;
        if let Some(path) = &self.snapshot {
            renderer.screenshot = Some(ScreenshotRequest {
                path: path.clone(),
                size: None,
                scaled: false,
            });
        }
        window.request_redraw();
        self.display = Some((window, renderer));
        Ok(())
    }

    fn redraw(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let Some((window, renderer)) = &mut self.display else {
            return Ok(());
        };
        let label = match &self.replay {
            Some(replay) => {
                let frame = replay.current();
                format!(
                    "tick {}/{} · {:?}",
                    frame.tick,
                    replay.last_tick(),
                    frame.status
                )
            }
            None => "spawn".into(),
        };
        let camera = self.view.mode.label();
        let overlay = if self.view.overlay { "on" } else { "off" };
        window.set_title(&format!(
            "Horizon Replay · {} · {label} · {camera} · overlay {overlay}",
            self.course.id.0
        ));
        self.scene
            .draw(renderer, &self.course, self.replay.as_ref(), &self.view)?;
        if let Some(path) = &self.snapshot {
            if let Some(result) = renderer.screenshot_result.take() {
                let [width, height] = result?;
                println!("Saved {width}×{height} to {} ({label})", path.display());
                event_loop.exit();
            } else {
                window.request_redraw();
            }
        }
        Ok(())
    }

    fn key(&mut self, code: KeyCode) {
        if !self.view.key(code) {
            let Some(replay) = &mut self.replay else {
                return;
            };
            let tick = replay.current().tick;
            match code {
                KeyCode::Space => {
                    self.next_tick = if self.next_tick.is_none() && tick < replay.last_tick() {
                        Some(Instant::now() + TICK)
                    } else {
                        None
                    };
                    return;
                }
                KeyCode::ArrowLeft => replay.seek(tick.saturating_sub(1)),
                KeyCode::ArrowRight => replay.seek(tick.saturating_add(1)),
                KeyCode::KeyR => replay.seek(0),
                _ => return,
            }
            self.next_tick = None;
        }
        if let Some((window, _)) = &self.display {
            window.request_redraw();
        }
    }
}

impl ApplicationHandler for Viewer {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.display.is_none()
            && let Err(error) = self.open(event_loop)
        {
            self.error = Some(error);
            event_loop.exit();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some((window, renderer)) = &mut self.display {
                    renderer.resize(size.width, size.height);
                    window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(error) = self.redraw(event_loop) {
                    self.error = Some(error);
                    event_loop.exit();
                }
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed
                    && !event.repeat
                    && let PhysicalKey::Code(code) = event.physical_key =>
            {
                if code == KeyCode::Escape {
                    event_loop.exit();
                } else if self.snapshot.is_none() {
                    self.key(code);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let (Some(deadline), Some(replay), Some((window, _))) =
            (self.next_tick, &mut self.replay, &self.display)
        {
            let now = Instant::now();
            if now >= deadline {
                replay.seek(replay.current().tick + 1);
                window.request_redraw();
                self.next_tick = (replay.current().tick < replay.last_tick()).then_some(now + TICK);
            }
        }
        event_loop.set_control_flow(
            self.next_tick
                .map_or(ControlFlow::Wait, ControlFlow::WaitUntil),
        );
    }
}

fn run() -> Result<()> {
    let mut args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() == 1 && (args[0] == "--help" || args[0] == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let capture = if args.len() >= 3 && args[args.len() - 3] == "--snapshot" {
        let suffix = args.split_off(args.len() - 3);
        let tick: u32 = suffix[1].to_str().ok_or("invalid snapshot tick")?.parse()?;
        Some((tick, PathBuf::from(&suffix[2])))
    } else {
        None
    };
    let mode = if args.len() >= 2 && args[args.len() - 2] == "--camera" {
        let option = args.pop().expect("camera mode argument");
        args.pop();
        match option.to_str() {
            Some("follow") => CameraMode::Follow,
            Some("fixed") => CameraMode::Fixed,
            _ => return Err("expected --camera follow or --camera fixed".into()),
        }
    } else {
        CameraMode::Follow
    };
    let (course, mut replay) = match args.as_slice() {
        [flag, name] if flag == "--example" => {
            let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
            let (course, replay) = replay::example(repo, name.to_str().ok_or("invalid example")?)?;
            (course, Some(replay))
        }
        [flag, course] if flag == "--course" => (Course::load(course)?, None),
        [flag, course, trace_flag, trace] if flag == "--course" && trace_flag == "--trace" => {
            let course = Course::load(course)?;
            let replay = Replay::load(&course, Path::new(trace))?;
            (course, Some(replay))
        }
        _ => return Err(USAGE.into()),
    };
    let snapshot = if let Some((tick, path)) = capture {
        if tick > replay.as_ref().map_or(0, Replay::last_tick) {
            return Err("snapshot tick is beyond the last frame".into());
        }
        if let Some(replay) = &mut replay {
            replay.seek(tick);
        }
        Some(path)
    } else {
        None
    };
    let root = env::var_os("HORIZON_RESOURCES")
        .ok_or("set HORIZON_RESOURCES to the prepared Minecraft 26.3 bundle")?;
    let event_loop = EventLoop::new()?;
    let scene = Scene::load(Path::new(&root), &course, replay.as_ref())?;
    let mut view = View::new(&course, replay.as_ref());
    view.mode = mode;
    let mut viewer = Viewer {
        scene,
        course,
        replay,
        view,
        next_tick: None,
        display: None,
        snapshot,
        error: None,
    };
    event_loop.run_app(&mut viewer)?;
    viewer.error.map_or(Ok(()), Err)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("replay-viewer: {error}");
            ExitCode::FAILURE
        }
    }
}
