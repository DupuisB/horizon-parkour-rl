use crate::{
    authoring::validate_name,
    course::Course,
    replay::{Replay, Status},
    replay_files::ReplayDirectory,
    run_index::{Index, progress, ticks},
};
use horizon_client::mod_api::{NativeCommand, RegisterCommandsEvent};
use std::{
    env,
    path::PathBuf,
    sync::Arc,
    thread::{self, JoinHandle},
};

const USAGES: [&str; 6] = [
    "list [page:integer]",
    "show <run:word>",
    "snapshots <run:word> [page:integer]",
    "play <run:word> <snapshot:word>",
    "report <run:word>",
    "refresh",
];

#[derive(Default)]
pub struct Browser {
    catalog: Option<Catalog>,
    pending: Option<Pending>,
}

struct Catalog {
    index: Index,
    directory: Arc<ReplayDirectory>,
    root: PathBuf,
}

struct Pending {
    player: u128,
    worker: JoinHandle<Result<Work, String>>,
    selection: bool,
    canceled: bool,
}

pub enum Loaded {
    Refreshed,
    Snapshot(Box<Selection>),
}

pub struct Selection {
    pub label: SnapshotLabel,
    pub course: Course,
    pub replay: Replay,
}

pub struct SnapshotLabel {
    pub run: String,
    pub id: String,
    pub training_ticks: u64,
    pub outcome: Status,
}

enum Work {
    Index(Catalog),
    Snapshot(Box<Selection>),
}

impl Browser {
    pub fn register(event: &mut RegisterCommandsEvent<'_>) {
        event.commands.extend(
            USAGES
                .iter()
                .map(|usage| NativeCommand::op(&format!("parkour runs {usage}"), 2)),
        );
    }

    pub fn command(&mut self, player: u128, args: &[&str]) -> Result<String, String> {
        match args {
            ["refresh"] | ["list"] if self.catalog.is_none() => return self.refresh(player),
            ["refresh"] => return self.refresh(player),
            _ => {}
        }
        let catalog = self
            .catalog
            .as_ref()
            .ok_or("Use /parkour runs refresh to load the experiment index.")?;

        match args {
            ["list", page @ ..] => {
                page_of("Experiments", page, &catalog.index.runs, |run| {
                    format!("{} | {} | {} | {} snapshots",
                        run.id, run.course_id, run.status.label(), run.snapshots.len())
                })
            }
            ["show", id] => {
                let run = catalog.index.run(id)?;
                Ok(format!("{}\n{}\nArchive {} | Seed {} | Started {}\n{} snapshots | Report {}",
                    run.summary(), run.completion_summary(), run.archive_id, ticks(run.seed),
                    run.started_utc.as_deref().unwrap_or("unavailable"),
                    run.snapshots.len(),
                    run.report.as_ref().map_or("unavailable".into(), |_| format!("/parkour runs report {}", run.id))))
            }
            ["report", id] => {
                let run = catalog.index.run(id)?;
                let path = run.report.as_ref().ok_or("HTML report unavailable for this experiment.")?;
                Ok(format!("Open the HTML report in a browser: {}", catalog.root.join(path).display()))
            }
            ["snapshots", id, page @ ..] => {
                let run = catalog.index.run(id)?;
                if run.snapshots.is_empty() {
                    return Ok(format!("{} has no available recorded evaluation traces.", run.id));
                }
                page_of(&format!("{} snapshots", run.id), page, &run.snapshots, |snapshot| {
                    let tags = snapshot.tags.iter().map(|tag| tag.label()).collect::<Vec<_>>().join(", ");
                    let tags = if tags.is_empty() { String::new() } else { format!(" ({tags})") };
                    format!("{}{tags} | Step {} | {:?} | {}",
                        snapshot.id, snapshot.training_ticks, snapshot.outcome, progress(snapshot.progress))
                })
            }
            ["play", id, snapshot_id] => {
                validate_name(snapshot_id)?;
                let run = catalog.index.run(id)?;
                let snapshot = run.snapshot(snapshot_id)?.clone();
                let directory = catalog.directory.clone();
                let course = run.course.clone();
                let course_id = run.course_id.clone();
                let label = SnapshotLabel {
                    run: run.id.clone(), id: snapshot.id.clone(),
                    training_ticks: snapshot.training_ticks, outcome: snapshot.outcome,
                };
                let message = format!("Loading {} step {}…", run.id, label.training_ticks);
                self.start(player, true, move || {
                    let (course, replay) = crate::run_index::load_snapshot(&directory, &course, &course_id, &snapshot)?;
                    Ok(Work::Snapshot(Box::new(Selection { label, course, replay })))
                })?;
                Ok(message)
            }
            _ => Err("Use /parkour runs list, show RUN, snapshots RUN [PAGE], play RUN SNAPSHOT, report RUN or refresh.".into()),
        }
    }

    fn refresh(&mut self, player: u128) -> Result<String, String> {
        self.start(player, false, || {
            let root = env::var_os("PARKOUR_EXPERIMENT_DIR")
                .map(PathBuf::from)
                .ok_or("Missing PARKOUR_EXPERIMENT_DIR. Launch via scripts/native-client.sh.")?;
            let root = std::path::absolute(root).map_err(|error| error.to_string())?;
            let (index, directory) = Index::open(&root)?;
            Ok(Work::Index(Catalog {
                index,
                directory: Arc::new(directory),
                root,
            }))
        })?;
        Ok("Refreshing the experiment index…".into())
    }

    fn start(
        &mut self,
        player: u128,
        selection: bool,
        work: impl FnOnce() -> Result<Work, String> + Send + 'static,
    ) -> Result<(), String> {
        if self.pending.is_some() {
            return Err("An experiment request is already running. Wait for its result.".into());
        }
        let worker = thread::Builder::new()
            .name("parkour-runs".into())
            .spawn(work)
            .map_err(|error| format!("Could not start experiment worker: {error}"))?;
        self.pending = Some(Pending {
            player,
            worker,
            selection,
            canceled: false,
        });
        Ok(())
    }

    pub fn cancel_selection(&mut self) {
        if let Some(pending) = &mut self.pending
            && pending.selection
        {
            pending.canceled = true;
        }
    }

    pub fn finish(&mut self) -> Option<(u128, Result<Loaded, String>)> {
        if !self
            .pending
            .as_ref()
            .is_some_and(|pending| pending.worker.is_finished())
        {
            return None;
        }
        let pending = self.pending.take().unwrap();
        let result = pending
            .worker
            .join()
            .unwrap_or_else(|_| Err("The experiment worker stopped unexpectedly.".into()));
        if pending.canceled {
            return None;
        }
        let result = result.map(|work| match work {
            Work::Index(catalog) => {
                self.catalog = Some(catalog);
                Loaded::Refreshed
            }
            Work::Snapshot(selection) => Loaded::Snapshot(selection),
        });
        Some((pending.player, result))
    }

    pub fn refreshed(&self) -> String {
        let count = self.catalog.as_ref().unwrap().index.runs.len();
        format!("Experiment index ready ({count} runs). Use /parkour runs list.")
    }
}

fn page_of<T>(
    title: &str,
    page: &[&str],
    items: &[T],
    label: impl Fn(&T) -> String,
) -> Result<String, String> {
    const ROWS: usize = 5;
    let pages = items.len().div_ceil(ROWS).max(1);
    let index = match page {
        [] => 1,
        [word] => word
            .parse()
            .ok()
            .filter(|page| (1..=pages).contains(page))
            .ok_or_else(|| format!("Choose a page between 1 and {pages}."))?,
        _ => return Err("Expected at most one page number.".into()),
    };
    let mut lines = vec![format!("{title} | Page {index}/{pages}")];
    lines.extend(items.iter().skip((index - 1) * ROWS).take(ROWS).map(label));
    Ok(lines.join("\n"))
}
