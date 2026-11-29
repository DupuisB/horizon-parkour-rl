use crate::{
    authoring::validate_name,
    course::Course,
    replay::{Replay, Status},
    replay_files::ReplayDirectory,
    run_index::{INDEX_NAME, Index, progress, ticks},
    training::{clean_line, helper, managed_root, validate_snapshots},
};
use horizon_client::mod_api::{NativeCommand, RegisterCommandsEvent};
use serde::Deserialize;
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
    managed: Option<Catalog>,
    pending: Option<Pending>,
}

struct Catalog {
    index: Index,
    directory: Arc<ReplayDirectory>,
    root: PathBuf,
    warning: Option<String>,
}

struct Pending {
    player: u128,
    worker: JoinHandle<Result<Work, String>>,
    selection: bool,
    canceled: bool,
}

pub enum Loaded {
    Refreshed(String),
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
    Index {
        archive: Result<Option<Catalog>, String>,
        managed: Option<Result<Option<Catalog>, String>>,
    },
    Snapshot(Box<Selection>),
}

#[derive(Clone)]
pub struct StudioRun {
    pub id: String,
    pub course: String,
    pub status: &'static str,
    pub active: bool,
    pub elapsed_seconds: Option<f64>,
    pub env_ticks: Option<u64>,
    pub snapshots: Vec<StudioSnapshot>,
}

#[derive(Clone)]
pub struct StudioSnapshot {
    pub id: String,
    pub ticks: u64,
    pub outcome: Status,
}

impl Browser {
    pub fn register(event: &mut RegisterCommandsEvent<'_>) {
        event.commands.extend(
            USAGES
                .iter()
                .map(|usage| NativeCommand::op(&format!("parkour runs {usage}"), 2)),
        );
    }

    pub fn studio_runs(&self) -> Vec<StudioRun> {
        use crate::run_index::TrainingStatus;
        use std::cmp::Reverse;

        let mut runs = [self.catalog.as_ref(), self.managed.as_ref()]
            .into_iter()
            .flatten()
            .flat_map(|catalog| &catalog.index.runs)
            .collect::<Vec<_>>();
        let is_active = |status: TrainingStatus| {
            matches!(
                status,
                TrainingStatus::Starting | TrainingStatus::Running | TrainingStatus::Finalizing
            )
        };
        runs.sort_by_key(|run| (!is_active(run.status), Reverse(&run.id)));
        runs.dedup_by(|a, b| a.id == b.id);
        runs.into_iter()
            .map(|run| {
                let mut snapshots = run
                    .snapshots
                    .iter()
                    .map(|snapshot| StudioSnapshot {
                        id: snapshot.id.clone(),
                        ticks: snapshot.training_ticks,
                        outcome: snapshot.outcome,
                    })
                    .collect::<Vec<_>>();
                snapshots.sort_by_key(|snapshot| {
                    (
                        snapshot.outcome != Status::Success,
                        std::cmp::Reverse(snapshot.ticks),
                    )
                });
                StudioRun {
                    id: run.id.clone(),
                    course: run.course_id.clone(),
                    status: run.status.label(),
                    active: is_active(run.status),
                    elapsed_seconds: run.elapsed_seconds,
                    env_ticks: run.env_ticks,
                    snapshots,
                }
            })
            .collect()
    }

    pub fn command(&mut self, player: u128, owner: bool, args: &[&str]) -> Result<String, String> {
        let catalogs = [
            self.catalog.as_ref(),
            self.managed.as_ref().filter(|_| owner),
        ];
        if args == ["refresh"]
            || (args.first() == Some(&"list") && catalogs.iter().all(Option::is_none))
        {
            return self.refresh(player, owner);
        }
        let lookup = |id: &str| {
            validate_name(id)?;
            catalogs
                .iter()
                .flatten()
                .find_map(|catalog| {
                    catalog
                        .index
                        .runs
                        .iter()
                        .find(|run| run.id == id)
                        .map(|run| (catalog, run))
                })
                .ok_or_else(|| format!("Experiment {id} is unavailable. Use /parkour runs list."))
        };

        match args {
            ["list", page @ ..] => {
                let mut runs = catalogs.iter().flatten()
                    .flat_map(|catalog| &catalog.index.runs).collect::<Vec<_>>();
                runs.sort_by(|a, b| a.id.cmp(&b.id));
                runs.dedup_by(|a, b| a.id == b.id);
                page_of("Experiments", page, &runs, |run| {
                    format!("{} | {} | {} | {} snapshots",
                        run.id, run.course_id, run.status.label(), run.snapshots.len())
                })
            }
            ["show", id] => {
                let (_, run) = lookup(id)?;
                Ok(format!("{}\n{}\nArchive {} | Seed {} | Started {}\n{} snapshots | Report {}",
                    run.summary(), run.completion_summary(), run.archive_id, ticks(run.seed),
                    run.started_utc.as_deref().unwrap_or("unavailable"),
                    run.snapshots.len(),
                    run.report.as_ref().map_or("unavailable".into(), |_| format!("/parkour runs report {}", run.id))))
            }
            ["report", id] => {
                let (catalog, run) = lookup(id)?;
                let path = run.report.as_ref().ok_or("HTML report unavailable for this experiment.")?;
                Ok(format!("Open the HTML report in a browser: {}", catalog.root.join(path).display()))
            }
            ["snapshots", id, page @ ..] => {
                let (_, run) = lookup(id)?;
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
                let (catalog, run) = lookup(id)?;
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

    fn refresh(&mut self, player: u128, owner: bool) -> Result<String, String> {
        self.start(player, false, move || {
            Ok(Work::Index {
                archive: open_archive(),
                managed: owner.then(open_managed),
            })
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
            Work::Index { archive, managed } => {
                let mut warnings = Vec::new();
                update_catalog(&mut self.catalog, archive, &mut warnings);
                let owner = managed.is_some();
                if let Some(managed) = managed {
                    update_catalog(&mut self.managed, managed, &mut warnings);
                }
                let mut ids = [
                    self.catalog.as_ref(),
                    self.managed.as_ref().filter(|_| owner),
                ]
                .into_iter()
                .flatten()
                .flat_map(|catalog| &catalog.index.runs)
                .map(|run| run.id.as_str())
                .collect::<Vec<_>>();
                ids.sort_unstable();
                ids.dedup();
                let count = ids.len();
                let note = if warnings.is_empty() {
                    String::new()
                } else {
                    format!(" Warning: {}", clean_line(&warnings.join(" | "), 280))
                };
                Loaded::Refreshed(format!(
                    "Experiment index ready ({count} runs). Use /parkour runs list.{note}"
                ))
            }
            Work::Snapshot(selection) => Loaded::Snapshot(selection),
        });
        Some((pending.player, result))
    }
}

fn update_catalog(
    current: &mut Option<Catalog>,
    next: Result<Option<Catalog>, String>,
    warnings: &mut Vec<String>,
) {
    match next {
        Ok(mut next) => {
            warnings.extend(next.as_mut().and_then(|catalog| catalog.warning.take()));
            *current = next;
        }
        Err(error) => warnings.push(error),
    }
}

fn open_archive() -> Result<Option<Catalog>, String> {
    let root = env::var_os("PARKOUR_EXPERIMENT_DIR")
        .map(PathBuf::from)
        .ok_or("Missing PARKOUR_EXPERIMENT_DIR. Launch via scripts/native-client.sh.")?;
    let root = std::path::absolute(root).map_err(|error| error.to_string())?;
    if !root
        .join(INDEX_NAME)
        .try_exists()
        .map_err(|error| error.to_string())?
    {
        return Ok(None);
    }
    let (index, directory) = Index::open(&root)?;
    Ok(Some(Catalog {
        index,
        directory: Arc::new(directory),
        root,
        warning: None,
    }))
}

fn open_managed() -> Result<Option<Catalog>, String> {
    let Some(root) = managed_root().filter(|root| root.is_dir()) else {
        return Ok(None);
    };
    #[derive(Deserialize)]
    struct Manifest {
        index: serde_json::Value,
        warning: Option<String>,
    }
    let manifest: Manifest = serde_json::from_str(&helper(&["refresh"])?)
        .map_err(|error| format!("Invalid training manifest: {error}"))?;
    let directory = ReplayDirectory::open(&root)?;
    let mut index = Index::from_archive(&directory, &manifest.index.to_string())?;
    let mut skipped = 0;
    for run in &mut index.runs {
        skipped += validate_snapshots(&directory, run);
    }
    let warning = manifest.warning.or_else(|| {
        (skipped > 0).then(|| format!("{skipped} invalid training snapshots skipped."))
    });
    Ok(Some(Catalog {
        index,
        directory: Arc::new(directory),
        root,
        warning,
    }))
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
