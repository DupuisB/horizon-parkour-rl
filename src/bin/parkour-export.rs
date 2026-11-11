//! Course-only backend invoked by the native client's background export worker.

use horizon_parkour_rl::{
    authoring::{Cell, Snapshot, validate_name},
    course::{
        Block, BlockId, BlockPos, Course, CourseError, CourseId, FORMAT_VERSION, Goal,
        ROUTE_VERSION, Route, Spawn,
    },
};
use std::{env, error::Error, fs, io, path::PathBuf, process::ExitCode};

fn block_pos([x, y, z]: Cell) -> BlockPos {
    BlockPos { x, y, z }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (copy, directory, name) = match args.as_slice() {
        [directory, name] => (false, directory, name),
        [flag, directory, name] if flag == "--copy" => (true, directory, name),
        _ => return Err("Usage: parkour-export [--copy] <directory> <name> (reads stdin)".into()),
    };
    let name = name.to_str().ok_or("Course name must be UTF-8.")?;
    validate_name(name)?;
    let course = if copy {
        let mut course: Course = serde_json::from_reader(io::stdin().lock())?;
        course.id = CourseId(name.into());
        course
    } else {
        from_snapshot(name, serde_json::from_reader(io::stdin().lock())?)?
    };
    publish(directory.into(), name, &course)
}

fn from_snapshot(name: &str, snapshot: Snapshot) -> Result<Course, Box<dyn Error>> {
    let mut blocks = Vec::with_capacity(snapshot.blocks.len());
    for (cell, state) in snapshot.blocks {
        blocks.push(Block {
            position: block_pos(cell),
            id: BlockId::try_from(state).map_err(|error| format!("{error} at {cell:?}"))?,
        });
    }
    let target = block_pos(snapshot.goal);
    Ok(Course {
        format_version: FORMAT_VERSION,
        id: CourseId(name.into()),
        blocks,
        spawn: Spawn {
            position: snapshot.spawn.position,
            yaw: snapshot.spawn.yaw,
            pitch: snapshot.spawn.pitch,
        },
        goal: Goal {
            min: target,
            max: snapshot.goal_max.map_or(target, block_pos),
        },
        route: (!snapshot.route.is_empty()).then(|| Route {
            version: ROUTE_VERSION,
            targets: snapshot.route.into_iter().map(block_pos).collect(),
        }),
    })
}

fn publish(directory: PathBuf, name: &str, course: &Course) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(&directory)?;
    let path = directory.canonicalize()?.join(format!("{name}.json"));
    match course.save_new(&path) {
        Err(CourseError::Io(error)) if error.kind() == io::ErrorKind::AlreadyExists => {
            return Err(format!(
                "{} already exists. Choose a different name.",
                path.display()
            )
            .into());
        }
        result => result?,
    }
    println!("Saved {} blocks to {}", course.blocks.len(), path.display());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
