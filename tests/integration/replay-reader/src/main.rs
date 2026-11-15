//! Test the production file reader against Python-published bytes, without a game.
#![allow(dead_code)]
#[path = "../../../../native/parkour-ai/archived_config.rs"]
mod archived_config;
#[path = "../../../../src/authoring.rs"]
mod authoring;
#[path = "../../../../native/parkour-ai/best_files.rs"]
mod best_files;
#[path = "../../../../src/course.rs"]
mod course;
#[path = "../../../../src/replay.rs"]
mod replay;
#[path = "../../../../native/parkour-ai/replay_files.rs"]
mod replay_files;
#[path = "../../../../native/parkour-ai/replay_geometry.rs"]
mod replay_geometry;
#[path = "../../../../rl-config/src/lib.rs"]
mod resolved_config;
#[path = "../../../../native/parkour-ai/studio_profiles.rs"]
mod studio_profiles;
mod training {
    pub const LAUNCH_GUIDANCE: &str = "Configure the disposable run and control roots.";

    pub fn managed_root() -> Option<std::path::PathBuf> {
        std::env::var_os("PARKOUR_TRAIN_DIR").map(std::path::PathBuf::from)
    }
}

use best_files::{Batch, Discovery, Mode, SWARM_READS, SWARM_TRACE_BYTES};

fn sample(world: char, previous: &str, mode: Mode, known: u64) -> Discovery {
    let world = world.to_string().repeat(64);
    best_files::sample(
        &world,
        Some(previous),
        Some(mode),
        known,
        (-64, 384),
        [0.6, 1.8],
    )
    .unwrap()
}

fn load(run: &str, mode: Mode, known: u64) -> Batch {
    let Discovery::Associated(result) = sample('a', run, mode, known) else {
        panic!("expected a save-scoped run");
    };
    assert_eq!(result.run, run);
    assert_eq!(result.metrics.unwrap().status, "completed");
    result.candidates.unwrap()
}

fn episodes(batch: &Batch) -> Vec<u64> {
    batch
        .recordings
        .iter()
        .map(|c| c.manifest.episode)
        .collect()
}

fn verify_geometry(run: &str, batch: &Batch) {
    assert!(
        batch
            .recordings
            .iter()
            .map(|c| c.source_bytes)
            .sum::<usize>()
            <= SWARM_READS * SWARM_TRACE_BYTES as usize
    );
    let root = training::managed_root().unwrap().join(run);
    let course =
        course::Course::from_json(&std::fs::read_to_string(root.join("course.json")).unwrap())
            .unwrap();
    for candidate in &batch.recordings {
        candidate
            .geometry
            .validate(
                |_| true,
                |cell| {
                    Some(
                        course
                            .blocks
                            .iter()
                            .find(|b| [b.position.x, b.position.y, b.position.z] == cell)
                            .map_or("minecraft:air", |b| match b.id {
                                course::BlockId::Stone => "minecraft:stone",
                                course::BlockId::Cobblestone => "minecraft:cobblestone",
                            })
                            .to_owned(),
                    )
                },
            )
            .unwrap();
        assert!(
            candidate
                .geometry
                .validate(|_| true, |_| Some("minecraft:air".into()))
                .is_err()
        );
    }
}

fn legacy() {
    let run = "run-synthetic";
    assert_eq!(episodes(&load(run, Mode::Best, 0)), [1]);
    assert_eq!(episodes(&load(run, Mode::Latest, 1)), [32]);
    assert_eq!(episodes(&load(run, Mode::Swarm, 0)), [32]);
    let batch = load(run, Mode::Swarm, 1);
    assert_eq!(batch.attempted, SWARM_READS);
    assert_eq!(batch.through, 32);
    assert_eq!(batch.skipped, 25); // 23 coalesced, one missing, one corrupt.
    assert_eq!(episodes(&batch), [25, 27, 29, 30, 31, 32]);
    assert!(batch.diagnostic.is_some());
    verify_geometry(run, &batch);
    assert_eq!(load(run, Mode::Swarm, batch.through).attempted, 0);
    println!(
        "Legacy producer -> native reader: Best=1 Latest=32 Swarm={:?}, 8 reads, 25 skips",
        episodes(&batch)
    );
}

fn managed(damaged: bool) {
    let run = "run-managed";
    assert_eq!(episodes(&load(run, Mode::Best, 0)), [1]);
    assert_eq!(episodes(&load(run, Mode::Latest, 1)), [2000]);
    assert_eq!(episodes(&load(run, Mode::Swarm, 0)), [2000]);
    let batch = load(run, Mode::Swarm, 1);
    assert_eq!((batch.through, batch.attempted), (2000, 7));
    if damaged {
        assert_eq!(episodes(&batch), [1993, 1994, 1995, 1999, 2000]);
        assert_eq!(batch.skipped, 1994);
        assert!(
            batch
                .diagnostic
                .as_deref()
                .unwrap()
                .contains("SHA-256 mismatch")
        );
    } else {
        assert_eq!(episodes(&batch), [1993, 1994, 1995, 1997, 1998, 1999, 2000]);
        assert_eq!(batch.skipped, 1992);
        assert!(batch.diagnostic.is_none()); // Retired/coalesced and reserved-out episodes.
    }
    verify_geometry(run, &batch);
    assert_eq!(load(run, Mode::Swarm, batch.through).attempted, 0);
    let Discovery::Associated(other) = sample('b', run, Mode::Swarm, 2000) else {
        panic!("expected the second save's run");
    };
    assert_eq!(
        (other.run.as_str(), other.course.as_str()),
        ("run-other-save", "flat-platform")
    );
    assert_eq!(episodes(&other.candidates.unwrap()), [2]);
    let Discovery::Associated(reopened) = sample('a', "run-other-save", Mode::Best, 2) else {
        panic!("expected the reopened save's run");
    };
    assert_eq!(
        (reopened.run.as_str(), reopened.course.as_str()),
        (run, "diagonal-jump")
    );
    assert_eq!(episodes(&reopened.candidates.unwrap()), [1]);
    let Discovery::Unassociated(Some(background)) = sample('c', run, Mode::Best, 0) else {
        panic!("unexpected playback in the unassociated save");
    };
    assert_eq!(
        background,
        if damaged {
            "Latest run belongs to another save"
        } else {
            "Latest run has no save association"
        }
    );
    println!(
        "Managed producer -> native reader: damaged={damaged} Best=1 Latest=2000 Swarm={:?}, {} reads, {} skips",
        episodes(&batch),
        batch.attempted,
        batch.skipped
    );
}

fn ordered() {
    let run = "run-ordered";
    let Discovery::Associated(reopened) = sample('a', "run-other-save", Mode::Best, 2) else {
        panic!("expected the reopened save's ordered route");
    };
    assert_eq!(reopened.run, run);
    assert!(reopened.metrics.unwrap().ordered_route);
    let best = reopened.candidates.unwrap();
    let latest = load(run, Mode::Latest, 1);
    assert_eq!(episodes(&best), [1]);
    assert_eq!(episodes(&latest), [2]);
    verify_geometry(run, &best);
    verify_geometry(run, &latest);
    assert!(matches!(
        sample('c', run, Mode::Best, 0),
        Discovery::Unassociated(_)
    ));
    println!(
        "Ordered route producer -> reopened save: Best=1 Latest=2, isolated from other saves."
    );
}

fn archived(path: &std::path::Path, trace: &std::path::Path, experimental: bool) {
    let course = course::Course::from_json(&std::fs::read_to_string(path).unwrap()).unwrap();
    let trace = std::fs::read_to_string(trace).unwrap();
    if experimental {
        let episode: replay::Episode = serde_json::from_str(&trace).unwrap();
        assert_eq!(episode.action_version, Some(6));
        let replay = replay::Replay::new(&course, episode).unwrap();
        assert!(replay.last_tick() > 0);
        assert!(matches!(replay_files::parse_recording(&course, &trace),
            Err(error) if error.contains("Unsupported replay action version 6")));
        println!("Standalone v6 runner replay decoded; native managed reader rejected v6.");
    } else {
        let (mut replay, _) = replay_files::parse_recording(&course, &trace).unwrap();
        assert_eq!(replay.last_tick(), 38);
        replay.seek(38);
        assert_eq!(replay.current().status, replay::Status::Success);
        replay.seek(0);
        assert_eq!(replay.current().status, replay::Status::Running);
        println!("Archived v4 trace decoded and replayed across tick 0 and success at 38.");
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode] if mode == "legacy" => legacy(),
        [mode] if mode == "managed" => managed(false),
        [mode] if mode == "damaged" => managed(true),
        [mode] if mode == "ordered" => ordered(),
        [mode] if mode == "held" => {
            let run = "run-held";
            let best = load(run, Mode::Best, 0);
            let latest = load(run, Mode::Latest, 1);
            assert_eq!(episodes(&best), [1]);
            assert_eq!(episodes(&latest), [2]);
            verify_geometry(run, &best);
            verify_geometry(run, &latest);
            println!("Held action v7 producer -> native reader: Best=1 Latest=2.");
        }
        [mode, course, trace] if mode == "archived" || mode == "experimental" => {
            archived(course.as_ref(), trace.as_ref(), mode == "experimental");
        }
        _ => panic!("expected legacy, managed, damaged, ordered, held, archived or experimental"),
    }
}
