//! Test the production file reader against Python-published bytes, without a game.
#![allow(dead_code)]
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
mod training {
    pub fn managed_root() -> Option<std::path::PathBuf> {
        std::env::var_os("PARKOUR_TRAIN_DIR").map(std::path::PathBuf::from)
    }
}

use best_files::{Batch, Mode, SWARM_READS, SWARM_TRACE_BYTES};

fn load(mode: Mode, known: u64) -> Batch {
    let result = best_files::sample(
        Some("run-synthetic".into()),
        Some(mode),
        known,
        (-64, 384),
        [0.6, 1.8],
    )
    .unwrap();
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

fn main() {
    assert_eq!(episodes(&load(Mode::Best, 0)), [1]);
    assert_eq!(episodes(&load(Mode::Latest, 1)), [32]);
    assert_eq!(episodes(&load(Mode::Swarm, 0)), [32]);
    let batch = load(Mode::Swarm, 1);
    assert_eq!(batch.attempted, SWARM_READS);
    assert_eq!(batch.through, 32);
    assert_eq!(batch.skipped, 25); // 23 coalesced, one missing, one corrupt.
    assert_eq!(episodes(&batch), [25, 27, 29, 30, 31, 32]);
    assert!(batch.diagnostic.is_some());
    assert!(
        batch
            .recordings
            .iter()
            .map(|c| c.source_bytes)
            .sum::<usize>()
            <= SWARM_READS * SWARM_TRACE_BYTES as usize
    );
    let root = training::managed_root().unwrap().join("run-synthetic");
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
    assert_eq!(load(Mode::Swarm, batch.through).attempted, 0);
    println!(
        "Python -> Rust contract passed: Best=1 Latest=32 Swarm={:?}, 8 reads, 25 skips, geometry strict",
        episodes(&batch)
    );
}
