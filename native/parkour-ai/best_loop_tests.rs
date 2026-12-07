use super::*;
use crate::best_files::parkour_replay_tests::example;

#[test]
fn training_view_compares_distinct_evaluations_only_within_the_same_run() {
    let metrics = |tick| {
        serde_json::from_value(serde_json::json!({
            "status": "running",
            "trained_ticks": tick,
            "training_successes": 0,
            "training_episodes": 12,
            "best_training_progress": 0.99,
            "latest_evaluation": {
                "trained_ticks": tick,
                "sampled_success_rate": 0.25,
                "greedy_success_rate": 0.0,
            },
        }))
        .unwrap()
    };
    let mut live = BestLoop::default();
    live.update_training_metrics("run-a".into(), "course-a".into(), true, metrics(100));
    assert!(live.training_view().unwrap().previous_evaluation.is_none());
    for _ in 0..2 {
        live.update_training_metrics("run-a".into(), "course-a".into(), true, metrics(200));
        let view = live.training_view().unwrap();
        assert_eq!(view.optimized_ticks, Some(200));
        assert_eq!(view.native_successes, Some(0));
        assert_eq!(view.previous_evaluation.unwrap().trained_ticks, 100);
    }
    live.update_training_metrics("run-b".into(), "course-a".into(), true, metrics(300));
    assert!(live.training_view().unwrap().previous_evaluation.is_none());
}

#[test]
fn live_labels_distinguish_worker_outcomes_and_ghost_modes() {
    let metrics = serde_json::from_str(r#"{
        "status":"failed","ticks":4120,"trained_ticks":4096,"training_episodes":10,
        "training_successes":0,"best_training_reward":-0.25,"best_training_progress":0.99,
        "latest_evaluation":{"trained_ticks":4096,"sampled_success_rate":0.25,"greedy_success_rate":0.0}
    }"#).unwrap();
    let mut live = BestLoop {
        metrics: Some(("run-a".into(), "course-a".into(), true, metrics)),
        ..BestLoop::default()
    };
    let text = live.hud().join("\n");
    assert!(text.contains("course-a | failed"));
    assert!(text.contains("Applied 4120 ticks | Optimized 4096 ticks"));
    assert!(text.contains("Native completions 0 / 10 episodes"));
    assert!(text.contains("Best shaped return -0.250 | Grounded goal proximity 99.0%"));
    assert!(text.contains("Sampled 25% | Greedy 0%"));

    for (kind, label) in [
        (Mode::Best, "Best ghost train-00000001"),
        (Mode::Latest, "Latest ghost train-00000001"),
        (Mode::Swarm, "Latest swarm | 1 ghosts"),
    ] {
        let mut playback = Playback {
            kind,
            ..Playback::default()
        };
        playback.queue(example(1));
        playback.restart(|_| Ok(())).unwrap();
        live.mode = Some(Loop {
            run: Some("run-a".into()),
            playback,
            hold: 0,
            paused: false,
            error: None,
        });
        let text = live.hud().join("\n");
        let view = live.replay_view().unwrap();
        assert_eq!(view.cursor, Some((0, 2)));
        assert_eq!(view.state, "Playing");
        assert!(text.contains(label));
        assert!(text.contains("Playback 0/2"));
        if kind == Mode::Swarm {
            assert!(text.contains("Ghost episodes 1"));
        }
    }
}

fn visible(playback: &Playback) -> (u64, u32) {
    let current = playback.current.first().unwrap();
    (current.manifest.episode, current.replay.current().tick)
}

#[test]
fn best_and_latest_keep_single_ghost_boundary_and_invalid_update_behavior() {
    for kind in [Mode::Best, Mode::Latest] {
        let mut playback = Playback {
            kind,
            ..Playback::default()
        };
        playback.queue(example(1));
        playback.restart(|_| Ok(())).unwrap();
        for episode in 2..=100 {
            playback.queue(example(episode));
            assert_eq!(playback.current.len(), 1);
            assert_eq!(playback.queued.len(), 1);
        }
        assert_eq!(visible(&playback), (1, 0));
        assert_eq!(playback.known(), 100);
        assert!(!playback.ready(Some(playback.cycle), 0));
        assert!(
            playback
                .restart(|_| Err("geometry unavailable".into()))
                .is_err()
        );
        assert_eq!(visible(&playback), (1, 0));
        assert!(playback.queued.is_empty());
    }
}

#[test]
fn skipped_batches_advance_the_cursor_even_without_a_valid_recording() {
    let mut playback = Playback {
        kind: Mode::Swarm,
        ..Playback::default()
    };
    playback.ingest(best_files::Batch {
        through: 10_000,
        skipped: 10_000,
        ..best_files::Batch::default()
    });
    assert_eq!(playback.known(), 10_000);
    assert!(playback.queued.is_empty());
    playback.ingest(best_files::Batch {
        recordings: vec![example(10_001)],
        through: 10_002,
        skipped: 1,
        ..best_files::Batch::default()
    });
    assert_eq!(playback.known(), 10_002);
    assert_eq!(playback.skipped, 10_001);
    playback.restart(|_| Ok(())).unwrap();
    assert_eq!(visible(&playback), (10_001, 0));
}

#[test]
fn swarm_bounds_many_short_attempts_and_releases_evicted_ownership() {
    let mut playback = Playback {
        kind: Mode::Swarm,
        ..Playback::default()
    };
    let first = example(1);
    let owners = first.geometry.ownership_probe();
    playback.queue(first);
    for episode in 2..=10_000 {
        playback.queue(example(episode));
        assert!(playback.queued.len() <= SWARM_QUEUED);
    }
    assert_eq!(owners(), 0);
    assert_eq!(playback.skipped, 10_000 - SWARM_QUEUED as u64);
    let mut checks = 0;
    playback
        .restart(|_| {
            checks += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(checks, SWARM_VISIBLE);
    assert_eq!(playback.current.len(), SWARM_VISIBLE);
    assert_eq!(playback.queued.len(), SWARM_QUEUED - SWARM_VISIBLE);
    assert!(
        playback
            .current
            .iter()
            .all(|c| c.replay.current().tick == 0)
    );
    assert!(
        playback
            .current
            .windows(2)
            .all(|w| w[0].manifest.episode < w[1].manifest.episode)
    );
}

#[test]
fn swarm_enforces_aggregate_frames_and_source_bytes() {
    use crate::replay::{Episode, Replay, Status};
    let mut playback = Playback {
        kind: Mode::Swarm,
        ..Playback::default()
    };
    let course = crate::parkour_replay_fixtures::recording().0;
    for episode in 1..=100 {
        let mut candidate = example(episode);
        let mut frames = vec![candidate.replay.frames()[1]; 1201];
        frames[0] = candidate.replay.frames()[0];
        frames[1200] = candidate.replay.last();
        for (i, frame) in frames.iter_mut().enumerate() {
            frame.tick = i as u32;
            frame.status = if i == 1200 {
                Status::Success
            } else {
                Status::Running
            };
        }
        candidate.replay = Replay::new(
            &course,
            Episode {
                course: course.id.0.clone(),
                action_version: Some(3),
                frames,
            },
        )
        .unwrap();
        candidate.source_bytes = best_files::SWARM_TRACE_BYTES as usize;
        playback.queue(candidate);
        assert!(
            playback
                .current
                .iter()
                .chain(&playback.queued)
                .map(|c| c.replay.frames().len())
                .sum::<usize>()
                <= SWARM_RETAINED_FRAMES
        );
        assert!(
            playback
                .current
                .iter()
                .chain(&playback.queued)
                .map(|c| c.source_bytes)
                .sum::<usize>()
                <= SWARM_RETAINED_BYTES
        );
        if episode % 10 == 0 {
            playback.restart(|_| Ok(())).unwrap();
        }
    }
    // Independently exercise the frame ceiling with small source accounting.
    for c in &mut playback.current {
        c.source_bytes = 1;
    }
    for c in &mut playback.queued {
        c.source_bytes = 1;
    }
    for episode in 101..=200 {
        let mut c = example(episode);
        // Source accounting deliberately small; long replay ownership remains real.
        let mut frames = vec![c.replay.frames()[1]; 1201];
        frames[0] = c.replay.frames()[0];
        frames[1200] = c.replay.last();
        for (i, frame) in frames.iter_mut().enumerate() {
            frame.tick = i as u32;
        }
        c.replay = Replay::new(
            &course,
            Episode {
                course: course.id.0.clone(),
                action_version: Some(3),
                frames,
            },
        )
        .unwrap();
        c.source_bytes = 1;
        playback.queue(c);
        assert!(
            playback
                .current
                .iter()
                .chain(&playback.queued)
                .map(|c| c.replay.frames().len())
                .sum::<usize>()
                <= SWARM_RETAINED_FRAMES
        );
    }
    assert_eq!(playback.queued.last().unwrap().manifest.episode, 200);
    playback.restart(|_| Ok(())).unwrap();
    assert_eq!(playback.current.last().unwrap().manifest.episode, 200);
}

#[test]
fn swarm_bounds_real_geometry_reads_and_eventually_discards_unavailable_chunks() {
    let mut playback = Playback {
        kind: Mode::Swarm,
        ..Playback::default()
    };
    let course = crate::parkour_replay_fixtures::recording().0;
    for episode in 1..=16 {
        let mut c = example(episode);
        c.geometry =
            ReplayGeometry::for_course(&course, (-64, 384), [-1, 63, 0], [30, 78, 31]).unwrap();
        playback.queue(c);
    }
    let reads = std::cell::Cell::new(0);
    playback
        .restart(|g| {
            g.validate(
                |_| true,
                |cell| {
                    reads.set(reads.get() + 1);
                    Some(
                        match cell {
                            [-1, 63, 0] => "minecraft:stone",
                            [1, 63, 2] => "minecraft:cobblestone",
                            _ => "minecraft:air",
                        }
                        .into(),
                    )
                },
            )
        })
        .unwrap();
    assert_eq!(reads.get(), SWARM_VALIDATION_CELLS);
    assert_eq!(playback.current.len(), 4);
    assert_eq!(playback.queued.len(), 12);
    playback.invalidate(|_| Err("unloaded".into()));
    assert!(playback.current.is_empty());
    for _ in 0..12 {
        let mut cells = 0;
        let _ = playback.restart(|g| {
            cells += g.validation_cells();
            g.validate(|_| false, |_| panic!("must not read unloaded cells"))
        });
        assert!(cells <= SWARM_VALIDATION_CELLS);
    }
    assert!(playback.queued.is_empty());
    assert_eq!(playback.skipped, 16);
    playback.queue(example(17));
    playback.restart(|_| Ok(())).unwrap();
    assert_eq!(visible(&playback), (17, 0));
}

#[test]
fn stopping_during_a_poll_discards_the_result_and_releases_its_batch() {
    let mut live = BestLoop::default();
    let candidate = example(1);
    let owners = candidate.geometry.ownership_probe();
    let (release, wait) = std::sync::mpsc::channel();
    live.poll = Some(Poll {
        request: live.request,
        boundary: None,
        worker: thread::spawn(move || {
            wait.recv().unwrap();
            Ok(Discovery::Associated(best_files::Sample {
                run: "run-stopped".into(),
                course: "native-test".into(),
                custom_course: false,
                background: None,
                background_run: None,
                metrics: Err("fixture".into()),
                candidates: Ok(best_files::Batch {
                    recordings: vec![candidate],
                    through: 1,
                    ..best_files::Batch::default()
                }),
            }))
        }),
    });
    live.stop();
    assert!(live.complete_poll().is_none());
    assert_eq!(owners(), 1);
    live.start(42, Mode::Swarm).unwrap();
    release.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !live.poll.as_ref().unwrap().worker.is_finished() {
        assert!(Instant::now() < deadline, "fixture worker did not finish");
        thread::yield_now();
    }
    assert!(live.complete_poll().is_none());
    assert!(live.poll.is_none());
    let mode = live.mode.as_ref().unwrap();
    assert!(mode.playback.current.is_empty());
    assert!(mode.playback.queued.is_empty());
    assert_eq!(mode.playback.known(), 0);
    assert_eq!(owners(), 0);
}

#[test]
fn queues_several_updates_and_installs_the_newest_at_tick_zero_only_at_boundary() {
    let mut playback = Playback::default();
    playback.queue(example(1));
    assert!(playback.ready(None, 2));
    playback.restart(|_| Ok(())).unwrap();
    assert_eq!(visible(&playback), (1, 0));
    playback.tick(2);
    playback.tick(2);
    assert_eq!(visible(&playback), (1, 1));

    playback.queue(example(3));
    playback.queue(example(4));
    playback.queue(example(2));
    assert_eq!(playback.known(), 4);
    assert!(!playback.ready(Some(playback.cycle), 2));
    assert_eq!(visible(&playback), (1, 1));
    playback.tick(2);
    assert_eq!(visible(&playback), (1, 2));
    playback.tick(2);
    assert!(playback.boundary(2).is_none());
    playback.tick(2);
    let boundary = playback.boundary(2).unwrap();
    assert!(!playback.ready(Some(boundary - 1), 2));
    assert!(playback.ready(Some(boundary), 2));
    playback.restart(|_| Ok(())).unwrap();
    assert_eq!(visible(&playback), (4, 0));
}

#[test]
fn repeats_unchanged_when_updates_are_missing_invalid_or_slow() {
    let mut playback = Playback::default();
    playback.queue(example(1));
    playback.restart(|_| Ok(())).unwrap();

    for _ in 0..100 {
        for _ in 0..(3 + BOUNDARY_WAIT) {
            playback.tick(0);
        }
        assert_eq!(visible(&playback), (1, 0));
    }

    playback.queue(example(2));
    for _ in 0..(3 + BOUNDARY_WAIT) {
        playback.tick(0);
    }
    assert_eq!(visible(&playback), (1, 0));
    assert_eq!(playback.known(), 2);
    for _ in 0..3 {
        playback.tick(0);
    }
    assert!(playback.boundary(0).is_some());
    assert!(
        playback
            .restart(|_| Err("world geometry mismatch".into()))
            .is_err()
    );
    assert_eq!(visible(&playback), (1, 0));
}

#[test]
fn swarm_queues_every_attempt_and_starts_them_at_the_same_tick() {
    use crate::replay::{Episode, Replay};

    let mut playback = Playback {
        kind: Mode::Swarm,
        ..Playback::default()
    };
    playback.queue(example(8));
    playback.restart(|_| Ok(())).unwrap();
    playback.tick(1);
    playback.tick(1);
    for episode in 9..12 {
        playback.queue(example(episode));
    }
    let (course, original) = crate::parkour_replay_fixtures::recording();
    let mut frames = original.frames().to_vec();
    frames.insert(
        2,
        Frame {
            tick: 2,
            ..frames[1]
        },
    );
    frames[3].tick = 3;
    let mut longer = example(12);
    longer.replay = Replay::new(
        &course,
        Episode {
            course: course.id.0.clone(),
            action_version: Some(3),
            frames,
        },
    )
    .unwrap();
    playback.queue(longer);
    playback.queue(example(11));
    assert_eq!(visible(&playback), (8, 1));
    assert!(!playback.ready(Some(playback.cycle), 1));
    for _ in 0..(BOUNDARY_WAIT + 3) {
        playback.tick(1);
    }
    assert_eq!(visible(&playback), (8, 2)); // A slow read holds the batch boundary.
    assert!(playback.ready(playback.boundary(1), 1));
    playback.restart(|_| Ok(())).unwrap();
    let ghosts = |playback: &Playback| {
        playback
            .current
            .iter()
            .map(|run| (run.manifest.episode, run.replay.current().tick))
            .collect::<Vec<_>>()
    };
    assert_eq!(ghosts(&playback), [(9, 0), (10, 0), (11, 0), (12, 0)]);
    assert!(playback.queued.is_empty());
    playback.tick(1);
    playback.tick(1);
    assert_eq!(ghosts(&playback), [(9, 1), (10, 1), (11, 1), (12, 1)]);
    playback.tick(1);
    assert!(playback.boundary(0).is_none());
    playback.tick(1);
    assert_eq!(ghosts(&playback), [(9, 2), (10, 2), (11, 2), (12, 3)]);
    assert!(playback.boundary(0).is_some());
}

#[test]
fn swarm_retries_unavailable_geometry_without_losing_other_attempts() {
    let mut playback = Playback {
        kind: Mode::Swarm,
        ..Playback::default()
    };
    playback.queue(example(1));
    playback.queue(example(2));
    let mut calls = 0;
    assert!(
        playback
            .restart(|_| {
                calls += 1;
                if calls == 1 {
                    Err("chunk unavailable".into())
                } else {
                    Ok(())
                }
            })
            .is_err()
    );
    assert_eq!(visible(&playback), (2, 0));
    assert_eq!(playback.known(), 2);
    assert_eq!(playback.queued[0].manifest.episode, 1);
    playback.queue(example(3));
    playback.restart(|_| Ok(())).unwrap();
    assert_eq!(
        playback
            .current
            .iter()
            .map(|run| run.manifest.episode)
            .collect::<Vec<_>>(),
        [1, 3]
    );
}
