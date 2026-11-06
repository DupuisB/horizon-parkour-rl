use super::*;
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

#[test]
#[ignore = "release throughput measurement; run explicitly"]
fn benchmark_environment() {
    const EPISODES: usize = 10_000;
    const TICKS: u32 = 20;
    let resources = resources();
    let mut environment = ParkourEnvironment::new(
        &course("two-platform-gap"),
        &resources,
        EpisodeConfig::default(),
    )
    .unwrap();

    let mut final_step = None;
    for index in 0..TICKS {
        let step = environment.step(gap_action(index)).unwrap();
        assert_eq!(
            step.status,
            if index + 1 == TICKS {
                EpisodeStatus::Success
            } else {
                EpisodeStatus::Running
            }
        );
        final_step = Some(step);
    }
    let landing = final_step.unwrap().observation;

    let mut sample = |episodes, wrapped| {
        let mut measured = Duration::ZERO;
        for _ in 0..episodes {
            environment.reset();
            let start = Instant::now();
            for index in 0..TICKS {
                let action = black_box(gap_action(index));
                if wrapped {
                    black_box(environment.step(action).unwrap());
                } else {
                    environment.player.events.clear();
                    environment
                        .motion()
                        .controlled_simulation_tick(action.keys())
                        .unwrap();
                }
            }
            measured += start.elapsed();
            assert_eq!(environment.observe().position, landing.position);
        }
        measured
    };
    sample(250, false);
    sample(250, true);
    let ticks = f64::from(TICKS) * EPISODES as f64;
    let mut native_total = Duration::ZERO;
    let mut wrapper_total = Duration::ZERO;
    for pair in 1..=5 {
        let (native, wrapper) = if pair % 2 == 1 {
            (sample(EPISODES, false), sample(EPISODES, true))
        } else {
            let wrapper = sample(EPISODES, true);
            (sample(EPISODES, false), wrapper)
        };
        native_total += native;
        wrapper_total += wrapper;
        println!(
            "pair {pair}: native {:.0} ticks/s ({:.6} s), environment {:.0} ticks/s ({:.6} s)",
            ticks / native.as_secs_f64(),
            native.as_secs_f64(),
            ticks / wrapper.as_secs_f64(),
            wrapper.as_secs_f64(),
        );
    }
    let total_ticks = ticks * 5.0;
    println!(
        "native {:.0} ticks/s, environment {:.0} ticks/s, environment delta {:+.3} us/tick",
        total_ticks / native_total.as_secs_f64(),
        total_ticks / wrapper_total.as_secs_f64(),
        (wrapper_total.as_secs_f64() - native_total.as_secs_f64()) * 1e6 / total_ticks,
    );
}
