use super::*;
use std::{
    fs,
    hint::black_box,
    time::{Duration, Instant},
};

#[repr(C)]
struct MallInfo {
    arena: usize,
    ordblks: usize,
    smblks: usize,
    hblks: usize,
    hblkhd: usize,
    usmblks: usize,
    fsmblks: usize,
    uordblks: usize,
    fordblks: usize,
    keepcost: usize,
}

unsafe extern "C" {
    fn mallinfo2() -> MallInfo;
}

pub(super) fn allocated_bytes() -> usize {
    // SAFETY: glibc's mallinfo2 takes no arguments and returns ten size_t fields.
    let info = unsafe { mallinfo2() };
    info.uordblks + info.hblkhd
}

pub(super) fn rss_kib() -> u64 {
    let status = fs::read_to_string("/proc/self/smaps_rollup").expect("Linux procfs RSS");
    status
        .lines()
        .find_map(|line| line.strip_prefix("Rss:"))
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
#[ignore = "opt-in release benchmark on Linux/glibc with prepared Horizon resources"]
fn benchmark_environment_set() {
    const TICKS: usize = 20;
    let count: usize = env::var("PARKOUR_BENCH_COUNT")
        .unwrap_or_else(|_| "1".into())
        .parse()
        .unwrap();
    assert!([1, 16, 128].contains(&count));
    let fixture = env::var("PARKOUR_BENCH_COURSE").unwrap_or_else(|_| "two-platform-gap".into());
    let (actions, status) = match fixture.as_str() {
        "two-platform-gap" => (
            std::array::from_fn(|i| gap_action(i as u32)),
            EpisodeStatus::Success,
        ),
        "flat-platform" => (
            std::array::from_fn(|i| PlayerAction {
                jump: i == 2,
                forward: (3..6).contains(&i),
                yaw: (i == 3).then_some(-90.0),
                ..Default::default()
            }),
            EpisodeStatus::Truncated,
        ),
        _ => panic!("expected two-platform-gap or flat-platform"),
    };
    let actions: [PlayerAction; TICKS] = actions;
    let process_rss = rss_kib();
    let start = Instant::now();
    let resources = resources();
    let resource_load_ms = start.elapsed().as_secs_f64() * 1e3;
    let course = course(&fixture);
    let specs = vec![
        EnvironmentSpec {
            course: &course,
            config: EpisodeConfig {
                max_ticks: TICKS as u32,
                ..Default::default()
            },
            world_seed: DEFAULT_WORLD_SEED,
        };
        count
    ];
    let before_rss = rss_kib();
    let before_bytes = allocated_bytes();
    let start = Instant::now();
    let mut set = ParkourEnvironmentSet::new(&resources, &specs).unwrap();
    let init_ms = start.elapsed().as_secs_f64() * 1e3;
    let init_bytes = allocated_bytes();
    let init_rss = rss_kib();
    let mut sample = |waves| {
        let mut reset_time = Duration::ZERO;
        let mut step_time = Duration::ZERO;
        for _ in 0..waves {
            let start = Instant::now();
            for id in 0..count {
                black_box(set.reset(id).unwrap());
            }
            reset_time += start.elapsed();
            let start = Instant::now();
            for action in actions {
                for id in 0..count {
                    black_box(set.step(id, black_box(action)).unwrap());
                }
            }
            step_time += start.elapsed();
            assert!(set.environments.iter().all(|env| env.status == status));
        }
        (step_time, reset_time)
    };
    sample(10_000_usize.div_ceil(count * TICKS));
    let warm_bytes = allocated_bytes();
    let warm_rss = rss_kib();
    println!(
        "fixture={fixture} count={count} resource_load_ms={resource_load_ms:.3} init_ms={init_ms:.3} process_rss_kib={process_rss} before_rss_kib={before_rss} init_rss_kib={init_rss} warm_rss_kib={warm_rss} before_bytes={before_bytes} init_bytes={init_bytes} warm_bytes={warm_bytes}"
    );
    let waves = 200_000_usize.div_ceil(count * TICKS);
    let ticks = waves * count * TICKS;
    for index in 1..=5 {
        let (step_time, reset_time) = sample(waves);
        println!(
            "sample={index} ticks={ticks} ticks_per_s={:.0} reset_us_per_env={:.3}",
            ticks as f64 / step_time.as_secs_f64(),
            reset_time.as_secs_f64() * 1e6 / (waves * count) as f64,
        );
    }
    println!("final_rss_kib={}", rss_kib());
}
