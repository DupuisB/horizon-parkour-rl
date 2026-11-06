use super::{
    benchmark_set::{allocated_bytes, rss_kib},
    *,
};
use crate::course::{Block, CourseId};
use std::{
    hint::black_box,
    ops::RangeInclusive,
    time::{Duration, Instant},
};

const TICKS: usize = 64;

fn stone_box(
    course: &mut Course,
    x: RangeInclusive<i32>,
    y: RangeInclusive<i32>,
    z: RangeInclusive<i32>,
) {
    for x in x {
        for y in y.clone() {
            for z in z.clone() {
                course.blocks.push(Block {
                    position: BlockPos { x, y, z },
                    id: BlockId::Stone,
                });
            }
        }
    }
}

// Fixed layouts for measurement only. Each box below specifies one authored surface.
fn benchmark_courses() -> [Course; 4] {
    let mut short = course("two-platform-gap");
    short.id = CourseId("bench-short".into());
    stone_box(&mut short, 0..=1, 63..=63, 6..=7);
    stone_box(&mut short, 0..=1, 63..=63, 10..=12);
    short.goal = Goal {
        min: BlockPos { x: 0, y: 63, z: 12 },
        max: BlockPos { x: 1, y: 63, z: 12 },
    };

    let mut long = short.clone();
    long.id = CourseId("bench-long".into());
    long.blocks.retain(|block| block.position.z <= 7);
    stone_box(&mut long, 0..=1, 63..=63, 8..=30);
    stone_box(&mut long, 0..=1, 63..=63, 33..=40);
    stone_box(&mut long, 0..=1, 63..=63, 43..=50);
    stone_box(&mut long, 0..=1, 63..=63, 53..=59);
    long.goal = Goal {
        min: BlockPos { x: 0, y: 63, z: 59 },
        max: BlockPos { x: 1, y: 63, z: 59 },
    };

    let mut walls = long.clone();
    walls.id = CourseId("bench-walls".into());
    stone_box(&mut walls, -1..=-1, 64..=65, 8..=20);
    stone_box(&mut walls, 2..=2, 64..=65, 8..=20);
    stone_box(&mut walls, 0..=1, 66..=66, 8..=20);
    stone_box(&mut walls, 0..=1, 64..=65, 17..=17);

    let mut large = long.clone();
    large.id = CourseId("bench-large".into());
    stone_box(&mut large, 32..=95, 63..=63, 32..=95);
    stone_box(&mut large, 32..=95, 79..=79, 32..=95);
    [short, long, walls, large]
}

fn scripted_action(course_id: usize, tick: usize) -> PlayerAction {
    if course_id == 0 && tick >= 20 {
        return PlayerAction::default();
    }
    let mut action = gap_action(tick as u32);
    action.jump |= tick == 32;
    action
}

fn sample(
    set: &mut ParkourEnvironmentSet<'_>,
    actions: &[Vec<PlayerAction>; TICKS],
    waves: usize,
    batch: bool,
) -> (Duration, Duration) {
    let mut step_time = Duration::ZERO;
    let mut reset_time = Duration::ZERO;
    let count = actions[0].len();
    for _ in 0..waves {
        let start = Instant::now();
        for id in 0..count {
            black_box(set.reset(id).unwrap());
        }
        reset_time += start.elapsed();
        let start = Instant::now();
        for actions in actions {
            let actions = black_box(actions.as_slice());
            if batch {
                black_box(set.step_batch(actions).unwrap());
            } else {
                for (id, &action) in actions.iter().enumerate() {
                    black_box(set.step(id, action).unwrap());
                }
            }
        }
        step_time += start.elapsed();
        assert!(
            set.environments
                .iter()
                .all(|env| env.status == EpisodeStatus::Truncated)
        );
    }
    (step_time, reset_time)
}

#[test]
#[ignore = "opt-in release benchmark on Linux/glibc with prepared Horizon resources"]
fn benchmark_batch_scaling() {
    let count: usize = env::var("PARKOUR_BENCH_COUNT")
        .unwrap_or_else(|_| "1".into())
        .parse()
        .unwrap();
    assert!([1, 16, 128, 512, 1024].contains(&count));
    let layout = env::var("PARKOUR_BENCH_LAYOUT").unwrap_or_else(|_| "short".into());
    let order = env::var("PARKOUR_BENCH_FIRST").unwrap_or_else(|_| "batch".into());
    let batch_first = match order.as_str() {
        "batch" => true,
        "individual" => false,
        _ => panic!("expected batch or individual"),
    };
    let course_index = |id| match layout.as_str() {
        "short" => 0,
        "long" => 1,
        "walls" => 2,
        "large" => 3,
        "mixed" => id % 4,
        _ => panic!("expected short, long, walls, large or mixed"),
    };
    let process_rss = rss_kib();
    let start = Instant::now();
    let resources = resources();
    let resource_load_ms = start.elapsed().as_secs_f64() * 1e3;
    let courses = benchmark_courses();
    let mut course_counts = [0; 4];
    let specs: Vec<_> = (0..count)
        .map(|id| {
            let index = course_index(id);
            course_counts[index] += 1;
            EnvironmentSpec {
                course: &courses[index],
                config: EpisodeConfig {
                    max_ticks: TICKS as u32,
                    ..Default::default()
                },
                world_seed: DEFAULT_WORLD_SEED,
            }
        })
        .collect();
    let actions: [Vec<PlayerAction>; TICKS] = std::array::from_fn(|tick| {
        (0..count)
            .map(|id| scripted_action(course_index(id), tick))
            .collect()
    });
    let before_rss = rss_kib();
    let before_bytes = allocated_bytes();
    let start = Instant::now();
    let mut set = ParkourEnvironmentSet::new(&resources, &specs).unwrap();
    let init_ms = start.elapsed().as_secs_f64() * 1e3;
    let init_bytes = allocated_bytes();
    let init_rss = rss_kib();

    // Check route coverage outside the timings, including the two contact types.
    let mut contact = vec![(false, false); count];
    for tick_actions in &actions {
        set.step_batch(tick_actions).unwrap();
        for (env, (wall, ceiling)) in set.environments.iter().zip(&mut contact) {
            *wall |= env.player.collision.horizontal;
            *ceiling |= env.player.collision.vertical && !env.player.collision.below;
        }
    }
    for (id, (env, hit)) in set.environments.iter().zip(contact).enumerate() {
        let observation = env.observe();
        let z = observation.position[2];
        assert_eq!(env.status, EpisodeStatus::Truncated);
        assert!(
            observation.grounded,
            "slot {id} did not finish grounded: {observation:?}"
        );
        match course_index(id) {
            0 => assert!((5.0..8.0).contains(&z), "short route ended at z={z}"),
            2 => {
                assert_eq!(
                    hit,
                    (true, true),
                    "expected wall and ceiling contact at z={z}"
                );
                assert!((16.0..17.0).contains(&z), "wall route ended at z={z}");
            }
            _ => assert!((16.0..31.0).contains(&z), "long route ended at z={z}"),
        }
    }

    let warm_waves = 10_000_usize.div_ceil(count * TICKS);
    sample(&mut set, &actions, warm_waves, batch_first);
    sample(&mut set, &actions, warm_waves, !batch_first);
    let warm_bytes = allocated_bytes();
    let warm_rss = rss_kib();
    let blocks = courses.each_ref().map(|course| course.blocks.len());
    println!(
        "layout={layout} count={count} first={order} counts={course_counts:?} placements={blocks:?} resource_load_ms={resource_load_ms:.3} init_ms={init_ms:.3} process_rss_kib={process_rss} before_rss_kib={before_rss} init_rss_kib={init_rss} warm_rss_kib={warm_rss} before_bytes={before_bytes} init_bytes={init_bytes} warm_bytes={warm_bytes}"
    );

    let waves = 100_000_usize.div_ceil(count * TICKS);
    let calls = waves * TICKS;
    let ticks = calls * count;
    for index in 0..4 {
        let first = batch_first == (index % 2 == 0);
        let (first_step, first_reset) = sample(&mut set, &actions, waves, first);
        let (second_step, second_reset) = sample(&mut set, &actions, waves, !first);
        let (batch, individual) = if first {
            (first_step, second_step)
        } else {
            (second_step, first_step)
        };
        let batch_s = batch.as_secs_f64();
        let individual_s = individual.as_secs_f64();
        println!(
            "sample={} ticks={ticks} batch_ticks_per_s={:.0} individual_ticks_per_s={:.0} batch_us_per_call={:.3} delta_us_per_call={:+.3} reset_us_per_env={:.3}",
            index + 1,
            ticks as f64 / batch_s,
            ticks as f64 / individual_s,
            batch_s * 1e6 / calls as f64,
            (batch_s - individual_s) * 1e6 / calls as f64,
            (first_reset + second_reset).as_secs_f64() * 1e6 / (2 * waves * count) as f64,
        );
    }
}
