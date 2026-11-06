//! Independent Rust episode traces for the Python boundary tests.
use horizon_parkour_rl::{
    course::Course,
    environment::{
        EpisodeConfig, EpisodeStatus, HorizonResources, ParkourEnvironment, PlayerAction,
    },
};
use serde_json::json;
use std::{error::Error, path::Path};

fn main() -> Result<(), Box<dyn Error>> {
    let resources = HorizonResources::load(
        std::env::var_os("HORIZON_RESOURCES").ok_or("set HORIZON_RESOURCES")?,
    )?;
    let mut episodes = Vec::new();
    for (slot, fixture) in [
        "two-platform-gap",
        "diagonal-jump",
        "two-platform-gap",
        "flat-platform",
    ]
    .into_iter()
    .enumerate()
    {
        let course = Course::load(
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("fixtures/courses/{fixture}.json")),
        )?;
        let mut env = ParkourEnvironment::with_seed(
            &course,
            &resources,
            EpisodeConfig {
                max_ticks: 40,
                fall_below_y: 60.0,
            },
            123 + slot as i64,
        )?;
        let initial = env.reset();
        let mut steps = Vec::new();
        for i in 0..40 {
            let action = match slot {
                0 | 2 => PlayerAction {
                    forward: i >= 2,
                    sprint: i >= 5,
                    jump: slot == 0 && i == 8,
                    ..Default::default()
                },
                1 => PlayerAction {
                    forward: (3..6).contains(&i),
                    backward: i == 6,
                    left: (3..6).contains(&i),
                    right: i == 6,
                    jump: (4..7).contains(&i),
                    sprint: (3..7).contains(&i),
                    ..Default::default()
                },
                _ => PlayerAction::default(),
            };
            let step = env.step(action)?;
            steps.push(json!(step));
            if step.status != EpisodeStatus::Running {
                break;
            }
        }
        episodes.push(json!({"course": course, "initial": initial, "steps": steps}));
    }
    println!("{}", serde_json::to_string(&episodes)?);
    Ok(())
}
