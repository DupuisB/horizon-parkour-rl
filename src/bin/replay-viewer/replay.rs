use flate2::read::GzDecoder;
use horizon_parkour_rl::replay::Episode;
pub use horizon_parkour_rl::replay::{Frame, Replay, Status, TICK, orientation};
use horizon_parkour_rl::{benchmark, course::Course};
use serde::Deserialize;
use std::error::Error;
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Deserialize)]
struct LandingArchive {
    greedy: Vec<LandingEpisode>,
}

#[derive(Deserialize)]
struct LandingEpisode {
    initial: Frame,
    steps: Vec<Frame>,
}

#[derive(Deserialize)]
struct ComparisonEpisode {
    suite: String,
    variant: String,
    mode: String,
    action_seed: Option<u64>,
    #[serde(flatten)]
    episode: Episode,
}

pub fn example(root: &Path, name: &str) -> Result<(Course, Replay)> {
    let episode = match name {
        "m6a6" => {
            // Greedy episode 0 from the endpoint evaluation's one training course.
            let course = "m5a-straight-0000000000000011-n2-g1-1-l0-0-w1-5-d1-5";
            let archive = root.join("experiments/m6a6-evidence/final/movement-traces.json.gz");
            let archive: LandingArchive =
                serde_json::from_reader(BufReader::new(GzDecoder::new(File::open(archive)?)))?;
            let first = archive
                .greedy
                .into_iter()
                .next()
                .ok_or("empty M6a6 archive")?;
            Episode {
                course: course.into(),
                action_version: None,
                frames: std::iter::once(first.initial).chain(first.steps).collect(),
            }
        }
        "m6b3" => comparison_example(
            root,
            "m6b3",
            "training",
            "m5a-diagonal-000000000000001d-n2-g4-4-l2-2-w1-5-d1-5",
        )?,
        "m6b4-success" => comparison_example(
            root,
            "m6b4",
            "training",
            "m5a-diagonal-0000000000000014-n2-g4-4-l1-1-w1-5-d1-5",
        )?,
        "m6b4-lateral" => comparison_example(
            root,
            "m6b4",
            "validation",
            "m5a-diagonal-0000000000000007-n2-g1-1-l2-2-w1-5-d1-5",
        )?,
        _ => return Err("expected --example m6a6, m6b3, m6b4-success or m6b4-lateral".into()),
    };
    let course = benchmark::load_course(&root.join("benchmark/m5b2-v1"), &episode.course)?;
    let replay = Replay::new(&course, episode)?;
    Ok((course, replay))
}

fn comparison_example(root: &Path, run: &str, suite: &str, course: &str) -> Result<Episode> {
    let archive = root.join(format!(
        "experiments/{run}-evidence/after/trajectories.jsonl.gz"
    ));
    let reader = BufReader::new(GzDecoder::new(File::open(archive)?));
    for line in reader.lines() {
        let row: ComparisonEpisode = serde_json::from_str(&line?)?;
        if row.episode.course == course
            && row.suite == suite
            && row.variant == "original"
            && row.mode == "greedy"
            && row.action_seed.is_none()
        {
            return Ok(row.episode);
        }
    }
    Err(format!("missing {run} {suite} greedy episode for {course}").into())
}

#[cfg(test)]
mod tests;
