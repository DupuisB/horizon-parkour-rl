//! Frozen M5b2 single-jump calibration and benchmark recipe.

use crate::{
    course::{BlockId, Course},
    environment::{HorizonResources, Observation, ParkourEnvironment, PlayerAction},
    generator::{CourseFamily, GeneratorConfig, generate_course},
    reachability::{
        Frame, HORIZON_REVISION, MINECRAFT_VERSION, SearchConfig, Witness, landed, run_attempt,
        search,
    },
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    error::Error,
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    num::NonZeroUsize,
    path::Path,
    time::Instant,
};

const DIMENSION_MAX: u8 = 5;
const PROFILES_PER_SIGN: usize = 16;
const SEED_LIMIT: u64 = 1_000;
const BUDGET: usize = 128;
const SEARCH_SEED: u64 = 20261106;
const CATEGORIES: [(Category, [usize; 3]); 4] = [
    (Category::BasicStraight, [32, 4, 4]),
    (Category::LongStraight, [24, 3, 3]),
    (Category::BasicDiagonal, [48, 6, 6]),
    (Category::ExtendedDiagonal, [56, 7, 7]),
];
const SPLITS: [Split; 3] = [Split::Training, Split::Validation, Split::Evaluation];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Category {
    BasicStraight,
    LongStraight,
    BasicDiagonal,
    ExtendedDiagonal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Split {
    Training,
    Validation,
    Evaluation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SpawnVariant {
    Generated,
    ShortRunway,
    CenterX,
    Yaw15,
}

/// Stable reference using the M5a generator and this recipe's fixed dimensions range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CourseRef {
    seed: u64,
    gap: u8,
    shift_x: i32,
    spawn: SpawnVariant,
}

impl CourseRef {
    fn course(self) -> Result<Course, Box<dyn Error>> {
        let mut course = generated(self.seed, self.gap, self.shift_x.unsigned_abs().try_into()?)?;
        if course.goal.min.x != self.shift_x {
            return Err("signed shift does not match seed".into());
        }
        let [width, depth] = dimensions(&course).0;
        let suffix = match self.spawn {
            SpawnVariant::Generated => "",
            SpawnVariant::ShortRunway => {
                course.spawn.position[2] = f64::from(depth) - 0.5;
                "-short-runway"
            }
            SpawnVariant::CenterX => {
                course.spawn.position[0] = f64::from(width) / 2.0;
                "-center-x"
            }
            SpawnVariant::Yaw15 => {
                course.spawn.yaw = 15.0;
                "-yaw15"
            }
        };
        course.id.0.push_str(suffix);
        course.validate()?;
        Ok(course)
    }

    fn category(self) -> Option<Category> {
        match (self.gap, self.shift_x.unsigned_abs()) {
            (1..=2, 0) => Some(Category::BasicStraight),
            (3..=4, 0) => Some(Category::LongStraight),
            (1..=2, 1..=2) => Some(Category::BasicDiagonal),
            (2, 3) | (3..=4, 1..=3) => Some(Category::ExtendedDiagonal),
            _ => None,
        }
    }
}

fn generated(seed: u64, gap: u8, lateral: u8) -> Result<Course, Box<dyn Error>> {
    let family = if lateral == 0 {
        CourseFamily::Straight
    } else {
        CourseFamily::Diagonal
    };
    let mut config = GeneratorConfig::new(family);
    config.gap = gap..=gap;
    config.lateral = lateral..=lateral;
    config.width = 1..=DIMENSION_MAX;
    config.depth = 1..=DIMENSION_MAX;
    Ok(generate_course(seed, &config)?)
}

// The M5a start rectangle is anchored at X=Z=0 and uses stone.
fn dimensions(course: &Course) -> ([i32; 2], [i32; 2]) {
    let start = course
        .blocks
        .iter()
        .filter(|block| block.id == BlockId::Stone)
        .fold([0, 0], |[width, depth], block| {
            [
                width.max(block.position.x + 1),
                depth.max(block.position.z + 1),
            ]
        });
    let goal = course.goal;
    (
        start,
        [goal.max.x - goal.min.x + 1, goal.max.z - goal.min.z + 1],
    )
}

fn sample() -> Result<Vec<CourseRef>, Box<dyn Error>> {
    let mut profiles = [Vec::new(), Vec::new()];
    let mut seen = HashSet::new();
    for seed in 0..SEED_LIMIT {
        let template = generated(seed, 1, 1)?;
        let sign = usize::from(template.goal.min.x > 0);
        if profiles[sign].len() < PROFILES_PER_SIGN && seen.insert(dimensions(&template)) {
            profiles[sign].push(seed);
        }
        if profiles
            .iter()
            .all(|group| group.len() == PROFILES_PER_SIGN)
        {
            break;
        }
    }
    if profiles
        .iter()
        .any(|group| group.len() != PROFILES_PER_SIGN)
    {
        return Err("dimension profile quota was not filled".into());
    }

    let mut layouts = Vec::new();
    let mut probes = Vec::new();
    for gap in 1..=6 {
        for shift_x in -4i32..=4 {
            let seeds = profiles
                .iter()
                .enumerate()
                .filter(|(sign, _)| shift_x == 0 || *sign == usize::from(shift_x > 0))
                .flat_map(|(_, seeds)| seeds);
            let probe = (2..=4).contains(&gap) && [-3, -2, 0, 2, 3].contains(&shift_x);
            let mut pairs = 0;
            for &seed in seeds {
                let reference = CourseRef {
                    seed,
                    gap,
                    shift_x,
                    spawn: SpawnVariant::Generated,
                };
                layouts.push(reference);
                if probe && pairs < 4 {
                    let ([width, depth], _) = dimensions(&reference.course()?);
                    if width >= 2 && depth >= 3 {
                        pairs += 1;
                        for spawn in [
                            SpawnVariant::ShortRunway,
                            SpawnVariant::CenterX,
                            SpawnVariant::Yaw15,
                        ] {
                            probes.push(CourseRef { spawn, ..reference });
                        }
                    }
                }
            }
            if probe && pairs != 4 {
                return Err("matched spawn probe quota was not filled".into());
            }
        }
    }
    layouts.extend(probes);
    Ok(layouts)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Hash of v1 block positions/materials and goal in absolute coordinates.
/// Labels and initial player state cannot put identical geometry into different splits.
fn geometry_hash(course: &Course) -> Result<String, serde_json::Error> {
    let mut blocks = course.blocks.clone();
    blocks.sort_unstable_by_key(|block| block.position);
    Ok(digest(&serde_json::to_vec(&(
        course.format_version,
        blocks,
        course.goal,
    ))?))
}

fn search_config(course: &Course) -> SearchConfig {
    SearchConfig::single_jump(course, NonZeroUsize::new(BUDGET).unwrap(), SEARCH_SEED)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Landing {
    ticks: usize,
    rose_on_press_from_ground: bool,
    /// Distance from the jump-press position to the front edge along +Z.
    press_to_edge_z: f64,
    /// Forward displacement from spawn to the jump press along +Z.
    run_up_z: f64,
    trace_sha256: String,
}

impl Landing {
    fn from_trace(
        course: &Course,
        initial: Observation,
        frames: &[Frame],
    ) -> Result<Self, Box<dyn Error>> {
        if !landed(frames) {
            return Err("trace did not land".into());
        }
        let press = frames
            .iter()
            .position(|frame| frame.action.jump)
            .ok_or("trace has no jump press")?;
        let before = if press == 0 {
            initial
        } else {
            frames[press - 1].result.observation
        };
        Ok(Self {
            ticks: frames.len(),
            rose_on_press_from_ground: before.grounded
                && frames[press].result.observation.position[1] > before.position[1],
            press_to_edge_z: f64::from(dimensions(course).0[1]) - before.position[2],
            run_up_z: before.position[2] - initial.position[2],
            trace_sha256: digest(&serde_json::to_vec(&(initial, frames))?),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    course: CourseRef,
    id: String,
    geometry_sha256: String,
    start_size_xz: [i32; 2],
    goal_size_xz: [i32; 2],
    spawn_to_edge_z: f64,
    category: Option<Category>,
    attempts: usize,
    landing: Option<Landing>,
}

impl Case {
    fn new(
        reference: CourseRef,
        course: &Course,
        attempts: usize,
        witness: Option<&Witness>,
    ) -> Result<Self, Box<dyn Error>> {
        let (start_size_xz, goal_size_xz) = dimensions(course);
        Ok(Self {
            course: reference,
            id: course.id.0.clone(),
            geometry_sha256: geometry_hash(course)?,
            start_size_xz,
            goal_size_xz,
            spawn_to_edge_z: f64::from(start_size_xz[1]) - course.spawn.position[2],
            category: reference.category(),
            attempts,
            landing: witness
                .map(|witness| Landing::from_trace(course, witness.initial, &witness.frames))
                .transpose()?,
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    split: Split,
    case: Case,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredWitness {
    id: String,
    // Original held inputs, in tick order.
    actions: Vec<PlayerAction>,
}

fn split_cases(cases: &[Case]) -> Result<Vec<(Split, usize)>, Box<dyn Error>> {
    let mut unique = HashSet::new();
    for case in cases
        .iter()
        .filter(|case| case.course.spawn == SpawnVariant::Generated)
    {
        if !unique.insert(&case.geometry_sha256) {
            return Err("duplicate base geometry in calibration".into());
        }
    }
    let mut selected = Vec::new();
    for (category, quotas) in CATEGORIES {
        let mut eligible: Vec<_> = cases
            .iter()
            .enumerate()
            .filter(|(_, case)| {
                case.course.spawn == SpawnVariant::Generated
                    && case.category == Some(category)
                    && case.landing.is_some()
            })
            .map(|(index, _)| index)
            .collect();
        eligible.sort_unstable_by_key(|&index| &cases[index].geometry_sha256);
        let mut remaining = eligible.into_iter();
        for (split, quota) in SPLITS.into_iter().zip(quotas) {
            for _ in 0..quota {
                selected.push((
                    split,
                    remaining
                        .next()
                        .ok_or_else(|| format!("too few witnessed {category:?} courses"))?,
                ));
            }
        }
    }
    Ok(selected)
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Robustness {
    id: String,
    dx: f64,
    dz: f64,
    yaw: f64,
    landed: bool,
}

fn replay(
    course: &Course,
    actions: &[PlayerAction],
    resources: &HorizonResources,
) -> Result<(Observation, Vec<Frame>), Box<dyn Error>> {
    let config = search_config(course);
    let mut environment =
        ParkourEnvironment::with_seed(course, resources, config.episode, config.world_seed)?;
    Ok(run_attempt(&mut environment, actions.iter().copied())?)
}

fn robustness(
    entries: &[Entry],
    witnesses: &[StoredWitness],
    resources: &HorizonResources,
) -> Result<Vec<Robustness>, Box<dyn Error>> {
    let mut results = Vec::new();
    for (category, _) in CATEGORIES {
        let mut group: Vec<_> = entries
            .iter()
            .zip(witnesses)
            .filter(|(entry, _)| {
                entry.split == Split::Training && entry.case.category == Some(category)
            })
            .collect();
        group.sort_unstable_by_key(|(entry, _)| (entry.case.attempts, &entry.case.geometry_sha256));
        // Eight evenly spaced effort ranks, including the extremes.
        for rank in 0..8 {
            let (entry, witness) = group[rank * (group.len() - 1) / 7];
            let original = entry.case.course.course()?;
            for (offset, degrees) in [(0.05, 2.0), (0.15, 5.0)] {
                for [dx, dz, yaw] in [
                    [-offset, 0.0, 0.0],
                    [offset, 0.0, 0.0],
                    [0.0, -offset, 0.0],
                    [0.0, offset, 0.0],
                    [0.0, 0.0, -degrees],
                    [0.0, 0.0, degrees],
                    [-offset, -offset, -degrees],
                    [-offset, offset, degrees],
                    [offset, -offset, degrees],
                    [offset, offset, -degrees],
                ] {
                    let mut course = original.clone();
                    course.spawn.position[0] += dx;
                    course.spawn.position[2] += dz;
                    course.spawn.yaw += yaw;
                    let (_, frames) = replay(&course, &witness.actions, resources)?;
                    results.push(Robustness {
                        id: entry.case.id.clone(),
                        dx,
                        dz,
                        yaw,
                        landed: landed(&frames),
                    });
                }
            }
        }
    }
    Ok(results)
}

fn metadata() -> Result<String, Box<dyn Error>> {
    let reference = generated(0, 1, 0)?;
    Ok(serde_json::to_string_pretty(&serde_json::json!({
        "benchmark_version": "m5b2-v1",
        "geometry_identity": "sha256-json-v1",
        "generator": "m5a",
        "generator_implementation": "be354c4985198ef8ed8d4606c0661cd3f00e1d19",
        "generator_config": { "width": [1, DIMENSION_MAX], "depth": [1, DIMENSION_MAX], "platform_count": 2, "max_blocks": 64,
            "gap": "course.gap", "lateral": "abs(course.shift_x)", "family": "straight if shift_x is zero, diagonal otherwise" },
        "horizon_revision": HORIZON_REVISION,
        "minecraft_version": MINECRAFT_VERSION,
        "controller_implementation": "b006deae08d6fc57dc140ffbd601d6b52cbc91b3",
        "search": search_config(&reference),
        "sampling": { "gap": [1, 6], "signed_shift_x": [-4, 4], "profiles_per_sign": PROFILES_PER_SIGN, "seed_limit_exclusive": SEED_LIMIT },
        "split_quotas_training_validation_evaluation": CATEGORIES,
    }))? + "\n")
}

fn read_rows<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>, Box<dyn Error>> {
    BufReader::new(File::open(path)?)
        .lines()
        .map(|line| Ok(serde_json::from_str(&line?)?))
        .collect()
}

fn write_rows<T: Serialize>(path: &Path, rows: &[T]) -> Result<(), Box<dyn Error>> {
    let mut writer = BufWriter::new(File::create(path)?);
    for row in rows {
        serde_json::to_writer(&mut writer, row)?;
        writeln!(writer)?;
    }
    writer.flush()?;
    Ok(())
}

/// Runs the full sweep and saves deterministic evidence plus a separate timing file.
pub fn generate(dir: &Path, resources: &HorizonResources) -> Result<(), Box<dyn Error>> {
    fs::create_dir(dir)?;
    let mut cases = Vec::new();
    let mut actions = Vec::new();
    let mut timings = Vec::new();
    for reference in sample()? {
        let course = reference.course()?;
        let start = Instant::now();
        let result = search(&course, resources, search_config(&course))?;
        timings.push((course.id.0.clone(), start.elapsed().as_micros()));
        cases.push(Case::new(
            reference,
            &course,
            result.attempts,
            result.witness.as_ref(),
        )?);
        actions.push(result.witness.map(|witness| {
            witness
                .frames
                .into_iter()
                .map(|frame| frame.action)
                .collect()
        }));
    }
    let (entries, witnesses): (Vec<_>, Vec<_>) = split_cases(&cases)?
        .into_iter()
        .map(|(split, index)| {
            let case = cases[index].clone();
            let witness = StoredWitness {
                id: case.id.clone(),
                actions: actions[index]
                    .take()
                    .expect("split only includes witnesses"),
            };
            (Entry { split, case }, witness)
        })
        .unzip();
    let probes = robustness(&entries, &witnesses, resources)?;
    write_rows(&dir.join("calibration.jsonl"), &cases)?;
    write_rows(&dir.join("manifest.jsonl"), &entries)?;
    write_rows(&dir.join("witnesses.jsonl"), &witnesses)?;
    write_rows(&dir.join("robustness.jsonl"), &probes)?;
    write_rows(&dir.join("search-microseconds.jsonl"), &timings)?;
    fs::write(dir.join("config.json"), metadata()?)?;
    println!(
        "Recorded {} calibration cases, {} benchmark witnesses and {} perturbation replays.",
        cases.len(),
        entries.len(),
        probes.len()
    );
    Ok(())
}

/// Checks the frozen recipe, geometry, split selection, stored traces and perturbations.
/// Regenerate and compare files to independently repeat all searches, including unresolved cases.
pub fn check(dir: &Path, resources: &HorizonResources) -> Result<(), Box<dyn Error>> {
    if fs::read_to_string(dir.join("config.json"))? != metadata()? {
        return Err("benchmark config differs from the frozen recipe".into());
    }
    let cases: Vec<Case> = read_rows(&dir.join("calibration.jsonl"))?;
    let timings: Vec<(String, u128)> = read_rows(&dir.join("search-microseconds.jsonl"))?;
    let references = sample()?;
    if cases.len() != references.len() || timings.len() != cases.len() {
        return Err("incorrect calibration or timing row count".into());
    }
    for ((case, reference), (timed_id, _)) in cases.iter().zip(references).zip(timings) {
        let course = reference.course()?;
        let mut expected = Case::new(reference, &course, case.attempts, None)?;
        expected.landing.clone_from(&case.landing);
        if *case != expected
            || case.id != timed_id
            || !(1..=BUDGET).contains(&case.attempts)
            || case.landing.is_none() && case.attempts != BUDGET
        {
            return Err(format!("invalid calibration case {}", case.id).into());
        }
    }

    let entries: Vec<Entry> = read_rows(&dir.join("manifest.jsonl"))?;
    let witnesses: Vec<StoredWitness> = read_rows(&dir.join("witnesses.jsonl"))?;
    let selected = split_cases(&cases)?;
    if entries.len() != selected.len() || witnesses.len() != entries.len() {
        return Err("incorrect manifest or witness row count".into());
    }
    for ((entry, witness), (split, index)) in entries.iter().zip(&witnesses).zip(selected) {
        if entry.case != cases[index] || entry.split != split || entry.case.id != witness.id {
            return Err(format!("unexpected manifest membership for {}", entry.case.id).into());
        }
        let course = entry.case.course.course()?;
        let (initial, frames) = replay(&course, &witness.actions, resources)?;
        let actual = Landing::from_trace(&course, initial, &frames)?;
        if frames.len() != witness.actions.len() || Some(actual) != entry.case.landing {
            return Err(format!("stored trace differs for {}", entry.case.id).into());
        }
    }
    if robustness(&entries, &witnesses, resources)?
        != read_rows::<Robustness>(&dir.join("robustness.jsonl"))?
    {
        return Err("perturbation outcomes changed".into());
    }
    println!(
        "Checked {} cases, {} stored witnesses and their perturbation sample.",
        cases.len(),
        entries.len()
    );
    Ok(())
}

/// Reconstructs an ordinary v1 course without requiring Horizon resources.
pub fn export_course(dir: &Path, id: &str, output: &Path) -> Result<(), Box<dyn Error>> {
    Ok(load_course(dir, id)?.save(output)?)
}

/// Loads the benchmark's v1 definition and checks the frozen geometry digest.
pub fn load_course(dir: &Path, id: &str) -> Result<Course, Box<dyn Error>> {
    let entries: Vec<Entry> = read_rows(&dir.join("manifest.jsonl"))?;
    let entry = entries
        .iter()
        .find(|entry| entry.case.id == id)
        .ok_or("course ID is absent from the benchmark")?;
    let course = entry.case.course.course()?;
    if course.id.0 != id || geometry_hash(&course)? != entry.case.geometry_sha256 {
        return Err("course reference does not match its recorded identity".into());
    }
    Ok(course)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frozen_dir() -> &'static Path {
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/benchmark/m5b2-v1"))
    }

    fn resources() -> HorizonResources {
        HorizonResources::load(
            std::env::var_os("HORIZON_RESOURCES").expect("set HORIZON_RESOURCES"),
        )
        .unwrap()
    }

    #[test]
    fn sampling_repeats_and_matches_dimensions_across_gaps() {
        let references = sample().unwrap();
        assert_eq!(sample().unwrap(), references);
        assert_eq!(references.len(), 1140);

        let mut layouts = HashSet::new();
        for reference in references {
            let course = reference.course().unwrap();
            let template = generated(reference.seed, 1, 1).unwrap();
            assert_eq!(dimensions(&course), dimensions(&template));
            if reference.spawn == SpawnVariant::Generated {
                assert!(layouts.insert(geometry_hash(&course).unwrap()));
            } else {
                assert!(layouts.contains(&geometry_hash(&course).unwrap()));
            }
        }
        assert_eq!(layouts.len(), 960);
    }

    #[test]
    fn geometry_identity_ignores_labels_block_order_and_spawn_but_distinguishes_geometry() {
        let course = generated(0, 1, 0).unwrap();
        let expected = geometry_hash(&course).unwrap();
        let mut reordered = course.clone();
        reordered.id.0 = "different-id".into();
        reordered.blocks.reverse();
        reordered.spawn.yaw = 5.0;
        assert_eq!(geometry_hash(&reordered).unwrap(), expected);
        assert_ne!(
            geometry_hash(&generated(0, 2, 0).unwrap()).unwrap(),
            expected
        );

        // Material affects the identity even when occupied coordinates are identical.
        let block = reordered
            .blocks
            .iter_mut()
            .find(|block| block.id == BlockId::Stone)
            .unwrap();
        block.id = BlockId::Cobblestone;
        assert_ne!(geometry_hash(&reordered).unwrap(), expected);
    }

    #[test]
    fn frozen_manifest_has_disjoint_splits_and_exports_a_course() {
        let manifest = frozen_dir().join("manifest.jsonl");
        assert_eq!(
            digest(&fs::read(&manifest).unwrap()),
            "98b96ca0a644becd5dc168f5dab323abcf2c78824ed0966a6c63be2c7436350c"
        );
        let entries: Vec<Entry> = read_rows(&manifest).unwrap();
        let mut identities = HashSet::new();
        for entry in &entries {
            assert!(identities.insert(&entry.case.geometry_sha256));
            assert!(
                entry
                    .case
                    .landing
                    .as_ref()
                    .unwrap()
                    .rose_on_press_from_ground
            );
        }
        assert_eq!(
            SPLITS.map(|split| entries.iter().filter(|entry| entry.split == split).count()),
            [160, 20, 20]
        );

        // Close the handle before the atomic exporter replaces the file on NTFS.
        let file = tempfile::NamedTempFile::new().unwrap().into_temp_path();
        let entry = entries
            .iter()
            .find(|entry| entry.split == Split::Evaluation)
            .unwrap();
        export_course(frozen_dir(), &entry.case.id, &file).unwrap();
        let course = Course::load(&file).unwrap();
        assert_eq!(course, entry.case.course.course().unwrap());
        assert_eq!(geometry_hash(&course).unwrap(), entry.case.geometry_sha256);
    }

    #[test]
    fn frozen_evidence_replays_through_horizon() {
        check(frozen_dir(), &resources()).unwrap();
    }

    #[test]
    fn bounded_search_repeats_classifications_and_metrics() {
        let resources = resources();
        let cases: Vec<Case> = read_rows(&frozen_dir().join("calibration.jsonl")).unwrap();
        let mut examples: Vec<_> = CATEGORIES
            .into_iter()
            .map(|(category, _)| {
                cases
                    .iter()
                    .find(|case| {
                        case.category == Some(category)
                            && case.landing.is_some()
                            && case.attempts > 1
                    })
                    .unwrap()
            })
            .collect();
        examples.push(cases.iter().find(|case| case.landing.is_none()).unwrap());
        examples.push(
            cases
                .iter()
                .find(|case| {
                    case.course.spawn == SpawnVariant::ShortRunway && case.landing.is_some()
                })
                .unwrap(),
        );

        for expected in examples {
            let course = expected.course.course().unwrap();
            let result = search(&course, &resources, search_config(&course)).unwrap();
            assert_eq!(
                Case::new(
                    expected.course,
                    &course,
                    result.attempts,
                    result.witness.as_ref()
                )
                .unwrap(),
                *expected
            );
        }
    }
}
