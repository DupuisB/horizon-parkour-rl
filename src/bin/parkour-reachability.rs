use horizon_parkour_rl::{
    course::{BlockPos, Course},
    environment::HorizonResources,
    generator::{CourseFamily, GeneratorConfig, generate_course},
    reachability::{SearchConfig, Witness, search},
};
use serde::Serialize;
use std::{
    collections::HashSet,
    env,
    error::Error,
    ffi::OsStr,
    fs::{self, File},
    io::{BufReader, BufWriter, Write},
    num::NonZeroUsize,
    path::Path,
    process::ExitCode,
    str::FromStr,
};

const USAGE: &str = "Usage:
  parkour-reachability search <course.json> <budget> <search-seed> <witness.json>
  parkour-reachability generate <straight|diagonal> <course-seed> <budget> <search-seed> <witness.json>
  parkour-reachability sample <straight|diagonal> <unique-count> <course-seed-limit> <budget> <search-seed> <new-dir>
  parkour-reachability replay <witness.json> [...]";

fn parse<T: FromStr>(value: &OsStr, name: &str) -> Result<T, Box<dyn Error>> {
    value
        .to_str()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("invalid {name}: {value:?}").into())
}

fn preset(family: &OsStr) -> Result<GeneratorConfig, Box<dyn Error>> {
    Ok(GeneratorConfig::new(match family.to_str() {
        Some("straight") => CourseFamily::Straight,
        Some("diagonal") => CourseFamily::Diagonal,
        _ => return Err("expected straight or diagonal".into()),
    }))
}

fn resources() -> Result<HorizonResources, Box<dyn Error>> {
    let root = env::var_os("HORIZON_RESOURCES")
        .filter(|root| !root.is_empty())
        .ok_or("set HORIZON_RESOURCES to a prepared Minecraft 26.3 bundle")?;
    Ok(HorizonResources::load(root)?)
}

fn write_json(path: &Path, data: &impl Serialize) -> Result<(), Box<dyn Error>> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    let mut writer = BufWriter::new(file.as_file_mut());
    serde_json::to_writer(&mut writer, data)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    drop(writer);
    file.persist_noclobber(path).map_err(|error| error.error)?;
    Ok(())
}

fn search_one(
    course: &Course,
    budget: &OsStr,
    search_seed: &OsStr,
    output: &Path,
) -> Result<(), Box<dyn Error>> {
    if output.try_exists()? {
        return Err(format!("output already exists: {}", output.display()).into());
    }
    let config = SearchConfig::single_jump(
        course,
        parse(budget, "budget")?,
        parse(search_seed, "search seed")?,
    );
    let result = search(course, &resources()?, config)?;
    if let Some(witness) = result.witness {
        write_json(output, &witness)?;
        println!(
            "Witnessed reachable after {} attempts. Saved {}",
            result.attempts,
            output.display()
        );
    } else {
        println!("Unresolved after {} attempts.", result.attempts);
    }
    Ok(())
}

#[derive(Serialize)]
struct SampleCase {
    course_seed: u64,
    gap: i32,
    lateral: i32,
    attempts: usize,
    classification: &'static str,
    witness_file: Option<String>,
}

#[derive(Serialize)]
struct Sample {
    family: &'static str,
    course_seed_limit: u64,
    course_seeds_examined: u64,
    search: SearchConfig,
    layouts: Vec<SampleCase>,
}

fn sample(
    generator: GeneratorConfig,
    count: NonZeroUsize,
    seed_limit: u64,
    budget: NonZeroUsize,
    search_seed: u64,
    output: &Path,
) -> Result<(), Box<dyn Error>> {
    let mut layouts = HashSet::new();
    let mut courses = Vec::new();
    let mut examined = 0;
    for seed in 0..seed_limit {
        let course = generate_course(seed, &generator)?;
        examined = seed + 1;
        let layout: Vec<BlockPos> = course.blocks.iter().map(|block| block.position).collect();
        if layouts.insert(layout) {
            courses.push((seed, course));
            if courses.len() == count.get() {
                break;
            }
        }
    }
    if courses.len() != count.get() {
        return Err(format!(
            "found {} distinct layouts in {seed_limit} seeds, needed {count}",
            courses.len()
        )
        .into());
    }

    let resources = resources()?;
    fs::create_dir(output)?;
    // The default M5a presets share the same spawn and goal elevation.
    let config = SearchConfig::single_jump(&courses[0].1, budget, search_seed);
    let mut cases = Vec::new();
    for (seed, course) in courses {
        let start_end = course
            .blocks
            .iter()
            .map(|block| block.position.z)
            .filter(|&z| z < course.goal.min.z)
            .max()
            .expect("generated course has a start platform");
        let result = search(&course, &resources, config)?;
        let (classification, witness_file) = if let Some(witness) = result.witness {
            let filename = format!("witness-{seed}.json");
            write_json(&output.join(&filename), &witness)?;
            ("witnessed_reachable", Some(filename))
        } else {
            ("unresolved", None)
        };
        cases.push(SampleCase {
            course_seed: seed,
            gap: course.goal.min.z - start_end - 1,
            lateral: course.goal.min.x,
            attempts: result.attempts,
            classification,
            witness_file,
        });
    }
    let witnessed = cases
        .iter()
        .filter(|case| case.witness_file.is_some())
        .count();
    write_json(
        &output.join("summary.json"),
        &Sample {
            family: generator.family.name(),
            course_seed_limit: seed_limit,
            course_seeds_examined: examined,
            search: config,
            layouts: cases,
        },
    )?;
    println!(
        "{count} unique layouts: {witnessed} witnessed reachable, {} unresolved.",
        count.get() - witnessed
    );
    Ok(())
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [flag] if flag == "--help" || flag == "-h" => println!("{USAGE}"),
        [command, course, budget, search_seed, output] if command == "search" => {
            search_one(
                &Course::load(course)?,
                budget,
                search_seed,
                Path::new(output),
            )?;
        }
        [command, family, course_seed, budget, search_seed, output] if command == "generate" => {
            let course = generate_course(parse(course_seed, "course seed")?, &preset(family)?)?;
            search_one(&course, budget, search_seed, Path::new(output))?;
        }
        [
            command,
            family,
            count,
            seed_limit,
            budget,
            search_seed,
            output,
        ] if command == "sample" => {
            sample(
                preset(family)?,
                parse(count, "unique count")?,
                parse(seed_limit, "course seed limit")?,
                parse(budget, "budget")?,
                parse(search_seed, "search seed")?,
                Path::new(output),
            )?;
        }
        [command, inputs @ ..] if command == "replay" && !inputs.is_empty() => {
            let resources = resources()?;
            for input in inputs {
                let witness: Witness = serde_json::from_reader(BufReader::new(File::open(input)?))?;
                witness.replay(&resources)?;
                println!(
                    "Replayed {} in {} ticks.",
                    witness.course.id.0,
                    witness.frames.len()
                );
            }
        }
        _ => return Err("invalid arguments".into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}
