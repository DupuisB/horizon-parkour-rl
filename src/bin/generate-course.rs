use horizon_parkour_rl::generator::{CourseFamily, GeneratorConfig, generate_course};
use std::{env, error::Error, path::PathBuf, process::ExitCode};

const USAGE: &str =
    "Usage: generate-course --seed <u64> --family <straight|diagonal|sequence> --output <file>";

fn run() -> Result<(), Box<dyn Error>> {
    let mut seed = None;
    let mut family = None;
    let mut output = None;
    let mut args = env::args_os().skip(1);
    while let Some(flag) = args.next() {
        let value = || format!("expected a value after {}", flag.to_string_lossy());
        match flag.to_str() {
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return Ok(());
            }
            Some("--seed") if seed.is_none() => {
                let arg = args.next().ok_or_else(value)?;
                seed = Some(
                    arg.to_str()
                        .and_then(|s| s.parse::<u64>().ok())
                        .ok_or("--seed must be an unsigned 64-bit decimal integer")?,
                );
            }
            Some("--family") if family.is_none() => {
                let arg = args.next().ok_or_else(value)?;
                family = Some(match arg.to_str() {
                    Some("straight") => CourseFamily::Straight,
                    Some("diagonal") => CourseFamily::Diagonal,
                    Some("sequence") => CourseFamily::Sequence,
                    _ => return Err("--family must be straight, diagonal or sequence".into()),
                });
            }
            Some("--output") if output.is_none() => {
                output = Some(PathBuf::from(args.next().ok_or_else(value)?));
            }
            _ => {
                return Err(
                    format!("unexpected or repeated option {}", flag.to_string_lossy()).into(),
                );
            }
        }
    }
    let seed = seed.ok_or("--seed is required")?;
    let family = family.ok_or("--family is required")?;
    let output = output.ok_or("--output is required")?;
    generate_course(seed, &GeneratorConfig::new(family))?.save(output)?;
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
