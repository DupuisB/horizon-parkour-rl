use horizon_parkour_rl::{
    benchmark::{check, export_course, generate},
    environment::HorizonResources,
};
use std::{env, error::Error, path::Path, process::ExitCode};

const USAGE: &str =
    "Usage: parkour-benchmark generate NEW_DIR | check DIR | course DIR COURSE_ID OUTPUT";

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [flag] if flag == "--help" || flag == "-h" => println!("{USAGE}"),
        [mode, dir] if mode == "generate" || mode == "check" => {
            let root = env::var_os("HORIZON_RESOURCES")
                .ok_or("set HORIZON_RESOURCES to the prepared Minecraft 26.3 bundle")?;
            let resources = HorizonResources::load(root)?;
            if mode == "generate" {
                generate(Path::new(dir), &resources)?;
            } else {
                check(Path::new(dir), &resources)?;
            }
        }
        [mode, dir, id, output] if mode == "course" => {
            export_course(
                Path::new(dir),
                id.to_str().ok_or("invalid course ID")?,
                Path::new(output),
            )?;
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
