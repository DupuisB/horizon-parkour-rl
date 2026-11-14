//! Validate the portable configuration used by managed workers.
use parkour_config::ResolvedConfig;
use std::{
    env,
    io::{self, Write},
    process::ExitCode,
};

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let input = ResolvedConfig::read(io::stdin().lock())?;
    match args.as_slice() {
        [command] if command == "resolve" => {
            let canonical = ResolvedConfig::canonicalize(&input)?;
            io::stdout()
                .lock()
                .write_all(&canonical)
                .map_err(|error| error.to_string())?;
        }
        [command, digest] if command == "check" => {
            ResolvedConfig::load(&input, digest)?;
        }
        _ => {
            return Err(
                "usage: parkour-config resolve | check SHA256 (reads JSON from stdin)".into(),
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("parkour-config: {error}");
            ExitCode::FAILURE
        }
    }
}
