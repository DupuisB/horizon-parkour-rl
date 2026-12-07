use crate::{
    authoring::validate_name,
    course::Course,
    replay::{Episode, Replay},
};
#[cfg(unix)]
use rustix::fs::{AtFlags, Dir, FileType, Mode, OFlags, open, openat, statat};
use serde::Deserialize;
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::{
    env,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
#[cfg(windows)]
#[path = "replay_files_windows.rs"]
mod windows;

const MAX_BYTES: u64 = 4 * 1024 * 1024;
const MAX_DIRECTORY_ENTRIES: usize = 256;

#[cfg(unix)]
pub struct ReplayDirectory(OwnedFd);
#[cfg(windows)]
pub struct ReplayDirectory {
    path: std::path::PathBuf,
    _root: File,
}

#[derive(Default, Deserialize)]
pub struct Metadata {
    pub checkpoint: Option<String>,
    pub model_ticks: Option<u64>,
    pub trained_ticks: Option<u64>,
    pub env_ticks: Option<u64>,
}

impl Metadata {
    pub fn label(&self) -> String {
        let ticks = self
            .model_ticks
            .map(|n| format!("model ticks {n}"))
            .or_else(|| self.trained_ticks.map(|n| format!("trained ticks {n}")))
            .or_else(|| self.env_ticks.map(|n| format!("environment ticks {n}")));
        if let Some(checkpoint) = self.checkpoint.as_deref().filter(|name| !name.is_empty()) {
            let basename = checkpoint.rsplit('/').next().unwrap_or(checkpoint);
            let label: String = basename
                .chars()
                .filter(|ch| !ch.is_control())
                .take(40)
                .collect();
            return ticks.map_or_else(
                || format!("Checkpoint {label}"),
                |ticks| format!("{label} | {ticks}"),
            );
        }
        ticks.unwrap_or_else(|| "Checkpoint unavailable".into())
    }
}

#[derive(Deserialize)]
struct Recording {
    #[serde(flatten)]
    episode: Episode,
    #[serde(flatten)]
    metadata: Metadata,
}

impl ReplayDirectory {
    pub fn configured() -> Result<Self, String> {
        let path = env::var_os("PARKOUR_REPLAY_DIR")
            .ok_or("Missing PARKOUR_REPLAY_DIR. Launch via scripts/native-client.sh.")?;
        Self::open(Path::new(&path))
    }

    #[cfg(unix)]
    pub fn open(path: &Path) -> Result<Self, String> {
        open(
            path,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map(Self)
        .map_err(|error| format!("Could not open the archive directory: {error}"))
    }

    #[cfg(unix)]
    pub fn list(&self) -> Result<Vec<String>, String> {
        let mut names = Vec::new();
        for (index, entry) in Dir::read_from(&self.0)
            .map_err(|error| error.to_string())?
            .enumerate()
        {
            if index >= MAX_DIRECTORY_ENTRIES + 2 {
                return Err(format!(
                    "Replay directory exceeds {MAX_DIRECTORY_ENTRIES} entries."
                ));
            }
            let entry = entry.map_err(|error| error.to_string())?;
            let Ok(file) = entry.file_name().to_str() else {
                continue;
            };
            let Some(name) = file
                .strip_suffix(".json")
                .filter(|name| validate_name(name).is_ok())
            else {
                continue;
            };
            if self.is_replay_file(file) && self.is_replay_file(&format!("{name}.course.json")) {
                names.push(name.into());
            }
        }
        names.sort_unstable();
        Ok(names)
    }

    #[cfg(unix)]
    fn is_replay_file(&self, filename: &str) -> bool {
        statat(&self.0, filename, AtFlags::SYMLINK_NOFOLLOW).is_ok_and(|stat| {
            FileType::from_raw_mode(stat.st_mode) == FileType::RegularFile
                && stat.st_nlink == 1
                && (1..=MAX_BYTES as i64).contains(&stat.st_size)
        })
    }

    #[cfg(unix)]
    pub fn open_file(&self, filename: &str) -> Result<File, String> {
        self.open_file_bounded(filename, Some(MAX_BYTES))
    }

    #[cfg(unix)]
    pub fn open_tail_file(&self, filename: &str) -> Result<File, String> {
        self.open_file_bounded(filename, None)
    }

    #[cfg(unix)]
    fn open_file_bounded(&self, filename: &str, max_bytes: Option<u64>) -> Result<File, String> {
        validate_path(filename)?;
        let error = |message: &dyn std::fmt::Display| format!("{filename}: {message}");
        let mut components = filename.rsplitn(2, '/');
        let leaf = components.next().unwrap();
        let mut directory = None;
        if let Some(parent) = components.next() {
            for part in parent.split('/') {
                let base = directory.as_ref().unwrap_or(&self.0);
                directory = Some(
                    openat(
                        base,
                        part,
                        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                        Mode::empty(),
                    )
                    .map_err(|e| error(&e))?,
                );
            }
        }
        let fd = openat(
            directory.as_ref().unwrap_or(&self.0),
            leaf,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(|e| error(&e))?;
        let file = File::from(fd);
        let stat = rustix::fs::fstat(&file).map_err(|e| error(&e))?;
        if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile || stat.st_nlink != 1 {
            return Err(error(&"expected a regular file with one link"));
        }
        if max_bytes.is_some_and(|limit| stat.st_size < 0 || stat.st_size as u64 > limit) {
            return Err(error(&"file exceeds 4 MiB"));
        }
        Ok(file)
    }

    #[cfg(unix)]
    pub fn list_subdirs(&self, prefix: &str, limit: usize) -> Result<Vec<String>, String> {
        let mut names = Vec::new();
        for entry in Dir::read_from(&self.0).map_err(|error| error.to_string())? {
            let entry = entry.map_err(|error| error.to_string())?;
            let Ok(name) = entry.file_name().to_str() else {
                continue;
            };
            if !name.starts_with(prefix) || validate_path(name).is_err() {
                continue;
            }
            if statat(&self.0, name, AtFlags::SYMLINK_NOFOLLOW)
                .is_ok_and(|stat| FileType::from_raw_mode(stat.st_mode) == FileType::Directory)
            {
                names.push(name.into());
            }
        }
        names.sort_unstable_by(|a, b| b.cmp(a));
        names.truncate(limit);
        Ok(names)
    }

    pub fn available(&self, filename: &str) -> bool {
        self.open_file(filename)
            .is_ok_and(|file| file.metadata().is_ok_and(|info| info.len() > 0))
    }

    pub fn read(&self, filename: &str) -> Result<String, String> {
        self.read_bounded(filename, MAX_BYTES)
    }

    pub fn read_bounded(&self, filename: &str, limit: u64) -> Result<String, String> {
        let file = self.open_file(filename)?;
        let mut data = String::new();
        file.take(limit + 1)
            .read_to_string(&mut data)
            .map_err(|e| format!("{filename}: {e}"))?;
        if data.is_empty() || data.len() as u64 > limit {
            return Err(format!(
                "{filename}: file is empty or exceeds {limit} bytes"
            ));
        }
        Ok(data)
    }

    pub fn read_tail(&self, filename: &str, max_bytes: u64) -> Result<String, String> {
        let mut file = self.open_tail_file(filename)?;
        let len = file
            .metadata()
            .map_err(|e| format!("{filename}: {e}"))?
            .len();
        let offset = len.saturating_sub(max_bytes);
        if offset > 0 {
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("{filename}: {e}"))?;
        }
        let mut bytes = Vec::new();
        file.take(max_bytes)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("{filename}: {e}"))?;
        let text = String::from_utf8_lossy(&bytes);
        if offset > 0 {
            Ok(text
                .split_once('\n')
                .map_or_else(String::new, |(_, rest)| rest.to_owned()))
        } else {
            Ok(text.into_owned())
        }
    }

    pub fn load(&self, name: &str) -> Result<(Course, Replay, Metadata), String> {
        validate_name(name)?;
        let course = Course::from_json(&self.read(&format!("{name}.course.json"))?)
            .map_err(|error| format!("Invalid course v1 for {name}: {error}"))?;
        let (replay, metadata) = parse_recording(&course, &self.read(&format!("{name}.json"))?)
            .map_err(|error| format!("Invalid M7 replay {name}: {error}"))?;
        Ok((course, replay, metadata))
    }
}

pub fn validate_path(path: &str) -> Result<(), String> {
    if path.len() > 512
        || path.split('/').any(|part| {
            !part
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphanumeric)
                || !part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        })
    {
        return Err(format!("Invalid relative archive path {path:?}."));
    }
    Ok(())
}

pub fn parse_recording(course: &Course, data: &str) -> Result<(Replay, Metadata), String> {
    let recording: Recording = serde_json::from_str(data).map_err(|error| error.to_string())?;
    let action_version = recording.episode.action_version;
    let replay = Replay::new(course, recording.episode).map_err(|error| error.to_string())?;
    match action_version {
        None | Some(1 | 5 | 7) => {}
        Some(version @ (2 | 3 | 4)) => {
            for frame in replay.frames() {
                if frame.yaw.is_none()
                    || (version >= 3 && frame.tick != 0 && frame.heading.is_none())
                    || frame
                        .heading
                        .is_some_and(|h| h > if version == 4 { 6 } else { 5 })
                {
                    return Err(format!(
                        "Replay tick {} lacks look data for action version {version}.",
                        frame.tick
                    ));
                }
            }
        }
        Some(version) => return Err(format!("Unsupported replay action version {version}.")),
    }

    Ok((replay, recording.metadata))
}

#[cfg(test)]
mod parkour_replay_tests {
    use super::*;
    use crate::parkour_replay_fixtures::{COURSE, TRACE};
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    #[cfg(windows)]
    use std::os::windows::fs::symlink_file as symlink;
    use std::{fs, path::PathBuf, time::SystemTime};

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            let stamp = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = env::temp_dir().join(format!(
                "parkour-replay-test-{}-{stamp}",
                std::process::id()
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        fn put(&self, filename: &str, data: &str) {
            fs::write(self.0.join(filename), data).unwrap();
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn current_and_legacy_replays_load_with_exact_positions_and_optional_metadata() {
        let temp = Temp::new();
        temp.put("run.course.json", COURSE);
        temp.put("run.json", TRACE);
        let directory = ReplayDirectory::open(&temp.0).unwrap();
        let (_, replay, metadata) = directory.load("run").unwrap();
        assert_eq!(replay.last().position[0].to_bits(), 1.5_f64.to_bits() + 1);
        assert_eq!(metadata.label(), "ticks-123.zip | model ticks 123");
        assert_eq!(replay.current().grounded, None);
        assert_eq!(replay.current().velocity, None);

        let legacy = TRACE
            .replace(r#","yaw":90"#, "")
            .replace(r#","heading":2,"yaw":-22.5"#, "")
            .replace(r#","heading":0,"yaw":-22.5"#, "")
            .replace(r#", "action_version":3,"#, ",")
            .replace(
                r#""checkpoint":"checkpoints/ticks-123.zip", "model_ticks":123,"#,
                "",
            );
        temp.put("run.json", &legacy);
        let (_, mut replay, metadata) = directory.load("run").unwrap();
        replay.seek(2);
        assert_eq!(replay.current_orientation(), [90.0, -15.0]);
        assert_eq!(metadata.label(), "Checkpoint unavailable");
        let relative = TRACE
            .replace("action_version\":3", "action_version\":4")
            .replace("heading\":2", "heading\":6");
        temp.put("run.json", &relative);
        assert!(directory.load("run").is_ok());
        temp.put("run.json", &TRACE.replace("heading\":2", "heading\":6"));
        assert!(directory.load("run").is_err());

        let requested = relative
            .replace("action_version\":4", "action_version\":5")
            .replace("\"heading\":6", "\"crouch\":true,\"heading\":6")
            .replace("\"heading\":0", "\"crouch\":false,\"heading\":0");
        temp.put("run.json", &requested);
        let (_, mut replay, _) = directory.load("run").unwrap();
        replay.seek(1);
        assert_eq!(replay.current().crouch, Some(true));
        temp.put("run.json", &requested.replace("\"crouch\":false,", ""));
        assert!(directory.load("run").is_err());
    }

    #[test]
    fn rejects_invalid_json_identity_order_initial_pose_missing_yaw_and_incomplete_episodes() {
        let temp = Temp::new();
        temp.put("run.course.json", COURSE);
        let directory = ReplayDirectory::open(&temp.0).unwrap();
        for (trace, error) in [
            ("{".into(), "Invalid M7 replay"),
            (TRACE.replace("native-test", "other"), "course ID"),
            (TRACE.replace(r#""tick":1"#, r#""tick":2"#), "index 1"),
            (TRACE.replace(r#""yaw":90"#, r#""yaw":0"#), "tick 0"),
            (TRACE.replace(r#","yaw":90"#, ""), "lacks look data"),
            (TRACE.replace("success", "running"), "index 2"),
        ] {
            temp.put("run.json", &trace);
            assert!(matches!(directory.load("run"), Err(message) if message.contains(error)));
        }
        temp.put("run.json", &TRACE.replace("success", "truncated"));
        assert!(directory.load("run").is_ok());
    }

    #[test]
    fn pairs_are_bounded_and_reject_links_and_non_regular_files() {
        let temp = Temp::new();
        temp.put("good.course.json", COURSE);
        temp.put("good.json", TRACE);
        temp.put("orphan.json", TRACE);
        for name in ["link", "hard", "fifo", "big"] {
            temp.put(&format!("{name}.course.json"), COURSE);
        }
        symlink("/etc/passwd", temp.0.join("link.json")).unwrap();
        fs::hard_link(temp.0.join("orphan.json"), temp.0.join("hard.json")).unwrap();
        #[cfg(unix)]
        rustix::fs::mkfifoat(rustix::fs::CWD, temp.0.join("fifo.json"), Mode::RUSR).unwrap();
        fs::File::create(temp.0.join("big.json"))
            .unwrap()
            .set_len(MAX_BYTES + 1)
            .unwrap();
        let directory = ReplayDirectory::open(&temp.0).unwrap();
        assert_eq!(directory.list().unwrap(), ["good"]);
        for name in ["../good", "link", "hard", "fifo", "big", "good.json"] {
            assert!(directory.load(name).is_err(), "{name}");
        }
        for index in 0..MAX_DIRECTORY_ENTRIES {
            temp.put(&format!("extra-{index}"), "ignored");
        }
        assert!(directory.list().unwrap_err().contains("256"));
    }
}
