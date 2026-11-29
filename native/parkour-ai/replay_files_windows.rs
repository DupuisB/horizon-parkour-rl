//! NTFS archive reader: pin parent directories, reject reparse points and
//! hard links, retain bounded reads and permit atomic manifest replacement.
use super::{MAX_BYTES, MAX_DIRECTORY_ENTRIES, ReplayDirectory, validate_path};
use std::{
    fs::{self, File, OpenOptions},
    os::windows::fs::{MetadataExt, OpenOptionsExt},
    path::Path,
};

fn open_checked(path: &Path, directory: bool, max_bytes: Option<u64>) -> Result<File, String> {
    let file = OpenOptions::new()
        .read(true)
        // Parents cannot be renamed/deleted during traversal. Leaf handles
        // share deletion so the publisher can atomically replace a manifest.
        .share_mode(if directory { 3 } else { 7 })
        .custom_flags(0x00200000 | if directory { 0x02000000 } else { 0 })
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let info = file.metadata().map_err(|e| e.to_string())?;
    if info.file_attributes() & 0x400 != 0
        || info.is_dir() != directory
        || (!directory && !info.is_file())
    {
        return Err("Expected a regular archive entry without reparse points".into());
    }
    if !directory
        && (max_bytes.is_some_and(|limit| info.len() > limit)
            || parkour_windows_files::link_count(&file).map_err(|e| e.to_string())? != 1)
    {
        return Err("Expected a regular file with one link, at most 4 MiB".into());
    }
    Ok(file)
}

impl ReplayDirectory {
    pub fn open(path: &Path) -> Result<Self, String> {
        // The configured root may resolve through a user-selected directory,
        // as on Unix. Descendants must never traverse junctions or symlinks.
        let path = fs::canonicalize(path).map_err(|e| e.to_string())?;
        let root = open_checked(&path, true, None)?;
        Ok(Self { path, _root: root })
    }

    pub fn open_file(&self, filename: &str) -> Result<File, String> {
        self.open_file_bounded(filename, Some(MAX_BYTES))
    }

    pub fn open_tail_file(&self, filename: &str) -> Result<File, String> {
        self.open_file_bounded(filename, None)
    }

    fn open_file_bounded(&self, filename: &str, max_bytes: Option<u64>) -> Result<File, String> {
        validate_path(filename)?;
        let mut path = self.path.clone();
        let mut parents = Vec::new();
        let parts: Vec<_> = filename.split('/').collect();
        for (index, part) in parts.iter().enumerate() {
            path.push(part);
            if index + 1 != parts.len() {
                parents.push(open_checked(&path, true, None)?);
            }
        }
        open_checked(&path, false, max_bytes)
    }

    pub fn list_subdirs(&self, prefix: &str, limit: usize) -> Result<Vec<String>, String> {
        let mut names = Vec::new();
        for entry in fs::read_dir(&self.path).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !name.starts_with(prefix) || validate_path(&name).is_err() {
                continue;
            }
            if entry
                .file_type()
                .is_ok_and(|kind| kind.is_dir() && !kind.is_symlink())
            {
                names.push(name);
            }
        }
        names.sort_unstable_by(|a, b| b.cmp(a));
        names.truncate(limit);
        Ok(names)
    }

    pub fn list(&self) -> Result<Vec<String>, String> {
        let mut names = Vec::new();
        for (index, entry) in fs::read_dir(&self.path)
            .map_err(|e| e.to_string())?
            .enumerate()
        {
            if index >= MAX_DIRECTORY_ENTRIES {
                return Err(format!(
                    "Replay directory exceeds {MAX_DIRECTORY_ENTRIES} entries."
                ));
            }
            let name = entry.map_err(|e| e.to_string())?.file_name();
            let Some(file) = name.to_str() else { continue };
            let Some(name) = file
                .strip_suffix(".json")
                .filter(|n| crate::authoring::validate_name(n).is_ok())
            else {
                continue;
            };
            if self.available(file) && self.available(&format!("{name}.course.json")) {
                names.push(name.to_owned());
            }
        }
        names.sort_unstable();
        Ok(names)
    }
}
