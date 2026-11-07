//! Atomic publishing for M1 course files.

use crate::course::{Course, CourseError};
use std::{io::Write, path::Path};

impl Course {
    /// Writes a validated course to a temporary file beside the destination, then replaces it.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), CourseError> {
        self.save_impl(path.as_ref(), true)
    }

    /// Writes a validated course atomically and fails if the destination exists.
    pub fn save_new(&self, path: impl AsRef<Path>) -> Result<(), CourseError> {
        self.save_impl(path.as_ref(), false)
    }

    fn save_impl(&self, path: &Path, replace: bool) -> Result<(), CourseError> {
        let json = self.to_json()?;
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut file = tempfile::NamedTempFile::new_in(parent)?;
        file.write_all(json.as_bytes())?;
        let saved = if replace {
            file.persist(path)
        } else {
            file.persist_noclobber(path)
        };
        saved.map_err(|error| error.error)?;
        Ok(())
    }
}
