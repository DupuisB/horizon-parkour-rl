use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{File, OpenOptions},
    hash::{BuildHasher, RandomState},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::SystemTime,
};

const MARKER: &str = "parkour-save-id";

pub fn identify(save: &Path) -> io::Result<String> {
    let save = save.canonicalize()?;
    if let Some(nonce) = read_marker(&save)? {
        return Ok(identity(&save, &nonce));
    }
    // Earlier clients used the initial dimension's chunk storage directory.
    // Keep its original path in the hash so existing exports and runs resolve.
    let mut legacy = None;
    for dimension in [
        "minecraft:overworld",
        "minecraft:the_nether",
        "minecraft:the_end",
    ] {
        let folder = horizon_client::save::dimension_dir(&save, dimension);
        if let Some(nonce) = read_marker(&folder)? {
            let folder = folder.canonicalize()?;
            if !folder.starts_with(&save) || legacy.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Ambiguous or external Parkour dimension save marker",
                ));
            }
            legacy = Some(identity(&folder, &nonce));
        }
    }
    if let Some(id) = legacy {
        return Ok(id);
    }

    // Horizon holds the save session lock before WorldOpenReady. The save
    // root exists by then, even before the first chunk has been written.
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(save.join(MARKER))?;
    let nonce = format!("{:016x}", RandomState::new().hash_one(SystemTime::now()));
    file.write_all(nonce.as_bytes())?;
    file.sync_all()?;
    Ok(identity(&save, &nonce))
}

fn read_marker(folder: &Path) -> io::Result<Option<String>> {
    let file = match File::open(folder.join(MARKER)) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut nonce = String::new();
    file.take(17).read_to_string(&mut nonce)?;
    if nonce.len() != 16 || !nonce.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid Parkour save ID",
        ));
    }
    Ok(Some(nonce))
}

fn identity(folder: &Path, nonce: &str) -> String {
    let mut digest = Sha256::new();
    digest.update(folder.as_os_str().as_encoded_bytes());
    digest.update([0]);
    digest.update(nonce.as_bytes());
    format!("{:x}", digest.finalize())
}

pub fn export_dir(world: &str) -> Result<PathBuf, String> {
    env::var_os("PARKOUR_EXPORT_DIR")
        .map(|root| PathBuf::from(root).join(world))
        .ok_or_else(|| crate::training::LAUNCH_GUIDANCE.into())
}

pub const UNAVAILABLE: &str =
    "Save identity is unavailable. Reopen the save and check the Horizon log.";

#[cfg(test)]
mod parkour_tests {
    use super::*;
    use std::fs;

    #[test]
    fn reopening_preserves_identity_and_copies_or_replacements_are_distinct() {
        let root = env::temp_dir().join(format!("parkour-{:x}", RandomState::new().hash_one(())));
        let a = root.join("save A");
        let b = root.join("save B");
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();
        let id = identify(&a).unwrap();
        assert_eq!(id, identify(&a).unwrap());
        assert_eq!(id, identify(&a.join(".")).unwrap());
        fs::copy(a.join(MARKER), b.join(MARKER)).unwrap();
        assert_ne!(id, identify(&b).unwrap());
        fs::remove_file(a.join(MARKER)).unwrap();
        assert_ne!(id, identify(&a).unwrap());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn opens_before_chunk_storage_exists_and_keeps_id_after_chunks_are_saved() {
        let root = env::temp_dir().join(format!("parkour-{:x}", RandomState::new().hash_one(())));
        fs::create_dir(&root).unwrap();
        let overworld = horizon_client::save::dimension_dir(&root, "minecraft:overworld");
        assert!(!overworld.exists());
        let id = identify(&root).unwrap();
        assert!(root.join(MARKER).is_file());
        assert!(!overworld.exists());
        fs::create_dir_all(&overworld).unwrap();
        assert_eq!(identify(&root).unwrap(), id);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn keeps_existing_dimension_id_and_rejects_ambiguous_markers() {
        let root = env::temp_dir().join(format!("parkour-{:x}", RandomState::new().hash_one(())));
        let overworld = horizon_client::save::dimension_dir(&root, "minecraft:overworld");
        fs::create_dir_all(&overworld).unwrap();
        let nonce = "0123456789abcdef";
        fs::write(overworld.join(MARKER), nonce).unwrap();
        let old_id = identity(&overworld.canonicalize().unwrap(), nonce);
        assert_eq!(identify(&root).unwrap(), old_id);
        assert!(!root.join(MARKER).exists());

        let nether = horizon_client::save::dimension_dir(&root, "minecraft:the_nether");
        fs::create_dir_all(&nether).unwrap();
        fs::write(nether.join(MARKER), nonce).unwrap();
        assert_eq!(
            identify(&root).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(!root.join(MARKER).exists());
        fs::remove_dir_all(root).unwrap();
    }
}
