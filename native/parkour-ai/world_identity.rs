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
    let path = save.join(MARKER);
    // Horizon holds the save session lock before WorldOpenReady. A nonce keeps
    // a replacement save at the same path separate. The path separates copies.
    let nonce = match OpenOptions::new().write(true).create_new(true).open(&path) {
        Ok(mut file) => {
            let nonce = format!("{:016x}", RandomState::new().hash_one(SystemTime::now()));
            file.write_all(nonce.as_bytes())?;
            file.sync_all()?;
            nonce
        }
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            let mut nonce = String::new();
            File::open(path)?.take(17).read_to_string(&mut nonce)?;
            if nonce.len() != 16 || !nonce.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Invalid Parkour save ID",
                ));
            }
            nonce
        }
        Err(error) => return Err(error),
    };
    let mut identity = Sha256::new();
    identity.update(save.as_os_str().as_encoded_bytes());
    identity.update([0]);
    identity.update(nonce.as_bytes());
    Ok(format!("{:x}", identity.finalize()))
}

pub fn export_dir(world: &str) -> Result<PathBuf, String> {
    env::var_os("PARKOUR_EXPORT_DIR")
        .map(|root| PathBuf::from(root).join(world))
        .ok_or_else(|| crate::training::LAUNCH_GUIDANCE.into())
}

pub const UNAVAILABLE: &str =
    "Save identity is unavailable. Reopen the save and check the Horizon log.";

#[cfg(test)]
mod m8_tests {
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
}
