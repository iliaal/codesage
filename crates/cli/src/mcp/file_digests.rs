//! Content hashes of working-tree files, kept between requests.
//!
//! The staleness check hashes every file an answer names, and consecutive
//! answers name mostly the same unchanged files.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

use codesage_parser::discover::content_hash;

/// Bound the map; the daemon serves many projects over its lifetime.
const MAX_FILES: usize = 4096;

/// A file changed this recently is hashed again next time: a second write
/// within one timestamp tick of the file system would leave the stamp as is.
const SETTLED_SECS: i64 = 3;

#[derive(Default)]
pub(super) struct FileDigests {
    files: parking_lot::Mutex<HashMap<PathBuf, (Stamp, String)>>,
}

/// Every write to a file moves its ctime, which no program can set back.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Stamp {
    device: u64,
    inode: u64,
    size: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl Stamp {
    #[cfg(unix)]
    fn of(path: &Path) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::metadata(path).ok()?;
        Some(Self {
            device: meta.dev(),
            inode: meta.ino(),
            size: meta.size(),
            modified: (meta.mtime(), meta.mtime_nsec()),
            changed: (meta.ctime(), meta.ctime_nsec()),
        })
    }

    /// Without a ctime nothing proves that a file is unchanged.
    #[cfg(not(unix))]
    fn of(_path: &Path) -> Option<Self> {
        None
    }

    fn settled(self, now: i64) -> bool {
        self.changed.0.max(self.modified.0) + SETTLED_SECS < now
    }
}

impl FileDigests {
    /// The content hash of `path`, read from disk unless its stamp is the one
    /// it was hashed under.
    pub(super) fn hash(&self, path: &Path) -> io::Result<String> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_secs() as i64);
        self.hash_at(path, now)
    }

    fn hash_at(&self, path: &Path, now: i64) -> io::Result<String> {
        let before = Stamp::of(path);
        if let Some(before) = before
            && let Some((stamp, hash)) = self.files.lock().get(path)
            && *stamp == before
        {
            return Ok(hash.clone());
        }
        let hash = content_hash(&std::fs::read(path)?);
        if let Some(stamp) = before.filter(|stamp| stamp.settled(now))
            && Stamp::of(path) == Some(stamp)
        {
            let mut files = self.files.lock();
            if files.len() >= MAX_FILES {
                files.clear();
            }
            files.insert(path.to_owned(), (stamp, hash.clone()));
        }
        Ok(hash)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    const LATER: i64 = i64::MAX;

    fn kept(digests: &FileDigests) -> usize {
        digests.files.lock().len()
    }

    #[test]
    fn a_changed_file_is_hashed_again() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.rs");
        let digests = FileDigests::default();
        std::fs::write(&path, "one").unwrap();
        let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
        assert_eq!(digests.hash_at(&path, LATER).unwrap(), content_hash(b"one"));
        assert_eq!(kept(&digests), 1);
        assert_eq!(digests.hash_at(&path, LATER).unwrap(), content_hash(b"one"));

        // Same size and a restored mtime: only the ctime tells.
        std::thread::sleep(std::time::Duration::from_millis(50));
        std::fs::write(&path, "two").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(modified)
            .unwrap();
        assert_eq!(digests.hash_at(&path, LATER).unwrap(), content_hash(b"two"));

        // Another file moved into its place.
        let other = dir.path().join("b.rs");
        std::fs::write(&other, "six").unwrap();
        std::fs::rename(&other, &path).unwrap();
        assert_eq!(digests.hash_at(&path, LATER).unwrap(), content_hash(b"six"));

        std::fs::remove_file(&path).unwrap();
        assert!(digests.hash_at(&path, LATER).is_err());
    }

    #[test]
    fn a_file_written_moments_ago_is_not_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.rs");
        std::fs::write(&path, "one").unwrap();
        let digests = FileDigests::default();
        assert_eq!(digests.hash(&path).unwrap(), content_hash(b"one"));
        assert_eq!(kept(&digests), 0);
    }

    #[test]
    fn the_map_stays_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.rs");
        std::fs::write(&path, "one").unwrap();
        let digests = FileDigests::default();
        let stamp = Stamp::of(&path).unwrap();
        for i in 0..MAX_FILES {
            digests
                .files
                .lock()
                .insert(PathBuf::from(i.to_string()), (stamp, String::new()));
        }
        digests.hash_at(&path, LATER).unwrap();
        assert_eq!(kept(&digests), 1);
    }
}
