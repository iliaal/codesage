//! Embedding vectors of texts seen before, shared by every project of one user.
//!
//! An index keeps vectors by file. The cache keeps them by content, so text that
//! reaches another path, another worktree, or an index that lost it when a branch
//! was switched keeps its vector. Rows are only ever a copy of work that can be
//! repeated: a caller treats every error here as "not cached".

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, ErrorCode, OptionalExtension, params};
use sha2::{Digest, Sha256};

use crate::db::embedding_from_bytes;
use crate::embedding_to_bytes;

/// Bump when the key or row layout changes; rows of an older format are dropped.
const FORMAT: i64 = 1;

/// Share of the size limit one eviction frees, so that a full cache does not
/// evict on every write.
const EVICTION_SHARE: u64 = 10;

/// Another process may be writing a batch. Waiting much longer than this would
/// cost more than the vectors save.
const BUSY_TIMEOUT: Duration = Duration::from_secs(2);

pub struct EmbeddingCache {
    conn: Connection,
    max_bytes: u64,
}

/// The identity of the vectors goes first and is length-prefixed, so no text can
/// imitate another model's key.
fn key(identity: &str, text: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update((identity.len() as u64).to_le_bytes());
    hasher.update(identity.as_bytes());
    hasher.update(text.as_bytes());
    hasher.finalize().into()
}

impl EmbeddingCache {
    /// Open or create the cache at `path`, holding about `max_bytes` of data.
    pub fn open(path: &Path, max_bytes: u64) -> Result<Self> {
        if let Some(directory) = path.parent() {
            create_private_directory(directory)
                .with_context(|| format!("creating {}", directory.display()))?;
        }
        create_private_file(path).with_context(|| format!("creating {}", path.display()))?;
        let mut conn =
            Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        conn.busy_timeout(BUSY_TIMEOUT)?;
        // SQLite reports busy at once, without the busy handler, while another
        // first open is switching the journal mode. The mode belongs to the
        // file, so a connection that loses that race needs no switch of its own.
        match conn.pragma_update(None, "journal_mode", "WAL") {
            Err(error) if error.sqlite_error_code() != Some(ErrorCode::DatabaseBusy) => {
                return Err(error.into());
            }
            _ => {}
        }
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        let version = |conn: &Connection| -> rusqlite::Result<i64> {
            conn.query_row("PRAGMA user_version", [], |row| row.get(0))
        };
        if version(&conn)? != FORMAT {
            let transaction =
                conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            // Another process may have created the table since the first look.
            let found = version(&transaction)?;
            ensure!(
                found <= FORMAT,
                "{} has format {found}, newer than this CodeSage reads",
                path.display()
            );
            if found < FORMAT {
                transaction.execute_batch(&format!(
                    "DROP TABLE IF EXISTS vectors;
                     CREATE TABLE vectors (
                         id INTEGER PRIMARY KEY AUTOINCREMENT,
                         key BLOB NOT NULL UNIQUE,
                         vector BLOB NOT NULL
                     );
                     PRAGMA user_version = {FORMAT};"
                ))?;
            }
            transaction.commit()?;
        }
        Ok(Self { conn, max_bytes })
    }

    /// The vector of each text under `identity`, in input order. A row that is
    /// not a finite vector of `dim` values counts as missing.
    pub fn get(
        &self,
        identity: &str,
        dim: Option<usize>,
        texts: &[&str],
    ) -> Result<Vec<Option<Vec<f32>>>> {
        let mut statement = self
            .conn
            .prepare_cached("SELECT vector FROM vectors WHERE key = ?1")?;
        texts
            .iter()
            .map(|text| {
                let bytes: Option<Vec<u8>> = statement
                    .query_row(params![key(identity, text)], |row| row.get(0))
                    .optional()?;
                Ok(bytes
                    .and_then(|bytes| embedding_from_bytes(&bytes).ok())
                    .filter(|vector| {
                        !vector.is_empty()
                            && dim.is_none_or(|dim| vector.len() == dim)
                            && vector.iter().all(|value| value.is_finite())
                    }))
            })
            .collect()
    }

    /// Store `vectors` for `texts`, replacing what the cache held for them, then
    /// drop the oldest rows if the cache is over its limit.
    pub fn put(&mut self, identity: &str, texts: &[&str], vectors: &[Vec<f32>]) -> Result<()> {
        ensure!(
            texts.len() == vectors.len(),
            "{} vectors for {} texts",
            vectors.len(),
            texts.len()
        );
        let transaction = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        {
            let mut statement = transaction
                .prepare_cached("INSERT OR REPLACE INTO vectors(key, vector) VALUES (?1, ?2)")?;
            for (text, vector) in texts.iter().zip(vectors) {
                statement.execute(params![key(identity, text), embedding_to_bytes(vector)])?;
            }
        }
        transaction.commit()?;
        self.evict()
    }

    /// Bytes in use. Pages freed by an eviction stay in the file and are reused.
    fn used_bytes(&self) -> Result<u64> {
        let pragma = |name: &str| -> Result<u64> {
            Ok(self
                .conn
                .query_row(&format!("PRAGMA {name}"), [], |row| row.get::<_, i64>(0))?
                .unsigned_abs())
        };
        Ok((pragma("page_count")? - pragma("freelist_count")?) * pragma("page_size")?)
    }

    fn evict(&mut self) -> Result<()> {
        let used = self.used_bytes()?;
        if used <= self.max_bytes {
            return Ok(());
        }
        let excess = used - self.max_bytes + self.max_bytes / EVICTION_SHARE;
        let rows: u64 = self
            .conn
            .query_row("SELECT count(*) FROM vectors", [], |row| {
                row.get::<_, i64>(0)
            })?
            .unsigned_abs();
        let drop = (u128::from(rows) * u128::from(excess)).div_ceil(u128::from(used.max(1)));
        self.conn.execute(
            "DELETE FROM vectors WHERE id IN (SELECT id FROM vectors ORDER BY id LIMIT ?1)",
            [i64::try_from(drop).unwrap_or(i64::MAX)],
        )?;
        Ok(())
    }
}

/// Where the cache lives: `$XDG_CACHE_HOME/codesage`, else `~/.cache/codesage`.
/// A relative `XDG_CACHE_HOME` is ignored, as its specification requires.
pub fn default_path(
    cache_home: Option<&std::ffi::OsStr>,
    home: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    let absolute = |value: Option<&std::ffi::OsStr>| {
        value.map(PathBuf::from).filter(|path| path.is_absolute())
    };
    absolute(cache_home)
        .or_else(|| absolute(home).map(|home| home.join(".cache")))
        .map(|directory| directory.join("codesage").join("embeddings.db"))
}

/// Vectors say something about the text they came from: only the user reads them.
fn create_private_directory(path: &Path) -> std::io::Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder.create(path)
}

/// SQLite gives its `-wal` and `-shm` files the mode of the database file.
fn create_private_file(path: &Path) -> std::io::Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.append(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    options.open(path).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: u64 = 64 << 20;

    fn cache(limit: u64) -> (tempfile::TempDir, EmbeddingCache) {
        let directory = tempfile::tempdir().unwrap();
        let cache = EmbeddingCache::open(&directory.path().join("c/e.db"), limit).unwrap();
        (directory, cache)
    }

    #[test]
    fn vectors_come_back_bit_for_bit_and_only_for_their_identity() {
        let (directory, mut cache) = cache(LIMIT);
        let vector = vec![0.1_f32, -0.0, f32::MIN_POSITIVE, 1.0 / 3.0];
        cache
            .put("model-a", &["fn a() {}"], std::slice::from_ref(&vector))
            .unwrap();
        drop(cache);
        let cache = EmbeddingCache::open(&directory.path().join("c/e.db"), LIMIT).unwrap();

        let found = cache
            .get("model-a", Some(4), &["fn b() {}", "fn a() {}"])
            .unwrap();
        assert!(found[0].is_none());
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(found[1].as_ref().unwrap()), bits(&vector));
        assert_eq!(cache.get("model-b", None, &["fn a() {}"]).unwrap(), [None]);
        // The boundary between identity and text is part of the key.
        assert_eq!(
            cache.get("model-", None, &["afn a() {}"]).unwrap(),
            [None],
            "identity and text must not run together"
        );
    }

    #[test]
    fn damaged_rows_count_as_missing() {
        let (_directory, mut cache) = cache(LIMIT);
        cache
            .put("m", &["short", "nan"], &[vec![1.0; 3], vec![f32::NAN; 4]])
            .unwrap();
        assert_eq!(
            cache.get("m", Some(4), &["short", "nan"]).unwrap(),
            [None, None]
        );
        cache
            .conn
            .execute("UPDATE vectors SET vector = x'010203'", [])
            .unwrap();
        assert_eq!(cache.get("m", None, &["short"]).unwrap(), [None]);
    }

    #[test]
    fn a_full_cache_drops_the_oldest_rows_and_stays_near_its_limit() {
        let limit = 1 << 20;
        let (_directory, mut cache) = cache(limit);
        let text = |batch: usize, row: usize| format!("text {batch} {row}");
        for batch in 0..40 {
            let texts: Vec<String> = (0..50).map(|row| text(batch, row)).collect();
            let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
            cache.put("m", &texts, &vec![vec![0.5; 768]; 50]).unwrap();
            assert!(cache.used_bytes().unwrap() <= limit, "batch {batch}");
        }
        assert_eq!(cache.get("m", None, &[&text(0, 0)]).unwrap(), [None]);
        assert!(cache.get("m", None, &[&text(39, 49)]).unwrap()[0].is_some());
    }

    #[test]
    fn two_handles_write_the_same_texts() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("e.db");
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let mut cache = EmbeddingCache::open(&path, LIMIT).unwrap();
                    for row in 0..50 {
                        let text = format!("text {row}");
                        cache.put("m", &[&text], &[vec![row as f32; 8]]).unwrap();
                    }
                });
            }
        });
        let cache = EmbeddingCache::open(&path, LIMIT).unwrap();
        for row in 0..50 {
            let found = cache.get("m", Some(8), &[&format!("text {row}")]).unwrap();
            assert_eq!(found, [Some(vec![row as f32; 8])]);
        }
    }

    #[test]
    fn a_busy_journal_mode_switch_does_not_fail_the_open() {
        let (directory, opened) = cache(LIMIT);
        drop(opened);
        let path = directory.path().join("c/e.db");
        let holder = Connection::open(&path).unwrap();
        holder
            .pragma_update(None, "journal_mode", "DELETE")
            .unwrap();
        holder.execute_batch("BEGIN IMMEDIATE").unwrap();

        let cache = EmbeddingCache::open(&path, LIMIT).unwrap();

        assert_eq!(cache.get("m", None, &["a"]).unwrap(), [None]);
    }

    #[test]
    fn a_newer_format_is_refused_and_an_older_one_replaced() {
        let (directory, mut cache) = cache(LIMIT);
        let path = directory.path().join("c/e.db");
        cache.put("m", &["a"], &[vec![1.0]]).unwrap();
        cache
            .conn
            .pragma_update(None, "user_version", FORMAT + 1)
            .unwrap();
        assert!(EmbeddingCache::open(&path, LIMIT).is_err());
        assert!(cache.get("m", None, &["a"]).unwrap()[0].is_some());

        cache
            .conn
            .pragma_update(None, "user_version", FORMAT - 1)
            .unwrap();
        let reopened = EmbeddingCache::open(&path, LIMIT).unwrap();
        assert_eq!(reopened.get("m", None, &["a"]).unwrap(), [None]);
    }

    #[cfg(unix)]
    #[test]
    fn only_the_user_can_read_the_cache() {
        use std::os::unix::fs::PermissionsExt as _;
        let (directory, mut cache) = cache(LIMIT);
        cache.put("m", &["a"], &[vec![1.0]]).unwrap();
        for (name, mode) in [("c", 0o700), ("c/e.db", 0o600), ("c/e.db-wal", 0o600)] {
            let metadata = std::fs::metadata(directory.path().join(name)).unwrap();
            assert_eq!(metadata.permissions().mode() & 0o777, mode, "{name}");
        }
    }

    #[test]
    fn the_path_follows_the_xdg_rules() {
        let path = |cache: Option<&str>, home: Option<&str>| {
            default_path(
                cache.map(std::ffi::OsStr::new),
                home.map(std::ffi::OsStr::new),
            )
        };
        assert_eq!(
            path(Some("/x"), Some("/h")),
            Some("/x/codesage/embeddings.db".into())
        );
        for ignored in [None, Some(""), Some("relative")] {
            assert_eq!(
                path(ignored, Some("/h")),
                Some("/h/.cache/codesage/embeddings.db".into())
            );
        }
        assert_eq!(path(None, None), None);
    }
}
