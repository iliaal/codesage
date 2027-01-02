//! Database connections and shared helpers; storage operations live in submodules.

use std::cell::RefCell;
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Result;
use codesage_protocol::{ReferenceKind, SymbolKind};
use rusqlite::{Connection, OptionalExtension, params};

use crate::schema::{
    FTS_REPAIR_ROW_CAP, FtsRepairOutcome, FtsSidecarHealth, READ_BUSY_TIMEOUT_MS,
    ensure_chunk_table, fts_sidecar_health, fts_table_name, init_db, init_vec_extension,
    model_table_name, model_table_prefix, path_table_name, rebuild_path_sidecar,
    repair_fts_sidecar_capped,
};

pub use codesage_protocol::DEFAULT_EMBEDDING_DIM;

mod features;
mod git_authors;
mod git_hist;
mod hash_cache;
mod js_paths;
mod overlay;
mod python_memo;
mod python_sites;
mod semantic;
mod sidecar_verdicts;
mod structural;
mod vector_table;

pub use git_hist::{
    CoChangeRow, CoChangeWrite, GitFileRow, GitHistoryBuild, GitHistoryBuildStatus,
    GitHistoryProgress, ONE_OFF_RANK_MULTIPLIER, RECURRING_SPAN_SECS, STAGED_ENVIRONMENT_TTL_SECS,
    STAGED_ENVIRONMENTS_KEPT,
};
pub use js_paths::JsPathProbe;
pub use overlay::StructuralOverlayFile;
pub use python_memo::PythonMemoScope;
pub use semantic::{
    Compaction, RawSearchRow, SemanticFreshness, embedding_from_bytes, embedding_to_bytes,
};
pub use sidecar_verdicts::PathSidecarVerdicts;
pub use structural::{
    DefinitionSite, FingerprintInput, ImportPairs, PathImport, PythonPackageProbes,
    StoredFingerprint,
};

/// Reject unknown stored enums as typed conversion errors; never relabel schema skew.
pub(super) fn row_enum<T>(
    s: &str,
    parse: impl Fn(&str) -> Option<T>,
    label: &str,
) -> rusqlite::Result<T> {
    parse(s).ok_or_else(|| {
        rusqlite::Error::FromSqlConversionFailure(
            0,
            rusqlite::types::Type::Text,
            format!("unknown {label} in row: {s:?}").into(),
        )
    })
}

/// Match only UNIQUE/PRIMARY KEY violations anywhere in the error chain.
/// Other constraints and storage failures are systemic, not skippable file collisions.
pub fn is_unique_violation(e: &anyhow::Error) -> bool {
    e.chain().any(|cause| {
        matches!(
            cause
                .downcast_ref::<rusqlite::Error>()
                .and_then(rusqlite::Error::sqlite_extended_error_code),
            Some(
                rusqlite::ffi::SQLITE_CONSTRAINT_UNIQUE
                    | rusqlite::ffi::SQLITE_CONSTRAINT_PRIMARYKEY
            )
        )
    })
}

pub(super) fn row_symbol_kind(s: &str) -> rusqlite::Result<SymbolKind> {
    row_enum(s, SymbolKind::parse, "SymbolKind")
}

pub(super) fn row_reference_kind(s: &str) -> rusqlite::Result<ReferenceKind> {
    row_enum(s, ReferenceKind::parse, "ReferenceKind")
}

/// Read (last_sha, last_indexed_at) at id=1; missing/empty SHA means no state.
/// `table` must be a hardcoded identifier, never user input.
pub(super) fn get_index_state(conn: &Connection, table: &str) -> Result<Option<(String, i64)>> {
    let sql = format!("SELECT last_sha, last_indexed_at FROM {table} WHERE id = 1");
    let row = conn.query_row(&sql, [], |r| {
        Ok((r.get::<_, Option<String>>(0)?, r.get::<_, i64>(1)?))
    });
    match row {
        Ok((Some(sha), at)) if !sha.is_empty() => Ok(Some((sha, at))),
        Ok(_) => Ok(None),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Stamp `(id = 1, last_sha, last_indexed_at = unixepoch())` on a single-row
/// index-state table. See [`get_index_state`] for the table-name contract.
pub(super) fn set_index_state(conn: &Connection, table: &str, sha: &str) -> Result<()> {
    let sql = format!(
        "INSERT INTO {table} (id, last_sha, last_indexed_at)
         VALUES (1, ?1, unixepoch())
         ON CONFLICT(id) DO UPDATE SET
             last_sha = excluded.last_sha,
             last_indexed_at = excluded.last_indexed_at"
    );
    conn.execute(&sql, params![sha])?;
    Ok(())
}

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

pub struct Database {
    pub(super) conn: Connection,
    pub(super) chunk_table: String,
    cache_id: u64,
    /// Sidecar verdicts this handle may reuse; see [`Database::ensure_sidecars`].
    verified_sidecars: RefCell<semantic::SidecarMemo>,
    /// Python binding answers; see [`Database::python_memo_scope`].
    python_memo: RefCell<python_memo::PythonMemo>,
    /// Recorded JS/TS path configs; see [`Database::js_path_configs`].
    js_path_memo: RefCell<js_paths::JsPathMemo>,
}

pub struct ReadSnapshot<'a> {
    _transaction: Option<rusqlite::Transaction<'a>>,
}

#[cfg(unix)]
unsafe extern "C" {
    fn codesage_sqlite_main_file_identity(
        db: *mut std::ffi::c_void,
        out_dev: *mut u64,
        out_ino: *mut u64,
    ) -> std::ffi::c_int;
}

/// Read the exact `(st_dev, st_ino)` of `conn`'s currently open `main`
/// database descriptor without taking ownership of SQLite's fd.
#[cfg(unix)]
pub fn connection_open_file_identity(conn: &Connection) -> Option<(u64, u64)> {
    let mut dev = 0u64;
    let mut ino = 0u64;
    // SAFETY: `conn.handle()` is a live `sqlite3*` for this call; `dev` and `ino`
    // are valid writable stack pointers and are not retained after return.
    let ok =
        unsafe { codesage_sqlite_main_file_identity(conn.handle().cast(), &mut dev, &mut ino) };
    (ok != 0).then_some((dev, ino))
}

#[cfg(not(unix))]
pub fn connection_open_file_identity(_conn: &Connection) -> Option<(u64, u64)> {
    None
}

/// An unsupported VFS cannot attest that this connection still names its opened file.
#[cfg(unix)]
fn connection_matches_open_file_identity_opt(
    conn: &Connection,
    expected_path: &Path,
    expected_identity: Option<(u64, u64)>,
) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let Some(opened_path) = conn.path().filter(|path| !path.is_empty()) else {
        return Ok(false);
    };
    let identity = |path: &Path| -> Result<Option<(u64, u64)>> {
        match std::fs::metadata(path) {
            Ok(metadata) if metadata.is_file() => Ok(Some((metadata.dev(), metadata.ino()))),
            Ok(_) => Ok(None),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    };
    let expected = match expected_identity {
        Some(expected) => expected,
        None => match identity(expected_path)? {
            Some(expected) => expected,
            None => return Ok(false),
        },
    };
    if identity(expected_path)? != Some(expected) {
        return Ok(false);
    }
    if identity(Path::new(opened_path))? != Some(expected) {
        return Ok(false);
    }
    let mut moved: std::ffi::c_int = 0;
    // SAFETY: conn owns a live SQLite handle for this call; HAS_MOVED accepts a
    // writable int pointer, retains no pointer, and does not execute SQL callbacks.
    let code = unsafe {
        rusqlite::ffi::sqlite3_file_control(
            conn.handle(),
            c"main".as_ptr(),
            rusqlite::ffi::SQLITE_FCNTL_HAS_MOVED,
            (&mut moved as *mut std::ffi::c_int).cast(),
        )
    };
    match code {
        rusqlite::ffi::SQLITE_OK => Ok(moved == 0
            && identity(expected_path)? == Some(expected)
            && identity(Path::new(opened_path))? == Some(expected)),
        rusqlite::ffi::SQLITE_NOTFOUND => Ok(false),
        code => Err(rusqlite::Error::SqliteFailure(rusqlite::ffi::Error::new(code), None).into()),
    }
}

#[cfg(unix)]
pub fn connection_path_still_matches_open_file(
    conn: &Connection,
    expected_path: &Path,
) -> Result<bool> {
    connection_matches_open_file_identity_opt(conn, expected_path, None)
}

#[cfg(unix)]
pub fn connection_matches_open_file_identity(
    conn: &Connection,
    expected_path: &Path,
    expected_dev: u64,
    expected_ino: u64,
) -> Result<bool> {
    if connection_open_file_identity(conn) != Some((expected_dev, expected_ino)) {
        return Ok(false);
    }
    connection_matches_open_file_identity_opt(
        conn,
        expected_path,
        Some((expected_dev, expected_ino)),
    )
}

#[cfg(not(unix))]
pub fn connection_path_still_matches_open_file(
    _conn: &Connection,
    _expected_path: &Path,
) -> Result<bool> {
    Ok(false)
}

#[cfg(not(unix))]
pub fn connection_matches_open_file_identity(
    _conn: &Connection,
    _expected_path: &Path,
    _expected_dev: u64,
    _expected_ino: u64,
) -> Result<bool> {
    Ok(false)
}

fn install_work_control(conn: &mut Connection) -> Result<()> {
    let control = codesage_protocol::work::current();
    let controlled = control.is_some();
    let registration = control.as_ref().map(|control| {
        let interrupt = conn.get_interrupt_handle();
        control.on_cancel(std::sync::Arc::new(move || interrupt.interrupt()))
    });
    if let Some(control) = &control {
        control.check()?;
    }
    conn.progress_handler(
        256,
        Some(move || {
            let _registration = &registration;
            control
                .as_ref()
                .is_some_and(|outer| outer.reason().is_some())
                || codesage_protocol::work::current()
                    .is_some_and(|nested| nested.reason().is_some())
        }),
    )?;
    // Without QPSG, a plan that peeks at a bound `= ?` value marks the
    // statement for reprepare on rebind, and rusqlite clears bindings each
    // time a cached statement is returned, so every reuse recompiled it.
    conn.set_db_config(
        rusqlite::config::DbConfig::SQLITE_DBCONFIG_ENABLE_QPSG,
        true,
    )?;
    if controlled {
        conn.busy_timeout(std::time::Duration::from_millis(100))?;
    }
    Ok(())
}

pub(super) fn quote_ident(identifier: &str) -> String {
    identifier.replace('"', "\"\"")
}

fn harden_db_path_permissions(path: &Path) -> Result<()> {
    harden_db_path_permissions_impl(path)
}

#[cfg(unix)]
fn harden_db_path_permissions_impl(path: &Path) -> Result<()> {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    // lstat, never stat: `.codesage/` lives inside the repository work tree, so
    // a cloned repo can ship `.codesage`, `index.db` or either sidecar as a
    // symlink. chmod(2) resolves symlinks and std has no lchmod, so following
    // one would rewrite the mode of an arbitrary file the user owns.
    if let Some(parent) = path.parent()
        && parent.file_name().and_then(|n| n.to_str()) == Some(".codesage")
        && fs::symlink_metadata(parent)
            .map(|m| m.is_dir())
            .unwrap_or(false)
    {
        fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
    }

    for sidecar in db_sidecar_paths(path) {
        if fs::symlink_metadata(&sidecar)
            .map(|m| m.is_file())
            .unwrap_or(false)
        {
            match fs::set_permissions(&sidecar, fs::Permissions::from_mode(0o600)) {
                // SQLite deletes `-wal` and `-shm` when another process closes
                // the last connection, which can happen after the lstat above.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                result => result?,
            }
        }
    }

    Ok(())
}

#[cfg(not(unix))]
fn harden_db_path_permissions_impl(_path: &Path) -> Result<()> {
    Ok(())
}

/// Reject repo-planted symlinks before SQLite resolves unixFullPathname;
/// its later O_NOFOLLOW would otherwise protect only the resolved target.
fn reject_symlinked_db_path(path: &Path) -> Result<()> {
    // A symlinked .codesage directory also redirects the DB and WAL/SHM files.
    if let Some(parent) = path.parent()
        && parent.file_name().and_then(|n| n.to_str()) == Some(".codesage")
        && std::fs::symlink_metadata(parent)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
    {
        anyhow::bail!(
            "refusing to use index database {}: {} is a symlink",
            path.display(),
            parent.display()
        );
    }
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => anyhow::bail!(
            "refusing to use index database {}: it is a symlink",
            path.display()
        ),
        Ok(meta) if !meta.is_file() => anyhow::bail!(
            "refusing to use index database {}: it is not a regular file",
            path.display()
        ),
        _ => {}
    }
    Ok(())
}

/// Pre-create a missing DB file with private permissions so it is never born
/// with umask-derived world/group bits (SQLite would otherwise create it).
#[cfg(unix)]
fn create_private_db_file(path: &Path) -> Result<()> {
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;

    if !path.exists() {
        // exists() misses dangling links; O_NOFOLLOW prevents creating their target.
        OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .read(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn create_private_db_file(_path: &Path) -> Result<()> {
    Ok(())
}

/// Without create, a deleted index must error instead of becoming an empty index.
fn open_connection(path: &Path, create: bool) -> Result<Connection> {
    init_vec_extension();
    reject_symlinked_db_path(path)?;
    if create {
        create_private_db_file(path)?;
    } else if !path.exists() {
        anyhow::bail!(
            "index database {} does not exist (project not onboarded, or its index was deleted)",
            path.display()
        );
    }
    harden_db_path_permissions(path)?;
    let mut conn = if create {
        Connection::open(path)?
    } else {
        use rusqlite::OpenFlags;
        Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_URI
                | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|e| match e {
            rusqlite::Error::SqliteFailure(ffi_err, _)
                if ffi_err.code == rusqlite::ErrorCode::CannotOpen =>
            {
                anyhow::anyhow!(
                    "index database {} does not exist (project not onboarded, or its index was deleted)",
                    path.display()
                )
            }
            other => other.into(),
        })?
    };
    install_work_control(&mut conn)?;
    init_db(&conn)?;
    Ok(conn)
}

/// Read/write handle with connection-local pragmas only: no migrations or
/// journal-mode change. Callers must tolerate older/newer or damaged schemas.
fn open_connection_no_migrations(path: &Path) -> Result<Connection> {
    init_vec_extension();
    reject_symlinked_db_path(path)?;
    if !path.exists() {
        anyhow::bail!(
            "index database {} does not exist (project not onboarded, or its index was deleted)",
            path.display()
        );
    }
    harden_db_path_permissions(path)?;
    use rusqlite::OpenFlags;
    let mut conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(|e| match e {
        rusqlite::Error::SqliteFailure(ffi_err, _)
            if ffi_err.code == rusqlite::ErrorCode::CannotOpen =>
        {
            anyhow::anyhow!(
                "index database {} does not exist (project not onboarded, or its index was deleted)",
                path.display()
            )
        }
        other => other.into(),
    })?;
    install_work_control(&mut conn)?;
    conn.execute_batch("PRAGMA foreign_keys=ON;")?;
    conn.set_prepared_statement_cache_capacity(crate::schema::STATEMENT_CACHE_CAPACITY);
    crate::schema::set_busy_timeout(&conn, READ_BUSY_TIMEOUT_MS)?;
    conn.execute_batch("PRAGMA mmap_size=268435456;")?;
    conn.execute_batch("PRAGMA cache_size=-65536;")?;
    Ok(conn)
}

/// Migration-free reads may predate semantic_models; absence means unknown.
fn semantic_models_table_exists(conn: &Connection) -> Result<bool> {
    Ok(conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'semantic_models'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .map(|n| n > 0)?)
}

#[cfg(unix)]
fn db_sidecar_paths(path: &Path) -> [PathBuf; 3] {
    [
        path.to_path_buf(),
        PathBuf::from(format!("{}-wal", path.display())),
        PathBuf::from(format!("{}-shm", path.display())),
    ]
}

fn existing_chunk_table_name(conn: &Connection, chunk_table: &str) -> Result<Option<String>> {
    Ok(conn
        .query_row(
            "SELECT m.name FROM sqlite_master m
         WHERE m.type = 'table' AND lower(m.name) = lower(?1)
           AND EXISTS (
               SELECT 1 FROM sqlite_master aux
               WHERE aux.type = 'table' AND lower(aux.name) = lower(?1 || '_info')
           )",
            params![chunk_table],
            |row| row.get(0),
        )
        .optional()?)
}

fn chunk_table_exists(conn: &Connection, chunk_table: &str) -> Result<bool> {
    Ok(existing_chunk_table_name(conn, chunk_table)?.is_some())
}

fn chunk_table_count(conn: &Connection, chunk_table: &str) -> Result<i64> {
    let sql = format!("SELECT COUNT(*) FROM \"{}\"", quote_ident(chunk_table));
    Ok(conn.query_row(&sql, [], |row| row.get(0))?)
}

fn semantic_model_metadata(conn: &Connection, chunk_table: &str) -> Result<Option<(String, i64)>> {
    Ok(conn
        .query_row(
            "SELECT model, dim FROM semantic_models
             WHERE lower(chunk_table) = lower(?1)
             ORDER BY CASE WHEN chunk_table = ?1 THEN 0 ELSE 1 END, chunk_table
             LIMIT 1",
            params![chunk_table],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?)
}

fn legacy_chunk_table_candidates(conn: &Connection, model: &str) -> Result<Vec<String>> {
    legacy_chunk_table_candidates_filtered(conn, model, None)
}

fn legacy_chunk_table_candidates_filtered(
    conn: &Connection,
    model: &str,
    target_dim: Option<usize>,
) -> Result<Vec<String>> {
    let prefix = model_table_prefix(model);
    // Without the registry every vec table lacks metadata by definition;
    // list them directly instead of failing on the missing join target.
    let mut stmt = if semantic_models_table_exists(conn)? {
        conn.prepare(
            "SELECT m.name FROM sqlite_master m
             LEFT JOIN semantic_models sm ON lower(sm.chunk_table) = lower(m.name)
             WHERE m.type = 'table'
               AND lower(m.name) GLOB lower(?1)
               AND sm.chunk_table IS NULL
               AND EXISTS (
                   SELECT 1 FROM sqlite_master aux
                   WHERE aux.type = 'table' AND aux.name = m.name || '_info'
               )
             ORDER BY m.name",
        )?
    } else {
        conn.prepare(
            "SELECT m.name FROM sqlite_master m
             WHERE m.type = 'table'
               AND lower(m.name) GLOB lower(?1)
               AND EXISTS (
                   SELECT 1 FROM sqlite_master aux
                   WHERE aux.type = 'table' AND aux.name = m.name || '_info'
               )
             ORDER BY m.name",
        )?
    };
    let rows = stmt
        .query_map(params![format!("{prefix}*")], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let target_suffix = target_dim.map(|dim| dim.to_string());
    let mut populated = Vec::new();
    for table in rows {
        let lower_table = table.to_lowercase();
        let lower_prefix = prefix.to_lowercase();
        let Some(dim_suffix) = lower_table.strip_prefix(&lower_prefix) else {
            continue;
        };
        let dim_matches = match target_suffix.as_deref() {
            Some(expected) => dim_suffix == expected,
            None => !dim_suffix.is_empty() && dim_suffix.bytes().all(|b| b.is_ascii_digit()),
        };
        if dim_matches && chunk_table_count(conn, &table)? > 0 {
            populated.push(table);
        }
    }
    Ok(populated)
}

pub(super) fn drop_chunk_table_group(conn: &Connection, table_name: &str) -> Result<()> {
    if !table_name.starts_with("chunks_") {
        anyhow::bail!("refusing to drop non-chunks table: {table_name}");
    }
    let fts_table = fts_table_name(table_name);
    let vocab_table = format!("{fts_table}_vocab");
    conn.execute_batch("SAVEPOINT drop_chunk_table_group")?;
    let result = (|| -> Result<()> {
        let vocab_sql = format!("DROP TABLE IF EXISTS \"{}\"", quote_ident(&vocab_table));
        conn.execute(&vocab_sql, [])?;
        let fts_sql = format!("DROP TABLE IF EXISTS \"{}\"", quote_ident(&fts_table));
        conn.execute(&fts_sql, [])?;
        let paths_sql = format!(
            "DROP TABLE IF EXISTS \"{}\"",
            quote_ident(&path_table_name(table_name))
        );
        conn.execute(&paths_sql, [])?;
        conn.execute(
            "DELETE FROM semantic_files WHERE chunk_table = ?1",
            params![table_name],
        )?;
        conn.execute(
            "DELETE FROM semantic_models WHERE chunk_table = ?1",
            params![table_name],
        )?;
        let sql = format!("DROP TABLE IF EXISTS \"{}\"", quote_ident(table_name));
        conn.execute(&sql, [])?;
        Ok(())
    })();
    match result {
        Ok(()) => {
            conn.execute_batch("RELEASE drop_chunk_table_group")?;
            Ok(())
        }
        Err(e) => {
            let _ = conn.execute_batch("ROLLBACK TO drop_chunk_table_group");
            let _ = conn.execute_batch("RELEASE drop_chunk_table_group");
            Err(e)
        }
    }
}

/// Unknown/foreign vector provenance, mapped to EXIT_STALE_INDEX by CLI callers.
#[derive(Debug)]
pub struct StaleSemanticFingerprint {
    /// Chunk table whose vectors cannot be vouched for.
    pub chunk_table: String,
    /// Fingerprint the table records, if any. `None` means unrecorded: a row
    /// that predates the column, a table no completed pass attested, or a
    /// registry the migration-free read never saw.
    pub stored: Option<String>,
    /// Fingerprint the caller runs under.
    pub expected: String,
}

impl std::fmt::Display for StaleSemanticFingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.stored {
            Some(stored) => write!(
                f,
                "chunk table {:?} holds vectors embedded under a different setup (stored {stored}, current {}); run `codesage index --full` to rebuild it",
                self.chunk_table, self.expected
            ),
            None => write!(
                f,
                "chunk table {:?} records no semantic fingerprint (never fully embedded under this CodeSage version, or a rebuild did not complete); run `codesage index --full` to rebuild it",
                self.chunk_table
            ),
        }
    }
}

impl std::error::Error for StaleSemanticFingerprint {}

/// Inspect optional columns on `semantic_models` so read-only opens tolerate
/// pre-0011 (no `fingerprint`) and pre-0016 (no `artifact_digest` / `artifact_stat_key`)
/// schemas without running migrations.
fn semantic_models_columns(conn: &Connection) -> Result<(bool, bool, bool)> {
    let mut stmt = conn.prepare("PRAGMA table_info('semantic_models')")?;
    let mut has_fingerprint = false;
    let mut has_artifact_digest = false;
    let mut has_artifact_stat_key = false;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    for col in rows {
        match col?.as_str() {
            "fingerprint" => has_fingerprint = true,
            "artifact_digest" => has_artifact_digest = true,
            "artifact_stat_key" => has_artifact_stat_key = true,
            _ => {}
        }
    }
    Ok((has_fingerprint, has_artifact_digest, has_artifact_stat_key))
}

/// Stored fingerprint for `chunk_table`: `None` when no registry row exists
/// or its fingerprint column is NULL. A missing `semantic_models` table (a
/// migration-free read on a pre-registry schema) also reads as `None`:
/// unknown is never a match.
fn stored_semantic_fingerprint(conn: &Connection, chunk_table: &str) -> Result<Option<String>> {
    if !semantic_models_columns(conn)?.0 {
        return Ok(None);
    }
    Ok(conn
        .query_row(
            "SELECT fingerprint FROM semantic_models WHERE chunk_table = ?1",
            params![chunk_table],
            |row| row.get::<_, Option<String>>(0),
        )
        .optional()?
        .flatten())
}

/// Deny-by-default fingerprint gate behind the `open_for_model_*_with_fingerprint`
/// constructors and [`Database::require_semantic_fingerprint`]. A stored
/// fingerprint equal to `expected` passes; anything else refuses when the
/// table actually holds vectors. An empty (or not-yet-created) table passes:
/// the indexing pass opening it is what will populate and attest it, and
/// refusing there would make the first index impossible.
fn ensure_semantic_fingerprint_compatible(
    conn: &Connection,
    chunk_table: &str,
    expected: &str,
) -> Result<()> {
    anyhow::ensure!(
        !expected.is_empty(),
        "cannot check a semantic fingerprint against an empty expected value"
    );
    if !chunk_table_exists(conn, chunk_table)? {
        return Ok(());
    }
    match stored_semantic_fingerprint(conn, chunk_table)? {
        Some(stored) if stored == expected => Ok(()),
        stored => {
            if chunk_table_count(conn, chunk_table)? == 0 {
                return Ok(());
            }
            Err(StaleSemanticFingerprint {
                chunk_table: chunk_table.to_string(),
                stored,
                expected: expected.to_string(),
            }
            .into())
        }
    }
}

fn ensure_semantic_model_compatible(
    conn: &Connection,
    chunk_table: &str,
    model: &str,
    dim: usize,
    expected_fingerprint: Option<&str>,
) -> Result<()> {
    let existing = semantic_model_metadata(conn, chunk_table)?;

    if let Some((existing_model, existing_dim)) = existing.as_ref()
        && (existing_model != model || *existing_dim != dim as i64)
    {
        anyhow::bail!(
            "chunk table {chunk_table:?} is already recorded for model {existing_model:?} dim {existing_dim}, cannot reuse for model {model:?} dim {dim}"
        );
    }

    if existing.is_none() && chunk_table_exists(conn, chunk_table)? {
        let rows = chunk_table_count(conn, chunk_table)?;
        if rows > 0 {
            anyhow::bail!(
                "chunk table {chunk_table:?} exists with {rows} chunks but has no exact semantic model metadata; run `codesage index --full` with this CodeSage version to rebuild it before using model {model:?} dim {dim}"
            );
        }
    }

    if let Some(expected) = expected_fingerprint {
        ensure_semantic_fingerprint_compatible(conn, chunk_table, expected)?;
    }

    Ok(())
}

fn clear_semantic_fingerprint_for(conn: &Connection, chunk_table: &str) -> Result<()> {
    conn.execute(
        "UPDATE semantic_models
         SET fingerprint = NULL, artifact_digest = NULL, artifact_stat_key = NULL
         WHERE chunk_table = ?1",
        params![chunk_table],
    )?;
    Ok(())
}

/// Completed-pass fingerprint plus optional artifact digest/stat key for reuse
/// without rereading model files. Older attestations may omit those extras.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticAttestation {
    pub fingerprint: String,
    pub artifact_digest: Option<String>,
    pub artifact_stat_key: Option<String>,
}

fn record_semantic_model_table(
    conn: &Connection,
    chunk_table: &str,
    model: &str,
    dim: usize,
    refresh_indexed_at: bool,
) -> Result<()> {
    // Both statements below take the write lock even when they change
    // nothing, and every model open runs this, so each is preceded by a read:
    // a search must not wait on, or fail behind, an indexing transaction.
    let case_variant: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM semantic_models
                       WHERE lower(chunk_table) = lower(?1) AND chunk_table <> ?1)",
        params![chunk_table],
        |row| row.get(0),
    )?;
    if case_variant {
        conn.execute(
            "DELETE FROM semantic_models
             WHERE lower(chunk_table) = lower(?1) AND chunk_table <> ?1",
            params![chunk_table],
        )?;
    }
    let recorded: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM semantic_models
                       WHERE chunk_table = ?1 AND model = ?2 AND dim = ?3)",
        params![chunk_table, model, dim as i64],
        |row| row.get(0),
    )?;
    if refresh_indexed_at || !recorded {
        conn.execute(
            "INSERT INTO semantic_models (chunk_table, model, dim, indexed_at)
             VALUES (?1, ?2, ?3, unixepoch())
             ON CONFLICT(chunk_table) DO UPDATE SET
                 model = excluded.model,
                 dim = excluded.dim,
                 indexed_at = excluded.indexed_at
             WHERE ?4 OR semantic_models.model <> excluded.model
                      OR semantic_models.dim <> excluded.dim",
            params![chunk_table, model, dim as i64, refresh_indexed_at],
        )?;
    }
    Ok(())
}

impl Database {
    /// Filesystem path of this connection; in-memory databases return `None`.
    pub fn path(&self) -> Option<&Path> {
        self.conn
            .path()
            .filter(|path| !path.is_empty())
            .map(Path::new)
    }

    /// Generation for process-local structural caches. Connection identity is
    /// required because SQLite's data_version is comparable only on one handle.
    /// total_changes covers local writes; data_version covers other connections.
    /// Never cache a transaction's view: it may be an old snapshot or roll back.
    pub fn structural_cache_token(&self) -> Result<Option<(u64, u64, i64)>> {
        if !self.conn.is_autocommit() {
            return Ok(None);
        }
        Ok(Some((
            self.cache_id,
            self.conn.total_changes(),
            self.data_version()?,
        )))
    }

    pub fn path_still_matches_open_file(&self, expected_path: &Path) -> Result<bool> {
        connection_path_still_matches_open_file(&self.conn, expected_path)
    }

    /// Exact `(st_dev, st_ino)` of this handle's open `main` database descriptor
    /// (`None` for in-memory handles).
    pub fn open_file_identity(&self) -> Option<(u64, u64)> {
        connection_open_file_identity(&self.conn)
    }

    /// Verify this handle's actual open `main` file descriptor matches
    /// `(expected_dev, expected_ino)` AND `expected_path` still resolves to that
    /// same file, catching both A -> B -> A swaps and cross-device replacements
    /// with identical inode numbers.
    pub fn matches_open_file_identity(
        &self,
        expected_path: &Path,
        expected_dev: u64,
        expected_ino: u64,
    ) -> Result<bool> {
        connection_matches_open_file_identity(&self.conn, expected_path, expected_dev, expected_ino)
    }
    /// Compare only across reads from this same connection, outside a snapshot.
    pub fn data_version(&self) -> Result<i64> {
        codesage_protocol::work::checkpoint()?;
        Ok(self
            .conn
            .query_row("PRAGMA data_version", [], |row| row.get(0))?)
    }

    /// Pin reads until this guard drops, or reuse an existing transaction owned
    /// by the caller. A nested guard does not extend that transaction's lifetime.
    pub fn read_snapshot(&self) -> Result<ReadSnapshot<'_>> {
        codesage_protocol::work::checkpoint()?;
        if !self.conn.is_autocommit() {
            return Ok(ReadSnapshot { _transaction: None });
        }
        let transaction = self.conn.unchecked_transaction()?;
        transaction.query_row("SELECT count(*) FROM sqlite_master", [], |row| {
            row.get::<_, i64>(0)
        })?;
        Ok(ReadSnapshot {
            _transaction: Some(transaction),
        })
    }

    pub fn read_snapshot_active(&self) -> bool {
        !self.conn.is_autocommit()
    }

    /// Open/create a structural handle without selecting a semantic chunk table.
    pub fn open(path: &Path) -> Result<Self> {
        let conn = open_connection(path, true)?;
        harden_db_path_permissions(path)?;
        Ok(Database {
            conn,
            chunk_table: String::new(),
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            verified_sidecars: Default::default(),
            python_memo: Default::default(),
            js_path_memo: Default::default(),
        })
    }

    /// Open a structural handle without recreating a missing index.
    pub fn open_existing(path: &Path) -> Result<Self> {
        let conn = open_connection(path, false)?;
        harden_db_path_permissions(path)?;
        Ok(Database {
            conn,
            chunk_table: String::new(),
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            verified_sidecars: Default::default(),
            python_memo: Default::default(),
            js_path_memo: Default::default(),
        })
    }

    /// Migration-free structural reads tolerate the schema on disk, including
    /// newer or damaged schemas. The handle is read/write for WAL support;
    /// writers must use open_existing/open_for_model_existing to migrate first.
    pub fn open_existing_read(path: &Path) -> Result<Self> {
        let conn = open_connection_no_migrations(path)?;
        harden_db_path_permissions(path)?;
        Ok(Database {
            conn,
            chunk_table: String::new(),
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            verified_sidecars: Default::default(),
            python_memo: Default::default(),
            js_path_memo: Default::default(),
        })
    }

    /// Open an existing index for reading only.
    ///
    /// Differs from [`Database::open`] in three ways that matter to a caller
    /// firing on every edit, or running where the checkout is not writable:
    ///
    /// - **No permission change.** `open` hardens the `.codesage` directory to
    ///   0700 and the database to 0600 on every call. As the owner that
    ///   succeeds regardless of the current mode, so a plain read silently
    ///   widens permissions an operator narrowed, and costs two `chmod`
    ///   syscalls per invocation. On a read-only filesystem it returns `EROFS`
    ///   and the read fails outright.
    /// - **Read-only flags**, so the handle cannot modify an index it is only
    ///   reading.
    /// - **No schema batch and no migrations.** `journal_mode=WAL` is itself a
    ///   write, and the migration runner writes too. A caller using this must
    ///   therefore tolerate whatever schema is on disk rather than assume the
    ///   current one.
    ///
    /// WAL reads retain SQLite's locking and change detection. If required
    /// sidecars cannot be opened or initialized, return the original error:
    /// reader permissions do not guarantee that other processes cannot write.
    /// This API never opens the database as an immutable snapshot.
    pub fn open_read_only(path: &Path) -> Result<Self> {
        use rusqlite::OpenFlags;
        init_vec_extension();
        reject_symlinked_db_path(path)?;
        if !path.exists() {
            anyhow::bail!(
                "index database {} does not exist (project not onboarded, or its index was deleted)",
                path.display()
            );
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let mut conn = Connection::open_with_flags(path, flags)?;
        install_work_control(&mut conn)?;
        conn.execute_batch("PRAGMA temp_store = MEMORY")?;
        // Opening is lazy: probe before handing back a handle whose first WAL
        // read may fail because it cannot initialize the required sidecars.
        if let Err(error) = conn.query_row("SELECT count(*) FROM sqlite_master", [], |row| {
            row.get::<_, i64>(0)
        }) {
            codesage_protocol::work::checkpoint()?;
            return Err(error.into());
        }
        crate::schema::init_db_read_only(&conn)?;
        Ok(Database {
            conn,
            chunk_table: String::new(),
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            verified_sidecars: Default::default(),
            python_memo: Default::default(),
            js_path_memo: Default::default(),
        })
    }

    pub fn open_for_model(path: &Path, model: &str, dim: usize) -> Result<Self> {
        let conn = open_connection(path, true)?;
        Self::finish_open_for_model(conn, path, model, dim, None, true)
    }

    /// Like [`Database::open_for_model`], but refuses to create a missing
    /// database file (the chunk table for `model` is still ensured inside an
    /// existing database). See [`Database::open_existing`] for why.
    pub fn open_for_model_existing(path: &Path, model: &str, dim: usize) -> Result<Self> {
        let conn = open_connection(path, false)?;
        Self::finish_open_for_model(conn, path, model, dim, None, false)
    }

    /// Like [`Database::open_for_model`], but refuses to open a populated
    /// chunk table whose recorded fingerprint is absent or differs from
    /// `expected_fingerprint`: its vectors are another setup's output and
    /// must not be silently reused. An empty (or not-yet-created) table
    /// opens fine; the pass that populates it attests it on completion.
    /// Query paths that know the configured setup should prefer this over
    /// [`Database::open_for_model`]; the model/dim gate alone cannot tell a
    /// pooling, device, or model-file change apart.
    pub fn open_for_model_with_fingerprint(
        path: &Path,
        model: &str,
        dim: usize,
        expected_fingerprint: &str,
    ) -> Result<Self> {
        let conn = open_connection(path, true)?;
        Self::finish_open_for_model(conn, path, model, dim, Some(expected_fingerprint), true)
    }

    /// Like [`Database::open_for_model_with_fingerprint`], but refuses to
    /// create a missing database file.
    pub fn open_for_model_existing_with_fingerprint(
        path: &Path,
        model: &str,
        dim: usize,
        expected_fingerprint: &str,
    ) -> Result<Self> {
        let conn = open_connection(path, false)?;
        Self::finish_open_for_model(conn, path, model, dim, Some(expected_fingerprint), false)
    }

    /// Shared funnel behind the `open_for_model*` constructors.
    /// `expected_fingerprint` (when `Some`) turns on the deny-by-default
    /// stored-vector gate; `repair_fts` selects the write-path FTS posture
    /// (bounded repair with a health signal on skip) versus the read-path one
    /// (DDL only; a query must never pay for a sidecar rebuild).
    fn finish_open_for_model(
        conn: Connection,
        path: &Path,
        model: &str,
        dim: usize,
        expected_fingerprint: Option<&str>,
        repair_fts: bool,
    ) -> Result<Self> {
        let requested_table = model_table_name(model, dim);
        let chunk_table =
            existing_chunk_table_name(&conn, &requested_table)?.unwrap_or(requested_table);
        ensure_semantic_model_compatible(&conn, &chunk_table, model, dim, expected_fingerprint)?;
        ensure_chunk_table(&conn, &chunk_table, dim)?;
        let fts_in_sync = if repair_fts {
            match repair_fts_sidecar_capped(
                &conn,
                &chunk_table,
                &fts_table_name(&chunk_table),
                FTS_REPAIR_ROW_CAP,
            )? {
                FtsRepairOutcome::InSync | FtsRepairOutcome::Repaired { .. } => Some(true),
                FtsRepairOutcome::SkippedOverCap { chunk_rows } => {
                    tracing::warn!(
                        chunk_table = chunk_table.as_str(),
                        chunk_rows,
                        cap = FTS_REPAIR_ROW_CAP,
                        "FTS sidecar diverges on a table over the synchronous repair cap; \
                         BM25 search stays degraded until an explicit repair runs"
                    );
                    Some(false)
                }
            }
        } else {
            None
        };
        record_semantic_model_table(&conn, &chunk_table, model, dim, repair_fts)?;
        harden_db_path_permissions(path)?;
        let db = Database {
            conn,
            chunk_table,
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            verified_sidecars: Default::default(),
            python_memo: Default::default(),
            js_path_memo: Default::default(),
        };
        if let Some(fts_in_sync) = fts_in_sync {
            let mut verified = None;
            db.execute_batch(|db| {
                verified = Some(db.ensure_sidecars(&db.chunk_table, Some(fts_in_sync))?);
                Ok(())
            })?;
            if let Some(sync) = verified {
                db.remember_committed_sidecars(&db.chunk_table, sync);
            }
        }
        Ok(db)
    }

    pub fn open_for_model_rebuild(path: &Path, model: &str, dim: usize) -> Result<Self> {
        let conn = open_connection(path, true)?;
        let requested_table = model_table_name(model, dim);
        let chunk_table =
            existing_chunk_table_name(&conn, &requested_table)?.unwrap_or(requested_table);
        if chunk_table_exists(&conn, &chunk_table)? {
            match semantic_model_metadata(&conn, &chunk_table)? {
                Some((existing_model, existing_dim))
                    if existing_model == model && existing_dim == dim as i64 => {}
                _ => drop_chunk_table_group(&conn, &chunk_table)?,
            }
        }
        ensure_chunk_table(&conn, &chunk_table, dim)?;
        let fts_outcome = repair_fts_sidecar_capped(
            &conn,
            &chunk_table,
            &fts_table_name(&chunk_table),
            FTS_REPAIR_ROW_CAP,
        )?;
        if let FtsRepairOutcome::SkippedOverCap { chunk_rows } = fts_outcome {
            tracing::warn!(
                chunk_table = chunk_table.as_str(),
                chunk_rows,
                cap = FTS_REPAIR_ROW_CAP,
                "FTS sidecar diverges on a table over the synchronous repair cap; \
                 the rebuild repopulates both sides row by row, healing it without a rewrite"
            );
        }
        // Unconditional where the incremental open runs the pair check. Both
        // end with a sidecar holding exactly the chunk table's (id, path)
        // pairs; a full rebuild is the recovery pass, so it copies them
        // through vec0 itself rather than trust the check's reading of the
        // `_auxiliary` shadow table.
        // Read before the rebuild takes its snapshot: a commit in between
        // leaves the version older than the state, which costs a re-probe.
        let version: i64 = conn.query_row("PRAGMA data_version", [], |row| row.get(0))?;
        rebuild_path_sidecar(&conn, &chunk_table, &path_table_name(&chunk_table))?;
        record_semantic_model_table(&conn, &chunk_table, model, dim, true)?;
        // Interrupted rebuilds must not leave an old attestation over mixed vectors.
        clear_semantic_fingerprint_for(&conn, &chunk_table)?;
        harden_db_path_permissions(path)?;
        let db = Database {
            conn,
            chunk_table,
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            verified_sidecars: Default::default(),
            python_memo: Default::default(),
            js_path_memo: Default::default(),
        };
        db.mark_sidecars_verified(
            &db.chunk_table,
            !matches!(fts_outcome, FtsRepairOutcome::SkippedOverCap { .. }),
            version,
        );
        db.remember_readable_paths(&db.chunk_table, true, version);
        Ok(db)
    }

    /// Open a DB for structural queries plus best-effort chunk reads for an
    /// already-indexed model. This selects a single existing vec0 table by
    /// configured model name without constructing the embedder just to discover
    /// dimension. If no matching table exists, chunk reads degrade to empty
    /// results; if multiple tables match, the caller must resolve the ambiguity.
    /// A missing database file is an error, never created here: every caller
    /// is a read path on a project expected to already be indexed.
    ///
    /// Migration-free: runs no schema batch and no migrations, so a pure read
    /// keeps working on a database whose later schema objects are damaged or
    /// were written by a newer binary. A missing `semantic_models` registry
    /// degrades to the legacy-candidate path instead of `no such table`.
    pub fn open_for_existing_model(path: &Path, model: &str) -> Result<Self> {
        let conn = open_connection_no_migrations(path)?;
        let chunk_table = Self::existing_model_chunk_table(&conn, model)?;
        harden_db_path_permissions(path)?;
        Ok(Database {
            conn,
            chunk_table,
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            verified_sidecars: Default::default(),
            python_memo: Default::default(),
            js_path_memo: Default::default(),
        })
    }

    /// Point this handle at `model`'s existing chunk table, chosen as
    /// [`Database::open_for_existing_model`] chooses it, keeping the sidecar
    /// verdicts the handle has reached. A writer that removed files through
    /// this handle and goes on to that table's own removal skips a second
    /// pair probe; a verdict reused inside a transaction still requires that
    /// no other connection committed since it was reached.
    pub fn select_existing_model(mut self, model: &str) -> Result<Self> {
        self.chunk_table = Self::existing_model_chunk_table(&self.conn, model)?;
        Ok(self)
    }

    pub fn open_read_only_for_existing_model(path: &Path, model: &str) -> Result<Self> {
        let mut db = Self::open_read_only(path)?;
        db.chunk_table = Self::existing_model_chunk_table(&db.conn, model)?;
        Ok(db)
    }

    /// Open an existing index read-only for an exact `(model, dim)` pair.
    ///
    /// Unlike [`Database::open_read_only_for_existing_model`], this disambiguates
    /// databases that retain chunk tables for multiple dimensions of the same
    /// model. Unlike [`Database::open_for_model`], it never creates missing
    /// files/tables, runs migrations, repairs FTS, mutates permissions, or
    /// updates `semantic_models.indexed_at`.
    pub fn open_read_only_for_model(path: &Path, model: &str, dim: usize) -> Result<Self> {
        let mut db = Self::open_read_only(path)?;
        db.chunk_table = Self::existing_model_dim_chunk_table(&db.conn, model, dim)?;
        Ok(db)
    }

    fn existing_model_dim_chunk_table(
        conn: &Connection,
        model: &str,
        dim: usize,
    ) -> Result<String> {
        let requested_table = model_table_name(model, dim);
        let existing_table = existing_chunk_table_name(conn, &requested_table)?;
        if semantic_models_table_exists(conn)? {
            if let Some(table) = existing_table {
                ensure_semantic_model_compatible(conn, &table, model, dim, None)?;
                return Ok(table);
            }
            let mut stmt = conn.prepare(
                "SELECT sm.chunk_table FROM semantic_models sm
                 JOIN sqlite_master m
                   ON m.type = 'table' AND lower(m.name) = lower(sm.chunk_table)
                 WHERE sm.model = ?1 AND sm.dim = ?2
                   AND EXISTS (
                       SELECT 1 FROM sqlite_master aux
                       WHERE aux.type = 'table'
                         AND lower(aux.name) = lower(sm.chunk_table || '_info')
                   )
                 ORDER BY sm.chunk_table",
            )?;
            let matches = stmt
                .query_map(params![model, dim as i64], |row| row.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            return match matches.as_slice() {
                [] => {
                    let legacy = legacy_chunk_table_candidates_filtered(conn, model, Some(dim))?;
                    if !legacy.is_empty() {
                        anyhow::bail!(
                            "chunk table(s) match model {model:?} dim {dim} but lack exact semantic model metadata: {}; run `codesage index --full` with this CodeSage version to rebuild them",
                            legacy.join(", ")
                        );
                    }
                    Ok(String::new())
                }
                [table] => Ok(table.clone()),
                tables => anyhow::bail!(
                    "multiple chunk tables recorded for model {model:?} dim {dim}: {}",
                    tables.join(", ")
                ),
            };
        }
        if let Some(table) = existing_table {
            let rows = chunk_table_count(conn, &table)?;
            if rows > 0 {
                anyhow::bail!(
                    "chunk table {table:?} exists with {rows} chunks but has no exact semantic model metadata; run `codesage index --full` with this CodeSage version to rebuild it before using model {model:?} dim {dim}"
                );
            }
        }
        let legacy = legacy_chunk_table_candidates_filtered(conn, model, Some(dim))?;
        if !legacy.is_empty() {
            anyhow::bail!(
                "chunk table(s) match model {model:?} dim {dim} but lack exact semantic model metadata: {}; run `codesage index --full` with this CodeSage version to rebuild them",
                legacy.join(", ")
            );
        }
        Ok(String::new())
    }

    fn existing_model_chunk_table(conn: &Connection, model: &str) -> Result<String> {
        let matches = if semantic_models_table_exists(conn)? {
            let mut stmt = conn.prepare(
                "SELECT sm.chunk_table FROM semantic_models sm
                 JOIN sqlite_master m
                   ON m.type = 'table' AND lower(m.name) = lower(sm.chunk_table)
                 WHERE sm.model = ?1
                   AND EXISTS (
                       SELECT 1 FROM sqlite_master aux
                       WHERE aux.type = 'table'
                         AND lower(aux.name) = lower(sm.chunk_table || '_info')
                   )
                 ORDER BY sm.dim, sm.chunk_table",
            )?;
            stmt.query_map(params![model], |row| row.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let chunk_table = match matches.as_slice() {
            [] => {
                let legacy = legacy_chunk_table_candidates(conn, model)?;
                if !legacy.is_empty() {
                    anyhow::bail!(
                        "chunk table(s) match model {model:?} but lack exact semantic model metadata: {}; run `codesage index --full` with this CodeSage version to rebuild them",
                        legacy.join(", ")
                    );
                }
                String::new()
            }
            [table] => table.clone(),
            tables => {
                anyhow::bail!(
                    "multiple chunk tables recorded for model {model:?}: {}",
                    tables.join(", ")
                );
            }
        };
        Ok(chunk_table)
    }

    pub fn open_in_memory() -> Result<Self> {
        init_vec_extension();
        let mut conn = Connection::open_in_memory()?;
        install_work_control(&mut conn)?;
        init_db(&conn)?;
        let chunk_table = model_table_name("default", DEFAULT_EMBEDDING_DIM);
        ensure_semantic_model_compatible(
            &conn,
            &chunk_table,
            "default",
            DEFAULT_EMBEDDING_DIM,
            None,
        )?;
        ensure_chunk_table(&conn, &chunk_table, DEFAULT_EMBEDDING_DIM)?;
        record_semantic_model_table(&conn, &chunk_table, "default", DEFAULT_EMBEDDING_DIM, true)?;
        Ok(Database {
            conn,
            chunk_table,
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            verified_sidecars: Default::default(),
            python_memo: Default::default(),
            js_path_memo: Default::default(),
        })
    }

    pub fn chunk_table_name(&self) -> &str {
        &self.chunk_table
    }

    /// Embedding dimension recorded in `semantic_models` for this handle's
    /// chunk table, or `None` when the handle has no chunk table or the
    /// table predates the metadata. Lets an incremental indexer open the
    /// model's table without constructing the model to ask it.
    pub fn recorded_semantic_dim(&self) -> Result<Option<usize>> {
        if self.chunk_table.is_empty() {
            return Ok(None);
        }
        Ok(semantic_model_metadata(&self.conn, &self.chunk_table)?
            .and_then(|(_, dim)| usize::try_from(dim).ok())
            .filter(|dim| *dim > 0))
    }

    /// The semantic fingerprint recorded for this handle's chunk table:
    /// `None` when the handle has no chunk table, the table predates the
    /// column, or no completed population has recorded one yet. A reader
    /// must treat `None` as "unknown", never as "matches".
    pub fn semantic_fingerprint(&self) -> Result<Option<String>> {
        if self.chunk_table.is_empty() {
            return Ok(None);
        }
        stored_semantic_fingerprint(&self.conn, &self.chunk_table)
    }

    /// The full attestation recorded for this handle's chunk table, `None`
    /// under the same conditions as [`Database::semantic_fingerprint`].
    /// Tolerates pre-0016 schemas that carry `fingerprint` without
    /// `artifact_digest` / `artifact_stat_key` so read-only callers fall back
    /// to recomputing the artifact digest.
    pub fn semantic_attestation(&self) -> Result<Option<SemanticAttestation>> {
        if self.chunk_table.is_empty() {
            return Ok(None);
        }
        let (has_fingerprint, has_artifact_digest, has_artifact_stat_key) =
            semantic_models_columns(&self.conn)?;
        if !has_fingerprint {
            return Ok(None);
        }
        if !has_artifact_digest || !has_artifact_stat_key {
            return Ok(
                stored_semantic_fingerprint(&self.conn, &self.chunk_table)?.map(|fingerprint| {
                    SemanticAttestation {
                        fingerprint,
                        artifact_digest: None,
                        artifact_stat_key: None,
                    }
                }),
            );
        }
        Ok(self
            .conn
            .query_row(
                "SELECT fingerprint, artifact_digest, artifact_stat_key
                 FROM semantic_models WHERE chunk_table = ?1",
                params![self.chunk_table],
                |row| {
                    let fingerprint: Option<String> = row.get(0)?;
                    let artifact_digest: Option<String> = row.get(1)?;
                    let artifact_stat_key: Option<String> = row.get(2)?;
                    Ok(fingerprint.map(|fingerprint| SemanticAttestation {
                        fingerprint,
                        artifact_digest,
                        artifact_stat_key,
                    }))
                },
            )
            .optional()?
            .flatten())
    }

    /// Refuse to serve this handle's chunk table unless its recorded
    /// fingerprint equals `expected`: deny-by-default against silent
    /// stale-vector reuse after a setup change (pooling, device, model-file
    /// revision) that keeps the model name and dimension identical. An empty
    /// table passes, since there are no vectors to vouch for yet. Fails on a
    /// handle without a chunk table: there is nothing to check against.
    pub fn require_semantic_fingerprint(&self, expected: &str) -> Result<()> {
        anyhow::ensure!(
            !self.chunk_table.is_empty(),
            "cannot check a semantic fingerprint on a handle without a chunk table"
        );
        ensure_semantic_fingerprint_compatible(&self.conn, &self.chunk_table, expected)
    }

    /// Whether this handle's FTS5 sidecar mirrors its chunk table: row counts
    /// plus one rowid anti-join, never a rewrite. This is the read-path health
    /// signal for a sidecar the open deliberately did not repair. Fails on a
    /// handle without a chunk table.
    pub fn fts_health(&self) -> Result<FtsSidecarHealth> {
        anyhow::ensure!(
            !self.chunk_table.is_empty(),
            "cannot check FTS health on a handle without a chunk table"
        );
        Ok(fts_sidecar_health(
            &self.conn,
            &self.chunk_table,
            &fts_table_name(&self.chunk_table),
        )?)
    }

    /// Rebuild this handle's FTS5 sidecar from its chunk table, unconditionally
    /// and without a row cap. Explicit write-path repair for a sidecar that
    /// [`Database::fts_health`] reports as diverged on a table over
    /// [`FTS_REPAIR_ROW_CAP`]: the caller opts into the cost instead of paying
    /// it on every open. Fails on a handle without a chunk table.
    pub fn repair_fts_sidecar(&self) -> Result<()> {
        anyhow::ensure!(
            !self.chunk_table.is_empty(),
            "cannot repair the FTS sidecar on a handle without a chunk table"
        );
        let fts = fts_table_name(&self.chunk_table);
        if fts_sidecar_health(&self.conn, &self.chunk_table, &fts)? == FtsSidecarHealth::InSync {
            return Ok(());
        }
        if !self.conn.is_autocommit() {
            self.verified_sidecars.borrow_mut().uncommitted_rebuild = true;
        }
        Ok(crate::schema::repair_fts_sidecar(
            &self.conn,
            &self.chunk_table,
            &fts,
        )?)
    }

    /// Record the fingerprint whose vectors this handle's chunk table now
    /// holds in full, without a model-file digest or stat key: the next
    /// process reads the model files once to compare. Called at the end of
    /// a completed population, never at its start, so an interrupted rebuild
    /// leaves the previous value (or none) and the next incremental pass
    /// refuses reuse.
    pub fn record_semantic_fingerprint(&self, fingerprint: &str) -> Result<()> {
        self.record_semantic_attestation(&SemanticAttestation {
            fingerprint: fingerprint.to_string(),
            artifact_digest: None,
            artifact_stat_key: None,
        })
    }

    /// [`Database::record_semantic_fingerprint`] with the model-file digest
    /// and stat key beside it.
    pub fn record_semantic_attestation(&self, attestation: &SemanticAttestation) -> Result<()> {
        anyhow::ensure!(
            !self.chunk_table.is_empty(),
            "cannot record a semantic fingerprint on a handle without a chunk table"
        );
        let updated = self.conn.execute(
            "UPDATE semantic_models
             SET fingerprint = ?2, artifact_digest = ?3, artifact_stat_key = ?4
             WHERE chunk_table = ?1",
            params![
                self.chunk_table,
                attestation.fingerprint,
                attestation.artifact_digest,
                attestation.artifact_stat_key
            ],
        )?;
        anyhow::ensure!(
            updated == 1,
            "no semantic_models row for chunk table {:?}",
            self.chunk_table
        );
        Ok(())
    }

    /// Forget the recorded fingerprint: the table's vectors are of unknown
    /// provenance until a completed population records one again. Called at
    /// the start of a full rebuild, so an interrupted rebuild leaves `None`,
    /// never the previous run's attestation over rows it did not write. A
    /// rebuild that completes with unreadable files does attest: those files'
    /// rows are purged first, so the record covers every row that remains.
    pub fn clear_semantic_fingerprint(&self) -> Result<()> {
        anyhow::ensure!(
            !self.chunk_table.is_empty(),
            "cannot clear a semantic fingerprint on a handle without a chunk table"
        );
        clear_semantic_fingerprint_for(&self.conn, &self.chunk_table)
    }

    /// Run arbitrary SQL on the underlying connection. Exists only so tests in
    /// dependent crates can inject schema faults (rename a table, drop an
    /// index) that the public API cannot express; not a supported surface.
    #[doc(hidden)]
    pub fn execute_raw_for_tests(&self, sql: &str) -> Result<()> {
        self.conn.execute_batch(sql)?;
        Ok(())
    }

    pub fn execute_batch(&self, f: impl FnOnce(&Self) -> Result<()>) -> Result<()> {
        self.conn.execute_batch("BEGIN")?;
        match f(self) {
            Ok(()) => match self.conn.execute_batch("COMMIT") {
                Ok(()) => {
                    // A committed sidecar rebuild can no longer be rolled back.
                    self.verified_sidecars.borrow_mut().uncommitted_rebuild = false;
                    Ok(())
                }
                // A failed COMMIT can leave the transaction open and block later batches.
                Err(commit_err) => {
                    let _ = self.conn.execute_batch("ROLLBACK");
                    Err(commit_err.into())
                }
            },
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK");
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn cached_statements_are_not_recompiled_on_reuse() {
        let db = Database::open_in_memory().unwrap();
        let sql = "SELECT f.path, r.line FROM refs r JOIN files f ON r.from_file_id = f.id \
                   WHERE r.to_name_tail = ?1 OR r.to_name = ?1";
        for name in ["alpha", "beta", "gamma", "delta"] {
            let mut stmt = db.conn.prepare_cached(sql).unwrap();
            let rows = stmt.query_map([name], |_| Ok(())).unwrap().count();
            assert_eq!(rows, 0);
        }
        let stmt = db.conn.prepare_cached(sql).unwrap();
        assert_eq!(stmt.get_status(rusqlite::StatementStatus::RePrepare), 0);
    }

    use super::*;
    use codesage_protocol::{
        FeatureConfidence, FeatureKind, FeatureRecord, FileInfo, Language, Reference, Symbol,
        TrustBoundary,
    };

    #[test]
    fn nested_work_deadline_interrupts_sql_without_poisoning_parent_connection() {
        use codesage_protocol::work::{StopReason, WorkControl};
        for open_under_parent in [false, true] {
            let parent = WorkControl::new(None);
            let captured_scope = open_under_parent.then(|| parent.enter());
            let db = Database::open_in_memory().unwrap();
            let _parent_scope = (!open_under_parent).then(|| parent.enter());
            let nested = WorkControl::new(Some(
                std::time::Instant::now() + std::time::Duration::from_millis(5),
            ));
            {
                let _nested_scope = nested.enter();
                let result = db.conn.query_row(
                "WITH RECURSIVE many(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM many WHERE n<100000000) SELECT SUM(n) FROM many",
                [], |row| row.get::<_, i64>(0),
            );
                assert_eq!(
                    result.unwrap_err().sqlite_error_code(),
                    Some(rusqlite::ErrorCode::OperationInterrupted)
                );
                assert_eq!(nested.reason(), Some(StopReason::DeadlineExceeded));
            }
            assert_eq!(parent.reason(), None);
            assert_eq!(
                db.conn
                    .query_row("SELECT 7", [], |row| row.get::<_, i32>(0))
                    .unwrap(),
                7
            );
            parent.cancel(StopReason::ClientCancelled);
            assert!(parent.check().is_err());
            let interrupted = db.conn.query_row("WITH RECURSIVE many(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM many WHERE n<100000000) SELECT SUM(n) FROM many", [], |row| row.get::<_, i64>(0));
            assert_eq!(
                interrupted.unwrap_err().sqlite_error_code(),
                Some(rusqlite::ErrorCode::OperationInterrupted)
            );
            drop(captured_scope);
        }
    }

    #[test]
    fn is_unique_violation_matches_only_unique_failures_through_the_chain() {
        let db = Database::open_in_memory().unwrap();
        db.conn
            .execute(
                "INSERT INTO files (path, language, content_hash) VALUES ('dup.c', 'c', 'x')",
                [],
            )
            .unwrap();
        let duplicate: anyhow::Error = db
            .conn
            .execute(
                "INSERT INTO files (path, language, content_hash) VALUES ('dup.c', 'c', 'y')",
                [],
            )
            .map(|_| ())
            .unwrap_err()
            .into();
        let wrapped = anyhow::Error::from(
            db.conn
                .execute(
                    "INSERT INTO files (path, language, content_hash) VALUES ('dup.c', 'c', 'z')",
                    [],
                )
                .map(|_| ())
                .unwrap_err(),
        )
        .context("writing dup.c")
        .context("batch 3");
        let missing_table: anyhow::Error = db
            .conn
            .execute("INSERT INTO no_such_table (x) VALUES (1)", [])
            .map(|_| ())
            .unwrap_err()
            .into();
        // `symbol_fingerprints.fp` carries `CHECK (length(fp) = 512)`; a
        // 511-byte blob fails with SQLITE_CONSTRAINT_CHECK, same primary code
        // as UNIQUE but a systemic fault, not a per-file collision.
        let check_failed: anyhow::Error = db
            .conn
            .execute(
                "INSERT INTO symbol_fingerprints
                     (file_id, name, kind, line_start, line_end, leaf_count, fp)
                 VALUES (1, 'f', 'function', 1, 1, 1, ?1)",
                params![vec![0u8; 511]],
            )
            .map(|_| ())
            .unwrap_err()
            .into();
        let check_code = check_failed
            .downcast_ref::<rusqlite::Error>()
            .and_then(rusqlite::Error::sqlite_extended_error_code);
        assert_eq!(
            check_code,
            Some(rusqlite::ffi::SQLITE_CONSTRAINT_CHECK),
            "{check_failed:#}"
        );

        db.conn
            .execute_batch(
                "CREATE TABLE collision_test (name TEXT PRIMARY KEY);
                 INSERT INTO collision_test VALUES ('file');",
            )
            .unwrap();
        let primary_key = db
            .conn
            .execute("INSERT INTO collision_test VALUES ('file')", [])
            .unwrap_err();
        assert_eq!(
            primary_key.sqlite_extended_error_code(),
            Some(rusqlite::ffi::SQLITE_CONSTRAINT_PRIMARYKEY)
        );
        let primary_key = anyhow::Error::from(primary_key).context("writing the existing file");

        assert!(is_unique_violation(&primary_key));
        assert!(is_unique_violation(&duplicate));
        assert!(is_unique_violation(&wrapped));
        assert!(!is_unique_violation(&missing_table));
        assert!(!is_unique_violation(&check_failed));
        assert!(!is_unique_violation(&anyhow::anyhow!("disk full")));
    }

    #[test]
    fn semantic_fingerprint_is_unknown_until_recorded_and_survives_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let db = Database::open_for_model(&path, "fp/model", DEFAULT_EMBEDDING_DIM).unwrap();
        assert_eq!(db.semantic_fingerprint().unwrap(), None);
        db.record_semantic_fingerprint("v1;model=fp/model;dim=384")
            .unwrap();
        assert_eq!(
            db.semantic_fingerprint().unwrap().as_deref(),
            Some("v1;model=fp/model;dim=384")
        );
        drop(db);

        // Reopening re-records model/dim through the upsert; the fingerprint
        // is a separate column and must not be clobbered by that.
        let db = Database::open_for_model(&path, "fp/model", DEFAULT_EMBEDDING_DIM).unwrap();
        assert_eq!(
            db.semantic_fingerprint().unwrap().as_deref(),
            Some("v1;model=fp/model;dim=384")
        );
        let structural = Database::open(&path).unwrap();
        assert_eq!(structural.semantic_fingerprint().unwrap(), None);
        assert!(structural.record_semantic_fingerprint("x").is_err());
    }

    #[test]
    fn semantic_read_opens_preserve_registration_and_observer_generation() {
        const MODEL: &str = "fp/read-open";
        const DIM: usize = 2;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let db = Database::open_for_model(&path, MODEL, DIM).unwrap();
        let attestation = SemanticAttestation {
            fingerprint: "read-open-fingerprint".to_string(),
            artifact_digest: Some("read-open-digest".to_string()),
            artifact_stat_key: Some("read-open-stat-key".to_string()),
        };
        db.insert_chunks(
            "src/lib.rs",
            "rust",
            &[("fn read_open() {}", 1, 1, &[0.1, 0.2])],
        )
        .unwrap();
        db.record_semantic_attestation(&attestation).unwrap();
        db.conn
            .execute("UPDATE semantic_models SET indexed_at = 1", [])
            .unwrap();
        let observer = Connection::open(&path).unwrap();
        let generation: i64 = observer
            .query_row("PRAGMA data_version", [], |row| row.get(0))
            .unwrap();
        for fingerprint_gate in [false, true, false, true] {
            let reopened = if fingerprint_gate {
                Database::open_for_model_existing_with_fingerprint(
                    &path,
                    MODEL,
                    DIM,
                    &attestation.fingerprint,
                )
            } else {
                Database::open_for_model_existing(&path, MODEL, DIM)
            }
            .unwrap();
            let observed: i64 = observer
                .query_row("PRAGMA data_version", [], |row| row.get(0))
                .unwrap();
            assert_eq!(
                observed, generation,
                "semantic read open committed an index mutation"
            );
            let indexed_at: i64 = reopened
                .conn
                .query_row(
                    "SELECT indexed_at FROM semantic_models WHERE chunk_table = ?1",
                    params![reopened.chunk_table],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(indexed_at, 1);
            assert_eq!(
                reopened.semantic_attestation().unwrap(),
                Some(attestation.clone())
            );
            let chunks = reopened.chunks_for_file("src/lib.rs").unwrap();
            assert_eq!(chunks.len(), 1);
            assert_eq!(chunks[0].content, "fn read_open() {}");
        }
    }

    #[test]
    fn semantic_write_and_rebuild_opens_refresh_registration() {
        const MODEL: &str = "fp/write-open";
        const DIM: usize = 2;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let db = Database::open_for_model(&path, MODEL, DIM).unwrap();
        db.insert_chunks(
            "src/lib.rs",
            "rust",
            &[("fn write_open() {}", 1, 1, &[0.1, 0.2])],
        )
        .unwrap();
        for mode in 0..3 {
            db.record_semantic_fingerprint("write-open-fingerprint")
                .unwrap();
            db.conn
                .execute("UPDATE semantic_models SET indexed_at = 1", [])
                .unwrap();
            let reopened = match mode {
                0 => Database::open_for_model(&path, MODEL, DIM),
                1 => Database::open_for_model_with_fingerprint(
                    &path,
                    MODEL,
                    DIM,
                    "write-open-fingerprint",
                ),
                _ => Database::open_for_model_rebuild(&path, MODEL, DIM),
            }
            .unwrap();
            let indexed_at: i64 = reopened
                .conn
                .query_row(
                    "SELECT indexed_at FROM semantic_models WHERE chunk_table = ?1",
                    params![reopened.chunk_table],
                    |row| row.get(0),
                )
                .unwrap();
            assert!(indexed_at > 1, "write open must retain timestamp refresh");
            assert_eq!(reopened.chunk_count().unwrap(), 1);
            assert_eq!(
                reopened.semantic_fingerprint().unwrap().as_deref(),
                if mode == 2 {
                    None
                } else {
                    Some("write-open-fingerprint")
                }
            );
        }
    }

    #[test]
    fn semantic_attestation_round_trips_and_clears_as_one_row() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let db = Database::open_for_model(&path, "fp/model", DEFAULT_EMBEDDING_DIM).unwrap();
        assert_eq!(db.semantic_attestation().unwrap(), None);

        let full = SemanticAttestation {
            fingerprint: "v3;model=fp/model;dim=384".to_string(),
            artifact_digest: Some("abc".to_string()),
            artifact_stat_key: Some("onnx=/m.onnx:10:1.000000000".to_string()),
        };
        db.record_semantic_attestation(&full).unwrap();
        assert_eq!(db.semantic_attestation().unwrap(), Some(full.clone()));
        assert_eq!(
            db.semantic_fingerprint().unwrap().as_deref(),
            Some(full.fingerprint.as_str())
        );

        // A text-only record replaces the extras: a stale stat key must
        // never vouch for a digest recorded under another fingerprint.
        db.record_semantic_fingerprint("v3;model=fp/model;dim=384;x")
            .unwrap();
        assert_eq!(
            db.semantic_attestation().unwrap(),
            Some(SemanticAttestation {
                fingerprint: "v3;model=fp/model;dim=384;x".to_string(),
                artifact_digest: None,
                artifact_stat_key: None,
            })
        );

        db.record_semantic_attestation(&full).unwrap();
        db.clear_semantic_fingerprint().unwrap();
        assert_eq!(db.semantic_attestation().unwrap(), None);
        let raw: (Option<String>, Option<String>) = db
            .conn
            .query_row(
                "SELECT artifact_digest, artifact_stat_key FROM semantic_models WHERE chunk_table = ?1",
                params![db.chunk_table],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(raw, (None, None), "clearing must drop the extras too");
    }

    #[test]
    fn rebuild_open_and_clear_forget_the_fingerprint() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let db = Database::open_for_model(&path, "fp/model", DEFAULT_EMBEDDING_DIM).unwrap();
        db.record_semantic_fingerprint("v2;model=fp/model;dim=384")
            .unwrap();
        db.clear_semantic_fingerprint().unwrap();
        assert_eq!(db.semantic_fingerprint().unwrap(), None);
        db.record_semantic_fingerprint("v2;model=fp/model;dim=384")
            .unwrap();
        drop(db);

        // A compatible rebuild open keeps the table and its rows but never
        // the attestation: the rebuild has not rewritten anything yet.
        let db =
            Database::open_for_model_rebuild(&path, "fp/model", DEFAULT_EMBEDDING_DIM).unwrap();
        assert_eq!(
            db.semantic_fingerprint().unwrap(),
            None,
            "a rebuild open must start from an unattested table"
        );
        let structural = Database::open(&path).unwrap();
        assert!(structural.clear_semantic_fingerprint().is_err());
    }

    #[test]
    fn legacy_semantic_models_table_gains_the_fingerprint_column() {
        // A database written before migration 0015: the table lacks the
        // column and every earlier migration is already recorded.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        {
            init_vec_extension();
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE semantic_models (
                     chunk_table TEXT PRIMARY KEY,
                     model TEXT NOT NULL,
                     dim INTEGER NOT NULL,
                     indexed_at INTEGER NOT NULL DEFAULT (unixepoch())
                 );
                 INSERT INTO semantic_models (chunk_table, model, dim)
                 VALUES ('chunks_legacy_384', 'legacy', 384);",
            )
            .unwrap();
        }
        let db = Database::open(&path).unwrap();
        let has_column: i64 = db
            .conn
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('semantic_models') WHERE name = 'fingerprint'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(has_column, 1, "migration must add the column");
        let extra_columns: i64 = db
            .conn
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('semantic_models')
                 WHERE name IN ('artifact_digest', 'artifact_stat_key')",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(extra_columns, 2, "migration 0016 must add both columns");
        let stored: Option<String> = db
            .conn
            .query_row(
                "SELECT fingerprint FROM semantic_models WHERE chunk_table = 'chunks_legacy_384'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            stored, None,
            "a legacy row reads as unknown, never as a match"
        );
    }

    #[test]
    #[ignore = "timing probe, run explicitly"]
    fn bench_open_read_only_vs_open() {
        let path = std::path::Path::new("../../.codesage/index.db");
        if !path.exists() {
            eprintln!("skip: no index at {}", path.display());
            return;
        }
        // First open in the process pays init_vec_extension's one-time
        // registration, which a hook (fresh process per fire) pays EVERY fire.
        let t = std::time::Instant::now();
        drop(Database::open_read_only(path).unwrap());
        eprintln!(
            "cold-first open_read_only: {:.2}ms",
            t.elapsed().as_secs_f64() * 1000.0
        );

        for (label, n) in [("warm", 20)] {
            let mut rw = Vec::new();
            let mut ro = Vec::new();
            for _ in 0..n {
                let t = std::time::Instant::now();
                drop(Database::open(path).unwrap());
                rw.push(t.elapsed().as_secs_f64() * 1000.0);
                let t = std::time::Instant::now();
                drop(Database::open_read_only(path).unwrap());
                ro.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            rw.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ro.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!(
                "{label}: open p50={:.2}ms p95={:.2}ms | open_read_only p50={:.2}ms p95={:.2}ms",
                rw[n / 2],
                rw[(n * 95) / 100],
                ro[n / 2],
                ro[(n * 95) / 100]
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn open_read_only_reads_without_touching_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let cs = dir.path().join(".codesage");
        std::fs::create_dir_all(&cs).unwrap();
        let db_path = cs.join("index.db");

        {
            let db = Database::open(&db_path).unwrap();
            db.upsert_file(&make_file("app/Svc.php")).unwrap();
        }
        // Rollback-journal reads need no WAL sidecars on a read-only checkout.
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch("PRAGMA journal_mode=DELETE;").unwrap();
        }

        std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o400)).unwrap();
        std::fs::set_permissions(&cs, std::fs::Permissions::from_mode(0o500)).unwrap();

        let db = Database::open_read_only(&db_path).unwrap();
        assert!(db.file_id_for_path("app/Svc.php").unwrap().is_some());

        let db_mode = std::fs::metadata(&db_path).unwrap().permissions().mode() & 0o777;
        let dir_mode = std::fs::metadata(&cs).unwrap().permissions().mode() & 0o777;
        assert_eq!(db_mode, 0o400, "read-only open must not chmod the database");
        assert_eq!(dir_mode, 0o500, "read-only open must not chmod .codesage");

        // Restore so tempdir cleanup can remove the tree.
        std::fs::set_permissions(&cs, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    #[test]
    fn open_read_only_preserves_sidecar_errors_even_for_a_checkpointed_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        {
            let db = Database::open(&path).unwrap();
            db.upsert_file(&make_file("checkpointed.rs")).unwrap();
            db.conn
                .execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")
                .unwrap();
        }
        // No writer remains and all content is checkpointed. That fact is not
        // an authorization for this API to bypass SQLite's sidecar failure.
        std::fs::create_dir(dir.path().join("index.db-wal")).unwrap();
        let raw =
            Connection::open_with_flags(&path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
        let original = raw
            .query_row("SELECT count(*) FROM sqlite_master", [], |row| {
                row.get::<_, i64>(0)
            })
            .unwrap_err();
        let error = Database::open_read_only(&path)
            .err()
            .expect("sidecar failure must propagate");
        let actual = error.downcast_ref::<rusqlite::Error>().unwrap();
        assert_eq!(actual.sqlite_error_code(), original.sqlite_error_code());
    }

    #[test]
    #[cfg(unix)]
    fn open_read_only_does_not_infer_snapshot_authorization_from_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        drop(Database::open(&path).unwrap());
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
        let probe_path = dir.path().join("permission-probe");
        if std::fs::File::create(&probe_path).is_ok() {
            std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
            eprintln!("permission regression requires a user without permission bypass");
            return;
        }
        let raw =
            Connection::open_with_flags(&path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
        let original = raw
            .query_row("SELECT count(*) FROM sqlite_master", [], |row| {
                row.get::<_, i64>(0)
            })
            .unwrap_err();
        let result = Database::open_read_only(&path);
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let error = result
            .err()
            .expect("reader permissions cannot authorize immutable access");
        assert_eq!(
            error
                .downcast_ref::<rusqlite::Error>()
                .unwrap()
                .sqlite_error_code(),
            original.sqlite_error_code(),
        );
    }

    #[test]
    fn open_read_only_observes_later_wal_commits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let writer = Database::open(&path).unwrap();
        writer.upsert_file(&make_file("before.rs")).unwrap();
        let reader = Database::open_read_only(&path).unwrap();
        assert!(reader.file_id_for_path("before.rs").unwrap().is_some());
        assert!(reader.file_id_for_path("after.rs").unwrap().is_none());
        writer.upsert_file(&make_file("after.rs")).unwrap();
        assert!(reader.file_id_for_path("after.rs").unwrap().is_some());
        assert!(reader.upsert_file(&make_file("forbidden.rs")).is_err());
        assert!(writer.file_id_for_path("forbidden.rs").unwrap().is_none());
    }

    #[test]
    #[cfg(unix)]
    fn open_read_only_addresses_the_exact_path_including_percent_query_and_fragment_bytes() {
        use std::os::unix::ffi::OsStringExt;

        let dir = tempfile::tempdir().unwrap();
        let names = [
            std::ffi::OsString::from("index%252Edb?mode=memory#fragment"),
            std::ffi::OsString::from_vec(b"index-\xff.db".to_vec()),
        ];
        for name in names {
            let path = dir.path().join(name);
            {
                let writer = Database::open(&path).unwrap();
                writer.upsert_file(&make_file("exact-path.rs")).unwrap();
                writer
                    .conn
                    .execute_batch("PRAGMA journal_mode=DELETE")
                    .unwrap();
            }
            let reader = Database::open_read_only(&path).unwrap();
            assert!(reader.file_id_for_path("exact-path.rs").unwrap().is_some());
        }
    }

    #[test]
    #[cfg(unix)]
    fn plain_open_does_widen_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let cs = dir.path().join(".codesage");
        std::fs::create_dir_all(&cs).unwrap();
        let db_path = cs.join("index.db");
        drop(Database::open(&db_path).unwrap());

        std::fs::set_permissions(&db_path, std::fs::Permissions::from_mode(0o400)).unwrap();
        drop(Database::open(&db_path).unwrap());

        let mode = std::fs::metadata(&db_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "plain open re-hardens to 0600");
    }

    fn make_file(path: &str) -> FileInfo {
        FileInfo {
            path: path.to_string(),
            language: Language::Php,
            content_hash: "abc123".to_string(),
            is_test: false,
        }
    }

    fn make_symbol(name: &str, kind: SymbolKind) -> Symbol {
        Symbol {
            name: name.to_string(),
            qualified_name: name.to_string(),
            kind,
            file_path: "test.php".to_string(),
            line_start: 1,
            line_end: 5,
            col_start: 0,
            col_end: 0,
            rationale: vec![],
            visibility: None,
            is_test: false,
            signature: None,
            overloaded: false,
            same_line_overload: false,
        }
    }

    fn make_qualified_symbol(name: &str, qualified_name: &str, kind: SymbolKind) -> Symbol {
        Symbol {
            name: name.to_string(),
            qualified_name: qualified_name.to_string(),
            kind,
            file_path: "test.php".to_string(),
            line_start: 1,
            line_end: 5,
            col_start: 0,
            col_end: 0,
            rationale: vec![],
            visibility: None,
            is_test: false,
            signature: None,
            overloaded: false,
            same_line_overload: false,
        }
    }

    fn make_reference(to_name: &str, kind: ReferenceKind) -> Reference {
        Reference {
            macro_mask: 0,
            from_file: "test.php".to_string(),
            from_symbol: None,
            to_name: to_name.to_string(),
            kind,
            line: 1,
            col: 0,
            lazy: false,
            type_checking: false,
            to: None,
            from_line: None,
            is_test: false,
        }
    }

    #[test]
    fn insert_and_query_symbols() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db.upsert_file(&make_file("test.php")).unwrap();
        let symbols = vec![
            make_symbol("Foo", SymbolKind::Class),
            make_symbol("bar", SymbolKind::Function),
        ];
        db.insert_symbols(file_id, &symbols).unwrap();
        let found = db.find_symbols("Foo", None).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "Foo");
    }

    #[test]
    fn qualified_symbol_lookup_treats_scope_resolution_as_qualified() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db.upsert_file(&make_file("db.rs")).unwrap();
        db.insert_symbols(
            file_id,
            &[make_qualified_symbol(
                "open",
                "Database::open",
                SymbolKind::Method,
            )],
        )
        .unwrap();

        let found = db.find_symbols("Database::open", None).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].qualified_name, "Database::open");
        assert!(db.symbol_exists("Database::open").unwrap());
    }

    #[test]
    fn insert_and_query_references() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db.upsert_file(&make_file("test.php")).unwrap();
        let refs = vec![make_reference("SomeClass", ReferenceKind::Import)];
        db.insert_references(file_id, &refs).unwrap();
        let found = db.find_references("SomeClass", None).unwrap();
        assert_eq!(found.len(), 1);
    }

    #[test]
    fn list_file_dependencies_resolves_reverse_imports_by_symbol_file() {
        let db = Database::open_in_memory().unwrap();
        let protocol_id = db
            .upsert_file(&make_file("crates/protocol/src/lib.rs"))
            .unwrap();
        db.insert_symbols(
            protocol_id,
            &[make_qualified_symbol(
                "DEFAULT_EMBEDDING_DIM",
                "codesage_protocol::DEFAULT_EMBEDDING_DIM",
                SymbolKind::Constant,
            )],
        )
        .unwrap();
        let storage_id = db
            .upsert_file(&make_file("crates/storage/src/db/mod.rs"))
            .unwrap();
        db.insert_references(
            storage_id,
            &[Reference {
                from_file: "crates/storage/src/db/mod.rs".to_string(),
                to_name: "codesage_protocol::DEFAULT_EMBEDDING_DIM".to_string(),
                kind: ReferenceKind::Import,
                ..make_reference("unused", ReferenceKind::Import)
            }],
        )
        .unwrap();

        let deps = db
            .list_file_dependencies("crates/protocol/src/lib.rs")
            .unwrap();

        assert_eq!(
            deps.imported_by,
            vec!["crates/storage/src/db/mod.rs".to_string()]
        );
        assert!(deps.found);
        assert!(deps.note.is_none());
    }

    #[test]
    fn import_include_refs_all_returns_only_import_kinds() {
        let db = Database::open_in_memory().unwrap();
        let a = db.upsert_file(&make_file("a.js")).unwrap();
        db.insert_references(
            a,
            &[
                Reference {
                    from_file: "a.js".to_string(),
                    to_name: "./b.js".to_string(),
                    kind: ReferenceKind::Import,
                    ..make_reference("unused", ReferenceKind::Import)
                },
                Reference {
                    from_file: "a.js".to_string(),
                    to_name: "helper".to_string(),
                    kind: ReferenceKind::Call,
                    ..make_reference("unused", ReferenceKind::Call)
                },
            ],
        )
        .unwrap();
        let c = db.upsert_file(&make_file("main.c")).unwrap();
        db.insert_references(
            c,
            &[Reference {
                from_file: "main.c".to_string(),
                to_name: "util.h".to_string(),
                kind: ReferenceKind::Include,
                ..make_reference("unused", ReferenceKind::Include)
            }],
        )
        .unwrap();

        let mut rows = db.import_include_refs_all().unwrap();
        rows.sort();

        assert_eq!(
            rows,
            vec![
                ("a.js".to_string(), "./b.js".to_string()),
                ("main.c".to_string(), "util.h".to_string()),
            ]
        );
    }

    /// Each match rule of the `imported_by` symbol arm, and each language,
    /// ref-kind, and self-path exclusion, with an importer it admits or
    /// rejects. The expected list was recorded from the single-join query
    /// this arm replaced.
    #[test]
    fn list_file_dependencies_imported_by_applies_each_symbol_match_rule() {
        use ReferenceKind::{Call, Import, ImportBinding, Include};
        let db = Database::open_in_memory().unwrap();
        let file = |path: &str| {
            let language = match path.rsplit('.').next() {
                Some("rs") => Language::Rust,
                Some("c") => Language::C,
                Some("go") => Language::Go,
                Some("js") => Language::JavaScript,
                Some("ts") => Language::TypeScript,
                Some("py") => Language::Python,
                _ => Language::Php,
            };
            db.upsert_file(&FileInfo {
                language,
                ..make_file(path)
            })
            .unwrap()
        };
        let symbol =
            |name: &str, qualified: &str, kind| make_qualified_symbol(name, qualified, kind);
        let target = file("lib/Target.php");
        db.insert_symbols(
            target,
            &[
                symbol("Widget", "Widget", SymbolKind::Class),
                symbol("Svc", "App\\Svc", SymbolKind::Class),
                symbol("helper", "helper", SymbolKind::Function),
                symbol("UniqueThing", "lib::UniqueThing", SymbolKind::Constant),
                symbol("SharedName", "lib::SharedName", SymbolKind::Constant),
            ],
        )
        .unwrap();
        let other = file("other/shared.rs");
        let shared = symbol("SharedName", "other::SharedName", SymbolKind::Constant);
        db.insert_symbols(other, &[shared]).unwrap();
        let importers = [
            // Qualified-name match.
            ("in/qualified.rs", "App\\Svc", Import),
            // PHP leading-backslash match on a global class, case-insensitive.
            ("in/global.php", "\\WIDGET", Import),
            ("in/global.php", "Widget", Import),
            // The backslash rule is PHP-only, class-like-only, and global-only.
            ("in/global.rs", "\\WIDGET", Import),
            ("in/function.php", "\\helper", Import),
            ("in/namespaced.php", "\\App\\Svc", Import),
            // Short-name match, only while no other file defines the name.
            ("in/short.c", "UniqueThing", Include),
            ("in/shared.rs", "SharedName", Import),
            // Languages and ref kinds the arm excludes, and the target itself.
            ("in/go.go", "App\\Svc", Import),
            ("in/app.js", "App\\Svc", Import),
            ("in/app.ts", "App\\Svc", Import),
            ("in/app.py", "App\\Svc", Import),
            ("in/binding.py", "App\\Svc", ImportBinding),
            ("in/call.rs", "App\\Svc", Call),
            ("lib/Target.php", "App\\Svc", Import),
        ];
        for (line, (path, to_name, kind)) in importers.into_iter().enumerate() {
            let id = if path == "lib/Target.php" {
                target
            } else {
                file(path)
            };
            let reference = Reference {
                from_file: path.to_string(),
                line: line as u32 + 1,
                ..make_reference(to_name, kind)
            };
            db.insert_references(id, &[reference]).unwrap();
        }

        let deps = db.list_file_dependencies("lib/Target.php").unwrap();

        assert_eq!(
            deps.imported_by,
            vec!["in/global.php", "in/qualified.rs", "in/short.c"]
        );
    }

    #[test]
    fn list_file_dependencies_reports_unknown_path() {
        let db = Database::open_in_memory().unwrap();

        let deps = db.list_file_dependencies("src/missing.rs").unwrap();

        assert!(!deps.found);
        assert!(deps.imports.is_empty());
        assert!(deps.imported_by.is_empty());
        assert!(
            deps.note
                .as_deref()
                .is_some_and(|note| note.contains("not indexed")),
            "missing path should carry a diagnostic note, got {deps:?}"
        );
    }

    #[test]
    fn list_file_dependencies_resolves_unique_short_imports_by_symbol_file() {
        let db = Database::open_in_memory().unwrap();
        let target_id = db.upsert_file(&make_file("src/target.rs")).unwrap();
        db.insert_symbols(
            target_id,
            &[make_qualified_symbol(
                "UniqueConfig",
                "crate_a::UniqueConfig",
                SymbolKind::Class,
            )],
        )
        .unwrap();
        let importer_id = db.upsert_file(&make_file("src/importer.rs")).unwrap();
        db.insert_references(
            importer_id,
            &[Reference {
                from_file: "src/importer.rs".to_string(),
                to_name: "UniqueConfig".to_string(),
                kind: ReferenceKind::Import,
                ..make_reference("unused", ReferenceKind::Import)
            }],
        )
        .unwrap();

        let deps = db.list_file_dependencies("src/target.rs").unwrap();

        assert_eq!(deps.imported_by, vec!["src/importer.rs".to_string()]);
    }

    #[test]
    fn enumerate_file_import_edges_ignores_ambiguous_short_imports() {
        let db = Database::open_in_memory().unwrap();
        let target_id = db.upsert_file(&make_file("src/target.rs")).unwrap();
        db.insert_symbols(
            target_id,
            &[make_qualified_symbol(
                "Config",
                "crate_a::Config",
                SymbolKind::Class,
            )],
        )
        .unwrap();
        let other_id = db.upsert_file(&make_file("src/other.rs")).unwrap();
        db.insert_symbols(
            other_id,
            &[make_qualified_symbol(
                "Config",
                "crate_b::Config",
                SymbolKind::Class,
            )],
        )
        .unwrap();
        let importer_id = db.upsert_file(&make_file("src/importer.rs")).unwrap();
        db.insert_references(
            importer_id,
            &[Reference {
                from_file: "src/importer.rs".to_string(),
                to_name: "Config".to_string(),
                kind: ReferenceKind::Import,
                ..make_reference("unused", ReferenceKind::Import)
            }],
        )
        .unwrap();

        let edges = db.enumerate_file_import_edges().unwrap();

        assert!(
            edges.is_empty(),
            "ambiguous bare import should not produce file edges: {edges:?}"
        );
    }

    #[test]
    fn lazy_only_import_pairs_leave_the_cycle_graph_but_one_eager_directive_restores_them() {
        let db = Database::open_in_memory().unwrap();
        let a_id = db.upsert_file(&make_file("a.py")).unwrap();
        db.insert_symbols(
            a_id,
            &[make_qualified_symbol("run", "run", SymbolKind::Function)],
        )
        .unwrap();
        let b_id = db.upsert_file(&make_file("b.py")).unwrap();
        db.insert_symbols(
            b_id,
            &[make_qualified_symbol(
                "other",
                "other",
                SymbolKind::Function,
            )],
        )
        .unwrap();
        let import = |from: &str, to: &str, lazy: bool| Reference {
            from_file: from.to_string(),
            to_name: to.to_string(),
            kind: ReferenceKind::Import,
            lazy,
            ..make_reference("unused", ReferenceKind::Import)
        };
        db.insert_references(a_id, &[import("a.py", "other", true)])
            .unwrap();
        db.insert_references(b_id, &[import("b.py", "run", false)])
            .unwrap();

        assert_eq!(
            db.enumerate_file_import_edges().unwrap(),
            vec![("b.py".to_string(), "a.py".to_string())]
        );
        assert_eq!(
            db.lazy_import_pairs().unwrap(),
            vec![("a.py".to_string(), "b.py".to_string())]
        );
        let token_before = db.import_cycle_validity_token().unwrap();

        let mut rows = db.find_references("other", None).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows.remove(0).lazy);

        db.insert_references(
            a_id,
            &[Reference {
                line: 7,
                ..import("a.py", "other", false)
            }],
        )
        .unwrap();
        let mut edges = db.enumerate_file_import_edges().unwrap();
        edges.sort();
        assert_eq!(
            edges,
            vec![
                ("a.py".to_string(), "b.py".to_string()),
                ("b.py".to_string(), "a.py".to_string()),
            ]
        );
        assert!(db.lazy_import_pairs().unwrap().is_empty());
        assert_ne!(db.import_cycle_validity_token().unwrap(), token_before);
    }

    #[test]
    fn upsert_file_clears_stale_trust_boundaries() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db.upsert_file(&make_file("src/a.rs")).unwrap();
        db.replace_file_trust_boundaries(file_id, &[TrustBoundary::Network])
            .unwrap();
        assert_eq!(db.file_trust_boundary_count().unwrap(), 1);

        db.upsert_file(&make_file("src/a.rs")).unwrap();

        assert_eq!(
            db.file_trust_boundary_count().unwrap(),
            0,
            "re-index must drop stale trust-boundary rows"
        );
    }

    #[test]
    fn list_features_matches_literal_substrings_of_decoded_tags() {
        let db = Database::open_in_memory().unwrap();
        let seeds: [(&str, &[&str]); 4] = [
            ("a_plain", &["rust", "cli"]),
            ("b_literal", &["a%b_c", "a\"b", r"a\b", "a\nb", "a\0b"]),
            ("c_substring", &["rUsTy"]),
            ("d_untagged", &[]),
        ];
        for (id, tags) in seeds {
            db.upsert_feature(&FeatureRecord {
                feature_id: id.to_string(),
                title: id.to_string(),
                summary: String::new(),
                kind: FeatureKind::Library,
                source: "test".to_string(),
                confidence: FeatureConfidence::High,
                entry_path: "src/lib.rs".to_string(),
                entry_symbol: None,
                entrypoints: Vec::new(),
                entry_route: None,
                entry_command: None,
                test_command: None,
                language: Language::Rust,
                tags: tags.iter().map(|tag| (*tag).to_string()).collect(),
                trust_boundaries: Vec::new(),
                files: Vec::new(),
            })
            .unwrap();
        }
        let find = |tag, limit| {
            db.list_features(None, None, tag, limit)
                .unwrap()
                .into_iter()
                .map(|feature| feature.feature_id)
                .collect::<Vec<_>>()
        };

        for (tag, expected) in [
            ("RUST", &["a_plain", "c_substring"][..]),
            ("rust\",\"cli", &[]),
            ("\"cli\"", &[]),
            ("%", &["b_literal"]),
            ("_", &["b_literal"]),
            ("a\"b", &["b_literal"]),
            (r"a\b", &["b_literal"]),
            ("a\nb", &["b_literal"]),
            ("a\0B", &["b_literal"]),
        ] {
            assert_eq!(find(Some(tag), 0), expected, "tag {tag:?}");
        }
        assert_eq!(find(Some("RUST"), 1), ["a_plain"]);
        assert_eq!(find(Some(""), 0), find(None, 0));

        // Stray non-array or non-string data is not a user-visible tag.
        for invalid in [
            "broken JSON",
            r#"{"tag":"rust"}"#,
            r#""rust""#,
            r#"[["rust"],{"tag":"rust"},17,true,null]"#,
        ] {
            db.conn
                .execute(
                    "UPDATE features SET tags = ?1 WHERE feature_id='d_untagged'",
                    [invalid],
                )
                .unwrap();
            assert_eq!(find(Some("rust"), 0), ["a_plain", "c_substring"]);
        }
    }

    #[test]
    fn list_file_dependencies_ignores_ambiguous_short_imports() {
        let db = Database::open_in_memory().unwrap();
        let target_id = db.upsert_file(&make_file("src/target.rs")).unwrap();
        db.insert_symbols(
            target_id,
            &[make_qualified_symbol(
                "Config",
                "crate_a::Config",
                SymbolKind::Class,
            )],
        )
        .unwrap();
        let other_id = db.upsert_file(&make_file("src/other.rs")).unwrap();
        db.insert_symbols(
            other_id,
            &[make_qualified_symbol(
                "Config",
                "crate_b::Config",
                SymbolKind::Class,
            )],
        )
        .unwrap();
        let importer_id = db.upsert_file(&make_file("src/importer.rs")).unwrap();
        db.insert_references(
            importer_id,
            &[Reference {
                from_file: "src/importer.rs".to_string(),
                to_name: "Config".to_string(),
                kind: ReferenceKind::Import,
                ..make_reference("unused", ReferenceKind::Import)
            }],
        )
        .unwrap();

        let deps = db.list_file_dependencies("src/target.rs").unwrap();

        assert!(
            deps.imported_by.is_empty(),
            "ambiguous bare import should not be attributed to target.rs: {:?}",
            deps.imported_by
        );
    }

    #[test]
    fn references_match_dotted_tail() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db.upsert_file(&make_file("test.go")).unwrap();
        db.insert_references(
            file_id,
            &[make_reference("fmt.Println", ReferenceKind::Call)],
        )
        .unwrap();

        let found = db
            .find_references("Println", Some(ReferenceKind::Call))
            .unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].to_name, "fmt.Println");
    }

    #[test]
    fn references_in_file_range_returns_only_refs_inside_lines() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db.upsert_file(&make_file("test.php")).unwrap();
        db.insert_references(
            file_id,
            &[
                Reference {
                    line: 1,
                    col: 0,
                    lazy: false,
                    type_checking: false,
                    ..make_reference("Before", ReferenceKind::Call)
                },
                Reference {
                    line: 3,
                    col: 0,
                    lazy: false,
                    type_checking: false,
                    ..make_reference("Inside", ReferenceKind::Call)
                },
                Reference {
                    line: 8,
                    col: 0,
                    lazy: false,
                    type_checking: false,
                    ..make_reference("After", ReferenceKind::Call)
                },
            ],
        )
        .unwrap();

        let found = db.references_in_file_range("test.php", 2, 5).unwrap();

        assert_eq!(found.len(), 1);
        assert_eq!(found[0].to_name, "Inside");
    }

    #[test]
    fn upsert_clears_old_data() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db.upsert_file(&make_file("test.php")).unwrap();
        db.insert_symbols(file_id, &[make_symbol("Old", SymbolKind::Function)])
            .unwrap();
        let file_id2 = db
            .upsert_file(&FileInfo {
                path: "test.php".to_string(),
                language: Language::Php,
                content_hash: "new_hash".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(file_id2, &[make_symbol("New", SymbolKind::Function)])
            .unwrap();
        assert!(db.find_symbols("Old", None).unwrap().is_empty());
        assert_eq!(db.find_symbols("New", None).unwrap().len(), 1);
    }

    #[test]
    fn remove_file_cascades() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db.upsert_file(&make_file("test.php")).unwrap();
        db.insert_symbols(file_id, &[make_symbol("Foo", SymbolKind::Class)])
            .unwrap();
        db.insert_references(file_id, &[make_reference("Bar", ReferenceKind::Call)])
            .unwrap();
        db.remove_file("test.php").unwrap();
        assert!(db.find_symbols("Foo", None).unwrap().is_empty());
        assert!(db.find_references("Bar", None).unwrap().is_empty());
    }

    #[test]
    fn get_file_hash() {
        let db = Database::open_in_memory().unwrap();
        assert!(db.get_file_hash("missing.php").unwrap().is_none());
        db.upsert_file(&make_file("test.php")).unwrap();
        assert_eq!(
            db.get_file_hash("test.php").unwrap().as_deref(),
            Some("abc123")
        );
    }

    #[test]
    fn all_file_paths_sorted() {
        let db = Database::open_in_memory().unwrap();
        db.upsert_file(&make_file("z.php")).unwrap();
        db.upsert_file(&make_file("a.php")).unwrap();
        db.upsert_file(&make_file("m.php")).unwrap();
        let paths = db.all_file_paths().unwrap();
        assert_eq!(paths, vec!["a.php", "m.php", "z.php"]);
    }

    #[test]
    fn kind_filter() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db.upsert_file(&make_file("test.php")).unwrap();
        db.insert_symbols(
            file_id,
            &[
                make_symbol("foo", SymbolKind::Function),
                make_symbol("foo", SymbolKind::Method),
            ],
        )
        .unwrap();
        let all = db.find_symbols("foo", None).unwrap();
        assert_eq!(all.len(), 2);
        let funcs = db.find_symbols("foo", Some(SymbolKind::Function)).unwrap();
        assert_eq!(funcs.len(), 1);
    }

    #[test]
    fn counts() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db.upsert_file(&make_file("test.php")).unwrap();
        db.insert_symbols(file_id, &[make_symbol("A", SymbolKind::Class)])
            .unwrap();
        db.insert_references(file_id, &[make_reference("B", ReferenceKind::Call)])
            .unwrap();
        assert_eq!(db.file_count().unwrap(), 1);
        assert_eq!(db.symbol_count().unwrap(), 1);
        assert_eq!(db.reference_count().unwrap(), 1);
    }

    #[test]
    fn chunk_embeddings_round_trip_through_the_vec_table() {
        let db = Database::open_in_memory().unwrap();
        let a = make_embedding(0.2);
        let b = make_embedding(0.7);
        db.insert_chunks(
            "a.rs",
            "rust",
            &[
                ("fn a() {}", 1, 1, a.as_slice()),
                ("fn b() {}", 2, 2, b.as_slice()),
            ],
        )
        .unwrap();
        db.insert_chunks("other.rs", "rust", &[("fn o() {}", 1, 1, a.as_slice())])
            .unwrap();

        let mut rows = db.chunk_embeddings_for_file("a.rs").unwrap();
        rows.sort_by(|x, y| x.0.cmp(&y.0));
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].0, "fn a() {}");
        assert_eq!(rows[0].1, a);
        assert_eq!(rows[1].0, "fn b() {}");
        assert_eq!(rows[1].1, b);
        assert!(
            db.chunk_embeddings_for_file("missing.rs")
                .unwrap()
                .is_empty()
        );
        assert!(
            Database::open_in_memory()
                .unwrap()
                .chunk_embeddings_for_file("a.rs")
                .unwrap()
                .is_empty()
        );
        assert!(crate::db::semantic::embedding_from_bytes(&[0, 0, 0]).is_err());
    }

    type Open = fn(&Path) -> Result<Database>;

    /// Every constructor that opens an index file. `open_in_memory` only ever
    /// opens a fresh database.
    fn index_file_opens() -> [(&'static str, Open); 12] {
        [
            ("open", Database::open),
            ("open_existing", Database::open_existing),
            ("open_existing_read", Database::open_existing_read),
            ("open_read_only", Database::open_read_only),
            ("open_for_model", |p| Database::open_for_model(p, "m", 4)),
            ("open_for_model_existing", |p| {
                Database::open_for_model_existing(p, "m", 4)
            }),
            ("open_for_model_with_fingerprint", |p| {
                Database::open_for_model_with_fingerprint(p, "m", 4, "fp")
            }),
            ("open_for_model_existing_with_fingerprint", |p| {
                Database::open_for_model_existing_with_fingerprint(p, "m", 4, "fp")
            }),
            ("open_for_model_rebuild", |p| {
                Database::open_for_model_rebuild(p, "m", 4)
            }),
            ("open_for_existing_model", |p| {
                Database::open_for_existing_model(p, "m")
            }),
            ("open_read_only_for_existing_model", |p| {
                Database::open_read_only_for_existing_model(p, "m")
            }),
            ("open_read_only_for_model", |p| {
                Database::open_read_only_for_model(p, "m", 4)
            }),
        ]
    }

    /// Every open that can migrate or write refuses an index a newer binary
    /// marked with a breaking migration; the read opens, which run no
    /// migrations, open it and leave each query to cope with the schema.
    #[test]
    fn writable_opens_refuse_an_unknown_breaking_migration_and_read_opens_proceed() {
        let read_opens = [
            "open_existing_read",
            "open_read_only",
            "open_for_existing_model",
            "open_read_only_for_existing_model",
            "open_read_only_for_model",
        ];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        drop(Database::open_for_model(&path, "m", 4).unwrap());
        for (name, open) in index_file_opens() {
            open(&path).unwrap_or_else(|e| panic!("{name} before the marker: {e:#}"));
        }
        let marker = format!("{}9999_future", crate::schema::BREAKING_MIGRATION_PREFIX);
        Connection::open(&path)
            .unwrap()
            .execute(
                "INSERT INTO schema_migrations (name) VALUES (?1)",
                rusqlite::params![marker],
            )
            .unwrap();
        for (name, open) in index_file_opens() {
            match open(&path) {
                Ok(_) => assert!(read_opens.contains(&name), "{name} opened it"),
                Err(error) => {
                    assert!(!read_opens.contains(&name), "{name}: {error:#}");
                    assert!(format!("{error:#}").contains(&marker), "{name}: {error:#}");
                }
            }
        }
    }

    /// Statements prepared on `conn` and not yet finalized; the statement
    /// cache keeps its entries prepared.
    fn live_statements(conn: &Connection) -> usize {
        let mut count = 0;
        // SAFETY: the handle is only walked, on the thread that owns `conn`.
        unsafe {
            let db = conn.handle();
            let mut stmt = rusqlite::ffi::sqlite3_next_stmt(db, std::ptr::null_mut());
            while !stmt.is_null() {
                count += 1;
                stmt = rusqlite::ffi::sqlite3_next_stmt(db, stmt);
            }
        }
        count
    }

    /// The distinct statements of one file's structural write, every row kind
    /// present, outnumber rusqlite's default cache of 16 and fit
    /// `STATEMENT_CACHE_CAPACITY`.
    #[test]
    fn one_file_write_fits_the_statement_cache() {
        use codesage_protocol::php::{PhpName, PhpNameKind};
        use codesage_protocol::python::{PythonBindingTarget, PythonBindings, PythonImportSite};
        let db = Database::open_in_memory().unwrap();
        db.conn.set_prepared_statement_cache_capacity(1000);
        let before = live_statements(&db.conn);
        let target = PythonBindingTarget {
            name: "x".into(),
            import_sites: vec![PythonImportSite {
                file: "a.py".into(),
                to_name: "os".into(),
                line: 1,
                col: 0,
            }],
            ..Default::default()
        };
        for path in ["a.py", "b.py"] {
            let file_id = db.upsert_file(&make_file(path)).unwrap();
            db.insert_symbols(file_id, &[make_symbol("f", SymbolKind::Function)])
                .unwrap();
            db.insert_references(file_id, &[make_reference("g", ReferenceKind::Call)])
                .unwrap();
            db.insert_python_bindings(
                file_id,
                &PythonBindings {
                    exports: vec![("x".into(), target.clone())],
                    ..Default::default()
                },
            )
            .unwrap();
            db.insert_php_names(
                file_id,
                &[PhpName {
                    kind: PhpNameKind::Class,
                    name: "A".into(),
                    target: "B\\A".into(),
                    line: 1,
                }],
            )
            .unwrap();
            db.insert_fingerprints(
                file_id,
                &[FingerprintInput {
                    name: "f",
                    kind: "function",
                    line_start: 1,
                    line_end: 2,
                    leaf_count: 3,
                    fp: &[1; 64],
                }],
            )
            .unwrap();
            db.replace_file_trust_boundaries(file_id, &[TrustBoundary::Network])
                .unwrap();
            db.record_file_interpretation(file_id, "i").unwrap();
        }
        let distinct = live_statements(&db.conn) - before;
        assert!(
            distinct > 16 && distinct <= crate::schema::STATEMENT_CACHE_CAPACITY,
            "{distinct} distinct statements"
        );
    }

    /// Every constructor sets `STATEMENT_CACHE_CAPACITY`, so a working set of
    /// that many statements stays prepared.
    #[test]
    fn every_open_applies_the_statement_cache_capacity() {
        let capacity = crate::schema::STATEMENT_CACHE_CAPACITY;
        let fill = |name: &str, db: &Database| {
            for i in 0..capacity {
                db.conn.prepare_cached(&format!("SELECT {i}")).unwrap();
            }
            assert!(live_statements(&db.conn) >= capacity, "{name}");
        };
        fill("open_in_memory", &Database::open_in_memory().unwrap());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        drop(Database::open_for_model(&path, "m", 4).unwrap());
        for (name, open) in index_file_opens() {
            fill(name, &open(&path).unwrap());
        }
    }

    #[test]
    fn recorded_semantic_dim_reads_the_model_row_without_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        drop(Database::open_for_model(&path, "some/model", 768).unwrap());

        let by_model = Database::open_for_existing_model(&path, "some/model").unwrap();
        assert_eq!(by_model.recorded_semantic_dim().unwrap(), Some(768));

        let other = Database::open_for_existing_model(&path, "other/model").unwrap();
        assert_eq!(other.recorded_semantic_dim().unwrap(), None);

        let structural = Database::open(&path).unwrap();
        assert_eq!(structural.recorded_semantic_dim().unwrap(), None);
    }

    fn make_embedding(seed: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; 384];
        v[0] = seed;
        v[1] = 1.0 - seed;
        let norm = (v[0] * v[0] + v[1] * v[1]).sqrt();
        v[0] /= norm;
        v[1] /= norm;
        v
    }

    fn create_legacy_chunk_table(path: &Path, model: &str, dim: usize, with_chunk: bool) -> String {
        init_vec_extension();
        let conn = Connection::open(path).unwrap();
        init_db(&conn).unwrap();
        let table = model_table_name(model, dim);
        ensure_chunk_table(&conn, &table, dim).unwrap();
        let db = Database {
            conn,
            chunk_table: table.clone(),
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            verified_sidecars: Default::default(),
            python_memo: Default::default(),
            js_path_memo: Default::default(),
        };
        if with_chunk {
            let embedding = make_embedding(0.1);
            db.insert_chunks(
                "src/lib.rs",
                "rust",
                &[("fn target() {}", 1, 1, embedding.as_slice())],
            )
            .unwrap();
        }
        table
    }

    #[test]
    fn insert_and_count_chunks() {
        let db = Database::open_in_memory().unwrap();
        let e1 = make_embedding(0.1);
        let e2 = make_embedding(0.9);
        let chunks: Vec<(&str, u32, u32, &[f32])> = vec![
            ("fn main() {}", 1u32, 1u32, e1.as_slice()),
            ("fn helper() {}", 3, 5, e2.as_slice()),
        ];
        db.insert_chunks("test.rs", "rust", &chunks).unwrap();
        assert_eq!(db.chunk_count().unwrap(), 2);
    }

    #[test]
    fn delete_chunks_for_file() {
        let db = Database::open_in_memory().unwrap();
        let e_a = make_embedding(0.1);
        let e_b = make_embedding(0.9);
        db.insert_chunks("a.rs", "rust", &[("code a", 1, 5, e_a.as_slice())])
            .unwrap();
        db.insert_chunks("b.rs", "rust", &[("code b", 1, 5, e_b.as_slice())])
            .unwrap();
        assert_eq!(db.chunk_count().unwrap(), 2);
        db.delete_chunks_for_file("a.rs").unwrap();
        assert_eq!(db.chunk_count().unwrap(), 1);
        let paths = db.all_chunk_file_paths().unwrap();
        assert_eq!(paths, vec!["b.rs"]);
    }

    #[test]
    fn knn_search_returns_results() {
        let db = Database::open_in_memory().unwrap();
        let e_close = make_embedding(0.1);
        let e_far = make_embedding(0.9);
        db.insert_chunks(
            "close.rs",
            "rust",
            &[("close code", 1, 5, e_close.as_slice())],
        )
        .unwrap();
        db.insert_chunks("far.rs", "rust", &[("far code", 1, 5, e_far.as_slice())])
            .unwrap();
        let query_bytes = embedding_to_bytes(&e_close);
        let results = db.search_knn(&query_bytes, 2, None).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].file_path, "close.rs");
    }

    #[test]
    fn chunks_for_file_returns_file_chunks_ordered() {
        let db = Database::open_in_memory().unwrap();
        let e1 = make_embedding(0.3);
        let e2 = make_embedding(0.1);
        let e3 = make_embedding(0.2);
        let e4 = make_embedding(0.5);
        db.insert_chunks(
            "a.rs",
            "rust",
            &[
                ("third chunk", 30, 40, e1.as_slice()),
                ("first chunk", 1, 10, e2.as_slice()),
                ("second chunk", 15, 25, e3.as_slice()),
            ],
        )
        .unwrap();
        db.insert_chunks("b.rs", "rust", &[("other file", 1, 5, e4.as_slice())])
            .unwrap();

        let chunks = db.chunks_for_file("a.rs").unwrap();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[1].start_line, 15);
        assert_eq!(chunks[2].start_line, 30);

        let empty = db.chunks_for_file("missing.rs").unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn knn_search_language_filter() {
        let db = Database::open_in_memory().unwrap();
        let e1 = make_embedding(0.1);
        let e2 = make_embedding(0.2);
        db.insert_chunks("a.rs", "rust", &[("rust code", 1, 5, e1.as_slice())])
            .unwrap();
        db.insert_chunks("b.py", "python", &[("python code", 1, 5, e2.as_slice())])
            .unwrap();
        let query_bytes = embedding_to_bytes(&make_embedding(0.15));
        let results = db.search_knn(&query_bytes, 10, Some("python")).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].language, "python");
    }

    #[test]
    fn filtered_chunk_count_matches_language_and_path_predicates() {
        let db = Database::open_in_memory().unwrap();
        let e = make_embedding(0.1);
        db.insert_chunks("src/a.rs", "rust", &[("rust a", 1, 5, e.as_slice())])
            .unwrap();
        db.insert_chunks("src/b.py", "python", &[("python b", 1, 5, e.as_slice())])
            .unwrap();
        db.insert_chunks("tests/a.rs", "rust", &[("rust test", 1, 5, e.as_slice())])
            .unwrap();

        let count = db
            .filtered_chunk_count(Some(&["rust"]), Some(&["src/*"]))
            .unwrap();

        assert_eq!(count, 1);
    }

    #[test]
    fn structural_index_state_roundtrip() {
        let db = Database::open_in_memory().unwrap();
        assert!(db.get_structural_index_state().unwrap().is_none());

        db.set_structural_index_state("abc123").unwrap();
        let (sha, at) = db.get_structural_index_state().unwrap().unwrap();
        assert_eq!(sha, "abc123");
        assert!(at > 0, "last_indexed_at should be stamped with unixepoch");

        db.set_structural_index_state("def456").unwrap();
        let (sha2, _) = db.get_structural_index_state().unwrap().unwrap();
        assert_eq!(sha2, "def456");
    }

    #[test]
    fn total_chunk_count_zero_on_fresh_db_open() {
        use std::path::PathBuf;
        let tmp = std::env::temp_dir().join(format!(
            "codesage-total-chunk-test-{}.db",
            std::process::id()
        ));
        let tmp = PathBuf::from(&tmp);
        let _ = std::fs::remove_file(&tmp);
        {
            let db = Database::open(&tmp).unwrap();
            assert_eq!(db.total_chunk_count().unwrap(), 0);
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn list_vec_tables_excludes_fts_sidecars() {
        let db = Database::open_in_memory().unwrap();
        let table = db.chunk_table_name().to_string();
        for sidecar in [fts_table_name(&table), path_table_name(&table)] {
            assert!(db.table_exists(&sidecar).unwrap(), "{sidecar} must exist");
        }
        let tables = db.list_vec_tables().unwrap();
        assert_eq!(tables, vec![table.clone()]);
        assert_eq!(db.all_chunk_table_names().unwrap(), vec![table]);
    }

    #[test]
    fn drop_vec_table_removes_matching_fts_sidecar() {
        let db = Database::open_in_memory().unwrap();
        let table = db.chunk_table_name().to_string();
        let fts = crate::schema::fts_table_name(&table);
        let vocab = format!("{fts}_vocab");
        let embedding = make_embedding(0.1);
        db.insert_chunks(
            "src/lib.rs",
            "rust",
            &[("fn target() {}", 1, 1, embedding.as_slice())],
        )
        .unwrap();
        db.token_doc_frequency("target").unwrap();

        let fts_before: i64 = db
            .conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?1",
                rusqlite::params![fts],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(fts_before, 1);
        let vocab_before: i64 = db
            .conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?1",
                rusqlite::params![vocab],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(vocab_before, 1);

        assert!(db.table_exists(&path_table_name(&table)).unwrap());

        db.drop_vec_table(&table).unwrap();

        assert!(db.list_vec_tables().unwrap().is_empty());
        assert!(!db.table_exists(&path_table_name(&table)).unwrap());
        let fts_after: i64 = db
            .conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?1",
                rusqlite::params![crate::schema::fts_table_name(&table)],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(fts_after, 0);
        let vocab_after: i64 = db
            .conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?1",
                rusqlite::params![format!("{}_vocab", crate::schema::fts_table_name(&table))],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(vocab_after, 0);
    }

    fn path_rows(db: &Database, table: &str, path: &str) -> [i64; 3] {
        let count = |t: String| -> i64 {
            db.conn
                .query_row(
                    &format!(
                        "SELECT COUNT(*) FROM \"{}\" WHERE file_path = ?1",
                        quote_ident(&t)
                    ),
                    params![path],
                    |r| r.get(0),
                )
                .unwrap()
        };
        [
            count(table.to_string()),
            count(fts_table_name(table)),
            count(path_table_name(table)),
        ]
    }

    /// Sorted rowids of the chunk table, its FTS sidecar, and its path sidecar.
    fn sidecar_id_sets(db: &Database, table: &str) -> [Vec<i64>; 3] {
        let ids = |sql: String| -> Vec<i64> {
            db.conn
                .prepare(&sql)
                .unwrap()
                .query_map([], |r| r.get(0))
                .unwrap()
                .collect::<rusqlite::Result<Vec<_>>>()
                .unwrap()
        };
        [
            ids(format!(
                "SELECT id FROM \"{}\" ORDER BY id",
                quote_ident(table)
            )),
            ids(format!(
                "SELECT rowid FROM \"{}\" ORDER BY rowid",
                quote_ident(&fts_table_name(table))
            )),
            ids(format!(
                "SELECT id FROM \"{}\" ORDER BY id",
                quote_ident(&path_table_name(table))
            )),
        ]
    }

    fn assert_sidecars_mirror_chunks(db: &Database, table: &str) {
        let [chunks, fts, paths] = sidecar_id_sets(db, table);
        assert_eq!(fts, chunks, "FTS rowids must mirror chunk ids");
        assert_eq!(paths, chunks, "path sidecar ids must mirror chunk ids");
    }

    fn insert_two_files(db: &Database) {
        let embedding = make_embedding(0.1);
        let e = embedding.as_slice();
        db.insert_chunks(
            "src/a.rs",
            "rust",
            &[("fn a1() {}", 1, 1, e), ("fn a2() {}", 2, 2, e)],
        )
        .unwrap();
        db.insert_chunks("src/b.rs", "rust", &[("fn b() {}", 1, 1, e)])
            .unwrap();
    }

    fn per_file_chunk_plan(db: &Database, columns: &str, order: &str) -> String {
        let sql = db.per_file_chunk_sql(columns, order).unwrap();
        let mut stmt = db
            .conn
            .prepare(&format!("EXPLAIN QUERY PLAN {sql}"))
            .unwrap();
        stmt.query_map(["src/a.rs"], |row| row.get::<_, String>(3))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap()
            .join("\n")
    }

    /// vec0 serves a `file_path` filter by a full scan, so per-file reads go
    /// through the path sidecar's ids; a sidecar a read cannot trust (absent,
    /// diverged, or naming other paths) must not drop or misattribute rows.
    #[test]
    fn per_file_chunk_reads_use_the_path_sidecar_point_plan() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let table = {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            insert_two_files(&db);
            db.chunk_table_name().to_string()
        };
        let expect_reads = |db: &Database| {
            let chunks = db.chunks_for_file("src/a.rs").unwrap();
            let lines: Vec<_> = chunks
                .iter()
                .map(|c| (c.file_path.as_str(), c.content.as_str(), c.start_line))
                .collect();
            assert_eq!(
                lines,
                [("src/a.rs", "fn a1() {}", 1), ("src/a.rs", "fn a2() {}", 2)]
            );
            let mut embedded = db.chunk_embeddings_for_file("src/a.rs").unwrap();
            embedded.sort_by(|a, b| a.0.cmp(&b.0));
            assert_eq!(
                embedded,
                [
                    ("fn a1() {}".to_string(), make_embedding(0.1)),
                    ("fn a2() {}".to_string(), make_embedding(0.1)),
                ]
            );
            assert!(db.chunks_for_file("src/none.rs").unwrap().is_empty());
            assert!(
                db.chunk_embeddings_for_file("src/none.rs")
                    .unwrap()
                    .is_empty()
            );
        };

        for db in [
            Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap(),
            Database::open_read_only_for_existing_model(&path, model).unwrap(),
            Database::open_for_existing_model(&path, model).unwrap(),
        ] {
            expect_reads(&db);
            for (columns, order) in [
                ("c.content, c.embedding", ""),
                (
                    "c.file_path, c.language, c.content, c.start_line, c.end_line",
                    "ORDER BY c.start_line",
                ),
            ] {
                let plan = per_file_chunk_plan(&db, columns, order);
                assert!(plan.contains(&format!("{table}_paths")), "{plan}");
                assert!(
                    plan.contains("VIRTUAL TABLE INDEX") && plan.contains(":2!"),
                    "vec0 must use its id point plan: {plan}"
                );
            }
        }

        let conn = Connection::open(&path).unwrap();
        let paths = quote_ident(&path_table_name(&table));
        conn.execute_batch(&format!(
            "UPDATE \"{paths}\" SET file_path = 'src/a.rs' WHERE file_path = 'src/b.rs'"
        ))
        .unwrap();
        let expect_fallback = |db: &Database| {
            expect_reads(db);
            let b = db.chunks_for_file("src/b.rs").unwrap();
            assert_eq!(b.len(), 1, "a row the sidecar files elsewhere must survive");
            assert_eq!(db.chunk_embeddings_for_file("src/b.rs").unwrap().len(), 1);
            assert!(
                !per_file_chunk_plan(db, "c.content", "").contains("_paths"),
                "an untrusted sidecar must fall back to the scan"
            );
        };
        // Equal id sets naming other paths: a handle that cannot repair the
        // sidecar must not trust it for the per-file reads.
        expect_fallback(&Database::open_read_only_for_existing_model(&path, model).unwrap());
        {
            // The query-path open leaves the sidecar alone; the first delete
            // rebuilds it inside the transaction, so the probe after it
            // passes. The rollback restores the mismatched pairs, so that
            // verdict must not stick.
            let db =
                Database::open_for_model_existing(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            let rolled_back = db.execute_batch(|db| {
                db.delete_chunks_for_file("src/a.rs")?;
                assert!(db.chunks_for_file("src/a.rs")?.is_empty());
                anyhow::bail!("roll back")
            });
            assert!(rolled_back.is_err());
            expect_fallback(&db);
        }
        {
            // The write-path open rebuilds the pairs, and its verdict serves
            // the per-file reads.
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            expect_reads(&db);
            assert_eq!(db.chunks_for_file("src/b.rs").unwrap().len(), 1);
            assert!(per_file_chunk_plan(&db, "c.content", "").contains("_paths"));
        }

        conn.execute_batch(&format!(
            "DELETE FROM \"{paths}\" WHERE id = (SELECT max(id) FROM \"{paths}\")"
        ))
        .unwrap();
        expect_fallback(&Database::open_read_only_for_existing_model(&path, model).unwrap());
        conn.execute_batch(&format!("DROP TABLE \"{paths}\""))
            .unwrap();
        expect_fallback(&Database::open_read_only_for_existing_model(&path, model).unwrap());
    }

    #[test]
    fn delete_chunks_for_file_removes_path_from_chunks_fts_and_path_sidecar() {
        let db = Database::open_in_memory().unwrap();
        let table = db.chunk_table_name().to_string();
        insert_two_files(&db);
        assert_eq!(path_rows(&db, &table, "src/a.rs"), [2, 2, 2]);
        assert_sidecars_mirror_chunks(&db, &table);

        assert_eq!(db.delete_chunks_for_file("src/a.rs").unwrap(), 2);

        assert_eq!(path_rows(&db, &table, "src/a.rs"), [0, 0, 0]);
        assert_eq!(path_rows(&db, &table, "src/b.rs"), [1, 1, 1]);
        assert_sidecars_mirror_chunks(&db, &table);
        assert_eq!(db.delete_chunks_for_file("src/a.rs").unwrap(), 0);
    }

    /// An index written before the path sidecar existed, or one an older
    /// binary kept writing to afterwards: the write-path open rebuilds it, and
    /// a handle that skipped the open-time repair rebuilds it on first write.
    #[test]
    fn stale_or_missing_path_sidecar_is_rebuilt_before_deletes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let table = {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            insert_two_files(&db);
            db.chunk_table_name().to_string()
        };
        let drop_sidecar = || {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(&format!(
                "DROP TABLE \"{}\"",
                quote_ident(&path_table_name(&table))
            ))
            .unwrap();
        };

        drop_sidecar();
        {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            assert_sidecars_mirror_chunks(&db, &table);
            assert_eq!(db.delete_chunks_for_file("src/a.rs").unwrap(), 2);
            assert_eq!(path_rows(&db, &table, "src/a.rs"), [0, 0, 0]);
            assert_eq!(path_rows(&db, &table, "src/b.rs"), [1, 1, 1]);
            let embedding = make_embedding(0.2);
            let e = embedding.as_slice();
            db.insert_chunks(
                "src/a.rs",
                "rust",
                &[("fn a1() {}", 1, 1, e), ("fn a2() {}", 2, 2, e)],
            )
            .unwrap();
        }

        // Same id count, wrong ids: an older binary deleted one row and
        // inserted another without touching the sidecar.
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute(
                &format!(
                    "UPDATE \"{}\" SET id = id + 1000 WHERE file_path = 'src/b.rs'",
                    quote_ident(&path_table_name(&table))
                ),
                [],
            )
            .unwrap();
        }
        {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            assert_sidecars_mirror_chunks(&db, &table);
        }

        // The query-path open never repairs; its first delete must.
        drop_sidecar();
        let db = Database::open_for_model_existing(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        assert_eq!(db.delete_chunks_for_file("src/b.rs").unwrap(), 1);
        assert_eq!(path_rows(&db, &table, "src/b.rs"), [0, 0, 0]);
        assert_eq!(path_rows(&db, &table, "src/a.rs"), [2, 2, 2]);
        assert_sidecars_mirror_chunks(&db, &table);
    }

    /// A rebuild inside a transaction that rolls back is undone with it, so
    /// the handle must not keep trusting the sidecar afterwards.
    #[test]
    fn path_sidecar_rebuild_rolled_back_with_its_transaction_is_redone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let table = {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            insert_two_files(&db);
            db.chunk_table_name().to_string()
        };
        Connection::open(&path)
            .unwrap()
            .execute_batch(&format!(
                "DELETE FROM \"{}\"",
                quote_ident(&path_table_name(&table))
            ))
            .unwrap();

        let db = Database::open_for_model_existing(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        let rolled_back = db.execute_batch(|db| {
            assert_eq!(db.delete_chunks_for_file("src/b.rs")?, 1);
            assert_eq!(db.delete_chunks_for_file("src/b.rs")?, 0);
            anyhow::bail!("roll back")
        });
        assert!(rolled_back.is_err());
        assert_eq!(path_rows(&db, &table, "src/a.rs"), [2, 2, 0]);
        let remembered = |db: &Database| db.verified_sidecars.borrow().tables.contains_key(&table);
        assert!(!remembered(&db));

        db.execute_batch(|db| {
            assert_eq!(db.delete_chunks_for_file("src/a.rs")?, 2);
            Ok(())
        })
        .unwrap();
        assert_eq!(path_rows(&db, &table, "src/a.rs"), [0, 0, 0]);
        assert_eq!(path_rows(&db, &table, "src/b.rs"), [1, 1, 1]);
        assert_sidecars_mirror_chunks(&db, &table);
        assert!(
            !remembered(&db),
            "the rebuild's own transaction proves nothing"
        );

        // Once that rebuild committed, an in-transaction verdict sticks.
        db.execute_batch(|db| {
            assert_eq!(db.delete_chunks_for_file("src/none.rs")?, 0);
            Ok(())
        })
        .unwrap();
        assert!(remembered(&db));
    }

    /// Swap the paths the sidecar files `src/a.rs` and `src/b.rs` under while
    /// keeping its ids: what a sidecar left behind by a chunk table an older
    /// binary dropped and repopulated in another order looks like.
    fn swap_sidecar_paths(path: &Path, table: &str) {
        Connection::open(path)
            .unwrap()
            .execute_batch(&format!(
                "UPDATE \"{}\" SET file_path = CASE file_path
                     WHEN 'src/a.rs' THEN 'src/b.rs' ELSE 'src/a.rs' END",
                quote_ident(&path_table_name(table))
            ))
            .unwrap();
    }

    /// Every write path resolves a file's rows through the path sidecar, so
    /// one whose ids match but whose paths do not must be rebuilt first, or
    /// deleting `src/a.rs` deletes `src/b.rs`'s vectors.
    #[test]
    fn path_sidecar_naming_other_paths_is_rebuilt_before_deletes() {
        type Delete = fn(&Path, &str);
        let deletes: [(&str, Delete); 3] = [
            ("open_for_model", |path, model| {
                let db = Database::open_for_model(path, model, DEFAULT_EMBEDDING_DIM).unwrap();
                assert_eq!(db.delete_chunks_for_file("src/a.rs").unwrap(), 2);
            }),
            ("open_for_model_existing", |path, model| {
                let db =
                    Database::open_for_model_existing(path, model, DEFAULT_EMBEDDING_DIM).unwrap();
                assert_eq!(db.delete_chunks_for_file("src/a.rs").unwrap(), 2);
            }),
            ("remove_file", |path, _| {
                Database::open(path)
                    .unwrap()
                    .remove_file("src/a.rs")
                    .unwrap();
            }),
        ];
        for (name, delete) in deletes {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("index.db");
            let model = "codesage-test/model";
            let table = {
                let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
                insert_two_files(&db);
                db.chunk_table_name().to_string()
            };
            swap_sidecar_paths(&path, &table);

            delete(&path, model);
            let db = Database::open_read_only_for_existing_model(&path, model).unwrap();
            assert_eq!(path_rows(&db, &table, "src/a.rs"), [0, 0, 0], "{name}");
            assert_eq!(path_rows(&db, &table, "src/b.rs"), [1, 1, 1], "{name}");
            assert_sidecars_mirror_chunks(&db, &table);
            let b = db.chunks_for_file("src/b.rs").unwrap();
            assert_eq!(b.len(), 1, "{name}");
            assert_eq!(b[0].content, "fn b() {}", "{name}");
        }
    }

    /// The write check and the read check are one pair probe, so a handle
    /// that reached either verdict on committed state holds both.
    #[test]
    fn one_path_sidecar_pair_probe_serves_writes_and_reads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let table = {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            insert_two_files(&db);
            db.chunk_table_name().to_string()
        };
        let verdicts = |db: &Database| {
            let memo = db.verified_sidecars.borrow();
            (
                memo.tables.contains_key(&table),
                memo.readable_paths.get(&table).map(|read| read.readable),
            )
        };

        let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        assert_eq!(verdicts(&db), (true, Some(true)));

        swap_sidecar_paths(&path, &table);
        let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        assert_eq!(verdicts(&db), (true, Some(true)), "a committed rebuild");
        assert_eq!(db.chunks_for_file("src/b.rs").unwrap().len(), 1);

        let db = Database::open_for_model_rebuild(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        assert_eq!(verdicts(&db), (true, Some(true)));

        let db = Database::open_for_model_existing(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        assert_eq!(verdicts(&db), (false, None));
        assert_eq!(db.chunks_for_file("src/a.rs").unwrap().len(), 2);
        assert_eq!(verdicts(&db), (false, Some(true)));
        assert_eq!(db.delete_chunks_for_file("src/none.rs").unwrap(), 0);
        assert_eq!(verdicts(&db), (true, Some(true)));

        // Inside a transaction a positive pair verdict is not remembered for
        // reads, as a read probe's would not be.
        let db = Database::open_for_model_existing(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        db.execute_batch(|db| {
            assert_eq!(db.delete_chunks_for_file("src/none.rs")?, 0);
            Ok(())
        })
        .unwrap();
        assert_eq!(verdicts(&db), (true, None));
    }

    /// Tables that statements prepared on `db` read, as the authorizer sees
    /// them, including the ones vec0 prepares internally.
    fn tables_read_by(db: &mut Database, f: impl FnOnce(&Database)) -> Vec<String> {
        use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
        let read = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = read.clone();
        db.conn
            .authorizer(Some(move |ctx: AuthContext<'_>| {
                if let AuthAction::Read { table_name, .. } = ctx.action {
                    sink.lock().unwrap().push(table_name.to_string());
                }
                Authorization::Allow
            }))
            .unwrap();
        f(db);
        db.conn
            .authorizer(None::<fn(AuthContext<'_>) -> Authorization>)
            .unwrap();
        let mut tables = read.lock().unwrap().clone();
        tables.sort();
        tables.dedup();
        tables
    }

    #[test]
    fn all_chunk_file_paths_reads_a_trusted_path_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let table = {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            insert_two_files(&db);
            db.chunk_table_name().to_string()
        };
        let auxiliary = format!("{table}_auxiliary");
        let expected = ["src/a.rs".to_string(), "src/b.rs".to_string()];

        let mut db = Database::open_read_only_for_existing_model(&path, model).unwrap();
        assert!(db.path_sidecar_readable(&table).unwrap());
        let read = tables_read_by(&mut db, |db| {
            assert_eq!(db.all_chunk_file_paths().unwrap(), expected);
        });
        assert_eq!(
            read,
            [path_table_name(&table), "sqlite_master".to_string()],
            "the sidecar alone, plus the schema read that fixes the snapshot"
        );

        swap_sidecar_paths(&path, &table);
        let mut db = Database::open_read_only_for_existing_model(&path, model).unwrap();
        assert!(!db.path_sidecar_readable(&table).unwrap());
        let read = tables_read_by(&mut db, |db| {
            assert_eq!(db.all_chunk_file_paths().unwrap(), expected);
        });
        assert!(
            read.contains(&table) && read.contains(&auxiliary),
            "{read:?}"
        );
    }

    /// The sidecar stores a NULL path as `''`, so a sidecar holding `''`
    /// defers to the vec0 read, which reports a real empty path as `""` and
    /// a NULL one as an error.
    #[test]
    fn all_chunk_file_paths_keeps_the_vec0_result_for_empty_and_null_paths() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let table = {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            insert_two_files(&db);
            let embedding = make_embedding(0.3);
            db.insert_chunks("", "rust", &[("fn e() {}", 1, 1, embedding.as_slice())])
                .unwrap();
            db.chunk_table_name().to_string()
        };
        let db = Database::open_read_only_for_existing_model(&path, model).unwrap();
        assert!(db.path_sidecar_readable(&table).unwrap());
        assert_eq!(
            db.all_chunk_file_paths().unwrap(),
            ["", "src/a.rs", "src/b.rs"]
        );

        let conn = Connection::open(&path).unwrap();
        conn.execute(
            &format!(
                "INSERT INTO \"{}\"(file_path, language, content, start_line, end_line, embedding)
                 VALUES (NULL, 'rust', 'fn n() {{}}', 1, 1, ?1)",
                quote_ident(&table)
            ),
            [embedding_to_bytes(&make_embedding(0.4))],
        )
        .unwrap();
        crate::schema::rebuild_path_sidecar(&conn, &table, &path_table_name(&table)).unwrap();
        let db = Database::open_read_only_for_existing_model(&path, model).unwrap();
        assert!(db.path_sidecar_readable(&table).unwrap());
        assert!(db.all_chunk_file_paths().is_err());
    }

    /// Every chunk write's verdict check relies on the `data_version` read
    /// itself fixing a deferred transaction's snapshot, so that no commit can
    /// land between the value and the snapshot the write uses.
    #[test]
    fn data_version_fixes_a_deferred_transactions_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let db =
            Database::open_for_model(&path, "codesage-test/model", DEFAULT_EMBEDDING_DIM).unwrap();
        let state = |db: &Database| db.conn.transaction_state(Some("main")).unwrap();
        db.conn.execute_batch("BEGIN").unwrap();
        assert_eq!(state(&db), rusqlite::TransactionState::None);
        let before = db.snapshot_data_version().unwrap();
        assert_eq!(state(&db), rusqlite::TransactionState::Read);
        insert_two_files(
            &Database::open_for_model(&path, "codesage-test/model", DEFAULT_EMBEDDING_DIM).unwrap(),
        );
        assert_eq!(db.snapshot_data_version().unwrap(), before);
        let in_snapshot: i64 = db
            .conn
            .query_row(
                &format!(
                    "SELECT count(*) FROM \"{}\"",
                    quote_ident(db.chunk_table_name())
                ),
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            in_snapshot, 0,
            "the snapshot predates the other connection's commit"
        );
        db.conn.execute_batch("COMMIT").unwrap();
        db.conn.execute_batch("BEGIN").unwrap();
        assert_ne!(db.snapshot_data_version().unwrap(), before);
        db.conn.execute_batch("COMMIT").unwrap();
    }

    /// The watcher's removal batch writes through one handle twice: the
    /// structural `remove_file` over every chunk table, then the model
    /// table's own removal. The second reuses the first's pair check, unless
    /// another connection committed in between.
    #[test]
    fn a_removal_batch_pair_checks_once_unless_another_connection_commits() {
        let model = "codesage-test/model";
        let index = |dir: &tempfile::TempDir| {
            let path = dir.path().join("index.db");
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            insert_two_files(&db);
            (path, db.chunk_table_name().to_string())
        };

        let dir = tempfile::tempdir().unwrap();
        let (path, _) = index(&dir);
        let db = Database::open_existing(&path).unwrap();
        db.execute_batch(|db| db.remove_file("src/a.rs")).unwrap();
        assert_eq!(db.path_sidecar_probes_for_tests(), 1);
        let db = db.select_existing_model(model).unwrap();
        db.execute_batch(|db| {
            assert_eq!(db.delete_chunks_for_file("src/a.rs")?, 0);
            Ok(())
        })
        .unwrap();
        assert_eq!(db.path_sidecar_probes_for_tests(), 1, "one probe per batch");

        let dir = tempfile::tempdir().unwrap();
        let (path, table) = index(&dir);
        let db = Database::open_existing(&path).unwrap();
        db.execute_batch(|db| db.remove_file("src/none.rs"))
            .unwrap();
        swap_sidecar_paths(&path, &table);
        let db = db.select_existing_model(model).unwrap();
        db.execute_batch(|db| {
            assert_eq!(db.delete_chunks_for_file("src/b.rs")?, 1);
            Ok(())
        })
        .unwrap();
        assert_eq!(db.path_sidecar_probes_for_tests(), 2);
        assert_eq!(path_rows(&db, &table, "src/a.rs"), [2, 2, 2]);
        assert_eq!(path_rows(&db, &table, "src/b.rs"), [0, 0, 0]);
        assert_sidecars_mirror_chunks(&db, &table);
    }

    /// A verdict the handle reached earlier, by a write or a read, in or out
    /// of a transaction, must not authorize a write after another connection
    /// committed: each chunk write rechecks against its own snapshot.
    #[test]
    fn a_remembered_verdict_never_outlives_another_connections_commit() {
        type Write = fn(&Database) -> usize;
        let writes: [(&str, Write); 2] = [
            ("in a transaction", |db| {
                let mut count = 0;
                db.execute_batch(|db| {
                    count = db.delete_chunks_for_file("src/a.rs")?;
                    Ok(())
                })
                .unwrap();
                count
            }),
            ("outside a transaction", |db| {
                db.delete_chunks_for_file("src/a.rs").unwrap()
            }),
        ];
        type Learn = fn(&Path, &str) -> Database;
        let learns: [(&str, Learn); 2] = [
            ("written", |path, model| {
                let db = Database::open_for_model(path, model, DEFAULT_EMBEDDING_DIM).unwrap();
                insert_two_files(&db);
                db
            }),
            ("read", |path, model| {
                insert_two_files(
                    &Database::open_for_model(path, model, DEFAULT_EMBEDDING_DIM).unwrap(),
                );
                let db =
                    Database::open_for_model_existing(path, model, DEFAULT_EMBEDDING_DIM).unwrap();
                assert_eq!(db.chunks_for_file("src/a.rs").unwrap().len(), 2);
                db
            }),
        ];
        for (learned, learn) in learns {
            for (how, write) in writes {
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("index.db");
                let model = "codesage-test/model";
                let db = learn(&path, model);
                let table = db.chunk_table_name().to_string();
                let probes = db.path_sidecar_probes_for_tests();

                swap_sidecar_paths(&path, &table);
                assert_eq!(write(&db), 2, "{learned}, {how}");
                assert_eq!(
                    db.path_sidecar_probes_for_tests(),
                    probes + 1,
                    "{learned}, {how}"
                );
                assert_eq!(
                    path_rows(&db, &table, "src/a.rs"),
                    [0, 0, 0],
                    "{learned}, {how}"
                );
                assert_eq!(
                    path_rows(&db, &table, "src/b.rs"),
                    [1, 1, 1],
                    "{learned}, {how}"
                );
                let b = db.chunks_for_file("src/b.rs").unwrap();
                assert_eq!(b.len(), 1, "{learned}, {how}");
                assert_eq!(b[0].content, "fn b() {}", "{learned}, {how}");
            }
        }
    }

    /// A rebuild undone by an inner `ROLLBACK TO` leaves the mismatched
    /// sidecar in place, so a later delete in the same outer transaction must
    /// not trust the verdict that rebuild produced.
    #[test]
    fn a_rebuild_rolled_back_to_an_inner_savepoint_is_not_trusted_by_the_next_delete() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let table = {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            insert_two_files(&db);
            db.chunk_table_name().to_string()
        };
        swap_sidecar_paths(&path, &table);

        let db = Database::open_for_model_existing(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        db.execute_batch(|db| {
            db.conn.execute_batch("SAVEPOINT inner")?;
            assert_eq!(db.delete_chunks_for_file("src/none.rs")?, 0);
            db.conn.execute_batch("ROLLBACK TO inner; RELEASE inner")?;
            assert_eq!(db.delete_chunks_for_file("src/a.rs")?, 2);
            Ok(())
        })
        .unwrap();
        assert_eq!(path_rows(&db, &table, "src/a.rs"), [0, 0, 0]);
        assert_eq!(path_rows(&db, &table, "src/b.rs"), [1, 1, 1]);
        assert_sidecars_mirror_chunks(&db, &table);
    }

    /// A commit by another connection after a batch fixed its snapshot does
    /// not reach that batch: the verdict still matches its snapshot, and its
    /// first write fails as busy, deleting nothing. The retry reads the new
    /// state, so its verdict must not be the one reached before the commit.
    #[test]
    fn a_batch_overtaken_by_another_connections_commit_fails_and_its_retry_is_correct() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        insert_two_files(&db);
        let table = db.chunk_table_name().to_string();

        let overtaken = db.execute_batch(|db| {
            assert_eq!(db.chunks_for_file("src/a.rs")?.len(), 2);
            swap_sidecar_paths(&path, &table);
            db.delete_chunks_for_file("src/a.rs")?;
            Ok(())
        });
        let error = overtaken.unwrap_err();
        assert!(
            format!("{error:#}").contains("database is locked"),
            "{error:#}"
        );
        assert_eq!(
            db.chunk_count().unwrap(),
            3,
            "the failed batch deleted nothing"
        );

        db.execute_batch(|db| {
            assert_eq!(db.delete_chunks_for_file("src/a.rs")?, 2);
            Ok(())
        })
        .unwrap();
        assert_eq!(path_rows(&db, &table, "src/a.rs"), [0, 0, 0]);
        assert_eq!(path_rows(&db, &table, "src/b.rs"), [1, 1, 1]);
        assert_sidecars_mirror_chunks(&db, &table);
    }

    #[test]
    fn open_for_model_rebuild_rewrites_a_path_sidecar_naming_other_paths() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let table = {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            insert_two_files(&db);
            db.chunk_table_name().to_string()
        };
        // Matching ids, wrong paths: what a sidecar left over from a dropped
        // and repopulated chunk table looks like.
        Connection::open(&path)
            .unwrap()
            .execute_batch(&format!(
                "UPDATE \"{}\" SET file_path = 'gone.rs'",
                quote_ident(&path_table_name(&table))
            ))
            .unwrap();

        let db = Database::open_for_model_rebuild(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        assert_eq!(path_rows(&db, &table, "src/a.rs"), [2, 2, 2]);
        assert_eq!(db.delete_chunks_for_file("src/a.rs").unwrap(), 2);
        assert_eq!(path_rows(&db, &table, "src/b.rs"), [1, 1, 1]);
        assert_sidecars_mirror_chunks(&db, &table);
    }

    #[test]
    fn token_doc_frequency_does_not_create_missing_vocab_table() {
        let db = Database::open_in_memory().unwrap();
        let table = db.chunk_table_name().to_string();
        let fts = crate::schema::fts_table_name(&table);
        let vocab = format!("{fts}_vocab");
        let embedding = make_embedding(0.1);
        db.insert_chunks(
            "src/lib.rs",
            "rust",
            &[("fn target() {}", 1, 1, embedding.as_slice())],
        )
        .unwrap();
        db.conn
            .execute_batch(&format!(
                "DROP TABLE \"{}\"",
                crate::schema::quote_ident(&vocab)
            ))
            .unwrap();

        assert_eq!(db.token_doc_frequency("target").unwrap(), (0, 1));
        let vocab_after: i64 = db
            .conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name = ?1",
                rusqlite::params![vocab],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(vocab_after, 0);
    }

    #[test]
    fn token_doc_frequency_errors_when_fts_sidecar_is_missing_or_corrupt() {
        for populated in [false, true] {
            for mode in [
                "drop_both",
                "drop_fts_only",
                "drop_fts_data",
                "drop_vocab_and_data",
                "drop_fts_idx",
                "drop_fts_content",
            ] {
                let db = Database::open_in_memory().unwrap();
                let table = db.chunk_table_name().to_string();
                let fts = crate::schema::fts_table_name(&table);
                let vocab = format!("{fts}_vocab");
                let data = format!("{fts}_data");
                let idx = format!("{fts}_idx");
                let content = format!("{fts}_content");
                if populated {
                    let embedding = make_embedding(0.1);
                    db.insert_chunks(
                        "src/lib.rs",
                        "rust",
                        &[("fn target() {}", 1, 1, embedding.as_slice())],
                    )
                    .unwrap();
                } else {
                    assert_eq!(db.token_doc_frequency("target").unwrap(), (0, 0));
                }
                match mode {
                    "drop_both" => {
                        db.conn
                            .execute_batch(&format!(
                                "DROP TABLE \"{}\"; DROP TABLE \"{}\";",
                                crate::schema::quote_ident(&vocab),
                                crate::schema::quote_ident(&fts)
                            ))
                            .unwrap();
                    }
                    "drop_fts_only" => {
                        db.conn
                            .execute_batch(&format!(
                                "DROP TABLE \"{}\";",
                                crate::schema::quote_ident(&fts)
                            ))
                            .unwrap();
                    }
                    "drop_fts_data" => {
                        db.conn
                            .execute_batch(&format!(
                                "DROP TABLE \"{}\";",
                                crate::schema::quote_ident(&data)
                            ))
                            .unwrap();
                    }
                    "drop_vocab_and_data" => {
                        db.conn
                            .execute_batch(&format!(
                                "DROP TABLE \"{}\"; DROP TABLE \"{}\";",
                                crate::schema::quote_ident(&vocab),
                                crate::schema::quote_ident(&data)
                            ))
                            .unwrap();
                    }
                    "drop_fts_idx" => {
                        db.conn
                            .execute_batch(&format!(
                                "DROP TABLE \"{}\";",
                                crate::schema::quote_ident(&idx)
                            ))
                            .unwrap();
                    }
                    "drop_fts_content" => {
                        db.conn
                            .execute_batch(&format!(
                                "DROP TABLE \"{}\";",
                                crate::schema::quote_ident(&content)
                            ))
                            .unwrap();
                    }
                    _ => unreachable!(),
                }
                let query_token = if mode == "drop_fts_content" {
                    "absent_needle"
                } else {
                    "target"
                };
                let err = db.token_doc_frequency(query_token).expect_err(&format!(
                    "expected lexical error for {mode} (populated={populated})"
                ));
                let msg = format!("{err:#}");
                let matches_expected = match mode {
                    "drop_both" | "drop_fts_content" => msg.contains("no such table"),
                    "drop_fts_only" => msg.contains("no such fts5 table"),
                    "drop_fts_data" | "drop_vocab_and_data" => {
                        msg.contains("malformed")
                            || msg.contains("corruption")
                            || msg.contains("no such table")
                    }
                    "drop_fts_idx" => {
                        msg.contains("malformed")
                            || msg.contains("corruption")
                            || msg.contains("SQL logic error")
                            || msg.contains("no such table")
                    }
                    _ => unreachable!(),
                };
                assert!(
                    matches_expected,
                    "{mode} (populated={populated}): unexpected error {err:#}"
                );
                if mode == "drop_fts_content" {
                    // Matching vocab term on a populated sidecar must also fail shadow validation.
                    let matching_err = db.token_doc_frequency("target").expect_err(&format!(
                        "matching vocab token must still validate _content (populated={populated})"
                    ));
                    assert!(
                        format!("{matching_err:#}").contains("no such table"),
                        "matching token unexpected error (populated={populated}): {matching_err:#}"
                    );
                    assert!(
                        db.probe_bm25("\"absent_needle\"").is_err(),
                        "probe_bm25 must fail when _content is missing (populated={populated})"
                    );
                    assert!(
                        db.search_bm25("\"absent_needle\"", 10, None, None).is_err(),
                        "nonmatching search_bm25 must fail when _content is missing (populated={populated})"
                    );
                    assert!(
                        db.search_bm25_matching("\"absent_needle\"", 10, None, |_| true)
                            .is_err(),
                        "nonmatching search_bm25_matching must fail when _content is missing (populated={populated})"
                    );
                }
            }
        }
    }

    #[test]
    fn search_bm25_matching_preserves_exact_tie_order_without_temp_sorter() {
        let db = Database::open_in_memory().unwrap();
        let embedding = make_embedding(0.2);
        // Identical content produces tied BM25 scores so path/line tie-breaking is exercised.
        for (path, start, end, body) in [
            ("src/b.rs", 20, 25, "NeedleTie common"),
            ("src/a.rs", 10, 15, "NeedleTie common"),
            ("src/a.rs", 2, 8, "NeedleTie common"),
            ("src/a.rs", 2, 5, "NeedleTie common"),
            ("src/c.rs", 1, 2, "NeedleTie NeedleTie NeedleTie"),
            (
                "vendor/x.rs",
                1,
                2,
                "NeedleTie NeedleTie NeedleTie NeedleTie",
            ),
        ] {
            db.insert_chunks(path, "rust", &[(body, start, end, embedding.as_slice())])
                .unwrap();
        }
        let unfiltered = db
            .search_bm25("\"NeedleTie\"", 10, None, Some(&["src/*"]))
            .unwrap();
        let streamed = db
            .search_bm25_matching("\"NeedleTie\"", 10, None, |p| p.starts_with("src/"))
            .unwrap();
        let key = |r: &RawSearchRow| (r.file_path.clone(), r.start_line, r.end_line);
        assert_eq!(
            streamed.iter().map(key).collect::<Vec<_>>(),
            unfiltered.iter().map(key).collect::<Vec<_>>(),
            "streamed top-k heap must match SQL ORDER BY score, file_path, start_line, end_line"
        );
        // Top-3 must keep the highest-scoring row + exact first two ties.
        let top3 = db
            .search_bm25_matching("\"NeedleTie\"", 3, None, |p| p.starts_with("src/"))
            .unwrap();
        assert_eq!(
            top3.iter().map(key).collect::<Vec<_>>(),
            vec![
                ("src/c.rs".to_string(), 1, 2),
                ("src/a.rs".to_string(), 2, 5),
                ("src/a.rs".to_string(), 2, 8),
            ]
        );
        // Confirm the production scan SQL avoids `USE TEMP B-TREE FOR ORDER BY`.
        let fts = crate::schema::fts_table_name(db.chunk_table_name());
        for (lang_count, sql_params) in [
            (0usize, vec!["\"NeedleTie\""]),
            (2usize, vec!["\"NeedleTie\"", "rust", "php"]),
        ] {
            let scan_sql = semantic::bm25_matching_scan_sql(&fts, lang_count);
            let plan: Vec<String> = db
                .conn
                .prepare(&format!("EXPLAIN QUERY PLAN {scan_sql}"))
                .unwrap()
                .query_map(rusqlite::params_from_iter(sql_params), |r| {
                    r.get::<_, String>(3)
                })
                .unwrap()
                .collect::<rusqlite::Result<Vec<_>>>()
                .unwrap();
            assert!(
                plan.iter().all(|detail| !detail.contains("TEMP B-TREE")),
                "production scan SQL (langs={lang_count}) must not use a SQLite temp sorter: {plan:?}"
            );
        }
    }

    #[test]
    fn search_bm25_matching_holds_snapshot_across_scan_and_hydration() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/snapshot";
        let writer = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        let embedding = make_embedding(0.1);
        writer
            .insert_chunks(
                "src/a.rs",
                "rust",
                &[("fn SnapNeedle() {}", 1, 2, embedding.as_slice())],
            )
            .unwrap();
        let reader = Database::open_read_only_for_existing_model(&path, model).unwrap();

        let mut replaced = false;
        let rows = reader
            .search_bm25_matching("\"SnapNeedle\"", 1, None, |file_path| {
                if !replaced {
                    replaced = true;
                    // Concurrently replace `src/a.rs` with `vendor/x.c` on another connection
                    // mid-scan; the reader's pinned snapshot must still hydrate `src/a.rs`.
                    writer.delete_chunks_for_file("src/a.rs").unwrap();
                    writer
                        .insert_chunks(
                            "vendor/x.c",
                            "c",
                            &[("void SnapNeedle() {}", 1, 2, embedding.as_slice())],
                        )
                        .unwrap();
                }
                file_path.starts_with("src/")
            })
            .unwrap();
        assert!(replaced);
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].file_path, "src/a.rs",
            "hydration must read the snapshot row, not a concurrently replaced rowid"
        );
        assert_eq!(rows[0].content, "fn SnapNeedle() {}");
    }

    #[test]
    fn token_doc_frequency_accepts_case_differing_legacy_fts_without_vocab() {
        let db = Database::open_in_memory().unwrap();
        let table = db.chunk_table_name().to_string();
        let fts = crate::schema::fts_table_name(&table);
        let vocab = format!("{fts}_vocab");
        let embedding = make_embedding(0.1);
        db.insert_chunks(
            "src/lib.rs",
            "rust",
            &[("fn target() {}", 1, 1, embedding.as_slice())],
        )
        .unwrap();
        let upper_fts = fts.to_ascii_uppercase();
        assert_ne!(upper_fts, fts);
        db.conn
            .execute_batch(&format!(
                "DROP TABLE \"{}\";
                 DROP TABLE \"{}\";
                 CREATE VIRTUAL TABLE \"{}\" USING fts5(
                     file_path, language, content, start_line UNINDEXED, end_line UNINDEXED
                 );
                 INSERT INTO \"{}\"(file_path, language, content, start_line, end_line)
                 VALUES ('src/lib.rs', 'rust', 'fn target() {{}}', 1, 1);",
                crate::schema::quote_ident(&vocab),
                crate::schema::quote_ident(&fts),
                crate::schema::quote_ident(&upper_fts),
                crate::schema::quote_ident(&upper_fts),
            ))
            .unwrap();

        assert_eq!(db.token_doc_frequency("target").unwrap(), (0, 1));

        // Dropping `_data` under the differently-cased legacy FTS table must still fail.
        let upper_data = format!("{upper_fts}_data");
        db.conn
            .execute_batch(&format!(
                "DROP TABLE \"{}\";",
                crate::schema::quote_ident(&upper_data)
            ))
            .unwrap();
        assert!(db.token_doc_frequency("target").is_err());
    }

    #[test]
    fn open_for_model_repairs_missing_fts_sidecar_from_vec_chunks() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let table;
        {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            table = db.chunk_table_name().to_string();
            let embedding = make_embedding(0.1);
            db.insert_chunks(
                "src/lib.rs",
                "rust",
                &[(
                    "fn target() { let ColdFusion = true; }",
                    1,
                    1,
                    embedding.as_slice(),
                )],
            )
            .unwrap();
            let fts = crate::schema::fts_table_name(&table);
            let sql = format!("DROP TABLE \"{}\"", quote_ident(&fts));
            db.conn.execute(&sql, []).unwrap();
        }

        let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        let rows = db.search_bm25("\"ColdFusion\"", 10, None, None).unwrap();

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].file_path, "src/lib.rs");
    }

    #[test]
    fn semantic_file_hashes_roundtrip_and_delete() {
        let db = Database::open_in_memory().unwrap();
        assert!(db.all_semantic_file_hashes().unwrap().is_empty());

        db.upsert_semantic_file_hash("a.rs", "h1").unwrap();
        db.upsert_semantic_file_hash("b.rs", "h2").unwrap();
        db.upsert_semantic_file_hash("a.rs", "h3").unwrap();

        let hashes = db.all_semantic_file_hashes().unwrap();
        assert_eq!(hashes.get("a.rs").map(String::as_str), Some("h3"));
        assert_eq!(hashes.get("b.rs").map(String::as_str), Some("h2"));

        db.delete_semantic_file_hash("a.rs").unwrap();
        let hashes = db.all_semantic_file_hashes().unwrap();
        assert!(!hashes.contains_key("a.rs"));
        assert!(hashes.contains_key("b.rs"));
    }

    #[test]
    fn semantic_file_hashes_are_scoped_to_chunk_table() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");

        {
            let db = Database::open_for_model(&path, "model/a", DEFAULT_EMBEDDING_DIM).unwrap();
            db.upsert_semantic_file_hash("same.rs", "hash-a").unwrap();
        }
        {
            let db = Database::open_for_model(&path, "model/b", DEFAULT_EMBEDDING_DIM).unwrap();
            assert!(db.all_semantic_file_hashes().unwrap().is_empty());
            db.upsert_semantic_file_hash("same.rs", "hash-b").unwrap();
        }
        {
            let db = Database::open_for_model(&path, "model/a", DEFAULT_EMBEDDING_DIM).unwrap();
            let hashes = db.all_semantic_file_hashes().unwrap();
            assert_eq!(hashes.get("same.rs").map(String::as_str), Some("hash-a"));
        }
    }

    #[test]
    fn semantic_freshness_reports_missing_and_stale_files() {
        let db = Database::open_in_memory().unwrap();
        db.upsert_file(&FileInfo {
            path: "fresh.rs".to_string(),
            language: codesage_protocol::Language::Rust,
            content_hash: "fresh".to_string(),
            is_test: false,
        })
        .unwrap();
        db.upsert_file(&FileInfo {
            path: "stale.rs".to_string(),
            language: codesage_protocol::Language::Rust,
            content_hash: "new".to_string(),
            is_test: false,
        })
        .unwrap();
        db.upsert_file(&FileInfo {
            path: "missing.rs".to_string(),
            language: codesage_protocol::Language::Rust,
            content_hash: "missing".to_string(),
            is_test: false,
        })
        .unwrap();
        db.upsert_semantic_file_hash("fresh.rs", "fresh").unwrap();
        db.upsert_semantic_file_hash("stale.rs", "old").unwrap();

        let freshness = db
            .semantic_freshness()
            .unwrap()
            .expect("active chunk table");

        assert_eq!(freshness.indexed_files, 2);
        assert_eq!(freshness.missing_files, 1);
        assert_eq!(freshness.stale_files, 1);
        assert!(!freshness.is_fresh());
    }

    #[test]
    fn open_for_existing_model_selects_existing_chunk_table_without_creating_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let embedding = vec![0.0; DEFAULT_EMBEDDING_DIM];

        {
            let db = Database::open_for_model(&path, "codesage-test/model", DEFAULT_EMBEDDING_DIM)
                .unwrap();
            db.insert_chunks(
                "src/lib.rs",
                "rust",
                &[("fn target() {}", 1, 1, embedding.as_slice())],
            )
            .unwrap();
        }

        let db = Database::open_for_existing_model(&path, "codesage-test/model").unwrap();
        assert_eq!(db.chunks_for_file("src/lib.rs").unwrap().len(), 1);

        let db = Database::open_for_existing_model(&path, "codesage-test/missing").unwrap();
        assert!(db.chunks_for_file("src/lib.rs").unwrap().is_empty());
        assert_eq!(db.list_vec_tables().unwrap().len(), 1);
    }

    #[test]
    fn open_for_existing_model_requires_exact_model_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let indexed_model = "codesage-test/foo-bar";
        let colliding_model = "codesage-test/foo_bar";
        let table = model_table_name(indexed_model, DEFAULT_EMBEDDING_DIM);

        assert_eq!(
            table,
            model_table_name(colliding_model, DEFAULT_EMBEDDING_DIM),
            "test setup needs sanitized table-name collision"
        );

        Database::open_for_model(&path, indexed_model, DEFAULT_EMBEDDING_DIM).unwrap();

        let db = Database::open_for_existing_model(&path, indexed_model).unwrap();
        assert_eq!(db.chunk_table_name(), table.as_str());

        let db = Database::open_for_existing_model(&path, colliding_model).unwrap();
        assert_eq!(db.chunk_table_name(), "");
    }

    #[test]
    fn open_for_existing_model_ignores_legacy_prefix_collision() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let requested_model = "codesage-test/foo";
        let legacy_model = "codesage-test/foo-bar";
        let legacy_table =
            create_legacy_chunk_table(&path, legacy_model, DEFAULT_EMBEDDING_DIM, true);

        assert!(legacy_table.starts_with(&model_table_prefix(requested_model)));

        let db = Database::open_for_existing_model(&path, requested_model).unwrap();

        assert_eq!(db.chunk_table_name(), "");
    }

    #[test]
    fn open_for_existing_model_rejects_legacy_chunk_table_without_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let table = create_legacy_chunk_table(&path, model, DEFAULT_EMBEDDING_DIM, true);

        let err = match Database::open_for_existing_model(&path, model) {
            Ok(_) => panic!("expected legacy metadata error"),
            Err(err) => err,
        };

        assert!(
            err.to_string()
                .contains("lack exact semantic model metadata"),
            "unexpected error: {err:#}"
        );
        assert!(
            err.to_string().contains(&table),
            "error should name legacy table {table}: {err:#}"
        );
    }

    #[test]
    fn open_for_model_rejects_populated_legacy_chunk_table_without_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        create_legacy_chunk_table(&path, model, DEFAULT_EMBEDDING_DIM, true);

        let err = match Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM) {
            Ok(_) => panic!("expected populated legacy table error"),
            Err(err) => err,
        };

        assert!(
            err.to_string()
                .contains("has no exact semantic model metadata"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn open_for_model_rebuild_replaces_populated_legacy_chunk_table_without_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let table = create_legacy_chunk_table(&path, model, DEFAULT_EMBEDDING_DIM, true);

        let db = Database::open_for_model_rebuild(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();

        assert_eq!(db.chunk_table_name(), table.as_str());
        assert_eq!(db.chunk_count().unwrap(), 0);
        drop(db);

        let db = Database::open_for_existing_model(&path, model).unwrap();
        assert_eq!(db.chunk_table_name(), table.as_str());
    }

    #[test]
    fn open_for_model_rebuild_preserves_compatible_metadata_table() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        let embedding = make_embedding(0.1);

        {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            db.insert_chunks(
                "src/lib.rs",
                "rust",
                &[("fn target() {}", 1, 1, embedding.as_slice())],
            )
            .unwrap();
        }

        let db = Database::open_for_model_rebuild(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();

        assert_eq!(db.chunk_count().unwrap(), 1);
    }

    #[test]
    fn open_for_model_rejects_sanitized_model_table_collision() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let indexed_model = "codesage-test/foo-bar";
        let colliding_model = "codesage-test/foo_bar";

        Database::open_for_model(&path, indexed_model, DEFAULT_EMBEDDING_DIM).unwrap();
        let err = match Database::open_for_model(&path, colliding_model, DEFAULT_EMBEDDING_DIM) {
            Ok(_) => panic!("expected sanitized model table collision error"),
            Err(err) => err,
        };

        assert!(
            err.to_string().contains("already recorded for model"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn open_for_model_rejects_case_only_model_table_collision() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let indexed_model = "codesage-test/Foo";
        let colliding_model = "codesage-test/foo";

        Database::open_for_model(&path, indexed_model, DEFAULT_EMBEDDING_DIM).unwrap();
        let err = match Database::open_for_model(&path, colliding_model, DEFAULT_EMBEDDING_DIM) {
            Ok(_) => panic!("expected case-only model table collision error"),
            Err(err) => err,
        };

        assert!(
            err.to_string().contains("already recorded for model"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn open_for_existing_model_rejects_ambiguous_chunk_tables() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";

        Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
        Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM + 1).unwrap();

        let err = match Database::open_for_existing_model(&path, model) {
            Ok(_) => panic!("expected ambiguous chunk table error"),
            Err(err) => err,
        };

        assert!(
            err.to_string()
                .contains("multiple chunk tables recorded for model"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn drop_vec_table_removes_model_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";

        {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            let table = db.chunk_table_name().to_string();
            db.drop_vec_table(&table).unwrap();
        }

        let db = Database::open_for_existing_model(&path, model).unwrap();
        assert_eq!(db.chunk_table_name(), "");
    }

    #[cfg(unix)]
    #[test]
    fn open_hardens_codesage_directory_and_db_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let codesage = dir.path().join(".codesage");
        std::fs::create_dir_all(&codesage).unwrap();
        std::fs::set_permissions(&codesage, std::fs::Permissions::from_mode(0o755)).unwrap();
        let path = codesage.join("index.db");

        Database::open(&path).unwrap();

        let dir_mode = std::fs::metadata(&codesage).unwrap().permissions().mode() & 0o777;
        let db_mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(db_mode, 0o600);
    }

    #[cfg(unix)]
    #[test]
    fn open_refuses_a_symlinked_index_db() {
        let dir = tempfile::tempdir().unwrap();
        let victim = dir.path().join("victim.txt");
        std::fs::write(&victim, b"victim contents").unwrap();
        let cs = dir.path().join(".codesage");
        std::fs::create_dir_all(&cs).unwrap();
        let db_path = cs.join("index.db");
        std::os::unix::fs::symlink(&victim, &db_path).unwrap();

        for err in [
            Database::open(&db_path).err(),
            Database::open_existing(&db_path).err(),
            Database::open_read_only(&db_path).err(),
        ] {
            let err = err.expect("expected a symlink refusal");
            assert!(
                err.to_string().contains("is a symlink"),
                "unexpected error: {err:#}"
            );
        }
        assert_eq!(std::fs::read(&victim).unwrap(), b"victim contents");
    }

    #[cfg(unix)]
    #[test]
    fn open_does_not_materialize_a_db_through_a_dangling_symlink() {
        // `!path.exists()` is follow-semantics, so a dangling symlink reads as
        // "missing"; the create must still refuse it.
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("outside.db");
        let cs = dir.path().join(".codesage");
        std::fs::create_dir_all(&cs).unwrap();
        let db_path = cs.join("index.db");
        std::os::unix::fs::symlink(&target, &db_path).unwrap();

        assert!(Database::open(&db_path).is_err());
        assert!(
            !target.exists(),
            "the database was materialized at the symlink's target"
        );

        // `open_connection` refuses before `create_private_db_file` runs, so
        // exercise the O_NOFOLLOW pre-create directly too. Otherwise
        // reverting that flag alone would leave this test green.
        assert!(create_private_db_file(&db_path).is_err());
        assert!(!target.exists(), "the pre-create followed the symlink");
    }

    #[cfg(unix)]
    #[test]
    fn harden_does_not_chmod_through_symlinked_sidecars() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let victim = dir.path().join("victim.sh");
        std::fs::write(&victim, b"#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&victim, std::fs::Permissions::from_mode(0o755)).unwrap();

        let cs = dir.path().join(".codesage");
        std::fs::create_dir_all(&cs).unwrap();
        let db_path = cs.join("index.db");
        std::os::unix::fs::symlink(&victim, cs.join("index.db-wal")).unwrap();
        std::os::unix::fs::symlink(&victim, cs.join("index.db-shm")).unwrap();

        // SQLite opens `-wal`/`-shm` with its own O_NOFOLLOW, so the connection
        // itself fails here; the harden step runs first either way, and it is
        // the permission change that must not land.
        let _ = Database::open(&db_path);

        let mode = std::fs::metadata(&victim).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o755, "chmod followed the sidecar symlink");
    }

    #[cfg(unix)]
    #[test]
    fn harden_does_not_chmod_through_a_symlinked_codesage_dir() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let victim_dir = dir.path().join("victim_dir");
        std::fs::create_dir(&victim_dir).unwrap();
        std::fs::set_permissions(&victim_dir, std::fs::Permissions::from_mode(0o755)).unwrap();

        let project = dir.path().join("project");
        std::fs::create_dir(&project).unwrap();
        std::os::unix::fs::symlink(&victim_dir, project.join(".codesage")).unwrap();

        let db_path = project.join(".codesage").join("index.db");
        let err = match Database::open(&db_path) {
            Ok(_) => panic!("expected a symlink refusal"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("is a symlink"),
            "unexpected error: {err:#}"
        );

        // The refusal happens before hardening, so call hardening directly as
        // well: reverting its lstat alone must still turn this test red.
        harden_db_path_permissions(&db_path).unwrap();

        let mode = std::fs::metadata(&victim_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o755, "chmod followed the .codesage symlink");
    }

    #[cfg(unix)]
    #[test]
    fn harden_tolerates_wal_sidecars_removed_by_another_process() {
        use std::sync::atomic::AtomicBool;

        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("index.db");
        std::fs::write(&db_path, b"").unwrap();

        for suffix in ["wal", "shm"] {
            let sidecar = dir.path().join(format!("index.db-{suffix}"));
            let stop = AtomicBool::new(false);
            let (seen, failure) = std::thread::scope(|scope| {
                scope.spawn(|| {
                    while !stop.load(Ordering::Relaxed) {
                        std::fs::write(&sidecar, b"").unwrap();
                        std::fs::remove_file(&sidecar).unwrap();
                    }
                });
                let mut seen = 0;
                let mut failure = None;
                for _ in 0..20_000 {
                    seen += usize::from(sidecar.exists());
                    failure = harden_db_path_permissions(&db_path).err();
                    if failure.is_some() {
                        break;
                    }
                }
                stop.store(true, Ordering::Relaxed);
                (seen, failure)
            });
            if let Some(err) = failure {
                panic!("a vanished -{suffix} failed the open: {err:#}");
            }
            assert!(seen > 0, "-{suffix} was never present");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn harden_reports_permission_changes_the_system_refuses() {
        // A regular file of ours whose mode not even root can change.
        let err = harden_db_path_permissions(Path::new("/proc/self/status")).unwrap_err();
        let kind = err.downcast_ref::<std::io::Error>().map(|e| e.kind());
        assert_eq!(kind, Some(std::io::ErrorKind::PermissionDenied));
    }

    #[test]
    fn open_existing_refuses_to_create_missing_db() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");

        let err = match Database::open_existing(&path) {
            Ok(_) => panic!("expected missing-db error"),
            Err(err) => err,
        };

        assert!(
            err.to_string().contains("not onboarded"),
            "unexpected error: {err:#}"
        );
        assert!(
            !path.exists(),
            "a read-path open must not create the database file"
        );
    }

    #[test]
    fn open_existing_opens_an_already_created_db() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        Database::open(&path).unwrap();

        let db = Database::open_existing(&path).unwrap();

        assert_eq!(db.file_count().unwrap(), 0);
    }

    #[test]
    fn open_for_model_existing_refuses_to_create_missing_db() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");

        let err = match Database::open_for_model_existing(
            &path,
            "codesage-test/model",
            DEFAULT_EMBEDDING_DIM,
        ) {
            Ok(_) => panic!("expected missing-db error"),
            Err(err) => err,
        };

        assert!(
            err.to_string().contains("not onboarded"),
            "unexpected error: {err:#}"
        );
        assert!(
            !path.exists(),
            "a read-path open must not create the database file"
        );
    }

    #[test]
    fn open_for_model_existing_reads_chunks_from_an_existing_db() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/model";
        {
            let db = Database::open_for_model(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();
            let embedding = make_embedding(0.1);
            db.insert_chunks(
                "src/lib.rs",
                "rust",
                &[("fn target() {}", 1, 1, embedding.as_slice())],
            )
            .unwrap();
        }

        let db = Database::open_for_model_existing(&path, model, DEFAULT_EMBEDDING_DIM).unwrap();

        assert_eq!(db.chunks_for_file("src/lib.rs").unwrap().len(), 1);
    }

    #[test]
    fn open_for_existing_model_refuses_to_create_missing_db() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");

        let err = match Database::open_for_existing_model(&path, "codesage-test/model") {
            Ok(_) => panic!("expected missing-db error"),
            Err(err) => err,
        };

        assert!(
            err.to_string().contains("not onboarded"),
            "unexpected error: {err:#}"
        );
        assert!(
            !path.exists(),
            "a read-path open must not create the database file"
        );
    }

    #[test]
    fn open_read_only_for_model_selects_exact_dimension_when_multiple_exist() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/multi-dim";

        {
            let db2 = Database::open_for_model(&path, model, 2).unwrap();
            db2.insert_chunks("a.rs", "rust", &[("dim-2", 1, 1, &[0.5, 0.5])])
                .unwrap();
            db2.record_semantic_fingerprint("fp-dim2").unwrap();
        }
        {
            let db4 = Database::open_for_model(&path, model, 4).unwrap();
            db4.insert_chunks("b.rs", "rust", &[("dim-4", 1, 1, &[0.25; 4])])
                .unwrap();
            db4.record_semantic_fingerprint("fp-dim4").unwrap();
        }

        // Model-only open refuses because two dimensions exist; exact (model, dim) selects cleanly.
        assert!(Database::open_read_only_for_existing_model(&path, model).is_err());

        let ro4 = Database::open_read_only_for_model(&path, model, 4).unwrap();
        assert_eq!(ro4.chunk_table_name(), model_table_name(model, 4));
        assert_eq!(
            ro4.semantic_fingerprint().unwrap().as_deref(),
            Some("fp-dim4")
        );
        assert_eq!(ro4.chunks_for_file("b.rs").unwrap().len(), 1);

        let ro2 = Database::open_read_only_for_model(&path, model, 2).unwrap();
        assert_eq!(ro2.chunk_table_name(), model_table_name(model, 2));
        assert_eq!(
            ro2.semantic_fingerprint().unwrap().as_deref(),
            Some("fp-dim2")
        );

        // An unindexed dimension returns an empty chunk_table without creating one.
        let ro8 = Database::open_read_only_for_model(&path, model, 8).unwrap();
        assert!(ro8.chunk_table_name().is_empty());
        assert_eq!(ro8.semantic_fingerprint().unwrap(), None);
    }

    #[test]
    fn open_read_only_for_model_limits_legacy_refusal_to_requested_dimension() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/legacy-dim";

        {
            let db = Database::open_for_model(&path, model, 384).unwrap();
            let embedding = vec![0.1f32; 384];
            db.insert_chunks("a.rs", "rust", &[("fn a() {}", 1, 1, &embedding)])
                .unwrap();
            // Simulate a legacy unrecorded table for dim 384 while `semantic_models` exists.
            db.execute_raw_for_tests("DELETE FROM semantic_models;")
                .unwrap();
        }

        // Requesting another dimension (768) returns an empty handle so callers report
        // `StaleSemanticTable` instead of failing on an unrelated legacy dimension.
        let ro768 = Database::open_read_only_for_model(&path, model, 768).unwrap();
        assert!(ro768.chunk_table_name().is_empty());
        drop(ro768);

        // Requesting the legacy dimension itself still refuses with rebuild guidance.
        let err384 = match Database::open_read_only_for_model(&path, model, 384) {
            Ok(_) => panic!("legacy dim-384 table must be refused when dim 384 is requested"),
            Err(err) => err,
        };
        assert!(
            err384.to_string().contains("codesage index --full"),
            "{err384:#}"
        );

        // Same behavior when `semantic_models` table itself is absent.
        {
            let db = Database::open_existing(&path).unwrap();
            db.execute_raw_for_tests("DROP TABLE semantic_models;")
                .unwrap();
        }
        let ro768_no_reg = Database::open_read_only_for_model(&path, model, 768).unwrap();
        assert!(ro768_no_reg.chunk_table_name().is_empty());
        let err384_no_reg = match Database::open_read_only_for_model(&path, model, 384) {
            Ok(_) => panic!("legacy dim-384 table without registry must be refused for dim 384"),
            Err(err) => err,
        };
        assert!(
            err384_no_reg.to_string().contains("codesage index --full"),
            "{err384_no_reg:#}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_file_identity_checks_both_device_and_inode_on_actual_handle() {
        use std::os::unix::fs::MetadataExt;

        let dir = tempfile::tempdir().unwrap();
        let path_a = dir.path().join("index.db");
        let path_b = dir.path().join("index-b.db");
        let saved_a = dir.path().join("index-a-saved.db");
        drop(Database::open(&path_a).unwrap());
        drop(Database::open(&path_b).unwrap());

        let meta_a = std::fs::metadata(&path_a).unwrap();
        let meta_b = std::fs::metadata(&path_b).unwrap();
        assert_ne!((meta_a.dev(), meta_a.ino()), (meta_b.dev(), meta_b.ino()));

        for db in [
            Database::open_read_only(&path_a).unwrap(),
            Database::open_existing(&path_a).unwrap(),
        ] {
            assert_eq!(db.open_file_identity(), Some((meta_a.dev(), meta_a.ino())));
            assert!(
                db.matches_open_file_identity(&path_a, meta_a.dev(), meta_a.ino())
                    .unwrap()
            );
            assert!(
                !db.matches_open_file_identity(&path_a, meta_a.dev() ^ 1, meta_a.ino())
                    .unwrap(),
                "mismatched st_dev with identical st_ino must be rejected"
            );
            assert!(
                !db.matches_open_file_identity(&path_a, meta_a.dev(), meta_a.ino() ^ 1)
                    .unwrap(),
                "mismatched st_ino with identical st_dev must be rejected"
            );
        }

        // Open B while it sits at `path_a`, then restore A to `path_a`. The handle's
        // captured open-fd identity still belongs to B, so verifying against A fails.
        std::fs::rename(&path_a, &saved_a).unwrap();
        std::fs::rename(&path_b, &path_a).unwrap();
        let db_on_b = Database::open_read_only(&path_a).unwrap();
        assert_eq!(
            db_on_b.open_file_identity(),
            Some((meta_b.dev(), meta_b.ino()))
        );
        std::fs::rename(&path_a, &path_b).unwrap();
        std::fs::rename(&saved_a, &path_a).unwrap();
        assert!(
            !db_on_b
                .matches_open_file_identity(&path_a, meta_a.dev(), meta_a.ino())
                .unwrap(),
            "handle opened on B must not attest as A after A is restored"
        );

        // Raw connections (like overview_cache Observer) also expose their exact `main`
        // descriptor identity immediately after `Connection::open_with_flags`, while
        // in-memory connections return `None`.
        let raw = rusqlite::Connection::open_with_flags(
            &path_a,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .unwrap();
        assert_eq!(
            connection_open_file_identity(&raw),
            Some((meta_a.dev(), meta_a.ino()))
        );
        let mem = Database::open_in_memory().unwrap();
        assert_eq!(mem.open_file_identity(), None);
    }

    #[test]
    fn semantic_attestation_handles_pre_0016_schema_without_artifact_columns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let model = "codesage-test/pre-0016";
        {
            let db = Database::open_for_model(&path, model, 4).unwrap();
            let table = db.chunk_table_name().to_string();
            db.execute_raw_for_tests(&format!(
                "DROP TABLE semantic_models;
                 CREATE TABLE semantic_models (
                     chunk_table TEXT PRIMARY KEY,
                     model TEXT NOT NULL,
                     dim INTEGER NOT NULL,
                     indexed_at INTEGER NOT NULL,
                     fingerprint TEXT
                 );
                 INSERT INTO semantic_models (chunk_table, model, dim, indexed_at, fingerprint)
                 VALUES ('{table}', '{model}', 4, 100, 'fp-legacy-0015');"
            ))
            .unwrap();
        }

        let ro = Database::open_read_only_for_model(&path, model, 4).unwrap();
        assert_eq!(
            ro.semantic_fingerprint().unwrap().as_deref(),
            Some("fp-legacy-0015")
        );
        assert_eq!(
            ro.semantic_attestation().unwrap(),
            Some(SemanticAttestation {
                fingerprint: "fp-legacy-0015".to_string(),
                artifact_digest: None,
                artifact_stat_key: None,
            })
        );
    }

    #[test]
    fn execute_batch_rolls_back_on_closure_error() {
        let db = Database::open_in_memory().unwrap();

        let err = db
            .execute_batch(|db| {
                db.upsert_file(&make_file("rollback.php"))?;
                anyhow::bail!("closure boom")
            })
            .unwrap_err();

        assert!(
            err.to_string().contains("closure boom"),
            "caller must see the closure's own error: {err:#}"
        );
        assert_eq!(
            db.file_count().unwrap(),
            0,
            "a failed batch must roll back its writes"
        );
    }

    #[test]
    fn execute_batch_failure_leaves_connection_usable() {
        let db = Database::open_in_memory().unwrap();

        let _ = db.execute_batch(|db| {
            db.upsert_file(&make_file("first.php"))?;
            anyhow::bail!("boom")
        });

        db.execute_batch(|db| {
            db.upsert_file(&make_file("second.php"))?;
            Ok(())
        })
        .expect("connection must not be stuck mid-transaction after a failed batch");

        assert_eq!(db.file_count().unwrap(), 1);
        assert_eq!(
            db.get_file_hash("second.php").unwrap().as_deref(),
            Some("abc123"),
            "the follow-up batch's write must be committed"
        );
    }

    #[test]
    fn structural_index_state_treats_empty_sha_as_absent() {
        let db = Database::open_in_memory().unwrap();
        db.conn
            .execute(
                "INSERT INTO structural_index_state (id, last_sha, last_indexed_at)
                 VALUES (1, '', 0)",
                [],
            )
            .unwrap();
        assert!(db.get_structural_index_state().unwrap().is_none());
    }

    #[test]
    fn open_with_fingerprint_refuses_stale_vectors_deny_by_default() {
        use crate::schema::FtsSidecarHealth;

        const MODEL: &str = "fp/compat-model";
        const DIM: usize = 2;
        const CURRENT: &str = "v9;model=fp/compat-model;dim=2;pool=mean";
        const OTHER: &str = "v9;model=fp/compat-model;dim=2;pool=cls";
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let chunk = |db: &Database| {
            db.insert_chunks("a.rs", "rust", &[("fn one() {}", 1, 3, &[0.0, 0.0])])
                .unwrap();
        };

        {
            let db = Database::open_for_model(&path, MODEL, DIM).unwrap();
            chunk(&db);
            db.record_semantic_fingerprint(CURRENT).unwrap();
        }
        Database::open_for_model_with_fingerprint(&path, MODEL, DIM, CURRENT).unwrap();
        let err = match Database::open_for_model_with_fingerprint(&path, MODEL, DIM, OTHER) {
            Ok(_) => panic!("another setup's vectors must not open as current"),
            Err(err) => err,
        };
        let stale = err
            .downcast_ref::<StaleSemanticFingerprint>()
            .expect("typed refusal for exit-status mapping");
        assert_eq!(stale.stored.as_deref(), Some(CURRENT));
        assert_eq!(stale.expected, OTHER);
        assert!(err.to_string().contains("codesage index --full"), "{err}");

        // Same gate on an existing handle: readers that opened before they
        // knew the configured setup check before serving.
        let db = Database::open_for_model_existing(&path, MODEL, DIM).unwrap();
        db.require_semantic_fingerprint(CURRENT).unwrap();
        let err = db.require_semantic_fingerprint(OTHER).unwrap_err();
        assert!(err.to_string().contains("different setup"), "{err}");
        assert!(db.require_semantic_fingerprint("").is_err());
        assert_eq!(db.fts_health().unwrap(), FtsSidecarHealth::InSync);
    }

    #[test]
    fn open_with_fingerprint_refuses_unrecorded_populated_table_but_allows_empty() {
        const MODEL: &str = "fp/unrecorded-model";
        const DIM: usize = 2;
        let dir = tempfile::tempdir().unwrap();
        let populated = dir.path().join("populated.db");
        let empty = dir.path().join("empty.db");

        {
            let db = Database::open_for_model(&populated, MODEL, DIM).unwrap();
            db.insert_chunks("a.rs", "rust", &[("fn one() {}", 1, 3, &[0.0, 0.0])])
                .unwrap();
            assert_eq!(db.semantic_fingerprint().unwrap(), None);
        }
        let err = match Database::open_for_model_with_fingerprint(
            &populated,
            MODEL,
            DIM,
            "v1;anything",
        ) {
            Ok(_) => panic!("unrecorded vectors must not open as current"),
            Err(err) => err,
        };
        assert!(
            err.downcast_ref::<StaleSemanticFingerprint>()
                .is_some_and(|stale| stale.stored.is_none()),
            "{err}"
        );

        // An empty table has no vectors to vouch for: the indexing pass that
        // opens it is what will populate and attest it.
        drop(Database::open_for_model(&empty, MODEL, DIM).unwrap());
        Database::open_for_model_with_fingerprint(&empty, MODEL, DIM, "v1;anything").unwrap();
    }

    #[test]
    fn migration_free_read_opens_survive_a_breaking_registry_row() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        {
            let db =
                Database::open_for_model(&path, "fp/read-model", DEFAULT_EMBEDDING_DIM).unwrap();
            db.upsert_file(&make_file("app/Svc.php")).unwrap();
            // Populated but never attested: the fingerprint check must refuse
            // it even though the migration-free open itself succeeds.
            db.insert_chunks(
                "app/Svc.php",
                "php",
                &[("svc", 1, 3, &vec![0.0; DEFAULT_EMBEDDING_DIM])],
            )
            .unwrap();
            db.conn
                .execute(
                    "INSERT INTO schema_migrations (name) VALUES ('breaking_9999_future')",
                    [],
                )
                .unwrap();
        }
        let err = match Database::open_existing(&path) {
            Ok(_) => panic!("a breaking registry row must refuse the migrating open"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("too old to open"), "{err}");

        let ro = Database::open_existing_read(&path).unwrap();
        assert!(ro.file_id_for_path("app/Svc.php").unwrap().is_some());
        let model_db = Database::open_for_existing_model(&path, "fp/read-model").unwrap();
        assert!(!model_db.chunk_table_name().is_empty());
        model_db
            .require_semantic_fingerprint("v1;whatever")
            .expect_err("unattested table still refuses a fingerprint check");
    }

    #[test]
    fn read_open_skips_fts_repair_but_reports_health_until_explicit_repair() {
        use crate::schema::{FtsSidecarHealth, fts_table_name};

        const MODEL: &str = "fp/fts-model";
        const DIM: usize = 2;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let diverge = |db: &Database| {
            let fts = fts_table_name(db.chunk_table_name());
            db.conn
                .execute(&format!("DELETE FROM \"{}\"", fts.replace('"', "\"\"")), [])
                .unwrap();
        };

        let db = Database::open_for_model(&path, MODEL, DIM).unwrap();
        db.insert_chunks("a.rs", "rust", &[("fn one() {}", 1, 3, &[0.0, 0.0])])
            .unwrap();
        diverge(&db);
        drop(db);

        let db = Database::open_for_model_existing(&path, MODEL, DIM).unwrap();
        assert!(
            matches!(db.fts_health().unwrap(), FtsSidecarHealth::Diverged { .. }),
            "read open must report divergence, not repair it"
        );
        assert_eq!(db.chunk_count().unwrap(), 1);
        db.repair_fts_sidecar().unwrap();
        assert_eq!(db.fts_health().unwrap(), FtsSidecarHealth::InSync);
        assert!(db.repair_fts_sidecar().is_ok(), "repair is idempotent");

        diverge(&db);
        drop(db);
        let db = Database::open_for_model(&path, MODEL, DIM).unwrap();
        assert_eq!(db.fts_health().unwrap(), FtsSidecarHealth::InSync);
    }
}
