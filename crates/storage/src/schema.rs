use std::sync::Once;

use rusqlite::{Connection, OptionalExtension};

pub(crate) const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    language TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    indexed_at INTEGER NOT NULL DEFAULT (unixepoch()),
    -- Unix epoch of the last trust-boundary derivation, or 0 when never
    -- derived. Lets the targeted backfill distinguish "rule-clean empty
    -- set" from "never-derived empty set"; updated by every
    -- `replace_file_trust_boundaries` call.
    boundaries_derived_at INTEGER NOT NULL DEFAULT 0,
    interpretation TEXT,
    is_test INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS symbols (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    col_start INTEGER NOT NULL,
    col_end INTEGER NOT NULL,
    rationale TEXT NOT NULL DEFAULT '[]',
    visibility TEXT,
    signature TEXT,
    arity TEXT,
    parameters TEXT,
    return_type TEXT,
    is_test INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_qualified ON symbols(qualified_name);
CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file_id);
-- The per-reference `is_test` derivation looks up the enclosing definition by
-- (file, qualified name); without this pair the whole-index import sweep pays a
-- scan per row.
CREATE INDEX IF NOT EXISTS idx_symbols_file_qualified ON symbols(file_id, qualified_name);

-- One MinHash fingerprint per function/method definition, for near-clone
-- (SIMILAR_TO) detection. `fp` is 64 little-endian u64 (512 bytes). Rebuilt
-- per file on reindex, same lifecycle as `symbols`.
CREATE TABLE IF NOT EXISTS symbol_fingerprints (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    leaf_count INTEGER NOT NULL,
    fp BLOB NOT NULL CHECK (length(fp) = 512)
);

CREATE INDEX IF NOT EXISTS idx_symfp_file ON symbol_fingerprints(file_id);
CREATE INDEX IF NOT EXISTS idx_symfp_name ON symbol_fingerprints(name);

CREATE TABLE IF NOT EXISTS refs (
    id INTEGER PRIMARY KEY,
    from_file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    from_symbol TEXT,
    to_name TEXT NOT NULL,
    to_name_tail TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL,
    line INTEGER NOT NULL,
    col INTEGER NOT NULL,
    lazy INTEGER NOT NULL DEFAULT 0,
    macro_mask INTEGER
);

CREATE INDEX IF NOT EXISTS idx_refs_to_name ON refs(to_name);
CREATE INDEX IF NOT EXISTS idx_refs_from_file ON refs(from_file_id);

CREATE TABLE IF NOT EXISTS git_files (
    path TEXT PRIMARY KEY,
    churn_score REAL NOT NULL DEFAULT 0,
    fix_count INTEGER NOT NULL DEFAULT 0,
    total_commits INTEGER NOT NULL DEFAULT 0,
    last_commit_at INTEGER,
    indexed_at INTEGER NOT NULL DEFAULT (unixepoch())
);

-- Covers `ORDER BY churn_score DESC, path LIMIT ?` as a streaming scan. The
-- `path` term is what makes the top-N deterministic when churn scores tie
-- (common: every file with one commit at the same time decays identically);
-- carrying it in the index keeps SQLite from falling back to a full scan plus
-- a temp b-tree sorter to satisfy it.
CREATE INDEX IF NOT EXISTS idx_git_files_churn ON git_files(churn_score DESC, path);

CREATE TABLE IF NOT EXISTS git_co_changes (
    file_a TEXT NOT NULL,
    file_b TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 0,
    count INTEGER NOT NULL DEFAULT 0,
    last_observed_at INTEGER,
    first_observed_at INTEGER,
    window_mask INTEGER NOT NULL DEFAULT 0,
    windows INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (file_a, file_b)
);

CREATE INDEX IF NOT EXISTS idx_git_co_changes_file_a ON git_co_changes(file_a, weight DESC);
CREATE INDEX IF NOT EXISTS idx_git_co_changes_file_b ON git_co_changes(file_b, weight DESC);

CREATE TABLE IF NOT EXISTS git_index_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    last_sha TEXT,
    last_indexed_at INTEGER,
    exclude_fingerprint TEXT
);

CREATE TABLE IF NOT EXISTS structural_index_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    last_sha TEXT,
    last_indexed_at INTEGER
);

CREATE TABLE IF NOT EXISTS semantic_files (
    chunk_table TEXT NOT NULL,
    path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    indexed_at INTEGER NOT NULL DEFAULT (unixepoch()),
    PRIMARY KEY (chunk_table, path)
);

CREATE INDEX IF NOT EXISTS idx_semantic_files_path ON semantic_files(path);

CREATE TABLE IF NOT EXISTS semantic_models (
    chunk_table TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    indexed_at INTEGER NOT NULL DEFAULT (unixepoch()),
    fingerprint TEXT,
    artifact_digest TEXT,
    artifact_stat_key TEXT
);

CREATE INDEX IF NOT EXISTS idx_semantic_models_model ON semantic_models(model);

CREATE TABLE IF NOT EXISTS file_trust_boundaries (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    boundary TEXT NOT NULL,
    PRIMARY KEY (file_id, boundary)
);

CREATE INDEX IF NOT EXISTS idx_file_trust_boundaries_boundary
    ON file_trust_boundaries(boundary);

CREATE TABLE IF NOT EXISTS features (
    feature_id    TEXT PRIMARY KEY,
    title         TEXT NOT NULL,
    summary       TEXT NOT NULL,
    kind          TEXT NOT NULL,
    source        TEXT NOT NULL,
    confidence    TEXT NOT NULL,
    entry_path    TEXT NOT NULL,
    entry_symbol  TEXT,
    entry_route   TEXT,
    entry_command TEXT,
    language      TEXT NOT NULL,
    tags          TEXT NOT NULL DEFAULT '[]',
    created_at    INTEGER NOT NULL DEFAULT (unixepoch()),
    updated_at    INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE INDEX IF NOT EXISTS idx_features_kind     ON features(kind);
CREATE INDEX IF NOT EXISTS idx_features_language ON features(language);
CREATE INDEX IF NOT EXISTS idx_features_source   ON features(source);

CREATE TABLE IF NOT EXISTS feature_files (
    feature_id TEXT NOT NULL REFERENCES features(feature_id) ON DELETE CASCADE,
    path       TEXT NOT NULL,
    role       TEXT NOT NULL,
    reason     TEXT,
    PRIMARY KEY (feature_id, path, role)
);

CREATE INDEX IF NOT EXISTS idx_feature_files_path ON feature_files(path);

CREATE TABLE IF NOT EXISTS feature_trust_boundaries (
    feature_id TEXT NOT NULL REFERENCES features(feature_id) ON DELETE CASCADE,
    boundary   TEXT NOT NULL,
    PRIMARY KEY (feature_id, boundary)
);
"#;

pub(crate) fn semantic_schema(table_name: &str, dim: usize) -> String {
    // Legacy registry names need quoting even when generated names are sanitized.
    let table = quote_ident(table_name);
    format!(
        "CREATE VIRTUAL TABLE IF NOT EXISTS \"{table}\" USING vec0(\
         id INTEGER PRIMARY KEY, \
         +file_path TEXT, \
         language TEXT partition key, \
         +content TEXT, \
         +start_line INTEGER, \
         +end_line INTEGER, \
         embedding float[{dim}]);"
    )
}

pub fn fts_table_name(chunk_table: &str) -> String {
    format!("{chunk_table}_fts")
}

/// DDL for the FTS5 sidecar. `tokenchars '_'` keeps identifiers like
/// `doc_cfg`, `mb_convert_case`, `moduleref` intact instead of splitting
/// them into half-useful tokens. No Porter stemmer: code identifiers match
/// verbatim, not as English.
pub(crate) fn fts_schema(table_name: &str) -> String {
    let table = quote_ident(table_name);
    format!(
        "CREATE VIRTUAL TABLE IF NOT EXISTS \"{table}\" USING fts5(\
         content, \
         file_path UNINDEXED, \
         language UNINDEXED, \
         start_line UNINDEXED, \
         end_line UNINDEXED, \
         tokenize = \"unicode61 remove_diacritics 1 tokenchars '_'\");"
    )
}

pub(crate) fn fts_vocab_schema(fts_table_name: &str) -> String {
    let vocab_table = format!("{fts_table_name}_vocab");
    format!(
        "CREATE VIRTUAL TABLE IF NOT EXISTS \"{}\" USING fts5vocab(\"{}\", row);",
        quote_ident(&vocab_table),
        quote_ident(fts_table_name)
    )
}

pub(crate) fn quote_ident(identifier: &str) -> String {
    identifier.replace('"', "\"\"")
}

fn table_row_count(conn: &Connection, table_name: &str) -> rusqlite::Result<i64> {
    let sql = format!("SELECT COUNT(*) FROM \"{}\"", quote_ident(table_name));
    conn.query_row(&sql, [], |row| row.get(0))
}

fn fts_rowids_match(
    conn: &Connection,
    chunk_table: &str,
    fts_table: &str,
) -> rusqlite::Result<bool> {
    // Only called once the counts are equal. Both rowid sets are unique, so
    // every chunk id having an FTS row proves the sets are equal; the reverse
    // anti-join would probe the vec0 table once per FTS row (tens of seconds
    // on a large index) and adds nothing.
    let chunk = quote_ident(chunk_table);
    let fts = quote_ident(fts_table);
    let sql = format!(
        "SELECT NOT EXISTS (
            SELECT 1 FROM \"{chunk}\" AS c
            WHERE NOT EXISTS (SELECT 1 FROM \"{fts}\" AS f WHERE f.rowid = c.id)
         )",
    );
    conn.query_row(&sql, [], |row| row.get::<_, bool>(0))
}

/// Whether the FTS5 sidecar mirrors its chunk table. Returned by the
/// read-path health probe ([`fts_sidecar_health`]) so diagnostics can report
/// divergence without paying for a repair, and by the capped repair when the
/// table is over the row cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FtsSidecarHealth {
    /// Rowids match the chunk table on the normal health path.
    InSync,
    /// The sidecar diverges; `chunk_rows` / `fts_rows` are the two counts so
    /// a diagnostic can say how far apart they are.
    Diverged { chunk_rows: i64, fts_rows: i64 },
}

/// What a bounded FTS repair did. [`FtsRepairOutcome::SkippedOverCap`] is the
/// health signal for a diverged table too large to rebuild synchronously on
/// open: the caller logs it and carries on with a degraded BM25 sidecar
/// rather than stalling startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FtsRepairOutcome {
    /// The sidecar already mirrored the chunk table; nothing was rewritten.
    InSync,
    /// The sidecar was rebuilt from the chunk table; `rows` is the chunk
    /// count that was copied.
    Repaired { rows: i64 },
    /// The sidecar diverges but the chunk table holds more than `max_rows`
    /// rows, so no rebuild ran. Repair explicitly off the open path (see
    /// [`Database::repair_fts_sidecar`]).
    SkippedOverCap { chunk_rows: i64 },
}

/// Cap synchronous FTS rewrites at open; larger tables require explicit repair.
pub const FTS_REPAIR_ROW_CAP: i64 = 100_000;

fn fts_sidecar_counts(
    conn: &Connection,
    chunk_table: &str,
    fts_table: &str,
) -> rusqlite::Result<(i64, i64, bool)> {
    let chunk_count = table_row_count(conn, chunk_table)?;
    let fts_count = table_row_count(conn, fts_table)?;
    let in_sync = chunk_count == fts_count && fts_rowids_match(conn, chunk_table, fts_table)?;
    Ok((chunk_count, fts_count, in_sync))
}

/// Read-path probe: does the FTS5 sidecar mirror `chunk_table`? Two counts
/// plus, when they agree, one chunk-to-FTS rowid anti-join; never a rewrite,
/// so it is safe on every open, including read-only and migration-free
/// handles.
pub(crate) fn fts_sidecar_health(
    conn: &Connection,
    chunk_table: &str,
    fts_table: &str,
) -> rusqlite::Result<FtsSidecarHealth> {
    let (chunk_count, fts_count, in_sync) = fts_sidecar_counts(conn, chunk_table, fts_table)?;
    Ok(if in_sync {
        FtsSidecarHealth::InSync
    } else {
        FtsSidecarHealth::Diverged {
            chunk_rows: chunk_count,
            fts_rows: fts_count,
        }
    })
}

pub(crate) fn repair_fts_sidecar(
    conn: &Connection,
    chunk_table: &str,
    fts_table: &str,
) -> rusqlite::Result<()> {
    let chunk_table = quote_ident(chunk_table);
    let fts_table = quote_ident(fts_table);
    // Keep DELETE/repopulate atomic; savepoints compose with outer transactions.
    let sql = format!(
        "SAVEPOINT repair_fts;
         DELETE FROM \"{fts_table}\";
         INSERT INTO \"{fts_table}\"(rowid, content, file_path, language, start_line, end_line)
         SELECT id, content, file_path, language, start_line, end_line
         FROM \"{chunk_table}\"
         ORDER BY id;
         RELEASE repair_fts;"
    );
    if let Err(e) = conn.execute_batch(&sql) {
        let _ = conn.execute_batch("ROLLBACK TO repair_fts");
        let _ = conn.execute_batch("RELEASE repair_fts");
        return Err(e);
    }
    Ok(())
}

/// Bounded repair for open paths: rebuilds the sidecar when it diverges and
/// the chunk table holds at most `max_rows` rows, otherwise reports
/// [`FtsRepairOutcome::SkippedOverCap`] without rewriting anything. Open
/// paths pass [`FTS_REPAIR_ROW_CAP`]; tests pass a small cap to exercise the
/// skip without a 100 k-row fixture.
pub(crate) fn repair_fts_sidecar_capped(
    conn: &Connection,
    chunk_table: &str,
    fts_table: &str,
    max_rows: i64,
) -> rusqlite::Result<FtsRepairOutcome> {
    let (chunk_count, fts_count, in_sync) = fts_sidecar_counts(conn, chunk_table, fts_table)?;
    if in_sync {
        return Ok(FtsRepairOutcome::InSync);
    }
    if chunk_count > max_rows {
        return Ok(FtsRepairOutcome::SkippedOverCap {
            chunk_rows: chunk_count,
        });
    }
    repair_fts_sidecar(conn, chunk_table, fts_table)?;
    let _ = fts_count;
    Ok(FtsRepairOutcome::Repaired { rows: chunk_count })
}

/// Plain-table sidecar mapping each vec0 rowid to its `file_path`, so a
/// per-file delete is an index lookup plus rowid deletes instead of a scan
/// of the vec0 auxiliary column. Model chunk table names always end in the
/// embedding dimension, and every chunk-table enumeration requires a vec0
/// `_info` shadow table, so `<chunk>_paths` can neither collide with a model
/// table nor be listed as one.
pub fn path_table_name(chunk_table: &str) -> String {
    format!("{chunk_table}_paths")
}

pub(crate) fn path_sidecar_schema(path_table: &str) -> String {
    let table = quote_ident(path_table);
    let index = quote_ident(&format!("{path_table}_file_path"));
    format!(
        "CREATE TABLE IF NOT EXISTS \"{table}\" (\
         id INTEGER PRIMARY KEY, \
         file_path TEXT NOT NULL);
         CREATE INDEX IF NOT EXISTS \"{index}\" ON \"{table}\"(file_path);"
    )
}

/// Whether the path sidecar holds exactly the chunk table's `(id, file_path)`
/// pairs, read from vec0's `_auxiliary` shadow table: a plain rowid table,
/// so the check costs one indexed join instead of the per-row auxiliary
/// query a scan of the virtual table pays. It compares paths, not just ids:
/// the id set left behind by a dropped and repopulated chunk table can match
/// the new rowids while naming other files. `file_path` is the first
/// auxiliary column in [`semantic_schema`]; a point read through vec0
/// confirms that mapping before the shadow is trusted.
pub(crate) fn path_sidecar_matches_auxiliary(
    conn: &Connection,
    chunk_table: &str,
    path_table: &str,
) -> rusqlite::Result<bool> {
    let aux_table = format!("{chunk_table}_auxiliary");
    let exists = |name: &str| -> rusqlite::Result<bool> {
        conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
            [name],
            |row| row.get(0),
        )
    };
    if !exists(path_table)? || !exists(&aux_table)? {
        return Ok(false);
    }
    let chunk = quote_ident(chunk_table);
    let aux = quote_ident(&aux_table);
    let paths = quote_ident(path_table);
    let sample: Option<(i64, rusqlite::types::Value)> = conn
        .query_row(
            &format!("SELECT rowid, value00 FROM \"{aux}\" LIMIT 1"),
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    if let Some((id, shadow_path)) = sample {
        let path: Option<rusqlite::types::Value> = conn
            .query_row(
                &format!("SELECT file_path FROM \"{chunk}\" WHERE id = ?1"),
                [id],
                |row| row.get(0),
            )
            .optional()?;
        if path != Some(shadow_path) {
            return Ok(false);
        }
    }
    if table_row_count(conn, &aux_table)? != table_row_count(conn, path_table)? {
        return Ok(false);
    }
    // Equal sizes and unique ids on both sides: every shadow pair having a
    // matching sidecar pair proves the pair sets are equal.
    conn.query_row(
        &format!(
            "SELECT NOT EXISTS (
                SELECT 1 FROM \"{aux}\" AS a
                WHERE NOT EXISTS (
                    SELECT 1 FROM \"{paths}\" AS p
                    WHERE p.id = a.rowid AND p.file_path = COALESCE(a.value00, '')
                )
             )"
        ),
        [],
        |row| row.get(0),
    )
}

/// Rebuild the path sidecar from the chunk table's `file_path` column. No
/// row cap, unlike [`FTS_REPAIR_ROW_CAP`]: the copy tokenizes nothing and
/// reads one auxiliary column, about the cost of a single legacy per-file
/// delete scan, and skipping it is not a degraded mode but a delete that
/// leaves the file's vectors behind.
pub(crate) fn rebuild_path_sidecar(
    conn: &Connection,
    chunk_table: &str,
    path_table: &str,
) -> rusqlite::Result<()> {
    let chunk = quote_ident(chunk_table);
    let paths = quote_ident(path_table);
    // `+file_path` is nullable in vec0; a NULL path is unreachable by any
    // per-path delete either way, and keeping the row keeps the counts equal.
    let sql = format!(
        "SAVEPOINT rebuild_path_sidecar;
         DELETE FROM \"{paths}\";
         INSERT INTO \"{paths}\"(id, file_path)
         SELECT id, COALESCE(file_path, '') FROM \"{chunk}\";
         RELEASE rebuild_path_sidecar;"
    );
    if let Err(e) = conn.execute_batch(&sql) {
        let _ = conn.execute_batch("ROLLBACK TO rebuild_path_sidecar");
        let _ = conn.execute_batch("RELEASE rebuild_path_sidecar");
        return Err(e);
    }
    Ok(())
}

/// Create the path sidecar when missing and rebuild it when its `(id, path)`
/// pairs diverge from the chunk table (an index written before the sidecar
/// existed, or by a binary that does not maintain it). Returns whether a
/// rebuild ran; either way the sidecar then names exactly the chunk rows.
pub(crate) fn sync_path_sidecar(conn: &Connection, chunk_table: &str) -> rusqlite::Result<bool> {
    let path_table = path_table_name(chunk_table);
    conn.execute_batch(&path_sidecar_schema(&path_table))?;
    if path_sidecar_matches_auxiliary(conn, chunk_table, &path_table)? {
        return Ok(false);
    }
    rebuild_path_sidecar(conn, chunk_table, &path_table)?;
    Ok(true)
}

pub fn model_table_name(model: &str, dim: usize) -> String {
    format!("{}{dim}", model_table_prefix(model))
}

pub(crate) fn model_table_prefix(model: &str) -> String {
    let sanitized: String = model
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect();
    format!("chunks_{sanitized}_")
}

unsafe extern "C" {
    fn sqlite3_vec_init(
        db: *mut rusqlite::ffi::sqlite3,
        pz_err_msg: *mut *mut std::ffi::c_char,
        p_api: *const rusqlite::ffi::sqlite3_api_routines,
    ) -> std::ffi::c_int;
}

static VEC_INIT: Once = Once::new();

pub(crate) fn init_vec_extension() {
    // SAFETY: sqlite-vec exposes a valid SQLite extension entrypoint with the
    // signature required by `sqlite3_auto_extension`, and registration is
    // process-global/idempotent behind `Once`.
    VEC_INIT.call_once(|| unsafe {
        rusqlite::ffi::sqlite3_auto_extension(Some(sqlite3_vec_init));
    });
}

/// Readers tolerate longer indexing transactions than the 5-second writer timeout.
/// SQLite retries internally until this bound, then returns SQLITE_BUSY.
pub(crate) const READ_BUSY_TIMEOUT_MS: i64 = 30_000;

pub(crate) fn set_busy_timeout(conn: &Connection, ordinary_ms: i64) -> rusqlite::Result<()> {
    let millis = if codesage_protocol::work::current().is_some() {
        100
    } else {
        ordinary_ms as u64
    };
    conn.busy_timeout(std::time::Duration::from_millis(millis))
}

/// Connection-local read pragmas; init_db also changes journal mode and migrates.
pub fn init_db_read_only(conn: &Connection) -> rusqlite::Result<()> {
    set_busy_timeout(conn, READ_BUSY_TIMEOUT_MS)?;
    conn.set_prepared_statement_cache_capacity(STATEMENT_CACHE_CAPACITY);
    conn.execute_batch("PRAGMA mmap_size=268435456;")?;
    conn.execute_batch("PRAGMA cache_size=-65536;")?;
    Ok(())
}

/// Writers give up on a lock sooner than readers: holding the index lock
/// while waiting behind another writer helps nobody.
const WRITE_BUSY_TIMEOUT_MS: i64 = 5000;

pub(crate) fn set_writer_busy_timeout(conn: &Connection) -> rusqlite::Result<()> {
    set_busy_timeout(conn, WRITE_BUSY_TIMEOUT_MS)
}

pub fn init_db(conn: &Connection) -> rusqlite::Result<()> {
    // Set the timeout before WAL's exclusive-lock attempt to tolerate brief contention.
    set_writer_busy_timeout(conn)?;
    // The index is rebuildable; retain the current mode if contention outlasts
    // the timeout, and let the next opener retry WAL.
    if let Err(e) = conn.execute_batch("PRAGMA journal_mode=WAL;") {
        tracing::warn!(
            error = %e,
            "could not switch index to WAL journal mode; continuing in the current mode"
        );
    }
    conn.execute_batch("PRAGMA foreign_keys=ON;")?;
    conn.set_prepared_statement_cache_capacity(STATEMENT_CACHE_CAPACITY);
    // WAL/NORMAL may lose commits since the last checkpoint on power loss, but
    // this derived index is rebuildable. Negative cache_size is KiB (64 MiB);
    // mmap uses the OS page cache without pinning RSS.
    conn.execute_batch("PRAGMA synchronous=NORMAL;")?;
    conn.execute_batch("PRAGMA mmap_size=268435456;")?;
    conn.execute_batch("PRAGMA cache_size=-65536;")?;
    // A newer binary's breaking migration refuses the open before SCHEMA or
    // any repair can touch tables that binary may have reshaped.
    refuse_breaking_unknown_migrations(&unknown_migrations(conn)?)?;
    // Before SCHEMA: its `idx_semantic_files_path` statement fails on a table
    // that lost its `path` column, which would block the open itself.
    rebuild_malformed_semantic_files(conn)?;
    conn.execute_batch(SCHEMA)?;
    run_migrations(conn)
}

/// Whether `semantic_files` exists with the four freshness columns and the
/// `(chunk_table, path)` primary key every writer's upsert relies on.
pub(crate) fn semantic_files_shape_is_current(conn: &Connection) -> rusqlite::Result<bool> {
    let (required, pk_order): (i64, Option<String>) = conn.query_row(
        "SELECT
             (SELECT COUNT(*) FROM pragma_table_info('semantic_files')
              WHERE name IN ('chunk_table', 'path', 'content_hash', 'indexed_at')),
             (SELECT group_concat(name, ',') FROM (
                 SELECT name FROM pragma_table_info('semantic_files')
                 WHERE pk > 0 ORDER BY pk))",
        [],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    Ok(required == 4 && pk_order.as_deref() == Some("chunk_table,path"))
}

/// Migrations 0003/0004 run once, so a `semantic_files` table damaged or
/// reshaped after they were stamped would make every semantic write fail.
/// The table is only freshness bookkeeping: recreating it empty makes the
/// next semantic pass re-embed, which is the repair the overview advises. A
/// pre-0004 path-only table is recreated here too, which is what 0004 itself
/// would do. An absent table is left for SCHEMA to create, and an index a
/// newer binary migrated is never touched: its shape may be that binary's.
fn rebuild_malformed_semantic_files(conn: &Connection) -> rusqlite::Result<()> {
    if migrated_by_newer_binary(conn)? {
        return Ok(());
    }
    let malformed = |conn: &Connection| -> rusqlite::Result<bool> {
        let exists: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'semantic_files')",
            [],
            |row| row.get(0),
        )?;
        Ok(exists && !semantic_files_shape_is_current(conn)?)
    };
    if !malformed(conn)? {
        return Ok(());
    }
    conn.execute_batch("BEGIN IMMEDIATE")?;
    let result = (|| {
        // Another opener may have repaired it, or a newer binary migrated it,
        // since the unlocked probe; a second DROP would discard its rows.
        if migrated_by_newer_binary(conn)? || !malformed(conn)? {
            return Ok(());
        }
        if migration_applied(conn, "0004_semantic_files_chunk_table")? {
            tracing::warn!("semantic_files has an unexpected shape; recreating it empty");
        } else {
            tracing::info!("replacing pre-0004 semantic_files; semantic content will re-embed");
        }
        conn.execute_batch(
            "DROP TABLE semantic_files;
             CREATE TABLE semantic_files (
                 chunk_table TEXT NOT NULL,
                 path TEXT NOT NULL,
                 content_hash TEXT NOT NULL,
                 indexed_at INTEGER NOT NULL DEFAULT (unixepoch()),
                 PRIMARY KEY (chunk_table, path)
             );
             CREATE INDEX IF NOT EXISTS idx_semantic_files_path ON semantic_files(path);",
        )
    })();
    match result.and_then(|()| conn.execute_batch("COMMIT")) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = conn.execute_batch("ROLLBACK");
            Err(e)
        }
    }
}

/// Whether `schema_migrations` records a migration this binary does not know
/// (development-build names it supersedes aside). `check_unknown_migrations`
/// decides whether to open such an index; repairs that run before it must not
/// rewrite a table the newer binary may have reshaped.
fn migrated_by_newer_binary(conn: &Connection) -> rusqlite::Result<bool> {
    Ok(!unknown_migrations(conn)?.is_empty())
}

/// `schema_migrations` names this binary does not know, development-build
/// names it supersedes aside; empty before the registry exists.
fn unknown_migrations(conn: &Connection) -> rusqlite::Result<Vec<String>> {
    let registry: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations')",
        [],
        |row| row.get(0),
    )?;
    if !registry {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare("SELECT name FROM schema_migrations ORDER BY name")?;
    let names = stmt
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(names
        .into_iter()
        .filter(|name| {
            !MIGRATIONS.iter().any(|(known, _)| known == name)
                && !SUPERSEDED_MIGRATIONS.contains(&name.as_str())
        })
        .collect())
}

fn migration_applied(conn: &Connection, name: &str) -> rusqlite::Result<bool> {
    let registry: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations')",
        [],
        |row| row.get(0),
    )?;
    if !registry {
        return Ok(false);
    }
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM schema_migrations WHERE name = ?1)",
        [name],
        |row| row.get(0),
    )
}

/// Migration bodies must be safe on an already-current schema: init_db creates
/// SCHEMA before running the registry. Check target state and no-op if present.
/// The runner atomically commits each body with its stamp; do not nest transactions.
type MigrationUp = fn(&Connection) -> rusqlite::Result<()>;

/// Reserved name prefix for destructive migrations. A future migration that
/// rewrites data in a way older binaries cannot safely read past must be
/// named `breaking_<nnnn>_<desc>`; any binary that finds such a row in
/// `schema_migrations` without knowing the migration itself refuses to open
/// the DB. Unknown migrations WITHOUT this prefix are treated as additive:
/// the open proceeds with a loud warning so mixed-version setups keep
/// working.
pub const BREAKING_MIGRATION_PREFIX: &str = "breaking_";

const MIGRATIONS: &[(&str, MigrationUp)] = &[
    ("0001_refs_name_tail", migrate_0001_refs_name_tail),
    (
        "0002_structural_index_state",
        migrate_0002_structural_index_state,
    ),
    ("0003_semantic_files", migrate_0003_semantic_files),
    (
        "0004_semantic_files_chunk_table",
        migrate_0004_semantic_files_chunk_table,
    ),
    ("0005_semantic_models", migrate_0005_semantic_models),
    ("0006_refs_name_tail_dot", migrate_0006_refs_name_tail_dot),
    ("0007_symbols_rationale", migrate_0007_symbols_rationale),
    (
        "0008_file_trust_boundaries",
        migrate_0008_file_trust_boundaries,
    ),
    ("0009_feature_tables", migrate_0009_feature_tables),
    (
        "0010_files_boundaries_derived_at",
        migrate_0010_files_boundaries_derived_at,
    ),
    (
        "0011_features_test_command",
        migrate_0011_features_test_command,
    ),
    ("0012_symbol_fingerprints", migrate_0012_symbol_fingerprints),
    (
        "0013_structural_unique_keys",
        migrate_0013_structural_unique_keys,
    ),
    (
        "0014_git_files_churn_path",
        migrate_0014_git_files_churn_path,
    ),
    (
        "0015_semantic_models_fingerprint",
        migrate_0015_semantic_models_fingerprint,
    ),
    (
        "0016_semantic_models_artifact_stat_key",
        migrate_0016_semantic_models_artifact_stat_key,
    ),
    (
        "0017_git_co_changes_recurrence",
        migrate_0017_git_co_changes_recurrence,
    ),
    ("0018_git_author_events", migrate_0018_git_author_events),
    ("0019_file_hash_cache", migrate_0019_file_hash_cache),
    ("0020_file_interpretation", migrate_0020_file_interpretation),
    ("0021_git_history_anchor", migrate_0021_git_history_anchor),
    ("0022_refs_lazy", migrate_0022_refs_lazy),
    ("0023_symbols_visibility", migrate_0023_symbols_visibility),
    ("0024_is_test", migrate_0024_is_test),
    (
        "0025_git_exclusion_fingerprint",
        migrate_0025_git_exclusion_fingerprint,
    ),
    ("0026_python_bindings", migrate_0026_python_bindings),
    ("0027_symbol_signatures", migrate_0027_symbol_signatures),
    ("0029_feature_entrypoints", migrate_0029_feature_entrypoints),
    ("0030_git_history_build", migrate_0030_git_history_build),
    (
        "0031_git_history_build_v2",
        migrate_0031_git_history_build_v2,
    ),
    ("0032_refs_import_edges", migrate_0032_refs_import_edges),
    ("0033_js_aliases", migrate_0033_js_aliases),
    ("0034_php_nocase_lookups", migrate_0034_php_nocase_lookups),
    ("0035_php_names", migrate_0035_php_names),
    ("0036_refs_macro_mask", migrate_0036_refs_macro_mask),
    (
        "breaking_0037_python_import_sites",
        migrate_0037_python_import_sites,
    ),
    (
        "breaking_0038_js_import_targets",
        migrate_0038_js_import_targets,
    ),
    ("0039_js_path_probes", migrate_0039_js_path_probes),
];

/// Cached prepared statements per connection. Writing one file's rows with
/// every row kind present runs 19 distinct `prepare_cached` statements, more
/// than rusqlite's default of 16, and an LRU cache smaller than that working
/// set re-prepares every statement for every file. 64 is headroom over 19.
pub(crate) const STATEMENT_CACHE_CAPACITY: usize = 64;

/// The reference kinds that can form a file-level import edge, as a SQL list.
/// `idx_refs_import_edges` is partial on exactly this list. SQLite uses a
/// partial index only when the query repeats the index predicate term for
/// term, so each whole-graph import query interpolates this constant as
/// `r.kind IN {IMPORT_EDGE_KINDS_SQL}`; a hand-written list would silently
/// fall back to scanning every row of `refs`.
pub(crate) const IMPORT_EDGE_KINDS_SQL: &str =
    "('import', 'import_binding', 'include', 'inheritance', 'trait_use')";

/// Whole-graph import queries keep about a tenth of `refs` (the rest are call
/// sites), and no other index leads with `kind`. The trailing columns let
/// those queries answer from the index without visiting the table.
fn migrate_0032_refs_import_edges(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(&format!(
        "CREATE INDEX IF NOT EXISTS idx_refs_import_edges
             ON refs(kind, from_file_id, to_name, lazy, line, col, from_symbol)
             WHERE kind IN {IMPORT_EDGE_KINDS_SQL};"
    ))
}

/// JS/TS alias resolution: one row per `tsconfig*.json` / `jsconfig*.json`
/// with its `extends` chain applied, each bare import specifier those
/// configs map with the importer-relative specifier it resolves as, and a
/// flag that marks the mappings stale until the next remap. Index passes
/// replace the first two tables whole.
fn migrate_0033_js_aliases(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS js_path_configs (
             path TEXT PRIMARY KEY,
             record TEXT NOT NULL
         );
         CREATE TABLE IF NOT EXISTS js_import_mappings (
             importer TEXT NOT NULL,
             spec TEXT NOT NULL,
             mapped TEXT NOT NULL,
             PRIMARY KEY (importer, spec)
         ) WITHOUT ROWID;
         CREATE TABLE IF NOT EXISTS js_alias_state (
             id INTEGER PRIMARY KEY CHECK (id = 1),
             stale INTEGER NOT NULL
         );",
    )
}

/// PHP class, namespace, function, and method names are case-insensitive, so
/// PHP-shaped lookups compare with `COLLATE NOCASE`; SQLite uses an index for
/// that comparison only when the index carries the same collation. The refs
/// index is partial on names containing a backslash (PHP-qualified rows), so
/// other languages pay nothing; a query uses it only when it repeats
/// [`PHP_QUALIFIED_REF_SQL`] term for term.
fn migrate_0034_php_nocase_lookups(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(&format!(
        "CREATE INDEX IF NOT EXISTS idx_symbols_qualified_nocase
             ON symbols(qualified_name COLLATE NOCASE);
         CREATE INDEX IF NOT EXISTS idx_symbols_name_nocase ON symbols(name COLLATE NOCASE);
         CREATE INDEX IF NOT EXISTS idx_refs_php_name_nocase
             ON refs(to_name COLLATE NOCASE) WHERE {PHP_QUALIFIED_REF_SQL};"
    ))
}

/// PHP name-resolution facts captured at index time: each namespace a file
/// declares and each `use` clause with the alias it binds and whether it
/// imports a class, function, or constant. Reference rows store only an
/// import's target, so bare class names resolve from these rows.
fn migrate_0035_php_names(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS php_names (
             file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
             kind TEXT NOT NULL,
             name TEXT NOT NULL,
             target TEXT NOT NULL,
             line INTEGER NOT NULL,
             PRIMARY KEY (file_id, kind, name, target, line)
         ) WITHOUT ROWID;",
    )
}

/// Adds `refs.macro_mask`: for a Rust reference read from the arguments of
/// std expression macros, one bit per bare macro name on the invocation
/// chain; NULL elsewhere. Existing rows stay NULL until `codesage index`
/// reparses their file under the bumped extraction interpretation.
fn migrate_0036_refs_macro_mask(conn: &Connection) -> rusqlite::Result<()> {
    let exists: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('refs') WHERE name = 'macro_mask')",
        [],
        |row| row.get(0),
    )?;
    if !exists {
        conn.execute_batch("ALTER TABLE refs ADD COLUMN macro_mask INTEGER;")?;
    }
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_refs_macro_mask ON refs(from_file_id)
             WHERE macro_mask IS NOT NULL;",
    )
}

/// One row per distinct non-empty import-site list of a file; Python binding
/// targets name the row id instead of repeating the list. Older binaries read
/// `import_sites` as an array and would fail on the id, so this is a breaking
/// migration. On an index this migration wrote, 0.57.1 stops `index`,
/// `find-symbol`, `find-references`, `dependencies`, `impact` and `status`
/// with "upgrade codesage or rebuild the index"; its `describe` runs without
/// an error and drops Python import edges (`imported_by` 1 -> 0, internal
/// imports counted as external). See the 0.58.0 CHANGELOG entry for older
/// versions. Existing rows keep their inline arrays, which still decode, until
/// the bumped `BINDING_INTERPRETATION` reparses their files. AUTOINCREMENT
/// never reuses the id of a list a reindex deleted, so a stale id fails as a
/// missing row instead of naming another list.
fn migrate_0037_python_import_sites(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS python_import_sites (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
             sites TEXT NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_python_import_sites_file
             ON python_import_sites(file_id);",
    )
}

/// A `package.json` maps one specifier to several files, by how it is loaded
/// and to type declarations beside code, so `mapped` joins the key. `loads` has
/// bit 1 for a file an `import` runs, 2 for `require`, 4 and 8 for one that only
/// gives them types, and is 0 for a specifier that `paths` or `baseUrl` maps,
/// which still takes extension probing. An older binary writes rows without
/// `loads`, which would pass for the latter kind, so this is a breaking
/// migration. The stale flag has the next index pass fill in the rest.
fn migrate_0038_js_import_targets(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE js_import_mappings_0038 (
             importer TEXT NOT NULL,
             spec TEXT NOT NULL,
             mapped TEXT NOT NULL,
             loads INTEGER NOT NULL,
             PRIMARY KEY (importer, spec, mapped)
         ) WITHOUT ROWID;
         INSERT INTO js_import_mappings_0038 SELECT importer, spec, mapped, 0 FROM js_import_mappings;
         DROP TABLE js_import_mappings;
         ALTER TABLE js_import_mappings_0038 RENAME TO js_import_mappings;
         INSERT INTO js_alias_state (id, stale) VALUES (1, 1)
             ON CONFLICT(id) DO UPDATE SET stale = excluded.stale;",
    )
}

/// What the last pass found at the paths of package targets that no indexed
/// file settles: whether each is a directory, and its `package.json` as a
/// record when that was asked for (`NULL` when not, empty when it has none).
/// The stale flag has the next pass fill it.
fn migrate_0039_js_path_probes(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS js_path_probes (
             path TEXT PRIMARY KEY,
             directory INTEGER NOT NULL,
             manifest TEXT
         ) WITHOUT ROWID;
         INSERT INTO js_alias_state (id, stale) VALUES (1, 1)
             ON CONFLICT(id) DO UPDATE SET stale = excluded.stale;",
    )
}

/// The partial-index predicate of `idx_refs_php_name_nocase`.
pub(crate) const PHP_QUALIFIED_REF_SQL: &str = "instr(to_name, '\\') > 0";

fn migrate_0027_symbol_signatures(conn: &Connection) -> rusqlite::Result<()> {
    for column in ["signature", "arity", "parameters", "return_type"] {
        let exists: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM pragma_table_info('symbols') WHERE name = ?1)",
            [column],
            |row| row.get(0),
        )?;
        if !exists {
            conn.execute_batch(&format!("ALTER TABLE symbols ADD COLUMN {column} TEXT;"))?;
        }
    }
    Ok(())
}

/// Staging for a full history rebuild that resumes across bounded runs. The
/// rebuild replaces `git_files`, `git_co_changes`, and `git_index_state` only
/// once every slice is staged; until then these tables are not read. The
/// planned commit list is written once; per-slice progress lives in its own
/// row, since updating a column rewrites the whole record.
fn migrate_0030_git_history_build(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS git_history_build (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            target_sha TEXT NOT NULL,
            policy TEXT NOT NULL,
            cutoff INTEGER NOT NULL,
            commits TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS git_history_build_progress (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            slice_len INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS git_history_build_slices (
            start INTEGER PRIMARY KEY,
            len INTEGER NOT NULL,
            output TEXT NOT NULL
        );",
    )
}

/// Supersedes 0030's position-keyed staging with tables of its own, so a
/// binary that knows only 0030 keeps working on the same index: each binary
/// reads and writes only its own staging, and both are a resumable cache.
/// Each commit's `git log` output is keyed by SHA and by the environment it
/// was read under (`git_history_build_v2_keys`, one row per numstat
/// environment and clone mode), because it depends on the commit and that
/// environment but not on the planned target: a re-plan keeps the commits it
/// still lists under every environment, so branches whose attributes or
/// configuration differ each keep their own saved output. The
/// planned commit list is written once per plan, after the small columns so a
/// status read stops before its overflow pages; per-run progress lives in its
/// own row, since updating a column rewrites the whole record.
///
/// 0030's tables are kept (and recreated if missing) because the older
/// binary deletes from them on every pass. Their rows are cleared once: the
/// older binary prefers a saved rebuild whose target is an ancestor of HEAD
/// over an incremental pass, so after a rollback it would redo a full
/// rebuild of a stale target and replace the history this binary built
/// before catching up incrementally. The result would still be a valid
/// history, but every run of that work would be wasted.
fn migrate_0031_git_history_build_v2(conn: &Connection) -> rusqlite::Result<()> {
    migrate_0030_git_history_build(conn)?;
    conn.execute_batch(
        "DELETE FROM git_history_build_slices;
        DELETE FROM git_history_build_progress;
        DELETE FROM git_history_build;
        CREATE TABLE IF NOT EXISTS git_history_build_v2 (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            target_sha TEXT NOT NULL,
            policy TEXT NOT NULL,
            cutoff INTEGER NOT NULL,
            commit_count INTEGER NOT NULL,
            commits TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS git_history_build_v2_progress (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            slice_len INTEGER NOT NULL,
            cause TEXT NOT NULL,
            stored_sha TEXT,
            outcome TEXT NOT NULL,
            stalled TEXT,
            run_saved INTEGER NOT NULL,
            updated_at INTEGER NOT NULL,
            note TEXT,
            discarded_at INTEGER,
            discarding_since INTEGER,
            discard_cause TEXT,
            restarts INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS git_history_build_v2_keys (
            id INTEGER PRIMARY KEY,
            env_key TEXT NOT NULL UNIQUE,
            used_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS git_history_build_v2_commits (
            sha TEXT NOT NULL,
            key_id INTEGER NOT NULL,
            output TEXT NOT NULL,
            PRIMARY KEY (sha, key_id)
        );
        CREATE INDEX IF NOT EXISTS git_history_build_v2_commits_key
            ON git_history_build_v2_commits (key_id);",
    )
}

fn migrate_0029_feature_entrypoints(conn: &Connection) -> rusqlite::Result<()> {
    let exists: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('features') WHERE name = 'entrypoints')",
        [],
        |row| row.get(0),
    )?;
    if !exists {
        conn.execute_batch(
            "ALTER TABLE features ADD COLUMN entrypoints TEXT NOT NULL DEFAULT '[]';",
        )?;
    }
    Ok(())
}

fn migrate_0026_python_bindings(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS python_bindings (
             file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
             kind TEXT NOT NULL,
             to_name TEXT NOT NULL,
             line INTEGER NOT NULL,
             col INTEGER NOT NULL,
             target TEXT NOT NULL,
             PRIMARY KEY (file_id, kind, to_name, line, col)
         );",
    )
}

/// Stores the canonical effective git-history exclusion set. A NULL value is
/// treated as stale by the indexer and forces one safe full rebuild.
fn migrate_0025_git_exclusion_fingerprint(conn: &Connection) -> rusqlite::Result<()> {
    let exists: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('git_index_state') WHERE name = 'exclude_fingerprint')",
        [],
        |row| row.get(0),
    )?;
    if !exists {
        conn.execute_batch("ALTER TABLE git_index_state ADD COLUMN exclude_fingerprint TEXT;")?;
    }
    conn.execute_batch(
        "CREATE TRIGGER IF NOT EXISTS git_index_state_invalidate_exclusion
         AFTER UPDATE OF last_sha, last_indexed_at ON git_index_state
         BEGIN
             UPDATE git_index_state SET exclude_fingerprint = NULL WHERE id = NEW.id;
         END;",
    )?;
    Ok(())
}

/// Adds `files.is_test` and `symbols.is_test` (1 for test code), plus the
/// `(file_id, qualified_name)` index the per-reference derivation looks the
/// enclosing definition up through. Existing rows default to 0 and read as
/// product code until the bumped structural interpretation reparses them on
/// the next `codesage index`; consumers that need the old glob answer in the
/// meantime fall back on stale files.
fn migrate_0024_is_test(conn: &Connection) -> rusqlite::Result<()> {
    for table in ["files", "symbols"] {
        let exists: bool = conn.query_row(
            &format!(
                "SELECT EXISTS(SELECT 1 FROM pragma_table_info('{table}') WHERE name = 'is_test')"
            ),
            [],
            |row| row.get(0),
        )?;
        if !exists {
            conn.execute_batch(&format!(
                "ALTER TABLE {table} ADD COLUMN is_test INTEGER NOT NULL DEFAULT 0;"
            ))?;
        }
    }
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_symbols_file_qualified ON symbols(file_id, qualified_name);",
    )
}

/// Adds `refs.lazy` (nonzero when the import directive loads nothing at
/// module load time; 2 marks a Python `if TYPE_CHECKING:` import, which never
/// runs). Existing rows default to 0; the bumped structural interpretation
/// reparses them on the next `codesage index`.
fn migrate_0022_refs_lazy(conn: &Connection) -> rusqlite::Result<()> {
    let has_column: i64 = conn.query_row(
        "SELECT COUNT(*) FROM pragma_table_info('refs') WHERE name = 'lazy'",
        [],
        |row| row.get(0),
    )?;
    if has_column == 0 {
        conn.execute_batch("ALTER TABLE refs ADD COLUMN lazy INTEGER NOT NULL DEFAULT 0;")?;
    }
    Ok(())
}

/// Nullable so rows written by older binaries read back as "unknown" rather
/// than as a visibility claim; the interpretation bump reparses them.
fn migrate_0023_symbols_visibility(conn: &Connection) -> rusqlite::Result<()> {
    let exists: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('symbols') WHERE name = 'visibility')",
        [],
        |row| row.get(0),
    )?;
    if !exists {
        conn.execute_batch("ALTER TABLE symbols ADD COLUMN visibility TEXT;")?;
    }
    Ok(())
}

fn migrate_0020_file_interpretation(conn: &Connection) -> rusqlite::Result<()> {
    let exists: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('files') WHERE name = 'interpretation')",
        [],
        |row| row.get(0),
    )?;
    if !exists {
        conn.execute_batch("ALTER TABLE files ADD COLUMN interpretation TEXT;")?;
    }
    // Older additive-schema-compatible writers do not know to clear this stamp.
    conn.execute_batch(
        "CREATE TRIGGER IF NOT EXISTS files_clear_interpretation
         AFTER UPDATE OF language, content_hash, indexed_at ON files
         BEGIN
             UPDATE files SET interpretation = NULL WHERE id = NEW.id;
         END;",
    )?;
    Ok(())
}

fn migrate_0021_git_history_anchor(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "ALTER TABLE git_index_state ADD COLUMN anchor_source TEXT;
         ALTER TABLE git_index_state ADD COLUMN anchor_epoch INTEGER;
         CREATE TRIGGER git_index_state_invalidate_anchor
         AFTER UPDATE OF last_sha, last_indexed_at ON git_index_state
         BEGIN
             UPDATE git_index_state SET anchor_source = NULL, anchor_epoch = NULL WHERE id = NEW.id;
         END;",
    )
}

fn migrate_0019_file_hash_cache(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS file_hash_cache (
        path TEXT PRIMARY KEY,
        size INTEGER NOT NULL,
        mtime_ns INTEGER NOT NULL,
        ctime_ns INTEGER NOT NULL,
        content_hash TEXT NOT NULL,
        hashed_at_ns INTEGER NOT NULL
    );",
    )
}

fn migrate_0018_git_author_events(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS git_author_events (
            file_path TEXT NOT NULL,
            commit_sha TEXT NOT NULL,
            author TEXT NOT NULL,
            committed_at INTEGER NOT NULL,
            PRIMARY KEY (file_path, commit_sha)
        );
        CREATE TABLE IF NOT EXISTS git_author_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            complete INTEGER NOT NULL CHECK (complete IN (0, 1))
        );",
    )
}

/// Co-change recurrence columns on `git_co_changes`: `first_observed_at`
/// (oldest shared commit), `window_mask` (bit `(ts / 90d) % 64` per shared
/// commit, keyed to the unix epoch so incremental ORs compose exactly with a
/// full rescan), and `windows` (`popcount(window_mask)`, kept as a column so
/// SQL can order by it). Rows written before the columns existed read
/// `NULL / 0 / 1` until the next `codesage git-index --full` recomputes them.
fn migrate_0017_git_co_changes_recurrence(conn: &Connection) -> rusqlite::Result<()> {
    for (column, decl) in [
        ("first_observed_at", "INTEGER"),
        ("window_mask", "INTEGER NOT NULL DEFAULT 0"),
        ("windows", "INTEGER NOT NULL DEFAULT 1"),
    ] {
        let has_column: i64 = conn.query_row(
            "SELECT COUNT(*) FROM pragma_table_info('git_co_changes') WHERE name = ?1",
            rusqlite::params![column],
            |row| row.get(0),
        )?;
        if has_column == 0 {
            conn.execute_batch(&format!(
                "ALTER TABLE git_co_changes ADD COLUMN {column} {decl};"
            ))?;
        }
    }
    Ok(())
}

/// `semantic_models.fingerprint`: the embedding setup (model, pinned files,
/// dimension, pooling, chunker) whose vectors the chunk table holds. NULL on a
/// table populated before the column existed, which readers treat as
/// "unknown": stored vectors are not reused until a full rebuild records it.
fn migrate_0015_semantic_models_fingerprint(conn: &Connection) -> rusqlite::Result<()> {
    let has_column: i64 = conn.query_row(
        "SELECT COUNT(*) FROM pragma_table_info('semantic_models') WHERE name = 'fingerprint'",
        [],
        |row| row.get(0),
    )?;
    if has_column == 0 {
        conn.execute_batch("ALTER TABLE semantic_models ADD COLUMN fingerprint TEXT;")?;
    }
    Ok(())
}

/// `semantic_models.artifact_digest` and `artifact_stat_key`: the model-file
/// digest the recorded fingerprint was built over and the path/size/mtime key
/// of those files at the time. A later process compares the stat key first
/// and re-reads the model files only when it differs. NULL on a row attested
/// before the columns existed, which forces one read.
fn migrate_0016_semantic_models_artifact_stat_key(conn: &Connection) -> rusqlite::Result<()> {
    for column in ["artifact_digest", "artifact_stat_key"] {
        let has_column: i64 = conn.query_row(
            "SELECT COUNT(*) FROM pragma_table_info('semantic_models') WHERE name = ?1",
            rusqlite::params![column],
            |row| row.get(0),
        )?;
        if has_column == 0 {
            conn.execute_batch(&format!(
                "ALTER TABLE semantic_models ADD COLUMN {column} TEXT;"
            ))?;
        }
    }
    Ok(())
}

/// Include path tie-breaking in the index to avoid a temp sorter before LIMIT.
fn migrate_0014_git_files_churn_path(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "DROP INDEX IF EXISTS idx_git_files_churn;
         CREATE INDEX IF NOT EXISTS idx_git_files_churn
             ON git_files(churn_score DESC, path);",
    )
}

fn run_migrations(conn: &Connection) -> rusqlite::Result<()> {
    run_migration_list(conn, MIGRATIONS)
}

fn run_migration_list(
    conn: &Connection,
    migrations: &[(&str, MigrationUp)],
) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS schema_migrations (
             id INTEGER PRIMARY KEY,
             name TEXT NOT NULL UNIQUE,
             applied_at INTEGER NOT NULL DEFAULT (unixepoch())
         );",
    )?;
    // BEGIN IMMEDIATE serializes migrations before their first write.
    // Writer commands also hold indexing.lock; lock-bypass opens rely on
    // init_db's 5-second busy timeout and may still fail after that window.
    for (name, up) in migrations {
        let already: i64 = conn.query_row(
            "SELECT COUNT(*) FROM schema_migrations WHERE name = ?1",
            rusqlite::params![name],
            |r| r.get(0),
        )?;
        if already > 0 {
            continue;
        }
        conn.execute_batch("BEGIN IMMEDIATE")?;
        // Another opener may have stamped this migration since the unlocked probe.
        let stamped_meanwhile: i64 = match conn.query_row(
            "SELECT COUNT(*) FROM schema_migrations WHERE name = ?1",
            rusqlite::params![name],
            |r| r.get(0),
        ) {
            Ok(n) => n,
            Err(e) => {
                let _ = conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        };
        if stamped_meanwhile > 0 {
            conn.execute_batch("ROLLBACK")?;
            continue;
        }
        if let Err(e) = (|| -> rusqlite::Result<()> {
            up(conn)?;
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (name) VALUES (?1)",
                rusqlite::params![name],
            )?;
            Ok(())
        })() {
            let _ = conn.execute_batch("ROLLBACK");
            return Err(e);
        }
        if let Err(e) = conn.execute_batch("COMMIT") {
            let _ = conn.execute_batch("ROLLBACK");
            return Err(e);
        }
    }
    forget_superseded_migrations(conn)?;
    check_unknown_migrations(conn)?;
    Ok(())
}

/// Development-build names replaced by idempotent migrations in the current list.
const SUPERSEDED_MIGRATIONS: &[&str] = &["0017_git_co_changes_windows"];

/// A `DELETE` takes the write lock even when it matches nothing, and this runs
/// on every migrating open, so the stamp is looked up first: opening a current
/// index must not wait on, or fail behind, an indexing transaction.
fn forget_superseded_migrations(conn: &Connection) -> rusqlite::Result<()> {
    for name in SUPERSEDED_MIGRATIONS {
        if migration_applied(conn, name)? {
            conn.execute(
                "DELETE FROM schema_migrations WHERE name = ?1",
                rusqlite::params![name],
            )?;
        }
    }
    Ok(())
}

/// Detect `schema_migrations` rows this binary doesn't know about, meaning the
/// DB was migrated by a newer codesage. Additive unknowns warn; a
/// [`BREAKING_MIGRATION_PREFIX`] row hard-errors, because that name is the
/// newer binary's declaration that older code must not proceed.
fn check_unknown_migrations(conn: &Connection) -> rusqlite::Result<()> {
    let unknown = unknown_migrations(conn)?;
    refuse_breaking_unknown_migrations(&unknown)?;
    if !unknown.is_empty() {
        tracing::warn!(
            migrations = ?unknown,
            "schema_migrations has entries unknown to this binary — the index was \
             migrated by a newer codesage; proceeding (additive migrations only)"
        );
    }
    Ok(())
}

fn refuse_breaking_unknown_migrations(unknown: &[String]) -> rusqlite::Result<()> {
    if let Some(breaking) = unknown
        .iter()
        .find(|name| name.starts_with(BREAKING_MIGRATION_PREFIX))
    {
        return Err(rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_ERROR),
            Some(format!(
                "index was migrated by a newer codesage (breaking migration {breaking:?}); \
                 this binary is too old to open it safely — upgrade codesage or rebuild the index"
            )),
        ));
    }
    Ok(())
}

/// Extract the trailing segment of a qualified name past the last `\`, `/`, `.`, or `::`.
/// PHP `App\Http\Controllers\Foo` → `Foo`; Rust `mod::sub::bar` → `bar`; Go `fmt.Println` → `Println`.
/// Go breaks a call chain after the dot, so whitespace may precede the segment.
pub fn name_tail(s: &str) -> &str {
    let mut best: Option<usize> = None;
    if let Some(p) = s.rfind('\\') {
        best = Some(p + 1);
    }
    if let Some(p) = s.rfind('/') {
        best = Some(best.map_or(p + 1, |b| b.max(p + 1)));
    }
    if let Some(p) = s.rfind('.') {
        best = Some(best.map_or(p + 1, |b| b.max(p + 1)));
    }
    if let Some(p) = s.rfind("::") {
        best = Some(best.map_or(p + 2, |b| b.max(p + 2)));
    }
    match best {
        Some(p) => s[p..].trim_start(),
        None => s,
    }
}

/// Rows per backfill page in [`backfill_refs_name_tail`]. Bounds the
/// migration's heap to one page of `(id, to_name)` pairs instead of the
/// whole `refs` table; 500 rows of short strings is tens of KiB.
const NAME_TAIL_BACKFILL_CHUNK_ROWS: i64 = 500;

/// Recompute `refs.to_name_tail` for every row, one id-ordered page at a
/// time. `name_tail` splits past the last `\`, `/`, `.`, or two-char `::`,
/// which has no faithful pure-SQL spelling in SQLite's string functions,
/// hence a Rust-side cursor rather than a set-based UPDATE. Paginating by
/// `id > last_seen` (not OFFSET) keeps each page a bounded indexed range
/// scan and stays correct while the UPDATEs themselves change no ids.
fn backfill_refs_name_tail(conn: &Connection) -> rusqlite::Result<()> {
    let mut last_id: i64 = 0;
    loop {
        let rows: Vec<(i64, String)> = {
            let mut stmt =
                conn.prepare("SELECT id, to_name FROM refs WHERE id > ?1 ORDER BY id LIMIT ?2")?;
            stmt.query_map(
                rusqlite::params![last_id, NAME_TAIL_BACKFILL_CHUNK_ROWS],
                |row| Ok((row.get(0)?, row.get::<_, String>(1)?)),
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?
        };
        if rows.is_empty() {
            break;
        }
        {
            let mut update = conn.prepare("UPDATE refs SET to_name_tail = ?1 WHERE id = ?2")?;
            for (id, to_name) in &rows {
                update.execute(rusqlite::params![name_tail(to_name), id])?;
                last_id = last_id.max(*id);
            }
        }
        if (rows.len() as i64) < NAME_TAIL_BACKFILL_CHUNK_ROWS {
            break;
        }
    }
    Ok(())
}

/// Adds `refs.to_name_tail` + backfill + supporting index. Safe against
/// already-current schema: guarded by `pragma_table_info` check. Runner owns
/// the transaction; this body can issue SQL directly.
fn migrate_0001_refs_name_tail(conn: &Connection) -> rusqlite::Result<()> {
    let has_column: i64 = conn.query_row(
        "SELECT COUNT(*) FROM pragma_table_info('refs') WHERE name = 'to_name_tail'",
        [],
        |row| row.get(0),
    )?;
    if has_column == 0 {
        conn.execute_batch("ALTER TABLE refs ADD COLUMN to_name_tail TEXT NOT NULL DEFAULT '';")?;
        backfill_refs_name_tail(conn)?;
    }
    conn.execute_batch("CREATE INDEX IF NOT EXISTS idx_refs_to_name_tail ON refs(to_name_tail);")?;
    Ok(())
}

/// Adds `files.boundaries_derived_at` (epoch seconds; 0 = never derived).
/// The marker distinguishes "rule-clean file" from "never-derived file":
/// without it, an empty `file_trust_boundaries` rowset is indistinguishable
/// across the two states and the backfill can't target stragglers
/// precisely. Existing rows default to 0 so they get picked up on the
/// next index pass.
fn migrate_0010_files_boundaries_derived_at(conn: &Connection) -> rusqlite::Result<()> {
    let has_column: i64 = conn.query_row(
        "SELECT COUNT(*) FROM pragma_table_info('files') WHERE name = 'boundaries_derived_at'",
        [],
        |row| row.get(0),
    )?;
    if has_column == 0 {
        conn.execute_batch(
            "ALTER TABLE files ADD COLUMN boundaries_derived_at INTEGER NOT NULL DEFAULT 0;",
        )?;
    }
    Ok(())
}

/// Keep mutable test commands outside entry_command, which contributes to feature
/// identity. Legacy NULLs populate on the next mapping pass.
fn migrate_0011_features_test_command(conn: &Connection) -> rusqlite::Result<()> {
    let has_column: i64 = conn.query_row(
        "SELECT COUNT(*) FROM pragma_table_info('features') WHERE name = 'test_command'",
        [],
        |row| row.get(0),
    )?;
    if has_column == 0 {
        conn.execute_batch("ALTER TABLE features ADD COLUMN test_command TEXT;")?;
    }
    Ok(())
}

/// Deduplicate before adding UNIQUE indexes; never add them to base SCHEMA,
/// which runs before this cleanup on legacy databases. Lowest id/rowid wins.
/// GROUP BY avoids correlated-EXISTS quadratic probes on hot names.
/// Exclude synthetic route_handler rows: same-line registrations share col=0
/// and the mapper replaces them by kind, outside parser row identity.
/// Additive: older writers already use delete-then-insert.
fn migrate_0013_structural_unique_keys(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "DELETE FROM symbols WHERE id NOT IN (
             SELECT MIN(id) FROM symbols
             GROUP BY file_id, name, qualified_name, kind,
                      line_start, line_end, col_start, col_end
         );
         DELETE FROM refs WHERE kind <> 'route_handler' AND id NOT IN (
             SELECT MIN(id) FROM refs WHERE kind <> 'route_handler'
             GROUP BY from_file_id, to_name, kind, line, col
         );
         DELETE FROM symbol_fingerprints WHERE rowid NOT IN (
             SELECT MIN(rowid) FROM symbol_fingerprints
             GROUP BY file_id, name, kind, line_start, line_end
         );
         CREATE UNIQUE INDEX IF NOT EXISTS uq_symbols_identity
             ON symbols(file_id, name, qualified_name, kind,
                        line_start, line_end, col_start, col_end);
         CREATE UNIQUE INDEX IF NOT EXISTS uq_refs_identity
             ON refs(from_file_id, to_name, kind, line, col)
             WHERE kind <> 'route_handler';
         CREATE UNIQUE INDEX IF NOT EXISTS uq_symfp_identity
             ON symbol_fingerprints(file_id, name, kind, line_start, line_end);",
    )?;
    Ok(())
}

/// Adds the `symbol_fingerprints` table (per-function MinHash for near-clone
/// detection). Idempotent via `IF NOT EXISTS`; existing indexes get the table
/// empty and populate it on the next `codesage index`. `fp` is a fixed
/// 512-byte BLOB (64 little-endian u64).
fn migrate_0012_symbol_fingerprints(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS symbol_fingerprints (
             file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
             name TEXT NOT NULL,
             kind TEXT NOT NULL,
             line_start INTEGER NOT NULL,
             line_end INTEGER NOT NULL,
             leaf_count INTEGER NOT NULL,
             fp BLOB NOT NULL CHECK (length(fp) = 512)
         );
         CREATE INDEX IF NOT EXISTS idx_symfp_file ON symbol_fingerprints(file_id);
         CREATE INDEX IF NOT EXISTS idx_symfp_name ON symbol_fingerprints(name);",
    )?;
    Ok(())
}

/// Adds the three feature-mapping tables: `features` (one row per
/// behavior-keyed slice), `feature_files` (junction with role tag), and
/// `feature_trust_boundaries` (aggregated boundary tags per feature).
/// Idempotent via `IF NOT EXISTS`; existing indexes get the tables empty
/// and pick up real rows on the next `codesage map` pass.
fn migrate_0009_feature_tables(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS features (
             feature_id    TEXT PRIMARY KEY,
             title         TEXT NOT NULL,
             summary       TEXT NOT NULL,
             kind          TEXT NOT NULL,
             source        TEXT NOT NULL,
             confidence    TEXT NOT NULL,
             entry_path    TEXT NOT NULL,
             entry_symbol  TEXT,
             entry_route   TEXT,
             entry_command TEXT,
             language      TEXT NOT NULL,
             tags          TEXT NOT NULL DEFAULT '[]',
             created_at    INTEGER NOT NULL DEFAULT (unixepoch()),
             updated_at    INTEGER NOT NULL DEFAULT (unixepoch())
         );",
    )?;
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_features_kind     ON features(kind);
         CREATE INDEX IF NOT EXISTS idx_features_language ON features(language);
         CREATE INDEX IF NOT EXISTS idx_features_source   ON features(source);",
    )?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS feature_files (
             feature_id TEXT NOT NULL REFERENCES features(feature_id) ON DELETE CASCADE,
             path       TEXT NOT NULL,
             role       TEXT NOT NULL,
             reason     TEXT,
             PRIMARY KEY (feature_id, path, role)
         );
         CREATE INDEX IF NOT EXISTS idx_feature_files_path ON feature_files(path);",
    )?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS feature_trust_boundaries (
             feature_id TEXT NOT NULL REFERENCES features(feature_id) ON DELETE CASCADE,
             boundary   TEXT NOT NULL,
             PRIMARY KEY (feature_id, boundary)
         );",
    )?;
    Ok(())
}

/// Boundary rows populate on reindex/rederivation, not during migration;
/// files without rows contribute zero trust-boundary risk until then.
fn migrate_0008_file_trust_boundaries(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS file_trust_boundaries (
             file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
             boundary TEXT NOT NULL,
             PRIMARY KEY (file_id, boundary)
         );",
    )?;
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_file_trust_boundaries_boundary
             ON file_trust_boundaries(boundary);",
    )?;
    Ok(())
}

/// Adds `symbols.rationale` (JSON-encoded `Vec<RationaleEntry>`) for storing
/// decision-shape comments attached to symbol definitions. Defaults to `'[]'`
/// so existing rows behave like "no rationale extracted yet"; the next
/// indexer pass over a file refreshes its symbols and writes real values.
fn migrate_0007_symbols_rationale(conn: &Connection) -> rusqlite::Result<()> {
    let has_column: i64 = conn.query_row(
        "SELECT COUNT(*) FROM pragma_table_info('symbols') WHERE name = 'rationale'",
        [],
        |row| row.get(0),
    )?;
    if has_column == 0 {
        conn.execute_batch("ALTER TABLE symbols ADD COLUMN rationale TEXT NOT NULL DEFAULT '[]';")?;
    }
    Ok(())
}

/// Recompute `to_name_tail` under the dotted-tail rule (0001 only split on
/// `\`, `/`, `::`; the dot matters for Go `fmt.Println`-style names).
/// No-op when the column does not exist yet: 0001 runs first in the same
/// `run_migrations` pass and backfills on column creation. Paged through
/// [`backfill_refs_name_tail`] so a php-src-scale `refs` table is never
/// materialized into one `Vec`.
fn migrate_0006_refs_name_tail_dot(conn: &Connection) -> rusqlite::Result<()> {
    let has_column: i64 = conn.query_row(
        "SELECT COUNT(*) FROM pragma_table_info('refs') WHERE name = 'to_name_tail'",
        [],
        |row| row.get(0),
    )?;
    if has_column == 0 {
        return Ok(());
    }
    backfill_refs_name_tail(conn)
}

fn migrate_0002_structural_index_state(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS structural_index_state (
             id INTEGER PRIMARY KEY CHECK (id = 1),
             last_sha TEXT,
             last_indexed_at INTEGER
         );",
    )?;
    Ok(())
}

/// Adds per-file semantic freshness state. Structural indexing can run with
/// `--no-semantic`; semantic indexing therefore needs its own content hashes
/// so a later incremental semantic pass does not skip structurally-current but
/// semantically-stale files.
fn migrate_0003_semantic_files(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS semantic_files (
             chunk_table TEXT NOT NULL,
             path TEXT NOT NULL,
             content_hash TEXT NOT NULL,
             indexed_at INTEGER NOT NULL DEFAULT (unixepoch()),
             PRIMARY KEY (chunk_table, path)
         );",
    )?;
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_semantic_files_path ON semantic_files(path);",
    )?;
    Ok(())
}

/// Replace legacy path-only freshness with per-model-table state; discarding
/// old stamps forces semantic reindexing instead of reusing another model's hash.
fn migrate_0004_semantic_files_chunk_table(conn: &Connection) -> rusqlite::Result<()> {
    let has_chunk_table: i64 = conn.query_row(
        "SELECT COUNT(*) FROM pragma_table_info('semantic_files') WHERE name = 'chunk_table'",
        [],
        |row| row.get(0),
    )?;

    if has_chunk_table == 0 {
        conn.execute_batch(
            "DROP TABLE IF EXISTS semantic_files_path_only_backup;
             ALTER TABLE semantic_files RENAME TO semantic_files_path_only_backup;
             CREATE TABLE semantic_files (
                 chunk_table TEXT NOT NULL,
                 path TEXT NOT NULL,
                 content_hash TEXT NOT NULL,
                 indexed_at INTEGER NOT NULL DEFAULT (unixepoch()),
                 PRIMARY KEY (chunk_table, path)
             );
             DROP TABLE semantic_files_path_only_backup;
             CREATE INDEX IF NOT EXISTS idx_semantic_files_path ON semantic_files(path);",
        )?;
    } else {
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_semantic_files_path ON semantic_files(path);",
        )?;
    }
    Ok(())
}

/// Records the exact original model name and dimension for each vec0 chunk
/// table. Chunk table names are sanitized for SQLite identifiers, so the exact
/// metadata is the authoritative lookup key for no-embedder contexts.
fn migrate_0005_semantic_models(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS semantic_models (
             chunk_table TEXT PRIMARY KEY,
             model TEXT NOT NULL,
             dim INTEGER NOT NULL,
             indexed_at INTEGER NOT NULL DEFAULT (unixepoch())
         );
         CREATE INDEX IF NOT EXISTS idx_semantic_models_model ON semantic_models(model);",
    )?;
    Ok(())
}

/// DDL only: create missing vec0/FTS/vocab/path tables without a potentially
/// large rebuild. Write paths use capped FTS repair and path-sidecar sync;
/// read paths inspect health without rewriting.
pub(crate) fn ensure_chunk_table(
    conn: &Connection,
    table_name: &str,
    dim: usize,
) -> rusqlite::Result<()> {
    conn.execute_batch(&semantic_schema(table_name, dim))?;
    let fts = fts_table_name(table_name);
    conn.execute_batch(&fts_schema(&fts))?;
    conn.execute_batch(&fts_vocab_schema(&fts))?;
    conn.execute_batch(&path_sidecar_schema(&path_table_name(table_name)))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A superseded name that is also a live migration would be deleted and
    /// re-applied on every open; the two lists must stay disjoint.
    #[test]
    fn superseded_migrations_are_not_live_migrations() {
        for superseded in SUPERSEDED_MIGRATIONS {
            assert!(
                MIGRATIONS.iter().all(|(name, _)| name != superseded),
                "{superseded} is listed both as superseded and as a live migration"
            );
        }
    }

    const RACE_NAME: &str = "9998_race_probe";

    /// A migration whose body stamps its own name, standing in for a racing
    /// opener that committed the stamp while this one was running. A plain
    /// `INSERT` stamp after it violates the UNIQUE name; `OR IGNORE` does not.
    fn up_stamps_itself(conn: &Connection) -> rusqlite::Result<()> {
        conn.execute(
            "INSERT INTO schema_migrations (name) VALUES (?1)",
            rusqlite::params![RACE_NAME],
        )?;
        Ok(())
    }

    #[test]
    fn migration_stamp_already_written_inside_the_transaction_does_not_fail() {
        let conn = open_initialized();
        run_migration_list(&conn, &[(RACE_NAME, up_stamps_itself)])
            .expect("stamp written during `up` must be tolerated");
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM schema_migrations WHERE name = ?1",
                rusqlite::params![RACE_NAME],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);
    }

    /// The second connection that wins the race. Stashed in a static because
    /// `busy_handler` takes a plain `fn` pointer.
    static RACER: std::sync::Mutex<Option<Connection>> = std::sync::Mutex::new(None);

    /// Invoked when the migrating connection's `BEGIN IMMEDIATE` finds the
    /// racer holding the write lock: the racer stamps the migration and
    /// commits, then the migrator retries and must see the stamp under its
    /// own lock. Returns `true` (retry) only for that first invocation; a
    /// second busy signal means the lock is held by something else and the
    /// test should fail fast rather than spin.
    fn racer_stamps_and_releases(_attempt: i32) -> bool {
        let mut guard = RACER.lock().unwrap();
        match guard.take() {
            Some(racer) => {
                racer
                    .execute(
                        "INSERT INTO schema_migrations (name) VALUES (?1)",
                        rusqlite::params![RACE_NAME],
                    )
                    .unwrap();
                racer.execute_batch("COMMIT").unwrap();
                true
            }
            None => false,
        }
    }

    fn up_must_not_run(_conn: &Connection) -> rusqlite::Result<()> {
        Err(rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_MISUSE),
            Some("migration ran although a racing opener had stamped it".to_string()),
        ))
    }

    /// Stamp lands between the unlocked probe and the write lock: the
    /// re-probe under `BEGIN IMMEDIATE` must skip the migration. Without the
    /// re-probe the body runs a second time (here: errors on purpose).
    #[test]
    fn migration_stamped_by_a_racing_opener_between_probe_and_lock_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("race.db");
        let mut conn = Connection::open(&path).unwrap();
        init_db(&conn).unwrap();

        let racer = Connection::open(&path).unwrap();
        racer.execute_batch("BEGIN IMMEDIATE").unwrap();
        *RACER.lock().unwrap() = Some(racer);
        conn.busy_handler(Some(racer_stamps_and_releases)).unwrap();

        run_migration_list(&conn, &[(RACE_NAME, up_must_not_run)])
            .expect("racing stamp must be seen under the lock and skipped");
        assert!(
            RACER.lock().unwrap().is_none(),
            "the busy handler must have fired (BEGIN IMMEDIATE was blocked)"
        );
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM schema_migrations WHERE name = ?1",
                rusqlite::params![RACE_NAME],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn init_db_recreates_a_malformed_semantic_files_table() {
        for damage in [
            "DROP TABLE semantic_files;
             CREATE TABLE semantic_files(chunk_table TEXT, content_hash TEXT, indexed_at INTEGER)",
            "ALTER TABLE semantic_files RENAME COLUMN path TO legacy_path",
            "DROP TABLE semantic_files;
             CREATE TABLE semantic_files(chunk_table TEXT, path TEXT, content_hash TEXT, indexed_at INTEGER)",
            "DROP TABLE semantic_files;
             CREATE TABLE semantic_files(path TEXT PRIMARY KEY, content_hash TEXT NOT NULL,
                 indexed_at INTEGER NOT NULL DEFAULT (unixepoch()))",
        ] {
            let conn = open_initialized();
            conn.execute_batch(damage).unwrap();
            assert!(!semantic_files_shape_is_current(&conn).unwrap(), "{damage}");
            init_db(&conn).unwrap();
            assert!(semantic_files_shape_is_current(&conn).unwrap(), "{damage}");
            conn.execute(
                "INSERT INTO semantic_files(chunk_table, path, content_hash) VALUES ('t', 'a', 'h')
                 ON CONFLICT(chunk_table, path) DO UPDATE SET content_hash = excluded.content_hash",
                [],
            )
            .unwrap_or_else(|e| panic!("writer upsert after repair of {damage:?}: {e}"));
        }
    }

    #[test]
    fn init_db_leaves_a_newer_binarys_semantic_files_alone() {
        for newer in [
            "breaking_0099_semantic_files_rev",
            "0099_semantic_files_rev",
        ] {
            let conn = open_initialized();
            conn.execute_batch(
                "DROP TABLE semantic_files;
                 CREATE TABLE semantic_files(chunk_table TEXT NOT NULL, path TEXT NOT NULL,
                     model_rev TEXT NOT NULL, content_hash TEXT NOT NULL,
                     indexed_at INTEGER NOT NULL DEFAULT (unixepoch()),
                     PRIMARY KEY (chunk_table, path, model_rev));
                 INSERT INTO semantic_files(chunk_table, path, model_rev, content_hash)
                     VALUES ('t', 'newer.rs', 'r', 'h');",
            )
            .unwrap();
            conn.execute("INSERT INTO schema_migrations(name) VALUES (?1)", [newer])
                .unwrap();
            let _ = init_db(&conn);
            let rows: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM semantic_files WHERE model_rev = 'r'",
                    [],
                    |r| r.get(0),
                )
                .unwrap_or_else(|e| panic!("{newer}: newer table was rewritten: {e}"));
            assert_eq!(rows, 1, "{newer}");
        }
    }

    #[test]
    fn init_db_keeps_a_current_semantic_files_table() {
        let conn = open_initialized();
        conn.execute(
            "INSERT INTO semantic_files(chunk_table, path, content_hash) VALUES ('t', 'a', 'h')",
            [],
        )
        .unwrap();
        init_db(&conn).unwrap();
        let rows: i64 = conn
            .query_row("SELECT COUNT(*) FROM semantic_files", [], |r| r.get(0))
            .unwrap();
        assert_eq!(rows, 1);
    }

    fn open_initialized() -> Connection {
        let conn = Connection::open_in_memory().expect("open in-memory db");
        init_db(&conn).expect("init_db");
        conn
    }

    fn pragma_string(conn: &Connection, name: &str) -> String {
        conn.query_row(&format!("PRAGMA {name}"), [], |r| r.get::<_, String>(0))
            .unwrap_or_else(|e| panic!("PRAGMA {name}: {e}"))
    }

    fn pragma_int(conn: &Connection, name: &str) -> i64 {
        conn.query_row(&format!("PRAGMA {name}"), [], |r| r.get::<_, i64>(0))
            .unwrap_or_else(|e| panic!("PRAGMA {name}: {e}"))
    }

    #[test]
    fn init_db_sets_wal_journal_mode() {
        let conn = open_initialized();
        // In-memory DBs report "memory" not "wal"; only file-backed DBs
        // honor journal_mode=WAL. Verify the file-backed path separately.
        let mode = pragma_string(&conn, "journal_mode");
        assert_eq!(mode, "memory", "in-memory db journal_mode is 'memory'");
    }

    #[test]
    fn init_db_sets_wal_on_file_backed_db() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("idx.db");
        let conn = Connection::open(&path).expect("open file db");
        init_db(&conn).expect("init_db");
        let mode = pragma_string(&conn, "journal_mode");
        assert_eq!(mode.to_lowercase(), "wal", "expected WAL journal mode");
    }

    /// A reader holding an open transaction on a database still in rollback
    /// mode blocks the switch into WAL. The busy timeout must already be set so
    /// init_db waits for the reader instead of failing at once and leaving the
    /// database in `delete` mode.
    #[test]
    fn init_db_waits_for_a_reader_before_switching_to_wal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("fresh.db");
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let reader_path = path.clone();
        let reader = std::thread::spawn(move || {
            let reader = Connection::open(&reader_path).expect("open reader");
            assert_eq!(
                pragma_string(&reader, "journal_mode").to_lowercase(),
                "delete",
                "fresh database must start in rollback mode"
            );
            reader.execute_batch("BEGIN").expect("begin read txn");
            let _: i64 = reader
                .query_row("SELECT COUNT(*) FROM sqlite_master", [], |r| r.get(0))
                .expect("read under the open transaction");
            ready_tx.send(()).expect("signal ready");
            std::thread::sleep(std::time::Duration::from_millis(500));
            reader.execute_batch("COMMIT").expect("end read txn");
        });
        ready_rx.recv().expect("reader ready");

        let conn = Connection::open(&path).expect("open file db");
        // rusqlite installs a 5 s busy timeout on open; clear it so the test
        // pins init_db's own ordering rather than the driver default.
        conn.busy_timeout(std::time::Duration::ZERO)
            .expect("clear driver default busy timeout");
        init_db(&conn).expect("init_db must wait for the reader, not fail on SQLITE_BUSY");
        assert_eq!(
            pragma_string(&conn, "journal_mode").to_lowercase(),
            "wal",
            "the switch must complete once the reader releases its lock"
        );
        reader.join().expect("reader thread");
    }

    #[test]
    fn init_db_sets_foreign_keys_on() {
        let conn = open_initialized();
        assert_eq!(pragma_int(&conn, "foreign_keys"), 1);
    }

    fn open_with_chunk_table(table: &str, dim: usize) -> Connection {
        init_vec_extension();
        let conn = Connection::open_in_memory().expect("open in-memory db");
        init_db(&conn).expect("init_db");
        ensure_chunk_table(&conn, table, dim).expect("ensure_chunk_table");
        conn
    }

    fn insert_chunk_pair(conn: &Connection, table: &str, id: i64, content: &str) {
        // dim=2 → embedding is 8 zero bytes.
        conn.execute(
            &format!(
                "INSERT INTO \"{table}\"(id, file_path, language, content, start_line, end_line, embedding)
                 VALUES (?1, 'a.rs', 'rust', ?2, 1, 2, X'0000000000000000')"
            ),
            rusqlite::params![id, content],
        )
        .expect("insert chunk row");
        conn.execute(
            &format!(
                "INSERT INTO \"{}\"(rowid, content, file_path, language, start_line, end_line)
                 VALUES (?1, ?2, 'a.rs', 'rust', 1, 2)",
                fts_table_name(table)
            ),
            rusqlite::params![id, content],
        )
        .expect("insert fts row");
    }

    #[test]
    fn repair_fts_sidecar_repairs_equal_count_max_rowid_divergence() {
        let table = "chunks_repairtest_2";
        let conn = open_with_chunk_table(table, 2);
        insert_chunk_pair(&conn, table, 1, "fn one");
        insert_chunk_pair(&conn, table, 2, "fn two");

        // Equal counts conceal drift; differing maximum IDs must trigger repair.
        conn.execute(&format!("DELETE FROM \"{table}\" WHERE id = 2"), [])
            .unwrap();
        conn.execute(
            &format!(
                "INSERT INTO \"{table}\"(id, file_path, language, content, start_line, end_line, embedding)
                 VALUES (3, 'a.rs', 'rust', 'fn three', 5, 6, X'0000000000000000')"
            ),
            [],
        )
        .unwrap();

        let fts = fts_table_name(table);
        repair_fts_sidecar(&conn, table, &fts).expect("repair");

        let fts_rowids: Vec<i64> = {
            let mut stmt = conn
                .prepare(&format!("SELECT rowid FROM \"{fts}\" ORDER BY rowid"))
                .unwrap();
            stmt.query_map([], |r| r.get(0))
                .unwrap()
                .collect::<rusqlite::Result<Vec<_>>>()
                .unwrap()
        };
        assert_eq!(fts_rowids, vec![1, 3], "fts must mirror the chunk table");
        let content: String = conn
            .query_row(
                &format!("SELECT content FROM \"{fts}\" WHERE rowid = 3"),
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(content, "fn three");
    }

    #[test]
    fn fts_health_detects_same_count_same_max_different_membership() {
        let table = "chunks_membership_2";
        let conn = open_with_chunk_table(table, 2);
        insert_chunk_pair(&conn, table, 1, "fn one");
        insert_chunk_pair(&conn, table, 2, "fn two");
        let fts = fts_table_name(table);
        conn.execute(&format!("DELETE FROM \"{table}\" WHERE id = 2"), [])
            .unwrap();
        conn.execute(
            &format!(
                "INSERT INTO \"{table}\"(id, file_path, language, content, start_line, end_line, embedding)
                 VALUES (3, 'a.rs', 'rust', 'fn three', 5, 6, X'0000000000000000')"
            ),
            [],
        )
        .unwrap();
        conn.execute(&format!("DELETE FROM \"{fts}\" WHERE rowid IN (1, 2)"), [])
            .unwrap();
        conn.execute(
            &format!(
                "INSERT INTO \"{fts}\"(rowid, content, file_path, language, start_line, end_line)
                 VALUES (2, 'stale', 'a.rs', 'rust', 1, 2), (3, 'fn three', 'a.rs', 'rust', 5, 6)"
            ),
            [],
        )
        .unwrap();
        assert_eq!(
            fts_sidecar_health(&conn, table, &fts).unwrap(),
            FtsSidecarHealth::Diverged {
                chunk_rows: 2,
                fts_rows: 2
            }
        );
        assert_eq!(
            repair_fts_sidecar_capped(&conn, table, &fts, FTS_REPAIR_ROW_CAP).unwrap(),
            FtsRepairOutcome::Repaired { rows: 2 }
        );
        assert_eq!(
            fts_sidecar_health(&conn, table, &fts).unwrap(),
            FtsSidecarHealth::InSync
        );
        let stale: i64 = conn
            .query_row(
                &format!("SELECT COUNT(*) FROM \"{fts}\" WHERE \"{fts}\" MATCH 'stale'"),
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            stale, 0,
            "the repaired sidecar must not keep the deleted row"
        );
    }

    #[test]
    fn repair_fts_sidecar_still_repairs_count_mismatch() {
        let table = "chunks_repaircount_2";
        let conn = open_with_chunk_table(table, 2);
        insert_chunk_pair(&conn, table, 1, "fn one");
        let fts = fts_table_name(table);
        conn.execute(&format!("DELETE FROM \"{fts}\""), []).unwrap();

        repair_fts_sidecar(&conn, table, &fts).expect("repair");

        let n: i64 = conn
            .query_row(&format!("SELECT COUNT(*) FROM \"{fts}\""), [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1, "fts must be rebuilt from the chunk table");
    }

    #[test]
    fn init_db_sets_busy_timeout() {
        let conn = open_initialized();
        let timeout_ms = pragma_int(&conn, "busy_timeout");
        assert!(
            timeout_ms >= 5000,
            "expected busy_timeout >= 5000ms, got {timeout_ms}",
        );
    }

    #[test]
    fn capped_repair_skips_over_cap_and_repairs_under_it() {
        let table = "chunks_repaircap_2";
        let conn = open_with_chunk_table(table, 2);
        insert_chunk_pair(&conn, table, 1, "fn one");
        insert_chunk_pair(&conn, table, 2, "fn two");
        let fts = fts_table_name(table);
        conn.execute(&format!("DELETE FROM \"{fts}\""), []).unwrap();

        assert_eq!(
            repair_fts_sidecar_capped(&conn, table, &fts, 1).unwrap(),
            FtsRepairOutcome::SkippedOverCap { chunk_rows: 2 }
        );
        assert_eq!(
            fts_sidecar_health(&conn, table, &fts).unwrap(),
            FtsSidecarHealth::Diverged {
                chunk_rows: 2,
                fts_rows: 0
            }
        );

        assert_eq!(
            repair_fts_sidecar_capped(&conn, table, &fts, FTS_REPAIR_ROW_CAP).unwrap(),
            FtsRepairOutcome::Repaired { rows: 2 }
        );
        assert_eq!(
            fts_sidecar_health(&conn, table, &fts).unwrap(),
            FtsSidecarHealth::InSync
        );
        assert_eq!(
            repair_fts_sidecar_capped(&conn, table, &fts, 0).unwrap(),
            FtsRepairOutcome::InSync
        );
    }

    #[test]
    fn init_db_read_only_sets_raised_busy_timeout() {
        let conn = Connection::open_in_memory().expect("open in-memory db");
        init_db_read_only(&conn).expect("init_db_read_only");
        let timeout_ms = pragma_int(&conn, "busy_timeout");
        assert_eq!(
            timeout_ms, READ_BUSY_TIMEOUT_MS,
            "read-only opens must carry the raised busy timeout"
        );
        assert!(
            timeout_ms > 5000,
            "readers must wait longer than the 5 s write-path window"
        );
    }

    #[test]
    fn init_db_double_run_does_not_reapply_migrations() {
        let conn = open_initialized();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM schema_migrations", [], |r| r.get(0))
            .unwrap();
        assert!(count > 0, "fresh init_db must record migrations");
        init_db(&conn).expect("second init_db");
        let again: i64 = conn
            .query_row("SELECT COUNT(*) FROM schema_migrations", [], |r| r.get(0))
            .unwrap();
        assert_eq!(again, count, "second init_db must be a registry no-op");
    }

    #[test]
    fn feature_entrypoint_migration_preserves_existing_features() {
        let conn = open_initialized();
        conn.execute_batch("ALTER TABLE features DROP COLUMN entrypoints;
            DELETE FROM schema_migrations WHERE name = '0029_feature_entrypoints';
            INSERT INTO features(feature_id,title,summary,kind,source,confidence,entry_path,language,tags)
            VALUES('feat_legacy','Legacy','kept','library','php-ext','high','ext/demo/config.m4','php','[]');
            INSERT INTO feature_files(feature_id,path,role,reason)
            VALUES('feat_legacy','ext/demo/demo.c','owned','source');").unwrap();
        init_db(&conn).unwrap();
        let retained: (String, String, String) = conn
            .query_row(
                "SELECT title, summary, entrypoints FROM features WHERE feature_id='feat_legacy'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(retained, ("Legacy".into(), "kept".into(), "[]".into()));
        assert_eq!(
            conn.query_row(
                "SELECT COUNT(*) FROM feature_files WHERE feature_id='feat_legacy'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
            1
        );
        init_db(&conn).unwrap();
        assert_eq!(
            conn.query_row(
                "SELECT entrypoints FROM features WHERE feature_id='feat_legacy'",
                [],
                |row| row.get::<_, String>(0)
            )
            .unwrap(),
            "[]"
        );
    }
    /// What a binary without the migration `missing` reports on this index.
    fn refusal_without(conn: &Connection, missing: &str) -> String {
        let older: Vec<&str> = MIGRATIONS
            .iter()
            .map(|(name, _)| *name)
            .filter(|name| *name != missing)
            .collect();
        assert_eq!(older.len() + 1, MIGRATIONS.len());
        // What an older binary's `unknown_migrations` would report.
        let unknown: Vec<String> = conn
            .prepare("SELECT name FROM schema_migrations ORDER BY name")
            .unwrap()
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .map(Result::unwrap)
            .filter(|name| !older.contains(&name.as_str()))
            .collect();
        refuse_breaking_unknown_migrations(&unknown)
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn older_binary_refuses_an_index_with_python_import_sites() {
        let error = refusal_without(&open_initialized(), "breaking_0037_python_import_sites");
        assert!(
            error.contains("breaking migration \"breaking_0037_python_import_sites\""),
            "{error}"
        );
    }

    /// The statement 0.68.1 writes import mappings with fails here, so that
    /// binary must refuse the index before it gets there.
    #[test]
    fn older_binary_refuses_an_index_with_import_targets() {
        let conn = open_initialized();
        let error = conn
            .execute(
                "INSERT OR REPLACE INTO js_import_mappings (importer, spec, mapped) VALUES (?1, ?2, ?3)",
                ["a.ts", "@/b", "./b"],
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("NOT NULL"), "{error}");
        let error = refusal_without(&conn, "breaking_0038_js_import_targets");
        assert!(
            error.contains("breaking migration \"breaking_0038_js_import_targets\""),
            "{error}"
        );
    }

    #[test]
    fn python_binding_migration_is_additive_and_preserves_legacy_references() {
        let conn = open_initialized();
        conn.execute_batch("DROP TABLE python_bindings;
            DELETE FROM schema_migrations WHERE name = '0026_python_bindings';
            INSERT INTO files(id,path,language,content_hash) VALUES(101,'legacy.py','python','legacy');
            INSERT INTO refs(from_file_id,to_name,to_name_tail,kind,line,col)
            VALUES(101,'patch','patch','call',1,0);").unwrap();
        init_db(&conn).unwrap();
        let refs: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM refs WHERE from_file_id=101",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let evidence: i64 = conn
            .query_row("SELECT COUNT(*) FROM python_bindings", [], |r| r.get(0))
            .unwrap();
        assert_eq!(refs, 1);
        assert_eq!(evidence, 0);
    }
    #[test]
    fn signature_migration_preserves_legacy_symbols_and_unknown_fields() {
        let conn = open_initialized();
        conn.execute_batch("ALTER TABLE symbols DROP COLUMN signature;
            ALTER TABLE symbols DROP COLUMN arity;
            ALTER TABLE symbols DROP COLUMN parameters;
            ALTER TABLE symbols DROP COLUMN return_type;
            DELETE FROM schema_migrations WHERE name = '0027_symbol_signatures';
            INSERT INTO files(id,path,language,content_hash) VALUES(101,'legacy.c','c','legacy');
            INSERT INTO symbols(file_id,name,qualified_name,kind,line_start,line_end,col_start,col_end,visibility)
            VALUES(101,'run','run','function',1,2,0,1,'file');").unwrap();
        init_db(&conn).unwrap();
        let row: (String, String, Option<String>, Option<String>, Option<String>, Option<String>) = conn.query_row(
            "SELECT name, visibility, signature, arity, parameters, return_type FROM symbols WHERE file_id=101",
            [], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?)),
        ).unwrap();
        assert_eq!(row, ("run".into(), "file".into(), None, None, None, None));
        init_db(&conn).unwrap();
        assert_eq!(
            conn.query_row("SELECT COUNT(*) FROM symbols WHERE file_id=101", [], |r| {
                r.get::<_, i64>(0)
            })
            .unwrap(),
            1
        );
    }
    #[test]
    fn legacy_git_state_update_invalidates_exclusion_fingerprint() {
        let conn = open_initialized();
        conn.execute(
            "INSERT INTO git_index_state(id, last_sha, last_indexed_at, exclude_fingerprint)
             VALUES (1, 'sha-a', 1, 'policy-a')",
            [],
        )
        .unwrap();
        conn.execute(
            "UPDATE git_index_state SET last_sha = 'sha-b', last_indexed_at = 2",
            [],
        )
        .unwrap();
        let fingerprint: Option<String> = conn
            .query_row(
                "SELECT exclude_fingerprint FROM git_index_state WHERE id = 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(fingerprint.is_none());
    }

    #[test]
    fn author_event_migration_upgrades_and_preserves_existing_events() {
        let conn = Connection::open_in_memory().unwrap();
        init_db(&conn).unwrap();
        conn.execute_batch(
            "DROP TABLE git_author_events;
             DROP TABLE git_author_state;
             DELETE FROM schema_migrations WHERE name = '0018_git_author_events';",
        )
        .unwrap();
        init_db(&conn).unwrap();
        let state: i64 = conn
            .query_row("SELECT COUNT(*) FROM git_author_state", [], |r| r.get(0))
            .unwrap();
        assert_eq!(state, 0);
        conn.execute_batch(
            "INSERT INTO git_author_events VALUES ('src/a.rs', 'abc', 'email:author@example.com', 123);
             INSERT INTO git_author_state VALUES (1, 1);",
        ).unwrap();
        migrate_0018_git_author_events(&conn).unwrap();
        init_db(&conn).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM git_author_events", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
        let complete: bool = conn
            .query_row("SELECT complete FROM git_author_state", [], |r| r.get(0))
            .unwrap();
        assert!(complete);
    }

    #[test]
    fn concurrent_init_db_opens_both_succeed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("idx.db");
        // Pre-create so both threads open an existing file.
        {
            let conn = Connection::open(&path).expect("open file db");
            init_db(&conn).expect("seed init_db");
        }
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let path = path.clone();
                std::thread::spawn(move || {
                    let conn = Connection::open(&path).expect("open file db");
                    init_db(&conn).expect("concurrent init_db must succeed");
                })
            })
            .collect();
        for h in handles {
            h.join().expect("init_db thread panicked");
        }
    }

    /// The chunked backfill must cover every row past the first page:
    /// 1200 rows (> 2 pages of 500) across all four `name_tail`
    /// delimiters, verified row-by-row against the Rust implementation.
    #[test]
    fn name_tail_backfill_pages_past_first_chunk() {
        let conn = open_initialized();
        conn.execute(
            "INSERT INTO files (id, path, language, content_hash) VALUES (1, 'a.rs', 'rust', 'x')",
            [],
        )
        .unwrap();
        let cases = [
            "App\\Http\\Controllers\\Foo",
            "mod::sub::bar",
            "fmt.Println",
            "a/b/c",
            "plain",
        ];
        {
            // `line` carries the loop index: migration 0013's unique index
            // on (from_file_id, to_name, kind, line, col) rejects 1200
            // rows that differ only in `to_name` cycling over 5 values.
            let mut ins = conn
                .prepare(
                    "INSERT INTO refs (from_file_id, to_name, kind, line, col)
                     VALUES (1, ?1, 'call', ?2, 1)",
                )
                .unwrap();
            for i in 0..1200 {
                ins.execute(rusqlite::params![cases[i % cases.len()], i as i64])
                    .unwrap();
            }
        }
        backfill_refs_name_tail(&conn).expect("chunked backfill");
        let tails: Vec<String> = {
            let mut stmt = conn
                .prepare("SELECT to_name_tail FROM refs ORDER BY id")
                .unwrap();
            stmt.query_map([], |r| r.get(0))
                .unwrap()
                .collect::<rusqlite::Result<Vec<_>>>()
                .unwrap()
        };
        assert_eq!(tails.len(), 1200);
        for (i, tail) in tails.iter().enumerate() {
            assert_eq!(
                tail,
                name_tail(cases[i % cases.len()]),
                "row {i} tail mismatch"
            );
        }
    }

    #[test]
    fn chunk_ddl_escapes_quote_in_table_name() {
        let ddl = semantic_schema("chunks_evil\"_2", 2);
        assert!(
            ddl.contains("\"chunks_evil\"\"_2\""),
            "vec0 DDL must double the embedded quote, got: {ddl}"
        );
        let fts = fts_schema("chunks_evil\"_2_fts");
        assert!(
            fts.contains("\"chunks_evil\"\"_2_fts\""),
            "FTS DDL must double the embedded quote, got: {fts}"
        );
        init_vec_extension();
        let conn = Connection::open_in_memory().expect("open in-memory db");
        init_db(&conn).expect("init_db");
        ensure_chunk_table(&conn, "chunks_evil\"_2", 2).expect("ensure_chunk_table");
        let n: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'chunks_evil\"_2'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(n, 1, "quoted table must exist under its literal name");
    }
}
