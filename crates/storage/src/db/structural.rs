//! Files / symbols / refs / dependencies.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::Result;
use codesage_protocol::handle::mark_overloads;
use codesage_protocol::js_paths::{JsImportLoads, JsLoad};
use codesage_protocol::php::{PhpName, PhpNameKind};
use codesage_protocol::python::{PythonBindingTarget, PythonBindings};
use codesage_protocol::{
    CallableSignature, DependencyEntry, FileInfo, Handle, Language, RationaleEntry, Reference,
    ReferenceKind, Symbol, SymbolKind, TrustBoundary, Visibility,
};
use rusqlite::{OptionalExtension, params};

use super::python_sites::{self, ImportSiteInterner};
use crate::schema::{IMPORT_EDGE_KINDS_SQL, name_tail};

/// A reference is test code when its enclosing definition is, or when the
/// whole file is. Derived per row; `refs` stores no flag of its own.
///
/// `refs.from_symbol` holds the innermost enclosing definition's qualified
/// name, which is not unique per file: a Rust `#[cfg(test)] mod tests { fn
/// setup() }` and a product `fn setup()` in the same file share the bare key.
/// The reference's own line picks the narrowest definition whose recorded
/// range contains it; only when no range matches does the name-only aggregate
/// answer.
const REF_IS_TEST_SQL: &str = "(f.is_test <> 0 OR COALESCE( \
     (SELECT s.is_test FROM symbols s \
        WHERE s.file_id = r.from_file_id AND s.qualified_name = r.from_symbol \
          AND s.line_start <= r.line AND r.line <= s.line_end \
        ORDER BY (s.line_end - s.line_start), s.line_start LIMIT 1), \
     (SELECT MAX(s.is_test) FROM symbols s \
        WHERE s.file_id = r.from_file_id AND s.qualified_name = r.from_symbol), \
     0) <> 0)";

// Projecting `visibility` in the first branch prevents SQLite from choosing a
// full-file covering scan on `uq_symbols_identity(file_id=?)` over the
// two-column seek on `idx_symbols_file_qualified(file_id, qualified_name)`.
const OVERLOAD_LINE_COUNT_SQL: &str = "SELECT line_start, COUNT(*), MAX(visibility) FROM (
     SELECT line_start, visibility FROM symbols
     WHERE file_id = ?1 AND qualified_name = ?2 AND ?2 != ''
     UNION ALL
     SELECT line_start, NULL AS visibility FROM symbols
     WHERE file_id = ?1 AND qualified_name = '' AND name = ?2
 ) GROUP BY line_start";

/// `refs.lazy` value for a [`Reference::type_checking`] row. Every reader that
/// only asks whether a row is lazy tests `lazy <> 0` or `MIN(lazy) = 0`.
pub(crate) const LAZY_TYPE_CHECKING: i64 = 2;

pub(crate) fn lazy_column(r: &Reference) -> i64 {
    if r.type_checking {
        LAZY_TYPE_CHECKING
    } else {
        i64::from(r.lazy)
    }
}

/// The directives that can name a symbol. CROSS JOIN pins refs as the outer
/// loop; left to the planner, a join from files visits every call site.
fn symbol_import_refs_sql() -> String {
    format!(
        "SELECT r.from_file_id, r.to_name, r.lazy
         FROM refs r
         CROSS JOIN files f_from ON r.from_file_id = f_from.id
         WHERE r.kind IN {IMPORT_EDGE_KINDS_SQL}
           AND (r.kind IN ('import', 'include', 'inheritance', 'trait_use')
                OR (r.kind = 'import_binding' AND f_from.language = 'python'))
           AND NOT (r.kind = 'import' AND f_from.language IN ('go', 'javascript', 'typescript'))
           AND f_from.language <> 'python'"
    )
}

/// The files defining what a directive naming ?1 joins: every definition with
/// that qualified name, and the definitions with that bare name when they all
/// sit in one file.
const IMPORT_NAME_FILES_SQL: &str = r#"
    SELECT DISTINCT s.file_id
    FROM symbols s
    CROSS JOIN files f_to ON s.file_id = f_to.id
    WHERE (
        s.qualified_name = ?1
        OR (
          s.name = ?1
          AND NOT EXISTS (
            SELECT 1
            FROM symbols s2
            WHERE s2.name = ?1
              AND s2.file_id <> s.file_id
              AND NOT (
                (s2.kind = 'method' OR (s2.kind = 'function' AND s2.name <> s2.qualified_name))
                AND EXISTS (SELECT 1 FROM files f2 WHERE f2.id = s2.file_id AND f2.language = 'c')
              )
          )
        )
      )
      AND NOT (f_to.language = 'c' AND (
        s.kind = 'method' OR (s.kind = 'function' AND ?1 <> s.qualified_name)
      ))
"#;

fn python_file_import_refs_sql() -> String {
    format!(
        "SELECT f.path, r.to_name, r.line, r.col, r.lazy FROM refs r JOIN files f ON f.id = r.from_file_id
         WHERE r.kind IN {IMPORT_EDGE_KINDS_SQL} AND f.language = 'python' AND r.kind = 'import'"
    )
}

fn path_import_refs_sql() -> String {
    format!(
        "SELECT f.path, r.to_name, MIN(r.lazy), COALESCE(r.macro_mask, 0) AS load
         FROM refs r JOIN files f ON r.from_file_id = f.id
         WHERE r.kind IN {IMPORT_EDGE_KINDS_SQL}
           AND ((r.kind = 'import' AND f.language IN ('javascript', 'typescript', 'go'))
                OR (r.kind = 'include' AND f.language IN ('c', 'cpp')))
         GROUP BY f.path, r.to_name, load"
    )
}

fn js_import_loads_sql() -> String {
    format!(
        "SELECT f.path, r.to_name, MIN(COALESCE(r.macro_mask, 0)), MAX(COALESCE(r.macro_mask, 0))
         FROM refs r JOIN files f ON r.from_file_id = f.id
         WHERE r.kind IN {IMPORT_EDGE_KINDS_SQL} AND r.kind = 'import'
           AND f.language IN ('javascript', 'typescript')
         GROUP BY f.path, r.to_name
         ORDER BY f.path, r.to_name"
    )
}

fn import_include_refs_all_sql() -> String {
    format!(
        "SELECT DISTINCT f.path, r.to_name
         FROM refs r
         JOIN files f ON r.from_file_id = f.id
         WHERE r.kind IN {IMPORT_EDGE_KINDS_SQL} AND r.kind IN ('import', 'include')"
    )
}

fn file_import_references_sql() -> String {
    format!(
        "SELECT f.path, r.from_symbol, r.to_name, r.kind, r.line, r.col, r.lazy, {REF_IS_TEST_SQL}, r.macro_mask
         FROM refs r JOIN files f ON r.from_file_id = f.id
         WHERE r.kind IN {IMPORT_EDGE_KINDS_SQL} AND r.kind IN ('import', 'include')
         ORDER BY f.path, r.line, r.col, r.to_name"
    )
}

/// Files that import `?1`: direct path imports, then refs naming one of its
/// symbols. Used by `list_file_dependencies`; a plan test pins its shape.
/// Each symbol match keeps only the kinds named in the outer kind condition
/// (`import`, `import_binding`, `include`) before those rows are joined
/// back to refs and files. The outer query admits `import_binding` only from
/// Python files and then excludes Python files, so only `import` and
/// `include` rows reach the result.
const IMPORTED_BY_SQL: &str = "SELECT DISTINCT f.path
             FROM refs r JOIN files f ON r.from_file_id = f.id
             WHERE r.to_name = ?1
               AND r.kind IN ('import', 'include')
               AND f.language NOT IN ('javascript', 'typescript', 'python', 'go')
               AND f.path <> ?1
             UNION
             SELECT f_from.path
             FROM (
               SELECT r.id AS ref_id
               FROM files f_to
               JOIN symbols s ON s.file_id = f_to.id
               JOIN refs r ON r.to_name = s.qualified_name
               WHERE f_to.path = ?1
                 AND NOT (s.kind = 'method' AND f_to.language = 'c')
                 AND r.kind IN ('import', 'import_binding', 'include')
               UNION ALL
               SELECT r.id
               FROM files f_to
               JOIN symbols s ON s.file_id = f_to.id
               JOIN refs r ON r.to_name = '\\' || s.qualified_name COLLATE NOCASE
               JOIN files f_from ON r.from_file_id = f_from.id
               WHERE f_to.path = ?1
                 AND f_from.language = 'php'
                 AND instr(r.to_name, '\\') > 0
                 AND instr(s.qualified_name, '\\') = 0
                 AND s.kind IN ('class', 'interface', 'trait', 'enum')
                 AND r.kind IN ('import', 'import_binding', 'include')
               UNION ALL
               SELECT r.id
               FROM files f_to
               JOIN symbols s ON s.file_id = f_to.id
               JOIN refs r ON r.to_name = s.name
               WHERE f_to.path = ?1
                 AND NOT (f_to.language = 'c' AND (
                   s.kind = 'method' OR (s.kind = 'function' AND s.name <> s.qualified_name)
                 ))
                 AND NOT EXISTS (
                   SELECT 1
                   FROM symbols s2
                   WHERE s2.name = r.to_name
                     AND s2.file_id <> s.file_id
                     AND NOT (
                       (s2.kind = 'method' OR (s2.kind = 'function' AND s2.name <> s2.qualified_name))
                       AND EXISTS (SELECT 1 FROM files f2 WHERE f2.id = s2.file_id AND f2.language = 'c')
                     )
                 )
                 AND r.kind IN ('import', 'import_binding', 'include')
             ) m
             JOIN refs r ON r.id = m.ref_id
             JOIN files f_from ON r.from_file_id = f_from.id
             WHERE (r.kind IN ('import', 'include')
                    OR (r.kind = 'import_binding' AND f_from.language = 'python'))
               AND NOT (r.kind = 'import' AND f_from.language IN ('go', 'javascript', 'typescript'))
               AND f_from.language <> 'python'
               AND f_from.path <> ?1
             ORDER BY 1";

// `CROSS JOIN` pins the join order: driving from the `files.path` range keeps a
// directory with no relative imports from scanning every relative import row.
const PYTHON_RELATIVE_IMPORT_IN_DIRECTORY: &str =
    "SELECT 1 FROM files f CROSS JOIN refs r ON f.id = r.from_file_id
     WHERE f.path >= ?1 || '/' AND f.path < ?1 || '0'
       AND instr(substr(f.path, length(?1) + 2), '/') = 0
       AND f.language = 'python' AND r.kind = 'import'
       AND r.to_name >= '.' AND r.to_name < '/'
     LIMIT 1";

/// Memoized [`Database::python_directory_imported_as_package`] answers for one
/// resolution pass, so many imports from one directory probe it once.
#[derive(Debug, Default)]
pub struct PythonPackageProbes {
    answers: std::cell::RefCell<HashMap<String, bool>>,
    queries: std::cell::Cell<usize>,
}

impl PythonPackageProbes {
    /// Database probes issued so far; cache hits do not count.
    pub fn queries(&self) -> usize {
        self.queries.get()
    }
}

/// Cross-file import pairs split by whether any load-time directive joins them.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ImportPairs {
    pub eager: Vec<(String, String)>,
    pub lazy_only: Vec<(String, String)>,
}

/// Directives of one file that load one module specifier or include one path
/// the same way; see [`Database::path_import_refs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathImport {
    pub from: String,
    pub spec: String,
    /// `Import` in every language but JavaScript and TypeScript.
    pub load: JsLoad,
    /// Every one of the directives is lazy.
    pub lazy_only: bool,
}

use super::{
    Database, get_index_state, row_enum, row_reference_kind, row_symbol_kind, set_index_state,
};

/// Malformed auxiliary rationale must not prevent reading the symbol.
fn deserialize_rationale(s: &str) -> Vec<RationaleEntry> {
    serde_json::from_str(s).unwrap_or_default()
}

/// Map a `(name, qualified_name, kind, path, line_start, line_end, col_start,
/// col_end, rationale, visibility, is_test, signature, arity, parameters,
/// return_type)` row into a `Symbol`. The column
/// order is shared by `find_symbols`, `symbols_for_files`, and
/// `symbols_for_file`. An unrecognized visibility string reads as unknown.
fn row_to_symbol(row: &rusqlite::Row<'_>) -> rusqlite::Result<Symbol> {
    let kind_str: String = row.get(2)?;
    let rationale_json: String = row.get(8)?;
    let visibility: Option<String> = row.get(9)?;
    let is_test: i64 = row.get(10)?;
    let signature = row
        .get::<_, Option<String>>(11)?
        .map(|declaration| {
            let arity = row
                .get::<_, Option<String>>(12)?
                .map(|json| {
                    serde_json::from_str(&json).map_err(|error| {
                        rusqlite::Error::FromSqlConversionFailure(
                            12,
                            rusqlite::types::Type::Text,
                            Box::new(error),
                        )
                    })
                })
                .transpose()?;
            let parameters: String = row.get(13)?;
            let parameters = serde_json::from_str(&parameters).map_err(|error| {
                rusqlite::Error::FromSqlConversionFailure(
                    13,
                    rusqlite::types::Type::Text,
                    Box::new(error),
                )
            })?;
            Ok::<_, rusqlite::Error>(CallableSignature {
                declaration,
                arity,
                parameters,
                returns: row.get(14)?,
            })
        })
        .transpose()?;
    Ok(Symbol {
        name: row.get(0)?,
        qualified_name: row.get(1)?,
        kind: row_symbol_kind(&kind_str)?,
        file_path: row.get(3)?,
        line_start: row.get(4)?,
        line_end: row.get(5)?,
        col_start: row.get(6)?,
        col_end: row.get(7)?,
        rationale: deserialize_rationale(&rationale_json),
        visibility: visibility.as_deref().and_then(Visibility::parse),
        signature,
        is_test: is_test != 0,
        overloaded: false,
        same_line_overload: false,
    })
}

fn row_to_file_lang(row: &rusqlite::Row<'_>) -> rusqlite::Result<(i64, String, Language)> {
    let id: i64 = row.get(0)?;
    let path: String = row.get(1)?;
    let lang_str: String = row.get(2)?;
    Ok((id, path, row_enum(&lang_str, Language::parse, "Language")?))
}

/// Borrowed fingerprint row for insertion. `fp` is the MinHash signature.
pub struct FingerprintInput<'a> {
    pub name: &'a str,
    pub kind: &'a str,
    pub line_start: u32,
    pub line_end: u32,
    pub leaf_count: u32,
    pub fp: &'a [u64],
}

/// Owned fingerprint row as read back, with its file path and language.
#[derive(Debug, Clone)]
pub struct StoredFingerprint {
    pub file_path: String,
    pub language: String,
    pub name: String,
    pub kind: String,
    pub line_start: u32,
    pub line_end: u32,
    pub leaf_count: u32,
    pub fp: Vec<u64>,
}

/// One definition's place, with what a caller needs to rank its file.
#[derive(Debug, Clone)]
pub struct DefinitionSite {
    pub file_path: String,
    pub language: String,
    /// Stored flag and the interpretation that wrote it, as in
    /// [`Database::file_test_flags`].
    pub is_test_file: bool,
    pub interpretation: Option<String>,
    pub qualified_name: String,
    pub line_start: u32,
}

fn fp_to_blob(fp: &[u64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(fp.len() * 8);
    for &x in fp {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

fn blob_to_fp(b: &[u8]) -> Vec<u64> {
    // Reject partial u64s via the caller's fixed-length check; never truncate corruption.
    if !b.len().is_multiple_of(8) {
        return Vec::new();
    }
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect()
}

fn stored_fingerprint_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<StoredFingerprint> {
    let blob: Vec<u8> = row.get(7)?;
    Ok(StoredFingerprint {
        file_path: row.get(0)?,
        language: row.get(1)?,
        name: row.get(2)?,
        kind: row.get(3)?,
        line_start: row.get(4)?,
        line_end: row.get(5)?,
        leaf_count: row.get(6)?,
        fp: blob_to_fp(&blob),
    })
}

impl Database {
    /// Return `(last_sha, last_indexed_at_unix)` for the structural index if a
    /// stamp exists. Mirrors [`Database::get_git_index_state`] but tracks the
    /// structural/semantic layer, not the git history layer. Used by drift
    /// instrumentation (see `codesage doctor`) to detect cases where git hooks
    /// failed to trigger a reindex.
    ///
    /// A legacy pre-0002 database opened read-only has no
    /// `structural_index_state` table and returns `Ok(None)`; a missing table
    /// after migration 0002 or any unreadable row still returns `Err`.
    pub fn get_structural_index_state(&self) -> Result<Option<(String, i64)>> {
        match get_index_state(&self.conn, "structural_index_state") {
            Ok(state) => Ok(state),
            Err(_) if self.is_pre_0002_structural_state_missing() => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn is_pre_0002_structural_state_missing(&self) -> bool {
        let has_state_table: bool = match self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'structural_index_state')",
            [],
            |row| row.get(0),
        ) {
            Ok(exists) => exists,
            Err(_) => return false,
        };
        if has_state_table {
            return false;
        }
        let has_migrations: bool = match self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'schema_migrations')",
            [],
            |row| row.get(0),
        ) {
            Ok(exists) => exists,
            Err(_) => return false,
        };
        if !has_migrations {
            return true;
        }
        matches!(
            self.conn.query_row(
                "SELECT EXISTS(SELECT 1 FROM schema_migrations WHERE name = '0002_structural_index_state')",
                [],
                |row| row.get::<_, bool>(0),
            ),
            Ok(false)
        )
    }

    /// Stamp the HEAD SHA that the structural index was just built against.
    /// `indexed_at` is set to `unixepoch()` at the DB. Callers must only pass
    /// real SHAs; the "not a git repo" case is the caller's to skip.
    pub fn set_structural_index_state(&self, sha: &str) -> Result<()> {
        set_index_state(&self.conn, "structural_index_state", sha)
    }

    /// Discard the stamp when HEAD kept moving during structural indexing.
    pub fn clear_structural_index_state(&self) -> Result<()> {
        self.conn
            .execute("DELETE FROM structural_index_state WHERE id = 1", [])?;
        Ok(())
    }

    /// Return the canonical exclusion fingerprint used by the last git-history
    /// pass. `None` means no state or a legacy row without provenance.
    pub fn git_index_exclusion_fingerprint(&self) -> Result<Option<String>> {
        let (has_table, has_fingerprint): (bool, bool) = self.conn.query_row(
            "SELECT COUNT(*) > 0, COALESCE(MAX(name = 'exclude_fingerprint'), 0)
             FROM pragma_table_info('git_index_state')",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        if has_table && !has_fingerprint {
            return Ok(None);
        }
        Ok(self
            .conn
            .query_row(
                "SELECT exclude_fingerprint FROM git_index_state WHERE id = 1",
                [],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?
            .flatten())
    }

    /// Persist the effective git-history exclusion fingerprint alongside the
    /// index state. Callers should do this in the same transaction as the
    /// history write so a crash cannot pair data with the wrong policy.
    pub fn set_git_index_exclusion_fingerprint(&self, fingerprint: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE git_index_state SET exclude_fingerprint = ?1 WHERE id = 1",
            params![fingerprint],
        )?;
        Ok(())
    }

    /// Whether `semantic_files` has the shape the freshness read path
    /// requires. A path-only legacy table is not valid coverage evidence.
    pub fn semantic_file_schema_is_current(&self) -> Result<bool> {
        Ok(crate::schema::semantic_files_shape_is_current(&self.conn)?)
    }

    pub fn all_file_interpretations(&self) -> Result<HashMap<String, Option<String>>> {
        let mut stmt = self
            .conn
            .prepare("SELECT path, interpretation FROM files")?;
        Ok(stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub fn file_interpretation_counts(&self) -> Result<Vec<(Option<String>, usize)>> {
        let mut stmt = self.conn.prepare(
            "SELECT interpretation, COUNT(*) FROM files GROUP BY interpretation ORDER BY interpretation",
        )?;
        Ok(stmt
            .query_map([], |row| Ok((row.get(0)?, row.get::<_, i64>(1)? as usize)))?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub fn file_interpretation_matches(&self, path: &str, interpretation: &str) -> Result<bool> {
        if let Some(matches) = self
            .python_memo()
            .and_then(|memo| memo.interpretation(path, interpretation))
        {
            return Ok(matches);
        }
        let matches = self
            .conn
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM files WHERE path = ?1 AND interpretation = ?2)",
            )?
            .query_row(params![path, interpretation], |row| row.get(0))?;
        if let Some(mut memo) = self.python_memo() {
            memo.set_interpretation(path, interpretation, matches);
        }
        Ok(matches)
    }

    /// Stamp only after all structural and derived rows have been written,
    /// inside the same per-file transaction.
    pub fn record_file_interpretation(&self, file_id: i64, interpretation: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE files SET interpretation = ?2 WHERE id = ?1",
            params![file_id, interpretation],
        )?;
        Ok(())
    }

    // Reuse prepared statements across the per-file indexing pass.
    pub fn upsert_file(&self, file: &FileInfo) -> Result<i64> {
        self.conn
            .prepare_cached(
                "INSERT INTO files (path, language, content_hash, indexed_at, is_test)
                 VALUES (?1, ?2, ?3, unixepoch(), ?4)
                 ON CONFLICT(path) DO UPDATE SET
                   language = excluded.language,
                   content_hash = excluded.content_hash,
                   indexed_at = excluded.indexed_at,
                   interpretation = NULL,
                   is_test = excluded.is_test",
            )?
            .execute(params![
                file.path,
                file.language.as_str(),
                file.content_hash,
                i64::from(file.is_test)
            ])?;

        let file_id: i64 = self
            .conn
            .prepare_cached("SELECT id FROM files WHERE path = ?1")?
            .query_row(params![file.path], |row| row.get(0))?;

        self.conn
            .prepare_cached("DELETE FROM symbols WHERE file_id = ?1")?
            .execute(params![file_id])?;
        self.conn
            .prepare_cached("DELETE FROM refs WHERE from_file_id = ?1")?
            .execute(params![file_id])?;
        self.conn
            .prepare_cached("DELETE FROM python_bindings WHERE file_id = ?1")?
            .execute(params![file_id])?;
        self.conn
            .prepare_cached("DELETE FROM python_import_sites WHERE file_id = ?1")?
            .execute(params![file_id])?;
        self.conn
            .prepare_cached("DELETE FROM php_names WHERE file_id = ?1")?
            .execute(params![file_id])?;
        self.conn
            .prepare_cached("DELETE FROM symbol_fingerprints WHERE file_id = ?1")?
            .execute(params![file_id])?;
        self.conn
            .prepare_cached("DELETE FROM file_trust_boundaries WHERE file_id = ?1")?
            .execute(params![file_id])?;
        self.conn
            .prepare_cached("UPDATE files SET boundaries_derived_at = 0 WHERE id = ?1")?
            .execute(params![file_id])?;
        // Semantic headers depend on symbols, even when source bytes did not change.
        self.conn
            .prepare_cached("DELETE FROM semantic_files WHERE path = ?1")?
            .execute(params![file.path])?;

        Ok(file_id)
    }

    pub fn insert_symbols(&self, file_id: i64, symbols: &[Symbol]) -> Result<()> {
        let mut stmt = self.conn.prepare_cached(
            "INSERT INTO symbols (file_id, name, qualified_name, kind, line_start, line_end, col_start, col_end, rationale, visibility, is_test, signature, arity, parameters, return_type)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
        )?;

        for s in symbols {
            let rationale_json =
                serde_json::to_string(&s.rationale).unwrap_or_else(|_| "[]".to_string());
            stmt.execute(params![
                file_id,
                s.name,
                s.qualified_name,
                s.kind.as_str(),
                s.line_start,
                s.line_end,
                s.col_start,
                s.col_end,
                rationale_json,
                s.visibility.map(|v| v.as_str()),
                i64::from(s.is_test),
                s.signature.as_ref().map(|signature| &signature.declaration),
                s.signature
                    .as_ref()
                    .and_then(|signature| signature.arity.as_ref())
                    .map(serde_json::to_string)
                    .transpose()?,
                s.signature
                    .as_ref()
                    .map(|signature| serde_json::to_string(&signature.parameters))
                    .transpose()?,
                s.signature
                    .as_ref()
                    .and_then(|signature| signature.returns.as_ref()),
            ])?;
        }
        Ok(())
    }

    pub fn insert_references(&self, file_id: i64, refs: &[Reference]) -> Result<()> {
        let mut stmt = self.conn.prepare_cached(
            "INSERT INTO refs (from_file_id, from_symbol, to_name, to_name_tail, kind, line, col, lazy, macro_mask)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        )?;

        for r in refs {
            stmt.execute(params![
                file_id,
                r.from_symbol,
                r.to_name,
                name_tail(&r.to_name),
                r.kind.as_str(),
                r.line,
                r.col,
                lazy_column(r),
                (r.macro_mask != 0).then_some(i64::from(r.macro_mask)),
            ])?;
        }
        Ok(())
    }

    pub fn insert_php_names(&self, file_id: i64, names: &[PhpName]) -> Result<()> {
        let mut stmt = self.conn.prepare_cached(
            "INSERT OR IGNORE INTO php_names (file_id, kind, name, target, line)
             VALUES (?1, ?2, ?3, ?4, ?5)",
        )?;
        for name in names {
            stmt.execute(params![
                file_id,
                name.kind.as_str(),
                name.name,
                name.target,
                name.line
            ])?;
        }
        Ok(())
    }

    /// The PHP namespace and `use` rows indexed for `path`; empty for a file
    /// indexed before they were recorded, or by an index without the table.
    pub fn php_names_for_file(&self, path: &str) -> Result<Vec<PhpName>> {
        let exists: bool = self
            .conn
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE name = 'php_names' AND type = 'table')",
            )?
            .query_row([], |row| row.get(0))?;
        if !exists {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare_cached(
            "SELECT p.kind, p.name, p.target, p.line FROM php_names p
             JOIN files f ON f.id = p.file_id
             WHERE f.path = ?1
             ORDER BY p.line, p.kind, p.name",
        )?;
        let rows = stmt.query_map(params![path], |row| {
            let kind: String = row.get(0)?;
            Ok(PhpName {
                kind: row_enum(&kind, PhpNameKind::parse, "PhpNameKind")?,
                name: row.get(1)?,
                target: row.get(2)?,
                line: row.get(3)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// `python_bindings` holds rows for three languages: every binding a
    /// Python file resolves by, and for Rust and Go the declared receivers of
    /// method calls ([`PythonBindingTarget::receiver`]) with the class rows
    /// those receivers are looked up through.
    pub fn insert_python_bindings(&self, file_id: i64, bindings: &PythonBindings) -> Result<()> {
        let mut stmt = self.conn.prepare_cached(
            "INSERT INTO python_bindings (file_id, kind, to_name, line, col, target)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        )?;
        let mut sites = self
            .conn
            .prepare_cached("INSERT INTO python_import_sites (file_id, sites) VALUES (?1, ?2)")?;
        let mut targets = ImportSiteInterner::new(|json: &str| {
            sites.execute(params![file_id, json])?;
            Ok(self.conn.last_insert_rowid())
        });
        for binding in &bindings.references {
            stmt.execute(params![
                file_id,
                binding.kind.as_str(),
                binding.to_name,
                binding.line,
                binding.col,
                targets.encode(&binding.target)?
            ])?;
        }
        for (name, target) in &bindings.exports {
            stmt.execute(params![
                file_id,
                "export",
                name,
                0,
                0,
                targets.encode(target)?
            ])?;
        }
        for binding in &bindings.classes {
            stmt.execute(params![
                file_id,
                "class_member",
                format!("{}.{}", binding.qualified_class, binding.name),
                binding.definition_line,
                0,
                targets.encode(&binding.target)?
            ])?;
        }
        Ok(())
    }

    /// What the source binds `reference` to: any Python row, or the declared
    /// receiver of a Rust or Go method call. `None` for a Rust or Go row means
    /// the parser could not type the receiver.
    pub fn python_reference_binding(
        &self,
        reference: &Reference,
    ) -> Result<Option<PythonBindingTarget>> {
        self.python_binding(
            &reference.from_file,
            reference.kind.as_str(),
            &reference.to_name,
            reference.line,
            reference.col,
        )
    }

    pub fn python_export_binding(
        &self,
        file: &str,
        name: &str,
    ) -> Result<Option<PythonBindingTarget>> {
        self.python_binding(file, "export", name, 0, 0)
    }

    pub fn python_class_binding(
        &self,
        file: &str,
        qualified_class: &str,
        definition_line: u32,
        name: &str,
    ) -> Result<Option<PythonBindingTarget>> {
        self.python_binding(
            file,
            "class_member",
            &format!("{qualified_class}.{name}"),
            definition_line,
            0,
        )
    }

    /// Every `class_member` row of `language`'s files, as
    /// `(file, "Class.member", line, target)`.
    pub fn class_member_bindings(
        &self,
        language: Language,
    ) -> Result<Vec<(String, String, u32, PythonBindingTarget)>> {
        let _snapshot = self.read_snapshot()?;
        if !self.python_bindings_table_exists()? {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare_cached(
            "SELECT f.path, p.to_name, p.line, p.target FROM python_bindings p
             JOIN files f ON f.id = p.file_id
             WHERE f.language = ?1 AND p.kind = 'class_member'
             ORDER BY f.path, p.line, p.to_name",
        )?;
        let rows = stmt
            .query_map(params![language.as_str()], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, u32>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.into_iter()
            .map(|(file, member, line, json)| {
                let target = python_sites::decode(&json, |id| self.import_site_list(id))?;
                Ok((file, member, line, target))
            })
            .collect()
    }

    /// Spans of the functions and methods in `file`, as `[start line, start
    /// column, end line, end column]`.
    pub fn function_spans(&self, file: &str) -> Result<Vec<[u32; 4]>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT s.line_start, s.col_start, s.line_end, s.col_end
             FROM symbols s JOIN files f ON f.id = s.file_id
             WHERE f.path = ?1 AND s.kind IN ('function', 'method')",
        )?;
        let rows = stmt.query_map(params![file], |row| {
            Ok([row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?])
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// The `class_member` rows of one class, as `(member, target)`.
    pub fn class_members(
        &self,
        file: &str,
        qualified_class: &str,
        definition_line: u32,
    ) -> Result<Vec<(String, PythonBindingTarget)>> {
        let _snapshot = self.read_snapshot()?;
        if !self.python_bindings_table_exists()? {
            return Ok(Vec::new());
        }
        let prefix = format!("{qualified_class}.");
        // '/' is the character after '.'.
        let end = format!("{qualified_class}/");
        let mut stmt = self.conn.prepare_cached(
            "SELECT p.to_name, p.target FROM python_bindings p
             JOIN files f ON f.id = p.file_id
             WHERE f.path = ?1 AND p.kind = 'class_member'
               AND p.to_name >= ?2 AND p.to_name < ?3 AND p.line = ?4
             ORDER BY p.to_name",
        )?;
        let rows = stmt
            .query_map(params![file, prefix, end, definition_line], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.into_iter()
            .map(|(member, json)| {
                let target = python_sites::decode(&json, |id| self.import_site_list(id))?;
                Ok((member[prefix.len()..].to_owned(), target))
            })
            .collect()
    }

    fn import_site_list(&self, id: i64) -> Result<Option<String>> {
        Ok(self
            .conn
            .prepare_cached("SELECT sites FROM python_import_sites WHERE id = ?1")?
            .query_row(params![id], |row| row.get(0))
            .optional()?)
    }

    fn python_binding(
        &self,
        file: &str,
        kind: &str,
        name: &str,
        line: u32,
        col: u32,
    ) -> Result<Option<PythonBindingTarget>> {
        let key = self.python_memo().map(|memo| {
            let key = (
                file.to_string(),
                kind.to_string(),
                name.to_string(),
                line,
                col,
            );
            (memo.binding(&key), key)
        });
        let key = match key {
            Some((Some(target), _)) => return Ok(target),
            Some((None, key)) => Some(key),
            None => None,
        };
        // The row and the lists it names are separate reads; a reindex
        // committed between them would replace those lists.
        let _snapshot = self.read_snapshot()?;
        if !self.python_bindings_table_exists()? {
            return Ok(None);
        }
        let json: Option<String> = self
            .conn
            .prepare_cached(
                "SELECT p.target FROM python_bindings p
             JOIN files f ON f.id = p.file_id
             WHERE f.path = ?1 AND p.kind = ?2 AND p.to_name = ?3 AND p.line = ?4 AND p.col = ?5",
            )?
            .query_row(params![file, kind, name, line, col], |row| row.get(0))
            .optional()?;
        #[cfg(test)]
        python_sites::between_reads();
        let target = json
            .as_deref()
            .map(|json| python_sites::decode(json, |id| self.import_site_list(id)))
            .transpose()?;
        if let (Some(key), Some(mut memo)) = (key, self.python_memo()) {
            memo.set_binding(key, &target);
        }
        Ok(target)
    }

    fn python_bindings_table_exists(&self) -> Result<bool> {
        if let Some(exists) = self.python_memo().and_then(|memo| memo.table()) {
            return Ok(exists);
        }
        let exists = self
            .conn
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE name = 'python_bindings' AND type = 'table')",
            )?
            .query_row([], |row| row.get(0))?;
        if let Some(mut memo) = self.python_memo() {
            memo.set_table(exists);
        }
        Ok(exists)
    }

    /// Persist MinHash fingerprints for one file's functions/methods. Caller
    /// deletes prior rows via `upsert_file`; this only inserts.
    pub fn insert_fingerprints(&self, file_id: i64, fps: &[FingerprintInput<'_>]) -> Result<()> {
        let mut stmt = self.conn.prepare_cached(
            "INSERT INTO symbol_fingerprints
                 (file_id, name, kind, line_start, line_end, leaf_count, fp)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        )?;
        for f in fps {
            stmt.execute(params![
                file_id,
                f.name,
                f.kind,
                f.line_start,
                f.line_end,
                f.leaf_count,
                fp_to_blob(f.fp),
            ])?;
        }
        Ok(())
    }

    /// Load all function fingerprints for the in-memory LSH index.
    pub fn all_fingerprints(&self) -> Result<Vec<StoredFingerprint>> {
        let mut stmt = self.conn.prepare(
            "SELECT f.path, f.language, sf.name, sf.kind, sf.line_start, sf.line_end, sf.leaf_count, sf.fp
             FROM symbol_fingerprints sf JOIN files f ON sf.file_id = f.id",
        )?;
        let rows = stmt.query_map([], stored_fingerprint_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn fingerprints_named(&self, name: &str) -> Result<Vec<StoredFingerprint>> {
        let mut stmt = self.conn.prepare(
            "SELECT f.path, f.language, sf.name, sf.kind, sf.line_start, sf.line_end, sf.leaf_count, sf.fp
             FROM symbol_fingerprints sf JOIN files f ON sf.file_id = f.id
             WHERE sf.name = ?1",
        )?;
        let rows = stmt.query_map(params![name], stored_fingerprint_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn fingerprints_for_language(&self, language: &str) -> Result<Vec<StoredFingerprint>> {
        let mut stmt = self.conn.prepare(
            "SELECT f.path, f.language, sf.name, sf.kind, sf.line_start, sf.line_end, sf.leaf_count, sf.fp
             FROM symbol_fingerprints sf JOIN files f ON sf.file_id = f.id
             WHERE f.language = ?1",
        )?;
        let rows = stmt.query_map(params![language], stored_fingerprint_from_row)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn fingerprint_cache_key(&self) -> Option<String> {
        if self.has_structural_overlay().unwrap_or(true) {
            return None;
        }
        self.conn
            .path()
            .filter(|p| !p.is_empty())
            .map(str::to_string)
    }

    pub fn fingerprint_validity_token(&self) -> Result<(i64, i64, i64, i64)> {
        let token = self.conn.query_row(
            "SELECT COUNT(*),
                    COALESCE(MAX(sf.rowid), 0),
                    COALESCE(SUM(length(f.path)), 0),
                    COALESCE(SUM(sf.line_start + sf.line_end + sf.leaf_count), 0)
             FROM symbol_fingerprints sf JOIN files f ON sf.file_id = f.id",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )?;
        Ok(token)
    }

    /// Resolve an indexed repo-relative path to its files.id; None if absent.
    pub fn file_id_for_path(&self, path: &str) -> Result<Option<i64>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT id FROM files WHERE path = ?1")?;
        match stmt.query_row(params![path], |row| row.get::<_, i64>(0)) {
            Ok(id) => Ok(Some(id)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Whether an indexed file lies below `dir`, a path without a trailing `/`.
    pub fn has_files_below(&self, dir: &str) -> Result<bool> {
        // `0` is the character after `/`.
        let mut stmt = self.conn.prepare_cached(
            "SELECT EXISTS(SELECT 1 FROM files WHERE path > ?1 || '/' AND path < ?1 || '0')",
        )?;
        Ok(stmt.query_row(params![dir], |row| row.get(0))?)
    }

    pub fn indexed_files_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let pattern = format!("{}%", escape_like(prefix));
        let mut stmt = self
            .conn
            .prepare("SELECT path FROM files WHERE path LIKE ?1 ESCAPE '\\' ORDER BY path")?;
        let rows = stmt
            .query_map(params![pattern], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Clear synthetic references before remapping, including removed declarations.
    pub fn delete_references_of_kind(&self, kind: ReferenceKind) -> Result<usize> {
        let n = self
            .conn
            .execute("DELETE FROM refs WHERE kind = ?1", params![kind.as_str()])?;
        Ok(n)
    }

    pub fn get_file_hash(&self, path: &str) -> Result<Option<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT content_hash FROM files WHERE path = ?1")?;
        let result = stmt.query_row(params![path], |row| row.get(0));
        match result {
            Ok(hash) => Ok(Some(hash)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Preload file hashes to avoid per-file lookups during indexing.
    pub fn all_file_hashes(&self) -> Result<std::collections::HashMap<String, String>> {
        let mut stmt = self.conn.prepare("SELECT path, content_hash FROM files")?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<std::collections::HashMap<_, _>>>()?;
        Ok(rows)
    }

    /// Exact bare/qualified match; substring matches would over-trigger search boosts.
    pub fn symbol_exists(&self, name: &str) -> Result<bool> {
        let sql = if name.contains('\\') || name.contains('.') || name.contains("::") {
            "SELECT 1 FROM symbols WHERE qualified_name = ?1 LIMIT 1"
        } else if name.starts_with("zflf_") {
            "SELECT 1 FROM symbols s JOIN files f ON s.file_id = f.id
             WHERE s.name = ?1 OR (s.qualified_name = ?1 AND s.kind = 'function' AND f.language = 'c')
             LIMIT 1"
        } else {
            "SELECT 1 FROM symbols WHERE name = ?1 LIMIT 1"
        };
        let mut stmt = self.conn.prepare_cached(sql)?;
        match stmt.query_row(params![name], |_| Ok(())) {
            Ok(()) => Ok(true),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    /// Definitions named `name`: by qualified name when `name` is qualified,
    /// otherwise by bare name or exact native ABI name. A PHP-shaped
    /// qualified name (one containing a backslash) matches case-insensitively.
    pub fn find_symbols(&self, name: &str, kind: Option<SymbolKind>) -> Result<Vec<Symbol>> {
        let condition = if name.contains('\\') {
            "s.qualified_name = ?1 COLLATE NOCASE"
        } else if name.contains('.') || name.contains("::") {
            "s.qualified_name = ?1"
        } else if name.starts_with("zflf_") {
            "s.name = ?1 OR (s.qualified_name = ?1 AND s.kind = 'function' AND f.language = 'c')"
        } else {
            "s.name = ?1"
        };
        self.symbols_where(condition, name, kind)
    }

    /// Where each definition with the bare name `name` starts, in path order.
    /// Cheaper than [`Database::find_symbols`], which also reads every other
    /// symbol of each file, so it can serve names with thousands of definitions.
    pub fn definition_sites(&self, name: &str) -> Result<Vec<DefinitionSite>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT f.path, f.language, f.is_test, f.interpretation, s.qualified_name, s.line_start
             FROM symbols s JOIN files f ON s.file_id = f.id
             WHERE s.name = ?1
             ORDER BY f.path, s.line_start",
        )?;
        let sites = stmt
            .query_map([name], |row| {
                Ok(DefinitionSite {
                    file_path: row.get(0)?,
                    language: row.get(1)?,
                    is_test_file: row.get(2)?,
                    interpretation: row.get(3)?,
                    qualified_name: row.get(4)?,
                    line_start: row.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(sites)
    }

    /// Definitions whose bare name equals `name` ignoring ASCII case, for
    /// languages whose class names are case-insensitive (PHP).
    pub fn find_symbols_named_ignore_case(&self, name: &str) -> Result<Vec<Symbol>> {
        self.symbols_where("s.name = ?1 COLLATE NOCASE", name, None)
    }

    fn symbols_where(
        &self,
        condition: &str,
        name: &str,
        kind: Option<SymbolKind>,
    ) -> Result<Vec<Symbol>> {
        let _snapshot = self.read_snapshot()?;
        let signature = self.symbol_signature_projection()?;
        let sql = format!(
            "SELECT s.name, s.qualified_name, s.kind, f.path,
                    s.line_start, s.line_end, s.col_start, s.col_end,
                    s.rationale, s.visibility, s.is_test, {signature}, s.file_id
             FROM symbols s JOIN files f ON s.file_id = f.id
             WHERE {condition}"
        );

        let mut stmt = self.conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(params![name], |row| {
            Ok((row.get::<_, i64>(15)?, row_to_symbol(row)?))
        })?;

        let matched: Vec<(i64, Symbol)> = rows
            .collect::<rusqlite::Result<Vec<_>>>()?
            .into_iter()
            .filter(|(_, sym)| kind.is_none_or(|k| sym.kind == k))
            .collect();
        if matched.is_empty() {
            return Ok(Vec::new());
        }

        // Derive `overloaded` and `same_line_overload` from the full file using
        // index-covered seeks on `(file_id, qualified_name)` once per unique
        // `(file_id, effective_qualified)` pair (avoiding quadratic scans and
        // catching siblings whose `name` differs from `qualified_name`, such as
        // C `ZEND_FRAMELESS_FUNCTION` `zflf_foo_0` colliding with `struct zflf_foo_0`).
        let mut counts_by_key: HashMap<(i64, String), (i64, HashMap<u32, i64>)> = HashMap::new();
        let mut count_stmt = self.conn.prepare_cached(OVERLOAD_LINE_COUNT_SQL)?;
        for (file_id, sym) in &matched {
            let effective_qual = if sym.qualified_name.is_empty() {
                sym.name.as_str()
            } else {
                sym.qualified_name.as_str()
            };
            let key = (*file_id, effective_qual.to_string());
            if let std::collections::hash_map::Entry::Vacant(entry) = counts_by_key.entry(key) {
                let mut total = 0i64;
                let mut by_line = HashMap::new();
                let mut line_rows = count_stmt.query(params![*file_id, effective_qual])?;
                while let Some(line_row) = line_rows.next()? {
                    let line: u32 = line_row.get(0)?;
                    let cnt: i64 = line_row.get(1)?;
                    total += cnt;
                    by_line.insert(line, cnt);
                }
                entry.insert((total, by_line));
            }
        }

        let mut symbols = Vec::with_capacity(matched.len());
        for (file_id, mut sym) in matched {
            let effective_qual = if sym.qualified_name.is_empty() {
                sym.name.as_str()
            } else {
                sym.qualified_name.as_str()
            };
            if let Some((total, by_line)) =
                counts_by_key.get(&(file_id, effective_qual.to_string()))
            {
                sym.overloaded = *total > 1;
                sym.same_line_overload = by_line.get(&sym.line_start).copied().unwrap_or(0) > 1;
            }
            symbols.push(sym);
        }
        Ok(symbols)
    }

    fn symbol_signature_projection(&self) -> Result<&'static str> {
        let present: bool = self.conn.query_row(
            "SELECT COUNT(*) = 4 FROM pragma_table_info('symbols') WHERE name IN ('signature', 'arity', 'parameters', 'return_type')",
            [],
            |row| row.get(0),
        )?;
        Ok(if present {
            "s.signature, s.arity, s.parameters, s.return_type"
        } else {
            "NULL, NULL, NULL, NULL"
        })
    }

    /// Definitions sharing the short `name`, counted without hydrating rows.
    /// Sizes the ambiguity of a name before a caller decides to resolve it.
    pub fn count_symbols_named(&self, name: &str) -> Result<usize> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT COUNT(*) FROM symbols WHERE name = ?1")?;
        let n: i64 = stmt.query_row(params![name], |row| row.get(0))?;
        Ok(n as usize)
    }

    /// Distinct files holding at least one reference whose name tail matches
    /// `name`: the same rows `find_references` returns for a short name,
    /// counted per file without hydrating them.
    pub fn count_referencing_files(&self, name: &str) -> Result<usize> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT COUNT(DISTINCT from_file_id) FROM refs
             WHERE to_name_tail = ?1 OR to_name = ?1",
        )?;
        let n: i64 = stmt.query_row(params![name], |row| row.get(0))?;
        Ok(n as usize)
    }

    pub fn find_references(
        &self,
        to_name: &str,
        kind: Option<ReferenceKind>,
    ) -> Result<Vec<Reference>> {
        let is_qualified =
            to_name.contains('\\') || to_name.contains("::") || to_name.contains('/');

        let mut refs = if to_name.contains('\\') {
            // PHP names are case-insensitive; see `idx_refs_php_name_nocase`.
            self.query_refs(
                &format!(
                "SELECT f.path, r.from_symbol, r.to_name, r.kind, r.line, r.col, r.lazy, {REF_IS_TEST_SQL}, r.macro_mask
                 FROM refs r JOIN files f ON r.from_file_id = f.id
                 WHERE r.to_name = ?1 COLLATE NOCASE AND {}",
                crate::schema::PHP_QUALIFIED_REF_SQL
            ),
                params![to_name],
            )?
        } else if is_qualified {
            self.query_refs(
                &format!(
                "SELECT f.path, r.from_symbol, r.to_name, r.kind, r.line, r.col, r.lazy, {REF_IS_TEST_SQL}, r.macro_mask
                 FROM refs r JOIN files f ON r.from_file_id = f.id
                 WHERE r.to_name = ?1"
            ),
                params![to_name],
            )?
        } else {
            self.query_refs(
                &format!(
                "SELECT f.path, r.from_symbol, r.to_name, r.kind, r.line, r.col, r.lazy, {REF_IS_TEST_SQL}, r.macro_mask
                 FROM refs r JOIN files f ON r.from_file_id = f.id
                 WHERE r.to_name_tail = ?1 OR r.to_name = ?1"
            ),
                params![to_name],
            )?
        };

        if let Some(k) = kind {
            refs.retain(|r| r.kind == k);
        }
        Ok(refs)
    }

    pub fn references_in_file_range(
        &self,
        file_path: &str,
        line_start: u32,
        line_end: u32,
    ) -> Result<Vec<Reference>> {
        self.query_refs(
            &format!(
                "SELECT f.path, r.from_symbol, r.to_name, r.kind, r.line, r.col, r.lazy, {REF_IS_TEST_SQL}, r.macro_mask
             FROM refs r JOIN files f ON r.from_file_id = f.id
             WHERE f.path = ?1 AND r.line BETWEEN ?2 AND ?3
             ORDER BY r.line, r.col"
            ),
            params![file_path, line_start, line_end],
        )
    }

    /// The base-class references of one Python class, in declaration order.
    pub fn python_class_bases(&self, class: &Symbol) -> Result<Vec<Reference>> {
        self.query_refs(
            &format!(
                "SELECT f.path, r.from_symbol, r.to_name, r.kind, r.line, r.col, r.lazy, {REF_IS_TEST_SQL}, r.macro_mask
             FROM refs r JOIN files f ON r.from_file_id = f.id
             WHERE f.path = ?1 AND r.kind = 'inheritance' AND r.from_symbol = ?2
               AND r.line BETWEEN ?3 AND ?4
             ORDER BY r.line, r.col"
            ),
            params![class.file_path, class.qualified_name, class.line_start, class.line_end],
        )
    }

    /// Whether `refs.macro_mask` exists; an index older than migration
    /// `0036_refs_macro_mask` opened read-only lacks it.
    fn has_ref_macro_mask(&self) -> Result<bool> {
        Ok(self
            .conn
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM pragma_table_info('refs') WHERE name = 'macro_mask')",
            )?
            .query_row([], |row| row.get(0))?)
    }

    fn query_refs(&self, sql: &str, params: impl rusqlite::Params) -> Result<Vec<Reference>> {
        let sql = if self.has_ref_macro_mask()? {
            std::borrow::Cow::Borrowed(sql)
        } else {
            std::borrow::Cow::Owned(sql.replacen(", r.macro_mask\n", ", NULL\n", 1))
        };
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(params, |row| {
            let kind_str: String = row.get(3)?;
            Ok(Reference {
                from_file: row.get(0)?,
                from_symbol: row.get(1)?,
                to_name: row.get(2)?,
                kind: row_reference_kind(&kind_str)?,
                line: row.get(4)?,
                col: row.get(5)?,
                lazy: row.get::<_, i64>(6)? != 0,
                type_checking: row.get::<_, i64>(6)? == LAZY_TYPE_CHECKING,
                to: None,
                from_line: None,
                is_test: row.get::<_, i64>(7)? != 0,
                macro_mask: row
                    .get::<_, Option<i64>>(8)?
                    .map_or(0, |mask| u16::try_from(mask).unwrap_or(u16::MAX)),
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Distinct cross-file load-time import/include/inheritance/trait-use
    /// edges, plus Python module paths. Match qualified names or short
    /// names unique to one file in other languages. A pair whose directives are all lazy
    /// (function-body, TypeScript type-only, or Python `TYPE_CHECKING` imports) is excluded; see
    /// [`Self::lazy_import_pairs`].
    pub fn enumerate_file_import_edges(&self) -> Result<Vec<(String, String)>> {
        Ok(self.enumerate_file_import_pairs()?.eager)
    }

    /// Cross-file pairs connected only by lazy (function-body, type-only, or Python
    /// `TYPE_CHECKING`) import
    /// directives. These are the edges `enumerate_file_import_edges` drops.
    pub fn lazy_import_pairs(&self) -> Result<Vec<(String, String)>> {
        Ok(self.enumerate_file_import_pairs()?.lazy_only)
    }

    /// Both partitions of the cross-file import graph. A pair is eager when at
    /// least one load-time directive joins it. Only directives that name a
    /// symbol form an edge here: Python imports resolve by module path, while
    /// path specifiers (`./b.js`, `"y.h"`) come from
    /// [`Self::path_import_refs`], and a Go import names a package, never a
    /// symbol, so it joins nothing. Files repeat the same few names, so each
    /// name's defining files are looked up once.
    pub fn enumerate_file_import_pairs(&self) -> Result<ImportPairs> {
        let mut refs = self.conn.prepare(&symbol_import_refs_sql())?;
        let mut name_files = self.conn.prepare(IMPORT_NAME_FILES_SQL)?;
        let mut files_by_name: HashMap<String, Vec<i64>> = HashMap::new();
        let mut lazy_by_edge: HashMap<(i64, i64), bool> = HashMap::new();
        let mut rows = refs.query([])?;
        while let Some(row) = rows.next()? {
            let from: i64 = row.get(0)?;
            let name = row.get_ref(1)?.as_str()?;
            let lazy = row.get::<_, i64>(2)? != 0;
            if !files_by_name.contains_key(name) {
                let files = name_files
                    .query_map([name], |row| row.get(0))?
                    .collect::<rusqlite::Result<_>>()?;
                files_by_name.insert(name.to_string(), files);
            }
            for to in &files_by_name[name] {
                if *to != from {
                    lazy_by_edge
                        .entry((from, *to))
                        .and_modify(|known| *known &= lazy)
                        .or_insert(lazy);
                }
            }
        }
        let mut merged = self.python_file_import_pairs()?;
        if !lazy_by_edge.is_empty() {
            let paths = self
                .conn
                .prepare("SELECT id, path FROM files")?
                .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
                .collect::<rusqlite::Result<HashMap<i64, String>>>()?;
            for ((from, to), lazy) in lazy_by_edge {
                let (Some(from), Some(to)) = (paths.get(&from), paths.get(&to)) else {
                    continue;
                };
                merged
                    .entry((from.clone(), to.clone()))
                    .and_modify(|known| *known &= lazy)
                    .or_insert(lazy);
            }
        }
        let mut pairs = ImportPairs::default();
        for (pair, lazy) in merged {
            if lazy {
                pairs.lazy_only.push(pair);
            } else {
                pairs.eager.push(pair);
            }
        }
        Ok(pairs)
    }

    fn python_file_import_pairs(&self) -> Result<BTreeMap<(String, String), bool>> {
        let mut stmt = self.conn.prepare(&python_file_import_refs_sql())?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, u32>(2)?,
                    row.get::<_, u32>(3)?,
                    row.get::<_, i64>(4)? != 0,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        if rows.is_empty() {
            return Ok(BTreeMap::new());
        }
        let indexed = self.python_indexed_files()?;
        let probes = PythonPackageProbes::default();
        let mut pairs = BTreeMap::new();
        for (from, module, line, col, lazy) in rows {
            let row = Reference {
                macro_mask: 0,
                from_file: from.clone(),
                from_symbol: None,
                to_name: module,
                kind: codesage_protocol::ReferenceKind::Import,
                line,
                col,
                lazy,
                type_checking: false,
                is_test: false,
                to: None,
                from_line: None,
            };
            for to in self.python_import_targets_indexed(&row, &indexed, &probes)? {
                if from == to {
                    continue;
                }
                pairs
                    .entry((from.clone(), to))
                    .and_modify(|existing| *existing &= lazy)
                    .or_insert(lazy);
            }
        }
        Ok(pairs)
    }

    pub fn python_loaded_module(
        &self,
        from: &str,
        module: &str,
    ) -> Result<Option<codesage_protocol::python::PythonModule>> {
        let files = self.python_indexed_files()?;
        codesage_protocol::python::load_module(module, from, &files, |directory| {
            self.python_package_directory_scoped(directory)
                .map(|(answer, _)| answer)
        })
    }

    fn python_package_directory(
        &self,
        directory: &str,
        probes: &PythonPackageProbes,
    ) -> Result<bool> {
        if let Some(answer) = probes.answers.borrow().get(directory) {
            return Ok(*answer);
        }
        let (answer, queried) = self.python_package_directory_scoped(directory)?;
        if queried {
            probes.queries.set(probes.queries.get() + 1);
        }
        probes
            .answers
            .borrow_mut()
            .insert(directory.to_string(), answer);
        Ok(answer)
    }

    /// The package answer for `directory` and whether it took a database probe.
    fn python_package_directory_scoped(&self, directory: &str) -> Result<(bool, bool)> {
        if let Some(answer) = self.python_memo().and_then(|memo| memo.package(directory)) {
            return Ok((answer, false));
        }
        let answer = self.python_directory_imported_as_package(directory)?;
        if let Some(mut memo) = self.python_memo() {
            memo.set_package(directory, answer);
        }
        Ok((answer, true))
    }

    /// Whether an indexed Python import names `directory` as a package: an
    /// absolute import of its dotted name or a module below it, or a relative
    /// import from a file directly inside it.
    pub fn python_directory_imported_as_package(&self, directory: &str) -> Result<bool> {
        let mut absolute = self.conn.prepare_cached(
            "SELECT 1 FROM refs r JOIN files f ON f.id = r.from_file_id
             WHERE f.language = 'python' AND r.kind = 'import'
               AND (r.to_name = ?1 OR (r.to_name >= ?1 || '.' AND r.to_name < ?1 || '/'))
             LIMIT 1",
        )?;
        for name in codesage_protocol::python::directory_module_names(directory) {
            if absolute.exists([&name])? {
                return Ok(true);
            }
        }
        let mut relative = self
            .conn
            .prepare_cached(PYTHON_RELATIVE_IMPORT_IN_DIRECTORY)?;
        Ok(relative.exists([directory])?)
    }

    pub fn python_import_targets(&self, row: &Reference) -> Result<Vec<String>> {
        let indexed = self.python_indexed_files()?;
        self.python_import_targets_indexed(row, &indexed, &PythonPackageProbes::default())
    }

    /// Whether the load-time imports reachable from `sites` load `module`;
    /// `None` when that is unknown. Inside a [`super::PythonMemoScope`] each
    /// `(sites, module)` pair is walked once.
    pub fn python_import_sites_load_module(
        &self,
        sites: &[codesage_protocol::python::PythonImportSite],
        module: &str,
    ) -> Result<Option<bool>> {
        if let Some(loads) = self
            .python_memo()
            .and_then(|memo| memo.site_load(sites, module))
        {
            codesage_protocol::work::checkpoint()?;
            return Ok(loads);
        }
        let loads = self.python_import_sites_load_module_uncached(sites, module)?;
        if let Some(mut memo) = self.python_memo() {
            memo.set_site_load(sites, module, loads);
        }
        Ok(loads)
    }

    fn python_import_sites_load_module_uncached(
        &self,
        sites: &[codesage_protocol::python::PythonImportSite],
        module: &str,
    ) -> Result<Option<bool>> {
        use codesage_protocol::python::BINDING_INTERPRETATION;
        let indexed = self.python_indexed_files()?;
        let probes = PythonPackageProbes::default();
        let mut pending: Vec<_> = sites
            .iter()
            .map(|site| Reference {
                macro_mask: 0,
                from_file: site.file.clone(),
                from_symbol: None,
                to_name: site.to_name.clone(),
                kind: ReferenceKind::Import,
                line: site.line,
                col: site.col,
                lazy: false,
                type_checking: false,
                is_test: false,
                to: None,
                from_line: None,
            })
            .collect();
        let mut visited: HashSet<_> = sites.iter().map(|site| site.file.clone()).collect();
        let mut examined = 0;
        while let Some(row) = pending.pop() {
            codesage_protocol::work::checkpoint()?;
            examined += 1;
            if examined > 32
                || !self.file_interpretation_matches(&row.from_file, BINDING_INTERPRETATION)?
                || self.python_reference_binding(&row)?.is_none()
            {
                return Ok(None);
            }
            let Some(loaded) = self.python_import_load_indexed(&row, &indexed, &probes)? else {
                continue;
            };
            if loaded.module_keys.iter().any(|key| key == module) {
                return Ok(Some(true));
            }
            for file in loaded.loaded {
                if !visited.insert(file.clone()) {
                    continue;
                }
                if visited.len() > 32
                    || !self.file_interpretation_matches(&file, BINDING_INTERPRETATION)?
                {
                    return Ok(None);
                }
                pending.extend(
                    self.references_in_file_range(&file, 0, u32::MAX)?
                        .into_iter()
                        .filter(|row| row.kind == ReferenceKind::Import && !row.lazy),
                );
            }
        }
        Ok(Some(false))
    }

    /// Which load-time import statement of `initializer`, if any, first loads
    /// module `child`. Inside a [`super::PythonMemoScope`] each
    /// `(initializer, child)` pair is walked once.
    pub fn python_first_module_load(
        &self,
        initializer: &str,
        child: &str,
    ) -> Result<codesage_protocol::python::PythonModuleLoad> {
        if let Some(load) = self
            .python_memo()
            .and_then(|memo| memo.first_load(initializer, child))
        {
            codesage_protocol::work::checkpoint()?;
            return Ok(load);
        }
        let load = self.python_first_module_load_uncached(initializer, child)?;
        if let Some(mut memo) = self.python_memo() {
            memo.set_first_load(initializer, child, load);
        }
        Ok(load)
    }

    fn python_first_module_load_uncached(
        &self,
        initializer: &str,
        child: &str,
    ) -> Result<codesage_protocol::python::PythonModuleLoad> {
        use codesage_protocol::python::{BINDING_INTERPRETATION, PythonModuleLoad};
        let indexed = self.python_indexed_files()?;
        let probes = PythonPackageProbes::default();
        let mut statements = Vec::new();
        for row in self.references_in_file_range(initializer, 0, u32::MAX)? {
            if row.kind == ReferenceKind::Import && !row.lazy {
                let Some(target) = self.python_reference_binding(&row)? else {
                    return Ok(PythonModuleLoad::Unknown);
                };
                if target.event_order == 0 {
                    return Ok(PythonModuleLoad::Unknown);
                }
                statements.push((target.event_order, row));
            }
        }
        statements.sort_by_key(|(order, _)| *order);
        let mut visited = HashSet::from([initializer.to_string()]);
        if !self.file_interpretation_matches(initializer, BINDING_INTERPRETATION)? {
            return Ok(PythonModuleLoad::Unknown);
        }
        for (order, row) in statements {
            let mut pending = vec![row];
            while let Some(row) = pending.pop() {
                codesage_protocol::work::checkpoint()?;
                let Some(loaded) = self.python_import_load_indexed(&row, &indexed, &probes)? else {
                    continue;
                };
                if loaded.module_keys.iter().any(|key| key == child) {
                    return Ok(PythonModuleLoad::Loaded(order));
                }
                for file in loaded.loaded {
                    if !visited.insert(file.clone()) {
                        continue;
                    }
                    if visited.len() > 32
                        || !self.file_interpretation_matches(&file, BINDING_INTERPRETATION)?
                    {
                        return Ok(PythonModuleLoad::Unknown);
                    }
                    pending.extend(
                        self.references_in_file_range(&file, 0, u32::MAX)?
                            .into_iter()
                            .filter(|row| row.kind == ReferenceKind::Import && !row.lazy),
                    );
                }
            }
        }
        Ok(PythonModuleLoad::Unloaded)
    }

    pub fn python_import_targets_indexed(
        &self,
        row: &Reference,
        indexed: &HashSet<String>,
        probes: &PythonPackageProbes,
    ) -> Result<Vec<String>> {
        let mut files = self
            .python_import_load_indexed(row, indexed, probes)?
            .map_or_else(Vec::new, |loaded| loaded.loaded);
        files.sort();
        files.dedup();
        Ok(files)
    }

    fn python_import_load_indexed(
        &self,
        row: &Reference,
        indexed: &HashSet<String>,
        probes: &PythonPackageProbes,
    ) -> Result<Option<codesage_protocol::python::PythonModule>> {
        // Memoized only against the scope's own file set: the answer depends
        // on `indexed`, which a caller may supply.
        let key = self.python_memo().and_then(|memo| {
            let shared = memo.indexed()?;
            std::ptr::eq(indexed, &*shared).then(|| {
                let key = (
                    row.from_file.clone(),
                    row.kind.as_str().to_string(),
                    row.to_name.clone(),
                    row.line,
                    row.col,
                );
                (memo.import(&key), key)
            })
        });
        let key = match key {
            Some((Some(loaded), _)) => {
                codesage_protocol::work::checkpoint()?;
                return Ok(loaded);
            }
            Some((None, key)) => Some(key),
            None => None,
        };
        let loaded = self.python_import_load_uncached(row, indexed, probes)?;
        // The load may have replaced the scope's file set (a write through
        // this handle discards it), so the answer is stored only while
        // `indexed` is still that set.
        if let (Some(key), Some(mut memo)) = (key, self.python_memo())
            && memo
                .indexed()
                .is_some_and(|shared| std::ptr::eq(indexed, &*shared))
        {
            memo.set_import(key, &loaded);
        }
        Ok(loaded)
    }

    fn python_import_load_uncached(
        &self,
        row: &Reference,
        indexed: &HashSet<String>,
        probes: &PythonPackageProbes,
    ) -> Result<Option<codesage_protocol::python::PythonModule>> {
        codesage_protocol::work::checkpoint()?;
        if !self.file_interpretation_matches(
            &row.from_file,
            codesage_protocol::python::BINDING_INTERPRETATION,
        )? {
            return Ok(None);
        }
        let Some(target) = self.python_reference_binding(row)? else {
            return Ok(None);
        };
        let Some(module) = &target.module else {
            return Ok(None);
        };
        let Some(mut loaded) =
            codesage_protocol::python::load_module(module, &row.from_file, indexed, |directory| {
                self.python_package_directory(directory, probes)
            })?
        else {
            return Ok(None);
        };
        if loaded.package {
            let names = if target.wildcard {
                if loaded.file.as_deref() == Some(row.from_file.as_str()) {
                    target
                        .namespace
                        .as_ref()
                        .and_then(|namespace| namespace.iter().find(|(name, _)| name == "__all__"))
                        .filter(|(_, all)| all.bound && !all.deleted)
                        .and_then(|(_, all)| all.export_names.clone())
                        .unwrap_or_default()
                } else {
                    match &loaded.file {
                        Some(file) => self
                            .python_export_binding(file, "__all__")?
                            .filter(|all| all.bound && !all.deleted)
                            .and_then(|all| all.export_names)
                            .unwrap_or_default(),
                        None => Vec::new(),
                    }
                }
            } else if target.name.is_empty() {
                Vec::new()
            } else {
                vec![target.name.clone()]
            };
            for name in names {
                let presence = match &loaded.file {
                    Some(file) if file == &row.from_file => {
                        let Some(namespace) = &target.namespace else {
                            return Ok(None);
                        };
                        self.python_namespace_presence(file, namespace, &name)?
                    }
                    Some(file) => self.python_export_presence(file, &name)?,
                    None => Some(false),
                };
                if presence == Some(false) {
                    let separator = if module.ends_with('.') { "" } else { "." };
                    if let Some(child) = codesage_protocol::python::load_module(
                        &format!("{module}{separator}{name}"),
                        &row.from_file,
                        indexed,
                        |directory| self.python_package_directory(directory, probes),
                    )? {
                        loaded.loaded.extend(child.loaded);
                        loaded.module_keys.extend(child.module_keys);
                    }
                }
            }
        }
        Ok(Some(loaded))
    }

    fn python_namespace_presence(
        &self,
        file: &str,
        namespace: &[(String, PythonBindingTarget)],
        name: &str,
    ) -> Result<Option<bool>> {
        let presence = if let Some((_, target)) = namespace.iter().find(|(key, _)| key == name) {
            self.python_target_presence(file, name, target, 0)?
        } else if let Some((_, target)) = namespace.iter().find(|(key, _)| key == "*") {
            self.python_target_presence(file, name, target, 0)?
        } else {
            Some(false)
        };
        if presence != Some(false) {
            return Ok(presence);
        }
        let getter = match namespace.iter().find(|(key, _)| key == "__getattr__") {
            Some((_, target)) => self.python_target_presence(file, "__getattr__", target, 0)?,
            None => Some(false),
        };
        Ok(Self::python_presence_with_getter(presence, getter))
    }

    fn python_presence_with_getter(presence: Option<bool>, getter: Option<bool>) -> Option<bool> {
        if presence == Some(false) && getter != Some(false) {
            None
        } else {
            presence
        }
    }

    pub fn python_export_presence(&self, file: &str, name: &str) -> Result<Option<bool>> {
        self.python_presence(file, name, false, 0)
    }

    pub fn python_wildcard_exports_name(&self, file: &str, name: &str) -> Result<Option<bool>> {
        self.python_presence(file, name, true, 0)
    }

    fn python_presence(
        &self,
        file: &str,
        name: &str,
        wildcard: bool,
        depth: usize,
    ) -> Result<Option<bool>> {
        codesage_protocol::work::checkpoint()?;
        if depth >= 32
            || !self.file_interpretation_matches(
                file,
                codesage_protocol::python::BINDING_INTERPRETATION,
            )?
        {
            return Ok(None);
        }
        if wildcard {
            if let Some(all) = self.python_export_binding(file, "__all__")?
                && all.bound
                && !all.deleted
            {
                return Ok(all
                    .export_names
                    .map(|names| names.iter().any(|n| n == name)));
            }
            if self.python_binding_presence(file, "__getattr__", depth + 1)? != Some(false) {
                return Ok(None);
            }
            if name.starts_with('_') {
                return Ok(Some(false));
            }
        }
        let presence = self.python_binding_presence(file, name, depth + 1)?;
        if presence != Some(false) {
            return Ok(presence);
        }
        let getter = self.python_binding_presence(file, "__getattr__", depth + 1)?;
        Ok(Self::python_presence_with_getter(presence, getter))
    }

    fn python_binding_presence(
        &self,
        file: &str,
        name: &str,
        depth: usize,
    ) -> Result<Option<bool>> {
        if let Some(target) = self.python_export_binding(file, name)? {
            self.python_target_presence(file, name, &target, depth)
        } else if let Some(target) = self.python_export_binding(file, "*")? {
            self.python_target_presence(file, name, &target, depth)
        } else {
            Ok(Some(false))
        }
    }

    fn python_target_presence(
        &self,
        file: &str,
        name: &str,
        target: &PythonBindingTarget,
        depth: usize,
    ) -> Result<Option<bool>> {
        if depth >= 32 {
            return Ok(None);
        }
        if target.deleted || !target.bound {
            return Ok(Some(false));
        }
        if !target.wildcard {
            return Ok(Some(true));
        }
        let Some(module) = &target.module else {
            return Ok(None);
        };
        let Some(loaded) = self.python_loaded_module(file, module)? else {
            return Ok(None);
        };
        let Some(origin) = loaded.file else {
            return Ok(Some(false));
        };
        let presence = self.python_presence(&origin, name, true, depth + 1)?;
        if presence != Some(false) {
            return Ok(presence);
        }
        match &target.fallback {
            Some(fallback) if fallback.bound => {
                self.python_target_presence(file, name, fallback, depth + 1)
            }
            _ => Ok(Some(false)),
        }
    }

    pub fn import_targets_for_file(&self, file_path: &str) -> Result<Vec<String>> {
        let sql = r#"
            SELECT DISTINCT f_to.path
            FROM refs r
            JOIN files f_from ON r.from_file_id = f_from.id
            JOIN symbols s ON (
              s.qualified_name = r.to_name
              OR (
                s.name = r.to_name
                AND NOT EXISTS (
                  SELECT 1
                  FROM symbols s2
                  WHERE s2.name = r.to_name
                    AND s2.file_id <> s.file_id
                    AND NOT (
                      (s2.kind = 'method' OR (s2.kind = 'function' AND s2.name <> s2.qualified_name))
                      AND EXISTS (SELECT 1 FROM files f2 WHERE f2.id = s2.file_id AND f2.language = 'c')
                    )
                )
              )
            )
            JOIN files f_to ON s.file_id = f_to.id
            WHERE (r.kind IN ('import', 'include', 'inheritance', 'trait_use')
                   OR (r.kind = 'import_binding' AND f_from.language = 'python'))
              AND NOT (r.kind = 'import' AND f_from.language IN ('go', 'javascript', 'typescript'))
              AND f_from.language <> 'python'
              AND f_from.path = ?1
              AND NOT (f_to.language = 'c' AND (
                s.kind = 'method' OR (s.kind = 'function' AND r.to_name <> s.qualified_name)
              ))
              AND f_from.path <> f_to.path
        "#;
        let mut stmt = self.conn.prepare(sql)?;
        let mut rows = stmt
            .query_map(params![file_path], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.extend(
            self.python_file_import_pairs()?
                .into_keys()
                .filter(|(from, _)| from == file_path)
                .map(|(_, to)| to),
        );
        rows.sort();
        rows.dedup();
        Ok(rows)
    }

    pub fn import_sources_for_file(&self, file_path: &str) -> Result<Vec<String>> {
        let sql = r#"
            SELECT DISTINCT f_from.path
            FROM refs r
            JOIN files f_from ON r.from_file_id = f_from.id
            JOIN symbols s ON (
              s.qualified_name = r.to_name
              OR (
                s.name = r.to_name
                AND NOT EXISTS (
                  SELECT 1
                  FROM symbols s2
                  WHERE s2.name = r.to_name
                    AND s2.file_id <> s.file_id
                    AND NOT (
                      (s2.kind = 'method' OR (s2.kind = 'function' AND s2.name <> s2.qualified_name))
                      AND EXISTS (SELECT 1 FROM files f2 WHERE f2.id = s2.file_id AND f2.language = 'c')
                    )
                )
              )
            )
            JOIN files f_to ON s.file_id = f_to.id
            WHERE (r.kind IN ('import', 'include', 'inheritance', 'trait_use')
                   OR (r.kind = 'import_binding' AND f_from.language = 'python'))
              AND NOT (r.kind = 'import' AND f_from.language IN ('go', 'javascript', 'typescript'))
              AND f_from.language <> 'python'
              AND f_to.path = ?1
              AND NOT (f_to.language = 'c' AND (
                s.kind = 'method' OR (s.kind = 'function' AND r.to_name <> s.qualified_name)
              ))
              AND f_from.path <> f_to.path
        "#;
        let mut stmt = self.conn.prepare(sql)?;
        let mut rows = stmt
            .query_map(params![file_path], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.extend(
            self.python_file_import_pairs()?
                .into_keys()
                .filter(|(_, to)| to == file_path)
                .map(|(from, _)| from),
        );
        rows.sort();
        rows.dedup();
        Ok(rows)
    }

    /// Every JavaScript/TypeScript and Go import and C/C++ include, grouped per
    /// importer, specifier, and the statement that loads it.
    /// These name files or packages, so the refs x symbols join in
    /// [`Self::enumerate_file_import_pairs`] never sees them; the graph crate
    /// resolves them against the indexed file set.
    pub fn path_import_refs(&self) -> Result<Vec<PathImport>> {
        let mut sql = path_import_refs_sql();
        if !self.has_ref_macro_mask()? {
            sql = sql.replacen("COALESCE(r.macro_mask, 0)", "0", 1);
        }
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map([], |row| {
            Ok(PathImport {
                from: row.get(0)?,
                spec: row.get(1)?,
                lazy_only: row.get::<_, i64>(2)? != 0,
                load: JsLoad::of_mask(row.get(3)?),
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Every JavaScript/TypeScript module specifier with how its file loads it,
    /// by path and specifier.
    pub fn js_import_loads(&self) -> Result<Vec<(String, String, JsImportLoads)>> {
        let mut stmt = self.conn.prepare(&js_import_loads_sql())?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                JsImportLoads {
                    imported: row.get::<_, i64>(2)? == 0,
                    required: row.get::<_, i64>(3)? != 0,
                },
            ))
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn has_go_package_imports(&self) -> Result<bool> {
        Ok(self
            .conn
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM files f CROSS JOIN refs r ON r.from_file_id = f.id
             WHERE f.language = 'go' AND r.kind = 'import')",
            )?
            .query_row([], |row| row.get(0))?)
    }

    /// Unresolved (from_path, to_name) import/include pairs for bulk resolution.
    pub fn import_include_refs_all(&self) -> Result<Vec<(String, String)>> {
        let mut stmt = self.conn.prepare(&import_include_refs_all_sql())?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn file_import_references(&self) -> Result<Vec<Reference>> {
        self.query_refs(&file_import_references_sql(), [])
    }

    pub fn import_cycle_cache_key(&self) -> Option<String> {
        self.conn
            .path()
            .filter(|p| !p.is_empty())
            .map(str::to_string)
    }

    pub fn import_cycle_validity_token(&self) -> Result<(i64, i64, i64, i64, i64, i64)> {
        let token = self.conn.query_row(
            &format!(
                "SELECT
                 (SELECT COUNT(*) FROM refs WHERE kind IN {IMPORT_EDGE_KINDS_SQL}),
                 (SELECT COALESCE(MAX(id), 0) FROM refs WHERE kind IN {IMPORT_EDGE_KINDS_SQL}),
                 (SELECT COALESCE(SUM(line + length(to_name) + length(kind) + lazy), 0)
                  FROM refs WHERE kind IN {IMPORT_EDGE_KINDS_SQL}),
                 (SELECT COUNT(*) FROM symbols),
                 (SELECT COALESCE(MAX(id), 0) FROM symbols),
                 (SELECT COALESCE(SUM(file_id + line_start + line_end + length(qualified_name)), 0)
                  FROM symbols)"
            ),
            [],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                ))
            },
        )?;
        Ok(token)
    }

    pub fn list_file_dependencies(&self, file_path: &str) -> Result<DependencyEntry> {
        if self.file_id_for_path(file_path)?.is_none() {
            return Ok(DependencyEntry {
                handle: Handle::file(file_path)
                    .map(|h| h.to_string())
                    .unwrap_or_default(),
                file_path: file_path.to_string(),
                found: false,
                note: Some(
                    "file is not indexed; verify the repo-relative path or run `codesage index`"
                        .to_string(),
                ),
                imports: Vec::new(),
                test_imports: Vec::new(),
                externals: Default::default(),
                unresolved_imports: Vec::new(),
                intra_file_imports: 0,
                raw_imports: None,
                imported_by: Vec::new(),
            });
        }

        // A target named by any product-scope directive stays in `imports`;
        // only targets named exclusively from test code move to `test_imports`.
        let mut imports_stmt = self.conn.prepare(&format!(
            "SELECT r.to_name, MIN({REF_IS_TEST_SQL})
             FROM refs r JOIN files f ON r.from_file_id = f.id
             WHERE f.path = ?1 AND (r.kind IN ('import', 'include')
                   OR (r.kind = 'import_binding' AND f.language = 'python'))
             GROUP BY r.to_name
             ORDER BY MIN(r.id)"
        ))?;
        let mut imports = Vec::new();
        let mut test_imports = Vec::new();
        for row in imports_stmt.query_map(params![file_path], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)? != 0))
        })? {
            let (to_name, is_test) = row?;
            if is_test {
                test_imports.push(to_name);
            } else {
                imports.push(to_name);
            }
        }

        // The second arm finds refs that name one of the target file's symbols.
        // Each of its three match rules is a separate lookup keyed by the
        // target's symbols, so the planner drives from that file instead of
        // from every import ref; the final UNION removes duplicate paths.
        // `instr(r.to_name, '\\') > 0` follows from the PHP rule's equality
        // and lets it use idx_refs_php_name_nocase.
        let mut imported_by_stmt = self.conn.prepare(IMPORTED_BY_SQL)?;
        let mut imported_by: Vec<String> = imported_by_stmt
            .query_map(params![file_path], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        imported_by.extend(
            self.python_file_import_pairs()?
                .into_keys()
                .filter(|(_, to)| to == file_path)
                .map(|(from, _)| from),
        );
        imported_by.sort();
        imported_by.dedup();

        Ok(DependencyEntry {
            handle: Handle::file(file_path)
                .map(|h| h.to_string())
                .unwrap_or_default(),
            file_path: file_path.to_string(),
            found: true,
            note: None,
            imports,
            test_imports,
            externals: Default::default(),
            unresolved_imports: Vec::new(),
            intra_file_imports: 0,
            raw_imports: None,
            imported_by,
        })
    }

    /// `(is_test, interpretation)` for each indexed path in `paths`; paths the
    /// index does not hold are absent. Lets a consumer trust the stored flag
    /// on rows written under the current interpretation and fall back to a
    /// path heuristic for older rows.
    pub fn file_test_flags(
        &self,
        paths: &[String],
    ) -> Result<HashMap<String, (bool, Option<String>)>> {
        let mut out = HashMap::with_capacity(paths.len());
        if paths.is_empty() {
            return Ok(out);
        }
        // Bind in chunks so a wide result page stays under SQLite's variable cap.
        for chunk in paths.chunks(500) {
            let placeholders: Vec<String> = (1..=chunk.len()).map(|i| format!("?{i}")).collect();
            let sql = format!(
                "SELECT path, is_test, interpretation FROM files WHERE path IN ({})",
                placeholders.join(",")
            );
            let mut stmt = self.conn.prepare_cached(&sql)?;
            let params: Vec<&dyn rusqlite::types::ToSql> = chunk
                .iter()
                .map(|p| p as &dyn rusqlite::types::ToSql)
                .collect();
            let rows = stmt.query_map(params.as_slice(), |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)? != 0,
                    row.get::<_, Option<String>>(2)?,
                ))
            })?;
            for row in rows {
                let (path, is_test, interpretation) = row?;
                out.insert(path, (is_test, interpretation));
            }
        }
        Ok(out)
    }

    /// `(path, is_test, interpretation)` for every indexed file, path order.
    pub fn all_file_test_flags(&self) -> Result<Vec<(String, bool, Option<String>)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT path, is_test, interpretation FROM files ORDER BY path")?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)? != 0,
                    row.get::<_, Option<String>>(2)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Batched lookup: returns a map from file_path → symbols for all distinct
    /// paths in one query. Empty entry for paths with no symbols.
    pub fn symbols_for_files(
        &self,
        file_paths: &[String],
    ) -> Result<std::collections::HashMap<String, Vec<Symbol>>> {
        use std::collections::HashMap;
        let mut out: HashMap<String, Vec<Symbol>> = HashMap::with_capacity(file_paths.len());
        if file_paths.is_empty() {
            return Ok(out);
        }
        for path in file_paths {
            out.entry(path.clone()).or_default();
        }
        let placeholders: Vec<String> = (1..=file_paths.len()).map(|i| format!("?{i}")).collect();
        let signature = self.symbol_signature_projection()?;
        let sql = format!(
            "SELECT s.name, s.qualified_name, s.kind, f.path,
                    s.line_start, s.line_end, s.col_start, s.col_end, s.rationale, s.visibility, s.is_test, {signature}
             FROM symbols s JOIN files f ON s.file_id = f.id
             WHERE f.path IN ({})
             ORDER BY s.line_start",
            placeholders.join(",")
        );
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let params: Vec<&dyn rusqlite::types::ToSql> = file_paths
            .iter()
            .map(|p| p as &dyn rusqlite::types::ToSql)
            .collect();
        let rows = stmt.query_map(params.as_slice(), row_to_symbol)?;
        for sym_res in rows {
            let sym = sym_res?;
            out.entry(sym.file_path.clone()).or_default().push(sym);
        }
        for symbols in out.values_mut() {
            mark_overloads(symbols);
        }
        Ok(out)
    }

    pub fn symbols_for_file(&self, file_path: &str) -> Result<Vec<Symbol>> {
        let signature = self.symbol_signature_projection()?;
        let mut stmt = self.conn.prepare(&format!(
            "SELECT s.name, s.qualified_name, s.kind, f.path,
                    s.line_start, s.line_end, s.col_start, s.col_end, s.rationale, s.visibility, s.is_test, {signature}
             FROM symbols s JOIN files f ON s.file_id = f.id
             WHERE f.path = ?1
             ORDER BY s.line_start",
        ))?;
        let mut rows = stmt
            .query_map(params![file_path], row_to_symbol)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        mark_overloads(&mut rows);
        Ok(rows)
    }

    /// Every vec0 chunk table in the DB, across all models, not just the
    /// one this connection was opened for. A real chunk table is a
    /// `chunks_`-prefixed table with a vec0 `_info` shadow sibling; the
    /// sibling check filters out FTS sidecars and vec0's own shadow tables,
    /// which share the prefix. Same identification rule as the open-time
    /// chunk-table discovery in `db/mod.rs`.
    pub(super) fn all_chunk_table_names(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT m.name FROM sqlite_master m
             WHERE m.type = 'table' AND m.name GLOB 'chunks_*'
               AND EXISTS (
                   SELECT 1 FROM sqlite_master aux
                   WHERE aux.type = 'table' AND aux.name = m.name || '_info'
               )
             ORDER BY m.name",
        )?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub(super) fn table_exists(&self, name: &str) -> Result<bool> {
        let n: i64 = self
            .conn
            .prepare_cached(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
            )?
            .query_row(params![name], |row| row.get(0))?;
        Ok(n > 0)
    }

    /// Drop one file's structural rows: the `files` row and, by cascade,
    /// its `symbols`, `refs`, `symbol_fingerprints`, and
    /// `file_trust_boundaries`. Unlike [`Database::remove_file`] this leaves
    /// semantic chunks, git history, and feature rows alone: the file still
    /// exists on disk, only a structural pass could not process it, and those
    /// layers derive their state independently. With no `files` row the next
    /// incremental pass sees no stored hash and retries the file. Returns
    /// whether a row existed.
    pub fn remove_structural_file(&self, path: &str) -> Result<bool> {
        let n = self
            .conn
            .prepare_cached("DELETE FROM files WHERE path = ?1")?
            .execute(params![path])?;
        Ok(n > 0)
    }

    /// Remove one file from every per-path store: `files` (FK cascades cover
    /// symbols / refs / fingerprints / trust boundaries), semantic freshness,
    /// git history, feature membership, and EVERY model's chunk table plus
    /// its FTS sidecar. Sweeping all chunk tables, not just the active one,
    /// matters because a structural-only pass (`codesage index --no-semantic`)
    /// opens without a model, and a per-model delete would leave the removed
    /// file searchable until the next semantic sweep. Deleting a feature's
    /// entry file also removes the feature, since a feature without its entry
    /// is no slice at all. Savepoint-wrapped so a
    /// mid-delete failure can't leave the removal half-applied; a savepoint
    /// (not a bare BEGIN) composes with a caller's outer transaction.
    pub fn remove_file(&self, path: &str) -> Result<()> {
        self.conn.execute_batch("SAVEPOINT remove_file")?;
        let result = (|| -> Result<()> {
            let mut chunk_tables = Vec::new();
            for table in self.all_chunk_table_names()? {
                let sync = self.ensure_sidecars(&table, None)?;
                let has_fts = self.table_exists(&crate::schema::fts_table_name(&table))?;
                chunk_tables.push((table, has_fts.then_some(sync)));
            }
            self.conn
                .prepare_cached("DELETE FROM files WHERE path = ?1")?
                .execute(params![path])?;
            self.conn
                .prepare_cached("DELETE FROM semantic_files WHERE path = ?1")?
                .execute(params![path])?;
            // Git history can exist without a structural index, so it has no FK cascade.
            self.conn
                .prepare_cached("DELETE FROM git_files WHERE path = ?1")?
                .execute(params![path])?;
            self.conn
                .prepare_cached("DELETE FROM git_co_changes WHERE file_a = ?1 OR file_b = ?1")?
                .execute(params![path])?;
            self.conn
                .prepare_cached("DELETE FROM feature_files WHERE path = ?1")?
                .execute(params![path])?;
            self.conn
                .prepare_cached("DELETE FROM features WHERE entry_path = ?1")?
                .execute(params![path])?;
            self.conn
                .prepare_cached(
                    "UPDATE features SET entrypoints = (
                         SELECT json_group_array(json(value))
                         FROM json_each(features.entrypoints)
                         WHERE json_extract(value, '$.path') <> ?1
                     )
                     WHERE EXISTS (
                         SELECT 1 FROM json_each(features.entrypoints)
                         WHERE json_extract(value, '$.path') = ?1
                     )",
                )?
                .execute(params![path])?;
            for (table, fts) in &chunk_tables {
                self.delete_chunk_rows_for_path(table, path, *fts)?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.conn.execute_batch("RELEASE remove_file")?;
                Ok(())
            }
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK TO remove_file");
                if let Err(re) = self.conn.execute_batch("RELEASE remove_file") {
                    tracing::warn!(
                        error = %re,
                        "failed to release savepoint remove_file after rollback"
                    );
                }
                Err(e)
            }
        }
    }

    pub fn all_file_paths(&self) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare("SELECT path FROM files ORDER BY path")?;
        let paths = stmt
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(paths)
    }

    pub fn file_count(&self) -> Result<usize> {
        let n: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM files", [], |row| row.get(0))?;
        Ok(n as usize)
    }

    /// File count per language, descending, without hydrating file rows.
    pub fn file_counts_by_language(&self) -> Result<Vec<(String, usize)>> {
        let mut stmt = self.conn.prepare(
            "SELECT language, COUNT(*) AS n FROM files
             GROUP BY language
             ORDER BY n DESC, language ASC",
        )?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)? as usize))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn symbol_count(&self) -> Result<usize> {
        let n: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM symbols", [], |row| row.get(0))?;
        Ok(n as usize)
    }

    pub fn reference_count(&self) -> Result<usize> {
        let n: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM refs", [], |row| row.get(0))?;
        Ok(n as usize)
    }

    /// Count refs targeting each of the given short names in a single query.
    /// Matches against both `to_name` and `to_name_tail` so language-qualified
    /// callsites (`App\Foo::bar`, `pkg.foo.bar`) still resolve back to a
    /// short-name lookup, mirroring the unqualified branch of `find_references`.
    /// Names with no matching refs are returned with a count of 0 so the caller
    /// can rely on a complete keyset.
    pub fn reference_counts_for_names(
        &self,
        names: &[String],
    ) -> Result<std::collections::HashMap<String, u32>> {
        self.reference_counts_for_names_excluding(names, &[])
    }

    /// Paths of Rust files holding a reference whose `macro_mask` shares a bit
    /// with `mask`.
    pub fn files_with_macro_mask(&self, mask: u16) -> Result<Vec<String>> {
        if !self.has_ref_macro_mask()? {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare_cached(
            "SELECT DISTINCT f.path FROM refs r JOIN files f ON f.id = r.from_file_id
             WHERE r.macro_mask IS NOT NULL AND (r.macro_mask & ?1) <> 0
               AND f.language = 'rust'
             ORDER BY f.path",
        )?;
        let rows = stmt.query_map(params![i64::from(mask)], |row| row.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// [`Self::reference_counts_for_names`] without the rows of each
    /// `(path, mask)` file whose `macro_mask` shares a bit with `mask`.
    pub fn reference_counts_for_names_excluding(
        &self,
        names: &[String],
        shadowed: &[(String, u16)],
    ) -> Result<std::collections::HashMap<String, u32>> {
        use std::collections::HashMap;
        let mut out: HashMap<String, u32> = HashMap::with_capacity(names.len());
        if names.is_empty() {
            return Ok(out);
        }
        for n in names {
            out.entry(n.clone()).or_insert(0);
        }
        let placeholders: Vec<String> = (1..=names.len()).map(|i| format!("?{i}")).collect();
        // Count (name, file, line) sites: an import's module and binding can both
        // name the same symbol at different columns. Omitting column avoids that
        // double count but also collapses multiple real calls on one line.
        let shadowed = if shadowed.is_empty() || !self.has_ref_macro_mask()? {
            &[][..]
        } else {
            shadowed
        };
        let shadow_json = serde_json::to_string(shadowed)?;
        let (with, keep) = if shadowed.is_empty() {
            (String::new(), String::new())
        } else {
            (
                format!(
                    "WITH shadow(path, mask) AS (SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?{})) ",
                    names.len() + 1
                ),
                " AND NOT EXISTS (SELECT 1 FROM shadow s JOIN files sf ON sf.path = s.path
                    WHERE sf.id = refs.from_file_id AND (COALESCE(refs.macro_mask, 0) & s.mask) <> 0)"
                    .to_string(),
            )
        };
        let sql = format!(
            "{with}SELECT name, COUNT(*) AS c FROM (
                SELECT DISTINCT name, from_file_id, line FROM (
                    SELECT to_name AS name, from_file_id, line FROM refs
                    WHERE to_name IN ({ph}){keep}
                    UNION ALL
                    SELECT to_name_tail AS name, from_file_id, line FROM refs
                    WHERE to_name_tail IN ({ph}) AND to_name_tail <> to_name{keep}
                )
            ) GROUP BY name",
            ph = placeholders.join(",")
        );
        let mut stmt = self.conn.prepare(&sql)?;
        // Bind the same name list once: SQLite reuses the param indices across
        // both halves of the UNION because we use positional `?N` references.
        let mut params: Vec<&dyn rusqlite::types::ToSql> = names
            .iter()
            .map(|p| p as &dyn rusqlite::types::ToSql)
            .collect();
        if !shadowed.is_empty() {
            params.push(&shadow_json);
        }
        let rows = stmt.query_map(params.as_slice(), |row| {
            let name: String = row.get(0)?;
            let c: i64 = row.get(1)?;
            Ok((name, c))
        })?;
        for r in rows {
            let (name, c) = r?;
            *out.entry(name).or_insert(0) += c.max(0) as u32;
        }
        Ok(out)
    }

    /// [`Self::reference_counts_for_names`] for a name set too large to bind:
    /// one pass over every `refs` row instead of indexed lookups per batch.
    /// A row counts for its `to_name` and for its `to_name_tail` when either
    /// is in `names`, and each name counts distinct `(from_file_id, line)`
    /// sites, so a tail equal to its `to_name` adds nothing. Only text values
    /// match, as in SQL. Every name in `names` is present in the result, at
    /// zero when nothing references it.
    pub fn reference_counts_for_name_set(
        &self,
        names: &HashSet<String>,
    ) -> Result<HashMap<String, u32>> {
        use rusqlite::types::ValueRef;
        let lookup = |value: ValueRef<'_>| match value {
            ValueRef::Text(bytes) => std::str::from_utf8(bytes)
                .ok()
                .and_then(|name| names.get(name)),
            _ => None,
        };
        let mut sites: HashSet<(&str, i64, i64)> = HashSet::new();
        let mut stmt = self
            .conn
            .prepare_cached("SELECT to_name, to_name_tail, from_file_id, line FROM refs")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let file: i64 = row.get(2)?;
            let line: i64 = row.get(3)?;
            for column in 0..2 {
                if let Some(name) = lookup(row.get_ref(column)?) {
                    sites.insert((name.as_str(), file, line));
                }
            }
        }
        let mut out: HashMap<String, u32> = names.iter().map(|name| (name.clone(), 0)).collect();
        for (name, _, _) in sites {
            if let Some(count) = out.get_mut(name) {
                *count += 1;
            }
        }
        Ok(out)
    }

    /// Indexed (id, path, language) rows in stable path order.
    pub fn all_files_with_id_and_language(&self) -> Result<Vec<(i64, String, Language)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, path, language FROM files ORDER BY path")?;
        let rows = stmt
            .query_map([], row_to_file_lang)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn file_language_matches(&self, path: &str, language: Language) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM files WHERE path = ?1 AND language = ?2)",
            params![path, language.as_str()],
            |row| row.get(0),
        )?)
    }

    /// Outgoing (to_name, kind) references for derivation without reparsing.
    pub fn refs_outgoing_for_file_id(&self, file_id: i64) -> Result<Vec<(String, ReferenceKind)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT to_name, kind FROM refs WHERE from_file_id = ?1")?;
        let rows = stmt
            .query_map(params![file_id], |row| {
                let to_name: String = row.get(0)?;
                let kind_str: String = row.get(1)?;
                let kind = row_reference_kind(&kind_str)?;
                Ok((to_name, kind))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// [`Self::refs_outgoing_for_file_id`] without the rows that say what the
    /// file uses, which are most of them. A kind this build does not know is
    /// still an error.
    pub fn import_refs_for_file_id(&self, file_id: i64) -> Result<Vec<(String, ReferenceKind)>> {
        let mut stmt = self.conn.prepare_cached(
            "SELECT to_name, kind FROM refs
             WHERE from_file_id = ?1
               AND kind NOT IN ('call', 'macro_call', 'function_value', 'value_use',
                                'instantiation', 'inheritance', 'type_hint', 'route_handler')",
        )?;
        let rows = stmt.query_map(params![file_id], |row| {
            let kind: String = row.get(1)?;
            Ok((row.get(0)?, row_reference_kind(&kind)?))
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn include_refs_for_file(&self, path: &str, limit: u32) -> Result<Vec<String>> {
        let sql = format!(
            "SELECT to_name FROM refs
             WHERE kind = 'include' AND kind IN {IMPORT_EDGE_KINDS_SQL}
               AND from_file_id = (SELECT id FROM files WHERE path = ?1)
             ORDER BY to_name LIMIT ?2"
        );
        let mut stmt = self.conn.prepare_cached(&sql)?;
        let rows = stmt.query_map(params![path, limit], |row| row.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Replace every `file_trust_boundaries` row for `file_id` with `tags`.
    /// Idempotent (writing the same set twice yields the same DB state). Use
    /// inside an `execute_batch` for indexer-time writes; the wrapper opens
    /// its own transaction so a partial failure rolls back cleanly.
    pub fn replace_file_trust_boundaries(
        &self,
        file_id: i64,
        tags: &[TrustBoundary],
    ) -> Result<()> {
        self.conn
            .execute_batch("SAVEPOINT replace_file_trust_boundaries")?;
        let result = (|| -> Result<()> {
            self.conn
                .prepare_cached("DELETE FROM file_trust_boundaries WHERE file_id = ?1")?
                .execute(params![file_id])?;
            // An empty derived set must remain distinguishable from never-derived.
            self.conn
                .prepare_cached(
                    "UPDATE files SET boundaries_derived_at = unixepoch() WHERE id = ?1",
                )?
                .execute(params![file_id])?;
            if tags.is_empty() {
                return Ok(());
            }
            let mut stmt = self.conn.prepare_cached(
                "INSERT OR IGNORE INTO file_trust_boundaries (file_id, boundary) VALUES (?1, ?2)",
            )?;
            for t in tags {
                stmt.execute(params![file_id, t.as_str()])?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.conn
                    .execute_batch("RELEASE replace_file_trust_boundaries")?;
                Ok(())
            }
            Err(e) => {
                let _ = self
                    .conn
                    .execute_batch("ROLLBACK TO replace_file_trust_boundaries");
                if let Err(re) = self
                    .conn
                    .execute_batch("RELEASE replace_file_trust_boundaries")
                {
                    tracing::warn!(
                        error = %re,
                        "failed to release savepoint replace_file_trust_boundaries after rollback"
                    );
                }
                Err(e)
            }
        }
    }

    /// Files that have never had their trust boundaries derived (or were
    /// indexed before the marker column existed). Empty when every
    /// indexed file has been derived at least once. Pair with
    /// `derive_for_files` for a targeted catch-up pass.
    pub fn files_pending_boundary_derivation(&self) -> Result<Vec<(i64, String, Language)>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, path, language FROM files
             WHERE boundaries_derived_at = 0
             ORDER BY path",
        )?;
        let rows = stmt
            .query_map([], row_to_file_lang)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn file_trust_boundary_count(&self) -> Result<usize> {
        let n: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM file_trust_boundaries", [], |r| {
                    r.get(0)
                })?;
        Ok(n as usize)
    }

    /// Per-boundary file counts across the whole project, descending by count.
    /// Backs the trust-boundary cluster summary in `project_overview`.
    pub fn trust_boundary_counts(&self) -> Result<Vec<(TrustBoundary, usize)>> {
        let mut stmt = self.conn.prepare(
            "SELECT boundary, COUNT(*) AS n FROM file_trust_boundaries
             GROUP BY boundary ORDER BY n DESC",
        )?;
        let rows: Vec<(TrustBoundary, usize)> = stmt
            .query_map([], |row| {
                let s: String = row.get(0)?;
                let n: i64 = row.get(1)?;
                let b = row_enum(&s, TrustBoundary::parse, "TrustBoundary")?;
                Ok((b, n as usize))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Trust boundaries for one file identified by repo-relative path. Empty
    /// when the file has no row (never derived, or genuinely no boundary
    /// signal). Sorted by enum discriminant for stable output.
    pub fn trust_boundaries_for_file_path(&self, path: &str) -> Result<Vec<TrustBoundary>> {
        let mut stmt = self.conn.prepare(
            "SELECT b.boundary FROM file_trust_boundaries b
             JOIN files f ON f.id = b.file_id
             WHERE f.path = ?1",
        )?;
        let rows: Vec<TrustBoundary> = stmt
            .query_map(params![path], |row| {
                let s: String = row.get(0)?;
                row_enum(&s, TrustBoundary::parse, "TrustBoundary")
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut tags = rows;
        tags.sort();
        tags.dedup();
        Ok(tags)
    }

    /// Count of distinct trust boundaries per indexed file path (omitting files with zero).
    pub fn file_trust_boundary_counts(&self) -> Result<std::collections::HashMap<String, usize>> {
        let mut stmt = self.conn.prepare(
            "SELECT f.path, COUNT(*) FROM file_trust_boundaries b
             JOIN files f ON f.id = b.file_id
             GROUP BY f.path",
        )?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)? as usize))
            })?
            .collect::<rusqlite::Result<std::collections::HashMap<_, _>>>()?;
        Ok(rows)
    }
}

fn escape_like(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

#[cfg(test)]
mod tests {
    use codesage_protocol::{
        FeatureConfidence, FeatureFileRef, FeatureFileRole, FeatureKind, FeatureRecord, Language,
    };

    use super::Database;

    #[test]
    fn whole_graph_import_queries_read_refs_through_the_import_edge_index() {
        let db = Database::open_in_memory().unwrap();
        for (name, sql) in [
            ("symbol_import", super::symbol_import_refs_sql()),
            ("python", super::python_file_import_refs_sql()),
            ("path", super::path_import_refs_sql()),
            ("import_include", super::import_include_refs_all_sql()),
            ("file_import", super::file_import_references_sql()),
        ] {
            let mut stmt = db
                .conn
                .prepare(&format!("EXPLAIN QUERY PLAN {sql}"))
                .unwrap();
            let plan = stmt
                .query_map([], |row| row.get::<_, String>(3))
                .unwrap()
                .collect::<rusqlite::Result<Vec<_>>>()
                .unwrap();
            assert!(
                plan.iter().any(|step| step.starts_with("SEARCH r USING")
                    && step.contains("INDEX idx_refs_import_edges")),
                "{name}: {plan:?}"
            );
            assert!(
                !plan.iter().any(|step| step.starts_with("SCAN r")),
                "{name}: {plan:?}"
            );
        }
    }

    /// Each symbol-match arm returns the importing files for `import` and
    /// `include`, the only kinds that reach the result (a PHP
    /// `import_binding` ref is dropped by the outer query), and drops other
    /// kinds before joining their files.
    #[test]
    fn imported_by_filters_reference_kinds_in_each_symbol_match() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // (symbol name, qualified name, reference spelling, duplicate the short name elsewhere)
        let arms = [
            ("common", "ns::common", "ns::common", true),
            ("Common", "Common", r"\COMMON", false),
            ("common", "ns::common", "common", false),
        ];
        let kinds = [
            "import",
            "include",
            "import_binding",
            "call",
            "macro_call",
            "function_value",
            "value_use",
            "instantiation",
            "inheritance",
            "trait_use",
            "type_hint",
            "route_handler",
            "unknown_kind",
        ];
        for (arm, (name, qualified, spelling, duplicate)) in arms.into_iter().enumerate() {
            let mut db = Database::open_in_memory().unwrap();
            db.conn
                .execute_batch(
                    "INSERT INTO files (id, path, language, content_hash) VALUES
                     (1, 'target.php', 'php', 'h'), (2, 'other.php', 'php', 'h');",
                )
                .unwrap();
            let add_symbol = |file: i64, qualified: &str| {
                db.conn
                    .execute(
                        "INSERT INTO symbols (file_id, name, qualified_name, kind, line_start, line_end, col_start, col_end)
                         VALUES (?1, ?2, ?3, 'class', 1, 1, 0, 1)",
                        rusqlite::params![file, name, qualified],
                    )
                    .unwrap();
            };
            add_symbol(1, qualified);
            if duplicate {
                add_symbol(2, "other::common");
            }
            for (i, kind) in kinds.iter().enumerate() {
                let id = i as i64 + 10;
                db.conn
                    .execute(
                        "INSERT INTO files (id, path, language, content_hash) VALUES (?1, ?2, 'php', 'h')",
                        rusqlite::params![id, format!("use_{kind}.php")],
                    )
                    .unwrap();
                db.conn
                    .execute(
                        "INSERT INTO refs (from_file_id, to_name, kind, line, col) VALUES (?1, ?2, ?3, 1, 0)",
                        rusqlite::params![id, spelling, kind],
                    )
                    .unwrap();
            }
            let run = |db: &mut Database| {
                let ticks = Arc::new(AtomicUsize::new(0));
                let counter = Arc::clone(&ticks);
                db.conn
                    .progress_handler(
                        1,
                        Some(move || {
                            counter.fetch_add(1, Ordering::Relaxed);
                            false
                        }),
                    )
                    .unwrap();
                let rows: Vec<String> = db
                    .conn
                    .prepare(super::IMPORTED_BY_SQL)
                    .unwrap()
                    .query_map(["target.php"], |row| row.get(0))
                    .unwrap()
                    .collect::<rusqlite::Result<_>>()
                    .unwrap();
                db.conn.progress_handler(0, None::<fn() -> bool>).unwrap();
                (rows, ticks.load(Ordering::Relaxed))
            };
            let (before, small) = run(&mut db);
            assert_eq!(before, ["use_import.php", "use_include.php"], "arm {arm}");
            db.conn
                .execute(
                    "WITH RECURSIVE n(i) AS (SELECT 2 UNION ALL SELECT i + 1 FROM n WHERE i < 1001)
                     INSERT INTO refs (from_file_id, to_name, kind, line, col)
                     SELECT 2, ?1, 'call', i, 0 FROM n",
                    [spelling],
                )
                .unwrap();
            let (after, large) = run(&mut db);
            assert_eq!(before, after, "arm {arm}");
            // Reading and discarding a non-import row costs fewer VM steps than
            // also joining it back to refs and files.
            let per_row = (large - small) as f64 / 1000.0;
            assert!(
                per_row < 10.0,
                "arm {arm}: {small} -> {large} VM steps after adding 1000 calls"
            );
        }
    }

    #[test]
    fn imported_by_query_drives_symbol_matches_from_the_target_file() {
        let db = Database::open_in_memory().unwrap();
        let mut stmt = db
            .conn
            .prepare(&format!("EXPLAIN QUERY PLAN {}", super::IMPORTED_BY_SQL))
            .unwrap();
        let plan = stmt
            .query_map(["src/a.php"], |row| row.get::<_, String>(3))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        // No table is scanned, and every refs lookup is keyed by name or rowid,
        // never walked per importing file.
        let tables = ["r", "f", "f_to", "f_from", "s", "s2"];
        assert!(
            !plan.iter().any(|step| step.starts_with("SCAN ")
                && tables.contains(&step.split_whitespace().nth(1).unwrap_or(""))),
            "{plan:?}"
        );
        for step in plan.iter().filter(|step| step.starts_with("SEARCH r ")) {
            assert!(
                step.ends_with("(to_name=?)") || step.ends_with("(rowid=?)"),
                "{plan:?}"
            );
        }
        // Each of the three symbol match rules starts from the target's path.
        assert_eq!(
            plan.iter()
                .filter(|step| step.starts_with("SEARCH f_to ") && step.ends_with("(path=?)"))
                .count(),
            3,
            "{plan:?}"
        );
        assert!(
            plan.iter()
                .any(|step| step.starts_with("SEARCH r USING INDEX idx_refs_php_name_nocase")),
            "{plan:?}"
        );
    }

    #[test]
    fn python_relative_import_probe_drives_from_the_directory_path_range() {
        let db = Database::open_in_memory().unwrap();
        let mut stmt = db
            .conn
            .prepare(&format!(
                "EXPLAIN QUERY PLAN {}",
                super::PYTHON_RELATIVE_IMPORT_IN_DIRECTORY
            ))
            .unwrap();
        let plan = stmt
            .query_map(["app/api"], |row| row.get::<_, String>(3))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(plan.len(), 2, "{plan:?}");
        assert!(
            plan[0].starts_with("SEARCH f USING INDEX") && plan[0].contains("(path>? AND path<?)"),
            "{plan:?}"
        );
        assert!(
            plan[1].starts_with("SEARCH r USING INDEX idx_refs_from_file"),
            "{plan:?}"
        );
    }

    #[test]
    fn python_binding_evidence_round_trips_and_is_cleared_on_reindex() {
        use codesage_protocol::python::{
            PythonBindingTarget, PythonBindings, PythonClassBinding, PythonReferenceBinding,
        };
        use codesage_protocol::{FileInfo, Reference, ReferenceKind};
        let db = Database::open_in_memory().unwrap();
        let file = FileInfo {
            path: "caller.py".into(),
            language: Language::Python,
            content_hash: "hash".into(),
            is_test: false,
        };
        let id = db.upsert_file(&file).unwrap();
        let row = Reference {
            macro_mask: 0,
            from_file: file.path.clone(),
            from_symbol: Some("run".into()),
            to_name: "patch".into(),
            kind: ReferenceKind::Call,
            line: 4,
            col: 2,
            lazy: false,
            type_checking: false,
            is_test: false,
            to: None,
            from_line: None,
        };
        assert!(db.python_reference_binding(&row).unwrap().is_none());
        let target = PythonBindingTarget {
            module: Some("unittest.mock".into()),
            name: "patch".into(),
            definition_line: None,
            ..Default::default()
        };
        db.insert_python_bindings(
            id,
            &PythonBindings {
                references: vec![PythonReferenceBinding {
                    to_name: row.to_name.clone(),
                    kind: row.kind,
                    line: row.line,
                    col: row.col,
                    target: target.clone(),
                }],
                exports: vec![("patch".into(), target.clone())],
                classes: [2, 6]
                    .into_iter()
                    .map(|definition_line| PythonClassBinding {
                        qualified_class: "View".into(),
                        definition_line,
                        name: "patch".into(),
                        target: target.clone(),
                    })
                    .collect(),
            },
        )
        .unwrap();
        assert_eq!(
            db.python_reference_binding(&row).unwrap(),
            Some(target.clone())
        );
        assert_eq!(
            db.python_export_binding("caller.py", "patch").unwrap(),
            Some(target.clone())
        );
        for line in [2, 6] {
            assert_eq!(
                db.python_class_binding("caller.py", "View", line, "patch")
                    .unwrap(),
                Some(target.clone())
            );
        }
        assert!(
            db.python_export_binding("caller.py", "View.patch")
                .unwrap()
                .is_none()
        );
        db.upsert_file(&file).unwrap();
        assert!(db.python_reference_binding(&row).unwrap().is_none());
        assert!(
            db.python_export_binding("caller.py", "patch")
                .unwrap()
                .is_none()
        );
        for line in [2, 6] {
            assert!(
                db.python_class_binding("caller.py", "View", line, "patch")
                    .unwrap()
                    .is_none()
            );
        }
    }

    fn feature(id: &str, entry: &str, owned: &str) -> FeatureRecord {
        FeatureRecord {
            feature_id: id.into(),
            title: id.into(),
            summary: String::new(),
            kind: FeatureKind::Library,
            source: "test".into(),
            confidence: FeatureConfidence::High,
            entry_path: entry.into(),
            entry_symbol: None,
            entrypoints: Vec::new(),
            entry_route: None,
            entry_command: None,
            test_command: None,
            language: Language::Rust,
            tags: Vec::new(),
            files: vec![
                FeatureFileRef {
                    path: entry.into(),
                    role: FeatureFileRole::Entry,
                    reason: None,
                },
                FeatureFileRef {
                    path: owned.into(),
                    role: FeatureFileRole::Owned,
                    reason: None,
                },
            ],
            trust_boundaries: Vec::new(),
        }
    }

    #[test]
    fn removing_entry_removes_head_but_owned_removal_keeps_head() {
        let db = Database::open_in_memory().unwrap();
        db.upsert_feature(&feature("entry", "src/entry.rs", "src/owned.rs"))
            .unwrap();
        db.remove_file("src/entry.rs").unwrap();
        assert!(db.load_feature("entry").unwrap().is_none());

        db.upsert_feature(&feature("owned", "src/entry.rs", "src/owned.rs"))
            .unwrap();
        db.remove_file("src/owned.rs").unwrap();
        let loaded = db.load_feature("owned").unwrap().expect("head remains");
        assert_eq!(loaded.files.len(), 1);
        assert_eq!(loaded.files[0].path, "src/entry.rs");
    }

    #[test]
    fn symbols_where_overload_count_uses_file_qualified_index() {
        let db = Database::open_in_memory().unwrap();
        let explain_sql = format!("EXPLAIN QUERY PLAN {}", super::OVERLOAD_LINE_COUNT_SQL);
        let mut stmt = db.conn.prepare(&explain_sql).unwrap();
        let plans: Vec<String> = stmt
            .query_map(rusqlite::params![1i64, "zflf_foo_0"], |row| {
                row.get::<_, String>(3)
            })
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        let qualified_seeks = plans
            .iter()
            .filter(|detail| {
                (detail.contains("idx_symbols_file_qualified")
                    && detail.contains("file_id=? AND qualified_name=?"))
                    || (detail.contains("uq_symbols_identity")
                        && detail.contains("file_id=? AND name=? AND qualified_name=?"))
            })
            .count();
        let has_file_only_scan = plans
            .iter()
            .any(|detail| detail.ends_with("(file_id=?)") || detail.contains("SCAN symbols"));
        assert!(
            qualified_seeks == 2 && !has_file_only_scan,
            "both branches must seek by (file_id, qualified_name[/name]) without scanning a whole file: {plans:?}"
        );
    }

    #[test]
    fn symbols_where_holds_read_snapshot_across_overload_count() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use codesage_protocol::{FileInfo, Language, Symbol, SymbolKind};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let writer = Database::open(&path).unwrap();
        let file_id = writer
            .upsert_file(&FileInfo {
                path: "src/overloads.rs".to_string(),
                language: Language::Rust,
                content_hash: "h_snap".to_string(),
                is_test: false,
            })
            .unwrap();
        let make = |line: u32| Symbol {
            name: "dup".to_string(),
            qualified_name: "dup".to_string(),
            kind: SymbolKind::Function,
            file_path: "src/overloads.rs".to_string(),
            line_start: line,
            line_end: line + 1,
            col_start: 0,
            col_end: 10,
            signature: None,
            is_test: false,
            visibility: None,
            overloaded: false,
            same_line_overload: false,
            rationale: Vec::new(),
        };
        writer
            .insert_symbols(file_id, &[make(1), make(10)])
            .unwrap();

        let mut reader = Database::open_read_only(&path).unwrap();
        let deleted = Arc::new(AtomicBool::new(false));
        let ticks = Arc::new(AtomicUsize::new(0));
        let deleted_cb = Arc::clone(&deleted);
        let ticks_cb = Arc::clone(&ticks);
        let path_cb = path.clone();
        reader
            .conn
            .progress_handler(
                10,
                Some(move || {
                    // Fire after the initial read mark is established so a
                    // snapshot-less `symbols_where` would still read both rows
                    // while its follow-up overload count sees only the survivor.
                    if ticks_cb.fetch_add(1, Ordering::SeqCst) >= 2
                        && !deleted_cb.swap(true, Ordering::SeqCst)
                    {
                        let mutator = Database::open(&path_cb).unwrap();
                        mutator
                            .conn
                            .execute("DELETE FROM symbols WHERE line_start = 10", [])
                            .unwrap();
                    }
                    false
                }),
            )
            .unwrap();

        let found = reader.find_symbols("dup", None).unwrap();
        assert!(deleted.load(Ordering::SeqCst), "race hook must have fired");
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(
            found.iter().all(|s| s.overloaded && !s.same_line_overload),
            "pinned snapshot must preserve overload flags despite concurrent deletion: {found:?}"
        );
        let handles: Vec<String> = found
            .iter()
            .map(|s| s.try_handle().expect("valid @line handle").to_string())
            .collect();
        assert_eq!(
            handles,
            vec![
                "sym:src/overloads.rs#dup@1".to_string(),
                "sym:src/overloads.rs#dup@10".to_string(),
            ]
        );

        // Once the snapshot ends, a fresh lookup sees only the surviving row.
        let after = reader.find_symbols("dup", None).unwrap();
        assert_eq!(after.len(), 1);
        assert!(!after[0].overloaded);
    }
}
