//! Stored form of Python binding targets.
//!
//! Every binding in a module copies the module's visible imports into
//! `import_sites`, so inline lists made up most of `python_bindings` while a
//! file has only a few distinct lists. A non-empty
//! list is stored once per file in `python_import_sites`, and `target` holds
//! its row id in place of the array. An inline array is still read as is:
//! empty lists stay inline, and so do the lists of structural overlay rows,
//! which cover only the edited files.

use std::borrow::Cow;
use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use codesage_protocol::python::PythonBindingTarget;

const IMPORT_SITES_KEY: &str = "\"import_sites\":";

/// Interns one file's import-site lists while its bindings are written.
pub(super) struct ImportSiteInterner<F> {
    ids: HashMap<String, i64>,
    insert: F,
}

impl<F: FnMut(&str) -> Result<i64>> ImportSiteInterner<F> {
    /// `insert` stores one list's JSON and returns its new row id.
    pub(super) fn new(insert: F) -> Self {
        Self {
            ids: HashMap::new(),
            insert,
        }
    }

    /// `target` as stored in `python_bindings.target`.
    pub(super) fn encode(&mut self, target: &PythonBindingTarget) -> Result<String> {
        let json = serde_json::to_string(target)?;
        rewrite_import_sites(&json, |value| {
            if value == "[]" {
                return Ok(None);
            }
            let id = match self.ids.get(value) {
                Some(id) => *id,
                None => {
                    let id = (self.insert)(value)?;
                    self.ids.insert(value.to_string(), id);
                    id
                }
            };
            Ok(Some(id.to_string()))
        })
        .map(Cow::into_owned)
    }
}

#[cfg(test)]
thread_local! {
    static BETWEEN_READS: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
}

/// Test seam: runs after `python_binding` reads a row and before it reads
/// the lists the row names.
#[cfg(test)]
pub(super) fn between_reads() {
    BETWEEN_READS.with(|hook| {
        if let Some(hook) = hook.borrow_mut().as_mut() {
            hook();
        }
    });
}

/// Decode a stored `target`, reading each referenced list with `sites`.
pub(super) fn decode(
    json: &str,
    mut sites: impl FnMut(i64) -> Result<Option<String>>,
) -> Result<PythonBindingTarget> {
    let json = rewrite_import_sites(json, |value| {
        if value.starts_with('[') {
            return Ok(None);
        }
        let id: i64 = value
            .parse()
            .with_context(|| format!("invalid import_sites value {value:?}"))?;
        Ok(Some(sites(id)?.with_context(|| {
            format!("python_import_sites has no row {id}")
        })?))
    })?;
    Ok(serde_json::from_str(&json)?)
}

/// Replace the value of every `"import_sites"` key in compact JSON with what
/// `replace` returns for its text; `None` keeps it. Inside a string literal
/// every `"` is escaped, so the key text, closing quote and colon included,
/// occurs only as an object key, and only struct fields are object keys here.
fn rewrite_import_sites<'a>(
    json: &'a str,
    mut replace: impl FnMut(&str) -> Result<Option<String>>,
) -> Result<Cow<'a, str>> {
    let mut out = String::new();
    let mut copied = 0;
    let mut from = 0;
    while let Some(at) = json[from..].find(IMPORT_SITES_KEY) {
        let start = from + at + IMPORT_SITES_KEY.len();
        let end = value_end(json.as_bytes(), start)?;
        if let Some(replacement) = replace(&json[start..end])? {
            out.push_str(&json[copied..start]);
            out.push_str(&replacement);
            copied = end;
        }
        from = end;
    }
    if copied == 0 {
        return Ok(Cow::Borrowed(json));
    }
    out.push_str(&json[copied..]);
    Ok(Cow::Owned(out))
}

/// Index just past the string literal that opens at `start`.
fn string_end(bytes: &[u8], start: usize) -> Result<usize> {
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => return Ok(i + 1),
            _ => i += 1,
        }
    }
    bail!("unterminated string in python binding target")
}

/// Index just past the array or integer that starts at `start`.
fn value_end(bytes: &[u8], start: usize) -> Result<usize> {
    if bytes.get(start) != Some(&b'[') {
        let digits = bytes[start..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        if digits == 0 {
            bail!("import_sites is neither an array nor a row id");
        }
        return Ok(start + digits);
    }
    let mut depth = 0usize;
    let mut i = start;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i = string_end(bytes, i)?;
                continue;
            }
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    bail!("unterminated import_sites array in python binding target")
}

#[cfg(test)]
mod tests {
    use codesage_protocol::python::{
        PythonBindingCapture, PythonBindingTarget, PythonBindings, PythonClassBinding,
        PythonImportSite, PythonReferenceBinding,
    };
    use codesage_protocol::{FileInfo, Language, Reference, ReferenceKind};
    use rusqlite::params;

    use crate::db::Database;

    fn site(file: &str, to_name: &str, line: u32) -> PythonImportSite {
        PythonImportSite {
            file: file.into(),
            to_name: to_name.into(),
            line,
            col: 0,
        }
    }

    fn file(path: &str) -> FileInfo {
        FileInfo {
            path: path.into(),
            language: Language::Python,
            content_hash: "hash".into(),
            is_test: false,
        }
    }

    fn reference(path: &str, line: u32) -> Reference {
        Reference {
            macro_mask: 0,
            from_file: path.into(),
            from_symbol: None,
            to_name: "patch".into(),
            kind: ReferenceKind::Call,
            line,
            col: 0,
            lazy: false,
            type_checking: false,
            is_test: false,
            to: None,
            from_line: None,
        }
    }

    fn binding(line: u32, target: &PythonBindingTarget) -> PythonReferenceBinding {
        PythonReferenceBinding {
            to_name: "patch".into(),
            kind: ReferenceKind::Call,
            line,
            col: 0,
            target: target.clone(),
        }
    }

    fn list_rows(db: &Database, path: &str) -> i64 {
        db.conn
            .query_row(
                "SELECT COUNT(*) FROM python_import_sites s JOIN files f ON f.id = s.file_id
                 WHERE f.path = ?1",
                [path],
                |row| row.get(0),
            )
            .unwrap()
    }

    /// Every nesting that carries `import_sites`, an empty list, and names
    /// and paths holding the key text, quotes and brackets.
    fn target(path: &str) -> PythonBindingTarget {
        let module = vec![site(path, "os", 1), site(path, "sys", 2)];
        let odd = vec![
            site(path, "\"import_sites\":[1]", 3),
            site("we]ird\".py", "x", 4),
        ];
        PythonBindingTarget {
            module: Some("pkg".into()),
            name: "\"import_sites\":7".into(),
            import_sites: module.clone(),
            captures: vec![
                PythonBindingCapture {
                    attributes: 1,
                    import_sites: module.clone(),
                },
                PythonBindingCapture {
                    attributes: 2,
                    import_sites: Vec::new(),
                },
            ],
            fallback: Some(Box::new(PythonBindingTarget {
                name: "fallback".into(),
                import_sites: odd.clone(),
                ..Default::default()
            })),
            namespace: Some(vec![(
                "import_sites".into(),
                PythonBindingTarget {
                    name: "member".into(),
                    import_sites: module,
                    ..Default::default()
                },
            )]),
            ..Default::default()
        }
    }

    #[test]
    fn each_distinct_list_is_stored_once_per_file_and_targets_round_trip() {
        let db = Database::open_in_memory().unwrap();
        let mut ids = Vec::new();
        for path in ["a.py", "b.py"] {
            let id = db.upsert_file(&file(path)).unwrap();
            let target = target(path);
            db.insert_python_bindings(
                id,
                &PythonBindings {
                    references: vec![binding(1, &target), binding(2, &target)],
                    exports: vec![("patch".into(), target.clone())],
                    classes: Vec::new(),
                },
            )
            .unwrap();
            ids.push(id);
        }
        for path in ["a.py", "b.py"] {
            let expected = target(path);
            for line in [1, 2] {
                assert_eq!(
                    db.python_reference_binding(&reference(path, line)).unwrap(),
                    Some(expected.clone())
                );
            }
            assert_eq!(
                db.python_export_binding(path, "patch").unwrap(),
                Some(expected)
            );
            // The module list and the odd list; the empty list stays inline.
            assert_eq!(list_rows(&db, path), 2, "{path}");
        }
        let stored: Vec<String> = db
            .conn
            .prepare("SELECT target FROM python_bindings ORDER BY file_id, line")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(stored.len(), 6);
        let lists: Vec<String> = db
            .conn
            .prepare("SELECT sites FROM python_import_sites")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        for json in &lists {
            let sites: Vec<PythonImportSite> = serde_json::from_str(json).unwrap();
            assert!(!sites.is_empty(), "{json}");
        }
        for json in &stored {
            assert!(!json.contains("\"import_sites\":[["), "{json}");
            assert!(json.contains("\"import_sites\":[]"), "{json}");
        }
    }

    #[test]
    fn receiver_and_class_member_rows_are_read_back_for_their_language() {
        let db = Database::open_in_memory().unwrap();
        let receiver = PythonBindingTarget::receiver([
            (Some("crate::a".to_string()), "Open()[0].patch".to_string()),
            (None, "Box.patch".to_string()),
        ])
        .unwrap();
        let member = PythonBindingTarget {
            name: "Trait".into(),
            ..Default::default()
        };
        for (path, language) in [("a.rs", Language::Rust), ("a.go", Language::Go)] {
            let id = db
                .upsert_file(&FileInfo {
                    language,
                    ..file(path)
                })
                .unwrap();
            db.insert_python_bindings(
                id,
                &PythonBindings {
                    references: vec![binding(4, &receiver)],
                    exports: Vec::new(),
                    classes: vec![PythonClassBinding {
                        qualified_class: "Box".into(),
                        definition_line: 7,
                        name: "Trait".into(),
                        target: member.clone(),
                    }],
                },
            )
            .unwrap();
        }
        assert_eq!(
            db.python_reference_binding(&reference("a.rs", 4)).unwrap(),
            Some(receiver)
        );
        assert_eq!(
            db.python_reference_binding(&reference("a.rs", 5)).unwrap(),
            None
        );
        assert_eq!(
            db.class_member_bindings(Language::Rust).unwrap(),
            [("a.rs".to_string(), "Box.Trait".to_string(), 7, member)]
        );
        assert!(
            db.class_member_bindings(Language::Python)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn reindex_and_removal_drop_the_file_lists() {
        let db = Database::open_in_memory().unwrap();
        let id = db.upsert_file(&file("a.py")).unwrap();
        let target = target("a.py");
        let bindings = PythonBindings {
            references: vec![binding(1, &target)],
            ..Default::default()
        };
        db.insert_python_bindings(id, &bindings).unwrap();
        assert_eq!(list_rows(&db, "a.py"), 2);
        let id = db.upsert_file(&file("a.py")).unwrap();
        assert_eq!(list_rows(&db, "a.py"), 0);
        db.insert_python_bindings(id, &bindings).unwrap();
        db.remove_file("a.py").unwrap();
        let left: i64 = db
            .conn
            .query_row("SELECT COUNT(*) FROM python_import_sites", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(left, 0);
    }

    #[test]
    fn inline_lists_still_decode_and_a_missing_row_is_an_error() {
        let db = Database::open_in_memory().unwrap();
        let id = db.upsert_file(&file("a.py")).unwrap();
        let target = target("a.py");
        let insert = |line: u32, json: &str| {
            db.conn
                .execute(
                    "INSERT INTO python_bindings (file_id, kind, to_name, line, col, target)
                     VALUES (?1, 'call', 'patch', ?2, 0, ?3)",
                    params![id, line, json],
                )
                .unwrap();
        };
        insert(1, &serde_json::to_string(&target).unwrap());
        insert(
            2,
            r#"{"module":null,"name":"x","definition_line":null,"import_sites":99}"#,
        );
        assert_eq!(
            db.python_reference_binding(&reference("a.py", 1)).unwrap(),
            Some(target)
        );
        let error = db
            .python_reference_binding(&reference("a.py", 2))
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("python_import_sites has no row 99"),
            "{error:#}"
        );
    }

    fn list_ids(db: &Database) -> Vec<i64> {
        db.conn
            .prepare("SELECT id FROM python_import_sites ORDER BY id")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    }

    fn one_list(path: &str, to_name: &str) -> PythonBindings {
        PythonBindings {
            references: vec![binding(
                1,
                &PythonBindingTarget {
                    name: "x".into(),
                    import_sites: vec![site(path, to_name, 1)],
                    ..Default::default()
                },
            )],
            ..Default::default()
        }
    }

    /// A reindex never hands a deleted list's id to a new list, so a stale id
    /// fails as a missing row.
    #[test]
    fn reindexed_lists_get_new_ids() {
        let db = Database::open_in_memory().unwrap();
        let id = db.upsert_file(&file("a.py")).unwrap();
        db.insert_python_bindings(id, &one_list("a.py", "os"))
            .unwrap();
        let old = list_ids(&db);
        let id = db.upsert_file(&file("a.py")).unwrap();
        db.insert_python_bindings(id, &one_list("a.py", "sys"))
            .unwrap();
        let new = list_ids(&db);
        assert_eq!((old.len(), new.len()), (1, 1));
        assert!(new[0] > old[0], "{old:?} -> {new:?}");
    }

    /// A reindex committed on another connection between the row read and the
    /// list read leaves the reader on the lists of the row it read.
    #[test]
    fn a_reindex_between_the_two_reads_does_not_change_the_result() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let writer = Database::open(&path).unwrap();
        let id = writer.upsert_file(&file("a.py")).unwrap();
        writer
            .insert_python_bindings(id, &one_list("a.py", "os"))
            .unwrap();
        let reader = Database::open_existing(&path).unwrap();
        super::BETWEEN_READS.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                let id = writer.upsert_file(&file("a.py")).unwrap();
                writer
                    .insert_python_bindings(id, &one_list("a.py", "sys"))
                    .unwrap();
            }))
        });
        let read = reader.python_reference_binding(&reference("a.py", 1));
        super::BETWEEN_READS.with(|hook| hook.borrow_mut().take());
        let sites = read.unwrap().unwrap().import_sites;
        assert_eq!(sites, vec![site("a.py", "os", 1)]);
        // The reindex did commit.
        let sites = reader
            .python_reference_binding(&reference("a.py", 1))
            .unwrap()
            .unwrap()
            .import_sites;
        assert_eq!(sites, vec![site("a.py", "sys", 1)]);
    }

    /// The per-file delete every reindex runs, and the cascade from `files`,
    /// find a file's lists through `idx_python_import_sites_file`.
    #[test]
    fn the_per_file_delete_uses_the_file_index() {
        let db = Database::open_in_memory().unwrap();
        let plan: Vec<String> = db
            .conn
            .prepare("EXPLAIN QUERY PLAN DELETE FROM python_import_sites WHERE file_id = ?1")
            .unwrap()
            .query_map([1], |row| row.get(3))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert!(
            plan.iter()
                .any(|step| step.contains("USING COVERING INDEX idx_python_import_sites_file")),
            "{plan:?}"
        );
    }
}
