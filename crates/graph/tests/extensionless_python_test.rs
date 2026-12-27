use std::path::Path;
use std::process::Command;

use codesage_graph::drift::{DriftKind, check_drift};
use codesage_graph::overlay::{OverlayState, WorkingTreeOverlayCache};
use codesage_graph::{
    find_references, find_symbol, full_index, incremental_index, trace_call_path,
};
use codesage_parser::discover::DEFAULT_EXCLUDE_PATTERNS;
use codesage_protocol::{
    CallPathRequest, FindReferencesRequest, FindSymbolRequest, Handle, Language, ReferenceKind,
};
use codesage_storage::Database;

fn git(root: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .expect("git runs");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

fn init_hermetic_repo(root: &Path) {
    git(root, &["init", "-q"]);
    git(root, &["config", "user.email", "test@example.invalid"]);
    git(root, &["config", "user.name", "Test"]);
    git(root, &["config", "commit.gpgsign", "false"]);
    std::fs::create_dir_all(root.join(".git/disabled-hooks")).unwrap();
    git(root, &["config", "core.hooksPath", ".git/disabled-hooks"]);
}

fn commit(root: &Path, files: &[(&str, &[u8])], message: &str) -> String {
    for &(rel, body) in files {
        let abs = root.join(rel);
        std::fs::create_dir_all(abs.parent().unwrap()).unwrap();
        std::fs::write(abs, body).unwrap();
    }
    git(root, &["add", "-A", "--", ":(exclude).codesage"]);
    git(root, &["commit", "-q", "-m", message]);
    git(root, &["rev-parse", "HEAD"])
}

fn index_at_head(root: &Path) -> Database {
    std::fs::create_dir_all(root.join(".codesage")).unwrap();
    let db = Database::open(&root.join(".codesage/index.db")).unwrap();
    let excludes: Vec<String> = DEFAULT_EXCLUDE_PATTERNS
        .iter()
        .map(|s| s.to_string())
        .collect();
    full_index(root, &db, &excludes, false).unwrap();
    db.set_structural_index_state(&git(root, &["rev-parse", "HEAD"]))
        .unwrap();
    db
}

#[test]
fn extensionless_python_full_incremental_shebang_transitions_and_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    std::fs::create_dir_all(root.join("lib")).unwrap();
    std::fs::create_dir_all(root.join("bench")).unwrap();
    std::fs::write(root.join("lib/helpers.py"), "def helper():\n    return 1\n").unwrap();
    std::fs::write(
        root.join("bench/codesage-bench-runner"),
        "#!/usr/bin/env python3\nfrom lib.helpers import helper\n\ndef project_head_sha():\n    return helper()\n",
    )
    .unwrap();
    std::fs::write(root.join("bench/plain"), "just plain notes\n").unwrap();

    let db_path = root.join("index.sqlite");
    let db = Database::open(&db_path).unwrap();
    let stats = full_index(root, &db, &[], false).unwrap();
    assert_eq!(stats.files_failed, 0);
    assert_eq!(
        stats.files_indexed, 2,
        "lib/helpers.py + bench/codesage-bench-runner"
    );

    let found = find_symbol(
        &db,
        &FindSymbolRequest {
            name: "project_head_sha".into(),
            kind: None,
        },
    )
    .unwrap();
    assert_eq!(found.results.len(), 1, "{found:?}");
    assert_eq!(found.results[0].file_path, "bench/codesage-bench-runner");
    assert_eq!(found.results[0].line_start, 4);

    let files = db.all_files_with_id_and_language().unwrap();
    assert!(
        files.iter().any(|(_, p, lang)| {
            p == "bench/codesage-bench-runner" && *lang == Language::Python
        })
    );
    assert!(!files.iter().any(|(_, p, _)| p == "bench/plain"));

    // Calls inside an extensionless Python script resolve through Python bindings.
    let refs = find_references(
        &db,
        &FindReferencesRequest {
            symbol_name: "helper".into(),
            kind: Some(ReferenceKind::Call),
        },
    )
    .unwrap();
    assert_eq!(refs.results.len(), 1, "{refs:?}");
    assert_eq!(refs.results[0].from_file, "bench/codesage-bench-runner");
    assert_eq!(
        refs.results[0].from_symbol.as_deref(),
        Some("project_head_sha")
    );
    let expected_handle = Handle::symbol("lib/helpers.py", "helper", None).to_string();
    assert_eq!(
        refs.results[0].to.as_deref(),
        Some(expected_handle.as_str())
    );

    // Adding a Python shebang to a plain extensionless file admits it on incremental index.
    std::fs::write(
        root.join("bench/plain"),
        "#!/usr/bin/env python3.12\ndef newly_python():\n    return 2\n",
    )
    .unwrap();
    let inc_add = incremental_index(root, &db, &[], false).unwrap();
    assert_eq!(inc_add.files_indexed, 1);
    assert_eq!(inc_add.files_removed, 0);
    assert!(db.symbol_exists("newly_python").unwrap());

    // Replacing the shebang with another Python form updates the indexed file.
    std::fs::write(
        root.join("bench/codesage-bench-runner"),
        "#!/usr/bin/python\ndef project_head_sha_v2():\n    return 3\n",
    )
    .unwrap();
    let inc_replace = incremental_index(root, &db, &[], false).unwrap();
    assert_eq!(inc_replace.files_indexed, 1);
    assert!(db.symbol_exists("project_head_sha_v2").unwrap());
    assert!(!db.symbol_exists("project_head_sha").unwrap());

    // Removing the shebang on disk shadows the file as deleted in the working-tree overlay.
    std::fs::write(
        root.join("bench/codesage-bench-runner"),
        "#!/usr/bin/env bash\necho not python\n",
    )
    .unwrap();
    {
        let ro = Database::open_read_only(&db_path).unwrap();
        let mut cache = WorkingTreeOverlayCache::default();
        let report = cache.apply(root, &ro, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        let shadowed = find_symbol(
            &ro,
            &FindSymbolRequest {
                name: "project_head_sha_v2".into(),
                kind: None,
            },
        )
        .unwrap();
        assert!(
            shadowed.results.is_empty(),
            "shebang removal must shadow extensionless script as deleted: {shadowed:?}"
        );
    }

    // Incremental index drops the file once its Python shebang is removed.
    let inc_remove_shebang = incremental_index(root, &db, &[], false).unwrap();
    assert_eq!(inc_remove_shebang.files_removed, 1);
    assert!(!db.symbol_exists("project_head_sha_v2").unwrap());
    assert!(
        db.get_file_hash("bench/codesage-bench-runner")
            .unwrap()
            .is_none()
    );

    // Deleting a previously indexed extensionless script removes it cleanly.
    std::fs::remove_file(root.join("bench/plain")).unwrap();
    let inc_delete = incremental_index(root, &db, &[], false).unwrap();
    assert_eq!(inc_delete.files_removed, 1);
    assert!(!db.symbol_exists("newly_python").unwrap());
    assert!(db.get_file_hash("bench/plain").unwrap().is_none());
}

#[test]
fn drift_tracks_extensionless_python_adds_shebang_changes_and_deletions() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);
    commit(
        root,
        &[
            ("src/lib.rs", b"pub fn keep() {}\n"),
            ("bin/plain", b"plain text\n"),
            ("Makefile", b"all:\n\techo hi\n"),
            (".gitignore", b"ignored-runner\n"),
        ],
        "base",
    );
    let db = index_at_head(root);

    // Non-Python extensionless additions (shell, binary, gitignored, symlink) stay 0 behind.
    std::fs::create_dir_all(root.join("bin")).unwrap();
    std::fs::write(root.join("bin/shell"), b"#!/usr/bin/env bash\necho hi\n").unwrap();
    std::fs::write(root.join("bin/blob"), b"\x7fELF\x00\x01\x02\x03").unwrap();
    std::fs::write(
        root.join("ignored-runner"),
        b"#!/usr/bin/env python3\ndef ignored(): pass\n",
    )
    .unwrap();
    git(root, &["add", "-f", "ignored-runner"]);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("../src/lib.rs", root.join("bin/link")).unwrap();
    }
    git(root, &["add", "-A", "--", ":(exclude).codesage"]);
    git(
        root,
        &["commit", "-q", "-m", "add non-python extensionless files"],
    );

    let report = check_drift(root, &db);
    assert_eq!(report.kind, DriftKind::BehindHead);
    assert_eq!(report.indexed_files_behind, Some(0), "{report:?}");
    assert!(!report.recommends_reindex(), "{report:?}");

    // Adding a tracked extensionless Python script puts the index 1 file behind.
    commit(
        root,
        &[(
            "bin/runner",
            b"#!/usr/bin/env python3\ndef run():\n    return 1\n",
        )],
        "add extensionless python runner",
    );
    let report = check_drift(root, &db);
    assert_eq!(report.kind, DriftKind::BehindHead);
    assert_eq!(report.indexed_files_behind, Some(1), "{report:?}");
    assert_eq!(report.indexed_files_behind_sample, vec!["bin/runner"]);
    assert!(report.recommends_reindex());

    let db = index_at_head(root);
    assert_eq!(check_drift(root, &db).kind, DriftKind::Fresh);

    // Adding a Python shebang to a previously plain extensionless file counts as behind.
    commit(
        root,
        &[(
            "bin/plain",
            b"#!/usr/bin/env -S FOO=1\\_python3 -u # don't buffer\ndef wake():\n    return 2\n",
        )],
        "add python shebang to plain file",
    );
    let report = check_drift(root, &db);
    assert_eq!(report.indexed_files_behind, Some(1), "{report:?}");
    assert_eq!(report.indexed_files_behind_sample, vec!["bin/plain"]);
    assert!(report.recommends_reindex());

    let db = index_at_head(root);
    assert_eq!(check_drift(root, &db).kind, DriftKind::Fresh);

    // Removing the Python shebang from an indexed extensionless script counts as behind.
    commit(
        root,
        &[("bin/runner", b"no longer python\n")],
        "remove shebang",
    );
    let report = check_drift(root, &db);
    assert_eq!(report.indexed_files_behind, Some(1), "{report:?}");
    assert_eq!(report.indexed_files_behind_sample, vec!["bin/runner"]);
    assert!(report.recommends_reindex());

    let db = index_at_head(root);
    assert!(db.get_file_hash("bin/runner").unwrap().is_none());

    // Deleting a previously indexed extensionless script counts as behind.
    git(root, &["rm", "-q", "bin/plain"]);
    git(root, &["commit", "-q", "-m", "delete extensionless script"]);
    let report = check_drift(root, &db);
    assert_eq!(report.indexed_files_behind, Some(1), "{report:?}");
    assert_eq!(report.indexed_files_behind_sample, vec!["bin/plain"]);
    assert!(report.recommends_reindex());
}

#[test]
fn extensionless_python_constructor_edges_resolve_both_directions() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("bin")).unwrap();
    std::fs::write(
        root.join("bin/runner"),
        "#!/usr/bin/env python3\nclass Box:\n    def __init__(self):\n        self.x = 1\n\ndef main():\n    return Box()\n",
    )
    .unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();

    // Forward direction: calling Box() reaches Box.__init__.
    let init_handle = Handle::symbol("bin/runner", "Box.__init__", None).to_string();
    let main_handle = Handle::symbol("bin/runner", "main", None).to_string();
    let path = trace_call_path(
        &db,
        &CallPathRequest {
            from: main_handle,
            to: init_handle.clone(),
            max_depth: 2,
        },
    )
    .unwrap();
    assert!(
        path.found,
        "Box() in runner must reach Box.__init__: {path:?}"
    );

    // Reverse direction: querying Box.__init__ returns the Box() construction site.
    let refs = find_references(
        &db,
        &FindReferencesRequest {
            symbol_name: "Box.__init__".into(),
            kind: None,
        },
    )
    .unwrap();
    assert_eq!(refs.results.len(), 1, "{refs:?}");
    assert_eq!(refs.results[0].from_file, "bin/runner");
    assert_eq!(refs.results[0].from_symbol.as_deref(), Some("main"));
    assert_eq!(refs.results[0].to.as_deref(), Some(init_handle.as_str()));
}
