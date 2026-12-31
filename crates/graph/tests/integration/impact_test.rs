use codesage_graph::{TargetError, full_index, impact_analysis};
use codesage_protocol::{
    DEFAULT_EMBEDDING_DIM, ExportRequest, FileCategory, ImpactRequest, ImpactTarget,
};
use codesage_storage::Database;

fn insert_chunk(db: &Database, file_path: &str, language: &str, content: &str, end_line: u32) {
    let embedding = vec![0.0; DEFAULT_EMBEDDING_DIM];
    db.insert_chunks(
        file_path,
        language,
        &[(content, 1, end_line, embedding.as_slice())],
    )
    .unwrap();
}

fn setup_project() -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    std::fs::write(
        root.join("Repository.php"),
        b"<?php\nnamespace App;\nclass Repository {\n  public function find($id) { return null; }\n}\n",
    ).unwrap();

    std::fs::write(
        root.join("Controller.php"),
        b"<?php\nnamespace App;\nuse App\\Repository;\nclass Controller {\n  public function show(Repository $repo, $id) { return $repo->find($id); }\n}\n",
    ).unwrap();

    std::fs::write(
        root.join("Service.php"),
        b"<?php\nnamespace App;\nuse App\\Repository;\nclass Service {\n  public function run(Repository $repo) { return $repo->find(1); }\n}\n",
    ).unwrap();

    std::fs::write(
        root.join("RepositoryTest.php"),
        b"<?php\nnamespace Tests;\nuse App\\Repository;\nclass RepositoryTest {\n  public function testFind() { $r = new Repository(); $r->find(1); }\n}\n",
    ).unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();
    insert_chunk(
        &db,
        "Repository.php",
        "php",
        "<?php\nnamespace App;\nclass Repository {\n  public function find($id) { return null; }\n}\n",
        4,
    );
    insert_chunk(
        &db,
        "Controller.php",
        "php",
        "<?php\nnamespace App;\nuse App\\Repository;\nclass Controller {\n  public function show(Repository $repo, $id) { return $repo->find($id); }\n}\n",
        4,
    );
    insert_chunk(
        &db,
        "Service.php",
        "php",
        "<?php\nnamespace App;\nuse App\\Repository;\nclass Service {\n  public function run(Repository $repo) { return $repo->find(1); }\n}\n",
        4,
    );
    (dir, db)
}

fn setup_ambiguous_python_project() -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    std::fs::create_dir(root.join("app")).unwrap();
    std::fs::write(
        root.join("app/models.py"),
        b"class Repository:\n    def find(self, id):\n        return id\n\nclass Cache:\n    def find(self, key):\n        return key\n",
    )
    .unwrap();
    std::fs::write(
        root.join("app/repo_controller.py"),
        b"from app.models import Repository\n\ndef handle_repo():\n    repo = Repository()\n    return repo.find(1)\n",
    )
    .unwrap();
    std::fs::write(
        root.join("app/cache_controller.py"),
        b"from app.models import Cache\n\ndef handle_cache():\n    cache = Cache()\n    return cache.find(\"x\")\n",
    )
    .unwrap();
    std::fs::write(
        root.join("app/untyped_controller.py"),
        b"from app.models import Repository\n\ndef handle_any(store):\n    return store.find(1)\n",
    )
    .unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();
    insert_chunk(
        &db,
        "app/models.py",
        "python",
        "class Repository:\n    def find(self, id):\n        return id\n\nclass Cache:\n    def find(self, key):\n        return key\n",
        7,
    );
    insert_chunk(
        &db,
        "app/repo_controller.py",
        "python",
        "from app.models import Repository\n\ndef handle_repo():\n    repo = Repository()\n    return repo.find(1)\n",
        5,
    );
    insert_chunk(
        &db,
        "app/cache_controller.py",
        "python",
        "from app.models import Cache\n\ndef handle_cache():\n    cache = Cache()\n    return cache.find(\"x\")\n",
        5,
    );
    (dir, db)
}

fn setup_qualified_rust_project() -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    std::fs::write(
        root.join("db.rs"),
        b"pub struct Database;\nimpl Database {\n    pub fn open() -> Self { Database }\n}\n",
    )
    .unwrap();
    std::fs::write(
        root.join("conn.rs"),
        b"pub struct Connection;\nimpl Connection {\n    pub fn open() -> Self { Connection }\n}\n",
    )
    .unwrap();
    std::fs::write(
        root.join("db_user.rs"),
        b"use crate::db::Database;\npub fn make_db() { let _ = Database::open(); }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("conn_user.rs"),
        b"use crate::conn::Connection;\npub fn make_conn() { let _ = Connection::open(); }\n",
    )
    .unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();
    insert_chunk(
        &db,
        "db.rs",
        "rust",
        "pub struct Database;\nimpl Database {\n    pub fn open() -> Self { Database }\n}\n",
        4,
    );
    insert_chunk(
        &db,
        "conn.rs",
        "rust",
        "pub struct Connection;\nimpl Connection {\n    pub fn open() -> Self { Connection }\n}\n",
        4,
    );
    insert_chunk(
        &db,
        "db_user.rs",
        "rust",
        "use crate::db::Database;\npub fn make_db() { let _ = Database::open(); }\n",
        2,
    );
    insert_chunk(
        &db,
        "conn_user.rs",
        "rust",
        "use crate::conn::Connection;\npub fn make_conn() { let _ = Connection::open(); }\n",
        2,
    );
    (dir, db)
}

fn setup_callee_rust_project() -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    std::fs::write(root.join("helpers.rs"), b"pub fn helper() {}\n").unwrap();
    std::fs::write(
        root.join("service.rs"),
        b"use crate::helpers::helper;\npub fn run() { helper(); }\n",
    )
    .unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();
    insert_chunk(&db, "helpers.rs", "rust", "pub fn helper() {}\n", 1);
    insert_chunk(
        &db,
        "service.rs",
        "rust",
        "use crate::helpers::helper;\npub fn run() { helper(); }\n",
        2,
    );
    (dir, db)
}

#[test]
fn impact_by_symbol_finds_direct_callers() {
    let (_dir, db) = setup_project();

    let req = ImpactRequest {
        target: ImpactTarget::Symbol {
            name: "Repository".to_string(),
        },
        depth: 1,
        source_only: false,
    };

    let entries = impact_analysis(&db, &req).unwrap();
    assert!(
        entries.len() >= 2,
        "expected at least 2 affected files, got {}",
        entries.len()
    );

    let paths: Vec<String> = entries.iter().map(|e| e.file_path.clone()).collect();
    assert!(paths.iter().any(|p| p.ends_with("Controller.php")));
    assert!(paths.iter().any(|p| p.ends_with("Service.php")));

    for e in &entries {
        assert_eq!(e.distance, 1, "{} should be distance 1", e.file_path);
        assert!(!e.reasons.is_empty());
    }
}

#[test]
fn impact_by_qualified_symbol_does_not_include_same_tail_references() {
    let (_dir, db) = setup_qualified_rust_project();

    let req = ImpactRequest {
        target: ImpactTarget::Symbol {
            name: "Database::open".to_string(),
        },
        depth: 1,
        source_only: false,
    };

    let entries = impact_analysis(&db, &req).unwrap();
    let paths: Vec<String> = entries.iter().map(|e| e.file_path.clone()).collect();

    assert!(
        paths.iter().any(|p| p.ends_with("db_user.rs")),
        "Database::open caller should be reported, got {paths:?}"
    );
    assert!(
        !paths.iter().any(|p| p.ends_with("conn_user.rs")),
        "Connection::open caller must not be reported for Database::open: {entries:?}"
    );
}

#[test]
fn impact_by_qualified_python_method_does_not_fallback_to_same_tail_calls() {
    let (_dir, db) = setup_ambiguous_python_project();

    let req = ImpactRequest {
        target: ImpactTarget::Symbol {
            name: "Repository.find".to_string(),
        },
        depth: 1,
        source_only: false,
    };

    let entries = impact_analysis(&db, &req).unwrap();
    let paths: Vec<&str> = entries.iter().map(|e| e.file_path.as_str()).collect();

    assert_eq!(
        paths,
        ["app/repo_controller.py"],
        "only the caller whose receiver is a Repository counts: {entries:?}"
    );
}

#[test]
fn impact_source_only_filters_tests() {
    let (_dir, db) = setup_project();

    let req_all = ImpactRequest {
        target: ImpactTarget::Symbol {
            name: "Repository".to_string(),
        },
        depth: 1,
        source_only: false,
    };
    let all = impact_analysis(&db, &req_all).unwrap();
    let has_test = all.iter().any(|e| e.category == FileCategory::Test);
    assert!(has_test, "unfiltered run should include RepositoryTest.php");

    let req_src = ImpactRequest {
        target: ImpactTarget::Symbol {
            name: "Repository".to_string(),
        },
        depth: 1,
        source_only: true,
    };
    let src = impact_analysis(&db, &req_src).unwrap();
    let src_paths: Vec<String> = src.iter().map(|e| e.file_path.clone()).collect();
    assert!(src.iter().all(|e| e.category == FileCategory::Source));
    assert!(
        src_paths.iter().any(|p| p.ends_with("Controller.php")),
        "source_only should retain Controller.php caller, got {src_paths:?}"
    );
    assert!(
        src_paths.iter().any(|p| p.ends_with("Service.php")),
        "source_only should retain Service.php caller, got {src_paths:?}"
    );
    assert!(
        !src_paths.iter().any(|p| p.ends_with("RepositoryTest.php")),
        "source_only must exclude RepositoryTest.php, got {src_paths:?}"
    );
    assert!(src.len() < all.len());
}

#[test]
fn impact_by_file_excludes_origin() {
    let (_dir, db) = setup_project();

    let req = ImpactRequest {
        target: ImpactTarget::File {
            path: "Repository.php".to_string(),
        },
        depth: 1,
        source_only: false,
    };

    let entries = impact_analysis(&db, &req).unwrap();
    assert!(!entries.is_empty());
    for e in &entries {
        assert!(!e.file_path.ends_with("Repository.php"));
    }
}

#[test]
fn impact_unknown_symbol_is_not_found_rather_than_empty() {
    let (_dir, db) = setup_project();

    let req = ImpactRequest {
        target: ImpactTarget::Symbol {
            name: "NonExistentSymbol".to_string(),
        },
        depth: 2,
        source_only: false,
    };

    let err = impact_analysis(&db, &req).unwrap_err();
    let target = err
        .downcast_ref::<TargetError>()
        .unwrap_or_else(|| panic!("typed target error, got: {err:#}"));
    assert!(
        matches!(target, TargetError::NotFound { .. }),
        "a name nothing carries must not read as zero impact: {target}"
    );
}

/// A `dir:`, `chunk:`, or `feat_` handle parses, but the walk has no seed
/// for it: that is a parameter error naming what the tool takes, not a miss
/// the agent should retry against a fuller index.
#[test]
fn impact_refuses_handle_kinds_it_cannot_seed_from_as_a_parameter_error() {
    let (_dir, db) = setup_project();

    for input in ["dir:src", "chunk:src/a.rs:1-5", "feat_0123456789abcdef"] {
        let req = ImpactRequest {
            target: ImpactTarget::from_hint(input.to_string(), None),
            depth: 2,
            source_only: false,
        };
        let err = impact_analysis(&db, &req).unwrap_err();
        let target = err
            .downcast_ref::<TargetError>()
            .unwrap_or_else(|| panic!("{input}: typed target error, got: {err:#}"));
        let TargetError::Unsupported { accepted, .. } = target else {
            panic!("{input}: expected an unsupported-kind refusal, got {target}");
        };
        assert_eq!(target.code(), "E_PARAM", "{input}");
        assert!(target.handles().is_empty(), "{input}: no blind retry");
        assert_eq!(target.input(), input);
        assert!(accepted.contains("`sym:`"), "{input}: {accepted}");
        assert!(accepted.contains("`file:`"), "{input}: {accepted}");
        let text = target.to_string();
        assert!(text.contains(input), "{text}");
    }
}

#[test]
fn export_context_for_symbol_returns_definition() {
    let (_dir, db) = setup_project();

    let req = ExportRequest {
        query: None,
        symbol: Some("Repository".to_string()),
        limit: 5,
        include_callers: false,
        include_callees: false,
    };

    let bundle = codesage_graph::export_context_for_symbol(&db, "Repository", &req).unwrap();

    assert!(bundle.target_description.contains("Repository"));
    assert!(
        !bundle.symbol_definitions.is_empty(),
        "should have found Repository definition"
    );
    assert_eq!(bundle.symbol_definitions[0].name, "Repository");
    assert!(bundle.related.is_empty(), "callers not requested");
}

#[test]
fn export_context_for_symbol_with_callers() {
    let (_dir, db) = setup_project();

    let req = ExportRequest {
        query: None,
        symbol: Some("Repository".to_string()),
        limit: 10,
        include_callers: true,
        include_callees: false,
    };

    let bundle = codesage_graph::export_context_for_symbol(&db, "Repository", &req).unwrap();
    let related_paths: Vec<String> = bundle.related.iter().map(|r| r.file_path.clone()).collect();

    assert!(
        !bundle.symbol_definitions.is_empty(),
        "should have found the definition"
    );
    assert!(
        related_paths.iter().any(|p| p.ends_with("Controller.php")),
        "include_callers should surface Controller.php, got {related_paths:?}"
    );
    assert!(
        related_paths.iter().any(|p| p.ends_with("Service.php")),
        "include_callers should surface Service.php, got {related_paths:?}"
    );
}

#[test]
fn export_context_for_qualified_symbol_uses_exact_callers() {
    let (_dir, db) = setup_qualified_rust_project();

    let req = ExportRequest {
        query: None,
        symbol: Some("Database::open".to_string()),
        limit: 10,
        include_callers: true,
        include_callees: false,
    };

    let bundle = codesage_graph::export_context_for_symbol(&db, "Database::open", &req).unwrap();
    let related_paths: Vec<String> = bundle.related.iter().map(|r| r.file_path.clone()).collect();

    assert!(
        related_paths.iter().any(|p| p.ends_with("db_user.rs")),
        "Database::open caller should be included, got {related_paths:?}"
    );
    assert!(
        !related_paths.iter().any(|p| p.ends_with("conn_user.rs")),
        "Connection::open caller must not be included for Database::open: {related_paths:?}"
    );
}

#[test]
fn impact_by_ambiguous_bare_name_requires_disambiguation() {
    let (_dir, db) = setup_qualified_rust_project();

    let req = ImpactRequest {
        target: ImpactTarget::Symbol {
            name: "open".to_string(),
        },
        depth: 1,
        source_only: false,
    };

    let err = impact_analysis(&db, &req).unwrap_err();
    let target = err
        .downcast_ref::<TargetError>()
        .unwrap_or_else(|| panic!("typed target error, got: {err:#}"));
    let TargetError::Ambiguous {
        candidates_total, ..
    } = target
    else {
        panic!("expected an ambiguous target, got {target}");
    };
    assert_eq!(*candidates_total, 2);
    let handles = target.handles();
    assert_eq!(
        handles,
        ["sym:conn.rs#Connection::open", "sym:db.rs#Database::open"],
        "each definition must be addressable"
    );

    // The offered handle answers the question the bare name could not.
    let scoped = impact_analysis(
        &db,
        &ImpactRequest {
            target: ImpactTarget::Symbol {
                name: handles[1].clone(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .unwrap();
    let paths: Vec<&str> = scoped.iter().map(|e| e.file_path.as_str()).collect();
    assert_eq!(paths, ["db_user.rs"], "handle scopes to one definition");
}

#[test]
fn impact_by_bare_name_refuses_when_definitions_share_a_qualified_name() {
    // The declaration and implementation share a bare qualified name.
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    std::fs::write(
        root.join("index.d.ts"),
        b"export class Headers {\n  get(): void;\n}\n",
    )
    .unwrap();
    std::fs::write(
        root.join("headers.js"),
        b"class Headers {\n  get() { return 1; }\n}\nmodule.exports = Headers;\n",
    )
    .unwrap();
    std::fs::write(
        root.join("client.js"),
        b"import Headers from './headers.js';\nexport function send() { return new Headers(); }\n",
    )
    .unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();

    // Keep two definitions so parser changes cannot bypass ambiguity handling.
    let defs = db.find_symbols("Headers", None).unwrap();
    assert_eq!(defs.len(), 2, "expected a .d.ts and a .js definition");
    let distinct: std::collections::HashSet<&str> =
        defs.iter().map(|s| s.qualified_name.as_str()).collect();
    assert_eq!(distinct.len(), 1, "both should qualify to the bare name");

    let req = ImpactRequest {
        target: ImpactTarget::Symbol {
            name: "Headers".to_string(),
        },
        depth: 1,
        source_only: false,
    };

    // A shared qualified name must not fall through to the union. Handles
    // address each definition, so the input is one ambiguity.
    let err = impact_analysis(&db, &req).unwrap_err();
    let target = err
        .downcast_ref::<TargetError>()
        .unwrap_or_else(|| panic!("typed target error, got: {err:#}"));
    let handles = target.handles();
    assert_eq!(
        handles.len(),
        2,
        "one handle per definition, not one per qualified name: {handles:?}"
    );
    assert!(
        handles.iter().any(|h| h.ends_with("index.d.ts#Headers"))
            && handles.iter().any(|h| h.ends_with("headers.js#Headers")),
        "{handles:?}"
    );

    let report = impact_analysis(
        &db,
        &ImpactRequest {
            target: ImpactTarget::Symbol {
                name: handles
                    .iter()
                    .find(|h| h.ends_with("headers.js#Headers"))
                    .unwrap()
                    .clone(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .expect("a handle names one definition");
    let paths: Vec<&str> = report.iter().map(|e| e.file_path.as_str()).collect();
    assert!(
        paths.iter().any(|p| p.ends_with("client.js")),
        "consumer of the shared-name symbol should be reported, got {paths:?}"
    );

    // One seed now resolves the reference row, so a reason cannot repeat.
    // Reason count feeds result ranking.
    let consumer = report
        .iter()
        .find(|e| e.file_path.ends_with("client.js"))
        .unwrap();
    let mut keys: Vec<(String, u32)> = consumer
        .reasons
        .iter()
        .map(|r| (r.via_symbol.clone(), r.line))
        .collect();
    let before = keys.len();
    keys.sort();
    keys.dedup();
    assert_eq!(
        keys.len(),
        before,
        "duplicate impact reasons for {}: {:?}",
        consumer.file_path,
        consumer.reasons
    );
}

fn setup_ambiguous_helper_rust_project() -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    std::fs::write(root.join("helpers_a.rs"), b"pub fn helper() -> i32 { 1 }\n").unwrap();
    std::fs::write(root.join("helpers_b.rs"), b"pub fn helper() -> i32 { 2 }\n").unwrap();
    std::fs::write(
        root.join("service.rs"),
        b"use crate::helpers_a::helper;\npub fn run() { let _ = helper(); }\n",
    )
    .unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();
    insert_chunk(
        &db,
        "helpers_a.rs",
        "rust",
        "pub fn helper() -> i32 { 1 }\n",
        1,
    );
    insert_chunk(
        &db,
        "helpers_b.rs",
        "rust",
        "pub fn helper() -> i32 { 2 }\n",
        1,
    );
    insert_chunk(
        &db,
        "service.rs",
        "rust",
        "use crate::helpers_a::helper;\npub fn run() { let _ = helper(); }\n",
        3,
    );
    (dir, db)
}

#[test]
fn export_context_callees_resolve_imported_helper_not_homonym() {
    let (_dir, db) = setup_ambiguous_helper_rust_project();

    let req = ExportRequest {
        query: None,
        symbol: Some("run".to_string()),
        limit: 10,
        include_callers: false,
        include_callees: true,
    };

    let bundle = codesage_graph::export_context_for_symbol(&db, "run", &req).unwrap();
    let related_paths: Vec<String> = bundle.related.iter().map(|r| r.file_path.clone()).collect();

    assert!(
        related_paths.iter().any(|p| p.ends_with("helpers_a.rs")),
        "imported helper should be included, got {related_paths:?}"
    );
    assert!(
        !related_paths.iter().any(|p| p.ends_with("helpers_b.rs")),
        "unimported homonym helper must not appear: {related_paths:?}"
    );
}

#[test]
fn reverse_impact_attributes_caller_to_imported_helper_only() {
    // Reverse resolution must attribute `helper` to its imported definition only.
    let (_dir, db) = setup_ambiguous_helper_rust_project();

    let reverse_files = |path: &str| -> Vec<String> {
        impact_analysis(
            &db,
            &ImpactRequest {
                target: ImpactTarget::File {
                    path: path.to_string(),
                },
                depth: 2,
                source_only: false,
            },
        )
        .unwrap()
        .iter()
        .map(|e| e.file_path.clone())
        .collect()
    };

    let files_a = reverse_files("helpers_a.rs");
    assert!(
        files_a.iter().any(|p| p.ends_with("service.rs")),
        "caller importing helpers_a must appear in its reverse impact: {files_a:?}"
    );

    let files_b = reverse_files("helpers_b.rs");
    assert!(
        !files_b.iter().any(|p| p.ends_with("service.rs")),
        "caller importing helpers_a must NOT inflate helpers_b's reverse impact: {files_b:?}"
    );
}

#[test]
fn export_context_for_symbol_includes_callees() {
    let (_dir, db) = setup_callee_rust_project();

    let req = ExportRequest {
        query: None,
        symbol: Some("run".to_string()),
        limit: 10,
        include_callers: false,
        include_callees: true,
    };

    let bundle = codesage_graph::export_context_for_symbol(&db, "run", &req).unwrap();
    let related_paths: Vec<String> = bundle.related.iter().map(|r| r.file_path.clone()).collect();

    assert!(
        related_paths.iter().any(|p| p.ends_with("helpers.rs")),
        "helper callee should be included, got {related_paths:?}"
    );
}

#[test]
fn export_context_for_symbol_respects_limit_for_definitions_and_primary() {
    let (_dir, db) = setup_qualified_rust_project();

    let req = ExportRequest {
        query: None,
        symbol: Some("Database::open".to_string()),
        limit: 1,
        include_callers: false,
        include_callees: false,
    };

    let bundle = codesage_graph::export_context_for_symbol(&db, "Database::open", &req).unwrap();

    assert_eq!(bundle.symbol_definitions.len(), 1);
    assert_eq!(bundle.primary.len(), 1);
}

#[test]
fn export_context_for_an_ambiguous_symbol_refuses_with_candidates() {
    let (_dir, db) = setup_qualified_rust_project();

    let req = ExportRequest {
        query: None,
        symbol: Some("open".to_string()),
        limit: 5,
        include_callers: false,
        include_callees: false,
    };

    // A bundle welded from both definitions would answer no question.
    let err = codesage_graph::export_context_for_symbol(&db, "open", &req).unwrap_err();
    let target = err
        .downcast_ref::<TargetError>()
        .unwrap_or_else(|| panic!("typed target error, got: {err:#}"));
    assert_eq!(
        target.handles(),
        ["sym:conn.rs#Connection::open", "sym:db.rs#Database::open"]
    );

    let bundle =
        codesage_graph::export_context_for_symbol(&db, "sym:db.rs#Database::open", &req).unwrap();
    assert_eq!(bundle.symbol_definitions.len(), 1);
    assert_eq!(bundle.symbol_definitions[0].file_path, "db.rs");
}

#[test]
fn export_context_unknown_symbol_returns_empty_bundle() {
    let (_dir, db) = setup_project();

    let req = ExportRequest {
        query: None,
        symbol: Some("NoSuchSymbol".to_string()),
        limit: 5,
        include_callers: true,
        include_callees: false,
    };

    let bundle = codesage_graph::export_context_for_symbol(&db, "NoSuchSymbol", &req).unwrap();
    assert!(bundle.primary.is_empty());
    assert!(bundle.symbol_definitions.is_empty());
    assert!(bundle.target_description.contains("not found"));
}

/// Same-namespace PHP inheritance records a short name without a `use` import.
#[test]
fn same_namespace_inheritance_is_not_lost_to_the_qualified_lookup() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(
        root.join("BaseHandler.php"),
        b"<?php\nnamespace App\\Handler;\nabstract class BaseHandler {\n  abstract public function handle();\n}\n",
    )
    .unwrap();
    for (file, cls) in [
        ("AlphaHandler.php", "AlphaHandler"),
        ("BetaHandler.php", "BetaHandler"),
    ] {
        std::fs::write(
            root.join(file),
            format!(
                "<?php\nnamespace App\\Handler;\nclass {cls} extends BaseHandler {{\n  public function handle() {{ return 1; }}\n}}\n"
            ),
        )
        .unwrap();
    }
    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();

    let entries = impact_analysis(
        &db,
        &ImpactRequest {
            target: ImpactTarget::Symbol {
                name: "BaseHandler".to_string(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .unwrap();

    let files: std::collections::HashSet<&str> =
        entries.iter().map(|e| e.file_path.as_str()).collect();
    assert!(
        files.contains("AlphaHandler.php") && files.contains("BetaHandler.php"),
        "both same-namespace subclasses must appear as dependents, got {files:?}"
    );
}

/// Same-namespace PHP trait use records the short name.
#[test]
fn same_namespace_trait_use_is_not_lost_to_the_qualified_lookup() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(
        root.join("LoggingTrait.php"),
        b"<?php\nnamespace App\\Support;\ntrait LoggingTrait {\n  public function logIt($m) { return $m; }\n}\n",
    )
    .unwrap();
    std::fs::write(
        root.join("Reporter.php"),
        b"<?php\nnamespace App\\Support;\nclass Reporter {\n  use LoggingTrait;\n  public function run() { return $this->logIt('x'); }\n}\n",
    )
    .unwrap();
    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();

    let entries = impact_analysis(
        &db,
        &ImpactRequest {
            target: ImpactTarget::Symbol {
                name: "LoggingTrait".to_string(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .unwrap();
    assert!(
        entries.iter().any(|e| e.file_path == "Reporter.php"),
        "the trait's user must appear as a dependent, got {:?}",
        entries.iter().map(|e| &e.file_path).collect::<Vec<_>>()
    );
}

#[test]
fn call_path_finds_the_shortest_chain_and_reports_why_it_cannot() {
    use codesage_protocol::CallPathRequest;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    // handler -> service -> repo -> sink, plus an unrelated island.
    std::fs::write(
        root.join("sink.rs"),
        b"pub fn run_command() {}\npub fn unrelated() {}\n",
    )
    .unwrap();
    std::fs::write(
        root.join("repo.rs"),
        b"use crate::sink::run_command;\npub fn persist() { run_command(); }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("service.rs"),
        b"use crate::repo::persist;\npub fn apply() { persist(); }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("handler.rs"),
        b"use crate::service::apply;\npub fn handle() { apply(); }\n",
    )
    .unwrap();
    std::fs::write(root.join("island.rs"), b"pub fn orphan() {}\n").unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();

    let report = codesage_graph::trace_call_path(
        &db,
        &CallPathRequest {
            from: "handle".to_string(),
            to: "run_command".to_string(),
            max_depth: 6,
        },
    )
    .unwrap();
    assert!(report.found, "expected a chain, got {:?}", report.note);
    let names: Vec<&str> = report.steps.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, vec!["handle", "apply", "persist", "run_command"]);
    assert_eq!(report.length, 3);
    assert!(report.steps[0].call_line.is_none());
    assert!(report.steps[1..].iter().all(|s| s.call_line.is_some()));

    let none = codesage_graph::trace_call_path(
        &db,
        &CallPathRequest {
            from: "handle".to_string(),
            to: "orphan".to_string(),
            max_depth: 6,
        },
    )
    .unwrap();
    assert!(!none.found);
    assert!(!none.bounded, "not a bound: {:?}", none.note);

    let shallow = codesage_graph::trace_call_path(
        &db,
        &CallPathRequest {
            from: "handle".to_string(),
            to: "run_command".to_string(),
            max_depth: 1,
        },
    )
    .unwrap();
    assert!(!shallow.found);
    assert!(shallow.bounded, "expected bounded: {:?}", shallow.note);

    let missing = codesage_graph::trace_call_path(
        &db,
        &CallPathRequest {
            from: "no_such_fn".to_string(),
            to: "run_command".to_string(),
            max_depth: 6,
        },
    )
    .unwrap();
    assert!(!missing.found);
    assert!(missing.note.unwrap().contains("not found"));
}

#[test]
fn call_path_depth_bound_is_inclusive_and_cycles_terminate() {
    use codesage_protocol::CallPathRequest;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    // a <-> b mutual recursion, and a one-hop a -> sink.
    std::fs::write(root.join("sink.rs"), b"pub fn sink() {}\n").unwrap();
    std::fs::write(
        root.join("a.rs"),
        b"use crate::b::bee;\nuse crate::sink::sink;\npub fn ay() { bee(); sink(); }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("b.rs"),
        b"use crate::a::ay;\npub fn bee() { ay(); }\n",
    )
    .unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();

    // Depth counts hops, including the direct-call case.
    let direct = codesage_graph::trace_call_path(
        &db,
        &CallPathRequest {
            from: "ay".to_string(),
            to: "sink".to_string(),
            max_depth: 1,
        },
    )
    .unwrap();
    assert!(direct.found, "one hop at max_depth 1: {:?}", direct.note);
    assert_eq!(direct.length, 1);

    let cyclic = codesage_graph::trace_call_path(
        &db,
        &CallPathRequest {
            from: "ay".to_string(),
            to: "bee".to_string(),
            max_depth: 6,
        },
    )
    .unwrap();
    assert!(cyclic.found);
    assert_eq!(cyclic.steps.first().unwrap().name, "ay");
    assert_eq!(cyclic.steps.last().unwrap().name, "bee");
}

#[test]
fn call_path_refuses_edges_that_are_not_calls() {
    use codesage_protocol::CallPathRequest;

    // A type annotation cannot establish a call chain.
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(
        root.join("Dangerous.php"),
        b"<?php\nnamespace App;\nclass Dangerous {}\n",
    )
    .unwrap();
    std::fs::write(
        root.join("Handler.php"),
        b"<?php\nnamespace App;\nuse App\\Dangerous;\nfunction handle(Dangerous $value) {}\n",
    )
    .unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();

    let report = codesage_graph::trace_call_path(
        &db,
        &CallPathRequest {
            from: "handle".to_string(),
            to: "Dangerous".to_string(),
            max_depth: 3,
        },
    )
    .unwrap();
    assert!(
        !report.found,
        "a type hint must not read as a call chain, got {:?}",
        report.steps.iter().map(|s| &s.name).collect::<Vec<_>>()
    );
}

#[test]
fn call_path_does_not_credit_an_outer_symbol_with_a_nested_symbols_calls() {
    use codesage_protocol::CallPathRequest;

    // `outer`'s line range spans `inner`, so a range query alone attributes
    // `inner`'s call to `outer` and invents the edge `outer -> sink`.
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("sink.rs"), b"pub fn sink() {}\n").unwrap();
    std::fs::write(
        root.join("nest.rs"),
        b"use crate::sink::sink;\npub fn outer() {\n    fn inner() { sink(); }\n}\n",
    )
    .unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();

    let report = codesage_graph::trace_call_path(
        &db,
        &CallPathRequest {
            from: "outer".to_string(),
            to: "sink".to_string(),
            max_depth: 1,
        },
    )
    .unwrap();
    assert!(
        !report.found,
        "outer does not call sink; inner does. got {:?}",
        report.steps.iter().map(|s| &s.name).collect::<Vec<_>>()
    );

    let real = codesage_graph::trace_call_path(
        &db,
        &CallPathRequest {
            from: "inner".to_string(),
            to: "sink".to_string(),
            max_depth: 1,
        },
    )
    .unwrap();
    assert!(
        real.found,
        "inner -> sink must still resolve: {:?}",
        real.note
    );
}

#[test]
fn call_path_repeated_callee_names_resolve_consistently() {
    use codesage_protocol::CallPathRequest;

    // The unimported homonym detects loss of import filtering on cached lookups.
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("sink.rs"), b"pub fn sink() {}\n").unwrap();
    std::fs::write(root.join("other.rs"), b"pub fn sink() {}\n").unwrap();
    let mut hub = String::from("use crate::sink::sink;\npub fn hub() {\n");
    for _ in 0..40 {
        hub.push_str("    sink();\n");
    }
    hub.push_str("}\n");
    std::fs::write(root.join("hub.rs"), hub.as_bytes()).unwrap();

    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();

    // `sink` names two definitions; the handle picks the imported one, so a
    // lost import filter shows up as a chain that is not found.
    let ambiguous = codesage_graph::trace_call_path(
        &db,
        &CallPathRequest {
            from: "hub".to_string(),
            to: "sink".to_string(),
            max_depth: 3,
        },
    )
    .unwrap_err();
    assert_eq!(
        ambiguous
            .downcast_ref::<TargetError>()
            .unwrap_or_else(|| panic!("typed target error, got: {ambiguous:#}"))
            .handles(),
        ["sym:other.rs#sink", "sym:sink.rs#sink"]
    );

    let report = codesage_graph::trace_call_path(
        &db,
        &CallPathRequest {
            from: "hub".to_string(),
            to: "sym:sink.rs#sink".to_string(),
            max_depth: 3,
        },
    )
    .unwrap();
    assert!(report.found, "hub -> sink must resolve: {:?}", report.note);
    let names: Vec<&str> = report.steps.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, vec!["hub", "sink"]);
    assert_eq!(
        report.steps.last().unwrap().file_path,
        "sink.rs",
        "cached resolution must keep the import filter, got {:?}",
        report.steps
    );
    assert!(
        report.steps.last().unwrap().call_line.is_some(),
        "repeated call sites must still carry an invocation line"
    );
}
