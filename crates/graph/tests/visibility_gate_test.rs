//! A lone same-named definition resolves as a callee only where its recorded
//! visibility lets the caller name it. Fixtures live under
//! `tests/fixtures/visibility/{c,rust}`; each is indexed as its own project.

use std::collections::BTreeSet;
use std::path::PathBuf;

use codesage_graph::{find_references, full_index, impact_analysis, trace_call_path};
use codesage_protocol::{
    CallPathRequest, FindReferencesRequest, ImpactRequest, ImpactTarget, ReferenceKind, Visibility,
};
use codesage_storage::Database;

fn fixture_db(name: &str) -> Database {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("run tests with Cargo"))
        .join("tests/fixtures/visibility")
        .join(name);
    let db = Database::open_in_memory().unwrap();
    let stats = full_index(&root, &db, &[], false).unwrap();
    assert!(stats.files_indexed >= 3, "{stats:?}");
    db
}

fn dependents(db: &Database, symbol: &str) -> BTreeSet<String> {
    impact_analysis(
        db,
        &ImpactRequest {
            target: ImpactTarget::Symbol {
                name: symbol.to_string(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .unwrap()
    .into_iter()
    .map(|e| e.file_path)
    .collect()
}

fn path_found(db: &Database, from: &str, to: &str) -> bool {
    trace_call_path(
        db,
        &CallPathRequest {
            from: from.to_string(),
            to: to.to_string(),
            max_depth: 4,
        },
    )
    .unwrap()
    .found
}

fn visibility_of(db: &Database, file: &str, name: &str) -> Option<Visibility> {
    let syms = db.symbols_for_file(file).unwrap();
    let sym = syms
        .iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("{name} in {file}: {syms:?}"));
    sym.visibility
}

#[test]
fn c_static_callbacks_are_local_value_uses_without_call_edges() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(
        root.join("a.c"),
        r#"
static int cb(int x);
struct ops { int (*fn)(int); };
static struct ops one = { .fn = cb };
static struct ops two = { cb };
static int cb(int x) { return x; }
void install(int (*fn)(int));
void setup(void) {
    int (*f)(int) = cb;
    one.fn = cb;
    install(cb);
}
void shadow(int (*cb)(int)) { install(cb); }
void local(void) { int (*cb)(int) = 0; install(cb); }
int direct(void) { return cb(1); }
"#,
    )
    .unwrap();
    std::fs::write(root.join("b.c"), "static int cb(int x) { return x + 1; }").unwrap();
    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();
    let refs = find_references(
        &db,
        &FindReferencesRequest {
            symbol_name: "cb".to_string(),
            kind: Some(ReferenceKind::FunctionValue),
        },
    )
    .unwrap();
    let rows = refs
        .results
        .iter()
        .map(|r| (r.line, r.to.as_deref()))
        .collect::<BTreeSet<_>>();
    assert_eq!(
        rows,
        [4, 5, 9, 10, 11]
            .map(|line| (line, Some("sym:a.c#cb")))
            .into()
    );
    assert_eq!(refs.results.len(), 5);
    assert!(!path_found(&db, "setup", "sym:a.c#cb"));
    assert!(path_found(&db, "direct", "sym:a.c#cb"));
    assert!(dependents(&db, "sym:b.c#cb").is_empty());
}

#[test]
fn c_static_helper_is_not_a_cross_file_callee() {
    let db = fixture_db("c");
    assert_eq!(
        visibility_of(&db, "util.c", "helper"),
        Some(Visibility::File)
    );
    // The name-based raw row from main.c stays in storage; callee resolution
    // (impact, trace, and the `to` handle on find_references) drops it.
    let raw = db.find_references("helper", None).unwrap();
    assert!(raw.iter().any(|r| r.from_file == "main.c"), "{raw:?}");

    assert_eq!(dependents(&db, "helper"), BTreeSet::new());
    assert!(!path_found(&db, "main", "helper"));
    assert!(path_found(&db, "util_entry", "helper"));
}

/// A two-file C project whose `only_here` definition carries `storage`
/// (`static` or nothing); `other.c` includes `util.h` and calls it.
fn c_project_with_storage(storage: &str) -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("util.h"), "int only_here(int x);\n").unwrap();
    std::fs::write(
        root.join("util.c"),
        format!("#include \"util.h\"\n\n{storage}int only_here(int x) {{ return x + 1; }}\n"),
    )
    .unwrap();
    std::fs::write(
        root.join("other.c"),
        "#include \"util.h\"\n\nint other_entry(int x) { return only_here(x); }\n",
    )
    .unwrap();
    let db = Database::open_in_memory().unwrap();
    let stats = full_index(root, &db, &[], false).unwrap();
    assert_eq!(stats.files_indexed, 3, "{stats:?}");
    (dir, db)
}

/// The `to` handles on every `find_references` row that `other.c` emits for
/// `only_here`; the raw rows themselves are name-based and always present.
fn to_handles_from_other(db: &Database) -> Vec<Option<String>> {
    let refs = find_references(
        db,
        &FindReferencesRequest {
            symbol_name: "only_here".to_string(),
            kind: None,
        },
    )
    .unwrap();
    assert_eq!(refs.definition_count, 1, "{:?}", refs.results);
    assert!(refs.to_resolution.is_none(), "{:?}", refs.to_resolution);
    let handles: Vec<Option<String>> = refs
        .results
        .iter()
        .filter(|r| r.from_file == "other.c")
        .map(|r| r.to.clone())
        .collect();
    assert!(
        !handles.is_empty(),
        "a raw row from other.c: {:?}",
        refs.results
    );
    handles
}

#[test]
fn c_static_definition_gets_no_to_handle_from_an_including_file() {
    let (_dir, db) = c_project_with_storage("static ");
    assert_eq!(
        visibility_of(&db, "util.c", "only_here"),
        Some(Visibility::File)
    );
    assert!(
        to_handles_from_other(&db).iter().all(Option::is_none),
        "file-local linkage is not nameable from other.c"
    );
}

#[test]
fn c_external_definition_gets_a_to_handle_through_the_header_include() {
    let (_dir, db) = c_project_with_storage("");
    assert_ne!(
        visibility_of(&db, "util.c", "only_here"),
        Some(Visibility::File)
    );
    let handles = to_handles_from_other(&db);
    assert!(
        handles
            .iter()
            .all(|h| h.as_deref() == Some("sym:util.c#only_here")),
        "{handles:?}"
    );
}

#[test]
fn c_header_static_inline_still_resolves_from_includers() {
    let db = fixture_db("c");
    assert_eq!(
        visibility_of(&db, "clamp.h", "clamp"),
        Some(Visibility::File)
    );
    assert_eq!(
        dependents(&db, "clamp"),
        BTreeSet::from(["main.c".to_string(), "util.c".to_string()])
    );
    assert!(path_found(&db, "main", "clamp"));
}

#[test]
fn header_static_binding_requires_indexed_include_evidence() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for (path, source) in [
        (
            "helper.h",
            "static inline int helper(int x) { return x + 1; }\n\
             static inline int own_header(int x) { return helper(x); }\n",
        ),
        ("bridge.h", "#include \"helper.h\"\n"),
        (
            "direct.c",
            "#include \"helper.h\"\nint direct(int x) { return helper(x); }\n",
        ),
        (
            "indirect.c",
            "#include \"bridge.h\"\nint indirect(int x) { return helper(x); }\n",
        ),
        (
            "unrelated.c",
            "extern int helper(int);\nint unrelated(int x) { return helper(x); }\n",
        ),
    ] {
        std::fs::write(root.join(path), source).unwrap();
    }
    let db = Database::open_in_memory().unwrap();
    assert_eq!(full_index(root, &db, &[], false).unwrap().files_indexed, 5);

    let target = "sym:helper.h#helper";
    assert!(!path_found(&db, "unrelated", target));
    for caller in ["direct", "indirect", "own_header"] {
        assert!(path_found(&db, caller, target), "{caller}");
    }
    assert_eq!(
        dependents(&db, target),
        BTreeSet::from(["direct.c".to_string(), "indirect.c".to_string()])
    );
    let refs = find_references(
        &db,
        &FindReferencesRequest {
            symbol_name: "helper".to_string(),
            kind: Some(ReferenceKind::Call),
        },
    )
    .unwrap();
    assert_eq!(
        refs.results
            .iter()
            .map(|r| (r.from_file.as_str(), r.to.as_deref()))
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([
            ("direct.c", Some(target)),
            ("helper.h", Some(target)),
            ("indirect.c", Some(target)),
            ("unrelated.c", None),
        ]),
    );
}

#[test]
fn ambiguous_header_fallback_does_not_prove_static_visibility() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir(root.join("src")).unwrap();
    std::fs::create_dir(root.join("include")).unwrap();
    for (path, source) in [
        ("helper.h", "static inline int helper(void) { return 1; }\n"),
        (
            "include/helper.h",
            "static inline int other(void) { return 2; }\n",
        ),
        (
            "src/found.c",
            "#include \"../helper.h\"\nint found(void) { return helper(); }\n",
        ),
        (
            "src/uncertain.c",
            "#include \"helper.h\"\nint uncertain(void) { return helper(); }\n",
        ),
    ] {
        std::fs::write(root.join(path), source).unwrap();
    }
    let db = Database::open_in_memory().unwrap();
    assert_eq!(full_index(root, &db, &[], false).unwrap().files_indexed, 4);
    assert!(path_found(&db, "found", "helper"));
    assert!(!path_found(&db, "uncertain", "helper"));
}

#[test]
fn unindexed_local_header_cannot_select_a_fallback_static() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir(root.join("src")).unwrap();
    std::fs::create_dir(root.join("include")).unwrap();
    for (path, source) in [
        (
            "src/helper.h",
            "static inline int helper(void) { return 1; }\n",
        ),
        (
            "include/helper.h",
            "static inline int helper(void) { return 2; }\n",
        ),
        (
            "src/main.c",
            "#include \"helper.h\"\nint run(void) { return helper(); }\n",
        ),
    ] {
        std::fs::write(root.join(path), source).unwrap();
    }
    let db = Database::open_in_memory().unwrap();
    let excludes = ["src/helper.h".to_string()];
    assert_eq!(
        full_index(root, &db, &excludes, false)
            .unwrap()
            .files_indexed,
        2
    );
    assert!(!path_found(&db, "run", "sym:include/helper.h#helper"));
    let refs = find_references(
        &db,
        &FindReferencesRequest {
            symbol_name: "helper".to_string(),
            kind: Some(ReferenceKind::Call),
        },
    )
    .unwrap();
    assert_eq!(refs.results.len(), 1);
    assert!(refs.results[0].to.is_none());
}

#[test]
fn capped_include_walk_does_not_choose_between_unverified_header_statics() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for (path, source) in [
        (
            "a_helper.h",
            "static inline int helper(void) { return 1; }\n",
        ),
        ("filler.h", "/* empty header */\n"),
        (
            "z_helper.h",
            "static inline int helper(void) { return 2; }\n",
        ),
    ] {
        std::fs::write(root.join(path), source).unwrap();
    }
    let source = format!(
        "#ifdef USE_A\n#include \"a_helper.h\"\n#else\n#include \"z_helper.h\"\n#endif\n\
         {}int run(void) {{ return helper(); }}\n",
        "#include \"filler.h\"\n".repeat(511)
    );
    std::fs::write(root.join("main.c"), source).unwrap();
    let db = Database::open_in_memory().unwrap();
    assert_eq!(full_index(root, &db, &[], false).unwrap().files_indexed, 4);
    let report = trace_call_path(
        &db,
        &CallPathRequest {
            from: "run".to_string(),
            to: "sym:a_helper.h#helper".to_string(),
            max_depth: 4,
        },
    )
    .unwrap();
    assert!(report.bounded);
    assert!(!report.found);
    let refs = find_references(
        &db,
        &FindReferencesRequest {
            symbol_name: "helper".to_string(),
            kind: Some(ReferenceKind::Call),
        },
    )
    .unwrap();
    assert!(refs.to_resolution.unwrap().capped);
    assert_eq!(refs.results.len(), 1);
    assert_eq!(refs.results[0].from_file, "main.c");
    assert!(refs.results[0].to.is_none());
}

#[test]
fn rust_private_fn_resolves_only_inside_its_module_subtree() {
    let db = fixture_db("rust");
    assert_eq!(
        visibility_of(&db, "src/store.rs", "open_private"),
        Some(Visibility::Module)
    );
    let raw = db.find_references("open_private", None).unwrap();
    assert!(raw.iter().any(|r| r.from_file == "src/api.rs"), "{raw:?}");

    assert_eq!(
        dependents(&db, "open_private"),
        BTreeSet::from(["src/store/cache.rs".to_string()])
    );
    assert!(path_found(&db, "cached", "open_private"));
    assert!(path_found(&db, "open_public", "open_private"));
    // api.rs calls open_private() directly, but the only admissible route
    // goes through the public wrapper.
    let report = trace_call_path(
        &db,
        &CallPathRequest {
            from: "handle".to_string(),
            to: "open_private".to_string(),
            max_depth: 4,
        },
    )
    .unwrap();
    let names: Vec<&str> = report.steps.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, vec!["handle", "open_public", "open_private"]);
}

#[test]
fn rust_crate_fn_resolves_within_src_root_but_not_from_integration_tests() {
    let db = fixture_db("rust");
    assert_eq!(
        visibility_of(&db, "src/store.rs", "crate_only"),
        Some(Visibility::Crate)
    );
    let raw = db.find_references("crate_only", None).unwrap();
    assert!(
        raw.iter().any(|r| r.from_file == "tests/integration.rs"),
        "{raw:?}"
    );

    assert_eq!(
        dependents(&db, "crate_only"),
        BTreeSet::from(["src/api.rs".to_string()])
    );
    assert!(path_found(&db, "handle", "crate_only"));
    assert!(!path_found(&db, "exercises_public_surface", "crate_only"));
}

#[test]
fn rust_pub_super_item_resolves_from_parent_module_file() {
    let db = fixture_db("rust");
    assert_eq!(
        visibility_of(&db, "src/store/cache.rs", "evict"),
        Some(Visibility::Crate)
    );
    assert_eq!(
        dependents(&db, "evict"),
        BTreeSet::from(["src/store.rs".to_string()])
    );
    assert!(path_found(&db, "open_public", "evict"));
}

#[test]
fn rust_pub_items_and_trait_impl_methods_resolve_cross_file() {
    let db = fixture_db("rust");
    assert_eq!(
        visibility_of(&db, "src/store.rs", "open_public"),
        Some(Visibility::Public)
    );
    assert_eq!(
        dependents(&db, "open_public"),
        BTreeSet::from(["src/api.rs".to_string(), "tests/integration.rs".to_string()])
    );
    assert!(path_found(&db, "exercises_public_surface", "open_public"));

    let flush: Vec<_> = db
        .symbols_for_file("src/store.rs")
        .unwrap()
        .into_iter()
        .filter(|s| s.name == "flush")
        .collect();
    assert_eq!(flush.len(), 2, "{flush:?}");
    assert!(
        flush
            .iter()
            .all(|s| s.visibility == Some(Visibility::Public))
    );
    assert_eq!(
        dependents(&db, "Store::flush"),
        BTreeSet::from(["src/api.rs".to_string()])
    );
    // `flush` names the trait signature and the impl method; the impl is the
    // one the call in `api.rs` reaches.
    assert!(path_found(
        &db,
        "flush_all",
        "sym:src/store.rs#Store::flush"
    ));
}
