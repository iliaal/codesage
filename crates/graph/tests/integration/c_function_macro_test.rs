//! `#define NAME(args)` is a definition: calls of it bind, and it never takes
//! callers away from a function of the same name.

use std::collections::BTreeSet;

use codesage_graph::{build_project_overview, find_references, full_index, impact_analysis};
use codesage_protocol::{
    FeatureConfidence, FeatureKind, FeatureRecord, FindReferencesRequest, ImpactRequest,
    ImpactTarget, Language, ReferenceKind, SymbolKind,
};
use codesage_storage::Database;

fn indexed(files: &[(&str, &str)]) -> Database {
    let root = tempfile::tempdir().unwrap();
    for (path, source) in files {
        let path = root.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, source).unwrap();
    }
    let db = Database::open_in_memory().unwrap();
    let stats = full_index(root.path(), &db, &[], false).unwrap();
    assert_eq!(stats.files_indexed, files.len(), "{stats:?}");
    db
}

fn dependents(db: &Database, handle: &str) -> BTreeSet<String> {
    impact_analysis(
        db,
        &ImpactRequest {
            target: ImpactTarget::Symbol {
                name: handle.to_string(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .unwrap()
    .into_iter()
    .filter(|entry| {
        entry
            .reasons
            .iter()
            .any(|reason| reason.kind == ReferenceKind::Call)
    })
    .map(|entry| entry.file_path)
    .collect()
}

fn call_targets(db: &Database, name: &str) -> Vec<(String, Option<String>)> {
    find_references(
        db,
        &FindReferencesRequest {
            symbol_name: name.into(),
            kind: Some(ReferenceKind::Call),
        },
    )
    .unwrap()
    .results
    .into_iter()
    .map(|row| (row.from_file, row.to))
    .collect()
}

fn paths<const N: usize>(names: [&str; N]) -> BTreeSet<String> {
    names.into_iter().map(str::to_string).collect()
}

#[test]
fn calls_of_a_header_macro_bind_to_it() {
    for extension in ["c", "cpp"] {
        let caller = format!("src/caller.{extension}");
        let db = indexed(&[
            (
                "src/list.h",
                "#define list_first(l) ((l)->head)\n#define LIMIT 4\n",
            ),
            (
                caller.as_str(),
                "#include \"list.h\"\nint run(struct list *l) { return list_first(l); }\n",
            ),
        ]);
        let found = db.find_symbols("list_first", None).unwrap();
        assert_eq!(found.len(), 1, "{extension}: {found:?}");
        assert_eq!(found[0].kind, SymbolKind::Macro);
        assert_eq!(found[0].line_start, 1);
        assert_eq!(
            dependents(&db, "sym:src/list.h#list_first"),
            paths([caller.as_str()])
        );
        assert_eq!(
            call_targets(&db, "list_first"),
            [(caller.clone(), Some("sym:src/list.h#list_first".into()))]
        );
    }
}

#[test]
fn a_macro_around_a_function_keeps_the_callers_of_the_function() {
    let db = indexed(&[
        (
            "compat.h",
            "int error(const char *m, ...);\n#define error(...) (error(__VA_ARGS__), -1)\n",
        ),
        ("usage.c", "int error(const char *m, ...) { return -1; }\n"),
        (
            "builtin/near.c",
            "#include \"../compat.h\"\nint a(void) { return error(\"a\"); }\n",
        ),
        // Nothing here leads to compat.h: only the function binds.
        (
            "builtin/far.c",
            "#include \"builtin.h\"\nint b(void) { return error(\"b\"); }\n",
        ),
    ]);
    assert_eq!(
        dependents(&db, "sym:usage.c#error"),
        paths(["builtin/near.c", "builtin/far.c"])
    );
    assert_eq!(
        dependents(&db, "sym:compat.h#error"),
        paths(["builtin/near.c"])
    );
}

#[test]
fn an_object_like_macro_keeps_the_callers_of_the_function_too() {
    let db = indexed(&[
        ("deps/compat.h", "#define sds_free hi_sds_free\n"),
        ("src/sds.c", "void sds_free(char *s) { (void)s; }\n"),
        ("src/net.c", "void drop(char *s) { sds_free(s); }\n"),
    ]);
    assert_eq!(
        dependents(&db, "sym:src/sds.c#sds_free"),
        paths(["src/net.c"])
    );
    assert_eq!(dependents(&db, "sym:deps/compat.h#sds_free"), paths([]));
}

#[test]
fn homonym_macros_bind_only_where_the_caller_can_expand_them() {
    let db = indexed(&[
        ("a/mask.h", "#define MASK(x) ((x) & 1)\n"),
        ("b/mask.h", "#define MASK(x) ((x) & 2)\n"),
        ("a/all.h", "#include \"mask.h\"\n"),
        ("b/local.h", "#define MASK(x) ((x) & 3)\n"),
        (
            "a/through.c",
            "#include \"all.h\"\nint a(int v) { return MASK(v); }\n",
        ),
        (
            "b/direct.c",
            "#include \"mask.h\"\nint b(int v) { return MASK(v); }\n",
        ),
        (
            "c/own.c",
            "#define MASK(x) ((x) & 4)\nint c(int v) { return MASK(v); }\n",
        ),
        ("d/include/bits/mask.h", "#define MASK(x) ((x) & 5)\n"),
        // Found under an `include/` folder, not beside the including file.
        (
            "d/src/rooted.c",
            "#include \"bits/mask.h\"\nint e(int v) { return MASK(v); }\n",
        ),
        ("c/none.c", "int d(int v) { return MASK(v); }\n"),
    ]);
    for (target, callers) in [
        ("sym:a/mask.h#MASK", paths(["a/through.c"])),
        ("sym:b/mask.h#MASK", paths(["b/direct.c"])),
        ("sym:b/local.h#MASK", paths([])),
        ("sym:d/include/bits/mask.h#MASK", paths(["d/src/rooted.c"])),
        // Impact leaves out the target's own file; its row is checked below.
        ("sym:c/own.c#MASK", paths([])),
    ] {
        assert_eq!(dependents(&db, target), callers, "{target}");
    }
    let bound = call_targets(&db, "MASK");
    assert!(bound.contains(&("c/own.c".into(), Some("sym:c/own.c#MASK".into()))));
    assert!(bound.contains(&("c/none.c".into(), None)));
}

#[test]
fn a_macro_of_a_source_file_stays_in_that_file_and_its_includers() {
    let db = indexed(&[
        (
            "lib/table.c",
            "#define ROW(x) ((x) + 1)\nint a(int v) { return ROW(v); }\n",
        ),
        (
            "lib/unity.c",
            "#include \"table.c\"\nint b(int v) { return ROW(v); }\n",
        ),
        ("lib/other.c", "int c(int v) { return ROW(v); }\n"),
    ]);
    assert_eq!(
        dependents(&db, "sym:lib/table.c#ROW"),
        paths(["lib/unity.c"])
    );
    assert!(
        call_targets(&db, "ROW")
            .contains(&("lib/table.c".into(), Some("sym:lib/table.c#ROW".into())))
    );
}

#[test]
fn the_arms_of_one_header_bind_together_without_an_include() {
    let arms = "#ifdef TRACE\n#define LOG(x) trace(x)\n#else\n#define LOG(x) ((void)0)\n#endif\n";
    let db = indexed(&[
        ("include/log.h", arms),
        ("src/a.c", "void a(int v) { LOG(v); }\n"),
    ]);
    for target in ["sym:include/log.h#LOG@2", "sym:include/log.h#LOG@4"] {
        assert_eq!(dependents(&db, target), paths(["src/a.c"]), "{target}");
    }
    // Any definition outside that header ends the shortcut.
    let db = indexed(&[
        ("include/log.h", arms),
        ("src/a.c", "void a(int v) { LOG(v); }\n"),
        ("src/b.c", "#define LOG(x) (x)\nvoid b(int v) { LOG(v); }\n"),
        (
            "src/c.c",
            "static void LOG(int v) { (void)v; }\nvoid c(int v) { LOG(v); }\n",
        ),
    ]);
    for target in ["sym:include/log.h#LOG@2", "sym:include/log.h#LOG@4"] {
        assert_eq!(dependents(&db, target), paths([]), "{target}");
    }
}

#[test]
fn callers_in_other_languages_never_bind_to_a_macro() {
    let db = indexed(&[
        ("ext/util.h", "#define clamp_to(x) ((x) & 7)\n"),
        ("ext/util.c", "int a(int v) { return clamp_to(v); }\n"),
        (
            "lib/a.php",
            "<?php\nfunction b($v) { return clamp_to($v); }\n",
        ),
        ("web/a.js", "export function c(v) { return clamp_to(v); }\n"),
        // Nor does a definition in another language end the single-header rule.
        (
            "src/lib.rs",
            "macro_rules! clamp_to { ($x:expr) => { $x & 7 } }\n",
        ),
        ("py/a.py", "def d(v):\n    return clamp_to(v)\n"),
        (
            "go/a.go",
            "package a\nfunc D(v int) int { return clamp_to(v) }\n",
        ),
    ]);
    assert_eq!(
        dependents(&db, "sym:ext/util.h#clamp_to"),
        paths(["ext/util.c"])
    );
}

#[test]
fn a_callback_value_names_the_function_and_not_the_macro() {
    let db = indexed(&[
        ("tick.h", "#define on_tick(x) (on_tick)((x) + 1)\n"),
        (
            "a.c",
            "#include \"tick.h\"\n#undef on_tick\nstruct ops { int (*fn)(int); };\nstatic int on_tick(int v) { return v; }\nstatic struct ops ops = { on_tick };\n",
        ),
    ]);
    let rows = db
        .find_references("on_tick", Some(ReferenceKind::FunctionValue))
        .unwrap();
    assert_eq!(rows.len(), 1, "{rows:?}");
    let entries = impact_analysis(
        &db,
        &ImpactRequest {
            target: ImpactTarget::Symbol {
                name: "sym:tick.h#on_tick".into(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .unwrap();
    assert!(entries.is_empty(), "{entries:?}");
}

#[test]
fn overview_ranks_nothing_by_the_uses_of_a_c_macro() {
    let db = indexed(&[
        ("a/check.h", "#define CHECK(x) ((void)(x))\n"),
        (
            "a/server.c",
            "#include \"check.h\"\nvoid step(int v) { CHECK(v); CHECK(v); CHECK(v); }\nint main(void) { step(1); return 0; }\n",
        ),
        (
            "a/checker.c",
            "#define CHECK(x) abort_if(x)\nint main(void) { return 0; }\n",
        ),
        (
            "r/lib.rs",
            "macro_rules! tell { () => {} }\npub fn say() { tell!(); }\n",
        ),
    ]);
    for (id, entry) in [("one", "a/checker.c"), ("two", "a/server.c")] {
        db.upsert_feature(&FeatureRecord {
            feature_id: id.into(),
            title: id.into(),
            summary: String::new(),
            kind: FeatureKind::CliCommand,
            source: "test".into(),
            confidence: FeatureConfidence::High,
            entry_path: entry.into(),
            entry_symbol: None,
            entrypoints: Vec::new(),
            entry_route: None,
            entry_command: None,
            test_command: None,
            language: Language::C,
            tags: Vec::new(),
            trust_boundaries: Vec::new(),
            files: Vec::new(),
        })
        .unwrap();
    }
    let root = tempfile::tempdir().unwrap();
    let overview = build_project_overview(root.path(), &db).unwrap();
    let hot: Vec<_> = overview
        .hot_symbols
        .iter()
        .map(|s| (s.handle.as_str(), s.fan_in))
        .collect();
    assert_eq!(
        hot[..2],
        [("sym:a/server.c#step", 1), ("sym:r/lib.rs#tell", 1)]
    );
    assert!(
        hot.iter().all(|(handle, _)| !handle.contains("CHECK")),
        "{hot:?}"
    );
    let entries: Vec<_> = overview
        .entrypoints
        .iter()
        .map(|e| e.entry_path.as_str())
        .collect();
    assert_eq!(entries, ["a/server.c", "a/checker.c"]);
}
