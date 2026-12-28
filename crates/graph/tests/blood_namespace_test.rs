use codesage_graph::{
    ReachabilityOptions, find_references, full_index, impact_analysis,
    recommend_tests_with_reachability, trace_call_path,
};
use codesage_protocol::{CallPathRequest, FindReferencesRequest, ImpactRequest, ImpactTarget};
use codesage_storage::Database;

fn indexed(files: &[(&str, &str)]) -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    for (path, source) in files {
        let path = dir.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, source).unwrap();
    }
    std::fs::create_dir(dir.path().join(".codesage")).unwrap();
    let db = Database::open(&dir.path().join(".codesage/index.db")).unwrap();
    let stats = full_index(dir.path(), &db, &[], false).unwrap();
    assert_eq!(stats.files_failed, 0);
    (dir, db)
}

/// (line, `to`) of every reference to `name` in `main.blood`.
fn bound(db: &Database, name: &str) -> Vec<(u32, Option<String>)> {
    find_references(
        db,
        &FindReferencesRequest {
            symbol_name: name.into(),
            kind: None,
        },
    )
    .unwrap()
    .results
    .into_iter()
    .filter(|row| row.from_file == "cli/main.blood")
    .map(|row| (row.line, row.to))
    .collect()
}

#[test]
fn a_bare_name_binds_the_only_item_of_its_namespace_and_package() {
    let (_dir, db) = indexed(&[
        (
            "core/util.blood",
            "namespace app\n\npriv fn helper() -> u64 { 1 }\nfn twice() -> u64 { 2 }\n",
        ),
        (
            "core/more.blood",
            "namespace app\n\nfn twice() -> u64 { 3 }\n",
        ),
        (
            "cli/main.blood",
            "namespace app\n\nfn run(x: Value) -> u64 {\n    helper()\n    x.get().helper()\n    twice()\n    remote()\n}\n\nfn shadowed(helper: Hook) -> u64 { helper() }\n",
        ),
        ("dep/package.blood", ""),
        (
            "dep/lib.blood",
            "namespace app\n\nfn remote() -> u64 { 4 }\n",
        ),
    ]);

    let helper = bound(&db, "helper");
    assert_eq!(helper.len(), 3, "{helper:?}");
    // The bare call, not the method on a value or the call of a parameter.
    assert_eq!(helper[0].0, 4);
    assert!(
        helper[0]
            .1
            .as_deref()
            .is_some_and(|to| to.contains("core/util.blood")),
        "{helper:?}"
    );
    assert_eq!(helper[1..], [(5, None), (10, None)]);
    // Two definitions of the name, and one in another package.
    assert_eq!(bound(&db, "twice"), [(6, None)]);
    assert_eq!(bound(&db, "remote"), [(7, None)]);
    assert!(
        trace_call_path(
            &db,
            &CallPathRequest {
                from: "app.run".into(),
                to: "app.helper".into(),
                max_depth: 1,
            },
        )
        .unwrap()
        .found
    );
}

#[test]
fn a_method_on_a_value_and_a_local_name_bind_nothing() {
    let (_dir, db) = indexed(&[
        (
            "std/slice.blood",
            "namespace std\n\nfn std.slice.cmp(a: u64) -> u64 { a }\n\nfn std.slice.search(at: u64, cmp: |u64| -> u64) -> u64 {\n    cmp(at)\n}\n",
        ),
        (
            "std/ops.blood",
            "namespace std\n\nfn std.bytes.cmp(a: str, b: str) -> u64 {\n    a.len().cmp(b.len())\n}\n",
        ),
        (
            "lib/hook.blood",
            "namespace lib\n\nfn fire() -> u64 { 1 }\n",
        ),
        (
            "lib/other_tests.blood",
            "namespace lib\n\ntest \"fires\" {\n    assert fire() == 1\n}\n",
        ),
        (
            "app/user_tests.blood",
            "namespace app\n\nfn run(fire: Hook) -> u64 { fire() }\n\ntest \"fires\" {\n    assert slot().get().fire() == 1\n}\n",
        ),
    ]);

    let cmp = find_references(
        &db,
        &FindReferencesRequest {
            symbol_name: "cmp".into(),
            kind: None,
        },
    )
    .unwrap()
    .results;
    assert_eq!(cmp.len(), 2, "{cmp:?}");
    assert!(cmp.iter().all(|row| row.to.is_none()), "{cmp:?}");

    let search = CallPathRequest {
        from: "std.slice.search".into(),
        to: "std.slice.cmp".into(),
        max_depth: 1,
    };
    assert!(!trace_call_path(&db, &search).unwrap().found);

    // Only the bare call of the namespace's own item is a caller of `lib.fire`.
    for (name, callers) in [
        ("std.slice.cmp", &[][..]),
        ("lib.fire", &["lib/other_tests.blood"][..]),
    ] {
        let impact = impact_analysis(
            &db,
            &ImpactRequest {
                target: ImpactTarget::Symbol { name: name.into() },
                depth: 2,
                source_only: false,
            },
        )
        .unwrap();
        let files: Vec<&str> = impact.iter().map(|e| e.file_path.as_str()).collect();
        assert_eq!(files, callers, "{name}");
    }

    let tests = recommend_tests_with_reachability(
        &db,
        &["lib/hook.blood".to_string()],
        &ReachabilityOptions::default(),
    )
    .unwrap();
    let reachable: Vec<&str> = tests.reachable.iter().map(|e| e.path.as_str()).collect();
    assert_eq!(reachable, ["lib/other_tests.blood"]);
}
