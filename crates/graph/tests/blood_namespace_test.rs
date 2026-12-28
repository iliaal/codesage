use codesage_graph::{find_references, full_index, trace_call_path};
use codesage_protocol::{CallPathRequest, FindReferencesRequest};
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
