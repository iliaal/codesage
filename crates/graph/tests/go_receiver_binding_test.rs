use codesage_graph::{find_references, full_index, impact_analysis, trace_call_path};
use codesage_protocol::{
    CallPathRequest, FindReferencesRequest, ImpactRequest, ImpactTarget, ReferenceKind,
};
use codesage_storage::Database;

/// A module whose package `chi` shares a directory with `chi_test`, beside
/// packages that define the same names.
const MODULE: &[(&str, &str)] = &[
    ("go.mod", "module example.com/chi/v5\n"),
    (
        "chi.go",
        "package chi\ntype Router interface { Get() }\nfunc NewRouter() *Mux { return NewMux() }\n",
    ),
    (
        "mux.go",
        "package chi\nimport tree \"example.com/chi/v5/internal/node\"\ntype Mux struct { base; root *tree.Node }\n\
         type base struct{}\nfunc (b *base) Close() {}\n\
         func NewMux() *Mux { return nil }\nfunc Open() (*Mux, error) { return nil, nil }\n\
         func (mx *Mux) With() *Mux { return mx }\nfunc (mx *Mux) Get() {}\nfunc (mx *Mux) Root() *tree.Node { return mx.root }\n\
         type Alias = Mux\ntype List[T any] struct{}\nfunc (l *List[T]) Push(x T) {}\nfunc (l *List[T]) Head() T { panic(0) }\n",
    ),
    (
        "names.go",
        "package chi\nconst Limit = 1\nvar Default = 2\nfunc helper() {}\nfunc Handler() {}\n",
    ),
    (
        "linux.go",
        "//go:build linux\n\npackage chi\nfunc platform() {}\ntype Platform struct{}\nfunc (Platform) Run() {}\n",
    ),
    (
        "other.go",
        "//go:build !linux\n\npackage chi\nfunc platform() {}\ntype Platform struct{}\nfunc (Platform) Run() {}\n",
    ),
    ("helper_test.go", "package chi\nfunc testHelper() {}\n"),
    (
        "external_test.go",
        "package chi_test\nfunc testRequest() {}\n",
    ),
    (
        "internal/node/node.go",
        "package node\ntype Node struct{}\nfunc (n *Node) Insert() {}\nfunc (n *Node) Get() {}\n",
    ),
    (
        "middleware/middleware.go",
        "package middleware\ntype Mux struct{}\nfunc (m *Mux) Get() {}\nconst Limit = 2\nfunc helper() {}\nfunc testRequest() {}\nfunc use() {}\nfunc local() { type Inner struct{}; const Hidden = 1 }\n",
    ),
];

fn project(caller: &str, source: &str) -> (tempfile::TempDir, Database) {
    let root = tempfile::tempdir().unwrap();
    for (path, source) in MODULE.iter().copied().chain([(caller, source)]) {
        let path = root.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, source).unwrap();
    }
    std::fs::create_dir(root.path().join(".codesage")).unwrap();
    let db = Database::open(&root.path().join(".codesage/index.db")).unwrap();
    let stats = full_index(root.path(), &db, &[], false).unwrap();
    assert_eq!(stats.files_failed, 0);
    (root, db)
}

/// The `to` handle of the caller's only row for `name`.
fn target(db: &Database, caller: &str, name: &str) -> Option<String> {
    let mut rows = find_references(
        db,
        &FindReferencesRequest {
            symbol_name: name.into(),
            kind: None,
        },
    )
    .unwrap()
    .results;
    rows.retain(|row| row.from_file == caller);
    assert_eq!(rows.len(), 1, "{name}: {rows:?}");
    rows.remove(0).to
}

fn dependents(db: &Database, target: &str) -> Vec<String> {
    impact_analysis(
        db,
        &ImpactRequest {
            target: ImpactTarget::Symbol {
                name: target.into(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .unwrap()
    .into_iter()
    .map(|entry| entry.file_path)
    .collect()
}

#[test]
fn go_uses_bind_to_the_package_their_scope_names() {
    const IMPORT: &str = "package app\nimport chi \"example.com/chi/v5\"\n";
    for (caller, source, name, expected) in [
        (
            "app/a.go",
            format!("{IMPORT}var x chi.Mux\n"),
            "Mux",
            "mux.go#Mux",
        ),
        (
            "app/a.go",
            format!("{IMPORT}func f(r chi.Router) {{}}\n"),
            "Router",
            "chi.go#Router",
        ),
        (
            "app/a.go",
            format!("{IMPORT}var x = chi.Limit\n"),
            "Limit",
            "names.go#Limit",
        ),
        (
            "app/a.go",
            format!("{IMPORT}var x = chi.Handler\n"),
            "Handler",
            "names.go#Handler",
        ),
        (
            "app/a.go",
            "package app\nimport \"example.com/chi/v5\"\nvar x chi.Mux\n".into(),
            "Mux",
            "mux.go#Mux",
        ),
        (
            "app/a.go",
            "package app\nimport web \"example.com/chi/v5\"\nvar x = web.Default\n".into(),
            "Default",
            "names.go#Default",
        ),
        // A conversion is spelled like a call.
        (
            "app/a.go",
            format!("{IMPORT}var x = chi.Alias(y)\n"),
            "Alias",
            "mux.go#Alias",
        ),
        (
            "a.go",
            "package chi\nvar x Mux\n".into(),
            "Mux",
            "mux.go#Mux",
        ),
        (
            "a.go",
            "package chi\nvar x = Limit\n".into(),
            "Limit",
            "names.go#Limit",
        ),
        (
            "a.go",
            "package chi\nfunc f() { helper() }\n".into(),
            "helper",
            "names.go#helper",
        ),
        (
            "a.go",
            "package chi\nvar x = helper\n".into(),
            "helper",
            "names.go#helper",
        ),
        (
            "a_test.go",
            "package chi\nfunc f() { helper() }\n".into(),
            "helper",
            "names.go#helper",
        ),
        (
            "a_test.go",
            "package chi\nfunc f() { testHelper() }\n".into(),
            "testHelper",
            "helper_test.go#testHelper",
        ),
        (
            "a_test.go",
            "package chi_test\nfunc f() { testRequest() }\n".into(),
            "testRequest",
            "external_test.go#testRequest",
        ),
        (
            "middleware/a_test.go",
            "package middleware\nfunc f() { testRequest() }\n".into(),
            "testRequest",
            "middleware/middleware.go#testRequest",
        ),
    ] {
        let (_root, db) = project(caller, &source);
        let expected = format!("sym:{expected}");
        assert_eq!(
            target(&db, caller, name),
            Some(expected.clone()),
            "{source}"
        );
        assert!(
            dependents(&db, &expected).contains(&caller.to_string()),
            "{source}"
        );
    }
}

#[test]
fn go_uses_never_bind_to_a_same_named_item_of_another_package() {
    for (caller, source, name) in [
        ("app/a.go", "package app\nvar x Mux\n", "Mux"),
        ("app/a.go", "package app\nvar x = Limit\n", "Limit"),
        ("app/a.go", "package app\nfunc f() { helper() }\n", "helper"),
        (
            "app/a.go",
            "package app\nimport \"example.com/other\"\nvar x other.Mux\n",
            "Mux",
        ),
        (
            "app/a.go",
            "package app\nimport \"net/http\"\nvar x http.Handler\n",
            "Handler",
        ),
        // The external test package sees neither the package nor its tests.
        (
            "a_test.go",
            "package chi_test\nfunc f() { helper() }\n",
            "helper",
        ),
        (
            "a_test.go",
            "package chi_test\nfunc f() { testHelper() }\n",
            "testHelper",
        ),
        (
            "a_test.go",
            "package chi\nfunc f() { testRequest() }\n",
            "testRequest",
        ),
        // Test files are no part of the package others see.
        (
            "a.go",
            "package chi\nfunc f() { testHelper() }\n",
            "testHelper",
        ),
        // A local function value hides the package's function.
        (
            "a.go",
            "package chi\nfunc f(helper func()) { helper() }\n",
            "helper",
        ),
        // A bare name never names a method.
        ("a.go", "package chi\nfunc f() { With() }\n", "With"),
        // Declarations inside a function belong to it.
        (
            "middleware/a.go",
            "package middleware\nvar x Inner\n",
            "Inner",
        ),
        (
            "middleware/a.go",
            "package middleware\nvar x = Hidden\n",
            "Hidden",
        ),
    ] {
        let (_root, db) = project(caller, source);
        assert_eq!(target(&db, caller, name), None, "{source}");
        for symbol in db.find_symbols(name, None).unwrap() {
            let handle = symbol.try_handle().unwrap().to_string();
            assert!(
                !dependents(&db, &handle).contains(&caller.to_string()),
                "{source}: {handle}"
            );
        }
    }
}

#[test]
fn go_method_calls_bind_through_the_declared_receiver() {
    const HEAD: &str = "package app\nimport (\"example.com/chi/v5\"; \"example.com/chi/v5/middleware\"; \"example.com/chi/v5/internal/node\")\n";
    for (body, name, expected) in [
        ("func f(m *chi.Mux) { m.Get() }", "Get", "mux.go#Mux.Get"),
        (
            "func f(m middleware.Mux) { m.Get() }",
            "Get",
            "middleware/middleware.go#Mux.Get",
        ),
        (
            "func f() { var n node.Node; n.Get() }",
            "Get",
            "internal/node/node.go#Node.Get",
        ),
        (
            "func f() { m := chi.NewRouter(); m.Get() }",
            "Get",
            "mux.go#Mux.Get",
        ),
        (
            "func f() { m, err := chi.Open(); m.Get() }",
            "Get",
            "mux.go#Mux.Get",
        ),
        (
            "func f() { chi.NewRouter().With().Get() }",
            "Get",
            "mux.go#Mux.Get",
        ),
        (
            "func f() {\n\tchi.NewRouter().\n\t\tWith().\n\t\tGet()\n}",
            "Get",
            "mux.go#Mux.Get",
        ),
        (
            "func f(x any) { x.(*chi.Mux).Get() }",
            "Get",
            "mux.go#Mux.Get",
        ),
        // The import path of a result type comes from the callee's own file.
        (
            "func f(m *chi.Mux) { m.Root().Insert() }",
            "Insert",
            "internal/node/node.go#Node.Insert",
        ),
        // Methods of an embedded struct are promoted.
        (
            "func f(m *chi.Mux) { m.Close() }",
            "Close",
            "mux.go#base.Close",
        ),
        (
            "type T struct { *chi.Mux }\nfunc f(t T) { t.Get() }",
            "Get",
            "mux.go#Mux.Get",
        ),
        ("func f(m chi.Alias) { m.Get() }", "Get", "mux.go#Mux.Get"),
        (
            "func f() { m := chi.Alias(y); m.Get() }",
            "Get",
            "mux.go#Mux.Get",
        ),
        (
            "func f(l *chi.List[int]) { l.Push(1) }",
            "Push",
            "mux.go#List[T].Push",
        ),
    ] {
        let source = format!("{HEAD}{body}\n");
        let (_root, db) = project("app/a.go", &source);
        let expected = format!("sym:{expected}");
        assert_eq!(
            target(&db, "app/a.go", name),
            Some(expected.clone()),
            "{body}"
        );
        assert!(
            dependents(&db, &expected).contains(&"app/a.go".to_string()),
            "{body}"
        );
        let path = trace_call_path(
            &db,
            &CallPathRequest {
                from: "sym:app/a.go#f".into(),
                to: expected,
                max_depth: 1,
            },
        )
        .unwrap();
        assert!(path.found, "{body}");
    }
}

#[test]
fn go_method_calls_stay_unbound_when_the_receiver_has_no_such_method() {
    const HEAD: &str = "package chi\nimport (\"net/http\"; \"example.com/other\")\n";
    for (body, name) in [
        ("func f(r Router) { r.Get() }", "Get"),
        ("func f(m other.Mux) { m.Get() }", "Get"),
        ("func f(c http.Client) { c.Get() }", "Get"),
        ("func f(m Mux) { m.Insert() }", "Insert"),
        ("func f() { m, err := Open(); err.Get() }", "Get"),
        ("func f() { m := Open(); m.Get() }", "Get"),
        ("func f(l List[Mux]) { l.Head().Get() }", "Get"),
        (
            "func f(ms []Mux) { for _, m := range ms { m.Get() } }",
            "Get",
        ),
        // A variable named like a type is not that type.
        ("func f(base http.Client) { base.Close() }", "Close"),
        ("func f() { base := wrap(); base.Close() }", "Close"),
    ] {
        let source = format!("{HEAD}{body}\n");
        let (_root, db) = project("a.go", &source);
        assert_eq!(target(&db, "a.go", name), None, "{body}");
        for symbol in db.find_symbols(name, None).unwrap() {
            let handle = symbol.try_handle().unwrap().to_string();
            assert!(
                !dependents(&db, &handle).contains(&"a.go".to_string()),
                "{body}: {handle}"
            );
        }
    }
}

#[test]
fn go_build_tagged_definitions_all_count() {
    let (_root, db) = project(
        "a.go",
        "package chi\nfunc f(p Platform) { platform(); p.Run() }\n",
    );
    for name in ["platform", "Platform", "Run"] {
        assert_eq!(target(&db, "a.go", name), None, "{name}");
        let symbols = db.find_symbols(name, None).unwrap();
        assert_eq!(symbols.len(), 2, "{name}");
        for symbol in symbols {
            let handle = symbol.try_handle().unwrap().to_string();
            assert!(
                dependents(&db, &handle).contains(&"a.go".to_string()),
                "{handle}"
            );
        }
    }
}

#[test]
fn go_dot_imports_leave_foreign_names_to_their_spelling() {
    let source = "package app\nimport . \"example.com/chi/v5\"\nfunc f() { Handler(); own() }\nfunc own() {}\n";
    let (_root, db) = project("app/a.go", source);
    assert!(dependents(&db, "sym:names.go#Handler").contains(&"app/a.go".to_string()));
    assert_eq!(
        target(&db, "app/a.go", "own"),
        Some("sym:app/a.go#own".into())
    );
}

#[test]
fn go_package_names_an_import_path_does_not_suggest_are_read_from_the_package() {
    let source =
        "package app\nimport \"example.com/chi/v5/go-wire\"\nvar x wire.Box\nvar y = wire.Size\n";
    let (root, db) = project("app/a.go", source);
    std::fs::create_dir(root.path().join("go-wire")).unwrap();
    std::fs::write(
        root.path().join("go-wire/wire.go"),
        "package wire\ntype Box struct{}\nconst Size = 1\n",
    )
    .unwrap();
    full_index(root.path(), &db, &[], false).unwrap();
    for name in ["Box", "Size"] {
        assert_eq!(
            target(&db, "app/a.go", name),
            Some(format!("sym:go-wire/wire.go#{name}"))
        );
    }
}

#[test]
fn go_value_and_type_rows_keep_their_kind() {
    let (_root, db) = project(
        "a.go",
        "package chi\nfunc f(m Mux) { use(Limit, helper) }\n",
    );
    for (name, kind) in [
        ("Mux", ReferenceKind::TypeHint),
        ("Limit", ReferenceKind::ValueUse),
        ("helper", ReferenceKind::ValueUse),
    ] {
        let rows = db.find_references(name, Some(kind)).unwrap();
        assert_eq!(
            rows.iter().filter(|row| row.from_file == "a.go").count(),
            1,
            "{name}"
        );
    }
}
