//! Imports of a workspace package by name resolve like relative specifiers.

use codesage_graph::{full_index, incremental_index, index_files, list_dependencies};
use codesage_parser::discover::content_hash;
use codesage_protocol::{FileInfo, Language};
use codesage_storage::Database;
use std::path::Path;

fn write(root: &Path, files: &[(&str, &str)]) {
    for (path, source) in files {
        let full = root.join(path);
        std::fs::create_dir_all(full.parent().unwrap()).unwrap();
        std::fs::write(full, source).unwrap();
    }
}

fn index_tree(files: &[(&str, &str)]) -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), files);
    let db = Database::open_in_memory().unwrap();
    full_index(dir.path(), &db, &[], false).unwrap();
    (dir, db)
}

fn imports(db: &Database, file: &str) -> Vec<String> {
    list_dependencies(db, file).unwrap().imports
}

fn importing(spec: &str) -> String {
    format!("import {{ v }} from '{spec}';\nexport const w = v;\n")
}

/// Index `manifests` and `files` with one importer in `app/` per specifier,
/// and check the files each one resolves to, separated by spaces.
fn check(manifests: &[(&str, &str)], files: &[&str], cases: &[(&str, &str)]) {
    let sources: Vec<(String, String)> = files
        .iter()
        .map(|file| (file.to_string(), "export const v = 1;\n".to_string()))
        .chain(
            cases
                .iter()
                .enumerate()
                .map(|(i, (spec, _))| (format!("app/f{i}.ts"), importing(spec))),
        )
        .collect();
    let borrowed: Vec<(&str, &str)> = sources
        .iter()
        .map(|(path, source)| (path.as_str(), source.as_str()))
        .chain(manifests.iter().copied())
        .collect();
    let (_dir, db) = index_tree(&borrowed);
    let mappings = db.js_import_mappings().unwrap();
    for (i, (spec, target)) in cases.iter().enumerate() {
        for mapping in mappings.get(&format!("app/f{i}.ts"), spec).unwrap_or(&[]) {
            let runs = mapping.file_for.is_some_and(|loads| loads.runs.imported);
            assert!(!(runs && mapping.specifier.contains(".d.")), "{spec}");
        }
        let want: Vec<String> = target
            .split_whitespace()
            .map(|file| format!("file:{file}"))
            .collect();
        assert_eq!(imports(&db, &format!("app/f{i}.ts")), want, "{spec}");
    }
}

#[test]
fn exports_map_the_package_and_its_subpaths() {
    check(
        &[
            ("package.json", r#"{ "workspaces": ["packages/*"] }"#),
            (
                "packages/keys/package.json",
                r#"{ "name": "@s/keys", "main": "./src/main.ts", "exports": {
                    ".": { "types": "./dist/index.d.ts", "source": "./src/index.ts" },
                    "./*": "./src/*.ts",
                    "./*.test": "./tests/*.ts",
                    "./private/*": null,
                    "./private/open": "./src/open.ts",
                    "./dir/": "./tests/",
                    "./slash/": "./src/open.ts",
                    "./raw/*": "./src/*",
                    "./fixed/*": "./src/open.ts",
                    "./up": "./src/../src/open.ts"
                } }"#,
            ),
            (
                "packages/sugar/package.json",
                r#"{ "name": "sugar", "exports": { "browser": "./b.ts", "default": "./a.ts" } }"#,
            ),
            (
                "packages/string/package.json",
                r#"{ "name": "string", "exports": "./a.ts" }"#,
            ),
            (
                "packages/mixed/package.json",
                r#"{ "name": "mixed", "exports": { ".": "./a.ts", "default": "./a.ts" } }"#,
            ),
            (
                "packages/closed/package.json",
                r#"{ "name": "closed", "exports": {}, "main": "./a.ts" }"#,
            ),
        ],
        &[
            "packages/keys/src/index.ts",
            "packages/keys/src/main.ts",
            "packages/keys/src/open.ts",
            "packages/keys/src/open.test.ts",
            "packages/keys/tests/open.ts",
            "packages/keys/src/private/a.ts",
            "packages/keys/src/deep/a.ts",
            "packages/keys/src/dir/a.ts",
            "packages/keys/src/dir/index.ts",
            "packages/keys/tests/a.ts",
            "packages/keys/tests/index.ts",
            "packages/sugar/a.ts",
            "packages/sugar/b.ts",
            "packages/string/a.ts",
            "packages/string/b.ts",
            "packages/mixed/a.ts",
            "packages/closed/a.ts",
        ],
        &[
            ("@s/keys", "packages/keys/src/index.ts"),
            ("@s/keys/open", "packages/keys/src/open.ts"),
            ("@s/keys/open.test", "packages/keys/tests/open.ts"),
            ("@s/keys/deep/a", "packages/keys/src/deep/a.ts"),
            ("@s/keys/private/a", ""),
            ("@s/keys/private/open", "packages/keys/src/open.ts"),
            ("@s/keys/up", ""),
            // Node matches no directory key, and loads no directory.
            ("@s/keys/dir/a", "packages/keys/src/dir/a.ts"),
            ("@s/keys/dir/", ""),
            ("@s/keys/slash/", ""),
            ("@s/keys/raw/dir/", ""),
            ("@s/keys/fixed/x/", "packages/keys/src/open.ts"),
            ("@s/keys/deep/../open", ""),
            ("@s/keysopen", ""),
            ("@s", ""),
            ("sugar", "packages/sugar/a.ts"),
            ("sugar/b", ""),
            ("string", "packages/string/a.ts"),
            // `exports` closes every path it doesn't list.
            ("string/b", ""),
            ("mixed", ""),
            ("closed", ""),
            ("closed/a", ""),
            ("other", ""),
        ],
    );
}

#[test]
fn a_package_without_exports_takes_its_entry_fields_and_paths() {
    check(
        &[
            (
                "package.json",
                r#"{ "workspaces": { "packages": ["./p/*/"] } }"#,
            ),
            (
                "p/typed/package.json",
                r#"{ "name": "typed", "main": "a.js", "types": "./b.d.ts", "exports": null }"#,
            ),
            (
                "p/main/package.json",
                r#"{ "name": "main", "main": "src/a" }"#,
            ),
            (
                "p/built/package.json",
                r#"{ "name": "built", "main": "dist/index.js", "module": "./src/a.ts" }"#,
            ),
            (
                "p/unbuilt/package.json",
                r#"{ "name": "unbuilt", "main": "dist/index.js" }"#,
            ),
            ("p/index/package.json", r#"{ "name": "index" }"#),
            (
                "p/bundled/package.json",
                r#"{ "name": "bundled", "module": "./esm.js" }"#,
            ),
            (
                "p/gone/package.json",
                r#"{ "name": "gone", "main": "dist/index.js", "module": "./esm.js" }"#,
            ),
            (
                "p/folder/package.json",
                r#"{ "name": "folder", "main": "lib" }"#,
            ),
            (
                "p/odd/package.json",
                r#"{ "name": "odd", "exports": true }"#,
            ),
            (
                "p/both/package.json",
                r#"{ "name": "both", "main": "./cjs.js", "module": "./esm.js" }"#,
            ),
        ],
        &[
            "p/typed/a.js",
            "p/typed/a.ts",
            "p/typed/b.d.ts",
            "p/main/src/a.ts",
            "p/main/index.ts",
            "p/main/lib/index.ts",
            "p/built/src/a.ts",
            "p/built/index.ts",
            "p/unbuilt/index.ts",
            "p/index/index.ts",
            "p/bundled/index.js",
            "p/bundled/esm.js",
            "p/bundled/esm.d.ts",
            "p/gone/index.js",
            "p/gone/esm.js",
            "p/folder/lib.ts",
            "p/folder/lib/index.js",
            "p/folder/twin.js",
            "p/folder/twin/index.js",
            "p/odd/a.js",
            "p/both/index.js",
            "p/both/cjs.js",
            "p/both/esm.js",
            // A file named like the package's directory.
            "p/index.ts",
        ],
        &[
            ("typed", "p/typed/a.js p/typed/b.d.ts"),
            ("typed/a.js", "p/typed/a.js p/typed/a.ts"),
            ("typed/b.d.ts", "p/typed/b.d.ts"),
            ("main", "p/main/src/a.ts"),
            ("main/src/a", "p/main/src/a.ts"),
            ("main/lib", "p/main/lib/index.ts"),
            ("main/missing", ""),
            ("main/lib/../src/a", "p/main/src/a.ts"),
            ("main/../index/index", ""),
            ("built", "p/built/index.ts p/built/src/a.ts"),
            ("unbuilt", "p/unbuilt/index.ts"),
            ("bundled", "p/bundled/index.js"),
            ("gone", "p/gone/index.js"),
            ("both", "p/both/cjs.js"),
            ("folder", "p/folder/lib.ts p/folder/lib/index.js"),
            ("folder/lib", "p/folder/lib.ts p/folder/lib/index.js"),
            ("folder/lib/", "p/folder/lib/index.js"),
            ("folder/twin", "p/folder/twin.js"),
            ("odd/a.js", "p/odd/a.js"),
            ("index", "p/index/index.ts"),
            ("index/", "p/index/index.ts"),
        ],
    );
}

#[test]
fn only_members_of_a_workspace_around_the_importer_resolve() {
    let app = |spec: &str| importing(spec);
    let (_dir, db) = index_tree(&[
        (
            "package.json",
            r#"{ "name": "root", "workspaces": ["lib/**", "!lib/out", "."] }"#,
        ),
        ("index.ts", "export const v = 1;\n"),
        ("app/root.ts", &app("root")),
        ("lib/a/package.json", r#"{ "name": "a" }"#),
        ("lib/a/index.ts", "export const v = 1;\n"),
        ("lib/a/src/self.ts", &app("a")),
        ("lib/out/package.json", r#"{ "name": "out" }"#),
        ("lib/out/index.ts", "export const v = 1;\n"),
        ("lib/x/twin/package.json", r#"{ "name": "twin" }"#),
        ("lib/x/twin/index.ts", "export const v = 1;\n"),
        ("lib/y/twin/package.json", r#"{ "name": "twin" }"#),
        ("lib/y/twin/index.ts", "export const v = 1;\n"),
        ("fake/package.json", r#"{ "name": "fake" }"#),
        ("fake/index.ts", "export const v = 1;\n"),
        ("inner/pnpm-workspace.yaml", "packages:\n- pkg # members\n"),
        // Both files may list one package.
        ("inner/package.json", r#"{ "workspaces": ["pkg"] }"#),
        ("inner/pkg/package.json", r#"{ "name": "a" }"#),
        ("inner/pkg/index.ts", "export const v = 1;\n"),
        ("inner/pkg2/package.json", r#"{ "name": "pkg2" }"#),
        ("inner/pkg2/index.ts", "export const v = 1;\n"),
        ("inner/near.ts", &app("a")),
        ("inner/outside.ts", &app("pkg2")),
        ("app/a.ts", &app("a")),
        ("app/out.ts", &app("out")),
        ("app/twin.ts", &app("twin")),
        ("app/fake.ts", &app("fake")),
        (
            "aliased/tsconfig.json",
            r#"{ "compilerOptions": { "paths": { "a": ["./mine.ts"] } } }"#,
        ),
        ("aliased/mine.ts", "export const v = 1;\n"),
        ("aliased/main.ts", &app("a")),
    ]);
    assert_eq!(imports(&db, "app/a.ts"), ["file:lib/a/index.ts"]);
    assert_eq!(imports(&db, "lib/a/src/self.ts"), ["file:lib/a/index.ts"]);
    // The nearest workspace with a member of that name wins.
    assert_eq!(imports(&db, "inner/near.ts"), ["file:inner/pkg/index.ts"]);
    // A workspace root may list itself.
    assert_eq!(imports(&db, "app/root.ts"), ["file:index.ts"]);
    // tsconfig `paths` come first.
    assert_eq!(imports(&db, "aliased/main.ts"), ["file:aliased/mine.ts"]);
    for file in [
        "app/out.ts",
        "app/twin.ts",
        "app/fake.ts",
        "inner/outside.ts",
    ] {
        assert!(imports(&db, file).is_empty(), "{file}");
    }
}

#[test]
fn a_changed_or_new_workspace_file_is_reread() {
    let main = importing("a");
    let (dir, db) = index_tree(&[
        ("p/a/package.json", r#"{ "name": "a" }"#),
        ("p/a/index.ts", "export const v = 1;\n"),
        ("main.ts", &main),
    ]);
    assert!(imports(&db, "main.ts").is_empty());

    // A single-file pass reads a workspace file it hasn't recorded.
    write(
        dir.path(),
        &[
            ("pnpm-workspace.yaml", "packages:\n  - 'p/*'\n"),
            ("new.ts", &main),
        ],
    );
    let info = FileInfo {
        path: "new.ts".into(),
        language: Language::TypeScript,
        content_hash: content_hash(main.as_bytes()),
        is_test: false,
    };
    index_files(dir.path(), &db, &[info], false).unwrap();
    assert_eq!(imports(&db, "new.ts"), ["file:p/a/index.ts"]);
    assert_eq!(imports(&db, "main.ts"), ["file:p/a/index.ts"]);

    write(dir.path(), &[("pnpm-workspace.yaml", "packages:\n  - q\n")]);
    incremental_index(dir.path(), &db, &[], false).unwrap();
    assert!(imports(&db, "main.ts").is_empty());
}
