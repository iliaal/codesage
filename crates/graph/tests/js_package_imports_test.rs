//! `package.json` subpath `imports` (`#utils/x`) resolve like relative
//! specifiers.

use codesage_graph::{
    file_import_pairs, full_index, impact_analysis, incremental_index, index_files,
    list_dependencies,
};
use codesage_parser::discover::content_hash;
use codesage_protocol::{FileInfo, ImpactRequest, ImpactTarget, Language};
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

/// Index a package with `manifest` and one importer per specifier, and check
/// the file each one resolves to (`""` for none).
fn check(manifest: &str, files: &[&str], cases: &[(&str, &str)]) {
    let sources: Vec<(String, String)> = files
        .iter()
        .map(|file| (file.to_string(), "export const v = 1;\n".to_string()))
        .chain(cases.iter().enumerate().map(|(i, (spec, _))| {
            (
                format!("in/f{i}.ts"),
                format!("import {{ v }} from '{spec}';\nexport const w = v;\n"),
            )
        }))
        .chain([("package.json".to_string(), manifest.to_string())])
        .collect();
    let borrowed: Vec<(&str, &str)> = sources
        .iter()
        .map(|(path, source)| (path.as_str(), source.as_str()))
        .collect();
    let (_dir, db) = index_tree(&borrowed);
    for (i, (spec, target)) in cases.iter().enumerate() {
        let want: Vec<String> = (!target.is_empty())
            .then(|| format!("file:{target}"))
            .into_iter()
            .collect();
        assert_eq!(imports(&db, &format!("in/f{i}.ts")), want, "{spec}");
    }
}

#[test]
fn keys_match_in_nodes_order() {
    check(
        r##"{ "imports": {
            "#*": "./src/any/*.ts",
            "#lib/*": "./src/lib/*.ts",
            "#lib/*.test": "./src/tests/*.ts",
            "#lib/exact": "./src/exact.ts",
            "#lib/private/*": null,
            "#twice/*": "./src/*/*.ts",
            "#two/*/*": "./src/a.ts",
            "plain": "./src/a.ts",
            "#dep": "dep",
            "#star": "./src/*",
            "#up": "./src/../src/a.ts",
            "#dot": "././src/a.ts",
            "#mod": "./node_modules/src/a.ts",
            "#colon/*": "./src/a.ts"
        } }"##,
        &[
            "src/any/a.ts",
            "src/any/lib/a.ts",
            "src/any/lib/private/a.ts",
            "src/any/dep.ts",
            "src/lib/a.ts",
            "src/lib/a.test.ts",
            "src/lib/exact.ts",
            "src/lib/private/a.ts",
            "src/tests/a.ts",
            "src/exact.ts",
            "src/b/b.ts",
            "src/a.ts",
            "src/index.ts",
            "dep.ts",
            "node_modules/src/a.ts",
        ],
        &[
            ("#a", "src/any/a.ts"),
            ("#lib/a", "src/lib/a.ts"),
            ("#lib/a.test", "src/tests/a.ts"),
            ("#lib/exact", "src/exact.ts"),
            // The best key decides, even when it names no file here.
            ("#lib/private/a", ""),
            ("#lib/missing", ""),
            ("#dep", ""),
            ("#twice/b", "src/b/b.ts"),
            ("#two/a/b", ""),
            ("plain", ""),
            ("#star", ""),
            ("#up", ""),
            ("#dot", ""),
            ("#mod", ""),
            ("#lib/../a", ""),
            ("#colon/../a", ""),
        ],
    );
}

#[test]
fn conditions_and_fallbacks_take_the_first_indexed_target() {
    check(
        r##"{ "imports": {
            "#types": { "types": "./src/t.d.ts", "default": "./src/a.js" },
            "#env": { "browser": "./src/browser.js", "default": "./src/a.js" },
            "#cjs": { "require": "./src/b.js", "import": "./src/a.js" },
            "#node": { "node": "./src/a.js", "default": "./src/b.js" },
            "#sync": { "module-sync": "./src/a.js", "default": "./src/b.js" },
            "#nested": { "worker": { "default": "./src/b.js" }, "node": { "import": "./src/a.js" } },
            "#only": { "browser": "./src/browser.js" },
            "#built": { "default": "./dist/a.js", "source": "./src/a.js" },
            "#list": ["./dist/a.js", "dep", { "default": "./src/a.js" }, "./src/b.js"],
            "#emitted": "./src/c.js",
            "#bare": "./src/c",
            "#dir": "./src"
        } }"##,
        &[
            "src/a.js",
            "src/b.js",
            "src/browser.js",
            "src/c.ts",
            "src/index.ts",
            "src/t.d.ts",
        ],
        &[
            ("#types", "src/t.d.ts"),
            ("#env", "src/a.js"),
            ("#cjs", "src/a.js"),
            ("#node", "src/a.js"),
            ("#sync", "src/a.js"),
            ("#nested", "src/a.js"),
            ("#only", "src/browser.js"),
            ("#built", "src/a.js"),
            ("#list", "src/a.js"),
            ("#emitted", "src/c.ts"),
            ("#bare", "src/c.ts"),
            ("#dir", "src/index.ts"),
        ],
    );
}

const PACKAGES: &[(&str, &str)] = &[
    ("package.json", r##"{ "imports": { "#x": "./x.ts" } }"##),
    ("x.ts", "export const v = 0;\n"),
    ("main.ts", "import { v } from '#x';\nexport const w = v;\n"),
    (
        "a/package.json",
        r##"{ "imports": { "#x": "./src/x.ts" } }"##,
    ),
    ("a/src/x.ts", "export const v = 1;\n"),
    ("a/src/y.ts", "export const v = 1;\n"),
    (
        "a/src/deep/main.ts",
        "import { v } from '#x';\nexport const w = v;\n",
    ),
    ("b/package.json", r#"{ "name": "b" }"#),
    (
        "b/main.ts",
        "import { v } from '#x';\nexport const w = v;\n",
    ),
    ("c/package.json", "{ not json"),
    (
        "c/main.ts",
        "import { v } from '#x';\nexport const w = v;\n",
    ),
    (
        "d/package.json",
        r##"{ "imports": { "#x": "./x.ts", "#y": "./x.ts" } }"##,
    ),
    (
        "d/tsconfig.json",
        r##"{ "compilerOptions": { "paths": { "#x": ["./paths.ts"] } } }"##,
    ),
    ("d/x.ts", "export const v = 2;\n"),
    ("d/paths.ts", "export const v = 3;\n"),
    (
        "d/main.ts",
        "import { v } from '#x';\nimport { v as y } from '#y';\nexport const w = [v, y];\n",
    ),
];

#[test]
fn the_nearest_package_and_tsconfig_paths_first() {
    let (_dir, db) = index_tree(PACKAGES);
    assert_eq!(imports(&db, "main.ts"), ["file:x.ts"]);
    assert_eq!(imports(&db, "a/src/deep/main.ts"), ["file:a/src/x.ts"]);
    // A package.json with no imports, or one that can't be read, still ends
    // the package above it.
    assert!(imports(&db, "b/main.ts").is_empty());
    assert!(imports(&db, "c/main.ts").is_empty());
    assert_eq!(
        imports(&db, "d/main.ts"),
        ["file:d/paths.ts", "file:d/x.ts"]
    );

    // The other queries follow the same edge.
    assert_eq!(
        list_dependencies(&db, "a/src/x.ts").unwrap().imported_by,
        ["a/src/deep/main.ts"]
    );
    assert!(
        file_import_pairs(&db)
            .unwrap()
            .eager
            .contains(&("a/src/deep/main.ts".into(), "a/src/x.ts".into()))
    );
    let affected = impact_analysis(
        &db,
        &ImpactRequest {
            target: ImpactTarget::File {
                path: "a/src/x.ts".into(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .unwrap();
    assert_eq!(affected[0].file_path, "a/src/deep/main.ts");
}

#[test]
fn a_changed_or_new_package_json_is_reread() {
    let (dir, db) = index_tree(PACKAGES);
    write(
        dir.path(),
        &[(
            "a/package.json",
            r##"{ "imports": { "#x": "./src/y.ts" } }"##,
        )],
    );
    incremental_index(dir.path(), &db, &[], false).unwrap();
    assert_eq!(imports(&db, "a/src/deep/main.ts"), ["file:a/src/y.ts"]);

    // A single-file pass reads a package.json new to its directory.
    write(
        dir.path(),
        &[
            (
                "a/src/package.json",
                r##"{ "imports": { "#x": "./x.ts" } }"##,
            ),
            (
                "a/src/new.ts",
                "import { v } from '#x';\nexport const w = v;\n",
            ),
        ],
    );
    let path = "a/src/new.ts";
    let info = FileInfo {
        path: path.into(),
        language: Language::TypeScript,
        content_hash: content_hash(&std::fs::read(dir.path().join(path)).unwrap()),
        is_test: false,
    };
    index_files(dir.path(), &db, &[info], false).unwrap();
    assert_eq!(imports(&db, path), ["file:a/src/x.ts"]);

    std::fs::remove_file(dir.path().join("a/src/package.json")).unwrap();
    std::fs::remove_file(dir.path().join("a/package.json")).unwrap();
    incremental_index(dir.path(), &db, &[], false).unwrap();
    assert_eq!(imports(&db, path), ["file:x.ts"]);
}
