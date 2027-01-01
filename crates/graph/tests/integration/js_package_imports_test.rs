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
/// the files each one resolves to, separated by spaces.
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
        let want: Vec<String> = target
            .split_whitespace()
            .map(|file| format!("file:{file}"))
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
            "#colon/*": "./src/a.ts",
            "#a:b": "./src/a.ts",
            "#s*": "./src/a.ts"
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
            ("#a:b", "src/a.ts"),
            // `*` stands for at least one character, and no directory loads.
            ("#lib/", ""),
            ("#colon/x/", ""),
            ("#s", ""),
        ],
    );
}

#[test]
fn an_unindexed_target_falls_back_to_the_next_one() {
    check(
        r##"{ "imports": {
            "#env": { "browser": "./src/browser.js", "default": "./src/a.js" },
            "#only": { "browser": "./src/browser.js" },
            "#other": { "require": "./src/b.js", "browser": "./src/browser.js" },
            "#built": { "default": "./dist/a.js", "source": "./src/a.js" },
            "#declared": { "types": "./src/t.d.ts", "default": "./dist/a.js", "source": "./src/a.js" },
            "#compiled": { "browser": "./src/b.js", "types": "./src/c.ts", "default": "./dist/c.js" },
            "#ambient": { "types": "./dist/t.d.ts", "source": "./src/t.js" },
            "#next": { "import": "./dist/a.js", "default": "./src/a.js" },
            "#ended": { "import": "./dist/a.js", "node": null, "default": "./src/a.js" },
            "#native": { "node": "dep", "default": "./src/a.js" },
            "#list": ["./dist/a.js", "dep", { "default": "./src/a.js" }, "./src/b.js"],
            "#dep-first": ["dep", "./src/a.js"],
            "#list-null": { "browser": "./src/browser.js", "node": ["./dist/a.js", null], "default": "./src/a.js" },
            "#url-first": ["node:fs", "./src/a.js"],
            "#rooted-first": ["/src/b.js", "./src/a.js"],
            "#backslash": { "node": "./src\\..\\src\\a.js", "default": "./src/a.js" },
            "#modules": { "node": "./NODE_MODULES/a.js", "default": "./src/a.js" },
            "#versioned": { "types@>=5": "./src/t.d.ts", "default": "./dist/a.js" },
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
            ("#env", "src/a.js"),
            ("#only", "src/browser.js"),
            ("#other", "src/browser.js"),
            ("#built", "src/a.js"),
            ("#declared", "src/a.js src/t.d.ts"),
            // The source stands in for its build output.
            ("#compiled", "src/c.ts"),
            ("#ambient", "src/t.d.ts"),
            ("#next", "src/a.js"),
            // Node stops at `import`, so the `null` after it blocks nothing.
            ("#ended", "src/a.js"),
            ("#native", ""),
            ("#list", "src/a.js"),
            ("#dep-first", ""),
            ("#list-null", "src/a.js"),
            // Node refuses these two, and an array goes on to its next target.
            ("#url-first", "src/a.js"),
            ("#rooted-first", "src/a.js"),
            ("#backslash", ""),
            ("#modules", ""),
            ("#versioned", "src/t.d.ts"),
            ("#emitted", "src/c.ts"),
            ("#bare", "src/c.ts"),
            // Node loads no directory through `imports`.
            ("#dir", ""),
        ],
    );
}

#[test]
fn a_target_nested_too_deep_leaves_the_other_keys_alone() {
    let deep = format!("{}\"./a.ts\"{}", "[".repeat(200), "]".repeat(200));
    check(
        &format!(r##"{{ "imports": {{ "#deep": {deep}, "#a": [[["./a.ts"]]] }} }}"##),
        &["a.ts"],
        &[("#deep", ""), ("#a", "a.ts")],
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
