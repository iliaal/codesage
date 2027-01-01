//! The paths of a package lead to the file Node reads for them: targets are
//! URLs, a directory has its own `package.json`, and one is seen on disk even
//! where no file in it is indexed.

use codesage_graph::{
    full_index, incremental_index, index_files, list_dependencies, remove_files_with_source,
};
use codesage_parser::discover::content_hash;
use codesage_protocol::{FileInfo, Language};
use codesage_storage::Database;
use std::path::Path;

fn write(root: &Path, path: &str, source: &str) {
    let full = root.join(path);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(full, source).unwrap();
}

/// A workspace with the packages `files` lie in, below `p/`, and an importer
/// `app/i<n>.mjs` and `app/r<n>.cjs` for each specifier.
fn index_packages(files: &[(&str, &str)], specifiers: &[&str]) -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "package.json", r#"{ "workspaces": ["p/*"] }"#);
    for (path, source) in files {
        write(dir.path(), &format!("p/{path}"), source);
    }
    for (n, spec) in specifiers.iter().enumerate() {
        let [import, require] = [
            format!("import '{spec}';\n"),
            format!("require('{spec}');\n"),
        ];
        write(dir.path(), &format!("app/i{n}.mjs"), &import);
        write(dir.path(), &format!("app/r{n}.cjs"), &require);
    }
    let db = Database::open_in_memory().unwrap();
    full_index(dir.path(), &db, &[], false).unwrap();
    (dir, db)
}

/// The files an importer leads to, below `p/<package>/`, separated by spaces.
/// A handle writes a `#` as `%23` and a `%` as `%25`.
fn leads_to(db: &Database, importer: &str) -> String {
    let imports = list_dependencies(db, importer).unwrap().imports;
    let short = |file: &String| {
        file.splitn(3, '/')
            .nth(2)
            .unwrap_or(file)
            .replace("%23", "#")
            .replace("%25", "%")
    };
    imports.iter().map(short).collect::<Vec<_>>().join(" ")
}

/// Each specifier with the files an `import` and a `require` of it lead to.
fn check(files: &[(&str, &str)], cases: &[(&str, [&str; 2])]) {
    let specifiers: Vec<&str> = cases.iter().map(|(spec, _)| *spec).collect();
    let (_dir, db) = index_packages(files, &specifiers);
    for (n, (spec, files)) in cases.iter().enumerate() {
        for (importer, file) in [format!("app/i{n}.mjs"), format!("app/r{n}.cjs")]
            .iter()
            .zip(files)
        {
            assert_eq!(leads_to(&db, importer), *file, "{spec} in {importer}");
        }
    }
}

#[test]
fn targets_are_read_as_urls() {
    let targets = [
        ("escape", "./%61.js", "a.js"),
        ("space", "./x%20y.js", "x y.js"),
        ("bare-space", "./x y.js", "x y.js"),
        ("twice", "./x%2520y.js", "x%20y.js"),
        ("utf8", "./%C3%BC.js", "ü.js"),
        ("query", "./a.js?v=1", "a.js"),
        ("empty-query", "./a.js?", "a.js"),
        ("fragment", "./a.js#x", "a.js"),
        ("hash", "./h%231.js", "h#1.js"),
        ("trailing", "./a.js ", "a.js"),
        ("tab", "./a\\t.js", "a.js"),
        ("backslash", r"./sub\\x.js", "sub/x.js"),
        ("no-escape", "./100%.js", ""),
        ("not-text", "./%ff.js", ""),
        ("nul", "./a.js%00", ""),
        ("slash", "./sub%2Fx.js", ""),
        ("slash-back", "./sub%5cx.js", ""),
        ("up", "./sub/%2E%2e/a.js", ""),
        ("here", "./%2e/a.js", ""),
        ("modules", "./%6eode_modules/a.js", ""),
    ];
    let mut exports: Vec<String> = targets
        .iter()
        .map(|(key, target, _)| format!(r#""./{key}": "{target}""#))
        .collect();
    exports.extend(
        [
            r#""./star/*": "./*.js""#,
            r#""./list-url": ["./%2e/a.js", "./b.js"]"#,
            r#""./list-slash": ["./sub%2Fx.js", "./b.js"]"#,
            r#""./typed": { "types": "./t%20s.d.ts", "default": "./x%20y.js" }"#,
        ]
        .map(String::from),
    );
    let manifest = format!(
        r#"{{ "name": "a", "exports": {{ {} }} }}"#,
        exports.join(", ")
    );
    let mut files = vec![("a/package.json", manifest.as_str())];
    files.extend(
        [
            "a/a.js",
            "a/b.js",
            "a/x y.js",
            "a/x%20y.js",
            "a/t%20s.d.ts",
            "a/t s.d.ts",
            "a/ü.js",
            "a/h#1.js",
            "a/sub/x.js",
            "a/node_modules.js",
        ]
        .map(|file| (file, "")),
    );
    let specifiers: Vec<String> = targets.iter().map(|(key, ..)| format!("a/{key}")).collect();
    let mut cases: Vec<(&str, [&str; 2])> = specifiers
        .iter()
        .zip(&targets)
        .map(|(spec, (_, _, file))| (spec.as_str(), [*file; 2]))
        .collect();
    cases.extend([
        // So is the text `*` stands for.
        ("a/star/x%20y", ["x y.js"; 2]),
        ("a/star/%61", ["a.js"; 2]),
        ("a/star/sub%2Fx", [""; 2]),
        ("a/star/%2e%2e/a", [""; 2]),
        // An array goes on after a target Node refuses, not after a path it
        // can't read.
        ("a/list-url", ["b.js"; 2]),
        ("a/list-slash", [""; 2]),
        // TypeScript takes a target as it stands.
        ("a/typed", ["t%20s.d.ts x y.js"; 2]),
    ]);
    check(&files, &cases);
}

#[test]
fn a_package_without_exports_reads_an_import_as_a_url_and_a_require_as_a_path() {
    check(
        &[
            ("a/package.json", r#"{ "name": "a" }"#),
            ("a/x y.js", ""),
            ("a/x%20y.js", ""),
            // TypeScript takes the path as it stands either way.
            ("a/x%20y.ts", ""),
            ("a/a.js", ""),
            ("a/sub/x.js", ""),
        ],
        &[
            ("a/x%20y.js", ["x y.js x%20y.ts", "x%20y.js x%20y.ts"]),
            ("a/x y.js", ["x y.js", "x y.js"]),
            ("a/a.js?raw", ["a.js", ""]),
            ("a/%61.js", ["a.js", ""]),
            ("a/sub%2Fx.js", ["", ""]),
        ],
    );
}

#[test]
fn a_directory_is_entered_through_its_own_package_json() {
    check(
        &[
            ("a/package.json", r#"{ "name": "a" }"#),
            ("a/sub/package.json", r#"{ "main": "./run.js" }"#),
            ("a/sub/run.js", ""),
            ("a/sub/index.js", ""),
            ("a/out/package.json", r#"{ "main": "../sub/run" }"#),
            ("a/out/index.js", ""),
            // No file in it is indexed.
            ("a/proxy/package.json", r#"{ "main": "../sub/run.js" }"#),
            (
                "a/shut/package.json",
                r#"{ "exports": "./x.js", "main": "run.js" }"#,
            ),
            ("a/shut/run.js", ""),
            ("a/shut/x.js", ""),
            ("a/gone/package.json", r#"{ "main": "./gone.js" }"#),
            ("a/gone/index.js", ""),
            ("a/blank/package.json", r#"{ "main": "", "types": "" }"#),
            ("a/blank/index.js", ""),
            ("a/blank.js", ""),
            ("a/file/package.json", r#"{ "main": "./run.js" }"#),
            ("a/file/run.js", ""),
            ("a/file.js", ""),
            ("a/self/package.json", r#"{ "main": "." }"#),
            ("a/self/index.js", ""),
            (
                "a/typed/package.json",
                r#"{ "main": "./run.js", "types": "./t.d.ts" }"#,
            ),
            ("a/typed/run.js", ""),
            ("a/typed/t.d.ts", ""),
            ("a/typed/index.ts", ""),
            (
                "a/beside/package.json",
                r#"{ "main": "./run.js", "types": "./t.d.ts" }"#,
            ),
            ("a/beside/run.js", ""),
            ("a/beside/t.d.ts", ""),
            ("a/beside.d.ts", ""),
            ("a/other/package.json", r#"{ "main": "./gone.js" }"#),
            ("a/other.mjs", ""),
            ("a/esm/package.json", r#"{ "module": "./esm.js" }"#),
            ("a/esm/esm.js", ""),
            ("b/package.json", r#"{ "name": "b", "main": "./lib/" }"#),
            ("b/lib.js", ""),
            ("b/lib/index.js", ""),
            ("b/index.js", ""),
            ("c/package.json", r#"{ "name": "c", "main": "./lib" }"#),
            ("c/lib/package.json", r#"{ "main": "./run.js" }"#),
            ("c/lib/run.js", ""),
            ("c/lib/index.js", ""),
            (
                "d/package.json",
                r#"{ "name": "d", "exports": { "./*": "./*" } }"#,
            ),
            ("d/sub/package.json", r#"{ "main": "./run.js" }"#),
            ("d/sub/run.js", ""),
            ("e/package.json", r#"{ "name": "e", "main": "./dir.js" }"#),
            ("e/dir.js/package.json", r#"{ "main": "../run.js" }"#),
            ("e/run.js", ""),
        ],
        &[
            ("a/sub", ["sub/run.js"; 2]),
            ("a/sub/", ["sub/run.js"; 2]),
            ("a/out", ["sub/run.js"; 2]),
            ("a/proxy", ["sub/run.js"; 2]),
            ("a/shut", ["shut/run.js"; 2]),
            ("a/gone", ["gone/index.js"; 2]),
            ("a/blank/", ["blank/index.js"; 2]),
            ("a/file", ["file.js"; 2]),
            ("a/file/", ["file/run.js"; 2]),
            ("a/self/", ["self/index.js"; 2]),
            ("a/typed", ["typed/run.js typed/t.d.ts"; 2]),
            ("a/beside", ["beside.d.ts beside/run.js"; 2]),
            // As bundlers do.
            ("a/esm", ["esm/esm.js"; 2]),
            ("a/other", ["other.mjs"; 2]),
            // `require` drops the `/`.
            ("b", ["lib/index.js", "lib.js"]),
            // A `main` that is a directory has no `package.json` of its own.
            ("c", ["lib/index.js"; 2]),
            // `exports` lead to no directory.
            ("d/sub", [""; 2]),
            // A `main` only looks for the directory, a path in it too.
            ("e", [""; 2]),
            ("e/dir.js", ["run.js"; 2]),
        ],
    );
}

const DOT: &[(&str, &str)] = &[
    (
        "a/package.json",
        r#"{ "name": "a", "exports": "./dot.js" }"#,
    ),
    ("a/dot.ts", ""),
    (
        "b/package.json",
        r#"{ "name": "b", "exports": ["./lib", "./x.js"] }"#,
    ),
    ("b/lib.js", ""),
    ("b/x.js", ""),
    ("c/package.json", r#"{ "name": "c", "main": "./dot.js" }"#),
    ("c/dot.ts", ""),
    ("c/index.js", ""),
];

#[test]
fn a_directory_without_indexed_files_ends_the_search() {
    check(
        DOT,
        &[
            ("a", ["dot.ts"; 2]),
            ("b", ["lib.js"; 2]),
            ("c", ["dot.ts index.js"; 2]),
            ("c/dot.js", ["dot.ts"; 2]),
        ],
    );
    let mut files = DOT.to_vec();
    files.extend([
        ("a/dot.js/readme.md", "x"),
        ("b/lib/style.css", "x"),
        ("c/dot.js/readme.md", "x"),
    ]);
    check(
        &files,
        &[
            ("a", [""; 2]),
            ("b", [""; 2]),
            ("c", ["dot.ts index.js"; 2]),
            ("c/dot.js", [""; 2]),
        ],
    );
}

/// Nothing tells a pass of these, so it looks again at each path it asked for.
#[test]
fn an_incremental_pass_sees_directories_and_manifests_change() {
    let mut files = DOT.to_vec();
    files.extend([
        ("d/package.json", r#"{ "name": "d" }"#),
        ("d/index.js", ""),
        ("d/run.js", ""),
        ("d/walk.js", ""),
    ]);
    let (dir, db) = index_packages(&files, &["a", "d/proxy"]);
    let root = dir.path();
    let now = || ["app/i0.mjs", "app/r1.cjs"].map(|importer| leads_to(&db, importer));
    let pass = || incremental_index(root, &db, &[], false).unwrap();
    assert_eq!(now(), ["dot.ts", ""]);

    write(root, "p/a/dot.js/readme.md", "x");
    write(root, "p/d/proxy/package.json", r#"{ "main": "../run.js" }"#);
    pass();
    assert_eq!(now(), ["", "run.js"]);

    // A pass over one file, or without the project, keeps what it found.
    let source = "export const v = 1;\n";
    write(root, "new.ts", source);
    let info = FileInfo {
        path: "new.ts".into(),
        language: Language::TypeScript,
        content_hash: content_hash(source.as_bytes()),
        is_test: false,
    };
    index_files(root, &db, &[info], false).unwrap();
    assert_eq!(now(), ["", "run.js"]);
    std::fs::remove_file(root.join("new.ts")).unwrap();
    codesage_graph::remove_files(&db, &["new.ts".into()]).unwrap();
    assert_eq!(now(), ["", "run.js"]);

    write(
        root,
        "p/d/proxy/package.json",
        r#"{ "main": "../walk.js" }"#,
    );
    pass();
    assert_eq!(now(), ["", "walk.js"]);

    std::fs::remove_dir_all(root.join("p/a/dot.js")).unwrap();
    std::fs::remove_dir_all(root.join("p/d/proxy")).unwrap();
    pass();
    assert_eq!(now(), ["dot.ts", ""]);
}

/// The last file of a language leaves, and its directory stays on disk.
#[test]
fn an_emptied_directory_is_still_one() {
    let mut files = DOT.to_vec();
    files.push(("a/dot.js/tool.py", "x = 1\n"));
    let (dir, db) = index_packages(&files, &["a"]);
    assert_eq!(leads_to(&db, "app/i0.mjs"), "");
    let tool = "p/a/dot.js/tool.py";
    std::fs::remove_file(dir.path().join(tool)).unwrap();
    remove_files_with_source(dir.path(), &db, &[tool.into()]).unwrap();
    assert_eq!(leads_to(&db, "app/i0.mjs"), "");
}
