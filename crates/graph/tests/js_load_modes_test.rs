//! `package.json` `imports` and `exports` follow Node for each way a file loads
//! a module, and keep the type declarations beside what runs.

use codesage_graph::{
    DescribeOptions, describe, file_import_pairs, find_references, full_index, impact_analysis,
    list_dependencies,
};
use codesage_protocol::{
    DescribeDetail, FindReferencesRequest, ImpactRequest, ImpactTarget, ReferenceKind,
};
use codesage_storage::Database;
use std::path::Path;

const IMPORT: usize = 0;
const REQUIRE: usize = 1;

/// Each key with its target, and the files an `import` and a `require` of it
/// lead to. A code file stays the one Node loads beside a source or declaration
/// file of its name, which TypeScript reads when no `types` says otherwise.
const TARGETS: &[(&str, &str, [&str; 2])] = &[
    (
        "pair",
        r#"{ "types": "./lib.d.ts", "default": "./lib.js" }"#,
        ["lib.d.ts lib.js", "lib.d.ts lib.js"],
    ),
    (
        "late-types",
        r#"{ "default": "./only.js", "types": "./lib.d.ts" }"#,
        ["lib.d.ts only.js", "lib.d.ts only.js"],
    ),
    (
        "source",
        r#""./lib.js""#,
        ["lib.js lib.ts", "lib.js lib.ts"],
    ),
    (
        "declared",
        r#""./decl.js""#,
        ["decl.d.ts decl.js", "decl.d.ts decl.js"],
    ),
    (
        "mode",
        r#"{ "require": "./cjs.cjs", "import": "./esm.js" }"#,
        ["esm.js esm.ts", "cjs.cjs cjs.cts"],
    ),
    (
        "nested",
        r#"{ "import": { "types": "./esm.d.mts", "default": "./esm.js" },
             "require": { "types": "./cjs.d.cts", "default": "./cjs.cjs" } }"#,
        ["esm.d.mts esm.js", "cjs.cjs cjs.d.cts"],
    ),
    (
        "mjs",
        r#""./mod.mjs""#,
        ["mod.d.mts mod.mjs", "mod.d.mts mod.mjs"],
    ),
    (
        "old",
        r#""./old.cjs""#,
        ["old.cjs old.d.cts", "old.cjs old.d.cts"],
    ),
    ("esm", r#"{ "import": "./esm.js" }"#, ["esm.js esm.ts", ""]),
    (
        "cjs",
        r#"{ "require": "./cjs.cjs" }"#,
        ["", "cjs.cjs cjs.cts"],
    ),
    (
        "types",
        r#"{ "types": "./lib.d.ts" }"#,
        ["lib.d.ts", "lib.d.ts"],
    ),
    (
        "order",
        r#"{ "default": "./cjs.cjs", "import": "./esm.js" }"#,
        ["cjs.cjs cjs.cts", "cjs.cjs cjs.cts"],
    ),
    (
        "addons",
        r#"{ "node-addons": "./esm.js", "default": "./cjs.cjs" }"#,
        ["esm.js esm.ts", "esm.js esm.ts"],
    ),
    (
        "null",
        r#"{ "node": null, "default": "./esm.js" }"#,
        ["", ""],
    ),
    (
        "null-mode",
        r#"{ "require": null, "default": "./esm.js" }"#,
        ["esm.js esm.ts", ""],
    ),
    (
        "null-types",
        r#"{ "types": null, "default": "./lib.js" }"#,
        ["lib.js", "lib.js"],
    ),
    (
        "null-inside",
        r#"{ "node": { "import": null }, "default": "./cjs.cjs" }"#,
        ["", "cjs.cjs cjs.cts"],
    ),
    (
        "refused",
        r#"{ "node": "../esm.js", "default": "./cjs.cjs" }"#,
        ["", ""],
    ),
    (
        "list",
        r#"[null, "../a.js", "./esm.js"]"#,
        ["esm.js esm.ts", "esm.js esm.ts"],
    ),
    (
        "list-null",
        r#"{ "node": [{ "worker": "./a.js" }, null], "default": "./cjs.cjs" }"#,
        ["", ""],
    ),
    (
        "list-none",
        r#"{ "node": [{ "worker": "./a.js" }], "default": "./cjs.cjs" }"#,
        ["cjs.cjs cjs.cts", "cjs.cjs cjs.cts"],
    ),
    (
        "list-empty",
        r#"{ "node": [], "default": "./cjs.cjs" }"#,
        ["", ""],
    ),
    ("dir", r#""./sub/""#, ["", ""]),
    ("dir-bare", r#""./sub""#, ["", ""]),
    (
        "dir-bare-node",
        r#"{ "source": "./only.js", "node": "./sub", "default": "./esm.js" }"#,
        ["", ""],
    ),
    ("dir-empty", r#"["./bare/", "./esm.js"]"#, ["", ""]),
    ("dir-bare-empty", r#"["./bare", "./esm.js"]"#, ["", ""]),
    ("dir-gone", r#"["./gone/", "./esm.js"]"#, ["", ""]),
    ("dir-deep", r#"["./deep", "./esm.js"]"#, ["", ""]),
    ("dir-dot", r#"["./dot.js", "./esm.js"]"#, ["", ""]),
    ("dir-first", r#"["./sub/", "./esm.js"]"#, ["", ""]),
    (
        "dir-node",
        r#"{ "node": "./sub/", "default": "./esm.js" }"#,
        ["", ""],
    ),
    ("a:b", r#""./esm.js""#, ["esm.js esm.ts", "esm.js esm.ts"]),
];

/// Node 22.10 and later match `module-sync`; the table is theirs.
const MODULE_SYNC: (&str, &str, [&str; 2]) = (
    "sync",
    r#"{ "module-sync": "./esm.js", "default": "./cjs.cjs" }"#,
    ["esm.js esm.ts", "esm.js esm.ts"],
);

const FILES: &[(&str, &str)] = &[
    ("lib.js", "export const v = 'lib.js';\n"),
    ("lib.ts", "export const v = 'lib.ts';\n"),
    ("lib.d.ts", "export const v: string;\n"),
    ("only.js", "export const v = 'only.js';\n"),
    ("decl.js", "export const v = 'decl.js';\n"),
    ("decl.d.ts", "export const v: string;\n"),
    ("esm.js", "export const v = 'esm.js';\n"),
    ("esm.ts", "export const v = 'esm.ts';\n"),
    ("esm.d.mts", "export const v: string;\n"),
    ("cjs.cjs", "exports.v = 'cjs.cjs';\n"),
    ("cjs.cts", "export const v = 'cjs.cts';\n"),
    ("cjs.d.cts", "export const v: string;\n"),
    ("mod.mjs", "export const v = 'mod.mjs';\n"),
    ("mod.d.mts", "export const v: string;\n"),
    ("old.cjs", "exports.v = 'old.cjs';\n"),
    ("old.d.cts", "export const v: string;\n"),
    ("bare/x.js", "export const v = 'bare/x.js';\n"),
    ("deep/er/x.js", "export const v = 'deep/er/x.js';\n"),
    // Files that a directory target must not fall back to.
    ("dot.js/x.js", "export const v = 'dot.js/x.js';\n"),
    ("dot.ts", "export const v = 'dot.ts';\n"),
    ("sub.js", "export const v = 'sub.js';\n"),
    ("sub/index.js", "export const v = 'sub/index.js';\n"),
];

/// One statement per way to load a module, the extension of a file that may
/// hold it, and the mode Node loads it in.
const LOADS: &[(&str, &str, usize)] = &[
    (
        "mjs",
        "import { v } from 'SPEC';\nexport const w = v;\n",
        IMPORT,
    ),
    ("mjs", "export { v } from 'SPEC';\n", IMPORT),
    (
        "cjs",
        "const { v } = require('SPEC');\nexports.w = v;\n",
        REQUIRE,
    ),
    (
        "ts",
        "import { v } from 'SPEC';\nexport const w = v;\n",
        IMPORT,
    ),
    (
        "ts",
        "import m = require('SPEC');\nexport const w = m.v;\n",
        REQUIRE,
    ),
    // TypeScript emits `require` for it.
    (
        "cts",
        "import { v } from 'SPEC';\nexport const w = v;\n",
        REQUIRE,
    ),
];

/// Every key both as `#key` of the root package and as `lib/key` of a
/// workspace package.
fn specifiers() -> impl Iterator<Item = (String, &'static str, [&'static str; 2])> {
    TARGETS
        .iter()
        .chain([&MODULE_SYNC])
        .flat_map(|(key, _, files)| {
            [
                (format!("#{key}"), "", *files),
                (format!("lib/{key}"), "packages/lib/", *files),
            ]
        })
}

fn write(root: &Path, path: &str, source: &str) {
    let full = root.join(path);
    std::fs::create_dir_all(full.parent().unwrap()).unwrap();
    std::fs::write(full, source).unwrap();
}

fn project() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let entries = |prefix: &str| {
        TARGETS
            .iter()
            .chain([&MODULE_SYNC])
            .map(|(key, target, _)| format!("\"{prefix}{key}\": {target}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    write(
        root,
        "package.json",
        &format!(
            r#"{{ "type": "module", "workspaces": ["packages/*"], "imports": {{ {} }} }}"#,
            entries("#")
        ),
    );
    write(
        root,
        "packages/lib/package.json",
        &format!(
            r#"{{ "name": "lib", "type": "module", "exports": {{ {} }} }}"#,
            entries("./")
        ),
    );
    for (path, source) in FILES {
        write(root, path, source);
        write(root, &format!("packages/lib/{path}"), source);
    }
    dir
}

fn is_code(file: &str) -> bool {
    [".js", ".mjs", ".cjs"]
        .iter()
        .any(|ext| file.ends_with(ext))
}

fn importer(spec: usize, load: usize) -> String {
    format!("in/{spec}_{load}.{}", LOADS[load].0)
}

#[test]
fn each_load_mode_takes_its_own_target_beside_the_types() {
    let dir = project();
    for (i, (spec, _, _)) in specifiers().enumerate() {
        for (j, (_, source, _)) in LOADS.iter().enumerate() {
            write(dir.path(), &importer(i, j), &source.replace("SPEC", &spec));
        }
    }
    let db = Database::open_in_memory().unwrap();
    full_index(dir.path(), &db, &[], false).unwrap();
    let eager = file_import_pairs(&db).unwrap().eager;
    for (i, (spec, at, files)) in specifiers().enumerate() {
        for (j, (_, source, mode)) in LOADS.iter().enumerate() {
            let want: Vec<String> = files[*mode]
                .split_whitespace()
                .map(|file| format!("file:{at}{file}"))
                .collect();
            let entry = list_dependencies(&db, &importer(i, j)).unwrap();
            assert_eq!(entry.imports, want, "{spec}: {source}");

            // Only the file that runs takes part in cycles.
            let loaded: Vec<&str> = eager
                .iter()
                .filter(|(from, _)| *from == importer(i, j))
                .map(|(_, to)| to.as_str())
                .collect();
            let runs: Vec<&str> = want
                .iter()
                .filter_map(|file| file.strip_prefix("file:"))
                .filter(|file| is_code(file))
                .collect();
            assert_eq!(loaded, runs, "{spec}: {source}");
        }
    }

    // The other queries follow both edges.
    let user = importer(0, 0);
    for path in ["lib.js", "lib.d.ts"] {
        let imported_by = list_dependencies(&db, path).unwrap().imported_by;
        assert!(imported_by.contains(&user), "{path}: {imported_by:?}");
        let target = ImpactTarget::File { path: path.into() };
        let affected = impact_analysis(
            &db,
            &ImpactRequest {
                target,
                depth: 1,
                source_only: false,
            },
        )
        .unwrap();
        assert!(affected.iter().any(|a| a.file_path == user), "{path}");
    }
}

#[test]
fn a_file_that_loads_a_module_both_ways_keeps_both_targets() {
    let dir = project();
    let source = "import { v } from '#mode';\n\
                  import { createRequire } from 'node:module';\n\
                  const require = createRequire(import.meta.url);\n\
                  export const w = [v, require('#mode').v];\n\
                  export * from '#pair';\n\
                  require('#pair');\n";
    write(dir.path(), "both.mjs", source);
    let db = Database::open_in_memory().unwrap();
    full_index(dir.path(), &db, &[], false).unwrap();
    assert_eq!(
        list_dependencies(&db, "both.mjs").unwrap().imports,
        [
            "file:cjs.cjs",
            "file:cjs.cts",
            "file:esm.js",
            "file:esm.ts",
            "file:lib.d.ts",
            "file:lib.js"
        ]
    );

    // Both statements load `lib.js`.
    let affected = impact_analysis(
        &db,
        &ImpactRequest {
            target: ImpactTarget::File {
                path: "lib.js".into(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .unwrap();
    let lines: Vec<u32> = affected
        .iter()
        .flat_map(|entry| &entry.reasons)
        .filter(|reason| reason.via_symbol == "#pair")
        .map(|reason| reason.line)
        .collect();
    assert_eq!(lines, [5, 6]);
}

/// The code target sorts after its types, and a source file of its name with
/// the same export stands beside it.
#[test]
fn every_query_follows_the_code_target_as_well_as_the_types() {
    let dir = tempfile::tempdir().unwrap();
    for (path, source) in [
        (
            "package.json",
            r##"{ "imports": { "#lib": { "types": "./api.d.ts", "default": "./lib.js" } } }"##,
        ),
        ("api.d.ts", "export declare const v: number;\n"),
        ("lib.js", "export function used() { return 1; }\n"),
        ("lib.ts", "export function used() { return 2; }\n"),
        ("lib.d.ts", "export declare const v: number;\n"),
        ("side.js", "import '#lib';\n"),
        ("side.ts", "import '#lib';\n"),
        (
            "main.js",
            "import * as lib from '#lib';\nexport const w = lib.used();\n",
        ),
        (
            "main.ts",
            "import * as lib from '#lib';\nexport const w = lib.used();\n",
        ),
    ] {
        write(dir.path(), path, source);
    }
    let db = Database::open_in_memory().unwrap();
    full_index(dir.path(), &db, &[], false).unwrap();
    let both = ["file:api.d.ts", "file:lib.js"];
    let importers = ["main.js", "main.ts", "side.js", "side.ts"];
    for side in ["side.js", "side.ts"] {
        assert_eq!(list_dependencies(&db, side).unwrap().imports, both);
        let options = DescribeOptions {
            detail: DescribeDetail::Full,
            sections: Some(vec!["dependencies".into()]),
            ..Default::default()
        };
        let card = describe(dir.path(), &db, side, &options).unwrap();
        let card = serde_json::to_value(&card).unwrap().to_string();
        assert!(
            card.contains(r#""top_internal":["file:api.d.ts","file:lib.js"]"#),
            "{card}"
        );
    }
    let eager = file_import_pairs(&db).unwrap().eager;
    assert_eq!(
        eager,
        importers.map(|from| (from.to_string(), "lib.js".to_string()))
    );
    for (path, loaded) in [
        ("api.d.ts", true),
        ("lib.js", true),
        ("lib.ts", false),
        ("lib.d.ts", false),
    ] {
        let expected: &[&str] = if loaded { &importers } else { &[] };
        let imported_by = list_dependencies(&db, path).unwrap().imported_by;
        assert_eq!(imported_by, expected, "{path}");
        let target = ImpactTarget::File { path: path.into() };
        let affected = impact_analysis(
            &db,
            &ImpactRequest {
                target,
                depth: 1,
                source_only: false,
            },
        )
        .unwrap();
        for side in ["side.js", "side.ts"] {
            assert_eq!(
                affected.iter().any(|a| a.file_path == side),
                loaded,
                "{path}"
            );
        }
    }
    let calls = find_references(
        &db,
        &FindReferencesRequest {
            symbol_name: "used".into(),
            kind: Some(ReferenceKind::Call),
        },
    )
    .unwrap()
    .results;
    assert_eq!(calls.len(), 2);
    for call in calls {
        assert_eq!(call.to.as_deref(), Some("sym:lib.js#used"), "{call:?}");
    }
}

/// Node loads no target without an extension, so it takes the file that the
/// importer's relative specifiers take.
#[test]
fn a_target_without_an_extension_follows_the_importers_order() {
    let dir = tempfile::tempdir().unwrap();
    for (path, source) in [
        ("package.json", r##"{ "imports": { "#p/*": "./*" } }"##),
        ("a.js", "export const v = 1;\n"),
        ("a.ts", "export const v = 1;\n"),
        ("from.js", "import '#p/a';\n"),
        ("from.ts", "import '#p/a';\n"),
    ] {
        write(dir.path(), path, source);
    }
    let db = Database::open_in_memory().unwrap();
    full_index(dir.path(), &db, &[], false).unwrap();
    let pair = |from: &str, to: &str| (from.to_string(), to.to_string());
    assert_eq!(
        file_import_pairs(&db).unwrap().eager,
        [pair("from.js", "a.js"), pair("from.ts", "a.ts")]
    );
}

/// Declarations beside a named file leave a relative or aliased import of it
/// alone; only a package target leads to both.
#[test]
fn declarations_beside_a_named_file_leave_its_import_alone() {
    let dir = tempfile::tempdir().unwrap();
    let files = [
        ("a.mjs", "a.d.mts"),
        ("b.cjs", "b.d.cts"),
        ("c.jsx", "c.d.ts"),
    ];
    for (code, types) in files {
        write(dir.path(), code, "export const v = 1;\n");
        write(dir.path(), types, "export declare const v: number;\n");
    }
    write(
        dir.path(),
        "tsconfig.json",
        r#"{ "compilerOptions": { "allowJs": true, "paths": { "@/*": ["./*"] } } }"#,
    );
    write(
        dir.path(),
        "package.json",
        r##"{ "imports": { "#p/*": "./*" } }"##,
    );
    let importers = ["js", "mjs", "ts", "mts"];
    for (i, (code, _)) in files.iter().enumerate() {
        for ext in importers {
            for (form, prefix) in [("relative", "./"), ("alias", "@/"), ("package", "#p/")] {
                write(
                    dir.path(),
                    &format!("{form}{i}.{ext}"),
                    &format!("import '{prefix}{code}';\n"),
                );
            }
        }
    }
    let db = Database::open_in_memory().unwrap();
    full_index(dir.path(), &db, &[], false).unwrap();
    for (i, (code, types)) in files.iter().enumerate() {
        for ext in importers {
            for form in ["relative", "alias"] {
                let importer = format!("{form}{i}.{ext}");
                let entry = list_dependencies(&db, &importer).unwrap();
                assert_eq!(entry.imports, [format!("file:{code}")], "{importer}");
            }
            let importer = format!("package{i}.{ext}");
            let entry = list_dependencies(&db, &importer).unwrap();
            let mut both = [format!("file:{code}"), format!("file:{types}")];
            both.sort();
            assert_eq!(entry.imports, both, "{importer}");
        }
    }
}

/// A source that only gives types loads nothing, so an import back from it
/// closes no cycle. It stands for code that isn't indexed.
#[test]
fn a_types_only_source_closes_no_cycle() {
    for (target, code, runs) in [
        (r#""./lib.js""#, true, false),
        (r#""./lib.js""#, false, true),
        (
            r#"{ "types": "./lib.ts", "default": "./lib.js" }"#,
            true,
            false,
        ),
        (
            r#"{ "types": "./lib.ts", "default": "./dist/lib.js" }"#,
            true,
            true,
        ),
        (r#"{ "types": "./lib.ts", "default": null }"#, true, false),
        (
            r#"{ "types": "./lib.ts", "default": "./sub" }"#,
            true,
            false,
        ),
        (r#"{ "types": "./lib.ts" }"#, true, false),
    ] {
        let dir = tempfile::tempdir().unwrap();
        for at in ["", "packages/lib/"] {
            write(
                dir.path(),
                &format!("{at}lib.ts"),
                "import '#main';\nexport const v = 1;\n",
            );
            write(dir.path(), &format!("{at}sub/x.js"), "export {};\n");
            if code {
                write(dir.path(), &format!("{at}lib.js"), "export const v = 1;\n");
            }
        }
        write(
            dir.path(),
            "package.json",
            &format!(
                r##"{{ "workspaces": ["packages/*"], "imports": {{ "#lib": {target}, "#main": "./main.mts",
                    "#declared": {{ "types": "./lib.d.ts", "default": "./dist/lib.js" }} }} }}"##
            ),
        );
        write(dir.path(), "lib.d.ts", "export const v: number;\n");
        write(
            dir.path(),
            "packages/lib/package.json",
            &format!(
                r##"{{ "name": "lib", "imports": {{ "#main": "./main.mts" }}, "exports": {target} }}"##
            ),
        );
        write(
            dir.path(),
            "main.mts",
            "import { v } from '#lib';\nimport { v as w } from 'lib';\n\
             import '#declared';\nexport const x = v + w;\n",
        );
        let db = Database::open_in_memory().unwrap();
        full_index(dir.path(), &db, &[], false).unwrap();
        let imports = list_dependencies(&db, "main.mts").unwrap().imports;
        let eager = file_import_pairs(&db).unwrap().eager;
        let mappings = db.js_import_mappings().unwrap();
        for (spec, lib, runs) in [
            ("#lib", "lib.ts", runs),
            ("lib", "packages/lib/lib.ts", runs),
            ("#declared", "lib.d.ts", false),
        ] {
            assert!(imports.contains(&format!("file:{lib}")), "{target}: {lib}");
            let mapped = mappings.get("main.mts", spec).unwrap();
            let file = mapped
                .iter()
                .find(|mapping| mapping.specifier == format!("./{lib}"));
            let loads = file.unwrap().file_for.unwrap();
            assert_eq!(
                (loads.runs.imported, loads.types.imported),
                (runs, !runs),
                "{target}: {lib}"
            );
            assert_eq!(
                eager.contains(&("main.mts".to_string(), lib.to_string())),
                runs,
                "{target}: {lib}"
            );
        }
    }
}

/// A lazy load of one target leaves the other's edge as it is.
#[test]
fn each_edge_keeps_the_load_and_laziness_of_its_own_statement() {
    let dir = project();
    let head = "import { createRequire } from 'node:module';\n\
                const require = createRequire(import.meta.url);\n";
    for (at, key) in [("", "#mode"), ("packages/lib/", "lib/mode")] {
        for (name, source, eager, lazy) in [
            (
                "late-require.mjs",
                "import { v } from 'KEY';\nexport const f = () => require('KEY').v + v;\n",
                "esm.js",
                "cjs.cjs",
            ),
            (
                "type-import.mts",
                "import type { v } from 'KEY';\nexport const m: { v: typeof v } = require('KEY');\n",
                "cjs.cjs",
                "esm.js",
            ),
        ] {
            let name = format!(
                "{}{name}",
                if at.is_empty() {
                    "imports-"
                } else {
                    "exports-"
                }
            );
            write(
                dir.path(),
                &name,
                &format!("{head}{}", source.replace("KEY", key)),
            );
            let db = Database::open_in_memory().unwrap();
            full_index(dir.path(), &db, &[], false).unwrap();
            let pairs = file_import_pairs(&db).unwrap();
            let of = |pairs: &[(String, String)]| -> Vec<String> {
                pairs
                    .iter()
                    .filter(|(from, _)| *from == name)
                    .map(|(_, to)| to.clone())
                    .filter(|to| to.ends_with("js"))
                    .collect()
            };
            assert_eq!(of(&pairs.eager), [format!("{at}{eager}")], "{name}");
            assert_eq!(of(&pairs.lazy_only), [format!("{at}{lazy}")], "{name}");

            // Each target's impact names the line that loads it.
            for (file, line) in [("esm.js", 3), ("cjs.cjs", 4)] {
                let target = ImpactTarget::File {
                    path: format!("{at}{file}"),
                };
                let affected = impact_analysis(
                    &db,
                    &ImpactRequest {
                        target,
                        depth: 1,
                        source_only: false,
                    },
                )
                .unwrap();
                let lines: Vec<u32> = affected
                    .iter()
                    .filter(|entry| entry.file_path == name)
                    .flat_map(|entry| &entry.reasons)
                    .filter(|reason| reason.via_symbol == key)
                    .map(|reason| reason.line)
                    .collect();
                assert_eq!(lines, [line], "{name} {file}");
            }
        }
    }
}

/// The JavaScript files of the table above are what Node loads. Skipped
/// where `node` isn't installed.
#[test]
fn node_loads_the_same_files() {
    let dir = project();
    std::fs::create_dir(dir.path().join("node_modules")).unwrap();
    std::os::unix::fs::symlink("../packages/lib", dir.path().join("node_modules/lib")).unwrap();
    write(
        dir.path(),
        "probe.mjs",
        "import { createRequire } from 'node:module';\n\
         import { basename } from 'node:path';\n\
         const require = createRequire(import.meta.url);\n\
         console.log(process.features.require_module ? 'sync' : 'no-sync');\n\
         for (const spec of process.argv.slice(2)) {\n\
           const imported = await import(spec).then(m => m.v, () => '');\n\
           let required = '';\n\
           try { required = basename(require.resolve(spec)); } catch {}\n\
           console.log(`${spec}|${imported}|${required}`);\n\
         }\n",
    );
    let Ok(output) = std::process::Command::new("node")
        .arg("probe.mjs")
        .args(specifiers().map(|(spec, _, _)| spec))
        .current_dir(dir.path())
        .output()
    else {
        eprintln!("node not found; skipping the comparison");
        return;
    };
    let stdout = String::from_utf8(output.stdout).unwrap();
    let mut lines = stdout.lines();
    let sync = lines.next() == Some("sync");
    let runs = |files: &str| {
        files
            .split_whitespace()
            .filter(|file| is_code(file))
            .collect::<String>()
    };
    let want: Vec<String> = specifiers()
        .filter(|(spec, _, _)| sync || !spec.ends_with(MODULE_SYNC.0))
        .map(|(spec, _, files)| format!("{spec}|{}|{}", runs(files[IMPORT]), runs(files[REQUIRE])))
        .collect();
    let got: Vec<&str> = lines
        .filter(|line| sync || !line.contains(MODULE_SYNC.0))
        .collect();
    assert_eq!(got, want, "{}", String::from_utf8_lossy(&output.stderr));
}
