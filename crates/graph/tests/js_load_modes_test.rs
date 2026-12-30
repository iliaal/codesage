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

/// Each key with its target, and what an `import` and a `require` of it load.
const TARGETS: &[(&str, &str, [&str; 2])] = &[
    (
        "pair",
        r#"{ "types": "./lib.d.ts", "default": "./lib.js" }"#,
        ["lib.d.ts lib.js", "lib.d.ts lib.js"],
    ),
    (
        "late-types",
        r#"{ "default": "./esm.js", "types": "./lib.d.ts" }"#,
        ["esm.js lib.d.ts", "esm.js lib.d.ts"],
    ),
    // TypeScript reads `lib.d.ts` for `./lib.js`.
    (
        "beside",
        r#""./lib.js""#,
        ["lib.d.ts lib.js", "lib.d.ts lib.js"],
    ),
    (
        "mode",
        r#"{ "require": "./cjs.cjs", "import": "./esm.js" }"#,
        ["esm.js", "cjs.cjs"],
    ),
    (
        "nested",
        r#"{ "import": { "types": "./esm.d.mts", "default": "./esm.js" },
             "require": { "types": "./cjs.d.cts", "default": "./cjs.cjs" } }"#,
        ["esm.d.mts esm.js", "cjs.cjs cjs.d.cts"],
    ),
    ("esm", r#"{ "import": "./esm.js" }"#, ["esm.js", ""]),
    ("cjs", r#"{ "require": "./cjs.cjs" }"#, ["", "cjs.cjs"]),
    (
        "types",
        r#"{ "types": "./lib.d.ts" }"#,
        ["lib.d.ts", "lib.d.ts"],
    ),
    (
        "order",
        r#"{ "default": "./cjs.cjs", "import": "./esm.js" }"#,
        ["cjs.cjs", "cjs.cjs"],
    ),
    (
        "addons",
        r#"{ "node-addons": "./esm.js", "default": "./cjs.cjs" }"#,
        ["esm.js", "esm.js"],
    ),
    (
        "null",
        r#"{ "node": null, "default": "./esm.js" }"#,
        ["", ""],
    ),
    (
        "null-mode",
        r#"{ "require": null, "default": "./esm.js" }"#,
        ["esm.js", ""],
    ),
    (
        "null-types",
        r#"{ "types": null, "default": "./esm.js" }"#,
        ["esm.js", "esm.js"],
    ),
    (
        "null-inside",
        r#"{ "node": { "import": null }, "default": "./cjs.cjs" }"#,
        ["", "cjs.cjs"],
    ),
    (
        "refused",
        r#"{ "node": "../esm.js", "default": "./cjs.cjs" }"#,
        ["", ""],
    ),
    (
        "list",
        r#"[null, "../a.js", "./esm.js"]"#,
        ["esm.js", "esm.js"],
    ),
    (
        "list-null",
        r#"{ "node": [{ "worker": "./a.js" }, null], "default": "./cjs.cjs" }"#,
        ["", ""],
    ),
    (
        "list-none",
        r#"{ "node": [{ "worker": "./a.js" }], "default": "./cjs.cjs" }"#,
        ["cjs.cjs", "cjs.cjs"],
    ),
    (
        "list-empty",
        r#"{ "node": [], "default": "./cjs.cjs" }"#,
        ["", ""],
    ),
    ("a:b", r#""./esm.js""#, ["esm.js", "esm.js"]),
];

/// Node 22.10 and later match `module-sync`; the table is theirs.
const MODULE_SYNC: (&str, &str, [&str; 2]) = (
    "sync",
    r#"{ "module-sync": "./esm.js", "default": "./cjs.cjs" }"#,
    ["esm.js", "esm.js"],
);

const FILES: &[(&str, &str)] = &[
    ("lib.js", "export const v = 'lib.js';\n"),
    ("lib.d.ts", "export const v: string;\n"),
    ("esm.js", "export const v = 'esm.js';\n"),
    ("esm.d.mts", "export const v: string;\n"),
    ("cjs.cjs", "exports.v = 'cjs.cjs';\n"),
    ("cjs.d.cts", "export const v: string;\n"),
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
    for (i, (spec, at, files)) in specifiers().enumerate() {
        for (j, (_, source, mode)) in LOADS.iter().enumerate() {
            let want: Vec<String> = files[*mode]
                .split_whitespace()
                .map(|file| format!("file:{at}{file}"))
                .collect();
            let entry = list_dependencies(&db, &importer(i, j)).unwrap();
            assert_eq!(entry.imports, want, "{spec}: {source}");
        }
    }

    // The other queries follow both edges; only code takes part in cycles.
    let user = importer(0, 0);
    let eager = file_import_pairs(&db).unwrap().eager;
    assert!(eager.contains(&(user.clone(), "lib.js".into())));
    assert!(!eager.iter().any(|(_, to)| to.ends_with("lib.d.ts")));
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
            "file:esm.js",
            "file:lib.d.ts",
            "file:lib.js"
        ]
    );
}

/// The code target sorts after its types, and another file of its name stands
/// beside it.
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
        ("other.js", "export function used() { return 2; }\n"),
        (
            "main.js",
            "import * as lib from '#lib';\nexport const w = lib.used();\n",
        ),
        ("lib.ts", "export const v = 1;\n"),
        ("side.js", "import '#lib';\n"),
    ] {
        write(dir.path(), path, source);
    }
    let db = Database::open_in_memory().unwrap();
    full_index(dir.path(), &db, &[], false).unwrap();
    let both = ["file:api.d.ts", "file:lib.js"];
    assert_eq!(list_dependencies(&db, "side.js").unwrap().imports, both);
    let options = DescribeOptions {
        detail: DescribeDetail::Full,
        sections: Some(vec!["dependencies".into()]),
        ..Default::default()
    };
    let card = describe(dir.path(), &db, "side.js", &options).unwrap();
    let card = serde_json::to_value(&card).unwrap();
    assert!(
        card.to_string()
            .contains(r#""top_internal":["file:api.d.ts","file:lib.js"]"#),
        "{card}"
    );
    for path in ["api.d.ts", "lib.js"] {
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
        assert!(affected.iter().any(|a| a.file_path == "side.js"), "{path}");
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
    assert_eq!(calls[0].to.as_deref(), Some("sym:lib.js#used"));
}

/// The table above without its declaration files is what Node loads. Skipped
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
            .filter(|file| !file.contains(".d."))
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
