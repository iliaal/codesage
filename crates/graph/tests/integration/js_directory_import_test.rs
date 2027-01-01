//! JavaScript/TypeScript specifiers that name a directory (`.`, `..`, or one
//! with a trailing slash) resolve to that directory's index file.

use codesage_graph::{file_import_pairs, full_index, impact_analysis, list_dependencies};
use codesage_protocol::{ImpactRequest, ImpactTarget};
use codesage_storage::Database;

/// `src.ts` and `src/sub.ts` share a directory's name, so a specifier that
/// tried a file first would load them.
const TREE: &[(&str, &str)] = &[
    (
        "tsconfig.json",
        r#"{ "compilerOptions": { "paths": { "@": ["./src"], "~": ["."] } } }"#,
    ),
    ("index.ts", "export const rootName = 1;\n"),
    (
        "main.ts",
        "import { rootName } from '.';\nexport const m = rootName;\n",
    ),
    ("src.ts", "export function decoy() {}\n"),
    (
        "src/index.ts",
        "import { run } from './app';\nexport function boot() { return run; }\n",
    ),
    (
        "src/app.ts",
        "import { boot } from '.';\nexport function run() { boot(); }\n",
    ),
    (
        "src/slash.ts",
        "import { boot } from './';\nexport function slash() { boot(); }\n",
    ),
    (
        "src/up.ts",
        "import { rootName } from '..';\nexport const u = rootName;\n",
    ),
    (
        "src/up_slash.ts",
        "import { rootName } from '../';\nexport const u = rootName;\n",
    ),
    ("src/sub.ts", "export function decoySub() {}\n"),
    // Loads the index without naming one of its symbols.
    ("src/side.ts", "import '.';\n"),
    ("src/sub/index.ts", "export function sub() {}\n"),
    (
        "src/sub/view.ts",
        "import { boot } from '..';\nexport function view() { boot(); }\n",
    ),
    (
        "src/sub/deep/leaf.js",
        "const { boot } = require('../..');\nexport function leaf() { boot(); }\n",
    ),
    (
        "src/named.ts",
        "import { sub } from './sub/';\nexport function named() { sub(); }\n",
    ),
    (
        "src/alias.ts",
        "import { decoy } from '@';\nexport function alias() { decoy(); }\n",
    ),
    (
        "src/root.ts",
        "import { rootName } from '~';\nexport const r = rootName;\n",
    ),
    (
        "src/package.ts",
        "import x from '...';\nexport const p = x;\n",
    ),
];

fn index_tree() -> (tempfile::TempDir, Database) {
    let dir = tempfile::tempdir().unwrap();
    for (path, source) in TREE {
        let full = dir.path().join(path);
        std::fs::create_dir_all(full.parent().unwrap()).unwrap();
        std::fs::write(full, source).unwrap();
    }
    let db = Database::open_in_memory().unwrap();
    full_index(dir.path(), &db, &[], false).unwrap();
    (dir, db)
}

#[test]
fn directory_specifiers_are_dependencies_on_the_index_file() {
    let (_dir, db) = index_tree();
    for (importer, target) in [
        ("main.ts", "index.ts"),
        ("src/app.ts", "src/index.ts"),
        ("src/side.ts", "src/index.ts"),
        ("src/slash.ts", "src/index.ts"),
        ("src/up.ts", "index.ts"),
        ("src/up_slash.ts", "index.ts"),
        ("src/sub/view.ts", "src/index.ts"),
        ("src/sub/deep/leaf.js", "src/index.ts"),
        ("src/named.ts", "src/sub/index.ts"),
        ("src/root.ts", "index.ts"),
    ] {
        let entry = list_dependencies(&db, importer).unwrap();
        assert_eq!(entry.imports, [format!("file:{target}")], "{importer}");
        assert!(entry.unresolved_imports.is_empty(), "{importer}");
        let reverse = list_dependencies(&db, target).unwrap().imported_by;
        assert!(reverse.contains(&importer.to_string()), "{reverse:?}");
    }
    let package = list_dependencies(&db, "src/package.ts").unwrap();
    assert_eq!(package.unresolved_imports[0].target, "...");
}

#[test]
fn directory_specifiers_form_import_cycle_edges() {
    let (_dir, db) = index_tree();
    let pairs = file_import_pairs(&db).unwrap().eager;
    let has = |from: &str, to: &str| pairs.contains(&(from.to_string(), to.to_string()));
    assert!(has("src/index.ts", "src/app.ts"));
    assert!(has("src/app.ts", "src/index.ts"));
    assert!(has("src/sub/view.ts", "src/index.ts"));
    // An alias to `src` may still name `src.ts`, which its resolver tries
    // first, also from an importer inside `src/`.
    assert!(has("src/alias.ts", "src.ts"));
    assert!(!has("src/alias.ts", "src/index.ts"));
    assert!(
        pairs
            .iter()
            .all(|(from, to)| to != "src/sub.ts" && (to != "src.ts" || from == "src/alias.ts"))
    );
}

#[test]
fn directory_specifiers_reach_file_impact() {
    let (_dir, db) = index_tree();
    let mut impacted: Vec<String> = impact_analysis(
        &db,
        &ImpactRequest {
            target: ImpactTarget::File {
                path: "src/index.ts".into(),
            },
            depth: 1,
            source_only: false,
        },
    )
    .unwrap()
    .into_iter()
    .map(|entry| entry.file_path)
    .collect();
    impacted.sort();
    impacted.dedup();
    assert_eq!(
        impacted,
        [
            // An alias target is matched against every file it may name.
            "src/alias.ts",
            "src/app.ts",
            "src/side.ts",
            "src/slash.ts",
            "src/sub/deep/leaf.js",
            "src/sub/view.ts",
        ]
    );
}
