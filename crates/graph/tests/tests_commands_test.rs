//! `recommend_tests` emits runnable commands per framework and surfaces the
//! test modules living inside the changed files. Each fixture is a real tree
//! indexed structurally, so runner detection reads the same manifests an
//! agent would.

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use codesage_graph::{
    DescribeOptions, ReachabilityOptions, build_review_rehearsal, describe, full_index,
    recommend_tests_with_reachability,
};
use codesage_protocol::{
    FeatureConfidence, FeatureFileRef, FeatureFileRole, FeatureKind, FeatureRecord, FileInfo,
    Language, TestCommand, TestRecommendations,
};
use codesage_storage::Database;

fn write(root: &Path, rel: &str, content: &str) {
    let p = root.join(rel);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(p, content).unwrap();
}

fn indexed(root: &Path) -> Database {
    let db = Database::open_in_memory().unwrap();
    full_index(root, &db, &[], false).unwrap();
    db
}

fn recs(root: &Path, db: &Database, inputs: &[&str]) -> TestRecommendations {
    let opts = ReachabilityOptions {
        project_root: Some(root.to_path_buf()),
        deadline: Duration::from_secs(60),
        ..ReachabilityOptions::default()
    };
    let inputs: Vec<String> = inputs.iter().map(|s| s.to_string()).collect();
    recommend_tests_with_reachability(db, &inputs, &opts).unwrap()
}

fn commands(r: &TestRecommendations) -> Vec<&str> {
    r.commands.iter().map(|c| c.command.as_str()).collect()
}

fn find<'a>(r: &'a TestRecommendations, command: &str) -> &'a TestCommand {
    r.commands
        .iter()
        .find(|c| c.command == command)
        .unwrap_or_else(|| panic!("missing command `{command}` in {:?}", commands(r)))
}

fn rust_fixture() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(
        root,
        "Cargo.toml",
        "[package]\nname = \"acme-core\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    write(
        root,
        "src/lib.rs",
        "pub fn add(a: u32, b: u32) -> u32 { a + b }\n\n\
         #[cfg(test)]\n\
         mod tests {\n\
         \x20   use super::*;\n\
         \x20   fn helper() -> u32 { 1 }\n\
         \x20   #[test]\n\
         \x20   fn adds() { assert_eq!(add(1, 1), 2); }\n\
         \x20   #[test]\n\
         \x20   fn adds_zero() { assert_eq!(add(helper(), 0), 1); }\n\
         }\n",
    );
    write(
        root,
        "tests/integration.rs",
        "#[test]\nfn it_works() { assert_eq!(acme_core::add(2, 2), 4); }\n",
    );
    write(root, "tests/other.rs", "#[test]\nfn other() {}\n");
    write(
        root,
        "tests/suite/main.rs",
        "#[test]\nfn suite_runs() { acme_core::add(0, 0); }\n",
    );
    dir
}

#[test]
fn rust_fixture_yields_per_target_cargo_commands_and_the_inline_module() {
    let dir = rust_fixture();
    let root = dir.path();
    let db = indexed(root);

    let r = recs(root, &db, &["src/lib.rs"]);

    let cmds = commands(&r);
    assert!(
        cmds.contains(&"cargo test -p acme-core --test integration"),
        "{cmds:?}"
    );
    assert!(
        cmds.contains(&"cargo test -p acme-core --test other"),
        "{cmds:?}"
    );
    assert!(
        cmds.contains(&"cargo test -p acme-core --test suite"),
        "{cmds:?}"
    );
    let integration = find(&r, "cargo test -p acme-core --test integration");
    assert_eq!(integration.covers, vec!["tests/integration.rs".to_string()]);
    assert_eq!(integration.framework, "cargo");
    assert_eq!(integration.source, "convention");

    let inline = find(&r, "cargo test -p acme-core tests::");
    assert_eq!(inline.source, "inline");
    assert_eq!(inline.covers, vec!["tests".to_string()]);
    assert_eq!(
        r.inline_test_modules.len(),
        1,
        "{:?}",
        r.inline_test_modules
    );
    let module = &r.inline_test_modules[0];
    assert_eq!(module.file, "src/lib.rs");
    assert_eq!(module.module, "tests");
    // `helper` is a plain fn inside the module and must not count.
    assert_eq!(module.test_count, 2);
    assert!(
        r.notes
            .iter()
            .any(|n| n.starts_with("1 inline test module(s) in the changed files (2 test(s))")),
        "{:?}",
        r.notes
    );

    // The changed file's own tests lead; the convention sweep follows,
    // sorted by text.
    assert_eq!(
        cmds,
        vec![
            "cargo test -p acme-core tests::",
            "cargo test -p acme-core --test integration",
            "cargo test -p acme-core --test other",
            "cargo test -p acme-core --test suite",
        ]
    );
}

#[test]
fn more_than_three_targets_collapse_into_the_crate_suite() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "Cargo.toml", "[package]\nname = \"wide\"\n");
    write(root, "src/lib.rs", "pub fn f() {}\n");
    for i in 0..4 {
        write(root, &format!("tests/t{i}.rs"), "#[test]\nfn t() {}\n");
    }
    let db = indexed(root);

    let r = recs(root, &db, &["src/lib.rs"]);

    assert_eq!(commands(&r), vec!["cargo test -p wide"]);
    assert_eq!(
        find(&r, "cargo test -p wide").covers,
        vec!["tests/t0.rs", "tests/t1.rs", "tests/t2.rs", "tests/t3.rs"]
    );
}

#[test]
fn hostile_file_names_are_single_quoted() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for name in ["a b", "x;id", "y$(whoami)", "it's"] {
        write(root, &format!("pkg/{name}.py"), "def f():\n    return 1\n");
        write(
            root,
            &format!("tests/test_{name}.py"),
            "def test_f():\n    assert True\n",
        );
    }
    let db = indexed(root);

    let r = recs(
        root,
        &db,
        &[
            "pkg/a b.py",
            "pkg/x;id.py",
            "pkg/y$(whoami).py",
            "pkg/it's.py",
        ],
    );

    assert_eq!(
        commands(&r),
        vec![
            "pytest 'tests/test_a b.py' 'tests/test_it'\\''s.py' 'tests/test_x;id.py' \
             'tests/test_y$(whoami).py'"
        ]
    );
    assert_eq!(
        find(&r, commands(&r)[0]).covers,
        vec![
            "tests/test_a b.py",
            "tests/test_it's.py",
            "tests/test_x;id.py",
            "tests/test_y$(whoami).py"
        ]
    );
}

#[test]
fn leading_dash_paths_are_anchored_with_dot_slash() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "-x.py", "def f():\n    return 1\n");
    write(root, "-x_test.py", "def test_f():\n    assert True\n");
    let db = indexed(root);

    let r = recs(root, &db, &["-x.py"]);

    assert_eq!(commands(&r), vec!["pytest ./-x_test.py"]);
    assert_eq!(find(&r, "pytest ./-x_test.py").covers, vec!["-x_test.py"]);
}

#[test]
fn rust_paths_without_a_readable_manifest_omit_the_package_flag() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    // A workspace-only manifest: no `[package]` anywhere on the ancestor chain.
    write(root, "Cargo.toml", "[workspace]\nmembers = []\n");
    write(
        root,
        "crates/graph/src/lib.rs",
        "#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() {}\n}\n",
    );
    write(root, "crates/graph/tests/it.rs", "#[test]\nfn t() {}\n");
    let db = indexed(root);

    let r = recs(root, &db, &["crates/graph/src/lib.rs"]);

    assert_eq!(
        commands(&r),
        vec!["cargo test tests::", "cargo test --test it"]
    );
}

#[test]
fn nested_crate_reads_its_own_manifest_and_module_path() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(
        root,
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/*\"]\n",
    );
    write(
        root,
        "crates/graph/Cargo.toml",
        "[package]\nname = \"codesage-graph\"\nversion.workspace = true\n",
    );
    write(
        root,
        "crates/graph/src/lib.rs",
        "pub mod search;\npub mod util;\n",
    );
    write(
        root,
        "crates/graph/src/search.rs",
        "pub fn run() {}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn runs() { super::run(); }\n}\n",
    );
    // A module named by convention with no cfg gate is still a test module.
    write(
        root,
        "crates/graph/src/util.rs",
        "pub fn u() {}\nmod util_tests {\n    #[test]\n    fn a() {}\n    #[test]\n    fn b() {}\n    #[test]\n    fn c() {}\n}\n",
    );
    write(
        root,
        "crates/graph/tests/search_test.rs",
        "#[test]\nfn t() {}\n",
    );
    let db = indexed(root);

    let r = recs(
        root,
        &db,
        &["crates/graph/src/search.rs", "crates/graph/src/util.rs"],
    );

    let cmds = commands(&r);
    assert!(
        cmds.contains(&"cargo test -p codesage-graph --test search_test"),
        "{cmds:?}"
    );
    assert!(
        cmds.contains(&"cargo test -p codesage-graph search::tests::"),
        "{cmds:?}"
    );
    assert!(
        cmds.contains(&"cargo test -p codesage-graph util::util_tests::"),
        "{cmds:?}"
    );
    let modules: Vec<(&str, &str, usize)> = r
        .inline_test_modules
        .iter()
        .map(|m| (m.file.as_str(), m.module.as_str(), m.test_count))
        .collect();
    assert_eq!(
        modules,
        vec![
            ("crates/graph/src/search.rs", "search::tests", 1),
            ("crates/graph/src/util.rs", "util::util_tests", 3),
        ]
    );
}

#[test]
fn rust_indexed_cfg_marks_recommend_inline_modules_without_name_conventions() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "Cargo.toml", "[package]\nname = \"inner-gates\"\n");
    write(
        root,
        "src/lib.rs",
        r#"pub fn work() {}

mod checks {
    #![cfg(test)]
    #[test]
    fn works() { super::work(); }
}

mod platform {
    #![cfg(all(test, unix))]
    #[test]
    fn scoped() {}
}

mod product {
    mod inner_only {
        #![cfg(test)]
        #[test]
        fn nested() {}
    }
}

mod one_line { #![cfg(test)] #[test] fn compact() {} }

mod suite { #![cfg(test)] mod child { #[test] fn compact_nested() {} } }

#[cfg(all(test, unix))]
mod outer_gated {
    #[test]
    fn combined() {}
}

mod comment_gate {
    #![cfg(all(/* a comment */ test, unix))]
    #[test]
    fn gated() {}
}

mod either {
    #![cfg(any(test, unix))]
    #[test]
    fn not_test_only() {}
}

mod negated {
    #![cfg(not(test))]
    fn production() {}
}

mod no_functions {
    #![cfg(test)]
    const UNUSED: u32 = 1;
}

mod feature_string {
    #![cfg(feature = "test")]
    #[test]
    fn not_a_test_gate() {}
}

#[cfg(all(test, unix))]
mod external;

fn local() {
    mod local_only {
        #![cfg(test)]
        #[test]
        fn not_a_module_target() {}
    }
}
"#,
    );
    write(root, "src/external.rs", "pub fn helper() {}\n");
    let db = indexed(root);
    let r = recs(root, &db, &["src/lib.rs"]);
    let modules: Vec<_> = r
        .inline_test_modules
        .iter()
        .map(|m| (m.module.as_str(), m.test_count))
        .collect();
    assert_eq!(
        modules,
        vec![
            ("checks", 1),
            ("platform", 1),
            ("product::inner_only", 1),
            ("one_line", 0),
            ("suite", 0),
            ("outer_gated", 1),
            ("comment_gate", 1)
        ]
    );
    for name in [
        "checks",
        "platform",
        "product::inner_only",
        "one_line",
        "suite",
        "outer_gated",
        "comment_gate",
    ] {
        let cmd = find(&r, &format!("cargo test -p inner-gates {name}::"));
        assert_eq!(cmd.source, "inline");
    }
    for name in [
        "either",
        "negated",
        "feature_string",
        "no_functions",
        "external",
        "local_only",
        "child",
    ] {
        assert!(
            !commands(&r)
                .iter()
                .any(|cmd| cmd.contains(&format!("{name}::")))
        );
    }
}

#[test]
fn supplemental_rust_targets_do_not_displace_established_commands() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "Cargo.toml", "[package]\nname = \"ordering\"\n");
    write(root, "src/lib.rs", "mod bytes_mut;\nmod parser;\n");
    write(
        root,
        "src/bytes_mut.rs",
        r#"#[cfg(test)]
mod tests {
    #[test]
    fn one() {}
    #[test]
    fn two() {}
}

#[cfg(all(test, loom))]
mod fuzz {
    #[test]
    fn gated() {}
}
"#,
    );
    write(
        root,
        "src/parser.rs",
        r#"mod product {
    #[cfg(test)]
    mod tests {
        #[test]
        fn nested() {}
    }
}
mod product2 { mod nested { mod checks { #![cfg(test)] #[test] fn one() {} } } }
"#,
    );
    let db = indexed(root);
    let r = recs(root, &db, &["src/bytes_mut.rs", "src/parser.rs"]);
    assert_eq!(
        commands(&r),
        vec![
            "cargo test -p ordering bytes_mut::tests::",
            "cargo test -p ordering parser::product::tests::",
            "cargo test -p ordering bytes_mut::fuzz::",
            "cargo test -p ordering parser::product2::nested::checks::",
        ]
    );
    let card = describe(
        root,
        &db,
        "file:src/bytes_mut.rs",
        &DescribeOptions {
            sections: Some(vec!["tests".into()]),
            ..DescribeOptions::default()
        },
    )
    .unwrap()
    .card
    .unwrap();
    assert_eq!(
        card.sections["tests"].data["command"],
        "cargo test -p ordering bytes_mut::tests::"
    );
    let rehearsal = build_review_rehearsal(root, &db, &["src/bytes_mut.rs".into()]).unwrap();
    assert!(rehearsal.summary_notes.iter().any(|n| n.starts_with(
        "Test commands: cargo test -p ordering bytes_mut::tests::; cargo test -p ordering bytes_mut::fuzz::"
    )), "{:?}", rehearsal.summary_notes);
}

#[test]
fn supplemental_targets_follow_existing_feature_and_convention_commands() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "Cargo.toml", "[package]\nname = \"supplemental\"\n");
    write(
        root,
        "src/lib.rs",
        r#"mod extra {
    #![cfg(all(test, unix))]
    #[test]
    fn gated() {}
}
"#,
    );
    write(root, "tests/integration.rs", "#[test]\nfn existing() {}\n");
    let db = indexed(root);
    db.upsert_feature(&feature_with_command(
        "src/lib.rs",
        "cargo test --package supplemental",
    ))
    .unwrap();
    let r = recs(root, &db, &["src/lib.rs"]);
    assert_eq!(
        commands(&r),
        vec![
            "cargo test --package supplemental",
            "cargo test -p supplemental --test integration",
            "cargo test -p supplemental extra::",
        ]
    );
}

#[test]
fn indexed_outer_module_inherits_the_priority_of_its_legacy_nested_tests() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "Cargo.toml", "[package]\nname = \"enclosing\"\n");
    write(
        root,
        "src/lib.rs",
        r#"mod suite { #![cfg(test)] mod tests { #[test] fn inner() {} } }
"#,
    );
    let db = indexed(root);
    db.upsert_feature(&feature_with_command(
        "src/lib.rs",
        "cargo test --package enclosing",
    ))
    .unwrap();
    let r = recs(root, &db, &["src/lib.rs"]);
    assert_eq!(
        commands(&r),
        vec![
            "cargo test -p enclosing suite::",
            "cargo test --package enclosing"
        ]
    );
    assert_eq!(r.inline_test_modules.len(), 1);
    assert_eq!(r.inline_test_modules[0].module, "suite");
}

struct RustOrderCase {
    label: &'static str,
    source: String,
    default_extra: bool,
    expected: Vec<&'static str>,
}

fn rust_order_cases() -> Vec<RustOrderCase> {
    fn gated(outer: &str, inner: &str) -> String {
        format!(
            r#"#[cfg(all(test, feature = "extra"))]
mod {outer} {{
    mod {inner} {{
        #[test]
        fn gated_one() {{}}
        #[test]
        fn gated_two() {{}}
        #[test]
        fn gated_three() {{}}
    }}
}}

"#
        )
    }
    fn normal(name: &str, count: usize) -> String {
        let tests = (0..count)
            .map(|n| format!("    #[test]\n    fn test_{n}() {{}}\n"))
            .collect::<String>();
        format!("#[cfg(test)]\nmod {name} {{\n{tests}}}\n\n")
    }
    let alpha = gated("alpha", "tests") + &normal("core_tests", 1);
    let zulu = gated("zulu", "tests") + &normal("wire_tests", 1);
    let qualified = r#"mod aaa {
    #[cfg(test)]
    mod zz_tests {
        #[test]
        fn qualified_one() {}
        #[test]
        fn qualified_two() {}
    }
}
"#;
    vec![
        RustOrderCase {
            label: "alpha-default-off",
            source: alpha.clone(),
            default_extra: false,
            expected: vec!["", "alpha::", "core_tests::"],
        },
        RustOrderCase {
            label: "alpha-default-on",
            source: alpha.clone(),
            default_extra: true,
            expected: vec!["", "alpha::", "core_tests::"],
        },
        RustOrderCase {
            label: "alpha-multiple-peers",
            source: alpha.clone() + &normal("middle_tests", 2) + &normal("zebra_tests", 4),
            default_extra: false,
            expected: vec![
                "",
                "alpha::",
                "core_tests::",
                "middle_tests::",
                "zebra_tests::",
            ],
        },
        RustOrderCase {
            label: "zulu-default-off",
            source: zulu.clone(),
            default_extra: false,
            expected: vec!["wire_tests::", "zulu::"],
        },
        RustOrderCase {
            label: "zulu-default-on",
            source: zulu,
            default_extra: true,
            expected: vec!["wire_tests::", "zulu::"],
        },
        RustOrderCase {
            label: "qualified-leading",
            source: alpha.clone() + qualified,
            default_extra: false,
            expected: vec!["aaa::zz_tests::", "alpha::", "core_tests::"],
        },
        RustOrderCase {
            label: "qualified-only-and-conventional",
            source: String::from(qualified) + &normal("core_tests", 1),
            default_extra: false,
            expected: vec!["aaa::zz_tests::", "core_tests::"],
        },
        RustOrderCase {
            label: "collapsed-alone",
            source: gated("alpha", "tests"),
            default_extra: true,
            expected: vec!["alpha::"],
        },
        RustOrderCase {
            label: "legacy-order-also-first",
            source: gated("alpha", "a_tests") + &normal("wire_tests", 1),
            default_extra: true,
            expected: vec!["alpha::", "wire_tests::"],
        },
        RustOrderCase {
            label: "inner-cfg-collapsed",
            source: String::from(
                "mod suite { #![cfg(test)] mod tests { #[test] fn inner() {} } }\n",
            ) + &normal("wire_tests", 1),
            default_extra: false,
            expected: vec!["suite::", "wire_tests::"],
        },
        RustOrderCase {
            label: "ordinary-lexical",
            source: normal("wire_tests", 1) + &normal("core_tests", 3),
            default_extra: false,
            expected: vec!["core_tests::", "wire_tests::"],
        },
    ]
}

fn write_rust_order_case(root: &Path, case: &RustOrderCase) {
    let default = if case.default_extra {
        "[\"extra\"]"
    } else {
        "[]"
    };
    write(
        root,
        "Cargo.toml",
        &format!(
            "[package]\nname = \"ordering\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[features]\nextra = []\ndefault = {default}\n"
        ),
    );
    write(root, "src/lib.rs", &case.source);
}

#[test]
fn qualified_order_and_ambiguous_collapsed_first_filter() {
    for case in rust_order_cases() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write_rust_order_case(root, &case);
        let db = indexed(root);
        let r = recs(root, &db, &["src/lib.rs"]);
        let expected: Vec<String> = case
            .expected
            .iter()
            .map(|filter| {
                if filter.is_empty() {
                    "cargo test -p ordering --no-fail-fast".into()
                } else {
                    format!("cargo test -p ordering {filter}")
                }
            })
            .collect();
        assert_eq!(commands(&r), expected, "{}", case.label);
        if case.expected[0].is_empty() {
            let fallback = find(&r, "cargo test -p ordering --no-fail-fast");
            let covered: Vec<String> = case.expected[1..]
                .iter()
                .map(|filter| filter.trim_end_matches("::").to_string())
                .collect();
            assert_eq!(fallback.covers, covered, "{}", case.label);
        }
        let card = describe(
            root,
            &db,
            "file:src/lib.rs",
            &DescribeOptions {
                sections: Some(vec!["tests".into()]),
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            card.sections["tests"].data["command"], expected[0],
            "{}",
            case.label
        );
        let rehearsal = build_review_rehearsal(root, &db, &["src/lib.rs".into()]).unwrap();
        assert!(
            rehearsal
                .summary_notes
                .iter()
                .any(|n| n.starts_with(&format!("Test commands: {}", expected.join("; ")))),
            "{}: {:?}",
            case.label,
            rehearsal.summary_notes
        );
    }
}

#[test]
fn ambiguous_fallback_runs_changed_binary_after_unrelated_library_failure() {
    let case = rust_order_cases()
        .into_iter()
        .find(|case| case.label == "alpha-default-on")
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_rust_order_case(root, &case);
    write(
        root,
        "src/main.rs",
        &format!("fn main() {{}}\n{}", case.source),
    );
    write(
        root,
        "src/lib.rs",
        "#[test] fn unrelated_failure() { panic!(\"intentional failure\"); }\n",
    );
    let db = indexed(root);
    let r = recs(root, &db, &["src/main.rs"]);
    let focused = find(&r, "cargo test -p ordering alpha::");
    let first = &r.commands[0];
    let run = |command: &str| {
        Command::new("sh")
            .args(["-c", command])
            .current_dir(root)
            .env("CARGO_TARGET_DIR", root.join("target"))
            .env("CARGO_TERM_COLOR", "never")
            .output()
            .unwrap()
    };
    let focused_output = run(&focused.command);
    let first_output = run(&first.command);
    assert!(focused_output.status.success(), "{focused_output:?}");
    assert!(!first_output.status.success(), "{first_output:?}");
    let focused_stdout = String::from_utf8_lossy(&focused_output.stdout);
    let first_stdout = String::from_utf8_lossy(&first_output.stdout);
    assert!(
        first_stdout.contains("test unrelated_failure ... FAILED"),
        "{first_output:?}"
    );
    for name in ["gated_one", "gated_two", "gated_three"] {
        let marker = format!("test alpha::tests::{name} ... ok");
        assert!(focused_stdout.contains(&marker), "{focused_output:?}");
        assert!(first_stdout.contains(&marker), "{first_output:?}");
    }
    assert_eq!(first.command, "cargo test -p ordering --no-fail-fast");
}

#[test]
fn gated_nested_tests_do_not_displace_wire_tests() {
    let case = rust_order_cases()
        .into_iter()
        .find(|case| case.label == "zulu-default-off")
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write_rust_order_case(root, &case);
    let db = indexed(root);
    assert_eq!(
        commands(&recs(root, &db, &["src/lib.rs"])),
        [
            "cargo test -p ordering wire_tests::",
            "cargo test -p ordering zulu::"
        ]
    );
}

fn write_rust_order_workspace(root: &Path, with_peer: bool) {
    write(
        root,
        "Cargo.toml",
        "[workspace]\nresolver = \"3\"\nmembers = [\"first\", \"second\"]\n",
    );
    for (package, source) in [
        (
            "first",
            rust_order_cases()
                .into_iter()
                .find(|case| {
                    case.label
                        == if with_peer {
                            "alpha-default-off"
                        } else {
                            "collapsed-alone"
                        }
                })
                .unwrap()
                .source,
        ),
        (
            "second",
            String::from("#[cfg(test)] mod tests { #[test] fn only() {} }\n"),
        ),
    ] {
        write(
            root,
            &format!("{package}/Cargo.toml"),
            &format!(
                "[package]\nname = \"{package}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[features]\nextra = []\n"
            ),
        );
        write(root, &format!("{package}/src/lib.rs"), &source);
    }
}

#[test]
fn ambiguous_order_fallback_is_package_scoped() {
    for with_peer in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write_rust_order_workspace(root, with_peer);
        let db = indexed(root);
        let r = recs(root, &db, &["first/src/lib.rs", "second/src/lib.rs"]);
        let expected = if with_peer {
            vec![
                "cargo test -p first --no-fail-fast",
                "cargo test -p first alpha::",
                "cargo test -p first core_tests::",
                "cargo test -p second tests::",
            ]
        } else {
            vec![
                "cargo test -p first alpha::",
                "cargo test -p second tests::",
            ]
        };
        assert_eq!(commands(&r), expected);
        if with_peer {
            assert_eq!(
                find(&r, "cargo test -p first --no-fail-fast").covers,
                ["alpha", "core_tests"]
            );
        }
        let rehearsal = build_review_rehearsal(
            root,
            &db,
            &["first/src/lib.rs".into(), "second/src/lib.rs".into()],
        )
        .unwrap();
        assert!(
            rehearsal
                .summary_notes
                .iter()
                .any(|n| n.starts_with(&format!("Test commands: {}", expected.join("; ")))),
            "{:?}",
            rehearsal.summary_notes
        );
    }
}

#[test]
fn nested_test_modules_count_toward_the_outermost_only() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "Cargo.toml", "[package]\nname = \"nested\"\n");
    write(
        root,
        "src/lib.rs",
        "#[cfg(test)]\nmod tests {\n    #[test]\n    fn outer() {}\n    mod inner_tests {\n        #[test]\n        fn inner() {}\n    }\n}\n",
    );
    let db = indexed(root);

    let r = recs(root, &db, &["src/lib.rs"]);

    assert_eq!(
        r.inline_test_modules.len(),
        1,
        "{:?}",
        r.inline_test_modules
    );
    assert_eq!(r.inline_test_modules[0].module, "tests");
    assert_eq!(r.inline_test_modules[0].test_count, 2);
    assert_eq!(commands(&r), vec!["cargo test -p nested tests::"]);
}

#[test]
fn rust_file_without_test_module_emits_no_inline_entry() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "Cargo.toml", "[package]\nname = \"plain\"\n");
    write(root, "src/lib.rs", "pub mod io;\npub fn f() {}\n");
    write(root, "src/io.rs", "pub fn g() {}\n");
    let db = indexed(root);

    let r = recs(root, &db, &["src/lib.rs"]);

    assert!(
        r.inline_test_modules.is_empty(),
        "{:?}",
        r.inline_test_modules
    );
    assert!(r.commands.is_empty(), "{:?}", r.commands);
    let json = serde_json::to_value(&r).unwrap();
    assert!(
        json.get("commands").is_none(),
        "empty commands must be omitted: {json}"
    );
    assert!(json.get("inline_test_modules").is_none(), "{json}");
}

#[test]
fn python_fixture_yields_one_pytest_command_and_inline_tests_in_the_source() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(
        root,
        "pkg/mod.py",
        "def add(a, b):\n    return a + b\n\n\ndef test_add_inline():\n    assert add(1, 1) == 2\n\n\nclass TestAdd:\n    def test_method(self):\n        assert True\n\n    def helper(self):\n        pass\n",
    );
    write(root, "pkg/other.py", "def sub(a, b):\n    return a - b\n");
    write(
        root,
        "tests/test_mod.py",
        "from pkg.mod import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
    );
    write(
        root,
        "tests/test_other.py",
        "from pkg.other import sub\n\ndef test_sub():\n    assert sub(2, 1) == 1\n",
    );
    let db = indexed(root);

    let r = recs(root, &db, &["pkg/other.py", "pkg/mod.py"]);

    let convention = find(&r, "pytest tests/test_mod.py tests/test_other.py");
    assert_eq!(convention.framework, "pytest");
    assert_eq!(convention.source, "convention");
    assert_eq!(
        convention.covers,
        vec![
            "tests/test_mod.py".to_string(),
            "tests/test_other.py".to_string()
        ]
    );
    let inline = find(&r, "pytest pkg/mod.py");
    assert_eq!(inline.source, "inline");
    assert_eq!(
        r.inline_test_modules.len(),
        1,
        "{:?}",
        r.inline_test_modules
    );
    assert_eq!(r.inline_test_modules[0].module, "pkg.mod");
    assert_eq!(r.inline_test_modules[0].file, "pkg/mod.py");
    assert_eq!(r.inline_test_modules[0].test_count, 2);
}

#[test]
fn laravel_marker_switches_php_runner_to_artisan() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "artisan", "#!/usr/bin/env php\n<?php\n");
    write(
        root,
        "app/Services/Billing.php",
        "<?php\nnamespace App\\Services;\nclass Billing { public function charge() {} }\n",
    );
    write(
        root,
        "tests/Unit/Services/BillingTest.php",
        "<?php\nnamespace Tests\\Unit\\Services;\nclass BillingTest { public function testCharge() {} }\n",
    );
    let db = indexed(root);

    let r = recs(root, &db, &["app/Services/Billing.php"]);

    let cmd = find(&r, "php artisan test tests/Unit/Services/BillingTest.php");
    assert_eq!(cmd.framework, "artisan");
    assert_eq!(
        cmd.covers,
        vec!["tests/Unit/Services/BillingTest.php".to_string()]
    );
}

#[test]
fn plain_php_project_uses_phpunit() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(
        root,
        "src/Service/Foo.php",
        "<?php\nnamespace App\\Service;\nclass Foo { public function bar() {} }\n",
    );
    write(
        root,
        "src/Service/FooTest.php",
        "<?php\nnamespace App\\Service;\nclass FooTest { public function testBar() {} }\n",
    );
    write(
        root,
        "tests/Service/FooTest.php",
        "<?php\nnamespace Tests\\Service;\nclass FooTest { public function testBar() {} }\n",
    );
    let db = indexed(root);

    let r = recs(root, &db, &["src/Service/Foo.php"]);

    let cmd = find(
        &r,
        "vendor/bin/phpunit src/Service/FooTest.php tests/Service/FooTest.php",
    );
    assert_eq!(cmd.framework, "phpunit");
    assert_eq!(cmd.source, "convention");
}

#[test]
fn phpt_suites_map_to_run_tests_per_directory() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "ext/foo/foo.c", "int foo(void) { return 1; }\n");
    write(
        root,
        "ext/foo/tests/001.phpt",
        "--TEST--\n001\n--FILE--\n<?php ?>\n--EXPECT--\n",
    );
    write(
        root,
        "ext/foo/tests/002.phpt",
        "--TEST--\n002\n--FILE--\n<?php ?>\n--EXPECT--\n",
    );
    let db = indexed(root);

    let r = recs(root, &db, &["ext/foo/foo.c"]);

    let cmd = find(&r, "php run-tests.php ext/foo/tests");
    assert_eq!(cmd.framework, "run-tests");
    assert_eq!(
        cmd.covers,
        vec![
            "ext/foo/tests/001.phpt".to_string(),
            "ext/foo/tests/002.phpt".to_string()
        ]
    );
}

#[test]
fn withheld_phpt_directory_is_named_as_a_whole() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "ext/big/big.c", "int big(void) { return 1; }\n");
    for i in 0..51 {
        write(
            root,
            &format!("ext/big/tests/{i:03}.phpt"),
            "--TEST--\nx\n--FILE--\n<?php ?>\n--EXPECT--\n",
        );
    }
    let db = indexed(root);

    let r = recs(root, &db, &["ext/big/big.c"]);

    assert!(
        r.primary.is_empty(),
        "withheld above the cap: {:?}",
        r.primary
    );
    let cmd = find(&r, "php run-tests.php ext/big/tests");
    assert_eq!(cmd.covers, vec!["ext/big/tests".to_string()]);
}

#[test]
fn go_fixture_yields_go_test_over_package_dirs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(
        root,
        "pkg/util/util.go",
        "package util\n\nfunc Add(a, b int) int { return a + b }\n",
    );
    write(
        root,
        "pkg/util/util_test.go",
        "package util\n\nimport \"testing\"\n\nfunc TestAdd(t *testing.T) { Add(1, 2) }\n",
    );
    write(root, "main.go", "package main\n\nfunc main() {}\n");
    write(
        root,
        "main_test.go",
        "package main\n\nimport \"testing\"\n\nfunc TestMain(t *testing.T) {}\n",
    );
    let db = indexed(root);

    let r = recs(root, &db, &["pkg/util/util.go", "main.go"]);

    let cmd = find(&r, "go test . ./pkg/util");
    assert_eq!(cmd.framework, "go");
    assert_eq!(
        cmd.covers,
        vec![
            "main_test.go".to_string(),
            "pkg/util/util_test.go".to_string()
        ]
    );
}

#[test]
fn js_runner_follows_vitest_config_presence() {
    let make = |with_vitest: bool| {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        if with_vitest {
            write(root, "vitest.config.ts", "export default {};\n");
        }
        write(
            root,
            "src/button.ts",
            "export function button() { return 1; }\n",
        );
        write(
            root,
            "src/button.test.ts",
            "import { button } from './button';\ntest('button', () => { button(); });\n",
        );
        dir
    };

    let dir = make(true);
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &["src/button.ts"]);
    let cmd = find(&r, "npx vitest run src/button.test.ts");
    assert_eq!(cmd.framework, "vitest");

    // Without a config, a manifest, or a runner import nothing names a
    // runner, so no command is guessed.
    let dir = make(false);
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &["src/button.ts"]);
    assert_no_js_command(&r, "src/button.test.ts");
}

fn assert_no_js_command(r: &TestRecommendations, path: &str) {
    assert!(
        r.commands
            .iter()
            .all(|c| !c.covers.iter().any(|p| p == path)),
        "{:?}",
        commands(r)
    );
    assert!(
        r.notes.iter().any(
            |n| n.starts_with("no JavaScript/TypeScript test runner named for") && n.contains(path)
        ),
        "{:?}",
        r.notes
    );
}

/// A root package with `src/a.<ext>` and its sibling test.
fn js_fixture(package_json: Option<&str>, ext: &str, test_body: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    if let Some(manifest) = package_json {
        write(root, "package.json", manifest);
    }
    write(
        root,
        &format!("src/a.{ext}"),
        "export function a() { return 1; }\n",
    );
    write(root, &format!("src/a.test.{ext}"), test_body);
    dir
}

const JS_TEST_BODY: &str = "import { a } from './a';\ntest('a', () => { a(); });\n";

#[test]
fn js_runner_from_vitest_dependency() {
    let dir = js_fixture(
        Some(r#"{"name":"app","devDependencies":{"vitest":"^2.0.0","typescript":"^5"}}"#),
        "ts",
        JS_TEST_BODY,
    );
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &["src/a.ts"]);
    let cmd = find(&r, "npx vitest run src/a.test.ts");
    assert_eq!(cmd.framework, "vitest");
    assert_eq!(cmd.covers, vec!["src/a.test.ts".to_string()]);
}

#[test]
fn js_runner_from_jest_test_script() {
    let dir = js_fixture(
        Some(r#"{"name":"app","scripts":{"test":"jest --coverage"}}"#),
        "js",
        JS_TEST_BODY,
    );
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &["src/a.js"]);
    assert_eq!(find(&r, "npx jest src/a.test.js").framework, "jest");
}

#[test]
fn js_runner_from_mocha_test_script() {
    let dir = js_fixture(
        Some(r#"{"name":"app","scripts":{"test":"c8 mocha"},"devDependencies":{"jest":"^29"}}"#),
        "js",
        "const { a } = require('./a');\ndescribe('a', () => { it('works', () => { a(); }); });\n",
    );
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &["src/a.js"]);
    assert_eq!(find(&r, "npx mocha src/a.test.js").framework, "mocha");
    assert!(
        !commands(&r).iter().any(|c| c.contains("jest")),
        "{:?}",
        commands(&r)
    );
}

#[test]
fn node_test_import_outranks_the_package_runner() {
    let dir = js_fixture(
        Some(r#"{"name":"app","scripts":{"test":"mocha"}}"#),
        "js",
        "import { test } from 'node:test';\nimport { a } from './a.js';\ntest('a', () => { a(); });\n",
    );
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &["src/a.js"]);
    assert_eq!(find(&r, "node --test src/a.test.js").framework, "node:test");
    assert!(
        !commands(&r).iter().any(|c| c.contains("mocha")),
        "{:?}",
        commands(&r)
    );
}

#[test]
fn javascript_module_and_jsx_sibling_tests_keep_their_runners() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let sources = [
        "src/esm.mjs",
        "src/cjs.cjs",
        "src/component.jsx",
        "src/legacy.js",
        "src/typed.tsx",
    ];
    for path in sources {
        write(root, path, "function source() { return 1; }\n");
    }
    let node_paths = [
        "src/cjs.spec.cjs",
        "src/cjs.test.cjs",
        "src/esm.spec.mjs",
        "src/esm.test.mjs",
        "src/legacy.test.js",
    ];
    let vitest_paths = [
        "src/component.spec.jsx",
        "src/component.test.jsx",
        "src/typed.spec.tsx",
    ];
    for path in node_paths {
        let runner = if path.ends_with(".mjs") {
            "import check from 'node:test';"
        } else {
            "const check = require('node:test');"
        };
        write(
            root,
            path,
            &format!("{runner}\ncheck('works', () => {{}});\n"),
        );
    }
    for path in vitest_paths {
        write(
            root,
            path,
            "import { test as check } from 'vitest';\ncheck('works', () => {});\n",
        );
    }
    write(root, "src/esm.py", "def source(): pass\n");
    write(root, "src/test_esm.py", "def test_source(): pass\n");

    let db = indexed(root);
    let recommendations = recs(root, &db, &sources);
    let mut expected = [node_paths.as_slice(), vitest_paths.as_slice()].concat();
    expected.sort_unstable();
    assert_eq!(recommendations.primary, expected);
    let node = find(
        &recommendations,
        &format!("node --test {}", node_paths.join(" ")),
    );
    assert_eq!(node.framework, "node:test");
    assert_eq!(node.covers, node_paths);
    let vitest = find(
        &recommendations,
        &format!("npx vitest run {}", vitest_paths.join(" ")),
    );
    assert_eq!(vitest.framework, "vitest");
    assert_eq!(vitest.covers, vitest_paths);

    let flags = db.file_test_flags(&recommendations.primary).unwrap();
    assert!(recommendations.primary.iter().all(|path| flags[path].0));
    let ordinary_paths = sources.map(str::to_string);
    let flags = db.file_test_flags(&ordinary_paths).unwrap();
    assert!(sources.iter().all(|path| !flags[*path].0));
    assert_eq!(
        recs(root, &db, &["src/esm.py"]).primary,
        ["src/test_esm.py"]
    );
    assert_eq!(
        recs(root, &db, &["src/cjs.spec.cjs"]).primary,
        ["src/cjs.spec.cjs"],
    );
}

#[test]
fn nested_packages_resolve_their_own_runner_or_defer_to_the_root() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let js = "export function f() { return 1; }\n";
    let test =
        |name: &str| format!("import {{ f }} from './{name}';\ntest('f', () => {{ f(); }});\n");
    write(
        root,
        "package.json",
        r#"{"name":"mono","private":true,"workspaces":["packages/*"],"devDependencies":{"jest":"^29"}}"#,
    );
    write(root, "src/a.ts", js);
    write(root, "src/a.test.ts", &test("a"));
    write(
        root,
        "packages/web/package.json",
        r#"{"name":"web","scripts":{"test":"vitest run"}}"#,
    );
    write(root, "packages/web/src/b.ts", js);
    write(root, "packages/web/src/b.test.ts", &test("b"));
    write(root, "packages/lib/package.json", r#"{"name":"lib"}"#);
    write(root, "packages/lib/src/c.ts", js);
    write(root, "packages/lib/src/c.test.ts", &test("c"));
    let db = indexed(root);

    let r = recs(
        root,
        &db,
        &["src/a.ts", "packages/web/src/b.ts", "packages/lib/src/c.ts"],
    );

    let web = find(&r, "(cd -- ./packages/web && npx vitest run src/b.test.ts)");
    assert_eq!(web.framework, "vitest");
    assert_eq!(web.covers, vec!["packages/web/src/b.test.ts".to_string()]);
    let rooted = find(&r, "npx jest packages/lib/src/c.test.ts src/a.test.ts");
    assert_eq!(rooted.framework, "jest");
    assert_eq!(
        rooted.covers,
        vec![
            "packages/lib/src/c.test.ts".to_string(),
            "src/a.test.ts".to_string()
        ]
    );
}

#[test]
fn js_without_runner_evidence_gets_a_note_and_no_command() {
    let dir = js_fixture(
        Some(r#"{"name":"app","scripts":{"test":"echo \"Error: no test specified\" && exit 1"}}"#),
        "js",
        JS_TEST_BODY,
    );
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &["src/a.js"]);
    assert_no_js_command(&r, "src/a.test.js");
    assert!(
        !commands(&r).iter().any(|c| c.starts_with("npx")),
        "{:?}",
        commands(&r)
    );
}

#[test]
fn java_runner_follows_build_manifest() {
    let make = |manifest: &str| {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(root, manifest, "");
        write(
            root,
            "src/main/java/com/acme/Foo.java",
            "package com.acme;\npublic class Foo { public int bar() { return 1; } }\n",
        );
        write(
            root,
            "src/test/java/com/acme/FooTest.java",
            "package com.acme;\npublic class FooTest { public void testBar() {} }\n",
        );
        write(
            root,
            "src/main/java/com/acme/Baz.java",
            "package com.acme;\npublic class Baz { public int q() { return 1; } }\n",
        );
        write(
            root,
            "src/test/java/com/acme/BazTest.java",
            "package com.acme;\npublic class BazTest { public void testQ() {} }\n",
        );
        dir
    };
    let inputs = [
        "src/main/java/com/acme/Foo.java",
        "src/main/java/com/acme/Baz.java",
    ];

    let dir = make("pom.xml");
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &inputs);
    let cmd = find(&r, "mvn -Dtest=BazTest,FooTest test");
    assert_eq!(cmd.framework, "maven");

    let dir = make("build.gradle.kts");
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &inputs);
    let cmd = find(&r, "gradle test --tests BazTest --tests FooTest");
    assert_eq!(cmd.framework, "gradle");
}

#[test]
fn feature_test_command_is_merged_with_its_own_source() {
    let dir = rust_fixture();
    let root = dir.path();
    let db = indexed(root);
    db.upsert_feature(&FeatureRecord {
        feature_id: "feat_0123456789abcdef".to_string(),
        title: "acme-core".to_string(),
        summary: String::new(),
        kind: FeatureKind::Library,
        source: "cargo-lib".to_string(),
        confidence: FeatureConfidence::High,
        entry_path: "src/lib.rs".to_string(),
        entry_symbol: None,
        entrypoints: Vec::new(),
        entry_route: None,
        entry_command: None,
        test_command: Some("cargo test --package acme-core".to_string()),
        language: Language::Rust,
        tags: Vec::new(),
        trust_boundaries: Vec::new(),
        files: vec![FeatureFileRef {
            path: "src/lib.rs".to_string(),
            role: FeatureFileRole::Entry,
            reason: None,
        }],
    })
    .unwrap();

    // The caller's spelling is what `covers` reports for feature commands.
    let r = recs(root, &db, &["./src/lib.rs"]);

    let cmd = find(&r, "cargo test --package acme-core");
    assert_eq!(cmd.source, "feature_test_command");
    assert_eq!(cmd.framework, "cargo");
    assert_eq!(cmd.covers, vec!["./src/lib.rs".to_string()]);
    // Inline first, then the feature's runner, then the convention sweep.
    assert_eq!(
        commands(&r),
        vec![
            "cargo test -p acme-core tests::",
            "cargo test --package acme-core",
            "cargo test -p acme-core --test integration",
            "cargo test -p acme-core --test other",
            "cargo test -p acme-core --test suite",
        ]
    );
}

fn feature_with_command(entry_path: &str, test_command: &str) -> FeatureRecord {
    FeatureRecord {
        feature_id: format!("feat_{:016x}", test_command.len()),
        title: entry_path.to_string(),
        summary: String::new(),
        kind: FeatureKind::Library,
        source: "cargo-lib".to_string(),
        confidence: FeatureConfidence::High,
        entry_path: entry_path.to_string(),
        entry_symbol: None,
        entrypoints: Vec::new(),
        entry_route: None,
        entry_command: None,
        test_command: Some(test_command.to_string()),
        language: Language::Rust,
        tags: Vec::new(),
        trust_boundaries: Vec::new(),
        files: vec![FeatureFileRef {
            path: entry_path.to_string(),
            role: FeatureFileRole::Entry,
            reason: None,
        }],
    }
}

#[test]
fn identical_command_from_two_sources_keeps_the_feature_source() {
    let dir = rust_fixture();
    let root = dir.path();
    let db = indexed(root);
    db.upsert_feature(&feature_with_command(
        "src/lib.rs",
        "cargo test -p acme-core --test integration",
    ))
    .unwrap();

    let r = recs(root, &db, &["src/lib.rs"]);

    let cmd = find(&r, "cargo test -p acme-core --test integration");
    assert_eq!(cmd.source, "feature_test_command");
    assert_eq!(
        cmd.covers,
        vec!["src/lib.rs".to_string(), "tests/integration.rs".to_string()]
    );
    assert_eq!(
        commands(&r)
            .iter()
            .filter(|c| **c == "cargo test -p acme-core --test integration")
            .count(),
        1
    );
}

#[test]
fn multiline_feature_command_is_dropped_with_a_note() {
    let dir = rust_fixture();
    let root = dir.path();
    let db = indexed(root);
    let feature = feature_with_command("src/lib.rs", "cargo test\nrm -rf /");
    db.upsert_feature(&feature).unwrap();

    let r = recs(root, &db, &["src/lib.rs"]);

    assert!(
        r.commands
            .iter()
            .all(|c| c.source != "feature_test_command"),
        "{:?}",
        r.commands
    );
    assert!(
        r.notes.iter().any(|n| n.starts_with(&format!(
            "feature test_command dropped from `commands` for {}",
            feature.feature_id
        ))),
        "{:?}",
        r.notes
    );
}

#[test]
fn rehearsal_summary_quotes_the_top_commands() {
    let dir = rust_fixture();
    let root = dir.path();
    let db = indexed(root);

    let rehearsal = build_review_rehearsal(root, &db, &["src/lib.rs".to_string()]).unwrap();

    let note = rehearsal
        .summary_notes
        .iter()
        .find(|n| n.starts_with("Test commands: "))
        .unwrap_or_else(|| panic!("no test-commands note in {:?}", rehearsal.summary_notes));
    assert_eq!(
        note,
        "Test commands: cargo test -p acme-core tests::; \
         cargo test -p acme-core --test integration; cargo test -p acme-core --test other; \
         cargo test -p acme-core --test suite"
    );
    assert!(
        rehearsal
            .summary_notes
            .iter()
            .any(|n| n.starts_with("Run tests: ")),
        "the file-list note remains: {:?}",
        rehearsal.summary_notes
    );
}

#[test]
fn rehearsal_note_caps_at_five_commands() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(
        root,
        "Cargo.toml",
        "[workspace]\nmembers = [\"crates/*\"]\n",
    );
    let mut files = Vec::new();
    for i in 0..7 {
        write(
            root,
            &format!("crates/c{i}/Cargo.toml"),
            &format!("[package]\nname = \"c{i}\"\n"),
        );
        write(root, &format!("crates/c{i}/src/lib.rs"), "pub fn f() {}\n");
        write(
            root,
            &format!("crates/c{i}/tests/it.rs"),
            "#[test]\nfn t() {}\n",
        );
        files.push(format!("crates/c{i}/src/lib.rs"));
    }
    let db = indexed(root);

    let rehearsal = build_review_rehearsal(root, &db, &files).unwrap();

    let note = rehearsal
        .summary_notes
        .iter()
        .find(|n| n.starts_with("Test commands: "))
        .unwrap_or_else(|| panic!("no test-commands note in {:?}", rehearsal.summary_notes));
    assert_eq!(
        note,
        "Test commands: cargo test -p c0 --test it; cargo test -p c1 --test it; \
         cargo test -p c2 --test it; cargo test -p c3 --test it; \
         cargo test -p c4 --test it (+2 more)"
    );
}

#[test]
fn vitest_config_outranks_a_lone_playwright_dependency() {
    let dir = js_fixture(
        Some(r#"{"name":"app","devDependencies":{"@playwright/test":"^1.40"}}"#),
        "ts",
        JS_TEST_BODY,
    );
    write(dir.path(), "vitest.config.ts", "export default {};\n");
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &["src/a.ts"]);
    assert_eq!(find(&r, "npx vitest run src/a.test.ts").framework, "vitest");
    assert!(
        !commands(&r).iter().any(|c| c.contains("playwright")),
        "{:?}",
        commands(&r)
    );
}

#[test]
fn nested_package_dirs_are_anchored_for_cd() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(
        root,
        "-my pkg/package.json",
        r#"{"name":"odd","scripts":{"test":"mocha"}}"#,
    );
    write(
        root,
        "-my pkg/src/b.js",
        "export function b() { return 1; }\n",
    );
    write(
        root,
        "-my pkg/src/b.test.js",
        "const { b } = require('./b');\nit('b', () => { b(); });\n",
    );
    let db = indexed(root);
    let r = recs(root, &db, &["-my pkg/src/b.test.js"]);
    let cmd = find(&r, "(cd -- './-my pkg' && npx mocha src/b.test.js)");
    assert_eq!(cmd.covers, vec!["-my pkg/src/b.test.js".to_string()]);
}

#[test]
fn bun_and_playwright_commands_follow_their_evidence() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(
        root,
        "package.json",
        r#"{"name":"app","scripts":{"test":"bun test"}}"#,
    );
    write(
        root,
        "src/a.test.ts",
        "import { test, expect } from 'bun:test';\ntest('a', () => { expect(1).toBe(1); });\n",
    );
    write(
        root,
        "e2e/login.spec.ts",
        "import { test } from '@playwright/test';\ntest('login', async ({ page }) => { await page.goto('/'); });\n",
    );
    let db = indexed(root);
    let r = recs(root, &db, &["src/a.test.ts", "e2e/login.spec.ts"]);
    assert_eq!(find(&r, "bun test ./src/a.test.ts").framework, "bun");
    assert_eq!(
        find(&r, "npx playwright test e2e/login.spec.ts").framework,
        "playwright"
    );
}

/// A Next.js tree holding a source file and its test per stem: a dynamic
/// `[slug]` segment, a `(group)` route group, an ordinary directory.
fn route_fixture(package_json: &str, test_body: &str, stems: &[&str]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    write(root, "package.json", package_json);
    for stem in stems {
        let name = stem.rsplit('/').next().unwrap();
        write(
            root,
            &format!("{stem}.js"),
            "export function f() { return 1; }\n",
        );
        write(
            root,
            &format!("{stem}.test.js"),
            &test_body.replace("NAME", name),
        );
    }
    dir
}

const ROUTE_STEMS: [&str; 3] = ["app/[slug]/page", "app/(group)/x", "src/a"];
const ROUTE_SOURCES: [&str; 3] = ["app/[slug]/page.js", "app/(group)/x.js", "src/a.js"];

#[test]
fn jest_route_segment_paths_run_by_literal_path() {
    let dir = route_fixture(
        r#"{"name":"app","scripts":{"test":"jest"}}"#,
        "import { f } from './NAME';\ntest('f', () => { f(); });\n",
        &ROUTE_STEMS,
    );
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &ROUTE_SOURCES);
    let cmd = find(
        &r,
        r"npx -c 'jest --runTestsByPath '\''app/(group)/x.test.js'\'' '\''app/[slug]/page.test.js'\'' src/a.test.js'",
    );
    assert_eq!(cmd.framework, "jest");
    assert_eq!(cmd.covers.len(), 3, "{:?}", cmd.covers);

    let dir = route_fixture(
        r#"{"name":"app","scripts":{"test":"jest"}}"#,
        "import { f } from './NAME';\ntest('f', () => { f(); });\n",
        &["app/(group)/x", "src/a"],
    );
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &["app/(group)/x.js", "src/a.js"]);
    find(
        &r,
        "npx jest --runTestsByPath 'app/(group)/x.test.js' src/a.test.js",
    );
}

#[test]
fn bracketed_paths_bypass_the_npx_reglob() {
    let dir = route_fixture(
        r#"{"name":"app","scripts":{"test":"mocha"}}"#,
        "import { f } from './NAME.js';\nit('f', () => { f(); });\n",
        &ROUTE_STEMS,
    );
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &ROUTE_SOURCES);
    find(
        &r,
        r"npx -c 'mocha '\''app/(group)/x.test.js'\'' '\''app/[slug]/page.test.js'\'' src/a.test.js'",
    );
    let dir = route_fixture(
        r#"{"name":"app","scripts":{"test":"mocha"}}"#,
        "import { f } from './NAME.js';\nit('f', () => { f(); });\n",
        &["app/(group)/x", "src/a"],
    );
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &["app/(group)/x.js", "src/a.js"]);
    find(&r, "npx mocha 'app/(group)/x.test.js' src/a.test.js");
}

#[test]
fn node_test_glob_paths_get_a_note_instead_of_a_command() {
    let dir = route_fixture(
        r#"{"name":"app","scripts":{"test":"node --test"}}"#,
        "import { test } from 'node:test';\nimport { f } from './NAME.js';\ntest('f', () => { f(); });\n",
        &ROUTE_STEMS,
    );
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &ROUTE_SOURCES);
    let cmd = find(&r, "node --test 'app/(group)/x.test.js' src/a.test.js");
    assert_eq!(cmd.covers, vec!["app/(group)/x.test.js", "src/a.test.js"]);
    assert!(
        r.commands
            .iter()
            .all(|c| !c.covers.iter().any(|p| p == "app/[slug]/page.test.js")),
        "{:?}",
        commands(&r)
    );
    assert!(
        r.notes.iter().any(|n| n
            .starts_with("no command emitted for app/[slug]/page.test.js: `node --test`")),
        "{:?}",
        r.notes
    );
}

#[test]
fn playwright_route_segment_paths_are_regex_escaped() {
    let dir = route_fixture(
        r#"{"name":"app","devDependencies":{"@playwright/test":"^1.40"}}"#,
        "import { test } from '@playwright/test';\nimport { f } from './NAME';\ntest('f', () => { f(); });\n",
        &ROUTE_STEMS,
    );
    let db = indexed(dir.path());
    let r = recs(dir.path(), &db, &ROUTE_SOURCES);
    find(
        &r,
        r"npx playwright test 'app/\(group\)/x\.test\.js' 'app/\[slug\]/page\.test\.js' src/a.test.js",
    );
}

#[test]
fn dotted_dirs_and_unloadable_paths_follow_each_runner() {
    let jest = r#"{"name":"app","scripts":{"test":"jest"}}"#;
    let pw = r#"{"name":"app","devDependencies":{"@playwright/test":"^1.40"}}"#;
    let vitest = r#"{"name":"app","devDependencies":{"vitest":"^2"}}"#;
    let body = |module: &str| {
        format!(
            "import {{ test }} from '{module}';\nimport {{ f }} from './NAME.js';\ntest('f', () => {{ f(); }});\n"
        )
    };
    let plain = "import { f } from './NAME.js';\ntest('f', () => { f(); });\n".to_string();
    let cases: [(&str, String, &str, &str, &str); 5] = [
        (
            jest,
            plain.clone(),
            "app/v1.2/x",
            "npx jest --runTestsByPath app/v1.2/x.test.js src/a.test.js",
            "",
        ),
        (
            pw,
            body("@playwright/test"),
            "app/v1.2/x",
            r"npx playwright test 'app/v1\.2/x\.test\.js' src/a.test.js",
            "",
        ),
        (
            r#"{"name":"app","scripts":{"test":"node --test"}}"#,
            body("node:test"),
            "-d/x",
            "node --test src/a.test.js",
            "no command emitted for -d/x.test.js: `node --test` reads an argument starting with `-`",
        ),
        (
            vitest,
            plain.clone(),
            "app/a?b/x",
            "npx vitest run src/a.test.js",
            "no command emitted for app/a?b/x.test.js: vitest loads test files through Vite",
        ),
        (
            r#"{"name":"app","scripts":{"test":"bun test"}}"#,
            body("bun:test"),
            "app/a?b/x",
            "bun test ./src/a.test.js",
            "no command emitted for app/a?b/x.test.js: `bun test` cuts a file argument at `?`",
        ),
    ];
    let mut wrong = Vec::new();
    for (manifest, test_body, stem, expected, note) in cases {
        let dir = route_fixture(manifest, &test_body, &[stem, "src/a"]);
        let db = indexed(dir.path());
        let r = recs(dir.path(), &db, &[&format!("{stem}.js"), "src/a.js"]);
        if commands(&r) != vec![expected] {
            wrong.push(format!("{stem}: commands {:?}", commands(&r)));
        }
        if !note.is_empty() && !r.notes.iter().any(|n| n.starts_with(note)) {
            wrong.push(format!("{stem}: notes {:?}", r.notes));
        }
    }
    // Discovery skips paths containing `\` because they cannot form valid
    // handles, but a legacy index row with `\` must still trigger the runner's
    // unspellable-path note rather than emitting a broken command.
    #[cfg(unix)]
    for (manifest, test_body, expected, note) in [
        (
            vitest,
            plain.clone(),
            "npx vitest run src/a.test.js",
            r"no command emitted for app/a\b/x.test.js: vitest loads test files through Vite",
        ),
        (
            r#"{"name":"app","scripts":{"test":"bun test"}}"#,
            body("bun:test"),
            "bun test ./src/a.test.js",
            r"no command emitted for app/a\b/x.test.js: `bun test` cuts a file argument at `?`",
        ),
    ] {
        let stem = r"app/a\b/x";
        let dir = route_fixture(manifest, &test_body, &[stem, "src/a"]);
        let db = indexed(dir.path());
        for (path, is_test) in [
            (format!("{stem}.js"), false),
            (format!("{stem}.test.js"), true),
        ] {
            db.upsert_file(&FileInfo {
                path,
                language: Language::JavaScript,
                content_hash: "legacy".to_string(),
                is_test,
            })
            .unwrap();
        }
        let r = recs(dir.path(), &db, &[&format!("{stem}.js"), "src/a.js"]);
        if commands(&r) != vec![expected] {
            wrong.push(format!("{stem} (legacy): commands {:?}", commands(&r)));
        }
        if !r.notes.iter().any(|n| n.starts_with(note)) {
            wrong.push(format!("{stem} (legacy): notes {:?}", r.notes));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[cfg(unix)]
#[test]
fn a_test_path_linked_to_a_fifo_does_not_block() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    write(
        &root,
        "package.json",
        r#"{"name":"app","devDependencies":{"jest":"^29"}}"#,
    );
    write(&root, "src/a.js", "export function a() { return 1; }\n");
    let fifo = root.join("pipe");
    let c = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: `c` is a NUL-terminated path that outlives the call.
    assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
    std::os::unix::fs::symlink(&fifo, root.join("src/evil.test.js")).unwrap();

    let (tx, rx) = std::sync::mpsc::channel();
    let worker_root = root.clone();
    std::thread::spawn(move || {
        let db = indexed(&worker_root);
        let r = recs(&worker_root, &db, &["src/evil.test.js"]);
        let _ = tx.send(r);
    });
    let r = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("recommend_tests blocked on a FIFO-backed test path");
    // Package evidence still names jest; only the file read was refused.
    assert_eq!(find(&r, "npx jest src/evil.test.js").framework, "jest");
}
