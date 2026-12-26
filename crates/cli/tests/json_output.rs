//! CLI `--json` output-shape regression tests.
//!
//! CLI list results must use the MCP `{"results": [...]}` envelope.
//! This suite excludes `search`, which requires an embedding model.

use std::path::Path;
use std::process::Command;

fn init_project(dir: &Path) {
    let out = Command::new(env!("CARGO_BIN_EXE_codesage"))
        .arg("init")
        .current_dir(dir)
        .output()
        .expect("spawn codesage init");
    assert!(
        out.status.success(),
        "codesage init failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn assert_results_envelope(args: &[&str]) {
    let dir = tempfile::tempdir().unwrap();
    init_project(dir.path());

    let out = Command::new(env!("CARGO_BIN_EXE_codesage"))
        .args(args)
        .arg("--json")
        .current_dir(dir.path())
        .output()
        .expect("spawn codesage");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{args:?} failed; stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let value: serde_json::Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("{args:?} emitted invalid JSON ({e}):\n{stdout}"));
    let obj = value
        .as_object()
        .unwrap_or_else(|| panic!("{args:?} must emit an object envelope, got:\n{stdout}"));
    assert!(
        obj.get("results").is_some_and(serde_json::Value::is_array),
        "{args:?} must emit {{\"results\": [...]}}, got:\n{stdout}"
    );
}

#[test]
fn find_symbol_json_uses_results_envelope() {
    assert_results_envelope(&["find-symbol", "no_such_symbol"]);
}

#[test]
fn find_symbol_rejects_unknown_kind() {
    let dir = tempfile::tempdir().unwrap();
    init_project(dir.path());

    let out = Command::new(env!("CARGO_BIN_EXE_codesage"))
        .args(["find-symbol", "no_such_symbol", "--kind", "bogus"])
        .current_dir(dir.path())
        .output()
        .expect("spawn codesage");
    let stderr = String::from_utf8_lossy(&out.stderr);

    assert!(!out.status.success(), "unknown kind must fail");
    assert!(
        stderr.contains("unknown symbol kind: bogus"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn find_references_json_uses_results_envelope() {
    assert_results_envelope(&["find-references", "no_such_symbol"]);
}

#[test]
fn status_json_covers_prose_fields() {
    let dir = tempfile::tempdir().unwrap();
    init_project(dir.path());

    let out = Command::new(env!("CARGO_BIN_EXE_codesage"))
        .args(["status", "--json"])
        .current_dir(dir.path())
        .output()
        .expect("spawn codesage status");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "status --json failed; stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let v: serde_json::Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("status --json emitted invalid JSON ({e}):\n{stdout}"));
    for key in [
        "project_root",
        "database",
        "files",
        "symbols",
        "references",
        "chunks",
        "drift",
        "drift_summary",
        "semantic",
    ] {
        assert!(
            v.get(key).is_some(),
            "status --json must carry `{key}`, got:\n{stdout}"
        );
    }
    assert!(
        v["files"].is_u64(),
        "counts serialize as numbers:\n{stdout}"
    );
    assert!(
        v["drift"].get("kind").is_some(),
        "drift must be the structured DriftReport:\n{stdout}"
    );
    // Fresh `codesage init` in a non-git tempdir: no chunk table yet.
    assert_eq!(v["semantic"]["state"], "missing", "got:\n{stdout}");
    assert!(
        v["semantic"]["model"].is_string(),
        "semantic.model must name the configured model:\n{stdout}"
    );
}

#[test]
fn status_prose_output_is_unchanged_by_default() {
    let dir = tempfile::tempdir().unwrap();
    init_project(dir.path());

    let out = Command::new(env!("CARGO_BIN_EXE_codesage"))
        .arg("status")
        .current_dir(dir.path())
        .output()
        .expect("spawn codesage status");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success());
    for prefix in [
        "Project root: ",
        "Database: ",
        "Files:      ",
        "Symbols:    ",
        "References: ",
        "Chunks:     ",
        "Drift:      ",
        "Semantic:   ",
    ] {
        assert!(
            stdout.lines().any(|l| l.starts_with(prefix)),
            "prose status must keep the `{prefix}` line, got:\n{stdout}"
        );
    }
}

#[test]
fn similar_json_uses_results_envelope() {
    assert_results_envelope(&["similar", "no_such_symbol"]);
}

#[test]
fn features_list_searches_the_text_of_one_tag() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir(root.join("src")).unwrap();
    std::fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"tag-demo\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    std::fs::write(root.join("src/main.rs"), "fn main() {}\n").unwrap();
    init_project(root);

    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_codesage"))
            .current_dir(root)
            .env("CODESAGE_WATCH", "0")
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    };
    run(&["index", "--no-semantic"]);

    for (tag, expected) in [("CLI", 1), ("\"cli\"", 0), ("cli\",\"rust", 0)] {
        let out = run(&["features-list", "--tag", tag, "--json"]);
        let parsed: serde_json::Value = serde_json::from_slice(&out).unwrap();
        let results = parsed["results"].as_array().unwrap();
        assert_eq!(results.len(), expected, "tag {tag:?}: {results:?}");
        if let Some(feature) = results.first() {
            assert_eq!(feature["tags"], serde_json::json!(["cli", "rust"]));
        }
    }
}

#[test]
fn cli_find_symbol_and_find_references_accept_private_method_names_and_handles() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir(root.join("src")).unwrap();
    std::fs::write(
        root.join("src/store.ts"),
        "class Alpha {\n  #save() {}\n  run() { this.#save(); }\n}\n\
         class Beta {\n  #save() {}\n  run() { this.#save(); }\n}\n",
    )
    .unwrap();
    init_project(root);

    let run = |args: &[&str]| -> serde_json::Value {
        let out = Command::new(env!("CARGO_BIN_EXE_codesage"))
            .current_dir(root)
            .env("CODESAGE_WATCH", "0")
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "{args:?} emitted invalid JSON ({e}): {}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    };
    let idx = Command::new(env!("CARGO_BIN_EXE_codesage"))
        .current_dir(root)
        .env("CODESAGE_WATCH", "0")
        .args(["index", "--no-semantic"])
        .output()
        .unwrap();
    assert!(
        idx.status.success(),
        "index failed: {}",
        String::from_utf8_lossy(&idx.stderr)
    );

    let alpha_handle = "sym:src/store.ts#Alpha.%23save";
    let beta_handle = "sym:src/store.ts#Beta.%23save";

    let by_bare = run(&["find-symbol", "#save", "--json"]);
    assert_eq!(by_bare["results"].as_array().unwrap().len(), 2, "{by_bare}");

    for target in ["Alpha.#save", alpha_handle] {
        let sym = run(&["find-symbol", target, "--json"]);
        let rows = sym["results"].as_array().unwrap();
        assert_eq!(rows.len(), 1, "{target}: {sym}");
        assert_eq!(rows[0]["name"], "#save");
        assert_eq!(rows[0]["qualified_name"], "Alpha.#save");
        assert_eq!(rows[0]["handle"], alpha_handle);
    }

    let bare_refs = run(&["find-references", "#save", "--json"]);
    let bare_rows = bare_refs["results"].as_array().unwrap();
    assert_eq!(bare_rows.len(), 2, "{bare_refs}");
    assert!(
        bare_rows
            .iter()
            .any(|r| r["from_symbol"] == "Alpha.run" && r["to"] == alpha_handle),
        "{bare_refs}"
    );
    assert!(
        bare_rows
            .iter()
            .any(|r| r["from_symbol"] == "Beta.run" && r["to"] == beta_handle),
        "{bare_refs}"
    );

    for target in ["Alpha.#save", alpha_handle] {
        let refs = run(&["find-references", target, "--json"]);
        let rows = refs["results"].as_array().unwrap();
        assert_eq!(rows.len(), 1, "{target}: {refs}");
        assert_eq!(rows[0]["from_symbol"], "Alpha.run");
        assert_eq!(rows[0]["to"], alpha_handle);
    }
}
