//! Every advertised MCP tool that emits symbol, reference, or chunk rows
//! carries a legible handle on each row: `handle` on symbol and chunk rows,
//! `from` / `to` on reference rows. The rows are read exactly as an agent
//! would, through `tools/call` on the stdio server.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use codesage_protocol::Handle;
use codesage_storage::Database;
use serde_json::{Value, json};

struct Server {
    child: Child,
    responses: Receiver<String>,
    id: u64,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    fn start(query_embedding: Option<&str>) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_codesage"));
        command
            .args(["mcp", "--direct"])
            .env("CODESAGE_WATCH", "0")
            .env_remove("CODESAGE_MCP_TEST_QUERY_EMBEDDING")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Some(embedding) = query_embedding {
            command.env("CODESAGE_MCP_TEST_QUERY_EMBEDDING", embedding);
        }
        let mut child = command.spawn().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, responses) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if tx.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        let mut server = Self {
            child,
            responses,
            id: 0,
        };
        let initialized = server.request(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25", "capabilities": {},
                "clientInfo": {"name": "handles-test", "version": "1"}
            }),
        );
        assert_eq!(initialized["serverInfo"]["name"], "codesage");
        writeln!(
            server.child.stdin.as_mut().unwrap(),
            "{}",
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        .unwrap();
        server
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        writeln!(
            self.child.stdin.as_mut().unwrap(),
            "{}",
            json!({"jsonrpc": "2.0", "id": self.id, "method": method, "params": params})
        )
        .unwrap();
        loop {
            let line = self
                .responses
                .recv_timeout(Duration::from_secs(30))
                .expect("MCP response within 30 seconds");
            let response: Value = serde_json::from_str(&line).unwrap();
            if response["id"] == self.id {
                assert!(response.get("error").is_none(), "{response}");
                return response["result"].clone();
            }
        }
    }

    fn call(&mut self, project: &Path, tool: &str, mut arguments: Value) -> Value {
        arguments["project"] = json!(project);
        let result = self.request("tools/call", json!({"name": tool, "arguments": arguments}));
        assert_ne!(result["isError"], true, "{tool}: {result}");
        result["structuredContent"].clone()
    }
}

fn run(root: &Path, args: &[&str]) {
    let output = Command::new(env!("CARGO_BIN_EXE_codesage"))
        .args(args)
        .current_dir(root)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "codesage {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn git(root: &Path, args: &[&str]) {
    let output = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn fixture(root: &Path) {
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::create_dir_all(root.join("tests")).unwrap();
    std::fs::create_dir_all(root.join("cluster")).unwrap();
    std::fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"handles_fixture\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::write(
        root.join("src/lib.rs"),
        "pub mod helper;\nuse crate::helper::inner;\npub fn outer() -> u32 { inner() }\n",
    )
    .unwrap();
    for name in ["a", "b", "c", "d", "e"] {
        std::fs::write(
            root.join(format!("cluster/{name}.rs")),
            format!("pub fn cluster_{name}() {{}}\n"),
        )
        .unwrap();
    }
    git(root, &["init", "-q"]);
    for revision in 0..3 {
        std::fs::write(
            root.join("src/helper.rs"),
            format!("pub fn inner() -> u32 {{ 7 }}\n// revision {revision}\n"),
        )
        .unwrap();
        std::fs::write(
            root.join("tests/helper_test.rs"),
            format!(
                "#[test]\nfn checks_inner() {{ assert_eq!(handles_fixture::helper::inner(), 7); }}\n// revision {revision}\n"
            ),
        )
        .unwrap();
        // A Python pair whose test is not a sibling by convention, so it can
        // only be recommended through co-change history and reachability.
        std::fs::write(
            root.join("engine.py"),
            format!("def calculate_payload():\n    return {revision}\n"),
        )
        .unwrap();
        std::fs::write(
            root.join("tests/test_behavior.py"),
            format!(
                "from engine import calculate_payload\n\ndef test_behavior():\n    assert calculate_payload() == {revision}\n"
            ),
        )
        .unwrap();
        git(root, &["add", "."]);
        git(
            root,
            &[
                "-c",
                "user.name=fixture",
                "-c",
                "user.email=fixture@example.test",
                "commit",
                "-qm",
                "fixture",
            ],
        );
    }
    run(root, &["init"]);
    run(root, &["index", "--no-semantic"]);
    run(root, &["git-index", "--full"]);
    // Structural bundles read stored chunk text without inference or attestation.
    // Only the debug-only search test queries these synthetic vectors.
    let db = Database::open_for_model(
        &root.join(".codesage/index.db"),
        &codesage_embed::model::init_embedder().unwrap(),
        4,
    )
    .unwrap();
    for path in ["src/lib.rs", "src/helper.rs"] {
        let body = std::fs::read_to_string(root.join(path)).unwrap();
        db.insert_chunks(
            path,
            "rust",
            &[(&body, 1, body.lines().count() as u32, &[0.1, 0.2, 0.3, 0.4])],
        )
        .unwrap();
    }
}

fn rows<'a>(payload: &'a Value, key: &str, what: &str) -> &'a Vec<Value> {
    let rows = payload[key]
        .as_array()
        .unwrap_or_else(|| panic!("{what}: `{key}` array missing: {payload}"));
    assert!(!rows.is_empty(), "{what}: `{key}` is empty: {payload}");
    rows
}

fn assert_handle(row: &Value, key: &str, prefix: &str, what: &str) -> String {
    let text = row[key]
        .as_str()
        .unwrap_or_else(|| panic!("{what}: row lacks string `{key}`: {row}"));
    assert!(text.starts_with(prefix), "{what}: `{key}` = {text}");
    assert!(
        Handle::parse(text).is_some(),
        "{what}: unparseable `{key}` {text}"
    );
    text.to_string()
}

#[test]
fn structural_row_emitting_tools_carry_handles() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    fixture(&root);
    let mut server = Server::start(None);

    let symbols = server.call(&root, "find_symbol", json!({"name": "inner"}));
    let inner = &rows(&symbols, "results", "find_symbol")[0];
    let inner_handle = assert_handle(inner, "handle", "sym:", "find_symbol");
    assert_eq!(inner_handle, "sym:src/helper.rs#inner");

    let references = server.call(&root, "find_references", json!({"name": "inner"}));
    let mut saw_caller = false;
    for row in rows(&references, "results", "find_references") {
        if row["from_symbol"].is_null() {
            assert!(row.get("from").is_none(), "omitted at file scope: {row}");
        } else {
            let from = assert_handle(row, "from", "sym:", "find_references");
            assert!(
                from == "sym:src/lib.rs#outer" || from == "sym:tests/helper_test.rs#checks_inner",
                "unexpected caller {from}: {row}"
            );
            assert_eq!(row["to"], inner_handle, "{row}");
            saw_caller |= from == "sym:src/lib.rs#outer";
        }
    }
    assert!(saw_caller, "a call row from `outer`: {references}");

    let trace = server.call(
        &root,
        "trace_call_path",
        json!({"from": "outer", "to": "inner"}),
    );
    assert_eq!(trace["found"], true, "{trace}");
    let steps: Vec<String> = rows(&trace, "steps", "trace_call_path")
        .iter()
        .map(|step| assert_handle(step, "handle", "sym:", "trace_call_path"))
        .collect();
    assert_eq!(steps, ["sym:src/lib.rs#outer", "sym:src/helper.rs#inner"]);

    let impact = server.call(
        &root,
        "impact_analysis",
        json!({"target": "outer", "include_siblings": true}),
    );
    for sibling in rows(&impact, "sibling_symbols", "impact_analysis") {
        assert_handle(sibling, "handle", "sym:", "impact_analysis");
    }

    let bundle = server.call(&root, "bundle", json!({"target": "inner"}));
    assert_eq!(bundle["found"], true, "{bundle}");
    for row in rows(&bundle, "primary", "bundle") {
        assert_handle(row, "handle", "chunk:", "bundle");
    }
    for definition in rows(&bundle, "symbol_definitions", "bundle") {
        assert_eq!(
            assert_handle(definition, "handle", "sym:", "bundle"),
            inner_handle
        );
    }

    let features = server.call(&root, "features", json!({}));
    let feature_id = rows(&features, "results", "features")[0]["feature_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(
        matches!(Handle::parse(&feature_id), Some(Handle::Feature { .. })),
        "{feature_id}"
    );
    let bundle = server.call(&root, "bundle", json!({"target": feature_id}));
    assert_eq!(bundle["found"], true, "{bundle}");
    for row in rows(&bundle, "primary", "bundle feature") {
        assert_handle(row, "handle", "chunk:", "bundle feature");
    }

    // File-shaped rows carry `file:` handles.
    let impact = server.call(&root, "impact_analysis", json!({"target": "inner"}));
    for row in rows(&impact, "results", "impact_analysis") {
        assert_eq!(
            assert_handle(row, "handle", "file:", "impact_analysis"),
            format!("file:{}", row["file_path"].as_str().unwrap())
        );
    }

    let deps = server.call(
        &root,
        "list_dependencies",
        json!({"file_path": "src/lib.rs"}),
    );
    assert_eq!(
        assert_handle(&deps, "handle", "file:", "list_dependencies"),
        "file:src/lib.rs"
    );

    let coupling = server.call(
        &root,
        "find_coupling",
        json!({"file_path": "src/helper.rs"}),
    );
    for row in rows(&coupling, "coupled", "find_coupling") {
        assert_eq!(
            assert_handle(row, "handle", "file:", "find_coupling"),
            format!("file:{}", row["file"].as_str().unwrap())
        );
    }

    let risk = server.call(
        &root,
        "assess_risk",
        json!({"targets": ["src/helper.rs"], "verbose": true}),
    );
    let risk = &rows(&risk, "files", "assess_risk")[0];
    assert_eq!(
        assert_handle(risk, "handle", "file:", "assess_risk"),
        "file:src/helper.rs"
    );
    for row in rows(risk, "top_coupled", "assess_risk") {
        assert_handle(row, "handle", "file:", "assess_risk top_coupled");
    }

    let tests = server.call(
        &root,
        "recommend_tests",
        json!({"file_paths": ["engine.py"]}),
    );
    for row in rows(&tests, "coupled", "recommend_tests") {
        assert_eq!(
            assert_handle(row, "handle", "file:", "recommend_tests coupled"),
            format!("file:{}", row["file"].as_str().unwrap())
        );
    }
    // The fixture's reachability walk does not reach the Python test, so the
    // bucket may be empty here; the row shape is pinned by the schema test.
    for row in tests["reachable"].as_array().into_iter().flatten() {
        assert_eq!(
            assert_handle(row, "handle", "file:", "recommend_tests reachable"),
            format!("file:{}", row["path"].as_str().unwrap())
        );
    }

    let trace = server.call(
        &root,
        "from_trace",
        json!({"trace": "thread 'main' panicked at src/helper.rs:1:5:\nboom\n   0: handles_fixture::helper::inner\n             at ./src/helper.rs:1:1\n   1: handles_fixture::outer\n             at ./src/lib.rs:3:1\n"}),
    );
    let mut resolved = 0;
    for frame in rows(&trace, "frames", "from_trace") {
        if frame["status"] == "resolved" {
            let indexed = frame["symbol"]["path"]
                .as_str()
                .or_else(|| frame["file"].as_str())
                .unwrap();
            assert_eq!(
                assert_handle(frame, "handle", "file:", "from_trace"),
                format!("file:{indexed}")
            );
            resolved += 1;
        } else {
            assert!(frame.get("handle").is_none(), "{frame}");
        }
    }
    assert!(resolved > 0, "{trace}");

    let cluster_files: Vec<String> = ["a", "b", "c", "d", "e"]
        .iter()
        .map(|n| format!("cluster/{n}.rs"))
        .collect();
    let diff = server.call(
        &root,
        "assess_risk",
        json!({"targets": cluster_files, "aggregate": true}),
    );
    for cluster in rows(&diff, "clustered_directories", "assess_risk aggregate") {
        assert_eq!(
            assert_handle(cluster, "handle", "dir:", "assess_risk aggregate"),
            format!("dir:{}", cluster["directory"].as_str().unwrap())
        );
        for row in rows(cluster, "top_files", "assess_risk aggregate cluster") {
            assert_handle(row, "handle", "file:", "assess_risk aggregate top_files");
        }
    }
}

// The production binary honors synthetic query embeddings only in debug builds.
// Keep semantic search separate so release still exercises all structural tools.
#[cfg(debug_assertions)]
#[test]
fn semantic_search_rows_carry_handles() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    fixture(&root);
    let mut server = Server::start(Some("0.1,0.2,0.3,0.4"));

    let search = server.call(
        &root,
        "search",
        json!({"query": "inner helper", "limit": 5}),
    );
    for row in rows(&search, "results", "search") {
        let handle = assert_handle(row, "handle", "chunk:", "search");
        assert_eq!(
            handle,
            format!(
                "chunk:{}:{}-{}",
                row["file_path"].as_str().unwrap(),
                row["start_line"],
                row["end_line"]
            )
        );
    }
}

#[cfg(debug_assertions)]
#[test]
fn semantic_search_detail_preserves_rows_and_full_source_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    fixture(&root);
    {
        let db = Database::open_for_model(
            &root.join(".codesage/index.db"),
            &codesage_embed::model::init_embedder().unwrap(),
            4,
        )
        .unwrap();
        for path in ["cluster/a.rs", "cluster/b.rs", "cluster/c.rs"] {
            let body = std::fs::read_to_string(root.join(path)).unwrap();
            db.insert_chunks(path, "rust", &[(&body, 1, 1, &[10.0; 4])])
                .unwrap();
        }
    }
    let mut server = Server::start(Some("0.1,0.2,0.3,0.4"));
    let args = json!({"query": "behavior locator", "limit": 5});
    let standard = server.call(&root, "search", args.clone());
    let full = server.call(
        &root,
        "search",
        json!({"query": "behavior locator", "limit": 5, "detail": "full"}),
    );
    assert_eq!(standard["confidence"], "high");
    assert_eq!(standard["cliff_at"], 2);
    let standard_rows = rows(&standard, "results", "standard search");
    let full_rows = rows(&full, "results", "full search");
    assert_eq!(standard_rows.len(), 5);
    assert_eq!(full_rows.len(), 5);
    for (i, (standard_row, full_row)) in standard_rows.iter().zip(full_rows).enumerate() {
        assert!(full_row["content"].is_string(), "{full_row}");
        let mut expected = full_row.clone();
        if i >= 2 {
            expected.as_object_mut().unwrap().remove("content");
        }
        assert_eq!(*standard_row, expected);
        assert_handle(standard_row, "handle", "chunk:", "projected search");
    }
    let cut = server.call(
        &root,
        "search",
        json!({"query": "behavior locator", "limit": 5, "adaptive_limit": true}),
    );
    assert_eq!(
        rows(&cut, "results", "adaptive search"),
        &standard_rows[..2]
    );
    let compact = server.call(
        &root,
        "search",
        json!({"query": "behavior locator", "limit": 5, "detail": "compact"}),
    );
    let compact_rows = rows(&compact, "results", "compact search");
    assert_eq!(compact_rows.len(), 5);
    assert!(compact_rows.iter().all(|row| row.get("content").is_none()));
}

#[cfg(debug_assertions)]
#[test]
fn semantic_search_more_files_survives_detail_levels_and_respects_tight_budget() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    fixture(&root);
    {
        let db = Database::open_for_model(
            &root.join(".codesage/index.db"),
            &codesage_embed::model::init_embedder().unwrap(),
            4,
        )
        .unwrap();
        for i in 0..24usize {
            let path = format!("rank/d{i:02}/f{i:02}.rs");
            let full_path = root.join(&path);
            std::fs::create_dir_all(full_path.parent().unwrap()).unwrap();
            let body = format!(
                "pub fn ranked_item_{i:02}() {{ /* {} */ }}\n",
                "payload ".repeat(40)
            );
            std::fs::write(&full_path, &body).unwrap();
            let emb = [0.1 + i as f32 * 0.02, 0.2, 0.3, 0.4];
            db.insert_chunks(&path, "rust", &[(&body, 1, 1, &emb)])
                .unwrap();
        }
    }
    let mut server = Server::start(Some("0.1,0.2,0.3,0.4"));

    let standard = server.call(&root, "search", json!({"query": "ranked item"}));
    assert_eq!(rows(&standard, "results", "standard search").len(), 10);
    let expected_more = standard["more_files"]
        .as_array()
        .expect("default limit-10 search must emit more_files")
        .clone();
    assert!(!expected_more.is_empty());

    for detail in ["compact", "full"] {
        let resp = server.call(
            &root,
            "search",
            json!({"query": "ranked item", "detail": detail}),
        );
        assert_eq!(
            resp["more_files"],
            json!(expected_more),
            "more_files must survive detail={detail}: {resp}"
        );
    }

    let tight = server.call(
        &root,
        "search",
        json!({"query": "ranked item", "budget_tokens": 256}),
    );
    let bytes = tight.to_string().len();
    assert!(
        bytes <= 1024,
        "tight search exceeded 1024 bytes: {bytes}: {tight}"
    );
    assert!(tight["cost"]["bytes"].as_u64().unwrap() <= 1024);
    assert!(tight["cost"].get("budget_exceeded").is_none());

    for args in [
        json!({"query": "ranked item", "limit": 5}),
        json!({"query": "ranked item", "limit": 20}),
        json!({"query": "ranked item", "limit": 10, "offset": 10}),
    ] {
        let resp = server.call(&root, "search", args.clone());
        assert!(
            resp.get("more_files").is_none(),
            "unexpected more_files for {args}: {resp}"
        );
    }
}

#[test]
fn list_dependencies_distinguishes_trailing_space_file_handles() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    fixture(&root);
    {
        let db = Database::open(&root.join(".codesage/index.db")).unwrap();
        let spaced_id = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/lib.rs ".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: "spaced-hash".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_references(
            spaced_id,
            &[codesage_protocol::Reference {
                from_file: "src/lib.rs ".to_string(),
                from_symbol: None,
                from_line: None,
                to_name: "spaced_only_dep".to_string(),
                to: None,
                kind: codesage_protocol::ReferenceKind::Import,
                line: 1,
                col: 0,
                is_test: false,
                lazy: false,
                type_checking: false,
                macro_mask: 0,
            }],
        )
        .unwrap();
    }
    let mut server = Server::start(None);

    let plain = server.call(
        &root,
        "list_dependencies",
        json!({"target": "file:src/lib.rs"}),
    );
    assert_eq!(plain["file_path"], "src/lib.rs");
    assert_eq!(plain["handle"], "file:src/lib.rs");
    assert!(
        plain["unresolved_imports"]
            .as_array()
            .into_iter()
            .flatten()
            .all(|imp| imp["target"] != "spaced_only_dep"),
        "plain handle must answer for src/lib.rs: {plain}"
    );

    let spaced = server.call(
        &root,
        "list_dependencies",
        json!({"target": "file:src/lib.rs "}),
    );
    assert_eq!(spaced["file_path"], "src/lib.rs ");
    assert_eq!(spaced["handle"], "file:src/lib.rs ");
    let spaced_unresolved: Vec<&str> = spaced["unresolved_imports"]
        .as_array()
        .expect("unresolved_imports array")
        .iter()
        .filter_map(|imp| imp["target"].as_str())
        .collect();
    assert_eq!(
        spaced_unresolved,
        vec!["spaced_only_dep"],
        "trailing-space handle must answer for src/lib.rs : {spaced}"
    );

    // A working-tree-only bare file with a trailing space must NOT collapse to an indexed trimmed file.
    std::fs::write(root.join("src/helper.rs "), "pub fn unindexed_space() {}\n").unwrap();
    let wt_spaced = server.call(
        &root,
        "list_dependencies",
        json!({"target": "src/helper.rs "}),
    );
    assert_eq!(wt_spaced["file_path"], "src/helper.rs ");
    assert_eq!(
        wt_spaced["found"], false,
        "unindexed working-tree bare path with trailing space must not answer for indexed src/helper.rs: {wt_spaced}"
    );
}
