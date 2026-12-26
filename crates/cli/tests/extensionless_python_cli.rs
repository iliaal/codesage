#![cfg(unix)]

use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver},
    thread,
    time::{Duration, Instant},
};

use codesage_storage::Database;
use serde_json::{Value, json};

fn git(root: &Path, args: &[&str]) {
    let out = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .expect("git runs");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn codesage_json(root: &Path, args: &[&str]) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_codesage"))
        .current_dir(root)
        .args(args)
        .output()
        .expect("codesage runs");
    assert!(
        out.status.success(),
        "codesage {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("valid json")
}

struct Session {
    child: Child,
    responses: Receiver<Value>,
    log: PathBuf,
}

impl Session {
    fn new(root: &Path) -> Self {
        let log = root.join(".codesage/mcp.log");
        let mut child = Command::new(env!("CARGO_BIN_EXE_codesage"))
            .args(["mcp", "--direct"])
            .current_dir(root)
            .env("CODESAGE_WATCH", "1")
            .env("CODESAGE_TEST_IGNORE_HOST_LOAD", "1")
            .env("REINDEX_DEBOUNCE", "1000")
            .env("CODESAGE_WATCH_IDLE_SECS", "0")
            .env("RUST_LOG", "info")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(fs::File::create(&log).unwrap())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, responses) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let value = serde_json::from_str(&line.unwrap()).unwrap();
                if tx.send(value).is_err() {
                    break;
                }
            }
        });
        let mut session = Self {
            child,
            responses,
            log,
        };
        session.send(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "shebang-cli-test", "version": "1"}
            }
        }));
        session.receive(1);
        session.send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        session
    }

    fn send(&mut self, value: Value) {
        let stdin = self.child.stdin.as_mut().unwrap();
        writeln!(stdin, "{value}").unwrap();
        stdin.flush().unwrap();
    }

    fn receive(&self, id: u64) {
        let response = self
            .responses
            .recv_timeout(Duration::from_secs(30))
            .unwrap();
        assert_eq!(response["id"], id, "{response}");
        assert!(response.get("error").is_none(), "{response}");
        assert_ne!(response["result"]["isError"], true, "{response}");
    }

    fn wait(&self, condition: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(120);
        while !condition() {
            assert!(
                Instant::now() < deadline,
                "watcher did not converge:\n{}",
                fs::read_to_string(&self.log).unwrap()
            );
            thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn cli_index_status_and_live_watcher_agree_on_extensionless_python_shebangs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();

    git(root, &["init", "-q"]);
    git(root, &["config", "user.email", "cli@example.invalid"]);
    git(root, &["config", "user.name", "CLI"]);
    git(root, &["config", "commit.gpgsign", "false"]);
    fs::create_dir_all(root.join(".git/disabled-hooks")).unwrap();
    git(root, &["config", "core.hooksPath", ".git/disabled-hooks"]);

    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("bench")).unwrap();
    fs::create_dir_all(root.join("bin")).unwrap();
    fs::write(root.join("src/lib.rs"), "pub fn initial() {}\n").unwrap();
    fs::write(
        root.join("bench/codesage-bench-runner"),
        "#!/usr/bin/env python3\ndef project_head_sha():\n    return 'abc'\n",
    )
    .unwrap();
    fs::write(root.join("bin/morph"), "plain text\n").unwrap();
    fs::write(root.join("Makefile"), "all:\n\techo hi\n").unwrap();
    git(root, &["add", "-A"]);
    git(root, &["commit", "-q", "-m", "initial"]);

    fs::create_dir_all(root.join(".codesage")).unwrap();
    fs::write(
        root.join(".codesage/config.toml"),
        "[embedding]\nmodel = \"\"\ndevice = \"cpu\"\n[index]\nwatch = true\n",
    )
    .unwrap();

    let idx = Command::new(env!("CARGO_BIN_EXE_codesage"))
        .current_dir(root)
        .args(["index", "--no-semantic", "--no-features"])
        .output()
        .unwrap();
    assert!(
        idx.status.success(),
        "{}",
        String::from_utf8_lossy(&idx.stderr)
    );

    let sym = codesage_json(root, &["find-symbol", "project_head_sha", "--json"]);
    let results = sym["results"].as_array().unwrap();
    assert_eq!(results.len(), 1, "{sym}");
    assert_eq!(results[0]["file_path"], "bench/codesage-bench-runner");

    let status = codesage_json(root, &["status", "--json"]);
    assert_eq!(status["drift"]["kind"], "fresh", "{status}");
    assert_eq!(status["drift"]["indexed_files_behind"], 0, "{status}");

    // Committing a new tracked extensionless Python script shows up in `status`.
    fs::write(
        root.join("bin/added-tool"),
        "#!/usr/bin/env python3.12\ndef added_tool():\n    return 1\n",
    )
    .unwrap();
    git(root, &["add", "bin/added-tool"]);
    git(root, &["commit", "-q", "-m", "add extensionless tool"]);

    let status_behind = codesage_json(root, &["status", "--json"]);
    assert_eq!(
        status_behind["drift"]["kind"], "behind_head",
        "{status_behind}"
    );
    assert_eq!(
        status_behind["drift"]["indexed_files_behind"], 1,
        "{status_behind}"
    );
    assert_eq!(
        status_behind["drift"]["indexed_files_behind_sample"],
        json!(["bin/added-tool"]),
        "{status_behind}"
    );

    let reidx = Command::new(env!("CARGO_BIN_EXE_codesage"))
        .current_dir(root)
        .args(["index", "--no-semantic", "--no-features"])
        .output()
        .unwrap();
    assert!(
        reidx.status.success(),
        "{}",
        String::from_utf8_lossy(&reidx.stderr)
    );
    let status_fresh = codesage_json(root, &["status", "--json"]);
    assert_eq!(status_fresh["drift"]["kind"], "fresh", "{status_fresh}");
    assert_eq!(
        status_fresh["drift"]["indexed_files_behind"], 0,
        "{status_fresh}"
    );

    // Start the live watcher and verify untracked add, shebang add/remove, and delete.
    let db = Database::open(&root.join(".codesage/index.db")).unwrap();
    let mut session = Session::new(root);
    session.send(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "find_symbol",
            "arguments": {"project": root, "name": "initial"}
        }
    }));
    session.receive(2);
    session.wait(|| {
        fs::read_to_string(&session.log)
            .map(|log| log.contains("statewatcher started"))
            .unwrap_or(false)
    });

    // Untracked extensionless Python script add.
    fs::write(
        root.join("bin/untracked"),
        "#!/usr/bin/env python3\ndef untracked_fn():\n    return 4\n",
    )
    .unwrap();
    session.wait(|| db.symbol_exists("untracked_fn").unwrap());

    // Adding a Python shebang to a previously plain extensionless file.
    fs::write(
        root.join("bin/morph"),
        "#!/usr/bin/env -S FOO=1 python3\ndef morph_fn():\n    return 5\n",
    )
    .unwrap();
    session.wait(|| db.symbol_exists("morph_fn").unwrap());

    // Removing the Python shebang purges the file from the index.
    fs::write(root.join("bin/morph"), "plain text again\n").unwrap();
    session.wait(|| {
        !db.symbol_exists("morph_fn").unwrap() && db.get_file_hash("bin/morph").unwrap().is_none()
    });

    // Deleting a previously indexed extensionless script purges it without a first line.
    fs::remove_file(root.join("bin/untracked")).unwrap();
    session.wait(|| {
        !db.symbol_exists("untracked_fn").unwrap()
            && db.get_file_hash("bin/untracked").unwrap().is_none()
    });
}
