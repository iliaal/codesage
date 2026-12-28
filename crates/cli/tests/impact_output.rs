use std::process::Command;

#[test]
fn zero_limit_does_not_hide_impact_or_its_summary() {
    let dir = tempfile::tempdir().unwrap();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_codesage"))
            .args(args)
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    run(&["init"]);
    std::fs::write(dir.path().join("a.c"), "void leaf(void) {}\n").unwrap();
    std::fs::write(dir.path().join("b.c"), "void run(void) { leaf(); }\n").unwrap();
    run(&["index", "--no-semantic"]);

    let output = run(&["impact", "leaf", "--limit", "0", "--summary-only"]);
    assert!(output.contains("Summary: 1 affected"), "{output}");
    assert!(output.contains("truncated"), "{output}");
    assert!(!output.contains("No impact"), "{output}");
    assert!(run(&["impact", "run", "--limit", "0"]).contains("No impact detected"));
}
