//! Git-history integration tests using this repository and controlled temporary histories.
//! Repository smoke assertions permit changing history; fixtures check exact semantics.

use std::path::PathBuf;
use std::process::Command;

use codesage_graph::{
    IndexMode, changed_files_since, feature_touched_since, find_coupling, git_history_index,
    git_history_index_with_options,
};
use codesage_protocol::{FeatureFileRef, FeatureFileRole};
use codesage_storage::Database;

fn codesage_repo_root() -> PathBuf {
    PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("run tests with Cargo"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn codesage_repo_with_git() -> Option<PathBuf> {
    let root = codesage_repo_root();
    let git_marker = root.join(".git");
    match std::fs::symlink_metadata(&git_marker) {
        Ok(_) => Some(root),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let reason = format!("codesage repo has no .git/ at {}", root.display());
            assert!(
                std::env::var_os("CI").is_none(),
                "precondition missing under CI: {reason}"
            );
            eprintln!("skipping: {reason}");
            None
        }
        Err(error) => panic!(
            "cannot inspect {} for git integration test: {error}",
            git_marker.display()
        ),
    }
}

fn init_hermetic_repo(root: &std::path::Path) {
    run_git(root, &["init", "-q"]);
    run_git(root, &["config", "user.email", "review@example.invalid"]);
    run_git(root, &["config", "user.name", "Review"]);
    // Isolate temporary repositories from global signing and hook configuration.
    run_git(root, &["config", "commit.gpgsign", "false"]);
    std::fs::create_dir_all(root.join(".git/disabled-hooks")).unwrap();
    run_git(root, &["config", "core.hooksPath", ".git/disabled-hooks"]);
}

fn run_git(root: &std::path::Path, args: &[&str]) {
    let status = Command::new("git")
        .args(args)
        .current_dir(root)
        .status()
        .expect("git command starts");
    assert!(status.success(), "git {:?} failed", args);
}

#[test]
#[cfg(unix)]
fn init_hermetic_repo_ignores_hooks_left_in_git_hooks_dir() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);

    let hook = root.join(".git/hooks/pre-commit");
    std::fs::write(&hook, "#!/bin/sh\nexit 42\n").unwrap();
    let mut perms = std::fs::metadata(&hook).unwrap().permissions();
    perms.set_mode(perms.mode() | 0o111);
    std::fs::set_permissions(&hook, perms).unwrap();

    std::fs::write(root.join("a.rs"), "fn a() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "commit ignores disabled hook"]);
}

#[test]
fn indexer_runs_against_codesage_repo_and_populates_tables() {
    let Some(root) = codesage_repo_with_git() else {
        return;
    };

    let db = Database::open_in_memory().unwrap();
    let stats = git_history_index(&db, &root).expect("git-index on codesage repo must succeed");

    assert!(
        stats.commits_scanned > 0,
        "expected > 0 commits, got {}",
        stats.commits_scanned
    );
    assert!(
        stats.files_tracked > 0,
        "expected > 0 files tracked, got {}",
        stats.files_tracked
    );

    let cargo_toml = db.git_file("Cargo.toml").unwrap();
    if let Some(row) = cargo_toml {
        assert!(row.total_commits >= 1);
        assert!(row.churn_score >= 0.0);
        assert!(row.fix_count <= row.total_commits);
    }

    let _ = find_coupling(&db, "crates/storage/src/schema.rs", 5)
        .expect("find_coupling must return Ok even when empty");
}

#[test]
fn own_repo_indexer_is_idempotent() {
    let Some(root) = codesage_repo_with_git() else {
        return;
    };
    let db = Database::open_in_memory().unwrap();
    let first = git_history_index(&db, &root).unwrap();
    let second = git_history_index(&db, &root).unwrap();
    assert_eq!(first.commits_scanned, second.commits_scanned);
    assert_eq!(first.files_tracked, second.files_tracked);
    assert_eq!(first.co_change_pairs, second.co_change_pairs);
}

#[test]
fn incremental_after_full_is_noop_when_head_unchanged() {
    let Some(root) = codesage_repo_with_git() else {
        return;
    };
    let db = Database::open_in_memory().unwrap();
    let full = git_history_index_with_options(&db, &root, &[], IndexMode::Full).unwrap();
    assert!(full.files_tracked > 0);

    let incr = git_history_index_with_options(&db, &root, &[], IndexMode::Incremental).unwrap();
    assert_eq!(incr.commits_scanned, 0);
    assert_eq!(incr.files_tracked, 0);
    assert_eq!(incr.co_change_pairs, 0);

    let state = db.get_git_index_state().unwrap();
    assert!(
        state.is_some(),
        "state should still be present after no-op incremental"
    );
}

#[test]
fn incremental_without_state_falls_back_to_full() {
    let Some(root) = codesage_repo_with_git() else {
        return;
    };
    let db = Database::open_in_memory().unwrap();
    let stats = git_history_index_with_options(&db, &root, &[], IndexMode::Incremental).unwrap();
    assert!(stats.commits_scanned > 0);
    assert!(stats.files_tracked > 0);
    assert!(db.get_git_index_state().unwrap().is_some());
}

#[test]
fn incremental_after_new_commit_updates_existing_state_hermetically() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);

    std::fs::write(root.join("a.rs"), "fn a() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "first"]);

    let db = Database::open_in_memory().unwrap();
    let full = git_history_index_with_options(&db, root, &[], IndexMode::Full).unwrap();
    assert_eq!(full.commits_scanned, 1);
    assert_eq!(full.files_tracked, 1);
    let (first_sha, _) = db.get_git_index_state().unwrap().expect("state after full");

    std::fs::write(root.join("a.rs"), "fn a() { let _ = 1; }\n").unwrap();
    std::fs::write(root.join("b.rs"), "fn b() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "second"]);

    let incr = git_history_index_with_options(&db, root, &[], IndexMode::Incremental).unwrap();
    assert_eq!(
        incr.commits_scanned, 1,
        "incremental should scan only the commit after the recorded SHA"
    );
    assert_eq!(incr.files_tracked, 2);
    let a = db.git_file("a.rs").unwrap().expect("a.rs row after incr");
    let b = db.git_file("b.rs").unwrap().expect("b.rs row after incr");
    assert_eq!(a.total_commits, 2);
    assert_eq!(b.total_commits, 1);

    let (second_sha, _) = db
        .get_git_index_state()
        .unwrap()
        .expect("state after incremental");
    assert_ne!(second_sha, first_sha);
}

#[test]
fn auto_mode_matches_full_on_fresh_db() {
    let Some(root) = codesage_repo_with_git() else {
        return;
    };
    let db_full = Database::open_in_memory().unwrap();
    let full = git_history_index_with_options(&db_full, &root, &[], IndexMode::Full).unwrap();

    let db_auto = Database::open_in_memory().unwrap();
    let auto = git_history_index_with_options(&db_auto, &root, &[], IndexMode::Auto).unwrap();

    assert_eq!(full.commits_scanned, auto.commits_scanned);
    assert_eq!(full.files_tracked, auto.files_tracked);
    assert_eq!(full.co_change_pairs, auto.co_change_pairs);
}

#[test]
fn extra_excludes_skip_git_history_files() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);

    std::fs::create_dir_all(root.join("keep")).unwrap();
    std::fs::create_dir_all(root.join("skip")).unwrap();
    std::fs::write(root.join("keep/a.rs"), "fn keep() {}\n").unwrap();
    std::fs::write(root.join("skip/b.rs"), "fn skip() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "initial"]);

    let db = Database::open_in_memory().unwrap();
    let excludes = vec!["skip/**".to_string()];
    let stats = git_history_index_with_options(&db, root, &excludes, IndexMode::Full).unwrap();

    assert_eq!(stats.files_tracked, 1);
    assert!(db.git_file("keep/a.rs").unwrap().is_some());
    assert!(db.git_file("skip/b.rs").unwrap().is_none());
}

#[test]
fn changed_files_since_returns_only_files_touched_after_ref() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);

    std::fs::write(root.join("stable.rs"), "fn stable() {}\n").unwrap();
    std::fs::write(root.join("changed.rs"), "fn before() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "first"]);

    std::fs::write(root.join("changed.rs"), "fn after() {}\n").unwrap();
    std::fs::write(root.join("added.rs"), "fn added() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "second"]);

    let changed = changed_files_since(root, "HEAD~1").unwrap();
    assert!(
        changed.contains("changed.rs"),
        "modified file missing: {changed:?}"
    );
    assert!(
        changed.contains("added.rs"),
        "added file missing: {changed:?}"
    );
    assert!(
        !changed.contains("stable.rs"),
        "untouched file should not appear: {changed:?}"
    );
    assert_eq!(changed.len(), 2, "exactly two changed files: {changed:?}");
}

#[test]
fn changed_files_since_keeps_both_endpoints_of_a_committed_rename() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);
    // Pin rename detection so the fixture fails without --no-renames
    // regardless of the developer's global diff.renames.
    run_git(root, &["config", "diff.renames", "true"]);

    std::fs::write(root.join("lib.rs"), "fn same() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "first"]);

    run_git(root, &["mv", "lib.rs", "renamed.rs"]);
    run_git(root, &["commit", "-qm", "rename"]);

    let changed = changed_files_since(root, "HEAD~1").unwrap();
    assert!(
        changed.contains("lib.rs"),
        "rename source missing: {changed:?}"
    );
    assert!(
        changed.contains("renamed.rs"),
        "rename destination missing: {changed:?}"
    );
    assert_eq!(changed.len(), 2, "exactly both endpoints: {changed:?}");

    let files = vec![FeatureFileRef {
        path: "lib.rs".to_string(),
        role: FeatureFileRole::Entry,
        reason: None,
    }];
    assert!(
        feature_touched_since(&files, &changed),
        "a slice whose entry was renamed away is touched"
    );
}

#[test]
fn incremental_falls_back_to_full_when_history_rewritten() {
    // Rewritten ancestry requires replacement, not additive history updates.
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);

    std::fs::write(root.join("a.rs"), "fn a() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "first"]);
    std::fs::write(root.join("b.rs"), "fn b() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "second adds b"]);

    let db = Database::open_in_memory().unwrap();
    let full = git_history_index_with_options(&db, root, &[], IndexMode::Full).unwrap();
    assert_eq!(full.commits_scanned, 2);
    assert!(db.git_file("b.rs").unwrap().is_some());
    let (stale_sha, _) = db.get_git_index_state().unwrap().expect("state after full");

    // Keep the abandoned SHA available as an object while removing it from HEAD's ancestry.
    run_git(root, &["reset", "--hard", "HEAD~1"]);
    std::fs::write(root.join("a.rs"), "fn a() { let _ = 1; }\n").unwrap();
    std::fs::write(root.join("c.rs"), "fn c() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "rewritten second adds c"]);

    let incr = git_history_index_with_options(&db, root, &[], IndexMode::Incremental).unwrap();

    assert_eq!(
        incr.commits_scanned, 2,
        "fallback must rescan the entire rewritten history"
    );
    let (new_sha, _) = db
        .get_git_index_state()
        .unwrap()
        .expect("state after fallback");
    assert_ne!(
        new_sha, stale_sha,
        "state must be restamped to the new HEAD"
    );

    assert!(
        db.git_file("b.rs").unwrap().is_none(),
        "b.rs only exists on the abandoned history line"
    );

    let db_fresh = Database::open_in_memory().unwrap();
    let fresh = git_history_index_with_options(&db_fresh, root, &[], IndexMode::Full).unwrap();
    assert_eq!(incr.commits_scanned, fresh.commits_scanned);
    assert_eq!(incr.files_tracked, fresh.files_tracked);
    assert_eq!(incr.co_change_pairs, fresh.co_change_pairs);
    for path in ["a.rs", "c.rs"] {
        let got = db
            .git_file(path)
            .unwrap()
            .unwrap_or_else(|| panic!("{path} missing after fallback"));
        let want = db_fresh
            .git_file(path)
            .unwrap()
            .unwrap_or_else(|| panic!("{path} missing from pristine full scan"));
        assert_eq!(got.total_commits, want.total_commits, "{path}");
        assert_eq!(got.fix_count, want.fix_count, "{path}");
        // Scans run against slightly different wall-clock times.
        assert!(
            (got.churn_score - want.churn_score).abs() < 1e-3,
            "{path}: churn {} vs pristine {}",
            got.churn_score,
            want.churn_score
        );
    }
}

/// Keep the decay-materiality check aligned with the production time constant.
const DECAY_TAU_SECS: f64 = 180.0 * 86_400.0;

#[test]
fn full_then_incremental_matches_pristine_full_scan() {
    // Near-simultaneous passes can hide a no-op decay. A forced timestamp gap
    // and a file untouched by phase two make the decay factor independently measurable.
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);

    let commit_pair = |subject: &str, body_a: &str, body_b: &str| {
        std::fs::write(root.join("a.rs"), body_a).unwrap();
        std::fs::write(root.join("b.rs"), body_b).unwrap();
        run_git(root, &["add", "."]);
        run_git(root, &["commit", "-qm", subject]);
    };

    commit_pair("feat: one", "fn a() {}\n", "fn b() {}\n");
    commit_pair(
        "feat: two",
        "fn a() { let _ = 1; }\n",
        "fn b() { let _ = 1; }\n",
    );
    commit_pair(
        "feat: three",
        "fn a() { let _ = 2; }\n",
        "fn b() { let _ = 2; }\n",
    );
    // No later deltas: this file isolates the decay factor.
    std::fs::write(root.join("c.rs"), "fn c() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "feat: c only"]);

    let db_incr = Database::open_in_memory().unwrap();
    let full_part = git_history_index_with_options(&db_incr, root, &[], IndexMode::Full).unwrap();
    assert_eq!(full_part.commits_scanned, 4);
    assert_eq!(full_part.co_change_pairs, 1);

    let (_, full_stamp) = db_incr
        .get_git_index_state()
        .unwrap()
        .expect("state after full");
    let c_churn_full = db_incr
        .git_file("c.rs")
        .unwrap()
        .expect("c.rs after full")
        .churn_score;

    // A three-second gap exceeds the two-second timestamp-truncation uncertainty.
    std::thread::sleep(std::time::Duration::from_millis(3200));

    // One co-change falls below the threshold alone but must update an existing pair.
    commit_pair(
        "fix: four",
        "fn a() { let _ = 3; }\n",
        "fn b() { let _ = 3; }\n",
    );
    std::fs::write(root.join("a.rs"), "fn a() { let _ = 4; }\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "feat: five"]);

    let incr = git_history_index_with_options(&db_incr, root, &[], IndexMode::Incremental).unwrap();
    assert_eq!(
        incr.commits_scanned, 2,
        "incremental must scan only the two commits after the recorded SHA"
    );

    // Independent timestamp truncation permits a ±2s gap error; the bounds reject no decay.
    let (_, incr_stamp) = db_incr
        .get_git_index_state()
        .unwrap()
        .expect("state after incremental");
    let c_churn_incr = db_incr
        .git_file("c.rs")
        .unwrap()
        .expect("c.rs after incremental")
        .churn_score;
    let stamped_gap = (incr_stamp - full_stamp) as f64;
    assert!(
        stamped_gap >= 3.0,
        "the sleep must guarantee a >=3s stamped gap, got {stamped_gap}"
    );
    let upper = c_churn_full * (-(stamped_gap - 2.0) / DECAY_TAU_SECS).exp();
    let lower = c_churn_full * (-(stamped_gap + 2.0) / DECAY_TAU_SECS).exp();
    // The no-decay result exceeds `upper` by about 6.4e-8 * w0, well above f64 rounding.
    assert!(
        c_churn_full - upper > c_churn_full * 1e-8,
        "bound must be distinguishable from the undecayed value: w0={c_churn_full} upper={upper}"
    );
    assert!(
        c_churn_incr <= upper,
        "incremental must decay stored weights across the phase gap: \
         w0={c_churn_full} w1={c_churn_incr} upper={upper} gap={stamped_gap}s"
    );
    assert!(
        c_churn_incr >= lower,
        "decay overshoot: w1={c_churn_incr} lower={lower} gap={stamped_gap}s"
    );

    let db_full = Database::open_in_memory().unwrap();
    git_history_index_with_options(&db_full, root, &[], IndexMode::Full).unwrap();

    for path in ["a.rs", "b.rs", "c.rs"] {
        let got = db_incr
            .git_file(path)
            .unwrap()
            .unwrap_or_else(|| panic!("{path} missing after incremental"));
        let want = db_full
            .git_file(path)
            .unwrap()
            .unwrap_or_else(|| panic!("{path} missing from pristine full scan"));
        assert_eq!(
            got.total_commits, want.total_commits,
            "{path}: total_commits"
        );
        assert_eq!(got.fix_count, want.fix_count, "{path}: fix_count");
        // Allow small wall-clock differences between scans.
        assert!(
            (got.churn_score - want.churn_score).abs() < 1e-3,
            "{path}: churn {} vs pristine {}",
            got.churn_score,
            want.churn_score
        );
    }

    let got_pairs = db_incr.co_changes_for("a.rs", 10).unwrap();
    let want_pairs = db_full.co_changes_for("a.rs", 10).unwrap();
    assert_eq!(
        got_pairs.len(),
        1,
        "one co-change pair expected: {got_pairs:?}"
    );
    assert_eq!(want_pairs.len(), 1);
    assert_eq!(got_pairs[0].file, "b.rs");
    assert_eq!(
        got_pairs[0].count, 4,
        "pair-exists accumulate branch must fire"
    );
    assert_eq!(got_pairs[0].count, want_pairs[0].count);
    assert!(
        (got_pairs[0].weight - want_pairs[0].weight).abs() < 1e-3,
        "co-change weight {} vs pristine {}",
        got_pairs[0].weight,
        want_pairs[0].weight
    );
}

/// Commit the working tree with both git dates pinned to `unix_ts`, so the
/// indexer's 90-day window numbering sees controlled timestamps.
fn commit_at(root: &std::path::Path, subject: &str, unix_ts: i64) {
    run_git(root, &["add", "."]);
    // Git's internal date format: `<unix-timestamp> <tz-offset>`.
    let date = format!("{unix_ts} +0000");
    let status = Command::new("git")
        .args(["commit", "-qm", subject])
        .env("GIT_AUTHOR_DATE", &date)
        .env("GIT_COMMITTER_DATE", &date)
        .current_dir(root)
        .status()
        .expect("git commit starts");
    assert!(status.success(), "git commit at {unix_ts} failed");
}

const DAY: i64 = 86_400;
const WINDOW: i64 = 90 * DAY;

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64
}

fn commit_pair_at(root: &std::path::Path, tag: u32, ts: i64) {
    std::fs::write(root.join("a.rs"), format!("fn a() {{ let _ = {tag}; }}\n")).unwrap();
    std::fs::write(root.join("b.rs"), format!("fn b() {{ let _ = {tag}; }}\n")).unwrap();
    commit_at(root, &format!("feat: {tag}"), ts);
}

/// Every recurrence-bearing column of the (a.rs, b.rs) row.
fn pair_state(db: &Database) -> (u32, u32, u64, Option<i64>, Option<i64>) {
    let rows = db.co_changes_for("a.rs", 10).unwrap();
    assert_eq!(rows.len(), 1, "exactly one pair expected: {rows:?}");
    assert_eq!(rows[0].file, "b.rs");
    let r = &rows[0];
    (
        r.count,
        r.windows,
        r.window_mask,
        r.first_observed_at,
        r.last_observed_at,
    )
}

#[test]
fn incremental_recurrence_matches_full_at_every_step_over_300_days() {
    // Incremental recurrence columns must match a full scan after each new commit.
    let now = unix_now();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);

    let start = now - 300 * DAY;
    commit_pair_at(root, 1, start);
    commit_pair_at(root, 2, start + DAY);
    commit_pair_at(root, 3, start + 2 * DAY);

    let incr_db = Database::open_in_memory().unwrap();
    git_history_index_with_options(&incr_db, root, &[], IndexMode::Full).unwrap();
    let (count, windows, mask, first, last) = pair_state(&incr_db);
    assert_eq!(count, 3);
    assert_eq!(first, Some(start));
    assert_eq!(last, Some(start + 2 * DAY));
    assert!(
        (1..=2).contains(&windows),
        "3 commits over 2 days: 1 window, 2 if split"
    );
    assert_eq!(mask.count_ones(), windows);

    for step in 1..=10u32 {
        let ts = start + i64::from(step) * 30 * DAY;
        commit_pair_at(root, 3 + step, ts);
        let incr =
            git_history_index_with_options(&incr_db, root, &[], IndexMode::Incremental).unwrap();
        assert_eq!(incr.commits_scanned, 1, "step {step}");

        let fresh = Database::open_in_memory().unwrap();
        git_history_index_with_options(&fresh, root, &[], IndexMode::Full).unwrap();
        let got = pair_state(&incr_db);
        let want = pair_state(&fresh);
        assert_eq!(got, want, "step {step}: incremental diverged from full");
        assert_eq!(got.0, 3 + step, "step {step}: count");
        assert_eq!(got.4, Some(ts), "step {step}: last_observed_at");
        assert_eq!(got.3, Some(start), "step {step}: first_observed_at");
        let expected_min_windows = 1 + (step * 30) / 90;
        assert!(
            got.1 >= expected_min_windows,
            "step {step}: windows {} < {expected_min_windows}",
            got.1
        );
    }
    let (count, windows, mask, ..) = pair_state(&incr_db);
    assert_eq!(count, 13);
    assert!(
        windows >= 4,
        "13 co-changes over 300 days: windows={windows}"
    );
    assert_eq!(mask.count_ones(), windows);

    let report = find_coupling(&incr_db, "a.rs", 10).unwrap();
    assert_eq!(report.coupled[0].recurrence, windows);
    assert!(report.coupled[0].recurring);
    assert_eq!(report.coupled[0].span_days, 300);
    assert_eq!(report.coupled[0].confidence, 1.0);
    assert_eq!(report.coupled[0].reverse_confidence, 1.0);
    assert!(report.note.is_none());
}

#[test]
fn hundred_day_spacing_is_one_window_per_commit_under_both_modes() {
    // Spacing of 100 days forces distinct 90-day windows, including boundary timestamps.
    let now = unix_now();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);

    let start = ((now - 400 * DAY) / WINDOW) * WINDOW;
    commit_pair_at(root, 1, start);
    commit_pair_at(root, 2, start + 100 * DAY);
    commit_pair_at(root, 3, start + 200 * DAY);

    let incr_db = Database::open_in_memory().unwrap();
    git_history_index_with_options(&incr_db, root, &[], IndexMode::Full).unwrap();
    assert_eq!(pair_state(&incr_db).1, 3);

    commit_pair_at(root, 4, start + 300 * DAY);
    git_history_index_with_options(&incr_db, root, &[], IndexMode::Incremental).unwrap();
    let fresh = Database::open_in_memory().unwrap();
    git_history_index_with_options(&fresh, root, &[], IndexMode::Full).unwrap();
    assert_eq!(pair_state(&incr_db), pair_state(&fresh));
    assert_eq!(pair_state(&incr_db).1, 4);

    let edge_dir = tempfile::tempdir().unwrap();
    let edge = edge_dir.path();
    init_hermetic_repo(edge);
    let boundary = ((now - 100 * DAY) / WINDOW) * WINDOW;
    commit_pair_at(edge, 1, boundary - 1);
    commit_pair_at(edge, 2, boundary - 2);
    commit_pair_at(edge, 3, boundary);
    let edge_db = Database::open_in_memory().unwrap();
    git_history_index_with_options(&edge_db, edge, &[], IndexMode::Full).unwrap();
    assert_eq!(
        pair_state(&edge_db).1,
        2,
        "boundary second starts a new window"
    );
}

#[test]
fn incremental_inside_one_window_does_not_grow_windows() {
    let now = unix_now();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);

    let base = ((now - 10 * DAY) / WINDOW) * WINDOW;
    commit_pair_at(root, 1, base + 3_600);
    commit_pair_at(root, 2, base + 2 * 3_600);
    commit_pair_at(root, 3, base + 3 * 3_600);
    let db = Database::open_in_memory().unwrap();
    git_history_index_with_options(&db, root, &[], IndexMode::Full).unwrap();
    assert_eq!(pair_state(&db).1, 1);

    commit_pair_at(root, 4, base + 4 * 3_600);
    git_history_index_with_options(&db, root, &[], IndexMode::Incremental).unwrap();
    let fresh = Database::open_in_memory().unwrap();
    git_history_index_with_options(&fresh, root, &[], IndexMode::Full).unwrap();
    assert_eq!(pair_state(&db), pair_state(&fresh));
    assert_eq!(pair_state(&db).0, 4);
    assert_eq!(pair_state(&db).1, 1);
}

#[test]
fn changed_files_since_errors_on_unknown_ref() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);
    std::fs::write(root.join("a.rs"), "fn a() {}\n").unwrap();
    run_git(root, &["add", "."]);
    run_git(root, &["commit", "-qm", "only"]);

    assert!(changed_files_since(root, "no-such-ref").is_err());
}

/// Keep the window checks aligned with the indexer's history bound.
const HISTORY_WINDOW_DAYS: i64 = 730;
/// Churn decay time constant in days, mirroring `DECAY_TAU_SECS`.
const DECAY_TAU_DAYS: f64 = 180.0;

/// Commit `path` with `lines` one-line functions at `unix_ts`, so the numstat
/// added count, and therefore the churn units, are exact.
fn commit_file_at(root: &std::path::Path, path: &str, lines: usize, subject: &str, unix_ts: i64) {
    let body: String = (0..lines).map(|i| format!("fn f{i}() {{}}\n")).collect();
    std::fs::write(root.join(path), body).unwrap();
    commit_at(root, subject, unix_ts);
}

/// Three co-changing commits whose newest is `head_ts`, spread over 400 days.
fn old_head_repo(root: &std::path::Path, head_ts: i64) {
    init_hermetic_repo(root);
    commit_pair_at(root, 1, head_ts - 400 * DAY);
    commit_pair_at(root, 2, head_ts - 200 * DAY);
    commit_pair_at(root, 3, head_ts);
}

#[test]
fn old_head_checkout_still_indexes_files_and_co_changes() {
    // A pinned checkout whose newest commit predates the history window must
    // still produce history: the window is anchored on HEAD, not the wall clock.
    let head_ts = unix_now() - (HISTORY_WINDOW_DAYS + 270) * DAY;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    old_head_repo(root, head_ts);

    let db = Database::open_in_memory().unwrap();
    let stats = git_history_index_with_options(&db, root, &[], IndexMode::Full).unwrap();

    assert_eq!(
        stats.commits_scanned, 3,
        "every commit of an old checkout must be scanned"
    );
    assert_eq!(stats.files_tracked, 2, "git_files must not be empty");
    assert_eq!(
        stats.co_change_pairs, 1,
        "git_co_changes must not be empty at the visibility threshold"
    );

    let a = db.git_file("a.rs").unwrap().expect("a.rs row");
    assert_eq!(a.total_commits, 3);
    assert!(a.churn_score > 0.0, "churn must not decay to nothing");

    let pairs = db.co_changes_for("a.rs", 10).unwrap();
    assert_eq!(pairs.len(), 1, "co-change row must be queryable: {pairs:?}");
    assert_eq!(pairs[0].file, "b.rs");
    assert_eq!(pairs[0].count, 3);

    let report = find_coupling(&db, "a.rs", 10).unwrap();
    assert_eq!(
        report.coupled.len(),
        1,
        "find_coupling must report the pair: {report:?}"
    );
    assert_eq!(report.coupled[0].span_days, 400);
}

#[test]
fn head_inside_the_window_still_admits_the_whole_history() {
    // The failure mode that looks like it worked: HEAD is 700 days old, so a
    // wall-clock window admits only the 30-day sliver between HEAD's age and
    // the 730-day bound: 2 of 20 commits. That truncates `total_commits`,
    // which is the denominator of find_coupling's confidence, and drops the
    // pair under the count floor so coupling blames the file's commit count.
    let head_ts = unix_now() - 700 * DAY;
    let commits = 20;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);
    for step in 0..commits {
        commit_pair_at(
            root,
            step + 1,
            head_ts - i64::from(commits - 1 - step) * 30 * DAY,
        );
    }

    let db = Database::open_in_memory().unwrap();
    let stats = git_history_index_with_options(&db, root, &[], IndexMode::Full).unwrap();
    assert_eq!(
        stats.commits_scanned, 20,
        "the window must be measured from HEAD, not from the wall clock"
    );
    assert_eq!(stats.co_change_pairs, 1);

    let a = db.git_file("a.rs").unwrap().expect("a.rs row");
    assert_eq!(
        a.total_commits, 20,
        "truncated commit counts corrupt every ratio derived from them"
    );
    // 19 rewrites at 0.02 units plus the 570-day-old creation at 0.01.
    assert!(
        a.churn_score > 0.1,
        "570 days of monthly work should accumulate churn, got {}",
        a.churn_score
    );

    let pairs = db.co_changes_for("a.rs", 10).unwrap();
    assert_eq!(pairs.len(), 1, "pair must clear the count floor: {pairs:?}");
    assert_eq!(pairs[0].count, 20);

    let report = find_coupling(&db, "a.rs", 10).unwrap();
    assert_eq!(report.file_commits, 20, "confidence denominator");
    assert_eq!(report.coupled.len(), 1);
    assert_eq!(report.coupled[0].confidence, 1.0);
    assert_eq!(report.coupled[0].reverse_confidence, 1.0);
    assert_eq!(report.coupled[0].span_days, 570);
    assert!(
        report.note.is_none(),
        "a complete history must not be explained away: {:?}",
        report.note
    );
}

#[test]
fn churn_decay_anchors_on_head_not_the_wall_clock() {
    // Two single-file commits 400 days apart, the newest at HEAD. The weights
    // must be the decay measured from HEAD, so the file touched at HEAD keeps
    // its full churn units however old the checkout is.
    let head_ts = unix_now() - (HISTORY_WINDOW_DAYS + 270) * DAY;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    init_hermetic_repo(root);
    commit_file_at(root, "old.rs", 50, "feat: old", head_ts - 400 * DAY);
    commit_file_at(root, "new.rs", 50, "feat: new", head_ts);

    let db = Database::open_in_memory().unwrap();
    git_history_index_with_options(&db, root, &[], IndexMode::Full).unwrap();

    // 50 added lines / 100 = 0.5 churn units, undecayed at the anchor.
    let fresh = db
        .git_file("new.rs")
        .unwrap()
        .expect("new.rs row")
        .churn_score;
    let aged = db
        .git_file("old.rs")
        .unwrap()
        .expect("old.rs row")
        .churn_score;
    assert!(
        (fresh - 0.5).abs() < 1e-9,
        "HEAD's own commit must be undecayed: churn={fresh}"
    );
    let expected_aged = 0.5 * (-400.0 / DECAY_TAU_DAYS).exp();
    assert!(
        (aged - expected_aged).abs() < 1e-9,
        "400-day-old commit must decay from HEAD: churn={aged} expected={expected_aged}"
    );
    assert!(
        fresh > aged * 9.0,
        "recent work must outrank 400-day-old work: {fresh} vs {aged}"
    );
}

#[test]
fn history_weights_are_invariant_under_backdating_the_whole_repo() {
    // Same repository shape, one pinned 1000 days back: anchoring on HEAD makes
    // the output a function of (repo, HEAD) rather than of the wall clock.
    let now = unix_now();
    let recent_dir = tempfile::tempdir().unwrap();
    let old_dir = tempfile::tempdir().unwrap();
    old_head_repo(recent_dir.path(), now);
    old_head_repo(old_dir.path(), now - 1000 * DAY);

    let recent_db = Database::open_in_memory().unwrap();
    let old_db = Database::open_in_memory().unwrap();
    let recent =
        git_history_index_with_options(&recent_db, recent_dir.path(), &[], IndexMode::Full)
            .unwrap();
    let old =
        git_history_index_with_options(&old_db, old_dir.path(), &[], IndexMode::Full).unwrap();

    assert_eq!(recent.commits_scanned, old.commits_scanned);
    assert_eq!(recent.files_tracked, old.files_tracked);
    assert_eq!(recent.co_change_pairs, old.co_change_pairs);

    for path in ["a.rs", "b.rs"] {
        let want = recent_db.git_file(path).unwrap().expect("recent row");
        let got = old_db.git_file(path).unwrap().expect("backdated row");
        assert_eq!(got.total_commits, want.total_commits, "{path}");
        // The recent repo's HEAD is seconds old, the backdated one 1000 days:
        // a wall-clock anchor would differ by exp(-1000/180) ~= 0.0039.
        assert!(
            (got.churn_score - want.churn_score).abs() < 1e-6,
            "{path}: backdated churn {} vs recent {}",
            got.churn_score,
            want.churn_score
        );
    }
    let want = recent_db.co_changes_for("a.rs", 10).unwrap();
    let got = old_db.co_changes_for("a.rs", 10).unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].count, want[0].count);
    assert!(
        (got[0].weight - want[0].weight).abs() < 1e-6,
        "backdated pair weight {} vs recent {}",
        got[0].weight,
        want[0].weight
    );
}

#[test]
fn incremental_over_old_head_checkout_matches_a_pristine_full_scan() {
    // The incremental path must use the same anchor as the full path, or it
    // re-introduces the wall clock for every pass after the first.
    let head_ts = unix_now() - (HISTORY_WINDOW_DAYS + 270) * DAY;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    old_head_repo(root, head_ts);

    let db_incr = Database::open_in_memory().unwrap();
    let full = git_history_index_with_options(&db_incr, root, &[], IndexMode::Full).unwrap();
    assert_eq!(full.files_tracked, 2);

    commit_pair_at(root, 4, head_ts + DAY);
    let incr = git_history_index_with_options(&db_incr, root, &[], IndexMode::Incremental).unwrap();
    assert_eq!(
        incr.commits_scanned, 1,
        "incremental must scan only the new commit"
    );

    let db_full = Database::open_in_memory().unwrap();
    git_history_index_with_options(&db_full, root, &[], IndexMode::Full).unwrap();

    for path in ["a.rs", "b.rs"] {
        let got = db_incr.git_file(path).unwrap().expect("incremental row");
        let want = db_full.git_file(path).unwrap().expect("pristine row");
        assert_eq!(got.total_commits, 4, "{path}: every commit counted");
        assert_eq!(got.total_commits, want.total_commits, "{path}");
        assert!(
            (got.churn_score - want.churn_score).abs() < 1e-9,
            "{path}: incremental churn {} vs pristine {}",
            got.churn_score,
            want.churn_score
        );
    }
    let got = db_incr.co_changes_for("a.rs", 10).unwrap();
    let want = db_full.co_changes_for("a.rs", 10).unwrap();
    assert_eq!(got.len(), 1, "pair must survive the incremental pass");
    assert_eq!(got[0].count, 4);
    assert_eq!(got[0].count, want[0].count);
    assert!(
        (got[0].weight - want[0].weight).abs() < 1e-9,
        "incremental pair weight {} vs pristine {}",
        got[0].weight,
        want[0].weight
    );
}

#[test]
fn repository_without_head_reports_the_missing_head_instead_of_panicking() {
    let dir = tempfile::tempdir().unwrap();
    init_hermetic_repo(dir.path());
    let db = Database::open_in_memory().unwrap();
    let err = git_history_index_with_options(&db, dir.path(), &[], IndexMode::Full).unwrap_err();
    assert!(
        err.to_string().contains("git rev-parse HEAD failed"),
        "an empty repository must report the missing HEAD: {err}"
    );

    let bare = tempfile::tempdir().unwrap();
    let err = git_history_index_with_options(&db, bare.path(), &[], IndexMode::Full).unwrap_err();
    assert!(
        err.to_string().contains("git rev-parse HEAD"),
        "a non-repository must report the missing HEAD: {err}"
    );
}
