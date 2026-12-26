use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, ensure};
use codesage_protocol::{BranchOverlap, BranchOverlapReport, ReviewObjection, ReviewSeverity};

/// Newest refs considered. In a busy repository the newest 50 can all be from
/// the same day; one walk covers this many for little more than that.
const MAX_REFS: usize = 200;
const MAX_ROWS: usize = 3;
const MAX_FILES: usize = 5;
const MAX_GIT_BYTES: usize = 4 * 1024 * 1024;
/// With more files than this, compare every tip instead of passing the files
/// to the walk: large patches overlap with most branches anyway.
const MAX_WALK_PATHS: usize = 200;
/// Refs probed concurrently. Each independent probe is a `merge-base` history walk, and
/// without a commit-graph a walk over a long history costs hundreds of
/// milliseconds, and a file that most branches touch leaves many refs to probe.
/// The walks are independent; a few workers cut the scan without letting one
/// rehearsal saturate a shared machine.
const GIT_JOBS: usize = 4;

pub fn branch_overlap(root: &Path, files: &[String], budget: Duration) -> BranchOverlapReport {
    let mut report = BranchOverlapReport::default();
    let deadline = Instant::now() + budget;
    if let Err(error) = scan(root, files, deadline, &mut report) {
        report.timed_out = Instant::now() >= deadline;
        report.note = Some(format!("Branch overlap incomplete: {error:#}"));
    }
    report
}

fn scan(
    root: &Path,
    files: &[String],
    deadline: Instant,
    report: &mut BranchOverlapReport,
) -> Result<()> {
    let head = git(root, &["rev-parse", "--verify", "HEAD^{commit}"], deadline)?;
    let head = std::str::from_utf8(&head)?.trim();
    report.current_commit = Some(head.to_string());
    let raw = git(
        root,
        &[
            "for-each-ref",
            "--sort=refname",
            "--sort=-committerdate",
            "--format=%(objectname)%09%(refname)%09%(symref)",
            "refs/heads/",
            "refs/remotes/",
        ],
        deadline,
    )?;
    let raw = std::str::from_utf8(&raw)?;
    let refs: Vec<_> = raw
        .lines()
        .filter_map(|line| {
            let mut parts = line.split('\t');
            let sha = parts.next()?;
            let name = parts.next()?;
            let symbolic = parts.next()?;
            (symbolic.is_empty() && sha != head).then_some((sha, name))
        })
        .collect();
    report.total_refs = Some(refs.len());
    let targets: BTreeSet<_> = files
        .iter()
        .filter(|file| !noise_path(file))
        .map(String::as_str)
        .collect();
    let considered = &refs[..refs.len().min(MAX_REFS)];
    let mut seen = BTreeSet::new();
    let unique: Vec<&str> = considered
        .iter()
        .map(|(sha, _)| *sha)
        .filter(|sha| seen.insert(*sha))
        .collect();
    let candidates = tips_touching(root, head, &unique, &targets, deadline)?;
    let candidate_set: HashSet<&str> = candidates.iter().copied().collect();
    let mut probes = probe_refs(root, head, &candidates, deadline).into_iter();
    let mut seen = BTreeSet::new();
    let mut skipped_shas = HashSet::new();
    let mut skipped_refs = 0usize;
    for (sha, branch) in considered {
        if !seen.insert(*sha) {
            if skipped_shas.contains(sha) {
                skipped_refs += 1;
            } else {
                report.scanned_refs += 1;
            }
            continue;
        }
        if !candidate_set.contains(sha) {
            report.scanned_refs += 1;
            continue;
        }
        let probe = probes
            .next()
            .unwrap_or_else(|| Err(anyhow!("ref was not probed")))?;
        if probe.bases.len() != 1 {
            skipped_shas.insert(*sha);
            skipped_refs += 1;
            continue;
        }
        let base = probe.bases[0].as_str();
        let Some(diff) = probe.diff else {
            report.scanned_refs += 1;
            continue;
        };
        let mut matching = BTreeSet::new();
        for path in diff
            .split(|byte| *byte == 0)
            .filter(|path| !path.is_empty())
        {
            let path = std::str::from_utf8(path).context("non-UTF-8 Git path")?;
            if targets.contains(path) {
                matching.insert(path.to_string());
            }
        }
        report.scanned_refs += 1;
        if !matching.is_empty() {
            report.matching_branches += 1;
            if report.branches.len() < MAX_ROWS {
                report.branches.push(BranchOverlap {
                    branch: branch.to_string(),
                    commit: sha.to_string(),
                    merge_base: base.to_string(),
                    files_total: matching.len(),
                    files: matching.into_iter().take(MAX_FILES).collect(),
                    basis: "same-file: HEAD...branch (three-dot diff from merge base)".to_string(),
                });
            }
        }
    }
    if skipped_refs > 0 {
        report.note = Some(if skipped_refs == 1 {
            "1 ref has no unique merge base and was skipped.".to_string()
        } else {
            format!("{skipped_refs} refs have no unique merge base and were skipped.")
        });
    }
    if considered.len() < refs.len() {
        let note = report.note.get_or_insert_with(String::new);
        if !note.is_empty() {
            note.push(' ');
        }
        note.push_str(&format!("Only the newest {MAX_REFS} refs were considered."));
    }
    report.complete = report.scanned_refs == refs.len() && report.note.is_none();
    Ok(())
}

/// The `tips` that have a commit outside HEAD touching one of `targets`, in
/// input order. One path-limited walk over all tips replaces a merge base and a
/// diff per tip. It proves that a tip left a file alone only when the tip's own
/// commits form one line down to HEAD's history. A merge can change a file
/// without any other commit touching it, and a line that ends in a root or at a
/// shallow clone's boundary has no merge base, so tips with such commits are
/// always returned. The caller compares each returned tip exactly.
fn tips_touching<'a>(
    root: &Path,
    head: &str,
    tips: &[&'a str],
    targets: &BTreeSet<&str>,
    deadline: Instant,
) -> Result<Vec<&'a str>> {
    if tips.is_empty() {
        return Ok(Vec::new());
    }
    if targets.len() > MAX_WALK_PATHS {
        return Ok(tips.to_vec());
    }
    let not_head = format!("^{head}");
    let mut graph_args = vec!["rev-list", "--parents", &not_head];
    graph_args.extend_from_slice(tips);
    let mut touching_args = vec!["rev-list", "--no-merges", &not_head];
    touching_args.extend_from_slice(tips);
    touching_args.push("--");
    touching_args.extend(targets);
    let (graph, touching) = std::thread::scope(|scope| {
        let graph = scope.spawn(|| git(root, &graph_args, deadline));
        // Without a path the walk would list every commit. The graph still
        // finds the tips that have no merge base.
        let touching = if targets.is_empty() {
            Ok(Vec::new())
        } else {
            git(root, &touching_args, deadline)
        };
        let graph = graph
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        (graph, touching)
    });
    // A walk that failed (its output can exceed the size limit) rules out nothing.
    let (Ok(graph), Ok(touching)) = (graph, touching) else {
        return Ok(tips.to_vec());
    };
    let graph = std::str::from_utf8(&graph)?;
    let without_single_parent = graph
        .lines()
        .filter(|line| line.split(' ').count() != 2)
        .filter_map(|line| line.split(' ').next());
    let touching = std::str::from_utf8(&touching)?.lines();
    let reaching = descendants(graph, touching.chain(without_single_parent));
    Ok(tips
        .iter()
        .copied()
        .filter(|tip| reaching.contains(*tip))
        .collect())
}

/// `commits` and everything built on them, by `graph`, the output of
/// `git rev-list --parents`.
fn descendants<'a>(graph: &'a str, commits: impl Iterator<Item = &'a str>) -> HashSet<&'a str> {
    let mut children: HashMap<&str, Vec<&str>> = HashMap::new();
    for line in graph.lines() {
        let mut shas = line.split(' ');
        let Some(commit) = shas.next() else { continue };
        for parent in shas {
            children.entry(parent).or_default().push(commit);
        }
    }
    let mut found: HashSet<&str> = commits.collect();
    let mut pending: Vec<&str> = found.iter().copied().collect();
    while let Some(commit) = pending.pop() {
        for child in children.get(commit).into_iter().flatten() {
            if found.insert(child) {
                pending.push(child);
            }
        }
    }
    found
}

/// One ref's merge bases with HEAD and, when it has a single base that is
/// neither tip, the paths `base..tip` changes.
struct RefProbe {
    bases: Vec<String>,
    diff: Option<Vec<u8>>,
}

fn merge_bases(root: &Path, head: &str, tips: &[&str], deadline: Instant) -> Result<Vec<String>> {
    let mut args = vec!["merge-base", "--all", head];
    args.extend_from_slice(tips);
    let bases = git(root, &args, deadline)?;
    Ok(std::str::from_utf8(&bases)?
        .lines()
        .map(str::to_string)
        .collect())
}

struct Siblings {
    tips: Vec<String>,
    bases: OnceLock<Option<Vec<String>>>,
}

impl Siblings {
    fn common_bases(&self, root: &Path, head: &str, deadline: Instant) -> Option<Vec<String>> {
        self.bases
            .get_or_init(|| {
                let tips: Vec<_> = self.tips.iter().map(String::as_str).collect();
                // Git compares HEAD with a hypothetical merge of the tips. Single-parent
                // siblings have identical ancestors except for the tips themselves.
                // A tip already merged into HEAD masks the bases of its siblings.
                let bases = merge_bases(root, head, &tips, deadline).ok()?;
                (!bases.iter().any(|base| self.tips.contains(base))).then_some(bases)
            })
            .clone()
    }
}

fn sibling_groups(
    root: &Path,
    shas: &[&str],
    deadline: Instant,
) -> BTreeMap<String, Arc<Siblings>> {
    let mut groups = BTreeMap::new();
    // Grouping pays off only when there is time left to use the groups.
    if shas.len() <= GIT_JOBS
        || deadline.saturating_duration_since(Instant::now()) <= Duration::from_millis(100)
    {
        return groups;
    }
    let mut args = vec!["rev-list", "--no-walk", "--parents"];
    args.extend_from_slice(shas);
    let Ok(output) = git(root, &args, deadline) else {
        return groups;
    };
    let mut by_parent = BTreeMap::<_, Vec<String>>::new();
    for line in String::from_utf8_lossy(&output).lines() {
        if let Some((tip, parent)) = line.split_once(' ')
            && !parent.contains(' ')
        {
            by_parent
                .entry(parent.to_owned())
                .or_default()
                .push(tip.to_owned());
        }
    }
    for tips in by_parent.into_values().filter(|tips| tips.len() > GIT_JOBS) {
        let siblings = Arc::new(Siblings {
            tips,
            bases: OnceLock::new(),
        });
        for tip in &siblings.tips {
            groups.insert(tip.clone(), Arc::clone(&siblings));
        }
    }
    groups
}

fn probe_ref(
    root: &Path,
    head: &str,
    sha: &str,
    deadline: Instant,
    siblings: Option<&Siblings>,
) -> Result<RefProbe> {
    ensure!(Instant::now() < deadline, "time budget exhausted");
    let bases = match siblings.and_then(|s| s.common_bases(root, head, deadline)) {
        Some(bases) => bases,
        None => merge_bases(root, head, &[sha], deadline)?,
    };
    // With exactly one merge base, `HEAD...tip` is `base..tip`; diffing from
    // the base already in hand skips the second history walk the three-dot
    // form would repeat.
    let diff = match bases.as_slice() {
        [base] if base != head && base != sha => Some(git(
            root,
            &[
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "--relative",
                "--name-only",
                "-z",
                base,
                sha,
                "--",
            ],
            deadline,
        )?),
        _ => None,
    };
    Ok(RefProbe { bases, diff })
}

/// Probe `shas` on up to [`GIT_JOBS`] threads and return the results in input
/// order. Workers claim indices in increasing order and stop claiming after a
/// failure, so every probe before the first failed one has a result and the
/// caller, consuming in order, stops at the same ref a serial scan would.
fn probe_refs(root: &Path, head: &str, shas: &[&str], deadline: Instant) -> Vec<Result<RefProbe>> {
    let groups = sibling_groups(root, shas, deadline);
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let mut slots: Vec<Option<Result<RefProbe>>> = shas.iter().map(|_| None).collect();
    let finished: Vec<Vec<(usize, Result<RefProbe>)>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..GIT_JOBS.min(shas.len()))
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    while !failed.load(Ordering::Relaxed) {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(sha) = shas.get(index) else {
                            break;
                        };
                        let probe =
                            probe_ref(root, head, sha, deadline, groups.get(*sha).map(Arc::as_ref));
                        if probe.is_err() {
                            failed.store(true, Ordering::Relaxed);
                        }
                        done.push((index, probe));
                    }
                    done
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| {
                worker
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    });
    for (index, probe) in finished.into_iter().flatten() {
        slots[index] = Some(probe);
    }
    slots
        .into_iter()
        .map(|slot| slot.unwrap_or_else(|| Err(anyhow!("ref was not probed"))))
        .collect()
}

/// Whether overlap on `path` is reported at all. Manifests, lock files, and
/// generated or vendored files change on most branches.
pub fn is_compared(path: &str) -> bool {
    !noise_path(path)
}

fn noise_path(path: &str) -> bool {
    let path = Path::new(path);
    if path.is_absolute()
        || path
            .components()
            .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return true;
    }
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    if matches!(
        name,
        "Cargo.toml"
            | "Cargo.lock"
            | "package.json"
            | "package-lock.json"
            | "yarn.lock"
            | "pnpm-lock.yaml"
            | "bun.lock"
            | "bun.lockb"
            | "composer.json"
            | "composer.lock"
            | "go.mod"
            | "go.sum"
            | "pyproject.toml"
            | "poetry.lock"
            | "uv.lock"
            | "Pipfile"
            | "Pipfile.lock"
            | "requirements.txt"
            | "Gemfile"
            | "Gemfile.lock"
            | "setup.py"
            | "pom.xml"
            | "build.gradle"
            | "build.gradle.kts"
            | "npm-shrinkwrap.json"
            | ".gitlab-ci.yml"
            | "azure-pipelines.yml"
            | "Jenkinsfile"
            | "CHANGELOG.md"
            | "NEWS"
            | ".DS_Store"
    ) {
        return true;
    }
    if name.to_ascii_lowercase().starts_with("changelog")
        || [
            ".min.js",
            ".min.css",
            ".map",
            ".pb.go",
            "_pb2.py",
            "_pb2_grpc.py",
            ".po",
            ".mo",
            ".prefab",
            ".meta",
            ".asset",
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix))
    {
        return true;
    }
    path.components().any(|part| {
        matches!(
            part.as_os_str()
                .to_str()
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some(
                ".git"
                    | ".github"
                    | ".circleci"
                    | "node_modules"
                    | "vendor"
                    | "target"
                    | "dist"
                    | "build"
                    | "__pycache__"
                    | "generated"
                    | "__generated__"
                    | "locales"
                    | "locale"
                    | "localization"
                    | "i18n"
                    | "translations"
            )
        )
    })
}

fn git(root: &Path, args: &[&str], deadline: Instant) -> Result<Vec<u8>> {
    let mut command = crate::git_command(root);
    command
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .args(["--no-pager", "--literal-pathspecs"])
        .args(args);
    run_git(command, args[0], deadline)
}

fn run_git(mut command: Command, operation: &str, deadline: Instant) -> Result<Vec<u8>> {
    ensure!(Instant::now() < deadline, "time budget exhausted");
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Lazy-fetch helpers can inherit stdout and outlive the Git leader.
        command.process_group(0);
    }
    let mut child = command
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .context("starting Git")?;
    let stdout = child.stdout.take().context("opening Git output")?;
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = stdout
            .take(MAX_GIT_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map(|_| bytes);
        let _ = tx.send(result);
    });
    let mut reaped = false;
    let result = (|| {
        let bytes = rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .context("Git time budget exhausted")??;
        ensure!(bytes.len() <= MAX_GIT_BYTES, "Git output exceeds 4 MiB");
        loop {
            if let Some(status) = child.try_wait()? {
                reaped = true;
                if operation == "merge-base" && status.code() == Some(1) {
                    return Ok(Vec::new());
                }
                ensure!(status.success(), "Git {operation} failed ({status})");
                return Ok(bytes);
            }
            ensure!(Instant::now() < deadline, "Git time budget exhausted");
            std::thread::sleep(Duration::from_millis(1));
        }
    })();
    if result.is_err() && !reaped {
        #[cfg(unix)]
        // SAFETY: `process_group(0)` above puts this child in its own group
        // whose pgid equals `child.id()`. The `Child` is still owned here
        // (not yet waited). `killpg` of that pgid also stops lazy-fetch
        // helpers that inherited the group; a race where the group is already
        // gone returns ESRCH, which we ignore.
        let _ = unsafe { libc::killpg(child.id() as libc::pid_t, libc::SIGKILL) };
        let _ = child.kill();
    }
    let _ = child.wait();
    let _ = reader.join();
    result
}

pub fn branch_overlap_summary(report: &BranchOverlapReport) -> String {
    let total = report
        .total_refs
        .map_or_else(|| "unknown".to_string(), |n| n.to_string());
    let mut summary = format!(
        "Branch overlap: {} matching branch(es); scanned {}/{total} refs (local and remote-tracking refs; same-tip matches counted once; not a liveness check).",
        report.matching_branches, report.scanned_refs
    );
    if report.matching_branches > report.branches.len() {
        summary.push_str(&format!(" Showing {} branches.", report.branches.len()));
    }
    if let Some(note) = &report.note {
        summary.push(' ');
        summary.push_str(note);
    }
    summary
}

pub fn branch_overlap_objection(report: &BranchOverlapReport) -> Option<ReviewObjection> {
    if report.branches.is_empty() {
        return None;
    }
    let mut evidence = vec![branch_overlap_summary(report)];
    let mut files = BTreeSet::new();
    for row in &report.branches {
        evidence.push(format!(
            "{:?} at {}: {} ({}; merge base {}; showing {} of {} files)",
            row.branch,
            row.commit,
            quoted_paths(&row.files),
            row.basis,
            row.merge_base,
            row.files.len(),
            row.files_total
        ));
        files.extend(row.files.iter().cloned());
    }
    Some(ReviewObjection {
        severity: ReviewSeverity::Low,
        category: "branch-overlap".to_string(),
        title: "Other branches edit the same files; coordinate or rebase before merging"
            .to_string(),
        evidence,
        files: files.into_iter().collect(),
        counts_floor: false,
    })
}

pub fn quoted_paths(paths: &[String]) -> String {
    paths
        .iter()
        .map(|path| format!("{path:?}"))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn timeout_stops_descendants_holding_git_stdout_open() {
        let mut command = Command::new("sh");
        command.args(["-c", "sleep 2 & wait"]);
        let start = Instant::now();
        let error = run_git(command, "probe", start + Duration::from_millis(100)).unwrap_err();
        assert!(format!("{error:#}").contains("budget exhausted"));
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "descendant held the stdout pipe open for {:?}",
            start.elapsed()
        );
    }

    fn command(root: &Path, args: &[&str]) -> String {
        let out = Command::new("git")
            .current_dir(root)
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    }

    fn fixture() -> (tempfile::TempDir, String, String) {
        let dir = tempfile::tempdir().unwrap();
        command(dir.path(), &["init", "-b", "base"]);
        std::fs::write(dir.path().join("shared.rs"), "base\n").unwrap();
        std::fs::write(dir.path().join("Cargo.toml"), "base\n").unwrap();
        command(dir.path(), &["add", "."]);
        command(dir.path(), &["commit", "-m", "base"]);
        let base = command(dir.path(), &["rev-parse", "HEAD"]);
        command(dir.path(), &["checkout", "-b", "current"]);
        std::fs::write(dir.path().join("current.rs"), "current\n").unwrap();
        command(dir.path(), &["add", "."]);
        command(dir.path(), &["commit", "-m", "current"]);
        let head = command(dir.path(), &["rev-parse", "HEAD"]);
        (dir, base, head)
    }

    fn side(root: &Path, base: &str, name: &str, files: &[&str]) -> String {
        command(root, &["checkout", "-b", name, base]);
        for file in files {
            std::fs::write(root.join(file), format!("{name}\n")).unwrap();
        }
        command(root, &["add", "."]);
        command(root, &["commit", "-m", name]);
        let sha = command(root, &["rev-parse", "HEAD"]);
        command(root, &["checkout", "current"]);
        sha
    }

    fn aliases(root: &Path, prefix: &str, sha: &str, count: usize) {
        for i in 0..count {
            let path = root.join(format!(".git/refs/heads/{prefix}-{i:03}"));
            std::fs::write(path, format!("{sha}\n")).unwrap();
        }
    }

    #[test]
    fn an_edit_merged_into_a_branch_is_overlap_and_a_reverted_one_is_not() {
        let (dir, base, _) = fixture();
        let root = dir.path();
        // The base branch edits shared.rs; `merger` only merges it in.
        let edit = side(root, &base, "upstream", &["shared.rs"]);
        side(root, &base, "merger", &["own.rs"]);
        command(root, &["checkout", "merger"]);
        command(
            root,
            &["merge", "--no-ff", "-m", "merge upstream", "upstream"],
        );
        command(root, &["checkout", "current"]);
        // `undone` edits shared.rs and takes it back.
        side(root, &base, "undone", &["shared.rs"]);
        command(root, &["checkout", "undone"]);
        command(root, &["revert", "--no-edit", "HEAD"]);
        command(root, &["checkout", "current"]);

        let tips = ["upstream", "merger", "undone"].map(|name| command(root, &["rev-parse", name]));
        let tip_refs: Vec<&str> = tips.iter().map(String::as_str).collect();
        let head = command(root, &["rev-parse", "HEAD"]);
        let deadline = Instant::now() + Duration::from_secs(60);
        let touching = |targets: &[&str]| {
            let targets = targets.iter().copied().collect();
            tips_touching(root, &head, &tip_refs, &targets, deadline).unwrap()
        };
        // `merger` has a merge commit, so the walk never rules it out.
        assert_eq!(touching(&["own.rs"]), [tips[1].as_str()]);
        assert_eq!(touching(&["absent.rs"]), [tips[1].as_str()]);
        assert_eq!(touching(&["shared.rs"]), tip_refs);

        let report = branch_overlap(root, &["shared.rs".into()], Duration::from_secs(60));
        assert!(report.complete, "{report:?}");
        let mut matching: Vec<&str> = report
            .branches
            .iter()
            .map(|row| row.branch.as_str())
            .collect();
        matching.sort_unstable();
        assert_eq!(matching, ["refs/heads/merger", "refs/heads/upstream"]);
        assert_eq!(report.scanned_refs, 4);
        assert_eq!(tips[0], edit);
    }

    #[test]
    fn a_file_placed_by_a_merge_resolution_is_overlap() {
        let (dir, base, _) = fixture();
        let root = dir.path();
        let add = |branch: &str, start: &str, file: &str| {
            command(root, &["checkout", "-b", branch, start]);
            std::fs::create_dir_all(root.join(file).parent().unwrap()).unwrap();
            std::fs::write(root.join(file), format!("{branch}\n")).unwrap();
            command(root, &["add", "."]);
            command(root, &["commit", "-m", branch]);
        };
        add("start", &base, "old/base.rs");
        add("upstream", "start", "old/shared.rs");
        command(root, &["checkout", "-b", "merger", "start"]);
        command(root, &["mv", "old", "new"]);
        command(root, &["commit", "-m", "rename the directory"]);
        // Git reports a "file location" conflict and suggests new/shared.rs.
        let merge = Command::new("git")
            .current_dir(root)
            .args(["-c", "user.name=Test", "-c", "user.email=test@example.com"])
            .args(["-c", "merge.directoryRenames=conflict"])
            .args(["merge", "--no-edit", "upstream"])
            .output()
            .unwrap();
        assert!(!merge.status.success(), "{merge:?}");
        assert!(root.join("new/shared.rs").exists(), "{merge:?}");
        command(root, &["add", "-A"]);
        command(root, &["commit", "-m", "merge upstream"]);
        add("mine", "start", "new/shared.rs");

        let report = branch_overlap(root, &["new/shared.rs".into()], Duration::from_secs(60));
        assert!(report.complete, "{report:?}");
        assert_eq!(report.matching_branches, 1, "{report:?}");
        assert_eq!(report.branches[0].branch, "refs/heads/merger");
    }

    #[test]
    fn refs_without_a_merge_base_in_a_shallow_clone_are_not_reported_as_checked() {
        let (dir, base, _) = fixture();
        side(dir.path(), &base, "sibling", &["shared.rs"]);
        let clone = tempfile::tempdir().unwrap();
        let url = format!("file://{}", dir.path().display());
        command(
            clone.path(),
            &[
                "clone",
                "-q",
                "--depth",
                "1",
                "--no-single-branch",
                &url,
                ".",
            ],
        );
        // Cargo.toml is never compared, but the missing history still counts.
        for file in ["current.rs", "Cargo.toml"] {
            let report = branch_overlap(clone.path(), &[file.into()], Duration::from_secs(60));
            assert!(!report.complete, "{file}: {report:?}");
            assert!(report.note.unwrap().contains("no unique merge base"));
        }
    }

    #[test]
    fn skipped_refs_without_merge_base_are_not_counted_as_scanned() {
        let origin = tempfile::tempdir().unwrap();
        command(origin.path(), &["init", "-b", "main"]);
        std::fs::write(origin.path().join("shared.rs"), "base\n").unwrap();
        command(origin.path(), &["add", "."]);
        command(origin.path(), &["commit", "-m", "base"]);
        command(origin.path(), &["checkout", "-b", "sibling"]);
        std::fs::write(origin.path().join("shared.rs"), "sibling\n").unwrap();
        command(origin.path(), &["commit", "-am", "sibling"]);
        command(origin.path(), &["checkout", "main"]);
        std::fs::write(origin.path().join("current.rs"), "current\n").unwrap();
        command(origin.path(), &["add", "."]);
        command(origin.path(), &["commit", "-m", "current"]);

        let clone = tempfile::tempdir().unwrap();
        let url = format!("file://{}", origin.path().display());
        command(
            clone.path(),
            &[
                "clone",
                "-q",
                "--depth",
                "1",
                "--no-single-branch",
                &url,
                ".",
            ],
        );
        let shallow = branch_overlap(clone.path(), &["shared.rs".into()], Duration::from_secs(60));
        assert_eq!(shallow.total_refs, Some(1), "{shallow:?}");
        assert_eq!(shallow.scanned_refs, 0, "{shallow:?}");
        assert!(!shallow.complete, "{shallow:?}");
        assert_eq!(
            shallow.note.as_deref(),
            Some("1 ref has no unique merge base and was skipped.")
        );
        let summary = branch_overlap_summary(&shallow);
        assert!(summary.contains("scanned 0/1 refs"), "{summary}");
        assert!(
            summary.contains("1 ref has no unique merge base and was skipped."),
            "{summary}"
        );

        let (dir, base, _) = fixture();
        let root = dir.path();
        side(root, &base, "sibling", &["shared.rs"]);
        command(root, &["checkout", "--orphan", "orphan"]);
        command(root, &["rm", "-rf", "."]);
        std::fs::write(root.join("orphan.rs"), "orphan\n").unwrap();
        command(root, &["add", "."]);
        command(root, &["commit", "-m", "orphan"]);
        let orphan = command(root, &["rev-parse", "HEAD"]);
        command(root, &["checkout", "current"]);
        command(root, &["update-ref", "refs/remotes/origin/orphan", &orphan]);

        let mixed = branch_overlap(root, &["shared.rs".into()], Duration::from_secs(60));
        assert_eq!(mixed.total_refs, Some(4), "{mixed:?}");
        assert_eq!(mixed.scanned_refs, 2, "{mixed:?}");
        assert_eq!(mixed.matching_branches, 1, "{mixed:?}");
        assert!(!mixed.complete, "{mixed:?}");
        assert_eq!(
            mixed.note.as_deref(),
            Some("2 refs have no unique merge base and were skipped.")
        );
    }

    #[test]
    fn a_large_patch_gets_the_same_answer_without_the_walk() {
        let (dir, base, _) = fixture();
        side(dir.path(), &base, "sibling", &["shared.rs"]);
        side(dir.path(), &base, "other", &["other.rs"]);
        let mut files = vec!["shared.rs".to_string()];
        let few = branch_overlap(dir.path(), &files, Duration::from_secs(60));
        files.extend((0..MAX_WALK_PATHS).map(|i| format!("absent-{i}.rs")));
        let many = branch_overlap(dir.path(), &files, Duration::from_secs(60));
        for report in [&few, &many] {
            assert!(report.complete, "{report:?}");
            assert_eq!(report.matching_branches, 1, "{report:?}");
            assert_eq!(report.branches[0].branch, "refs/heads/sibling");
        }
    }

    #[test]
    fn sibling_tips_share_history_but_keep_individual_diffs_and_merged_status() {
        let (dir, base, head) = fixture();
        let root = dir.path();
        let tips: Vec<_> = (0..=GIT_JOBS)
            .map(|i| {
                side(
                    root,
                    &base,
                    &format!("topic-{i}"),
                    &[&format!("file-{i}.rs")],
                )
            })
            .collect();
        let mut shas: Vec<_> = tips.iter().map(String::as_str).collect();
        let deadline = Instant::now() + Duration::from_secs(10);
        let groups = sibling_groups(root, &shas, deadline);
        assert_eq!(groups.len(), shas.len());
        assert!(Arc::ptr_eq(&groups[shas[0]], &groups[shas[1]]));
        assert_eq!(
            groups[shas[0]].common_bases(root, &head, deadline),
            Some(vec![base.clone()])
        );
        let report = branch_overlap(root, &["file-2.rs".into()], Duration::from_secs(5));
        assert!(report.complete);
        assert_eq!(report.matching_branches, 1);
        assert_eq!(report.branches[0].commit, tips[2]);
        assert_eq!(report.branches[0].merge_base, base);

        command(root, &["commit", "--allow-empty", "-m", "advance"]);
        let advanced = command(root, &["rev-parse", "HEAD"]);
        shas.push(&head);
        let probes = probe_refs(root, &advanced, &shas, deadline);
        let merged = probes.last().unwrap().as_ref().unwrap();
        assert_eq!(merged.bases, [head]);
        assert!(merged.diff.is_none());
        assert_eq!(probes[0].as_ref().unwrap().bases, [base]);
    }

    #[test]
    fn three_dot_excludes_stacked_refs_aliases_and_manifest_noise() {
        let (dir, base, head) = fixture();
        let sha = side(
            dir.path(),
            &base,
            "sibling",
            &["shared.rs", "Cargo.toml", "name\nwith-tab\t.rs"],
        );
        command(
            dir.path(),
            &["update-ref", "refs/remotes/origin/sibling", &sha],
        );
        side(dir.path(), &head, "stacked", &["shared.rs"]);
        let report = branch_overlap(
            dir.path(),
            &[
                "shared.rs".into(),
                "current.rs".into(),
                "Cargo.toml".into(),
                "name\nwith-tab\t.rs".into(),
            ],
            Duration::from_secs(5),
        );
        assert!(report.complete, "{report:?}");
        assert_eq!(report.matching_branches, 1);
        assert_eq!(report.scanned_refs, 4);
        assert_eq!(report.total_refs, Some(4));
        assert_eq!(report.branches[0].merge_base, base);
        assert_eq!(
            report.branches[0].files,
            ["name\nwith-tab\t.rs", "shared.rs"]
        );
        assert!(report.branches[0].basis.contains("three-dot"));
        let manifest = branch_overlap(dir.path(), &["Cargo.toml".into()], Duration::from_secs(5));
        assert_eq!(manifest.matching_branches, 0);
        assert!(branch_overlap_objection(&manifest).is_none());
        let db = codesage_storage::Database::open_in_memory().unwrap();
        let indexed =
            crate::build_review_rehearsal(dir.path(), &db, &["shared.rs".into()]).unwrap();
        assert!(
            indexed
                .objections
                .iter()
                .any(|row| row.category == "branch-overlap")
        );
        let unindexed = crate::build_branch_only_rehearsal(dir.path(), &["shared.rs".into()]);
        assert_eq!(unindexed.objections[0].category, "branch-overlap");
        assert!(unindexed.summary_notes[0].contains("did not run"));
    }

    #[test]
    fn row_and_file_caps_preserve_totals() {
        let (dir, base, _) = fixture();
        for i in 0..5 {
            side(
                dir.path(),
                &base,
                &format!("sibling-{i}"),
                &["a.rs", "b.rs", "c.rs", "d.rs", "e.rs", "f.rs"],
            );
        }
        let files = ["a.rs", "b.rs", "c.rs", "d.rs", "e.rs", "f.rs"].map(String::from);
        let report = branch_overlap(dir.path(), &files, Duration::from_secs(5));
        assert!(report.complete, "{report:?}");
        assert_eq!(report.matching_branches, 5);
        assert_eq!(report.branches.len(), 3);
        assert!(
            report
                .branches
                .iter()
                .all(|row| row.files_total == 6 && row.files.len() == 5)
        );
    }

    #[test]
    fn newest_ref_limit_and_timeout_disclose_incomplete_evidence() {
        let (dir, base, _) = fixture();
        let side = side(dir.path(), &base, "sibling", &["shared.rs"]);
        aliases(dir.path(), "alias", &side, 210);
        let report = branch_overlap(dir.path(), &["shared.rs".into()], Duration::from_secs(5));
        assert_eq!(report.scanned_refs, 200);
        assert_eq!(report.total_refs, Some(212));
        assert!(!report.complete);
        assert!(!report.timed_out);
        assert!(report.note.unwrap().contains("newest 200"));
        let expired = branch_overlap(dir.path(), &["shared.rs".into()], Duration::ZERO);
        assert_eq!(expired.scanned_refs, 0);
        assert_eq!(expired.total_refs, None);
        assert!(!expired.complete);
        assert!(expired.timed_out);
        assert!(expired.note.unwrap().contains("budget exhausted"));
    }

    #[test]
    fn newest_commit_precedes_alphabetically_earlier_refs() {
        let (dir, base, _) = fixture();
        let old = side(dir.path(), &base, "old", &["shared.rs"]);
        aliases(dir.path(), "aaa", &old, 210);
        side(dir.path(), &base, "zzz-newest", &["new.rs"]);
        let tree = command(dir.path(), &["rev-parse", "zzz-newest^{tree}"]);
        let output = Command::new("git")
            .current_dir(dir.path())
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "test@example.com")
            .env("GIT_COMMITTER_DATE", "2000000000 +0000")
            .args(["commit-tree", &tree, "-p", &base, "-m", "newest"])
            .output()
            .unwrap();
        assert!(output.status.success());
        let sha = String::from_utf8(output.stdout).unwrap();
        command(
            dir.path(),
            &["update-ref", "refs/heads/zzz-newest", sha.trim()],
        );
        let report = branch_overlap(dir.path(), &["new.rs".into()], Duration::from_secs(5));
        assert_eq!(report.scanned_refs, 200);
        assert_eq!(report.branches[0].branch, "refs/heads/zzz-newest");
        assert_eq!(report.branches[0].files, ["new.rs"]);
    }

    #[test]
    fn noise_paths_and_display_controls_do_not_become_evidence() {
        for path in [
            "generated/api.rs",
            "nested/LOCALes/messages.json",
            "bundle.min.js",
            "widget.pb.go",
            "module/pom.xml",
            ".github/workflows/ci.yml",
            "changelog.txt",
            "Gemfile.lock",
            "../escape.rs",
            "/outside.rs",
        ] {
            assert!(noise_path(path), "{path}");
        }
        for path in [
            "src/server.rs",
            "Makefile",
            "tests/test_api.py",
            "app/Repository.php",
        ] {
            assert!(!noise_path(path), "{path}");
        }
        assert_eq!(quoted_paths(&["name\n\t.rs".into()]), "\"name\\n\\t.rs\"");
    }

    #[test]
    fn nested_project_paths_are_relative_to_the_evidence_root() {
        let (dir, base, _) = fixture();
        std::fs::create_dir(dir.path().join("module")).unwrap();
        side(dir.path(), &base, "sibling", &["module/shared.rs"]);
        let root = dir.path().join("module");
        std::fs::create_dir_all(root.join(".codesage")).unwrap();
        let report = branch_overlap(&root, &["shared.rs".into()], Duration::from_secs(5));
        assert!(report.complete, "{report:?}");
        assert_eq!(report.matching_branches, 1, "{report:?}");
        assert_eq!(report.branches[0].files, ["shared.rs"]);
        let indexed = crate::build_review_rehearsal(
            &root,
            &codesage_storage::Database::open_in_memory().unwrap(),
            &["shared.rs".into()],
        )
        .unwrap();
        assert!(
            indexed
                .objections
                .iter()
                .any(|row| row.category == "branch-overlap")
        );
    }
}
