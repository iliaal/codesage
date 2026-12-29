//! `install-hooks`: git hook installation and the hook-body templates.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};

use crate::find_project_root;
use crate::util::git_common_dir;

mod fs;
use fs::HookDirectory;

/// Outcome of one `install-hooks` run. `skipped` names every hook the command
/// was asked to wire but left untouched, with the printed reason.
#[derive(Debug, Default)]
pub(crate) struct InstallOutcome {
    pub(crate) installed: Vec<PathBuf>,
    pub(crate) skipped: Vec<String>,
}

pub(crate) fn cmd_install_hooks(with_leak_check: bool, strict: bool) -> Result<()> {
    let root = find_project_root()?;
    if !root.join(".git").exists() {
        bail!("not a git repository (no .git at project root)");
    }

    let codesage_bin =
        std::env::current_exe().context("resolving current_exe for git hook body")?;
    let codesage_path = codesage_bin
        .to_str()
        .with_context(|| {
            format!(
                "codesage binary path is not valid UTF-8: {}",
                codesage_bin.display()
            )
        })?
        .to_owned();

    let outcome = install_hooks_at(&root, &codesage_path, with_leak_check)?;
    println!(
        "summary: {} installed, {} skipped",
        outcome.installed.len(),
        outcome.skipped.len()
    );
    if strict && !outcome.skipped.is_empty() {
        bail!(
            "{} hook(s) skipped: {} (--strict)",
            outcome.skipped.len(),
            outcome.skipped.join(", ")
        );
    }

    Ok(())
}

/// A pre-existing hook without the codesage marker is user-owned: it is never
/// overwritten, only reported. The caller decides whether that is an error.
pub(crate) fn install_hooks_at(
    root: &std::path::Path,
    codesage_path: &str,
    with_leak_check: bool,
) -> Result<InstallOutcome> {
    let (hooks_dir, is_husky) = resolve_hooks_dir(root)?;
    let directory = HookDirectory::create(&hooks_dir)?;

    let hook_body = generate_post_commit_hook_body(codesage_path);

    // Incremental git indexing detects rewritten ancestry and falls back to a full scan.
    let hook_names = ["post-commit", "post-merge", "post-checkout", "post-rewrite"];
    let mut outcome = InstallOutcome::default();
    for name in &hook_names {
        let path = hooks_dir.join(name);
        let existing = directory.read(name)?;
        if let Some(existing) = &existing
            && !existing.content().contains("codesage install-hooks")
        {
            println!(
                "skip: {} already exists and is not a codesage hook — \
                     codesage will NOT auto-reindex on {name}",
                path.display()
            );
            println!(
                "      to wire it up, chain `codesage index --lock-wait 60` and \
                     `codesage git-index --incremental --lock-wait 60` into your existing \
                     hook (backgrounded), or move it aside and re-run `codesage install-hooks`"
            );
            outcome.skipped.push(format!("{name} (foreign hook)"));
            continue;
        }

        directory.write(name, hook_body.as_bytes(), 0o755, existing.as_ref())?;

        println!("installed: {}", path.display());
        outcome.installed.push(path);
    }

    if is_husky && !outcome.installed.is_empty() {
        exclude_husky_hook_paths(root, &outcome.installed)?;
    }

    install_leak_check_hook(root, &hooks_dir, is_husky, with_leak_check, &mut outcome)?;

    Ok(outcome)
}

/// Sequence both passes because they share the index lock; failure in one must not skip the other.
/// Wait for the watcher, which never refreshes features or git history.
/// Record pre-run HEAD/content state per pass, only after that pass succeeds, so failures and
/// concurrent edits force a retry of the failed pass alone. Exclude .codesage state from the
/// digest to avoid self-invalidation.
/// Keep the configured device: mixing CPU/CUDA vectors would violate the fingerprint.
pub(crate) fn generate_post_commit_hook_body(bin: &str) -> String {
    let bin = shell_single_quote(bin);
    let stale_min = codesage_graph::hook_health::STALE_LOCK_SECS / 60;
    let hook_run_patterns = codesage_graph::hook_health::INDEXING_HOOKS
        .iter()
        .flat_map(|name| {
            [
                format!("*/hooks/{name}*"),
                format!("*.husky/{name}*"),
                format!("*.husky/_/{name}*"),
            ]
        })
        .collect::<Vec<_>>()
        .join("|");
    format!(
        "#!/bin/sh\n\
         # installed by codesage install-hooks\n\
         root=\"$(git rev-parse --show-toplevel 2>/dev/null)\" || exit 0\n\
         [ -d \"$root/.codesage\" ] || exit 0\n\
         # `-d` follows symlinks, so a hostile repo can ship .codesage as a\n\
         # directory symlink and redirect every state path below it.\n\
         [ -L \"$root/.codesage\" ] && exit 0\n\
         NICE=\"nice -n 19\"\n\
         IONICE=\"\"\n\
         command -v ionice >/dev/null 2>&1 && IONICE=\"ionice -c 3\"\n\
         log=\"$root/.codesage/hooks.log\"\n\
         # Refuse a symlinked or otherwise non-regular log target: a hostile\n\
         # repo could ship .codesage/hooks.log as a symlink and turn every\n\
         # commit's append (and >1MB truncate) into a write on an arbitrary\n\
         # file. Keep running, just without a log.\n\
         if [ -L \"$log\" ] || {{ [ -e \"$log\" ] && [ ! -f \"$log\" ]; }}; then log=/dev/null; fi\n\
         # Keep the log bounded: truncate before this run once it passes 1MB.\n\
         [ -f \"$log\" ] && [ \"$(wc -c <\"$log\")\" -gt 1048576 ] && : >\"$log\"\n\
         # Open the checked log once and keep it: a branch checked out during\n\
         # the run could put a symlink at its path.\n\
         # In a subshell: a failed redirection of `:` ends the whole script.\n\
         ( : >>\"$log\" ) 2>/dev/null || log=/dev/null\n\
         exec 3>>\"$log\"\n\
         # Early exit: the previous successful run recorded the HEAD it indexed\n\
         # and a digest of the worktree status. When both still match, nothing\n\
         # this hook indexes has changed and the binary is not started at all.\n\
         # Same symlink guard as the log: a planted state file must never turn\n\
         # the stamp write into a write elsewhere, nor a forged stamp into a\n\
         # permanent skip.\n\
         state=\"$root/.codesage/hook-state\"\n\
         if [ -L \"$state\" ] || {{ [ -e \"$state\" ] && [ ! -f \"$state\" ]; }}; then state=/dev/null; fi\n\
         # git-index keeps its own stamp, so a failed history pass is retried\n\
         # without repeating an index pass that already succeeded.\n\
         gstate=\"$root/.codesage/hook-git-state\"\n\
         if [ -L \"$gstate\" ] || {{ [ -e \"$gstate\" ] && [ ! -f \"$gstate\" ]; }}; then gstate=/dev/null; fi\n\
         # Content digest of the worktree relative to HEAD: the name of every\n\
         # tracked file that differs from HEAD (modified, staged, deleted) and\n\
         # of every untracked file, NUL-delimited end to end, then a checksum\n\
         # of each one's content. The name list is digested too, so a\n\
         # deletion or rename changes the stamp. A file over 8 MB, or past\n\
         # the 256 MB total read budget, contributes its size and mtime\n\
         # instead of its content. The budget is ONE number for the whole\n\
         # digest, carried across xargs batches through a file: a per-batch\n\
         # counter reset every time xargs split a long list, and the\n\
         # whole-patch read before it had no bound at all.\n\
         # Each stage's status is checked; one failure fails the digest.\n\
         worktree_digest() {{\n\
           list=\"$(mktemp)\" || return 1\n\
           budget=\"$(mktemp)\" || {{ rm -f \"$list\"; return 1; }}\n\
           trap 'rm -f \"$list\" \"$budget\"' EXIT INT TERM\n\
           {{ git -c core.fsmonitor=false diff --name-only -z HEAD -- . ':(exclude).codesage' && git -c core.fsmonitor=false ls-files -z -o --exclude-standard -- . ':(exclude).codesage'; }} >\"$list\" || return 1\n\
           printf 268435456 >\"$budget\" || return 1\n\
           # shellcheck disable=SC2016 # the inner script runs in its own sh; nothing here expands\n\
           sums=\"$(xargs -0 sh -c '\n\
             budget_file=\"$1\"; shift\n\
             budget=\"$(cat \"$budget_file\")\" || exit 1\n\
             for f; do\n\
               if [ -L \"$f\" ]; then\n\
                 target=\"$(readlink -- \"$f\")\" || exit 1\n\
                 printf \"%s -> %s\\n\" \"$f\" \"$target\"\n\
               elif [ -f \"$f\" ]; then\n\
                 size=\"$(wc -c <\"$f\")\" || exit 1\n\
                 size=$((size))\n\
                 if [ \"$size\" -gt 8388608 ] || [ \"$size\" -gt \"$budget\" ]; then\n\
                   mtime=\"$(stat -c %Y -- \"$f\" 2>/dev/null || stat -f %m -- \"$f\")\" || exit 1\n\
                   printf \"%s size=%s mtime=%s\\n\" \"$f\" \"$size\" \"$mtime\"\n\
                 else\n\
                   budget=$((budget - size))\n\
                   cksum -- \"$f\" || exit 1\n\
                 fi\n\
               else printf \"%s (special)\\n\" \"$f\"\n\
               fi\n\
             done\n\
             printf \"%s\" \"$budget\" >\"$budget_file\" || exit 1' sh \"$budget\" <\"$list\")\" || return 1\n\
           names=\"$(cksum <\"$list\")\" || return 1\n\
           printf '%s\\n%s\\n' \"$names\" \"$sums\" | cksum\n\
         }}\n\
         # Returns 0 when both passes already recorded the tree as it is now.\n\
         read_tree() {{\n\
           head=\"$(git rev-parse HEAD 2>/dev/null)\" || head=\"\"\n\
           stamp=\"\"\n\
           index_current=0\n\
           [ -n \"$head\" ] || return 1\n\
           digest=\"$(worktree_digest 2>/dev/null)\" || return 1\n\
           stamp=\"$head $digest\"\n\
           [ -f \"$state\" ] && [ \"$(cat \"$state\" 2>/dev/null)\" = \"$stamp\" ] || return 1\n\
           index_current=1\n\
           [ -f \"$gstate\" ] && [ \"$(cat \"$gstate\" 2>/dev/null)\" = \"$stamp\" ]\n\
         }}\n\
         lockdir=\"$root/.codesage/hook-index.lock\"\n\
         # A run in progress may be reading this tree under another stamp, so\n\
         # it is asked for another look below even when the stamps match.\n\
         if read_tree && [ ! -d \"$lockdir\" ]; then\n\
           echo \"[$(date)] $(basename \"$0\") hook skip: HEAD and worktree unchanged since last index\" >&3\n\
           exit 0\n\
         fi\n\
         # Run structural+semantic index then git-history index sequentially\n\
         # in one background subshell. Both subcommands take the same\n\
         # project lock and would silently skip on contention if launched in\n\
         # parallel. Each pass runs regardless of the other's outcome; its\n\
         # output and exit status append to the log. The daemon's filesystem\n\
         # watcher contends for the same lock around commit time but never\n\
         # runs feature mapping or git-history indexing, so --lock-wait\n\
         # polls it out instead of skipping. The device is the configured\n\
         # one (or the daemon's resident session); the hook never overrides it.\n\
         # Each pass records the stamp in its own file only after it exits 0,\n\
         # so a failed pass — or one that exited 75 because another indexer\n\
         # held the lock for the whole wait — is retried by the next hook. A\n\
         # matching index stamp skips only the index pass: an unfinished\n\
         # git-history rebuild continues on the next hook without a repeat of\n\
         # the costlier index pass. An empty stamp (no HEAD, or a digest stage\n\
         # failed) is never recorded.\n\
         pidfile=\"$lockdir/pid\"\n\
         # Single-flight: rapid commits must not queue serial full passes.\n\
         # `mkdir` is atomic; the loser leaves an `again` directory in the lock,\n\
         # logs, and exits 0. The winner may have read the tree before the\n\
         # loser's commit, so it looks once more before it lets the lock go;\n\
         # any number of losers during one run cost at most one more run. The\n\
         # winner's subshell records its pid inside\n\
         # the lock so a SIGKILLed run (no trap runs on SIGKILL) is recognised\n\
         # by the next fire: a lock whose pid is dead, or belongs to a process\n\
         # that is not a hook run (pid reuse), is reaped at once whatever its\n\
         # age. A lock whose pid is a live hook run is never reaped — a first\n\
         # full semantic pass can run well past {stale_min} minutes. Only a\n\
         # lock written by an older hook, with no pid file, is reaped by age\n\
         # ({stale_min} minutes). Reapers serialise through a second\n\
         # `mkdir` (`.reap`): the holder re-reads the pid, renames the lock\n\
         # away, and re-creates it, so of N concurrent fires exactly one\n\
         # proceeds and a lock that was already reaped and re-taken is left\n\
         # alone. A `.reap` orphaned by a crash mid-reap ages out like the\n\
         # lock itself.\n\
         # Liveness comes from the `kill -0` builtin (EPERM still means alive),\n\
         # with `ps -p` as a fallback. `ps -o args=` only demotes a live pid\n\
         # whose command line is readable and is not a hook run — one that\n\
         # names a hook file (this hooks directory, `*/hooks/<hook>`, or a\n\
         # Husky `.husky/<hook>`): pid reuse, including a recycled pid now\n\
         # running the codesage binary itself. A missing or BusyBox `ps`\n\
         # never turns a live run into a dead one. Pid-bearing locks have no\n\
         # age backstop by design; only this check frees them.\n\
         hook_alive() {{\n\
           kill -0 \"$1\" 2>/dev/null || ps -p \"$1\" >/dev/null 2>&1 || return 1\n\
           args=\"$(ps -p \"$1\" -o args= 2>/dev/null)\" || return 0\n\
           [ -n \"$args\" ] || return 0\n\
           case $args in *\"$(dirname \"$0\")/\"*|{hook_run_patterns}) return 0 ;; esac\n\
           return 1\n\
         }}\n\
         [ -n \"$(find \"$lockdir.reap\" -mmin +{stale_min} 2>/dev/null)\" ] && rm -f \"$lockdir.reap/owner\" && rmdir \"$lockdir.reap\" 2>/dev/null\n\
         # The reap is logged by whoever renamed the lock away, even if a\n\
         # plain `mkdir` from another fire wins the re-creation: that fire\n\
         # runs, this one skips, and the tree is covered either way. For a\n\
         # pidless lock the pid re-read compares empty to empty: it only\n\
         # proves no pid appeared since the first look, not identity.\n\
         # The `mkdir` of uutils coreutils (Ubuntu 25.10 and later) can report\n\
         # success to two callers that create a directory at the same moment.\n\
         # The file that the shell creates exclusively in it decides.\n\
         own_dir() {{\n\
           mkdir \"$1\" 2>/dev/null && ( set -C; : >\"$2\" ) 2>/dev/null\n\
         }}\n\
         claim_lock() {{\n\
           own_dir \"$lockdir.reap\" \"$lockdir.reap/owner\" || return 1\n\
           claimed=1\n\
           if [ \"$(head -c 32 \"$pidfile\" 2>/dev/null)\" = \"$1\" ] && mv \"$lockdir\" \"$lockdir.dead.$$\" 2>/dev/null; then\n\
             rm -rf \"$lockdir.dead.$$\"\n\
             echo \"[$(date)] $(basename \"$0\") reaped $2 lock${{1:+ pid=$1}}\" >&3\n\
             own_dir \"$lockdir\" \"$pidfile\" && claimed=0\n\
           fi\n\
           rm -f \"$lockdir.reap/owner\"\n\
           rmdir \"$lockdir.reap\" 2>/dev/null\n\
           return \"$claimed\"\n\
         }}\n\
         take_lock() {{\n\
           lockpid=\"\"\n\
           if [ -f \"$pidfile\" ] && [ ! -L \"$pidfile\" ]; then\n\
             lockpid=\"$(head -c 32 \"$pidfile\" 2>/dev/null)\"\n\
             case $lockpid in ''|*[!0-9]*) lockpid=\"\" ;; esac\n\
           fi\n\
           if own_dir \"$lockdir\" \"$pidfile\"; then\n\
             return 0\n\
           elif [ -n \"$lockpid\" ] && ! hook_alive \"$lockpid\" && claim_lock \"$lockpid\" dead; then\n\
             return 0\n\
           elif [ -z \"$lockpid\" ] && [ -n \"$(find \"$lockdir\" -mmin +{stale_min} 2>/dev/null)\" ] && claim_lock \"\" stale; then\n\
             return 0\n\
           fi\n\
           return 1\n\
         }}\n\
         # Fails when the winner released the lock meanwhile. `mkdir` never\n\
         # follows a planted symlink at its last path component.\n\
         ask_again() {{\n\
           [ ! -L \"$lockdir\" ] || return 1\n\
           mkdir \"$lockdir/again\" 2>/dev/null || [ -d \"$lockdir/again\" ]\n\
         }}\n\
         tries=0\n\
         until take_lock; do\n\
           tries=$((tries + 1))\n\
           if ask_again || [ \"$tries\" -ge 5 ]; then\n\
             echo \"[$(date)] $(basename \"$0\") hook skip: another index already running\" >&3\n\
             exit 0\n\
           fi\n\
         done\n\
         # Release only a lock this run still owns: a reaper that took the\n\
         # lock over must not have its lock removed by the run it displaced.\n\
         # Fails only when a hook asked for another look: `rmdir` keeps a\n\
         # directory that is not empty, so no request is lost between the\n\
         # last look and the release.\n\
         release_lock() {{\n\
           if [ -n \"$pid\" ]; then\n\
             [ \"$(head -c 32 \"$pidfile\" 2>/dev/null)\" = \"$pid\" ] || return 0\n\
             rm -f \"$pidfile\"\n\
           elif [ -e \"$pidfile\" ]; then\n\
             return 0\n\
           fi\n\
           rmdir \"$lockdir\" 2>/dev/null && return 0\n\
           [ -d \"$lockdir/again\" ] || return 0\n\
           write_pid\n\
           return 1\n\
         }}\n\
         # Same symlink guard as the state file: the pid write must land\n\
         # inside the lock directory and nowhere else.\n\
         write_pid() {{\n\
           if [ -n \"$pid\" ] && [ ! -L \"$pidfile\" ] && {{ [ ! -e \"$pidfile\" ] || [ -f \"$pidfile\" ]; }}; then\n\
             printf '%s' \"$pid\" >\"$pidfile\"\n\
           fi\n\
         }}\n\
         log_exit() {{\n\
           echo \"[$(date)] $(basename \"$0\") hook exit=$rc pid=$pid\"\n\
         }}\n\
         # A run ended by a signal, or before its passes, gives the lock back\n\
         # without another look.\n\
         # Define outside the subshell so ShellCheck can follow the EXIT trap.\n\
         hook_exit() {{\n\
           rc=$?\n\
           log_exit\n\
           release_lock || {{ rmdir \"$lockdir/again\" 2>/dev/null; release_lock; }}\n\
         }}\n\
         # A pass during which a hook asked for another look may have read some\n\
         # other tree, even when the old one is back by now (a branch switch and\n\
         # back), so it leaves no stamp and runs again. The path is checked at\n\
         # each write, for the same reason as the log.\n\
         put_stamp() {{\n\
           if [ ! -d \"$lockdir/again\" ] && [ -n \"$stamp\" ] && [ \"$rc\" -eq 0 ] && [ ! -L \"$root/.codesage\" ] && [ ! -L \"$1\" ]; then\n\
             printf '%s\\n' \"$stamp\" >\"$1\"\n\
           fi\n\
         }}\n\
         # The stamp of the last run goes before the pass changes the index: a\n\
         # pass that leaves none must not leave that one standing either.\n\
         clear_stamp() {{\n\
           if [ -f \"$1\" ] && [ ! -L \"$1\" ] && [ ! -L \"$root/.codesage\" ]; then rm -f \"$1\"; fi\n\
         }}\n\
         # Husky runs hooks with `sh -e`, so a failed pass must stay in an `||` list.\n\
         run_passes() {{\n\
           echo \"[$(date)] $(basename \"$0\") hook start pid=$pid\"\n\
           rc=0\n\
           if [ \"$index_current\" -eq 1 ]; then\n\
             echo \"[$(date)] index skip: unchanged since last index\"\n\
           else\n\
             clear_stamp \"$state\"\n\
             # shellcheck disable=SC2086 # IONICE and NICE are command words, split on purpose\n\
             $IONICE $NICE {bin} index --lock-wait 60 || rc=$?\n\
             put_stamp \"$state\"\n\
             echo \"[$(date)] index exit=$rc\"\n\
           fi\n\
           index_rc=$rc\n\
           rc=0\n\
           clear_stamp \"$gstate\"\n\
           # shellcheck disable=SC2086\n\
           $IONICE $NICE {bin} git-index --incremental --lock-wait 60 || rc=$?\n\
           put_stamp \"$gstate\"\n\
           echo \"[$(date)] git-index exit=$rc\"\n\
           [ \"$index_rc\" -eq 0 ] || rc=$index_rc\n\
           log_exit\n\
         }}\n\
         # `$$` inside `( ... ) &` is still the parent's pid, which exits at\n\
         # once; the subshell learns its own pid from a child's PPID.\n\
         # shellcheck disable=SC2016 # the inner sh expands $PPID itself\n\
         ( pid=\"$(exec sh -c 'echo \"$PPID\"')\"\n\
           case $pid in ''|*[!0-9]*) pid=\"\" ;; esac\n\
           trap hook_exit EXIT\n\
           # sh runs a signal trap only after the foreground child returns, so\n\
           # the exit line for INT/TERM follows the in-flight pass.\n\
           trap 'exit 130' INT\n\
           trap 'exit 143' TERM\n\
           write_pid\n\
           cd \"$root\" || exit 0\n\
           # Another run may have ended, or the tree changed, before the lock was\n\
           # taken: only a tree read under the lock may name the stamp.\n\
           rc=0\n\
           rmdir \"$lockdir/again\" 2>/dev/null || :\n\
           read_tree || run_passes\n\
           until release_lock; do\n\
             rmdir \"$lockdir/again\" || break\n\
             read_tree || run_passes\n\
           done\n\
           trap - EXIT\n\
           exit \"$rc\" ) >&3 2>&1 3>&- &\n\
         # An explicit parent exit hides the worker's EXIT trap from ShellCheck.\n\
         :\n",
    )
}

fn shell_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

/// Opt-in because this executes repository-supplied code on the next commit.
/// Delegate to the script so changes do not require reinstalling the hook.
fn install_leak_check_hook(
    root: &std::path::Path,
    hooks_dir: &std::path::Path,
    is_husky: bool,
    enabled: bool,
    outcome: &mut InstallOutcome,
) -> Result<()> {
    let script = root.join("scripts/leak-check.sh");
    if !script.exists() {
        if enabled {
            println!("skip: --with-leak-check passed but no scripts/leak-check.sh in repo");
            outcome
                .skipped
                .push("pre-commit (no scripts/leak-check.sh)".to_owned());
        }
        return Ok(());
    }
    if !enabled {
        println!(
            "notice: scripts/leak-check.sh found; rerun with --with-leak-check to install it as a pre-commit hook"
        );
        return Ok(());
    }

    let path = hooks_dir.join("pre-commit");
    let directory = HookDirectory::create(hooks_dir)?;
    let existing = directory.read("pre-commit")?;
    if let Some(existing) = &existing
        && !existing.content().contains("codesage install-hooks")
    {
        println!(
            "skip: {} already exists and is not a codesage hook — \
                 the leak-check will NOT run on commit",
            path.display()
        );
        println!(
            "      to wire it up, exec scripts/leak-check.sh from your existing \
                 pre-commit hook, or move it aside and re-run \
                 `codesage install-hooks --with-leak-check`"
        );
        outcome.skipped.push("pre-commit (foreign hook)".to_owned());
        return Ok(());
    }

    let body = "#!/bin/sh\n\
                # installed by codesage install-hooks\n\
                root=\"$(git rev-parse --show-toplevel 2>/dev/null)\" || exit 0\n\
                script=\"$root/scripts/leak-check.sh\"\n\
                [ -x \"$script\" ] || exit 0\n\
                exec \"$script\"\n";
    directory.write("pre-commit", body.as_bytes(), 0o755, existing.as_ref())?;
    println!("installed: {} (leak-check)", path.display());
    outcome.installed.push(path.clone());

    if is_husky {
        exclude_husky_hook_paths(root, std::slice::from_ref(&path))?;
    }

    Ok(())
}

#[derive(Debug)]
pub(crate) enum HooksLayout {
    /// Default shared hooks directory.
    Git(PathBuf),
    /// Install in user_dir: package installation overwrites the generated runtime directory.
    /// Git runs no hooks until that runtime exists.
    Husky {
        user_dir: PathBuf,
        runtime_dir: PathBuf,
        runtime_present: bool,
    },
}

pub(crate) fn read_hooks_path(root: &std::path::Path) -> Option<String> {
    // Match Git's tilde expansion instead of resolving a literal ~/ below root.
    codesage_graph::git_command(root)
        .arg("config")
        .arg("--type=path")
        .arg("--get")
        .arg("core.hooksPath")
        .output()
        .ok()
        .and_then(|out| {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if s.is_empty() { None } else { Some(s) }
            } else {
                None
            }
        })
}

pub(crate) fn classify_hooks_path(
    root: &std::path::Path,
    configured: Option<&str>,
) -> Result<HooksLayout> {
    let Some(raw) = configured else {
        let common = git_common_dir(root)
            .ok_or_else(|| anyhow::anyhow!("unable to resolve git common dir"))?;
        let hooks = common.join("hooks");
        HookDirectory::open(&hooks, false)?;
        return Ok(HooksLayout::Git(hooks));
    };
    let path = std::path::Path::new(raw);
    let resolved = if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    };
    let configured_dir = HookDirectory::open(&resolved, false)?;
    // Explicit configuration of the default directory needs no special treatment.
    if let Some(common) = git_common_dir(root) {
        let default_hooks = common.join("hooks");
        // An unused default directory must not block a configured Husky directory.
        let default_dir = HookDirectory::open(&default_hooks, false).ok().flatten();
        let same = match (&configured_dir, &default_dir) {
            (Some(a), Some(b)) => a.same_directory(b)?,
            _ => resolved == default_hooks,
        };
        if same {
            return Ok(HooksLayout::Git(default_hooks));
        }
    }
    let runtime_present = match &configured_dir {
        Some(directory) => {
            directory.has_regular_file("h")? || directory.has_regular_file("husky.sh")?
        }
        None => false,
    };
    // Fresh Husky clones may lack the generated runtime; recognize its directory layout.
    let looks_like_husky_runtime = resolved.file_name().is_some_and(|n| n == "_")
        && match resolved.parent() {
            Some(parent) => HookDirectory::open(parent, false)?.is_some(),
            None => false,
        };
    if runtime_present || looks_like_husky_runtime {
        let user_dir = resolved
            .parent()
            .ok_or_else(|| anyhow::anyhow!("husky hooks dir has no parent"))?
            .to_path_buf();
        return Ok(HooksLayout::Husky {
            user_dir,
            runtime_dir: resolved,
            runtime_present,
        });
    }
    bail!(
        "core.hooksPath is set to {} but it does not look like a Husky setup; \
         refusing to install hooks. Install manually or clear core.hooksPath.",
        resolved.display()
    );
}

fn resolve_hooks_dir(root: &std::path::Path) -> Result<(PathBuf, bool)> {
    let configured = read_hooks_path(root);
    match classify_hooks_path(root, configured.as_deref())? {
        HooksLayout::Git(dir) => Ok((dir, false)),
        HooksLayout::Husky {
            user_dir,
            runtime_dir,
            runtime_present,
        } => {
            if !runtime_present {
                println!(
                    "notice: husky runtime dir {} does not exist yet; git runs no hooks in this \
                     repo until your package-manager install regenerates it",
                    runtime_dir.display()
                );
            }
            Ok((user_dir, true))
        }
    }
}

fn exclude_husky_hook_paths(root: &std::path::Path, hooks: &[PathBuf]) -> Result<()> {
    let Some(exclude) = git_local_exclude_path(root) else {
        return Ok(());
    };
    let parent = exclude.parent().context("git exclude path has no parent")?;
    let directory = HookDirectory::create(parent)?;
    let existing = directory.read("exclude")?;
    let text = existing
        .as_ref()
        .map(|file| file.content())
        .unwrap_or_default();
    let mut to_add: Vec<String> = Vec::new();
    for hook in hooks {
        let Ok(rel) = hook.strip_prefix(root) else {
            continue;
        };
        let line = format!("/{}", rel.display());
        if !text.lines().any(|l| l.trim() == line.trim()) {
            to_add.push(line);
        }
    }
    if to_add.is_empty() {
        return Ok(());
    }
    let mut body = existing
        .as_ref()
        .map(|file| file.bytes().to_vec())
        .unwrap_or_default();
    use std::io::Write;
    writeln!(body, "\n# codesage husky hooks")?;
    for line in &to_add {
        writeln!(body, "{line}")?;
    }
    let mode = existing.as_ref().map(|file| file.mode()).unwrap_or(0o600);
    directory.write("exclude", &body, mode, existing.as_ref())?;
    println!(
        "    added {} husky hook path(s) to .git/info/exclude",
        to_add.len()
    );
    Ok(())
}

fn git_local_exclude_path(cwd: &std::path::Path) -> Option<std::path::PathBuf> {
    Some(git_common_dir(cwd)?.join("info").join("exclude"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tempdir() -> tempfile::TempDir {
        tempfile::tempdir_in(std::env::temp_dir().canonicalize().unwrap()).unwrap()
    }

    // A concurrent test's fork can hold a just-written script's fd until its
    // exec, so the first spawn may hit ETXTBSY; retry briefly.
    fn run_script(hook: &std::path::Path, root: &std::path::Path) -> std::process::ExitStatus {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            match std::process::Command::new(hook).current_dir(root).status() {
                Ok(status) => return status,
                Err(e)
                    if e.kind() == std::io::ErrorKind::ExecutableFileBusy
                        && std::time::Instant::now() < deadline =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(e) => panic!("hook spawn failed: {e}"),
            }
        }
    }

    #[test]
    fn husky9_runtime_dir_is_recognized_even_before_it_is_generated() {
        let root = tempdir();
        std::fs::create_dir(root.path().join(".husky")).unwrap();
        let configured = root.path().join(".husky/_");
        match classify_hooks_path(root.path(), Some(configured.to_str().unwrap())).unwrap() {
            HooksLayout::Husky {
                user_dir,
                runtime_dir,
                runtime_present,
            } => {
                assert_eq!(user_dir, root.path().join(".husky"));
                assert_eq!(runtime_dir, configured);
                assert!(!runtime_present, "no `_/h` on disk yet");
            }
            HooksLayout::Git(_) => panic!("husky layout read as plain git"),
        }
    }

    #[test]
    fn husky_runtime_dir_with_the_h_shim_is_recognized_as_present() {
        let root = tempdir();
        std::fs::create_dir_all(root.path().join(".husky/_")).unwrap();
        std::fs::write(root.path().join(".husky/_/h"), "#!/bin/sh\n").unwrap();
        let configured = root.path().join(".husky/_");
        match classify_hooks_path(root.path(), Some(configured.to_str().unwrap())).unwrap() {
            HooksLayout::Husky {
                user_dir,
                runtime_present,
                ..
            } => {
                assert_eq!(user_dir, root.path().join(".husky"));
                assert!(runtime_present);
            }
            HooksLayout::Git(_) => panic!("husky layout read as plain git"),
        }
    }

    #[test]
    fn an_unrelated_hooks_path_is_still_refused() {
        let root = tempdir();
        std::fs::create_dir(root.path().join("custom-hooks")).unwrap();
        let configured = root.path().join("custom-hooks");
        let err = classify_hooks_path(root.path(), Some(configured.to_str().unwrap()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not look like a Husky setup"), "{err}");
        let orphan = root.path().join("nope/_");
        assert!(classify_hooks_path(root.path(), Some(orphan.to_str().unwrap())).is_err());
    }

    #[test]
    fn post_commit_hook_runs_both_passes_independently() {
        let body = generate_post_commit_hook_body("/usr/local/bin/codesage");
        assert!(
            body.contains("'/usr/local/bin/codesage' index --lock-wait 60 || rc=$?"),
            "expected logged `index --lock-wait` invocation, got:\n{body}"
        );
        assert!(
            !body.contains("--device"),
            "the hook must never override the configured device, got:\n{body}"
        );
        assert!(
            body.contains(
                "'/usr/local/bin/codesage' git-index --incremental --lock-wait 60 || rc=$?"
            ),
            "expected logged `git-index --incremental --lock-wait` invocation, got:\n{body}"
        );
        assert!(
            !body.contains("--lock-wait 60 &&"),
            "passes must not be `&&`-chained (index failure would skip git-index):\n{body}"
        );
        assert!(
            body.contains("index exit=$rc") && body.contains("git-index exit=$rc"),
            "each pass's exit status must be logged, got:\n{body}"
        );
        let backgrounded_lines: Vec<&str> = body
            .lines()
            .filter(|l| l.trim_end().ends_with(" &"))
            .collect();
        assert_eq!(
            backgrounded_lines.len(),
            1,
            "expected exactly one background `&` line, got {} lines:\n{}",
            backgrounded_lines.len(),
            backgrounded_lines.join("\n")
        );
    }

    #[test]
    fn post_commit_hook_logs_to_bounded_hooks_log() {
        let body = generate_post_commit_hook_body("/x");
        assert!(
            body.contains("log=\"$root/.codesage/hooks.log\""),
            "hook output must land in .codesage/hooks.log, got:\n{body}"
        );
        assert!(
            body.contains("1048576"),
            "expected the 1MB truncation guard, got:\n{body}"
        );
        assert!(
            !body.contains(") >/dev/null"),
            "hook output must not be discarded to /dev/null:\n{body}"
        );
        // Installer idempotence and doctor detection share this marker.
        assert!(
            body.contains("codesage install-hooks"),
            "marker string must survive template changes:\n{body}"
        );
    }

    #[test]
    fn post_commit_hook_shell_quotes_codesage_path() {
        let body = generate_post_commit_hook_body("/tmp/cod\"e$age`bin's/codesage");

        assert!(
            body.contains("'/tmp/cod\"e$age`bin'\"'\"'s/codesage' index --lock-wait 60"),
            "expected shell-quoted binary path, got:\n{body}"
        );
        assert!(
            !body.contains("\"/tmp/cod\"e$age`bin's/codesage\""),
            "double-quoted binary path would still allow shell expansion:\n{body}"
        );
    }

    #[test]
    fn shell_single_quote_escapes_single_quotes() {
        assert_eq!(
            shell_single_quote("/tmp/a'b/codesage"),
            "'/tmp/a'\"'\"'b/codesage'"
        );
        assert_eq!(shell_single_quote("/tmp/codesage"), "'/tmp/codesage'");
    }

    #[test]
    fn post_commit_hook_early_exit_keys_on_head_and_content_digest() {
        let body = generate_post_commit_hook_body("/x");
        assert!(
            body.contains("state=\"$root/.codesage/hook-state\""),
            "expected the hook-state path, got:\n{body}"
        );
        assert!(
            !body.contains("git status"),
            "the stamp must not be keyed on `git status` output:\n{body}"
        );
        assert!(
            !body.contains("--binary"),
            "tracked changes must not be read whole through `git diff --binary`:\n{body}"
        );
        assert!(
            body.contains(
                "{ git -c core.fsmonitor=false diff --name-only -z HEAD -- . ':(exclude).codesage' && git -c core.fsmonitor=false ls-files -z -o --exclude-standard -- . ':(exclude).codesage'; } >\"$list\" || return 1"
            ),
            "tracked and untracked names must be listed NUL-delimited into one list with both stages checked and no repository fsmonitor command run, got:\n{body}"
        );
        assert!(
            body.contains("sums=\"$(xargs -0 sh -c '"),
            "names must be consumed NUL-delimited, never line-split, got:\n{body}"
        );
        assert!(
            !body.contains("while IFS= read -r f") && !body.contains("tr '\\0'"),
            "a newline-delimited read cannot carry a git-quoted name, got:\n{body}"
        );
        assert!(
            body.contains("cksum -- \"$f\" || exit 1"),
            "file content must be checksummed with the stage checked, got:\n{body}"
        );
        assert!(
            body.contains("[ \"$size\" -gt 8388608 ] || [ \"$size\" -gt \"$budget\" ]"),
            "a large file or an exhausted budget must fall back to size+mtime, got:\n{body}"
        );
        assert!(
            body.contains("budget=\"$(cat \"$budget_file\")\" || exit 1")
                && body.contains("printf \"%s\" \"$budget\" >\"$budget_file\" || exit 1")
                && body.contains("' sh \"$budget\" <\"$list\")\" || return 1"),
            "the byte budget must be carried across xargs batches through a file, got:\n{body}"
        );
        assert!(
            body.contains("names=\"$(cksum <\"$list\")\" || return 1")
                && body.contains("printf '%s\\n%s\\n' \"$names\" \"$sums\" | cksum"),
            "the name list itself must be part of the digest so a deletion is visible, got:\n{body}"
        );
        assert!(
            body.contains("target=\"$(readlink -- \"$f\")\" || exit 1"),
            "a readlink failure must fail the digest, not vanish behind printf, got:\n{body}"
        );
        assert!(
            body.contains("trap 'rm -f \"$list\" \"$budget\"' EXIT INT TERM"),
            "the temp files must be removed on every exit, got:\n{body}"
        );
        assert!(
            body.contains("stamp=\"\"\nindex_current=0\n[ -n \"$head\" ] || return 1\ndigest=\"$(worktree_digest 2>/dev/null)\" || return 1\nstamp=\"$head $digest\"\n"),
            "a failed digest must leave the stamp empty, got:\n{body}"
        );
        assert!(
            body.contains("stamp=\"$head $digest\"\n[ -f \"$state\" ] && [ \"$(cat \"$state\" 2>/dev/null)\" = \"$stamp\" ] || return 1\n"),
            "expected the skip comparison after a computed stamp only, got:\n{body}"
        );
        let skip = body.find("hook skip:").unwrap();
        let launch = body.find("hook start").unwrap();
        let record = body.find("put_stamp \"$state\"").unwrap();
        assert!(skip < launch && launch < record, "{body}");
        let index_pass = body.find("index --lock-wait 60").unwrap();
        let git_pass = body.find("git-index --incremental").unwrap();
        assert!(
            body.contains(
                "[ -n \"$stamp\" ] && [ \"$rc\" -eq 0 ] && [ ! -L \"$root/.codesage\" ] && [ ! -L \"$1\" ]; then\nprintf '%s\\n' \"$stamp\" >\"$1\"\n"
            ),
            "a stamp must require a computed digest, a pass exiting 0, and a path that is no link:\n{body}"
        );
        let index_record = body.find("put_stamp \"$state\"").unwrap();
        let git_record = body.find("put_stamp \"$gstate\"").unwrap();
        assert!(
            index_pass < index_record && index_record < git_pass && git_pass < git_record,
            "each stamp must follow its own pass, got:\n{body}"
        );
        assert!(
            body.contains(
                "if [ -L \"$gstate\" ] || { [ -e \"$gstate\" ] && [ ! -f \"$gstate\" ]; }; then gstate=/dev/null; fi"
            ),
            "expected the git stamp symlink guard, got:\n{body}"
        );
        assert!(
            body.find("[ -L \"$gstate\" ]").unwrap() < body.find("cat \"$gstate\"").unwrap(),
            "{body}"
        );
        assert!(
            body.contains(
                "if [ -L \"$state\" ] || { [ -e \"$state\" ] && [ ! -f \"$state\" ]; }; then state=/dev/null; fi"
            ),
            "expected the state symlink guard, got:\n{body}"
        );
        let guard = body.find("[ -L \"$state\" ]").unwrap();
        let first_read = body.find("cat \"$state\"").unwrap();
        assert!(guard < first_read, "{body}");
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_skips_the_binary_when_head_and_worktree_are_unchanged() {
        use std::os::unix::fs::PermissionsExt;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for args in [
            vec!["init", "-q"],
            vec!["config", "core.hooksPath", ".git/hooks"],
            vec!["config", "user.email", "t@example.com"],
            vec!["config", "user.name", "t"],
        ] {
            let status = std::process::Command::new("git")
                .args(&args)
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .current_dir(root)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        }
        std::fs::write(root.join("a.txt"), "a\n").unwrap();
        let status = std::process::Command::new("git")
            .args(["add", "a.txt"])
            .current_dir(root)
            .status()
            .unwrap();
        assert!(status.success());
        let status = std::process::Command::new("git")
            .args(["commit", "-q", "-m", "one"])
            .current_dir(root)
            .status()
            .unwrap();
        assert!(status.success(), "git commit failed");
        std::fs::create_dir_all(root.join(".codesage")).unwrap();

        let monitor_dir = tempfile::tempdir().unwrap();
        let monitor_log = monitor_dir.path().join("fsmonitor.log");
        let monitor = monitor_dir.path().join("fsmonitor-marker.sh");
        std::fs::write(
            &monitor,
            format!(
                "#!/bin/sh\necho \"$@\" >> '{}'\nexit 1\n",
                monitor_log.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&monitor, std::fs::Permissions::from_mode(0o755)).unwrap();
        let status = std::process::Command::new("git")
            .args(["config", "core.fsmonitor", monitor.to_str().unwrap()])
            .current_dir(root)
            .status()
            .unwrap();
        assert!(status.success());
        let armed = std::process::Command::new("git")
            .args(["ls-files", "-o", "--exclude-standard"])
            .current_dir(root)
            .output()
            .unwrap();
        assert!(armed.status.success());
        assert!(
            !std::fs::read_to_string(&monitor_log)
                .unwrap_or_default()
                .is_empty(),
            "fixture fsmonitor hook did not fire for plain git"
        );
        std::fs::write(&monitor_log, "").unwrap();

        let stub = root.join("codesage-stub");
        std::fs::write(
            &stub,
            "#!/bin/sh\necho \"stub ran: $1\" >> \"$(git rev-parse --show-toplevel)/.codesage/stub.mark\"\nexit 0\n",
        )
        .unwrap();
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();

        let hook = root.join(".git/hooks/post-commit");
        std::fs::create_dir_all(hook.parent().unwrap()).unwrap();
        std::fs::write(
            &hook,
            generate_post_commit_hook_body(stub.to_str().unwrap()),
        )
        .unwrap();
        std::fs::set_permissions(&hook, std::fs::Permissions::from_mode(0o755)).unwrap();

        let log = root.join(".codesage/hooks.log");
        let mark = root.join(".codesage/stub.mark");
        let wait_for = |needle: &str| {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                let content = std::fs::read_to_string(&log).unwrap_or_default();
                if content.contains(needle) {
                    return content;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "log never recorded {needle:?}:\n{content}"
                );
                std::thread::sleep(Duration::from_millis(50));
            }
        };

        assert!(run_script(&hook, root).success());
        wait_for("] git-index exit=0");
        let state = root.join(".codesage/hook-state");
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !state.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "hook-state never written"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        let stamp = std::fs::read_to_string(&state).unwrap();
        assert!(
            stamp.starts_with(&format!("{} ", head_sha(root))),
            "{stamp:?}"
        );
        assert_eq!(
            std::fs::read_to_string(&mark).unwrap(),
            "stub ran: index\nstub ran: git-index\n"
        );

        assert!(run_script(&hook, root).success());
        let content = wait_for("hook skip:");
        assert_eq!(content.matches("hook start").count(), 1, "{content}");
        assert_eq!(
            std::fs::read_to_string(&mark).unwrap(),
            "stub ran: index\nstub ran: git-index\n",
            "the binary must not run on an unchanged tree"
        );

        std::fs::write(root.join("a.txt"), "changed\n").unwrap();
        assert!(run_script(&hook, root).success());
        let starts_after = |n: usize, why: &str| {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                let content = std::fs::read_to_string(&log).unwrap_or_default();
                if content.matches("hook start").count() == n
                    && content.matches("] git-index exit=0").count() == n
                {
                    return;
                }
                assert!(std::time::Instant::now() < deadline, "{why}:\n{content}");
                std::thread::sleep(Duration::from_millis(50));
            }
        };
        starts_after(2, "dirty worktree must re-run the passes");
        let wait_stamp_change = |previous: &str| {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                let now = std::fs::read_to_string(&state).unwrap_or_default();
                if !now.is_empty() && now != previous {
                    return now;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "stamp never moved past {previous:?}"
                );
                std::thread::sleep(Duration::from_millis(50));
            }
        };
        let stamp_modified = wait_stamp_change(&stamp);

        // Status letters stay unchanged on a second edit; the content digest must change.
        std::fs::write(root.join("a.txt"), "changed again\n").unwrap();
        assert!(run_script(&hook, root).success());
        starts_after(3, "a second edit to an already-modified file must re-run");
        let stamp_modified_again = wait_stamp_change(&stamp_modified);

        std::fs::write(root.join("u.txt"), "u1\n").unwrap();
        assert!(run_script(&hook, root).success());
        starts_after(4, "a new untracked file must re-run");
        let stamp_untracked = wait_stamp_change(&stamp_modified_again);
        std::fs::write(root.join("u.txt"), "u2\n").unwrap();
        assert!(run_script(&hook, root).success());
        starts_after(5, "an edit to an untracked file must re-run");
        wait_stamp_change(&stamp_untracked);

        assert!(run_script(&hook, root).success());
        let content = wait_for("hook skip:");
        assert_eq!(content.matches("hook skip:").count(), 2, "{content}");
        assert_eq!(content.matches("hook start").count(), 5, "{content}");
        assert_eq!(
            std::fs::read_to_string(&monitor_log).unwrap(),
            "",
            "the worktree digest executed the repository fsmonitor command"
        );
    }

    /// Pins `core.hooksPath` repo-locally: product code reads it through the
    /// test process's own git environment, which a user's global config
    /// could otherwise redirect.
    fn init_git_repo(root: &std::path::Path) {
        for args in [
            &["init", "-q"][..],
            &["config", "core.hooksPath", ".git/hooks"][..],
        ] {
            let status = std::process::Command::new("git")
                .args(args)
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .current_dir(root)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        }
    }

    /// A live process whose command line is hook-shaped (`sh -c 'sleep 30'
    /// .git/hooks/post-commit`), standing in for a running hook subshell.
    #[cfg(unix)]
    fn spawn_hook_shaped_sleeper(root: &std::path::Path) -> std::process::Child {
        std::process::Command::new("sh")
            .args(["-c", "sleep 30", ".git/hooks/post-commit"])
            .current_dir(root)
            .spawn()
            .unwrap()
    }

    #[cfg(unix)]
    fn git_repo_with_one_commit(root: &std::path::Path) {
        for args in [
            vec!["init", "-q"],
            vec!["config", "core.hooksPath", ".git/hooks"],
            vec!["config", "user.email", "t@example.com"],
            vec!["config", "user.name", "t"],
        ] {
            let status = std::process::Command::new("git")
                .args(&args)
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .current_dir(root)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        }
        std::fs::write(root.join("a.txt"), "a\n").unwrap();
        for args in [vec!["add", "a.txt"], vec!["commit", "-q", "-m", "one"]] {
            let status = std::process::Command::new("git")
                .args(&args)
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .current_dir(root)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        }
        std::fs::create_dir_all(root.join(".codesage")).unwrap();
    }

    #[cfg(unix)]
    fn install_hook_with_stub(root: &std::path::Path, stub_body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let stub = root.join("codesage-stub");
        std::fs::write(&stub, stub_body).unwrap();
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
        let hook = root.join(".git/hooks/post-commit");
        std::fs::create_dir_all(hook.parent().unwrap()).unwrap();
        std::fs::write(
            &hook,
            generate_post_commit_hook_body(stub.to_str().unwrap()),
        )
        .unwrap();
        std::fs::set_permissions(&hook, std::fs::Permissions::from_mode(0o755)).unwrap();
        hook
    }

    #[cfg(unix)]
    fn wait_for_log(log: &std::path::Path, needle: &str) -> String {
        use std::time::Duration;
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let content = std::fs::read_to_string(log).unwrap_or_default();
            if content.contains(needle) {
                return content;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "log never recorded {needle:?}:\n{content}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Wait for the background subshell to complete n git-index passes.
    #[cfg(unix)]
    fn wait_for_passes(log: &std::path::Path, n: usize) -> String {
        use std::time::Duration;
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let content = std::fs::read_to_string(log).unwrap_or_default();
            if content.matches("hook start").count() == n
                && content.matches("] git-index exit=0").count() == n
            {
                return content;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "log never reached {n} completed passes:\n{content}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    #[cfg(unix)]
    fn wait_for_stamp(state: &std::path::Path, previous: &str) -> String {
        use std::time::Duration;
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let now = std::fs::read_to_string(state).unwrap_or_default();
            if !now.is_empty() && now != previous {
                return now;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "stamp never moved past {previous:?}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_digests_an_untracked_file_with_a_newline_in_its_name_by_content() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook = install_hook_with_stub(root, "#!/bin/sh\nexit 0\n");
        let log = root.join(".codesage/hooks.log");
        let state = root.join(".codesage/hook-state");

        // Newline listings quote this name; using the quoted spelling would miss its content.
        let odd = root.join("odd\nname.txt");
        std::fs::write(&odd, "u1\n").unwrap();
        assert!(run_script(&hook, root).success());
        wait_for_passes(&log, 1);
        let first = wait_for_stamp(&state, "");

        std::fs::write(&odd, "u2\n").unwrap();
        assert!(run_script(&hook, root).success());
        let content = wait_for_passes(&log, 2);
        assert_eq!(
            content.matches("hook skip:").count(),
            0,
            "an edit to an untracked file with a newline in its name was skipped:\n{content}"
        );
        let second = wait_for_stamp(&state, &first);
        assert_ne!(first, second);

        assert!(run_script(&hook, root).success());
        let content = wait_for_log(&log, "hook skip:");
        assert_eq!(content.matches("hook start").count(), 2, "{content}");
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_keys_a_large_modified_tracked_file_on_size_and_mtime_not_content() {
        use std::time::{Duration, SystemTime, UNIX_EPOCH};

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let big = root.join("big.bin");
        let size = 8 * 1024 * 1024 + 1;
        std::fs::write(&big, vec![b'0'; size]).unwrap();
        for args in [vec!["add", "big.bin"], vec!["commit", "-q", "-m", "big"]] {
            let status = std::process::Command::new("git")
                .args(&args)
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .current_dir(root)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        }
        let hook = install_hook_with_stub(root, "#!/bin/sh\nexit 0\n");
        let log = root.join(".codesage/hooks.log");
        let state = root.join(".codesage/hook-state");

        let stamp_time = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let write_big = |byte: u8, mtime: SystemTime| {
            std::fs::write(&big, vec![byte; size]).unwrap();
            std::fs::File::open(&big)
                .unwrap()
                .set_modified(mtime)
                .unwrap();
        };
        write_big(b'a', stamp_time);
        assert!(run_script(&hook, root).success());
        wait_for_passes(&log, 1);
        let first = wait_for_stamp(&state, "");

        // Same-size/mtime rewrites are deliberately invisible above the read budget.
        write_big(b'b', stamp_time);
        assert!(run_script(&hook, root).success());
        let content = wait_for_log(&log, "hook skip:");
        assert_eq!(
            content.matches("hook start").count(),
            1,
            "a large tracked change's content must not be read into the digest:\n{content}"
        );

        write_big(b'b', stamp_time + Duration::from_secs(60));
        assert!(run_script(&hook, root).success());
        wait_for_passes(&log, 2);
        let second = wait_for_stamp(&state, &first);
        assert_ne!(first, second);
    }

    /// Hooks that fire during a run cost one more run, however many they are. It
    /// indexes a commit the first run had not seen. HEAD being the same again
    /// does not prove that the first run read that tree.
    #[cfg(unix)]
    #[test]
    fn a_commit_made_during_a_hook_run_is_indexed_when_the_run_ends() {
        use std::time::{Duration, Instant};
        for commits in [0, 3] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            git_repo_with_one_commit(root);
            let hook = install_hook_with_stub(
                root,
                "#!/bin/sh\necho \"$1 $(git rev-parse HEAD)\" >>.codesage/stub.mark\n\
                 while [ -e .codesage/hold ]; do sleep 0.02; done\n",
            );
            let log = root.join(".codesage/hooks.log");
            let mark = root.join(".codesage/stub.mark");
            let hold = root.join(".codesage/hold");
            std::fs::write(&hold, "").unwrap();
            let first = head_sha(root);
            assert!(run_script(&hook, root).success());
            wait_for_log(&mark, "index ");

            for n in 0..commits {
                std::fs::write(root.join("a.txt"), format!("{n}\n")).unwrap();
                // Git runs the installed hook itself.
                let status = std::process::Command::new("git")
                    .args(["commit", "-qam", "next"])
                    .env("GIT_CONFIG_GLOBAL", "/dev/null")
                    .env("GIT_CONFIG_NOSYSTEM", "1")
                    .current_dir(root)
                    .status()
                    .unwrap();
                assert!(status.success());
            }
            if commits == 0 {
                assert!(run_script(&hook, root).success());
            }
            let content = std::fs::read_to_string(&log).unwrap();
            assert_eq!(
                content.matches("another index already running").count(),
                commits.max(1),
                "{content}"
            );
            std::fs::remove_file(&hold).unwrap();

            let deadline = Instant::now() + Duration::from_secs(60);
            while root.join(".codesage/hook-index.lock").exists() {
                assert!(Instant::now() < deadline, "the run never ended");
                std::thread::sleep(Duration::from_millis(20));
            }
            let last = head_sha(root);
            assert_eq!(
                std::fs::read_to_string(&mark).unwrap(),
                format!("index {first}\ngit-index {last}\nindex {last}\ngit-index {last}\n")
            );
            let content = std::fs::read_to_string(&log).unwrap();
            assert_eq!(content.matches("hook start").count(), 2, "{content}");
            assert_eq!(content.matches("hook exit=0").count(), 2, "{content}");
        }
    }

    /// The first run stamped commit A. B's pass is under way while the user
    /// moves on and returns to A, so A's old stamp describes an index that B's
    /// pass has replaced.
    #[cfg(unix)]
    #[test]
    fn returning_to_an_indexed_commit_during_a_hook_run_indexes_it_again() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(["-c", "core.hooksPath=/dev/null"])
                .args(args)
                .current_dir(root)
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?}");
        };
        let first = head_sha(root);
        std::fs::write(root.join("a.txt"), "b\n").unwrap();
        git(&["commit", "-qam", "two"]);
        git(&["checkout", "-q", &first]);
        let hook = install_hook_with_stub(
            root,
            "#!/bin/sh\n[ \"$1\" = index ] || exit 0\ncat a.txt >.codesage/indexed\n\
             while [ -e .codesage/hold ]; do sleep 0.02; done\n",
        );
        let lock = root.join(".codesage/hook-index.lock");
        let indexed = root.join(".codesage/indexed");
        let hold = root.join(".codesage/hold");
        let wait = |done: &dyn Fn() -> bool| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while !done() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the hook never got there"
                );
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        };
        let content = || std::fs::read_to_string(&indexed).unwrap_or_default();

        assert!(run_script(&hook, root).success());
        wait(&|| content() == "a\n" && !lock.exists());
        std::fs::write(&hold, "").unwrap();
        git(&["checkout", "-q", "-"]);
        assert!(run_script(&hook, root).success());
        wait(&|| content() == "b\n");
        git(&["checkout", "-q", &first]);
        assert!(run_script(&hook, root).success());
        std::fs::remove_file(&hold).unwrap();
        wait(&|| !lock.exists());
        assert_eq!(content(), "a\n");
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_sees_a_deleted_tracked_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook = install_hook_with_stub(root, "#!/bin/sh\nexit 0\n");
        let log = root.join(".codesage/hooks.log");
        let state = root.join(".codesage/hook-state");

        assert!(run_script(&hook, root).success());
        wait_for_passes(&log, 1);
        let first = wait_for_stamp(&state, "");

        // Deletions have no content; the name list must invalidate the stamp.
        std::fs::remove_file(root.join("a.txt")).unwrap();
        assert!(run_script(&hook, root).success());
        let content = wait_for_passes(&log, 2);
        assert_eq!(
            content.matches("hook skip:").count(),
            0,
            "deleting a tracked file must defeat the skip:\n{content}"
        );
        let second = wait_for_stamp(&state, &first);
        assert_ne!(first, second);

        assert!(run_script(&hook, root).success());
        let content = wait_for_log(&log, "hook skip:");
        assert_eq!(content.matches("hook start").count(), 2, "{content}");
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_passes_shellcheck() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let Ok(mut child) = Command::new("shellcheck")
            .args(["-s", "sh", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        else {
            assert!(
                std::env::var_os("CI").is_none(),
                "shellcheck must be installed in CI"
            );
            eprintln!("shellcheck not installed; skipping the hook lint");
            return;
        };
        let body = generate_post_commit_hook_body("/usr/local/bin/codesage");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(body.as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "shellcheck -s sh rejected the generated hook:\n{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn post_commit_hook_body_is_single_flight() {
        let body = generate_post_commit_hook_body("/usr/local/bin/codesage");
        assert!(
            body.contains("hook-index.lock"),
            "hook must take a single-flight lock:\n{body}"
        );
        assert!(
            body.contains("another index already running"),
            "lock loser must log the skip:\n{body}"
        );
        assert!(
            body.contains("trap hook_exit EXIT") && body.contains("rmdir \"$lockdir\""),
            "the background subshell must release the lock on exit:\n{body}"
        );
    }

    #[test]
    fn post_commit_hook_body_records_its_pid_and_logs_exit_and_reaps() {
        let body = generate_post_commit_hook_body("/usr/local/bin/codesage");
        assert!(
            body.contains("pidfile=\"$lockdir/pid\"")
                && body.contains("printf '%s' \"$pid\" >\"$pidfile\""),
            "the winner must record its pid inside the lock:\n{body}"
        );
        assert!(
            body.contains("own_dir \"$lockdir.reap\" \"$lockdir.reap/owner\" || return 1")
                && body.contains(
                    "[ \"$(head -c 32 \"$pidfile\" 2>/dev/null)\" = \"$1\" ] && mv \"$lockdir\" \"$lockdir.dead.$$\" 2>/dev/null"
                ),
            "reaping must hold the .reap mutex, re-read the pid, and rename the lock away:\n{body}"
        );
        assert!(
            body.contains("[ \"$(head -c 32 \"$pidfile\" 2>/dev/null)\" = \"$pid\" ] || return 0"),
            "the EXIT trap must release only a lock this run still owns:\n{body}"
        );
        assert!(
            body.contains("kill -0 \"$1\" 2>/dev/null || ps -p \"$1\" >/dev/null 2>&1 || return 1")
                && body.contains("args=\"$(ps -p \"$1\" -o args= 2>/dev/null)\" || return 0")
                && body.contains(
                    "*/hooks/post-commit*|*.husky/post-commit*|*.husky/_/post-commit*|*/hooks/post-merge*"
                )
                && body.contains("*.husky/post-rewrite*|*.husky/_/post-rewrite*) return 0")
                && !body.contains("*codesage*"),
            "liveness must come from kill -0, and a failing ps must never demote a live pid:\n{body}"
        );
        let stale_min = codesage_graph::hook_health::STALE_LOCK_SECS / 60;
        assert!(
            body.contains(&format!("-mmin +{stale_min} "))
                && body.contains(&format!("{stale_min} minutes")),
            "the age ceiling must come from STALE_LOCK_SECS:\n{body}"
        );
        assert!(
            body.contains("[ ! -L \"$pidfile\" ]"),
            "the pid write must refuse a symlink:\n{body}"
        );
        assert!(
            body.contains("hook start pid=$pid") && body.contains("hook exit=$rc pid=$pid"),
            "start and exit lines must carry the pid:\n{body}"
        );
        assert!(
            body.contains("reaped $2 lock${1:+ pid=$1}")
                && body.contains("claim_lock \"$lockpid\" dead")
                && body.contains("[ -z \"$lockpid\" ] && [ -n \"$(find \"$lockdir\" -mmin +")
                && body.contains("claim_lock \"\" stale")
                && body.contains("-mmin +30"),
            "dead-pid reap must coexist with the pidless-only 30-minute age reap:\n{body}"
        );
        assert!(
            body.contains("trap 'exit 130' INT") && body.contains("trap 'exit 143' TERM"),
            "signals must route through the EXIT trap so the exit line is logged:\n{body}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_reaps_a_lock_whose_pid_is_dead_regardless_of_age() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook = install_hook_with_stub(root, "#!/bin/sh\nexit 0\n");
        let log = root.join(".codesage/hooks.log");
        let lockdir = root.join(".codesage/hook-index.lock");
        std::fs::create_dir_all(&lockdir).unwrap();
        let mut child = std::process::Command::new("true").spawn().unwrap();
        let dead = child.id();
        child.wait().unwrap();
        std::fs::write(lockdir.join("pid"), format!("{dead}\n")).unwrap();

        assert!(run_script(&hook, root).success());
        let content = wait_for_log(&log, "hook exit=0");
        assert!(
            content.contains(&format!("reaped dead lock pid={dead}")),
            "dead-pid lock must be reaped at once:\n{content}"
        );
        assert!(
            !content.contains("another index already running"),
            "a dead lock must not block the run:\n{content}"
        );
        let start = content
            .lines()
            .find(|l| l.contains("hook start pid="))
            .unwrap_or_else(|| panic!("no start line:\n{content}"));
        let pid: u32 = start
            .rsplit("pid=")
            .next()
            .unwrap()
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("start line lacks a numeric pid: {start}"));
        assert_ne!(pid, dead);
        assert!(
            content.contains(&format!("hook exit=0 pid={pid}")),
            "exit line must name the same pid:\n{content}"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while lockdir.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(!lockdir.exists(), "lock must be released after the run");
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_concurrent_fires_reap_a_dead_lock_exactly_once() {
        use std::os::unix::fs::PermissionsExt;
        // The second `mkdir` behaves like the one of uutils: it also succeeds
        // when another process creates the directory after its first look.
        for uutils in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            git_repo_with_one_commit(root);
            let hook = install_hook_with_stub(root, "#!/bin/sh\nsleep 1\nexit 0\n");
            let bin = tempfile::tempdir().unwrap();
            let path = std::env::var("PATH").unwrap();
            if uutils {
                let mkdir = bin.path().join("mkdir");
                std::fs::write(
                    &mkdir,
                    format!(
                        "#!/bin/sh\n[ -e \"$1\" ] && exit 1\n\
                         case $1 in */hook-index.lock) sleep 0.3 ;; esac\n\
                         PATH='{path}'\nmkdir \"$1\" 2>/dev/null || [ -d \"$1\" ]\n"
                    ),
                )
                .unwrap();
                std::fs::set_permissions(&mkdir, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
            let log = root.join(".codesage/hooks.log");
            let lockdir = root.join(".codesage/hook-index.lock");
            std::fs::create_dir_all(&lockdir).unwrap();
            let mut child = std::process::Command::new("true").spawn().unwrap();
            let dead = child.id();
            child.wait().unwrap();
            std::fs::write(lockdir.join("pid"), dead.to_string()).unwrap();

            const FIRES: usize = 6;
            let children: Vec<_> = (0..FIRES)
                .map(|_| {
                    std::process::Command::new(&hook)
                        .current_dir(root)
                        .env("PATH", format!("{}:{path}", bin.path().display()))
                        .spawn()
                        .unwrap()
                })
                .collect();
            for mut c in children {
                assert!(c.wait().unwrap().success());
            }
            wait_for_log(&log, "hook exit=0");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while lockdir.exists() {
                assert!(std::time::Instant::now() < deadline, "the lock stayed");
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            let content = std::fs::read_to_string(&log).unwrap();
            // A fire that asked for another look may cost its winner a second run.
            let winners: std::collections::HashSet<_> = content
                .lines()
                .filter_map(|line| line.split_once("hook start pid="))
                .map(|(_, pid)| pid)
                .collect();
            assert_eq!(
                winners.len(),
                1,
                "one fire may claim the dead lock:\n{content}"
            );
            assert_eq!(content.matches("reaped dead lock").count(), 1, "{content}");
            assert_eq!(
                content.matches("another index already running").count(),
                FIRES - 1,
                "{content}"
            );
            assert_eq!(
                content.matches("hook exit=").count(),
                content.matches("hook start").count(),
                "{content}"
            );
            assert!(
                std::fs::read_dir(root.join(".codesage")).unwrap().all(|e| {
                    let name = e.unwrap().file_name();
                    let name = name.to_string_lossy();
                    !name.contains(".dead.") && !name.contains(".reap")
                }),
                "no graveyard or mutex directory left behind"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_keeps_a_live_lock_when_ps_is_unusable() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook = install_hook_with_stub(root, "#!/bin/sh\nexit 0\n");
        let log = root.join(".codesage/hooks.log");
        let lockdir = root.join(".codesage/hook-index.lock");
        std::fs::create_dir_all(&lockdir).unwrap();
        // A live process whose command line is not hook-shaped: only `ps -o
        // args=` could demote it, and here `ps` is BusyBox-shaped and fails.
        let mut sleeper = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        std::fs::write(lockdir.join("pid"), sleeper.id().to_string()).unwrap();
        let fake_bin = root.join("fakebin");
        std::fs::create_dir_all(&fake_bin).unwrap();
        std::fs::write(fake_bin.join("ps"), "#!/bin/sh\nexit 1\n").unwrap();
        std::fs::set_permissions(fake_bin.join("ps"), std::fs::Permissions::from_mode(0o755))
            .unwrap();
        let path = format!(
            "{}:{}",
            fake_bin.display(),
            std::env::var("PATH").unwrap_or_default()
        );

        let status = std::process::Command::new(&hook)
            .current_dir(root)
            .env("PATH", path)
            .status()
            .unwrap();
        assert!(status.success());
        let content = wait_for_log(&log, "another index already running");
        let _ = sleeper.kill();
        let _ = sleeper.wait();
        assert_eq!(content.matches("hook start").count(), 0, "{content}");
        assert!(!content.contains("reaped"), "{content}");
        assert!(
            lockdir.join("pid").is_file(),
            "live lock must survive a broken ps"
        );
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_keeps_a_lock_whose_pid_is_alive() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook = install_hook_with_stub(root, "#!/bin/sh\nexit 0\n");
        let log = root.join(".codesage/hooks.log");
        let lockdir = root.join(".codesage/hook-index.lock");
        std::fs::create_dir_all(&lockdir).unwrap();
        let mut holder = spawn_hook_shaped_sleeper(root);
        std::fs::write(lockdir.join("pid"), format!("{}\n", holder.id())).unwrap();

        assert!(run_script(&hook, root).success());
        let content = wait_for_log(&log, "another index already running");
        let _ = holder.kill();
        let _ = holder.wait();
        assert_eq!(content.matches("hook start").count(), 0, "{content}");
        assert!(!content.contains("reaped"), "{content}");
        assert!(
            lockdir.join("pid").is_file(),
            "live lock must be left intact"
        );
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_logs_a_nonzero_exit_line_when_a_pass_fails() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook = install_hook_with_stub(
            root,
            "#!/bin/sh\n[ \"$1\" = git-index ] && exit 3\nexit 0\n",
        );
        let log = root.join(".codesage/hooks.log");
        assert!(run_script(&hook, root).success());
        let content = wait_for_log(&log, "hook exit=3");
        assert!(content.contains("] git-index exit=3"), "{content}");
        assert!(
            !root.join(".codesage/hook-git-state").exists(),
            "a failed pass must not record its stamp"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_index_pass_does_not_stop_git_index_under_husky() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook =
            install_hook_with_stub(root, "#!/bin/sh\n[ \"$1\" = index ] && exit 3\nexit 0\n");
        let status = std::process::Command::new("sh")
            .arg("-e")
            .arg(&hook)
            .current_dir(root)
            .status()
            .unwrap();
        assert!(status.success());
        let content = wait_for_log(&root.join(".codesage/hooks.log"), "hook exit=3");
        assert!(content.contains("] index exit=3"), "{content}");
        assert!(content.contains("] git-index exit=0"), "{content}");
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_stamps_a_successful_index_and_retries_only_a_failed_git_index() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook = install_hook_with_stub(
            root,
            "#!/bin/sh\necho \"$1\" >>.codesage/passes\n\
             [ \"$1\" = git-index ] && [ -f .codesage/git-fail ] && exit 1\nexit 0\n",
        );
        let log = root.join(".codesage/hooks.log");
        let state = root.join(".codesage/hook-state");
        let git_state = root.join(".codesage/hook-git-state");
        let passes = || std::fs::read_to_string(root.join(".codesage/passes")).unwrap();
        let fire = |runs: usize| {
            assert!(run_script(&hook, root).success());
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                let content = std::fs::read_to_string(&log).unwrap_or_default();
                if content.matches("hook exit=").count() == runs
                    && !root.join(".codesage/hook-index.lock").exists()
                {
                    return content;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "hook run {runs} never finished:\n{content}"
                );
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        };
        std::fs::write(root.join(".codesage/git-fail"), "").unwrap();

        let content = fire(1);
        assert!(content.contains("] index exit=0"), "{content}");
        assert!(content.contains("] git-index exit=1"), "{content}");
        let stamp = std::fs::read_to_string(&state).expect("index success records hook-state");
        assert!(!stamp.trim().is_empty());
        assert!(
            !git_state.exists(),
            "a failed git-index must not be stamped"
        );

        // HEAD and worktree are unchanged (.codesage is outside the digest),
        // so only the failed pass may run again.
        let content = fire(2);
        assert_eq!(passes(), "index\ngit-index\ngit-index\n", "{content}");
        assert_eq!(content.matches("] index skip:").count(), 1, "{content}");
        assert!(!git_state.exists());

        std::fs::remove_file(root.join(".codesage/git-fail")).unwrap();
        fire(3);
        assert_eq!(passes(), "index\ngit-index\ngit-index\ngit-index\n");
        assert_eq!(std::fs::read_to_string(&git_state).unwrap(), stamp);

        assert!(run_script(&hook, root).success());
        let content = wait_for_log(&log, "hook skip: HEAD and worktree unchanged");
        assert_eq!(content.matches("hook start").count(), 3, "{content}");
        assert_eq!(passes(), "index\ngit-index\ngit-index\ngit-index\n");
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_skips_when_another_index_holds_the_lock() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook = install_hook_with_stub(root, "#!/bin/sh\nexit 0\n");
        let log = root.join(".codesage/hooks.log");
        std::fs::create_dir_all(root.join(".codesage/hook-index.lock")).unwrap();
        assert!(run_script(&hook, root).success());
        let content = wait_for_log(&log, "another index already running");
        assert_eq!(
            content.matches("hook start").count(),
            0,
            "a second concurrent hook must not start a pass:\n{content}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_keys_a_large_untracked_file_on_size_and_mtime_not_content() {
        use std::time::{Duration, SystemTime, UNIX_EPOCH};

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook = install_hook_with_stub(root, "#!/bin/sh\nexit 0\n");
        let log = root.join(".codesage/hooks.log");
        let state = root.join(".codesage/hook-state");

        let big = root.join("big.bin");
        let size = 8 * 1024 * 1024 + 1;
        let stamp_time = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let write_big = |byte: u8, mtime: SystemTime| {
            std::fs::write(&big, vec![byte; size]).unwrap();
            std::fs::File::open(&big)
                .unwrap()
                .set_modified(mtime)
                .unwrap();
        };
        write_big(b'a', stamp_time);
        assert!(run_script(&hook, root).success());
        wait_for_passes(&log, 1);
        let first = wait_for_stamp(&state, "");

        // Above the read budget, content changes alone do not invalidate the stamp.
        write_big(b'b', stamp_time);
        assert!(run_script(&hook, root).success());
        let content = wait_for_log(&log, "hook skip:");
        assert_eq!(
            content.matches("hook start").count(),
            1,
            "a large file's content must not be part of the digest:\n{content}"
        );

        write_big(b'b', stamp_time + Duration::from_secs(60));
        assert!(run_script(&hook, root).success());
        wait_for_passes(&log, 2);
        let second = wait_for_stamp(&state, &first);
        assert_ne!(first, second);
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_runs_the_binary_and_writes_no_stamp_when_git_fails() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook = install_hook_with_stub(
            root,
            "#!/bin/sh\necho \"stub ran: $1\" >> \"$(git rev-parse --show-toplevel)/.codesage/stub.mark\"\nexit 0\n",
        );

        // A successful checksum must not hide failure in the preceding Git command.
        let real_git = String::from_utf8(
            std::process::Command::new("sh")
                .args(["-c", "command -v git"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap();
        let shim_dir = root.join("shim");
        std::fs::create_dir_all(&shim_dir).unwrap();
        let shim = shim_dir.join("git");
        std::fs::write(
            &shim,
            format!(
                "#!/bin/sh\nsub=\"$1\"\n[ \"$1\" = -c ] && sub=\"$3\"\nif [ \"$sub\" = diff ]; then echo 'simulated git failure' >&2; exit 128; fi\nexec '{}' \"$@\"\n",
                real_git.trim()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
        let path = format!(
            "{}:{}",
            shim_dir.display(),
            std::env::var("PATH").unwrap_or_default()
        );

        let run_with_shim = || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            loop {
                match std::process::Command::new(&hook)
                    .current_dir(root)
                    .env("PATH", &path)
                    .status()
                {
                    Ok(status) => return status,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::ExecutableFileBusy
                            && std::time::Instant::now() < deadline =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(e) => panic!("hook spawn failed: {e}"),
                }
            }
        };

        let log = root.join(".codesage/hooks.log");
        let state = root.join(".codesage/hook-state");
        let lock = root.join(".codesage/hook-index.lock");
        for run in 1..=2 {
            assert!(run_with_shim().success(), "hook must still exit 0");
            let content = {
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                loop {
                    let content = std::fs::read_to_string(&log).unwrap_or_default();
                    if content.matches("] git-index exit=0").count() == run && !lock.exists() {
                        break content;
                    }
                    assert!(
                        std::time::Instant::now() < deadline,
                        "run {run}: passes never completed:\n{content}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
            };
            assert_eq!(
                content.matches("hook start").count(),
                run,
                "run {run}: the binary must run when the digest cannot be computed:\n{content}"
            );
            assert!(
                !content.contains("hook skip:"),
                "run {run}: a failed digest must never match a stamp:\n{content}"
            );
            // Successful passes cannot attest an unavailable digest.
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert!(
                !state.exists(),
                "run {run}: no stamp may be written when a digest stage failed"
            );
        }
        assert_eq!(
            std::fs::read_to_string(root.join(".codesage/stub.mark")).unwrap(),
            "stub ran: index\nstub ran: git-index\nstub ran: index\nstub ran: git-index\n"
        );
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_withholds_the_stamp_when_index_exits_lock_held() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        git_repo_with_one_commit(root);
        let hook = install_hook_with_stub(
            root,
            &format!(
                "#!/bin/sh\necho \"stub ran: $1\" >> \"$(git rev-parse --show-toplevel)/.codesage/stub.mark\"\n[ \"$1\" = index ] && exit {}\nexit 0\n",
                crate::EXIT_LOCK_HELD
            ),
        );
        let log = root.join(".codesage/hooks.log");
        let state = root.join(".codesage/hook-state");

        assert!(run_script(&hook, root).success());
        let content = wait_for_log(&log, "] git-index exit=0");
        assert!(
            content.contains(&format!("] index exit={}", crate::EXIT_LOCK_HELD)),
            "{content}"
        );
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(
            !state.exists(),
            "a lock-held index pass indexed nothing; the stamp must be withheld"
        );

        assert!(run_script(&hook, root).success());
        let content = {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                let content = std::fs::read_to_string(&log).unwrap_or_default();
                if content.matches("hook start").count() == 2 {
                    break content;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "second run must retry the passes:\n{content}"
                );
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        };
        assert!(!content.contains("hook skip:"), "{content}");
    }

    #[cfg(unix)]
    fn head_sha(root: &std::path::Path) -> String {
        let out = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(root)
            .output()
            .unwrap();
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    }

    #[test]
    fn post_commit_hook_skips_when_no_codesage_dir() {
        let body = generate_post_commit_hook_body("/x");
        assert!(
            body.contains("[ -d \"$root/.codesage\" ]"),
            "expected guard on .codesage directory presence"
        );
    }

    #[test]
    fn post_commit_hook_refuses_a_symlinked_codesage_dir() {
        let body = generate_post_commit_hook_body("/x");
        assert!(
            body.contains("[ -L \"$root/.codesage\" ] && exit 0"),
            "expected the .codesage directory-symlink guard, got:\n{body}"
        );
        let dir_guard = body.find("[ -L \"$root/.codesage\" ]").unwrap();
        let log_assign = body.find("log=\"$root/.codesage/hooks.log\"").unwrap();
        assert!(
            dir_guard < log_assign,
            "the directory guard must precede the log path assignment:\n{body}"
        );
    }

    #[test]
    fn post_commit_hook_refuses_non_regular_log_target() {
        let body = generate_post_commit_hook_body("/x");
        assert!(
            body.contains(
                "if [ -L \"$log\" ] || { [ -e \"$log\" ] && [ ! -f \"$log\" ]; }; then log=/dev/null; fi"
            ),
            "expected the symlink/non-regular log guard, got:\n{body}"
        );
        let guard_pos = body.find("[ -L \"$log\" ]").unwrap();
        let truncate_pos = body.find("wc -c").unwrap();
        assert!(
            guard_pos < truncate_pos,
            "log guard must precede the truncation check:\n{body}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_does_not_write_through_symlinked_log() {
        use std::os::unix::fs::PermissionsExt;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let status = std::process::Command::new("git")
            .arg("init")
            .current_dir(root)
            .status()
            .unwrap();
        assert!(status.success(), "git init failed");
        std::fs::create_dir_all(root.join(".codesage")).unwrap();

        let victim = root.join("victim.txt");
        std::fs::write(&victim, "").unwrap();
        std::os::unix::fs::symlink(&victim, root.join(".codesage/hooks.log")).unwrap();

        // The log is discarded here; observe execution through a separate marker.
        let stub = root.join("codesage-stub");
        std::fs::write(
            &stub,
            "#!/bin/sh\necho \"ran $1\" >> \"$(git rev-parse --show-toplevel)/stub.mark\"\nexit 0\n",
        )
        .unwrap();
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();

        let hook = root.join(".git/hooks/post-commit");
        std::fs::create_dir_all(hook.parent().unwrap()).unwrap();
        std::fs::write(
            &hook,
            generate_post_commit_hook_body(stub.to_str().unwrap()),
        )
        .unwrap();
        std::fs::set_permissions(&hook, std::fs::Permissions::from_mode(0o755)).unwrap();

        let status = run_script(&hook, root);
        assert!(status.success(), "hook must exit 0");

        let mark = root.join("stub.mark");
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let content = std::fs::read_to_string(&mark).unwrap_or_default();
            if content.contains("ran index") && content.contains("ran git-index") {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "stub marker never recorded both passes: {content:?}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }

        let victim_content = std::fs::read_to_string(&victim).unwrap();
        assert_eq!(
            victim_content, "",
            "hook must not write through a symlinked hooks.log"
        );
        assert!(
            root.join(".codesage/hooks.log").is_symlink(),
            "the planted symlink must be left untouched, not replaced"
        );
    }

    /// The index pass stands in for a checkout, during the run, of a branch that
    /// tracks these paths as symlinks.
    #[cfg(unix)]
    #[test]
    fn links_planted_during_a_hook_run_are_not_written_through() {
        for plant in [
            "for f in hook-state hook-git-state hooks.log; do\n\
             rm -f .codesage/$f; ln -s \"$PWD/victims/$f\" .codesage/$f; done\n",
            "mv .codesage victims/moved; ln -s \"$PWD/victims\" .codesage\n",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            git_repo_with_one_commit(root);
            let victims = root.join("victims");
            std::fs::create_dir(&victims).unwrap();
            for name in ["hook-state", "hook-git-state", "hooks.log"] {
                std::fs::write(victims.join(name), "mine\n").unwrap();
            }
            let hook = install_hook_with_stub(
                root,
                &format!(
                    "#!/bin/sh\n[ \"$1\" = index ] || {{ : >done.mark; exit 0; }}\n{plant}echo noise\n"
                ),
            );
            assert!(run_script(&hook, root).success());
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
            while !root.join("done.mark").exists() {
                assert!(std::time::Instant::now() < deadline, "the run never ended");
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            // The git-index stamp and the exit line follow the marker.
            std::thread::sleep(std::time::Duration::from_millis(300));
            for name in ["hook-state", "hook-git-state", "hooks.log"] {
                assert_eq!(
                    std::fs::read_to_string(victims.join(name)).unwrap(),
                    "mine\n",
                    "{name} after {plant}"
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn post_commit_hook_executes_and_logs_both_passes() {
        use std::os::unix::fs::PermissionsExt;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let status = std::process::Command::new("git")
            .arg("init")
            .current_dir(root)
            .status()
            .unwrap();
        assert!(status.success(), "git init failed");
        std::fs::create_dir_all(root.join(".codesage")).unwrap();

        let stub = root.join("codesage-stub");
        std::fs::write(
            &stub,
            "#!/bin/sh\necho \"stub ran: $1\"\n[ \"$1\" = index ] && exit 7\nexit 0\n",
        )
        .unwrap();
        std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();

        let hook = root.join(".git/hooks/post-commit");
        std::fs::create_dir_all(hook.parent().unwrap()).unwrap();
        std::fs::write(
            &hook,
            generate_post_commit_hook_body(stub.to_str().unwrap()),
        )
        .unwrap();
        std::fs::set_permissions(&hook, std::fs::Permissions::from_mode(0o755)).unwrap();

        let status = run_script(&hook, root);
        assert!(status.success(), "hook must exit 0");

        let log = root.join(".codesage/hooks.log");
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let content = std::fs::read_to_string(&log).unwrap_or_default();
            if content.contains("] git-index exit=0") {
                assert!(
                    content.contains("] index exit=7"),
                    "index failure status must be logged:\n{content}"
                );
                assert!(
                    content.contains("stub ran: index") && content.contains("stub ran: git-index"),
                    "both passes must have run:\n{content}"
                );
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "hook log never recorded git-index completion:\n{content}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn leak_check_fixture() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let dir = tempdir();
        let root = dir.path().to_path_buf();
        std::fs::create_dir_all(root.join("scripts")).unwrap();
        std::fs::write(root.join("scripts/leak-check.sh"), "#!/bin/sh\nexit 0\n").unwrap();
        let hooks_dir = root.join(".git/hooks");
        std::fs::create_dir_all(&hooks_dir).unwrap();
        (dir, root, hooks_dir)
    }

    #[test]
    fn leak_check_hook_requires_explicit_opt_in() {
        let (_dir, root, hooks_dir) = leak_check_fixture();
        let mut outcome = InstallOutcome::default();

        install_leak_check_hook(&root, &hooks_dir, false, false, &mut outcome).unwrap();

        assert!(
            !hooks_dir.join("pre-commit").exists(),
            "pre-commit hook must not be installed without --with-leak-check"
        );
        assert!(outcome.installed.is_empty());
        assert!(outcome.skipped.is_empty(), "opt-out is not a skip");
    }

    #[test]
    fn leak_check_hook_installed_with_opt_in() {
        let (_dir, root, hooks_dir) = leak_check_fixture();
        let mut outcome = InstallOutcome::default();

        install_leak_check_hook(&root, &hooks_dir, false, true, &mut outcome).unwrap();

        let hook = hooks_dir.join("pre-commit");
        let body = std::fs::read_to_string(&hook).expect("pre-commit hook written");
        assert!(
            body.contains("codesage install-hooks"),
            "hook must carry the codesage marker for idempotent reinstall:\n{body}"
        );
        assert!(
            body.contains("scripts/leak-check.sh"),
            "hook must exec the repo's leak-check script:\n{body}"
        );
        assert_eq!(outcome.installed, vec![hook.clone()]);
        assert!(outcome.skipped.is_empty());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&hook).unwrap().permissions().mode();
            assert_eq!(mode & 0o111, 0o111, "hook must be executable");
        }
    }

    #[test]
    fn leak_check_hook_never_overwrites_foreign_pre_commit() {
        let (_dir, root, hooks_dir) = leak_check_fixture();
        let foreign = "#!/bin/sh\n# user's own hook\nexit 0\n";
        std::fs::write(hooks_dir.join("pre-commit"), foreign).unwrap();
        let mut outcome = InstallOutcome::default();

        install_leak_check_hook(&root, &hooks_dir, false, true, &mut outcome).unwrap();

        let body = std::fs::read_to_string(hooks_dir.join("pre-commit")).unwrap();
        assert_eq!(body, foreign, "foreign pre-commit hook must be untouched");
        assert!(outcome.installed.is_empty());
        assert_eq!(
            outcome.skipped,
            vec!["pre-commit (foreign hook)".to_owned()]
        );
    }

    #[test]
    fn leak_check_hook_noop_without_script() {
        let dir = tempdir();
        let root = dir.path().to_path_buf();
        let hooks_dir = root.join(".git/hooks");
        std::fs::create_dir_all(&hooks_dir).unwrap();
        let mut outcome = InstallOutcome::default();

        install_leak_check_hook(&root, &hooks_dir, false, true, &mut outcome).unwrap();

        assert!(!hooks_dir.join("pre-commit").exists());
        assert!(outcome.installed.is_empty());
        assert_eq!(
            outcome.skipped,
            vec!["pre-commit (no scripts/leak-check.sh)".to_owned()]
        );
    }

    #[test]
    fn install_hooks_at_reports_foreign_hook_as_skipped() {
        let dir = tempdir();
        let root = dir.path();
        init_git_repo(root);
        let hooks_dir = root.join(".git/hooks");
        std::fs::create_dir_all(&hooks_dir).unwrap();
        let foreign = "#!/bin/sh\n# user's own hook\nexit 0\n";
        std::fs::write(hooks_dir.join("post-commit"), foreign).unwrap();

        let outcome = install_hooks_at(root, "/usr/bin/codesage", false).unwrap();

        assert_eq!(outcome.installed.len(), 3, "{outcome:?}");
        assert_eq!(
            outcome.skipped,
            vec!["post-commit (foreign hook)".to_owned()]
        );
        let body = std::fs::read_to_string(hooks_dir.join("post-commit")).unwrap();
        assert_eq!(body, foreign, "foreign post-commit hook must be untouched");
        assert!(
            std::fs::read_to_string(hooks_dir.join("post-merge"))
                .unwrap()
                .contains("codesage install-hooks")
        );
    }

    #[test]
    fn install_hooks_at_is_idempotent_on_own_hooks() {
        let dir = tempdir();
        let root = dir.path();
        init_git_repo(root);

        let first = install_hooks_at(root, "/usr/bin/codesage", false).unwrap();
        let second = install_hooks_at(root, "/usr/bin/codesage", false).unwrap();

        assert_eq!(first.installed.len(), 4);
        assert!(first.skipped.is_empty());
        assert_eq!(
            second.installed.len(),
            4,
            "own hooks are rewritten, not skipped"
        );
        assert!(second.skipped.is_empty());
    }
}
