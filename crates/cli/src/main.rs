mod brief_gate;
mod commands;
mod coverage;
mod daemon;
#[cfg(unix)]
mod daemon_embed;
mod doctor;
mod fsguard;
mod installer;
mod lockfile;
mod mcp;
mod query_reranker;
mod shared_model;
mod statewatcher;
mod util;

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use codesage_embed::config::{EmbeddingConfig, ProjectConfig};
use codesage_embed::model::Embedder;
use codesage_parser::discover::DEFAULT_EXCLUDE_PATTERNS;
use codesage_storage::Database;

use util::init_tracing;

pub(crate) const PROJECT_DIR: &str = ".codesage";
pub(crate) const DB_FILE: &str = "index.db";

fn parse_positive_usize(value: &str) -> Result<NonZeroUsize, String> {
    let parsed = value
        .parse::<usize>()
        .map_err(|e| format!("expected a positive integer ({e})"))?;
    NonZeroUsize::new(parsed).ok_or_else(|| "expected a positive integer".to_string())
}

#[derive(Parser)]
#[command(
    name = "codesage",
    version,
    about = "Code intelligence engine for AI agents: semantic search, structural graph, impact analysis"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Compare a replacement declaration against pinned Git HEAD without writing files
    #[command(
        after_help = "No index or model is required. FILE is relative to the Git worktree root; REPLACEMENT is relative to the current directory.\nExit 0 means analysis completed, including findings or unknowns; exit 1 means the check failed; exit 2 means invalid CLI usage. This is not a compilation or safety verdict."
    )]
    EditCheck {
        /// Source file at HEAD, relative to the Git worktree root
        file: String,
        /// Exact declaration name or sym: handle naming FILE
        target: String,
        /// UTF-8 file containing the complete replacement declaration; `-` or omitted reads stdin (1 MiB maximum)
        replacement: Option<PathBuf>,
        /// One-based declaration start line at HEAD, for ambiguous names
        #[arg(long, value_parser = parse_positive_usize)]
        line: Option<NonZeroUsize>,
        /// Output the full engine report as JSON; errors remain on stderr
        #[arg(long)]
        json: bool,
    },
    /// Describe an indexed file, symbol, feature, or directory
    Describe {
        target: String,
        #[arg(long, default_value = "compact", value_parser = ["compact", "standard", "full"])]
        detail: String,
        #[arg(long, value_delimiter = ',')]
        sections: Option<Vec<String>>,
        #[arg(long)]
        json: bool,
    },
    /// Initialize CodeSage for the current project
    Init {
        /// Initialize even in a directory codesage would refuse (filesystem
        /// root, home directory, credential directories)
        #[arg(long)]
        force: bool,
    },
    /// Index the project (incremental by default). Use --full to reindex everything,
    /// --no-semantic to skip embeddings, --verbose for per-phase progress via tracing.
    Index {
        /// Force a full reindex
        #[arg(long)]
        full: bool,
        /// Skip semantic indexing (embeddings)
        #[arg(long)]
        no_semantic: bool,
        /// Skip the feature-mapping stage
        #[arg(long)]
        no_features: bool,
        /// Emit structured progress logs (set RUST_LOG=codesage=info)
        #[arg(long, short)]
        verbose: bool,
        /// Embedding batch size for this index run
        #[arg(long, value_parser = parse_positive_usize)]
        batch_size: Option<NonZeroUsize>,
        /// Wait up to SECS for the project index lock instead of skipping
        /// immediately when another indexer holds it (0 = skip, the default)
        #[arg(long, value_name = "SECS", default_value_t = 0)]
        lock_wait: u64,
        /// Embed the project with MODEL, then make it `[embedding] model` in
        /// .codesage/config.toml; until then searches use the current model
        #[arg(long, value_name = "MODEL", conflicts_with = "no_semantic")]
        switch_model: Option<String>,
    },
    /// Find symbol definitions by name
    FindSymbol {
        /// Symbol name, `sym:` handle, or `path:line`
        name: String,
        /// Filter by kind (function, method, class, trait, interface, struct, enum, constant, macro)
        #[arg(long)]
        kind: Option<String>,
        /// Also return module declarations (`mod x;`), excluded by default
        #[arg(long)]
        include_modules: bool,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Find all references to a symbol
    FindReferences {
        /// Symbol name to find references for
        name: String,
        /// Filter by kind (import, include, call, macro_call, function_value, value_use, instantiation, inheritance, trait_use, type_hint)
        #[arg(long)]
        kind: Option<String>,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Show import/include dependencies for a file
    Dependencies {
        /// File path (relative to project root)
        file: String,
        /// Full detail includes original indexed import spellings
        #[arg(long, default_value = "compact", value_parser = ["compact", "standard", "full"])]
        detail: String,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Semantic code search
    Search {
        /// Natural language query
        query: String,
        /// Maximum results
        #[arg(long, default_value = "10")]
        limit: usize,
        /// Results offset for pagination
        #[arg(long, default_value = "0")]
        offset: usize,
        /// Filter by language
        #[arg(long)]
        language: Option<String>,
        /// Filter by file path glob
        #[arg(long)]
        path: Option<Vec<String>>,
        /// Stop at the relevance cliff (largest relative score drop that rounds to >=20%)
        /// instead of returning exactly --limit rows
        #[arg(long)]
        adaptive_limit: bool,
        /// Explain the score changes for each returned chunk
        #[arg(long)]
        explain: bool,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// What to know about a file before editing it (history facts + tests).
    /// Prints nothing when there is nothing worth saying.
    Brief {
        /// File path, repo-relative
        file: String,
        /// Output as JSON (always prints, even when empty)
        #[arg(long)]
        json: bool,
        /// Treat this as a served fire in the given session and suppress
        /// repeats: same payload already served, same path within the
        /// cooldown, or the session's token budget spent. A suppressed fire
        /// prints nothing, --json included.
        #[arg(long)]
        session: Option<String>,
    },
    /// Shortest call chain from one symbol to another
    Trace {
        /// Origin symbol
        from: String,
        /// Target symbol
        to: String,
        /// Maximum hops to search before giving up
        #[arg(long, default_value = "6")]
        max_depth: usize,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Map a pasted stack trace or sanitizer report onto indexed symbols, innermost-first
    FromTrace {
        /// File holding the trace; `-` or omitted reads stdin
        file: Option<PathBuf>,
        /// Maximum frames to report (innermost-first); all when omitted or 0
        #[arg(long)]
        limit: Option<usize>,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Analyze change impact for a symbol or file
    Impact {
        /// Symbol name or file path (auto-detected)
        target: String,
        /// Treat target as a file path explicitly
        #[arg(long, conflicts_with = "symbol")]
        file: bool,
        /// Treat target as a symbol explicitly
        #[arg(long, conflicts_with = "file")]
        symbol: bool,
        /// Recursion depth (how many hops to trace)
        #[arg(long, default_value = "2")]
        depth: usize,
        /// Exclude test and config files from results
        #[arg(long)]
        source_only: bool,
        /// Also list the target's import targets (the modules/symbols it imports)
        #[arg(long)]
        forward: bool,
        /// Also list the symbols defined alongside the target in its file
        #[arg(long)]
        siblings: bool,
        /// Cap the reverse-impact result list to this many entries
        #[arg(long)]
        limit: Option<usize>,
        /// Drop per-reason detail and print a rollup summary instead
        #[arg(long)]
        summary_only: bool,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Project orientation: module map, entrypoints, freshness, risk, and recovery
    Overview {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Export a context bundle for an entity target or semantic query
    Export {
        /// Shared target grammar (handle, indexed path, path:line, name, route, command), or free text
        target: String,
        /// Deprecated: force symbol lookup for unresolved text
        #[arg(long)]
        symbol: bool,
        /// Max primary results
        #[arg(long, default_value = "5")]
        limit: usize,
        /// Include caller code in the bundle
        #[arg(long)]
        callers: bool,
        /// Include callee/dependency code in the bundle
        #[arg(long)]
        callees: bool,
        /// Output format: md (default), json, or ingest (gitingest-style flat-text bundle)
        #[arg(long, value_parser = ["md", "json", "ingest"], default_value = "md")]
        format: String,
        /// Shorthand for `--format json` (cannot be combined with an explicit --format)
        #[arg(long, conflicts_with = "format")]
        json: bool,
    },
    /// Show project index status
    Status {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Run MCP server on stdio
    Mcp {
        /// Run the MCP server directly in this process instead of using the shared daemon
        #[arg(long)]
        direct: bool,
        /// Override the daemon runtime directory
        #[arg(long, hide = true)]
        runtime_dir: Option<PathBuf>,
        /// Default project root to assume when a tool call omits `project`.
        /// Set by `codesage install` for agents without a CodeSage plugin so
        /// their tool calls route to this project automatically.
        #[arg(long)]
        project: Option<PathBuf>,
    },
    /// Manage the shared MCP daemon (run in foreground, check status, stop)
    Daemon {
        /// Action: omit to run the daemon in the foreground (default), or
        /// pass `status` / `stop`.
        #[command(subcommand)]
        action: Option<DaemonAction>,

        /// Override the daemon runtime directory
        #[arg(long, hide = true, global = true)]
        runtime_dir: Option<PathBuf>,
    },
    /// Install git hooks for automatic reindexing
    InstallHooks {
        /// Also install a pre-commit hook that runs the repo's
        /// scripts/leak-check.sh. Opt-in: the script is repo-controlled
        /// code, so it never auto-wires on a fresh clone.
        #[arg(long)]
        with_leak_check: bool,
        /// Exit 1 when any requested hook was skipped because a non-codesage hook
        /// already occupies its path (default exit 0 with `skip:` lines and a summary)
        #[arg(long)]
        strict: bool,
    },
    /// Register CodeSage as an MCP server in another agent (codex, opencode)
    Install {
        /// Agent to register with: `codex`, `opencode`, or `all`
        target: String,
        /// Register globally (user-level) instead of project-local. Works outside onboarded projects; with no project resolved no `--project` default is baked in and the server resolves the project per call
        #[arg(long)]
        global: bool,
    },
    /// Remove CodeSage's MCP registration from an agent (codex, opencode)
    Uninstall {
        /// Agent to remove from: `codex`, `opencode`, or `all`
        target: String,
        /// Target the global (user-level) registration instead of project-local (works outside onboarded projects)
        #[arg(long)]
        global: bool,
    },
    /// Drop orphaned model-specific vec tables (keeps only the active model)
    Cleanup {
        /// Preview what would be dropped without making changes
        #[arg(long)]
        dry_run: bool,
    },
    /// Report what this project contains that indexing cannot see
    Coverage {
        /// Emit machine-readable JSON instead of human-readable output
        #[arg(long)]
        json: bool,
        /// Show at most this many uncovered extensions (0 = all)
        #[arg(long, default_value_t = 15)]
        top: usize,
    },
    /// Diagnose CodeSage installation: binary, CUDA, models, DB, hooks, MCP registration.
    /// With --docs, check markdown claims (paths, file:line anchors, symbols, constants)
    /// against the index and working tree instead.
    Doctor {
        /// Emit machine-readable JSON instead of human-readable output
        #[arg(long)]
        json: bool,
        /// Check markdown documents for claims that no longer hold. Defaults to
        /// AGENTS.md or CLAUDE.md, README.md, and docs/**/*.md (never CHANGELOG.md)
        #[arg(long)]
        docs: bool,
        /// With --docs: exit 1 on drift, a failed file, or no documents checked (default exit 0)
        #[arg(long, requires = "docs")]
        strict: bool,
        /// Markdown files or directories to check instead of the defaults (with --docs).
        /// Explicit paths bypass `[docs] exclude_patterns`; non-markdown files are skipped.
        #[arg(value_name = "PATH", requires = "docs")]
        paths: Vec<PathBuf>,
    },
    /// Index git history: per-file churn, fix counts, and historical co-change pairs
    GitIndex {
        /// Emit JSON stats instead of human-readable
        #[arg(long)]
        json: bool,
        /// Force a full rescan even if incremental state exists
        #[arg(long, conflicts_with = "incremental")]
        full: bool,
        /// Force incremental mode (fails open to full if no valid prior state). Default
        /// is auto: incremental if state is valid, else full.
        #[arg(long)]
        incremental: bool,
        /// Wait up to SECS for the project index lock instead of skipping
        /// immediately when another indexer holds it (0 = skip, the default)
        #[arg(long, value_name = "SECS", default_value_t = 0)]
        lock_wait: u64,
    },
    /// Top files that historically change together with the given file (V2b)
    Coupling {
        /// Repo-relative file path (e.g. src/auth/login.php)
        file: String,
        /// Max results
        #[arg(long, default_value_t = 10)]
        limit: usize,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Assess risk for changing a file: churn, fix-ratio, blast radius, coupling, test gap (V2b)
    Risk {
        /// Repo-relative file path (e.g. src/auth/login.php)
        file: String,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Find functions structurally similar to a named one (near-clone detection)
    Similar {
        /// Function/method name to find clones of
        symbol: String,
        /// Minimum Jaccard similarity in [0, 1]
        #[arg(long, default_value_t = 0.85)]
        min_jaccard: f32,
        /// Max results
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Aggregate risk across a patch (multiple files). Reads file paths from stdin (one per line)
    /// or from positional args. (V2b slice 2)
    RiskDiff {
        /// Repo-relative file paths. If empty, read newline-separated paths from stdin.
        files: Vec<String>,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Per-file risk for N files (no patch-level aggregation). Reads file paths from stdin or
    /// positional args. Use when you have a list of files and want individual scores;
    /// for patch aggregation use `risk-diff`.
    RiskBatch {
        /// Repo-relative file paths. If empty, read newline-separated paths from stdin.
        files: Vec<String>,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Tests that should run after editing the given files: sibling tests + co-change history.
    /// Reads file paths from stdin (one per line) or from positional args. (V2b slice 2)
    TestsFor {
        /// Repo-relative file paths. If empty, read newline-separated paths from stdin.
        files: Vec<String>,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Predict likely review objections for a patch (missing tests, risky files,
    /// blast radius, cycles, trust boundaries, feature-test gaps, removed
    /// definitions that callers outside the patch still reference) before committing
    Rehearse {
        /// Repo-relative file paths. If empty, read stdin (when piped) or fall
        /// back to the working-tree changes vs HEAD.
        files: Vec<String>,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// The `risk-diff`, `rehearse`, and `risk-batch` reports for one file set from a single
    /// scoring pass, for review pipelines that would otherwise run all three
    ReviewInputs {
        /// Repo-relative file paths. If empty, read newline-separated paths from stdin.
        files: Vec<String>,
        /// Emit one JSON object holding each report's text and JSON forms
        #[arg(long)]
        json: bool,
    },
    /// Trust-boundary tags derived from a file's imports/includes/calls (network, filesystem,
    /// secrets, process-exec, etc.). Composes into `assess_risk`. Empty when the file
    /// matches no boundary rule or has never been derived (run `codesage index`).
    TrustBoundaries {
        /// Repo-relative file path
        file: String,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Run the feature mapper: scan the repo for behavior-keyed slices
    /// (CLI commands, routes, libraries, test suites) across PHP, C, C++,
    /// Rust, Python, JS/TS, Go. Persists results into `.codesage/index.db`.
    Map {
        /// Emit JSON stats
        #[arg(long)]
        json: bool,
    },
    /// List features in the project, optionally filtered.
    FeaturesList {
        /// Filter by feature kind (cli-command, route, library, test-suite, etc.)
        #[arg(long)]
        kind: Option<String>,
        /// Filter by language (rust, php, c, cpp, python, javascript, typescript, go, blood)
        #[arg(long)]
        lang: Option<String>,
        /// Filter by tag substring (e.g. "framework:laravel", "library")
        #[arg(long)]
        tag: Option<String>,
        /// Keep only features whose entry/owned/context files changed since
        /// this git ref (e.g. "main", "HEAD~5"). Uses `git diff <ref>...HEAD`.
        #[arg(long)]
        since: Option<String>,
        /// Limit (0 = no limit)
        #[arg(long, default_value_t = 100)]
        limit: usize,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Show full feature record by id (including files and trust boundaries).
    FeatureShow {
        /// Feature id (e.g. feat_abc123)
        id: String,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Find features that include the given file path in any role.
    FeatureFor {
        /// Repo-relative file path
        file: String,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Curated code bundle for one feature_id: chunks of owned/entry files,
    /// tests and context as related, plus the entry symbol's definition.
    /// Same shape as `export` but anchored on the feature's curated file list.
    FeatureBundle {
        /// Feature id (e.g. feat_abc123)
        id: String,
        /// Include caller chunks for the entry symbol
        #[arg(long)]
        include_callers: bool,
        /// Include callee chunks reached from the entry symbol
        #[arg(long)]
        include_callees: bool,
        /// Max chunks per section (primary, related)
        #[arg(long, default_value_t = 5)]
        limit: usize,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Snapshot the project's structural state as a session baseline.
    /// Persists to .codesage/sessions/<session-id>.json. Pair with
    /// `session-end` using the same id to detect regressions.
    SessionStart {
        /// Session id (alphanumerics, '-', '_', '.', max 128 chars).
        #[arg(long, default_value = "default")]
        session_id: String,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Diff the current structural state against a `session-start` snapshot.
    /// Reports new cycles, removed/added files, and per-file risk regressions.
    /// Exits non-zero when the session fails the gate (new cycles, max
    /// risk regression >= 0.10, or a baseline file that could not be
    /// rescored).
    SessionEnd {
        /// Session id matching the prior `session-start`.
        #[arg(long, default_value = "default")]
        session_id: String,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Manage the live filesystem watcher for a project (auto-reindex on edit).
    ///
    /// The daemon auto-starts a watcher per project on first use; these
    /// subcommands are for explicit control and inspection.
    Watch {
        #[command(subcommand)]
        action: WatchAction,
    },
}

#[derive(Subcommand)]
enum WatchAction {
    /// Run a watcher in the foreground for a project (own embedder; logs to
    /// stderr). Useful for debugging or when not using the daemon.
    Run {
        /// Project root to watch (defaults to the current project)
        project: Option<PathBuf>,
        /// Quiet window per file in milliseconds before it is re-indexed
        /// (default 30000, env REINDEX_DEBOUNCE)
        #[arg(long)]
        reindex_debounce: Option<u64>,
    },
    /// Report whether a watcher is active for a project.
    Status {
        /// Project root (defaults to the current project)
        project: Option<PathBuf>,
        /// Emit JSON
        #[arg(long)]
        json: bool,
    },
    /// Stop the active watcher for a project and disable auto-restart.
    Stop {
        /// Project root (defaults to the current project)
        project: Option<PathBuf>,
    },
    /// Re-enable auto-start for a project previously stopped.
    Start {
        /// Project root (defaults to the current project)
        project: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum DaemonAction {
    /// Run the daemon in the foreground (default if no action is given)
    Run,
    /// Start this build's daemon unless it runs, and print its socket path
    #[command(hide = true)]
    Ensure,
    /// Print the running daemon's pid + socket, or "not running"
    Status,
    /// Print bounded request and execution diagnostics from the running daemon
    Stats {
        #[arg(long)]
        json: bool,
        /// Maximum recent request and execution records (0-256)
        #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u16).range(0..=256))]
        recent: u16,
    },
    /// Authenticate the running daemon, request shutdown, and wait for cleanup
    Stop,
}

pub(crate) fn find_project_root() -> Result<PathBuf> {
    find_project_root_opt().ok_or_else(|| {
        anyhow::anyhow!("not a codesage project (no .codesage/ found). Run 'codesage init' first.")
    })
}

pub(crate) fn find_project_root_opt() -> Option<PathBuf> {
    let mut dir = std::env::current_dir().ok()?;
    loop {
        if dir.join(PROJECT_DIR).is_dir() {
            return Some(dir);
        }
        if !dir.pop() {
            return None;
        }
    }
}

pub(crate) fn db_path(root: &Path) -> PathBuf {
    root.join(PROJECT_DIR).join(DB_FILE)
}

/// Refusals are typed `E_PROJECT_PATH` so the MCP contract names the code when
/// an evidence-only tool routes here instead of through the project pool.
pub(crate) fn evidence_root(path: &Path) -> Result<PathBuf> {
    use mcp::error::{ErrorCode, McpError};
    let project_path =
        |message: String| anyhow::Error::new(McpError::new(ErrorCode::ProjectPath, message));
    if !path.is_absolute() {
        return Err(project_path("project must be an absolute path".into()));
    }
    let canonical = path
        .canonicalize()
        .map_err(|e| project_path(format!("resolving project path: {e}")))?;
    if !canonical.is_dir() {
        return Err(project_path("project must be a directory".into()));
    }
    evidence_ancestor(&canonical, true, || discover_git(&canonical))
        .ok_or_else(|| project_path("no CodeSage project or Git repository found".into()))
}

/// The Git worktree root for `start`, resolved exactly as [`evidence_root`]
/// resolves it but without `.codesage` markers.
pub(crate) fn git_root(start: &Path) -> Option<PathBuf> {
    let canonical = start.canonicalize().ok()?;
    evidence_ancestor(&canonical, false, || discover_git(&canonical))
}

/// The nearest ancestor of `canonical` holding a `.codesage` marker (when
/// `markers` is set) or the Git worktree root. `discover` runs at most once,
/// only when a `.git` entry is nearer than any marker.
///
/// - Git's toplevel counts at its own depth when it contains the start; that
///   depth is below the `.git` holder when `core.worktree` names a
///   subdirectory.
/// - [`GitDiscovery::NotARepository`] makes every `.git` entry ignored.
/// - Any other answer, including a toplevel that does not contain the start,
///   falls back to the scan Git performs before its other checks: the nearest
///   `.git` entry that is structurally a repository (see [`is_git_entry`]).
fn evidence_ancestor(
    canonical: &Path,
    markers: bool,
    discover: impl FnOnce() -> GitDiscovery,
) -> Option<PathBuf> {
    enum Mode {
        Undiscovered,
        Toplevel(PathBuf),
        IgnoreGit,
        Structural,
    }
    let mut discover = Some(discover);
    let mut mode = Mode::Undiscovered;
    for ancestor in canonical.ancestors() {
        if markers && ancestor.join(PROJECT_DIR).is_dir() {
            return Some(ancestor.to_path_buf());
        }
        if ancestor.join(".git").exists()
            && let Some(discover) = discover.take()
        {
            mode = match discover() {
                GitDiscovery::Toplevel(found) => match found.canonicalize() {
                    // At or below this ancestor, every directory between the
                    // start and the toplevel was already checked for a marker.
                    Ok(found) if canonical.starts_with(&found) && found.starts_with(ancestor) => {
                        return Some(found);
                    }
                    Ok(found) if canonical.starts_with(&found) => Mode::Toplevel(found),
                    _ => Mode::Structural,
                },
                GitDiscovery::NotARepository => Mode::IgnoreGit,
                GitDiscovery::Failed => Mode::Structural,
            };
        }
        match &mode {
            Mode::Toplevel(top) if top == ancestor => return Some(ancestor.to_path_buf()),
            Mode::Structural if is_git_entry(&ancestor.join(".git")) => {
                return Some(ancestor.to_path_buf());
            }
            _ => {}
        }
    }
    None
}

/// A structural repository check for a `.git` entry modeled on Git's
/// `is_git_directory` and `read_gitfile`, without running Git. A directory
/// qualifies with a valid `HEAD` (see [`is_head_ref`]) and `objects` and
/// `refs` directories, both resolved through a `commondir` file when one
/// exists, as in a linked worktree's Git directory. A regular file qualifies
/// when its first line starts with `gitdir: `. Where Git tests `objects` and
/// `refs` with `access(X_OK)`, this checks that they are directories: it
/// ignores permissions, and it rejects an executable regular file that Git
/// would accept in their place.
fn is_git_entry(entry: &Path) -> bool {
    let Ok(metadata) = std::fs::metadata(entry) else {
        return false;
    };
    if metadata.is_dir() {
        let common = match std::fs::read_to_string(entry.join("commondir")) {
            Ok(target) => entry.join(target.trim_end_matches(['\n', '\r'])),
            Err(_) => entry.to_path_buf(),
        };
        return is_head_ref(&entry.join("HEAD"))
            && common.join("objects").is_dir()
            && common.join("refs").is_dir();
    }
    metadata.is_file()
        && leading_bytes(entry, 4096).is_some_and(|first| first.starts_with(b"gitdir: "))
}

/// Git's `validate_headref`: a symlink whose target starts with `refs/`, even
/// when dangling (packed refs leave no loose target), or a regular file whose
/// first 255 bytes hold `ref:`, Git's `isspace` whitespace (space, tab, LF,
/// and CR; unlike C's, it excludes vertical tab and form feed), and
/// `refs/...`, or a hexadecimal object ID.
fn is_head_ref(head: &Path) -> bool {
    let Ok(metadata) = std::fs::symlink_metadata(head) else {
        return false;
    };
    if metadata.file_type().is_symlink() {
        return std::fs::read_link(head)
            .is_ok_and(|target| target.to_string_lossy().starts_with("refs/"));
    }
    if !metadata.is_file() {
        return false;
    }
    let Some(content) = leading_bytes(head, 255) else {
        return false;
    };
    if let Some(rest) = content.strip_prefix(b"ref:") {
        let start = rest
            .iter()
            .position(|&byte| !matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
            .unwrap_or(rest.len());
        return rest[start..].starts_with(b"refs/");
    }
    content.len() >= 40 && content[..40].iter().all(u8::is_ascii_hexdigit)
}

fn leading_bytes(path: &Path, limit: u64) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take(limit)
        .read_to_end(&mut bytes)
        .ok()?;
    Some(bytes)
}

/// Git's answer to `rev-parse --show-toplevel`.
#[derive(Debug)]
pub(crate) enum GitDiscovery {
    Toplevel(PathBuf),
    /// Exit 128 with `fatal: not a git repository (or any of the parent
    /// directories)`: no `.git` entry up to the root or the discovery ceiling
    /// is one Git accepts. The filesystem-boundary form of that refusal is
    /// [`GitDiscovery::Failed`], since Git never looked past the mount point.
    NotARepository,
    /// Git could not answer (not installed, dubious ownership, run inside a
    /// Git directory, and so on). Callers fall back to the nearest `.git`
    /// entry, where a persistent failure resurfaces from the next Git read.
    Failed,
}

/// Ask Git which worktree contains `dir`, with the same environment stripping
/// as every later Git call, so discovery cannot stop short of a root those
/// calls would use. `LC_ALL=C` keeps the not-a-repository message matchable.
pub(crate) fn discover_git(dir: &Path) -> GitDiscovery {
    let mut command = codesage_graph::git_command(dir);
    let Ok(output) = command
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("LC_ALL", "C")
        .args(["rev-parse", "--show-toplevel"])
        .stdin(std::process::Stdio::null())
        .output()
    else {
        return GitDiscovery::Failed;
    };
    if !output.status.success() {
        if is_no_repository(output.status.code(), &output.stderr) {
            return GitDiscovery::NotARepository;
        }
        return GitDiscovery::Failed;
    }
    let Ok(top) = String::from_utf8(output.stdout) else {
        return GitDiscovery::Failed;
    };
    let top = top.trim_end_matches(['\n', '\r']);
    if top.is_empty() {
        return GitDiscovery::Failed;
    }
    GitDiscovery::Toplevel(PathBuf::from(top))
}

/// Whether a failed `rev-parse` is Git's whole-ancestry "no repository"
/// refusal. Configuration warnings, such as a malformed `safe.directory`, can
/// precede the fatal line, so every line is checked.
fn is_no_repository(code: Option<i32>, stderr: &[u8]) -> bool {
    code == Some(128)
        && stderr.split(|&byte| byte == b'\n').any(|line| {
            line.starts_with(b"fatal: not a git repository (or any of the parent directories)")
        })
}

pub(crate) fn open_db(root: &Path) -> Result<Database> {
    Database::open(&db_path(root)).context("failed to open index database")
}

/// No chmod or migrations; suitable for read-only evidence paths.
pub(crate) fn open_db_read_only(root: &Path) -> Result<Database> {
    Database::open_read_only(&db_path(root)).context("failed to open index database read-only")
}

pub(crate) fn open_db_for_model(root: &Path, model: &str, dim: usize) -> Result<Database> {
    Database::open_for_model(&db_path(root), model, dim).context("failed to open index database")
}

pub(crate) fn open_db_for_model_rebuild(root: &Path, model: &str, dim: usize) -> Result<Database> {
    Database::open_for_model_rebuild(&db_path(root), model, dim)
        .context("failed to open index database")
}

pub(crate) fn open_context_db_for_existing_model(root: &Path, model: &str) -> Result<Database> {
    Database::open_for_existing_model(&db_path(root), model)
        .context("failed to open index database")
}

/// Read-only handle for a model's single existing chunk table.
/// Avoids SQL write transactions, migrations, FTS repair, and `chmod`; on
/// WAL-mode databases SQLite still requires initialized WAL/SHM sidecars and
/// fails closed without mutating permissions when sidecars cannot be created.
pub(crate) fn open_db_read_only_for_existing_model(root: &Path, model: &str) -> Result<Database> {
    Database::open_read_only_for_existing_model(&db_path(root), model)
        .context("failed to open index database")
}

/// Read-only handle for an exact `(model, dim)` chunk table.
/// Avoids SQL write transactions, migrations, FTS repair, `chmod`, and
/// `semantic_models.indexed_at` updates; on WAL-mode databases SQLite still
/// requires initialized WAL/SHM sidecars and fails closed without mutating
/// permissions when sidecars cannot be created.
pub(crate) fn open_db_read_only_for_model(
    root: &Path,
    model: &str,
    dim: usize,
) -> Result<Database> {
    Database::open_read_only_for_model(&db_path(root), model, dim)
        .context("failed to open index database")
}

/// EX_TEMPFAIL distinguishes lock contention from failure so hooks retry without stamping success.
pub(crate) const EXIT_LOCK_HELD: i32 = 75;

/// EX_DATAERR identifies absent or mismatched semantic fingerprints; requires a full rebuild.
pub(crate) const EXIT_STALE_INDEX: i32 = 65;

/// Lock contention must not count as successful indexing in hook skip markers.
#[derive(Debug)]
pub(crate) struct IndexLockHeld {
    root: PathBuf,
    action: String,
}

impl std::fmt::Display for IndexLockHeld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "another codesage indexer is running on {} — {}",
            self.root.display(),
            self.action
        )
    }
}

impl std::error::Error for IndexLockHeld {}

/// Poll for up to `wait`; zero makes one attempt. Contention maps to EXIT_LOCK_HELD.
pub(crate) fn acquire_index_lock(
    root: &Path,
    action: &str,
    wait: Duration,
) -> Result<lockfile::IndexLock> {
    match lockfile::acquire_with_wait(root, wait)? {
        lockfile::LockOutcome::Acquired(lock) => Ok(lock),
        lockfile::LockOutcome::AlreadyHeld => Err(IndexLockHeld {
            root: root.to_path_buf(),
            action: action.to_string(),
        }
        .into()),
    }
}

fn exit_code_for(result: &Result<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(e) if e.downcast_ref::<IndexLockHeld>().is_some() => {
            eprintln!("{e}");
            EXIT_LOCK_HELD
        }
        Err(e)
            if e.downcast_ref::<codesage_graph::StaleSemanticTable>()
                .is_some() =>
        {
            eprintln!("error: {e:#}");
            EXIT_STALE_INDEX
        }
        Err(e) => {
            eprintln!("error: {e:#}");
            1
        }
    }
}

pub(crate) fn load_project_config(root: &Path) -> Result<ProjectConfig> {
    let config_path = root.join(PROJECT_DIR).join("config.toml");
    let content = match fsguard::read_state_to_string(&config_path) {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ProjectConfig::default());
        }
        Err(e) => {
            return Err(anyhow::Error::from(e))
                .with_context(|| format!("reading {}", config_path.display()));
        }
    };
    toml::from_str(&content).with_context(|| format!("parsing {}", config_path.display()))
}

pub(crate) fn get_exclude_patterns(config: &ProjectConfig) -> Vec<String> {
    let mut patterns: Vec<String> = DEFAULT_EXCLUDE_PATTERNS
        .iter()
        .map(|s| s.to_string())
        .collect();
    let user = get_user_exclude_patterns(config);
    if !user.is_empty() {
        patterns.extend(user);
    }
    patterns
}

pub(crate) fn get_user_exclude_patterns(config: &ProjectConfig) -> Vec<String> {
    config
        .index
        .as_ref()
        .and_then(|i| i.exclude_patterns.clone())
        .unwrap_or_default()
}

/// Keep semantic validation, query inference, and retrieval on one database snapshot.
pub(crate) fn with_query_stack<T>(
    root: &Path,
    consume: impl FnOnce(
        &Database,
        &mut dyn codesage_graph::TextEmbedder,
        Option<&mut query_reranker::QueryReranker>,
    ) -> Result<T>,
) -> Result<T> {
    with_query_stack_with(
        root,
        query_embedder,
        |db, emb_config, dim| {
            // Reuse artifact attestations to avoid rereading model files.
            commands::index::resolved_fingerprint(db, emb_config, dim)
        },
        consume,
    )
}

fn with_query_stack_with<T>(
    root: &Path,
    embedder_for: impl FnOnce(
        &Path,
        &EmbeddingConfig,
    ) -> Result<(Box<dyn codesage_graph::TextEmbedder>, usize)>,
    fingerprint_for: impl FnOnce(
        &Database,
        &EmbeddingConfig,
        usize,
    ) -> Result<codesage_graph::SemanticFingerprint>,
    consume: impl FnOnce(
        &Database,
        &mut dyn codesage_graph::TextEmbedder,
        Option<&mut query_reranker::QueryReranker>,
    ) -> Result<T>,
) -> Result<T> {
    with_query_stack_inner(
        root,
        embedder_for,
        fingerprint_for,
        query_reranker::QueryReranker::new,
        consume,
    )
}

fn with_query_stack_inner<T>(
    root: &Path,
    embedder_for: impl FnOnce(
        &Path,
        &EmbeddingConfig,
    ) -> Result<(Box<dyn codesage_graph::TextEmbedder>, usize)>,
    fingerprint_for: impl FnOnce(
        &Database,
        &EmbeddingConfig,
        usize,
    ) -> Result<codesage_graph::SemanticFingerprint>,
    reranker_for: impl FnOnce(&Path, &str, &str) -> Result<query_reranker::QueryReranker>,
    consume: impl FnOnce(
        &Database,
        &mut dyn codesage_graph::TextEmbedder,
        Option<&mut query_reranker::QueryReranker>,
    ) -> Result<T>,
) -> Result<T> {
    codesage_embed::model::ModelAuthorization::for_project(root).scope(|| {
        let config = load_project_config(root)?;
        let emb_config = config.embedding.unwrap_or_default();
        let (mut embedder, dim) = embedder_for(root, &emb_config)?;
        let db = open_db_read_only_for_model(root, &emb_config.model, dim)?;
        if db.chunk_table_name().is_empty() {
            return Err(codesage_graph::StaleSemanticTable {
                state: codesage_graph::SemanticTableState::Unrecorded,
                current: format!("model={} dim={dim}", emb_config.model),
            }
            .into());
        }
        let fingerprint = fingerprint_for(&db, &emb_config, dim)?;
        let mut reranker = emb_config
            .reranker
            .as_ref()
            .map(|model| reranker_for(root, model, &emb_config.device))
            .transpose()?;
        // Eager model initialization (embedder, daemon reranker probe, or private reranker)
        // precedes snapshot pinning; daemon-backed oversized reranker fallback stays lazy.
        let _snapshot = db.read_snapshot()?;
        // Mismatched or unattested vectors cannot produce trustworthy neighbours.
        codesage_graph::require_current_semantic_table(&db, &fingerprint)?;
        // Query and stored vectors must share the same model and provider identity.
        embedder.bind_fingerprint(&fingerprint)?;
        consume(&db, embedder.as_mut(), reranker.as_mut())
    })
}

pub(crate) fn query_embedder(
    root: &Path,
    emb_config: &EmbeddingConfig,
) -> Result<(Box<dyn codesage_graph::TextEmbedder>, usize)> {
    codesage_embed::model::ModelAuthorization::for_project(root).scope(
        || -> Result<(Box<dyn codesage_graph::TextEmbedder>, usize)> {
            #[cfg(unix)]
            if let Some(daemon) = daemon_embed::DaemonEmbedder::connect(root, emb_config) {
                let dim = daemon.dim();
                return Ok((Box::new(daemon.single_attempt()), dim));
            }
            let embedder = Embedder::new(emb_config)?;
            let dim = embedder.dim();
            Ok((Box::new(embedder), dim))
        },
    )
}

pub(crate) fn load_symbol_context_db(root: &Path) -> Result<Database> {
    let config = load_project_config(root)?;
    let emb_config = config.embedding.unwrap_or_default();
    open_db_read_only_for_existing_model(root, &emb_config.model)
}

fn print_version_info() {
    let version = env!("CARGO_PKG_VERSION");
    let arch = std::env::consts::ARCH;
    let os = std::env::consts::OS;
    let vendor = if cfg!(target_vendor = "apple") {
        "apple"
    } else if cfg!(target_vendor = "pc") {
        "pc"
    } else {
        "unknown"
    };
    let target = format!("{arch}-{vendor}-{os}");

    let features = [
        "cpu",
        #[cfg(feature = "cuda")]
        "cuda",
        #[cfg(target_vendor = "apple")]
        "coreml",
    ];

    let configured = find_project_root_opt()
        .and_then(|root| {
            let config = load_project_config(&root).ok()?;
            config.embedding.map(|e| e.device)
        })
        .unwrap_or_else(|| "none (no project config)".to_string());

    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };

    println!("codesage {version} ({profile})");
    println!("  target: {target}");
    println!("  features compiled: {}", features.join(", "));
    println!("  device configured: {configured}");
    flush_stdio();
}

fn configure_cli_sigpipe() -> Result<()> {
    #[cfg(unix)]
    {
        // SAFETY: SIG_DFL is a valid disposition, with no Rust signal handler.
        // MCP transports retain Rust's ignored SIGPIPE disposition.
        if unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) } == libc::SIG_ERR {
            return Err(std::io::Error::last_os_error()).context("failed to configure CLI SIGPIPE");
        }
    }
    Ok(())
}

fn main() {
    // SAFETY: first statement of main, before tracing or any worker starts a thread.
    unsafe { codesage_embed::cuda_gemm::apply_default() };
    init_tracing();

    // Custom version output includes project-local config; args_os tolerates non-UTF-8 paths.
    let wants_version = std::env::args_os()
        .nth(1)
        .is_some_and(|a| a == "-V" || a == "--version");
    if wants_version {
        let result = configure_cli_sigpipe().map(|()| print_version_info());
        std::process::exit(exit_code_for(&result));
    }

    // Cache runtime discovery before worker startup without loading native libraries.
    if !is_shim_invocation() && uses_embedder() {
        codesage_embed::model::init_for_main();
    }
    let cli = Cli::parse();

    let result = if matches!(
        &cli.command,
        Commands::Mcp { .. }
            | Commands::Daemon {
                action: None | Some(DaemonAction::Run),
                ..
            }
    ) {
        run(cli)
    } else {
        configure_cli_sigpipe().and_then(|()| run(cli))
    };

    flush_stdio();

    let code = exit_code_for(&result);

    // ORT C++ atexit destructors can abort with heap-corruption diagnostics after
    // normal Rust teardown. _exit bypasses them; process::exit still runs them.
    // run() has dropped its values, SQLite commits per transaction, and stdio is flushed.
    flush_stdio();
    // SAFETY: `_exit` is async-signal-safe and always succeeds. Every buffer
    // this process owns has been flushed on the two lines above and in the
    // earlier `flush_stdio()` call.
    unsafe { libc::_exit(code) }
}

pub(crate) fn flush_stdio() {
    // Explicit exits bypass buffered-output destructors.
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
}

/// Detect the stdio shim before model environment setup; false negatives only add startup cost.
fn is_shim_invocation() -> bool {
    // Non-UTF-8 project paths are valid and must not panic before clap.
    is_shim_argv(std::env::args_os().skip(1))
}

fn is_shim_argv<I>(args: I) -> bool
where
    I: IntoIterator,
    I::Item: AsRef<std::ffi::OsStr>,
{
    let mut saw_mcp = false;
    let mut saw_direct = false;
    for a in args {
        let a = a.as_ref();
        if a == "--" {
            break;
        }
        if !saw_mcp {
            // Unknown/non-UTF-8 positionals conservatively select the non-shim path.
            if a.to_str().is_some_and(|s| s.starts_with('-')) {
                continue;
            }
            if a == "mcp" {
                saw_mcp = true;
                continue;
            }
            return false;
        }
        if a == "--direct" {
            saw_direct = true;
        }
    }
    saw_mcp && !saw_direct
}

/// Commands requiring single-threaded model environment setup; bare MCP is excluded separately.
const EMBEDDER_COMMANDS: &[&str] = &["search", "index", "export", "mcp"];

/// Model-free actions; unknown actions conservatively retain model setup.
const WATCH_PURE_ACTIONS: &[&str] = &["status", "stop", "start"];
const DAEMON_PURE_ACTIONS: &[&str] = &["ensure", "status", "stop"];

fn uses_embedder() -> bool {
    argv_uses_embedder(std::env::args_os().skip(1))
}

fn argv_uses_embedder<I>(args: I) -> bool
where
    I: IntoIterator,
    I::Item: AsRef<std::ffi::OsStr>,
{
    // Skip --runtime-dir's value so it is not mistaken for the daemon action.
    let mut positionals: Vec<String> = Vec::new();
    let mut skip_value = false;
    for a in args {
        let a = a.as_ref();
        if a == "--" {
            break;
        }
        if skip_value {
            skip_value = false;
            continue;
        }
        let Some(s) = a.to_str() else {
            // Unknown command tokens cannot name a model-loading command.
            if positionals.is_empty() {
                return false;
            }
            positionals.push(String::new());
            continue;
        };
        if s.starts_with('-') {
            if s == "--runtime-dir" {
                skip_value = true;
            }
            continue;
        }
        positionals.push(s.to_string());
        if positionals.len() == 2 {
            break;
        }
    }
    let (sub, action): (&str, Option<&str>) = match positionals.as_slice() {
        [] => return false,
        [sub] => (sub.as_str(), None),
        [sub, action, ..] => (sub.as_str(), Some(action.as_str())),
    };
    uses_embedder_subcommand(sub, action)
}

fn uses_embedder_subcommand(sub: &str, action: Option<&str>) -> bool {
    match sub {
        "watch" => !matches!(action, Some(a) if WATCH_PURE_ACTIONS.contains(&a)),
        "daemon" => !matches!(action, Some(a) if DAEMON_PURE_ACTIONS.contains(&a)),
        sub => EMBEDDER_COMMANDS.contains(&sub),
    }
}

fn run(cli: Cli) -> Result<()> {
    use commands::{features, hooks, index, query, risk, runtime, session};

    match cli.command {
        Commands::EditCheck {
            file,
            target,
            replacement,
            line,
            json,
        } => commands::edit_check::run(
            &file,
            &target,
            replacement.as_deref(),
            line.map(NonZeroUsize::get),
            json,
        ),
        Commands::Init { force } => runtime::cmd_init(force),
        Commands::Index {
            full,
            no_semantic,
            no_features,
            verbose,
            batch_size,
            lock_wait,
            switch_model,
        } => index::cmd_index(
            full,
            no_semantic,
            no_features,
            verbose,
            batch_size,
            Duration::from_secs(lock_wait),
            switch_model.as_deref(),
        ),
        Commands::FindSymbol {
            name,
            kind,
            include_modules,
            json,
        } => query::cmd_find_symbol(&name, kind.as_deref(), include_modules, json),
        Commands::FindReferences { name, kind, json } => {
            query::cmd_find_references(&name, kind.as_deref(), json)
        }
        Commands::Dependencies { file, detail, json } => {
            query::cmd_dependencies(&file, &detail, json)
        }
        Commands::Search {
            query,
            limit,
            offset,
            language,
            path,
            adaptive_limit,
            explain,
            json,
        } => commands::query::cmd_search(
            codesage_protocol::SearchRequest {
                query,
                limit: Some(limit),
                offset: Some(offset),
                languages: query::parse_search_language(language.as_deref())?
                    .map(|lang| vec![lang]),
                paths: path,
                adaptive_limit,
                explain,
                name_more_files: true,
            },
            json,
        ),
        Commands::Brief {
            file,
            json,
            session,
        } => query::cmd_brief(&file, json, session.as_deref()),
        Commands::Trace {
            from,
            to,
            max_depth,
            json,
        } => query::cmd_trace(&from, &to, max_depth, json),
        Commands::FromTrace { file, limit, json } => {
            query::cmd_from_trace(file.as_deref(), limit, json)
        }
        Commands::Impact {
            target,
            file,
            symbol,
            depth,
            source_only,
            forward,
            siblings,
            limit,
            summary_only,
            json,
        } => query::cmd_impact(
            &target,
            file,
            symbol,
            depth,
            source_only,
            forward,
            siblings,
            limit,
            summary_only,
            json,
        ),
        Commands::Overview { json } => session::cmd_overview(json),
        Commands::Describe {
            target,
            detail,
            sections,
            json,
        } => commands::describe::run(&target, &detail, sections, json),
        Commands::Export {
            target,
            symbol,
            limit,
            callers,
            callees,
            format,
            json,
        } => query::cmd_export(
            &target,
            symbol,
            limit,
            callers,
            callees,
            query::export_format(&format, json),
        ),
        Commands::Status { json } => index::cmd_status(json),
        Commands::Mcp {
            direct,
            runtime_dir,
            project,
        } => runtime::cmd_mcp(direct, runtime_dir, project),
        Commands::Daemon {
            action,
            runtime_dir,
        } => match action.unwrap_or(DaemonAction::Run) {
            DaemonAction::Run => runtime::cmd_daemon(runtime_dir),
            DaemonAction::Ensure => runtime::cmd_daemon_ensure(runtime_dir),
            DaemonAction::Status => runtime::cmd_daemon_status(runtime_dir),
            DaemonAction::Stats { json, recent } => {
                runtime::cmd_daemon_stats(runtime_dir, json, usize::from(recent))
            }
            DaemonAction::Stop => runtime::cmd_daemon_stop(runtime_dir),
        },
        Commands::InstallHooks {
            with_leak_check,
            strict,
        } => hooks::cmd_install_hooks(with_leak_check, strict),
        Commands::Install { target, global } => runtime::cmd_install(&target, global),
        Commands::Uninstall { target, global } => runtime::cmd_uninstall(&target, global),
        Commands::Cleanup { dry_run } => index::cmd_cleanup(dry_run),
        Commands::Coverage { json, top } => coverage::run(json, top),
        Commands::Doctor {
            json,
            docs: true,
            strict,
            paths,
        } => doctor::docs::run(json, strict, &paths),
        Commands::Doctor { json, .. } => doctor::run(json),
        Commands::GitIndex {
            json,
            full,
            incremental,
            lock_wait,
        } => risk::cmd_git_index(json, full, incremental, Duration::from_secs(lock_wait)),
        Commands::Coupling { file, limit, json } => risk::cmd_coupling(&file, limit, json),
        Commands::Risk { file, json } => risk::cmd_risk(&file, json),
        Commands::Similar {
            symbol,
            min_jaccard,
            limit,
            json,
        } => query::cmd_similar(&symbol, min_jaccard, limit, json),
        Commands::RiskDiff { files, json } => risk::cmd_risk_diff(files, json),
        Commands::RiskBatch { files, json } => risk::cmd_risk_batch(files, json),
        Commands::TestsFor { files, json } => risk::cmd_tests_for(files, json),
        Commands::Rehearse { files, json } => risk::cmd_rehearse(files, json),
        Commands::ReviewInputs { files, json } => risk::cmd_review_inputs(files, json),
        Commands::TrustBoundaries { file, json } => features::cmd_trust_boundaries(&file, json),
        Commands::Map { json } => index::cmd_map(json),
        Commands::FeaturesList {
            kind,
            lang,
            tag,
            since,
            limit,
            json,
        } => features::cmd_features_list(
            kind.as_deref(),
            lang.as_deref(),
            tag.as_deref(),
            since.as_deref(),
            limit,
            json,
        ),
        Commands::FeatureShow { id, json } => features::cmd_feature_show(&id, json),
        Commands::FeatureFor { file, json } => features::cmd_feature_for(&file, json),
        Commands::FeatureBundle {
            id,
            include_callers,
            include_callees,
            limit,
            json,
        } => features::cmd_feature_bundle(&id, include_callers, include_callees, limit, json),
        Commands::SessionStart { session_id, json } => {
            session::cmd_session_start(&session_id, json)
        }
        Commands::SessionEnd { session_id, json } => session::cmd_session_end(&session_id, json),
        Commands::Watch { action } => match action {
            WatchAction::Run {
                project,
                reindex_debounce,
            } => runtime::cmd_watch_run(project, reindex_debounce),
            WatchAction::Status { project, json } => runtime::cmd_watch_status(project, json),
            WatchAction::Stop { project } => runtime::cmd_watch_stop(project),
            WatchAction::Start { project } => runtime::cmd_watch_start(project),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use codesage_embed::config::IndexConfig;

    #[test]
    fn search_explain_is_an_opt_in_cli_flag() {
        let cli = Cli::try_parse_from(["codesage", "search", "auth"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Search { explain: false, .. }
        ));
        let cli =
            Cli::try_parse_from(["codesage", "search", "auth", "--explain", "--json"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Search {
                explain: true,
                json: true,
                ..
            }
        ));
    }

    fn attested_root(
        fingerprint: &codesage_graph::SemanticFingerprint,
        dim: usize,
    ) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(PROJECT_DIR)).unwrap();
        let model = EmbeddingConfig::default().model;
        let db = open_db_for_model(dir.path(), &model, dim).unwrap();
        db.record_semantic_fingerprint(fingerprint.as_str())
            .unwrap();
        dir
    }

    #[test]
    fn a_daemon_backed_query_stack_is_bound_to_the_table_fingerprint_and_embeds() {
        use daemon_embed::tests::{FakeDaemon, fp_a, spawn_fake};
        let daemon = FakeDaemon::new(4, &EmbeddingConfig::default().model);
        let embedded = daemon.embedded.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        let root = attested_root(&fp_a(), 4);
        {
            with_query_stack_with(
                root.path(),
                |_root, config| {
                    let daemon =
                        daemon_embed::DaemonEmbedder::connect_to(&socket, "/p", &config.model)?;
                    let dim = daemon.dim();
                    Ok((
                        Box::new(daemon) as Box<dyn codesage_graph::TextEmbedder>,
                        dim,
                    ))
                },
                |_db, _config, _dim| Ok(fp_a()),
                |_db, embedder, reranker| {
                    assert!(reranker.is_none());
                    // Unbound daemon sessions reject nonempty requests.
                    let query = embedder.embed_one("abc")?;
                    assert_eq!(query[0], 3.0, "the daemon produced the query vector");
                    assert_eq!(embedded.load(std::sync::atomic::Ordering::SeqCst), 1);
                    Ok(())
                },
            )
            .unwrap();
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_daemon_producing_another_fingerprint_than_the_table_is_refused_before_embedding() {
        use daemon_embed::tests::{FakeDaemon, fp_a, fp_b, spawn_fake};
        let daemon = FakeDaemon {
            fingerprint: fp_b().as_str().to_string(),
            ..FakeDaemon::new(4, &EmbeddingConfig::default().model)
        };
        let embedded = daemon.embedded.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        let root = attested_root(&fp_a(), 4);
        {
            let err = with_query_stack_with(
                root.path(),
                |_root, config| {
                    let daemon =
                        daemon_embed::DaemonEmbedder::connect_to(&socket, "/p", &config.model)?;
                    let dim = daemon.dim();
                    Ok((
                        Box::new(daemon) as Box<dyn codesage_graph::TextEmbedder>,
                        dim,
                    ))
                },
                |_db, _config, _dim| Ok(fp_a()),
                |_db, _embedder, _reranker| -> Result<()> {
                    panic!("a mismatched producer must not reach retrieval")
                },
            )
            .expect_err("a daemon on another fingerprint must not serve the query");
            let err = format!("{err:#}");
            assert!(err.contains(mcp::EMBED_TEXTS_FINGERPRINT_MISMATCH), "{err}");
            assert!(
                err.contains("pooling=cls") && err.contains("pooling=mean"),
                "{err}"
            );
            assert_eq!(
                embedded.load(std::sync::atomic::Ordering::SeqCst),
                0,
                "nothing was embedded"
            );
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_stale_table_is_refused_before_the_embedder_is_bound() {
        use daemon_embed::tests::{fp_a, fp_b};
        struct Recorder(std::sync::Arc<std::sync::Mutex<Vec<String>>>);
        impl codesage_graph::TextEmbedder for Recorder {
            fn bind_fingerprint(
                &mut self,
                expected: &codesage_graph::SemanticFingerprint,
            ) -> Result<()> {
                self.0.lock().unwrap().push(expected.as_str().to_string());
                Ok(())
            }
            fn embed_batch(&mut self, _texts: &[&str]) -> Result<Vec<Vec<f32>>> {
                unreachable!("a stale table never reaches the embedder")
            }
        }
        let bound = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let root = attested_root(&fp_a(), 4);
        let result = with_query_stack_with(
            root.path(),
            |_root, _config| {
                Ok((
                    Box::new(Recorder(bound.clone())) as Box<dyn codesage_graph::TextEmbedder>,
                    4,
                ))
            },
            |_db, _config, _dim| Ok(fp_b()),
            |_db, _embedder, _reranker| -> Result<()> {
                panic!("a stale table must not reach retrieval")
            },
        );
        assert_eq!(exit_code_for(&result), EXIT_STALE_INDEX);
        let err = result.unwrap_err();
        assert!(err.to_string().contains("codesage index --full"), "{err}");
        assert!(bound.lock().unwrap().is_empty(), "no bind on a stale table");

        let root = attested_root(&fp_a(), 4);
        with_query_stack_with(
            root.path(),
            |_root, _config| {
                Ok((
                    Box::new(Recorder(bound.clone())) as Box<dyn codesage_graph::TextEmbedder>,
                    4,
                ))
            },
            |_db, _config, _dim| Ok(fp_a()),
            |_db, _embedder, _reranker| Ok(()),
        )
        .unwrap();
        assert_eq!(*bound.lock().unwrap(), vec![fp_a().as_str().to_string()]);
    }

    #[cfg(unix)]
    #[test]
    fn with_query_stack_daemon_reranker_skips_private_load_on_normal_input() {
        use daemon_embed::tests::{FakeDaemon, fp_a, spawn_fake};
        use query_reranker::daemon::tests::{
            FakeDaemon as FakeRerankerDaemon, spawn_fake as spawn_fake_reranker,
        };

        let root = attested_root(&fp_a(), 4);
        // Use a non-allowlisted reranker model name so any eager private Reranker::new fails immediately.
        std::fs::write(
            root.path().join(PROJECT_DIR).join("config.toml"),
            format!(
                "[embedding]\nmodel = {:?}\ndevice = \"cpu\"\nreranker = \"missing-private-reranker\"\n",
                EmbeddingConfig::default().model
            ),
        )
        .unwrap();

        let emb_daemon = FakeDaemon::new(4, &EmbeddingConfig::default().model);
        let (_emb_dir, emb_socket, emb_handle) = spawn_fake(emb_daemon);

        let rr_daemon = FakeRerankerDaemon::for_project_and_model(
            root.path().to_str().unwrap(),
            "missing-private-reranker",
        );
        let rr_batches = rr_daemon.batches.clone();
        let (_rr_dir, rr_socket, rr_handle) = spawn_fake_reranker(rr_daemon);

        {
            with_query_stack_inner(
                root.path(),
                |_root, config| {
                    let daemon =
                        daemon_embed::DaemonEmbedder::connect_to(&emb_socket, "/p", &config.model)?;
                    let dim = daemon.dim();
                    Ok((
                        Box::new(daemon) as Box<dyn codesage_graph::TextEmbedder>,
                        dim,
                    ))
                },
                |_db, _config, _dim| Ok(fp_a()),
                |r, model, device| {
                    query_reranker::QueryReranker::connect_daemon_for_test(
                        &rr_socket, r, model, device,
                    )
                },
                |_db, _embedder, reranker| {
                    let reranker = reranker.expect("configured reranker");
                    assert!(
                        !reranker.has_private_fallback(),
                        "with_query_stack must not eagerly load a private reranker when daemon-backed"
                    );
                    let scores = reranker.score_pairs("q", &["abc"])?;
                    assert_eq!(scores, vec![3.0]);
                    assert!(
                        !reranker.has_private_fallback(),
                        "normal-sized inputs must stay on the daemon without loading a private reranker"
                    );
                    Ok(())
                },
            )
            .unwrap();
        }
        assert_eq!(*rr_batches.lock().unwrap(), vec![vec!["abc".to_string()]]);
        emb_handle.join().unwrap();
        rr_handle.join().unwrap();
    }

    #[test]
    fn with_query_stack_reads_without_write_lock_or_mutating_indexed_at() {
        use daemon_embed::tests::fp_a;

        struct ConstEmbedder;
        impl codesage_graph::TextEmbedder for ConstEmbedder {
            fn bind_fingerprint(
                &mut self,
                _expected: &codesage_graph::SemanticFingerprint,
            ) -> Result<()> {
                Ok(())
            }
            fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
                Ok(texts.iter().map(|_| vec![0.25; 4]).collect())
            }
        }

        let root = attested_root(&fp_a(), 4);
        let model = EmbeddingConfig::default().model;
        let writer = open_db_for_model(root.path(), &model, 4).unwrap();
        writer
            .insert_chunks(
                "locked.rs",
                "rust",
                &[("fn locked_target() {}", 1, 1, &[0.25; 4])],
            )
            .unwrap();
        // Pin `indexed_at` to a sentinel timestamp so any write-side upsert is immediately visible.
        writer
            .execute_raw_for_tests("UPDATE semantic_models SET indexed_at = 1;")
            .unwrap();
        // Hold a SQLite write lock across the entire CLI query stack call.
        writer.execute_raw_for_tests("BEGIN IMMEDIATE;").unwrap();

        let started = std::time::Instant::now();
        let page = with_query_stack_with(
            root.path(),
            |_root, _config| {
                Ok((
                    Box::new(ConstEmbedder) as Box<dyn codesage_graph::TextEmbedder>,
                    4,
                ))
            },
            |_db, _config, _dim| Ok(fp_a()),
            |db, embedder, _reranker| {
                let query = embedder.embed_one("locked_target")?;
                let req = codesage_protocol::SearchRequest {
                    query: "locked_target".into(),
                    limit: Some(5),
                    offset: None,
                    languages: None,
                    paths: None,
                    explain: false,
                    adaptive_limit: false,
                    name_more_files: false,
                };
                codesage_graph::search_page(db, &query, None, &req)
            },
        )
        .expect("CLI query stack must succeed without waiting on a SQLite write lock");
        let elapsed = started.elapsed();

        writer.execute_raw_for_tests("ROLLBACK;").unwrap();
        assert_eq!(page.results.len(), 1);
        assert!(page.results[0].content.contains("locked_target"));
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "read-only query stack should not block on busy_timeout: {elapsed:?}"
        );
        // Verify semantic_models.indexed_at stayed untouched at the sentinel value.
        writer
            .execute_raw_for_tests(
                "CREATE TEMP TABLE indexed_at_check(val INTEGER NOT NULL CHECK(val = 1));
                 INSERT INTO indexed_at_check SELECT indexed_at FROM semantic_models;",
            )
            .expect("CLI query stack must not mutate semantic_models.indexed_at");
    }

    #[test]
    fn with_query_stack_selects_exact_dimension_and_handles_pre_0016_schema() {
        use daemon_embed::tests::fp_a;

        struct ConstEmbedder;
        impl codesage_graph::TextEmbedder for ConstEmbedder {
            fn bind_fingerprint(
                &mut self,
                _expected: &codesage_graph::SemanticFingerprint,
            ) -> Result<()> {
                Ok(())
            }
            fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
                Ok(texts.iter().map(|_| vec![0.25; 4]).collect())
            }
        }

        let root = attested_root(&fp_a(), 4);
        let model = EmbeddingConfig::default().model;
        // Retain a second chunk table for the same model with a different dimension.
        {
            let old = open_db_for_model(root.path(), &model, 2).unwrap();
            old.insert_chunks("old.rs", "rust", &[("fn old() {}", 1, 1, &[0.5, 0.5])])
                .unwrap();
        }
        // Populate dim=4 and downgrade semantic_models to a pre-0016 shape (no artifact columns).
        {
            let cur = open_db_for_model(root.path(), &model, 4).unwrap();
            let table4 = cur.chunk_table_name().to_string();
            let table2 = codesage_storage::schema::model_table_name(&model, 2);
            cur.insert_chunks("cur.rs", "rust", &[("fn cur() {}", 1, 1, &[0.25; 4])])
                .unwrap();
            cur.execute_raw_for_tests(&format!(
                "DROP TABLE semantic_models;
                 CREATE TABLE semantic_models (
                     chunk_table TEXT PRIMARY KEY,
                     model TEXT NOT NULL,
                     dim INTEGER NOT NULL,
                     indexed_at INTEGER NOT NULL,
                     fingerprint TEXT
                 );
                 INSERT INTO semantic_models VALUES ('{table2}', '{model}', 2, 1, 'old-fp');
                 INSERT INTO semantic_models VALUES ('{table4}', '{model}', 4, 2, '{}');",
                fp_a().as_str()
            ))
            .unwrap();
        }

        let found = with_query_stack_with(
            root.path(),
            |_root, _config| {
                Ok((
                    Box::new(ConstEmbedder) as Box<dyn codesage_graph::TextEmbedder>,
                    4,
                ))
            },
            |db, _config, _dim| {
                let att = db.semantic_attestation()?.expect("pre-0016 attestation");
                assert_eq!(att.fingerprint, fp_a().as_str());
                assert!(att.artifact_digest.is_none());
                assert!(att.artifact_stat_key.is_none());
                Ok(fp_a())
            },
            |db, embedder, _reranker| {
                let query = embedder.embed_one("cur")?;
                let req = codesage_protocol::SearchRequest {
                    query: "cur".into(),
                    limit: Some(5),
                    offset: None,
                    languages: None,
                    paths: None,
                    explain: false,
                    adaptive_limit: false,
                    name_more_files: false,
                };
                codesage_graph::search_page(db, &query, None, &req)
            },
        )
        .expect("exact (model, dim) selection must succeed across retained dim tables and pre-0016 schema");
        assert_eq!(found.results.len(), 1);
        assert!(found.results[0].content.contains("fn cur()"));
    }

    #[cfg(unix)]
    #[test]
    fn with_query_stack_handles_initialized_wal_and_fails_closed_without_sidecars() {
        use daemon_embed::tests::fp_a;
        use std::os::unix::fs::PermissionsExt;

        struct ConstEmbedder;
        impl codesage_graph::TextEmbedder for ConstEmbedder {
            fn bind_fingerprint(
                &mut self,
                _expected: &codesage_graph::SemanticFingerprint,
            ) -> Result<()> {
                Ok(())
            }
            fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
                Ok(texts.iter().map(|_| vec![0.25; 4]).collect())
            }
        }
        struct RestorePerms {
            dir: PathBuf,
            db: PathBuf,
            shm_blocker: PathBuf,
        }
        impl Drop for RestorePerms {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.dir, std::fs::Permissions::from_mode(0o700));
                let _ = std::fs::set_permissions(&self.db, std::fs::Permissions::from_mode(0o600));
                let _ = std::fs::remove_file(&self.shm_blocker);
            }
        }

        let root = attested_root(&fp_a(), 4);
        let model = EmbeddingConfig::default().model;
        let cs_dir = root.path().join(PROJECT_DIR);
        let db_file = cs_dir.join(DB_FILE);
        let shm_blocker = cs_dir.join(format!("{DB_FILE}-shm"));
        let keeper = open_db_for_model(root.path(), &model, 4).unwrap();
        keeper
            .insert_chunks("wal.rs", "rust", &[("fn wal_ok() {}", 1, 1, &[0.25; 4])])
            .unwrap();
        let _restore = RestorePerms {
            dir: cs_dir.clone(),
            db: db_file.clone(),
            shm_blocker: shm_blocker.clone(),
        };
        std::fs::set_permissions(&db_file, std::fs::Permissions::from_mode(0o444)).unwrap();
        std::fs::set_permissions(&cs_dir, std::fs::Permissions::from_mode(0o555)).unwrap();

        // Case 1: initialized WAL sidecars (kept alive by `keeper`) allow read-only search without chmod.
        let count = with_query_stack_with(
            root.path(),
            |_root, _config| {
                Ok((
                    Box::new(ConstEmbedder) as Box<dyn codesage_graph::TextEmbedder>,
                    4,
                ))
            },
            |_db, _config, _dim| Ok(fp_a()),
            |db, _embedder, _reranker| Ok(db.chunks_for_file("wal.rs")?.len()),
        )
        .expect("initialized WAL must serve read-only queries on 0555/0444 index");
        assert_eq!(count, 1);
        assert_eq!(
            std::fs::metadata(&cs_dir).unwrap().permissions().mode() & 0o777,
            0o555
        );
        assert_eq!(
            std::fs::metadata(&db_file).unwrap().permissions().mode() & 0o777,
            0o444
        );

        // Case 2: once WAL sidecars are unavailable (blocked deterministically by a dangling
        // symlink at `index.db-shm` so `O_NOFOLLOW` fails even under root privileges), open
        // fails closed with a SQLite error without widening permissions.
        std::fs::set_permissions(&cs_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&db_file, std::fs::Permissions::from_mode(0o600)).unwrap();
        drop(keeper);
        std::os::unix::fs::symlink(cs_dir.join("missing-shm-target"), &shm_blocker).unwrap();
        std::fs::set_permissions(&db_file, std::fs::Permissions::from_mode(0o444)).unwrap();
        std::fs::set_permissions(&cs_dir, std::fs::Permissions::from_mode(0o555)).unwrap();

        let err = with_query_stack_with(
            root.path(),
            |_root, _config| {
                Ok((
                    Box::new(ConstEmbedder) as Box<dyn codesage_graph::TextEmbedder>,
                    4,
                ))
            },
            |_db, _config, _dim| Ok(fp_a()),
            |_db, _embedder, _reranker| Ok(()),
        )
        .expect_err("unavailable WAL sidecars must fail closed");
        let rendered = format!("{err:#}");
        assert!(
            rendered.contains("failed to open index database"),
            "unexpected error: {rendered}"
        );
        assert!(
            err.chain().any(|cause| cause.is::<rusqlite::Error>()),
            "unavailable WAL sidecar must fail with a SQLite error: {rendered}"
        );
        assert_eq!(
            std::fs::metadata(&cs_dir).unwrap().permissions().mode() & 0o777,
            0o555
        );
        assert_eq!(
            std::fs::metadata(&db_file).unwrap().permissions().mode() & 0o777,
            0o444
        );
    }

    #[test]
    fn with_query_stack_unindexed_model_returns_stale_index_before_fingerprint_or_reranker() {
        struct ConstEmbedder;
        impl codesage_graph::TextEmbedder for ConstEmbedder {
            fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
                Ok(texts.iter().map(|_| vec![0.25; 4]).collect())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let cs_dir = dir.path().join(PROJECT_DIR);
        std::fs::create_dir_all(&cs_dir).unwrap();
        std::fs::write(
            cs_dir.join("config.toml"),
            format!(
                "[embedding]\nmodel = {:?}\ndevice = \"cpu\"\nreranker = \"missing-reranker\"\n",
                EmbeddingConfig::default().model
            ),
        )
        .unwrap();
        // Structural-only DB: no chunk table for the configured (model, dim).
        drop(open_db(dir.path()).unwrap());

        let result = with_query_stack_inner(
            dir.path(),
            |_root, _config| {
                Ok((
                    Box::new(ConstEmbedder) as Box<dyn codesage_graph::TextEmbedder>,
                    4,
                ))
            },
            |_db, _config, _dim| anyhow::bail!("fingerprint must not run for an unindexed model"),
            |_root, _model, _device| panic!("reranker must not initialize for an unindexed model"),
            |_db, _embedder, _reranker| -> Result<()> {
                panic!("unindexed model must not reach retrieval")
            },
        );
        assert_eq!(exit_code_for(&result), EXIT_STALE_INDEX);
        let err = result.unwrap_err();
        assert!(
            err.downcast_ref::<codesage_graph::StaleSemanticTable>()
                .is_some(),
            "expected StaleSemanticTable: {err:#}"
        );
        assert!(
            err.to_string().contains("codesage index --full"),
            "missing rebuild guidance: {err:#}"
        );
    }

    struct ReindexDuringQueryEmbedding {
        writer: Option<Database>,
        producing: codesage_graph::SemanticFingerprint,
        replacement: codesage_graph::SemanticFingerprint,
        bound: bool,
    }

    impl codesage_graph::TextEmbedder for ReindexDuringQueryEmbedding {
        fn bind_fingerprint(
            &mut self,
            expected: &codesage_graph::SemanticFingerprint,
        ) -> Result<()> {
            assert_eq!(expected.as_str(), self.producing.as_str());
            self.bound = true;
            Ok(())
        }

        fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            assert!(self.bound, "the producer must be bound before inference");
            let writer = self.writer.take().expect("one query per request");
            // Deterministically commit B after the final compatibility check, at inference.
            writer.execute_batch(|db| {
                db.clear_semantic_fingerprint()?;
                db.delete_chunks_for_file("generation.rs")?;
                db.insert_chunks(
                    "generation.rs",
                    "rust",
                    &[("generation-B", 1, 1, &[0.25; 4])],
                )?;
                db.record_semantic_fingerprint(self.replacement.as_str())
            })?;
            assert_eq!(
                writer.semantic_fingerprint()?.as_deref(),
                Some(self.replacement.as_str()),
                "B must be committed before retrieval"
            );
            Ok(texts.iter().map(|_| vec![0.25; 4]).collect())
        }
    }

    fn query_snapshot_schedule(
        retrieve: impl FnOnce(&Database, &[f32]) -> Result<Vec<codesage_protocol::SearchResult>>,
    ) {
        use codesage_embed::config::PoolingStrategy;
        use codesage_graph::{SemanticFingerprint, StaleSemanticTable};

        let fingerprint = |pooling| {
            SemanticFingerprint::with_artifact_digest(
                &EmbeddingConfig {
                    pooling: Some(pooling),
                    ..EmbeddingConfig::default()
                },
                4,
                "same-artifact",
            )
        };
        let a = fingerprint(PoolingStrategy::Mean);
        let b = fingerprint(PoolingStrategy::Cls);
        assert_ne!(a.as_str(), b.as_str());
        let root = attested_root(&a, 4);
        let writer = open_db_for_model(root.path(), &EmbeddingConfig::default().model, 4).unwrap();
        writer
            .execute_raw_for_tests(
                "CREATE TEMP TABLE wal_control(mode TEXT NOT NULL CHECK(mode = 'wal'));
                 INSERT INTO wal_control SELECT journal_mode FROM pragma_journal_mode;",
            )
            .unwrap();
        writer
            .insert_chunks(
                "generation.rs",
                "rust",
                &[("generation-A", 1, 1, &[0.25; 4])],
            )
            .unwrap();
        let rows = with_query_stack_with(
            root.path(),
            |_root, _config| {
                Ok((
                    Box::new(ReindexDuringQueryEmbedding {
                        writer: Some(writer),
                        producing: a.clone(),
                        replacement: b.clone(),
                        bound: false,
                    }) as Box<dyn codesage_graph::TextEmbedder>,
                    4,
                ))
            },
            |_db, _config, _dim| Ok(a.clone()),
            |db, embedder, _reranker| {
                let query = embedder.embed_one("generation")?;
                let rows = retrieve(db, &query)?;
                assert_eq!(db.semantic_fingerprint()?.as_deref(), Some(a.as_str()));
                Ok(rows)
            },
        )
        .unwrap();
        assert_eq!(rows.len(), 1, "the request must return the seeded chunk");
        assert!(
            rows[0].content.contains("generation-A") && !rows[0].content.contains("generation-B"),
            "the production request must return generation A, not committed B: {:?}",
            rows[0].content
        );

        let outside = open_db_for_model(root.path(), &EmbeddingConfig::default().model, 4).unwrap();
        assert_eq!(
            outside.semantic_fingerprint().unwrap().as_deref(),
            Some(b.as_str())
        );
        let err = codesage_graph::require_current_semantic_table(&outside, &a).unwrap_err();
        assert!(err.downcast_ref::<StaleSemanticTable>().is_some());
        let fresh = with_query_stack_with(
            root.path(),
            |_root, _config| {
                Ok((
                    Box::new(ReindexDuringQueryEmbedding {
                        writer: None,
                        producing: a.clone(),
                        replacement: b.clone(),
                        bound: false,
                    }) as Box<dyn codesage_graph::TextEmbedder>,
                    4,
                ))
            },
            |_db, _config, _dim| Ok(a.clone()),
            |_db, _embedder, _reranker| -> Result<()> {
                panic!("a fresh A request must refuse generation B before retrieval")
            },
        );
        assert_eq!(exit_code_for(&fresh), EXIT_STALE_INDEX);
        assert!(
            fresh
                .unwrap_err()
                .downcast_ref::<StaleSemanticTable>()
                .is_some()
        );
    }

    #[test]
    fn cli_search_snapshot_keeps_generation_a_after_reindex_during_embedding() {
        query_snapshot_schedule(|db, query| {
            let request = codesage_protocol::SearchRequest {
                query: "generation".into(),
                limit: Some(5),
                offset: Some(0),
                languages: None,
                paths: None,
                adaptive_limit: false,
                explain: false,
                name_more_files: false,
            };
            Ok(codesage_graph::search_page(db, query, None, &request)?.results)
        });
    }

    #[test]
    fn cli_export_snapshot_keeps_generation_a_after_reindex_during_embedding() {
        query_snapshot_schedule(|db, query| {
            let request = codesage_protocol::ExportRequest::from_target(
                "generation".into(),
                false,
                5,
                true,
                true,
            );
            Ok(codesage_graph::export_context(db, query, None, &request)?.primary)
        });
    }

    #[test]
    fn held_index_lock_is_a_distinct_nonzero_exit_not_a_success() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".codesage")).unwrap();
        let held = match lockfile::try_acquire(dir.path()).unwrap() {
            lockfile::LockOutcome::Acquired(lock) => lock,
            lockfile::LockOutcome::AlreadyHeld => panic!("fresh tmpdir must lock"),
        };

        let result = acquire_index_lock(dir.path(), "skipping", Duration::ZERO).map(|_| ());

        let err = result
            .as_ref()
            .expect_err("a held lock must not read as acquired");
        assert!(
            err.downcast_ref::<IndexLockHeld>().is_some(),
            "unexpected error: {err:#}"
        );
        assert!(
            err.to_string()
                .contains("another codesage indexer is running"),
            "{err}"
        );
        assert_eq!(exit_code_for(&result), EXIT_LOCK_HELD);
        assert_ne!(EXIT_LOCK_HELD, 0);
        assert_ne!(
            EXIT_LOCK_HELD, 1,
            "must be distinguishable from a generic failure"
        );
        drop(held);

        // A concurrent test's fork can hold a duplicate of the lock fd until its
        // exec closes it, so the released lock may read as held for a moment.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let acquired = loop {
            let attempt = acquire_index_lock(dir.path(), "skipping", Duration::ZERO).map(|_| ());
            if exit_code_for(&attempt) == 0 || std::time::Instant::now() >= deadline {
                break attempt;
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(exit_code_for(&acquired), 0);
        assert_eq!(
            exit_code_for(&Err(anyhow::anyhow!("boom"))),
            1,
            "other errors keep the generic code"
        );
    }

    #[test]
    fn a_stale_semantic_table_exits_65_naming_the_full_rebuild() {
        let stale: Result<()> = Err(codesage_graph::StaleSemanticTable {
            state: codesage_graph::SemanticTableState::Unrecorded,
            current: "v2;model=m".to_string(),
        }
        .into());
        assert_eq!(exit_code_for(&stale), EXIT_STALE_INDEX);
        assert!(
            stale
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("codesage index --full")
        );
        let wrapped: Result<()> = Err(codesage_graph::StaleSemanticTable {
            state: codesage_graph::SemanticTableState::Mismatch {
                stored: "v2;old".to_string(),
            },
            current: "v2;new".to_string(),
        })
        .context("loading query stack");
        assert_eq!(exit_code_for(&wrapped), EXIT_STALE_INDEX);
        assert_ne!(EXIT_STALE_INDEX, EXIT_LOCK_HELD);
        assert_ne!(EXIT_STALE_INDEX, 1);
    }

    #[test]
    fn exclude_patterns_no_user_config_returns_defaults() {
        let cfg = ProjectConfig::default();
        let patterns = get_exclude_patterns(&cfg);
        assert_eq!(patterns.len(), DEFAULT_EXCLUDE_PATTERNS.len());
        assert!(patterns.iter().any(|p| p == "**/node_modules/**"));
    }

    #[test]
    fn exclude_patterns_user_config_extends_defaults() {
        let cfg = ProjectConfig {
            project: None,
            embedding: None,
            docs: None,
            index: Some(IndexConfig {
                exclude_patterns: Some(vec!["**/my-custom/**".to_string()]),
                watch: None,
            }),
        };
        let patterns = get_exclude_patterns(&cfg);
        assert_eq!(patterns.len(), DEFAULT_EXCLUDE_PATTERNS.len() + 1);
        assert!(
            patterns.iter().any(|p| p == "**/node_modules/**"),
            "defaults preserved"
        );
        assert!(
            patterns.iter().any(|p| p == "**/my-custom/**"),
            "user pattern added"
        );
    }

    #[test]
    fn exclude_patterns_empty_user_list_still_returns_defaults() {
        let cfg = ProjectConfig {
            project: None,
            embedding: None,
            docs: None,
            index: Some(IndexConfig {
                exclude_patterns: Some(vec![]),
                watch: None,
            }),
        };
        let patterns = get_exclude_patterns(&cfg);
        assert_eq!(patterns.len(), DEFAULT_EXCLUDE_PATTERNS.len());
    }

    #[test]
    fn user_exclude_patterns_returns_only_configured_patterns() {
        let cfg = ProjectConfig {
            project: None,
            embedding: None,
            docs: None,
            index: Some(IndexConfig {
                exclude_patterns: Some(vec!["skip/**".to_string()]),
                watch: None,
            }),
        };

        assert_eq!(get_user_exclude_patterns(&cfg), vec!["skip/**"]);
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn query_embedder_errors_when_gpu_requested_without_cuda() {
        // Pass allowlist validation to reach the CUDA guard, which runs before downloads.
        let cfg = EmbeddingConfig {
            model: "sentence-transformers/all-MiniLM-L6-v2".to_string(),
            device: "gpu".to_string(),
            ..EmbeddingConfig::default()
        };
        let dir = tempfile::tempdir().unwrap();

        let err = match query_embedder(dir.path(), &cfg) {
            Ok(_) => panic!("expected gpu setup to fail without cuda feature"),
            Err(err) => err,
        };

        assert!(
            err.to_string().contains("without cuda feature"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn symbol_context_db_does_not_load_embedding_model() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let codesage_dir = root.join(PROJECT_DIR);
        std::fs::create_dir_all(&codesage_dir).unwrap();
        let model = "codesage-test/does-not-exist";
        std::fs::write(
            codesage_dir.join("config.toml"),
            format!("[embedding]\nmodel = \"{model}\"\ndevice = \"gpu\"\n"),
        )
        .unwrap();
        let db_path = codesage_dir.join(DB_FILE);
        Database::open_for_model(&db_path, model, codesage_storage::db::DEFAULT_EMBEDDING_DIM)
            .unwrap();

        let db = load_symbol_context_db(root).unwrap();

        assert_eq!(
            db.chunk_table_name(),
            "chunks_codesage_test_does_not_exist_384"
        );
    }

    #[test]
    fn load_project_config_rejects_zero_embedding_batch_size() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let codesage_dir = root.join(PROJECT_DIR);
        std::fs::create_dir_all(&codesage_dir).unwrap();
        std::fs::write(
            codesage_dir.join("config.toml"),
            "[embedding]\nmodel = \"codesage-test/model\"\ndevice = \"cpu\"\nbatch_size = 0\n",
        )
        .unwrap();

        let err = load_project_config(root).unwrap_err();
        let rendered = format!("{err:#}");

        assert!(
            rendered.contains("nonzero usize"),
            "unexpected error: {rendered}"
        );
    }

    fn argv(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn shim_detector_recognizes_bare_mcp() {
        assert!(is_shim_argv(argv(&["mcp"])));
    }

    #[test]
    fn shim_detector_recognizes_mcp_with_runtime_dir_override() {
        assert!(is_shim_argv(argv(&["mcp", "--runtime-dir", "/tmp/foo"])));
    }

    #[test]
    fn shim_detector_rejects_mcp_direct() {
        assert!(!is_shim_argv(argv(&["mcp", "--direct"])));
        assert!(!is_shim_argv(argv(&[
            "mcp",
            "--direct",
            "--runtime-dir",
            "/tmp/foo"
        ])));
    }

    #[test]
    fn shim_detector_rejects_other_subcommands() {
        for cmd in [
            "daemon",
            "index",
            "search",
            "find-symbol",
            "doctor",
            "git-index",
            "init",
        ] {
            assert!(!is_shim_argv(argv(&[cmd])), "expected non-shim for {cmd}");
        }
    }

    #[test]
    fn shim_detector_rejects_empty_argv() {
        assert!(!is_shim_argv(argv(&[])));
    }

    #[cfg(unix)]
    #[test]
    fn shim_detector_handles_non_utf8_argv() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let bad = OsString::from_vec(vec![b'/', 0xff, 0xfe, b'p']);
        let args: Vec<OsString> = vec![
            OsString::from("mcp"),
            OsString::from("--project"),
            bad.clone(),
        ];
        assert!(is_shim_argv(args));
        assert!(!is_shim_argv(vec![bad]));
    }

    #[test]
    fn embedder_gate_preloads_for_embedding_commands() {
        for cmd in ["search", "index", "export", "watch", "daemon", "mcp"] {
            assert!(
                argv_uses_embedder(argv(&[cmd])),
                "expected preload for {cmd}"
            );
        }
    }

    #[test]
    fn embedder_gate_is_subcommand_aware_for_watch_and_daemon() {
        for args in [
            vec!["watch", "status"],
            vec!["watch", "stop"],
            vec!["watch", "start"],
            vec!["daemon", "ensure"],
            vec!["daemon", "status"],
            vec!["daemon", "stop"],
            vec!["daemon", "--runtime-dir", "/tmp/x", "status"],
            vec!["daemon", "--runtime-dir", "/tmp/x", "stop"],
        ] {
            assert!(
                !argv_uses_embedder(argv(&args)),
                "expected skip for {args:?}"
            );
        }
        for args in [
            vec!["watch"],
            vec!["watch", "run"],
            vec!["watch", "run", "/tmp/proj"],
            vec!["daemon"],
            vec!["daemon", "run"],
            vec!["daemon", "--runtime-dir", "/tmp/x", "run"],
            vec!["watch", "bogus-action"],
        ] {
            assert!(
                argv_uses_embedder(argv(&args)),
                "expected preload for {args:?}"
            );
        }
    }

    #[test]
    fn embedder_gate_skips_structural_commands() {
        for cmd in [
            "status",
            "risk",
            "risk-diff",
            "risk-batch",
            "tests-for",
            "coupling",
            "find-symbol",
            "find-references",
            "dependencies",
            "edit-check",
            "describe",
            "impact",
            "from-trace",
            "trust-boundaries",
            "map",
            "features-list",
            "feature-show",
            "feature-for",
            "feature-bundle",
            "overview",
            "doctor",
            "init",
        ] {
            assert!(!argv_uses_embedder(argv(&[cmd])), "expected skip for {cmd}");
        }
    }

    #[test]
    fn embedder_gate_skips_leading_global_flags() {
        assert!(argv_uses_embedder(argv(&["--verbose", "search"])));
        assert!(!argv_uses_embedder(argv(&["--verbose", "status"])));
    }

    #[test]
    fn embedder_gate_skips_empty_and_unknown() {
        assert!(!argv_uses_embedder(argv(&[])));
        assert!(!argv_uses_embedder(argv(&["definitely-not-a-command"])));
    }

    #[test]
    fn export_rejects_unknown_format() {
        let err = match Cli::try_parse_from(["codesage", "export", "foo", "--format", "bogus"]) {
            Err(e) => e,
            Ok(_) => panic!("an unrecognized --format must be rejected at parse time"),
        };
        assert_eq!(err.kind(), clap::error::ErrorKind::InvalidValue);
    }

    #[test]
    fn export_accepts_known_formats() {
        for fmt in ["md", "json", "ingest"] {
            Cli::try_parse_from(["codesage", "export", "foo", "--format", fmt])
                .unwrap_or_else(|e| panic!("--format {fmt} should parse, got {e}"));
        }
    }

    #[test]
    fn export_json_flag_parses_as_format_alias() {
        let cli = Cli::try_parse_from(["codesage", "export", "foo", "--json"]).unwrap();
        let (format, json) = match cli.command {
            Commands::Export { format, json, .. } => (format, json),
            _ => panic!("expected `export` to parse"),
        };
        assert!(json, "--json must set the flag");
        assert_eq!(format, "md", "format keeps its default; dispatch resolves");
        assert_eq!(
            commands::query::export_format(&format, json),
            "json",
            "--json must resolve to the json format at dispatch"
        );
    }

    #[test]
    fn export_json_flag_conflicts_with_explicit_format() {
        let err =
            match Cli::try_parse_from(["codesage", "export", "foo", "--json", "--format", "md"]) {
                Err(e) => e,
                Ok(_) => panic!("--json with an explicit --format must be rejected"),
            };
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    #[test]
    fn status_accepts_json_flag() {
        let cli = Cli::try_parse_from(["codesage", "status", "--json"]).unwrap();
        assert!(matches!(cli.command, Commands::Status { json: true }));
        let cli = Cli::try_parse_from(["codesage", "status"]).unwrap();
        assert!(matches!(cli.command, Commands::Status { json: false }));
    }

    #[test]
    fn watch_run_defaults_project_to_none() {
        let cli = Cli::try_parse_from(["codesage", "watch", "run"]).unwrap();
        let project = match cli.command {
            Commands::Watch {
                action: WatchAction::Run { project, .. },
            } => project,
            _ => panic!("expected `watch run` to parse"),
        };
        assert!(
            project.is_none(),
            "bare `watch run` must leave project unset, got {project:?}"
        );
    }

    fn init_repository(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let status = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(dir)
            .status()
            .unwrap();
        assert!(status.success());
    }

    #[test]
    fn git_root_takes_the_nearer_of_codesage_marker_and_git_worktree() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        init_repository(&base.join("repo"));
        std::fs::create_dir_all(base.join("repo/module/.codesage")).unwrap();
        std::fs::create_dir_all(base.join("repo/module/src")).unwrap();
        assert_eq!(
            evidence_root(&base.join("repo/module/src")).unwrap(),
            base.join("repo/module")
        );
        std::fs::create_dir_all(base.join("outer/.codesage")).unwrap();
        init_repository(&base.join("outer/inner"));
        std::fs::create_dir_all(base.join("outer/inner/src")).unwrap();
        assert_eq!(
            evidence_root(&base.join("outer/inner/src")).unwrap(),
            base.join("outer/inner")
        );
        std::fs::create_dir_all(base.join("repo/.codesage")).unwrap();
        assert_eq!(
            evidence_root(&base.join("repo")).unwrap(),
            base.join("repo")
        );
    }

    /// The layout Git's `is_git_directory` accepts, without running Git.
    fn structural_git_dir(dir: &Path) {
        std::fs::create_dir_all(dir.join("objects")).unwrap();
        std::fs::create_dir_all(dir.join("refs")).unwrap();
        std::fs::write(dir.join("HEAD"), "ref: refs/heads/main\n").unwrap();
    }

    #[test]
    fn git_root_falls_back_to_the_nearest_git_entry_when_git_fails() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(base.join("outer/.codesage")).unwrap();
        structural_git_dir(&base.join("outer/inner/.git"));
        std::fs::create_dir_all(base.join("outer/inner/src")).unwrap();
        let start = base.join("outer/inner/src");
        assert_eq!(
            evidence_ancestor(&start, true, || GitDiscovery::Failed),
            Some(base.join("outer/inner"))
        );
        assert_eq!(
            evidence_ancestor(&start, true, || GitDiscovery::NotARepository),
            Some(base.join("outer"))
        );
        assert_eq!(
            evidence_ancestor(&start, true, || GitDiscovery::Toplevel(
                base.join("elsewhere")
            )),
            Some(base.join("outer/inner"))
        );
        std::fs::create_dir_all(base.join("outer/inner/src/.codesage")).unwrap();
        assert_eq!(
            evidence_ancestor(&start, true, || panic!(
                "Git consulted past a nearer marker"
            )),
            Some(start.clone())
        );
    }

    /// A fresh directory from which Git, run with CodeSage's environment
    /// stripping, reports no repository in any parent directory. Decided from
    /// Git's own stderr, independently of [`is_no_repository`].
    fn repository_free_dir() -> Option<tempfile::TempDir> {
        let cache = std::env::var_os("HOME").map(|home| Path::new(&home).join(".cache"));
        for base in std::iter::once(std::env::temp_dir()).chain(cache) {
            let Ok(dir) = tempfile::Builder::new()
                .prefix("codesage-discovery-")
                .tempdir_in(&base)
            else {
                continue;
            };
            let Ok(output) = codesage_graph::git_command(dir.path())
                .env("LC_ALL", "C")
                .args(["rev-parse", "--show-toplevel"])
                .stdin(std::process::Stdio::null())
                .output()
            else {
                continue;
            };
            if output.status.code() == Some(128)
                && String::from_utf8_lossy(&output.stderr).lines().any(|line| {
                    line.starts_with(
                        "fatal: not a git repository (or any of the parent directories)",
                    )
                })
            {
                return Some(dir);
            }
        }
        None
    }

    #[test]
    fn git_root_real_git_refusal_classifies_as_no_repository() {
        let Some(dir) = repository_free_dir() else {
            let reason = "no candidate directory where Git finds no repository";
            assert!(
                std::env::var_os("CI").is_none(),
                "precondition missing under CI: {reason}"
            );
            eprintln!("skipping {reason}");
            return;
        };
        let answer = discover_git(dir.path());
        assert!(matches!(answer, GitDiscovery::NotARepository), "{answer:?}");
    }

    #[cfg(unix)]
    #[test]
    fn git_root_structural_check_follows_git_head_and_commondir_rules() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();

        std::fs::create_dir_all(base.join("empty/.git")).unwrap();
        assert!(!is_git_entry(&base.join("empty/.git")));

        let packed = base.join("packed/.git");
        std::fs::create_dir_all(packed.join("objects")).unwrap();
        std::fs::create_dir_all(packed.join("refs")).unwrap();
        std::os::unix::fs::symlink("refs/heads/master", packed.join("HEAD")).unwrap();
        assert!(!packed.join("HEAD").exists(), "the symlink must dangle");
        assert!(is_git_entry(&packed));
        std::fs::remove_file(packed.join("HEAD")).unwrap();
        std::os::unix::fs::symlink("elsewhere", packed.join("HEAD")).unwrap();
        assert!(!is_git_entry(&packed));
        std::fs::remove_file(packed.join("HEAD")).unwrap();
        std::fs::write(packed.join("HEAD"), format!("{}\n", "a1".repeat(20))).unwrap();
        assert!(is_git_entry(&packed));
        std::fs::write(packed.join("HEAD"), "garbage\n").unwrap();
        assert!(!is_git_entry(&packed));
        for (head, accepted) in [
            ("ref: \t\r\nrefs/heads/main\n".to_owned(), true),
            ("ref:\x0brefs/heads/main\n".to_owned(), false),
            ("ref:\x0crefs/heads/main\n".to_owned(), false),
            (format!("ref:{}refs/heads/main\n", " ".repeat(251)), false),
            (format!("ref:{}refs/heads/main\n", " ".repeat(246)), true),
        ] {
            std::fs::write(packed.join("HEAD"), &head).unwrap();
            assert_eq!(is_git_entry(&packed), accepted, "{head:?}");
        }

        structural_git_dir(&base.join("main/.git"));
        for (name, commondir) in [
            ("relative", "../..".to_owned()),
            ("absolute", base.join("main/.git").display().to_string()),
        ] {
            let worktree_git = base.join("main/.git/worktrees").join(name);
            std::fs::create_dir_all(&worktree_git).unwrap();
            std::fs::write(worktree_git.join("HEAD"), "ref: refs/heads/topic\n").unwrap();
            std::fs::write(worktree_git.join("commondir"), format!("{commondir}\n")).unwrap();
            assert!(is_git_entry(&worktree_git), "{name}");
        }
        let orphan = base.join("orphan");
        std::fs::create_dir_all(&orphan).unwrap();
        std::fs::write(orphan.join("HEAD"), "ref: refs/heads/topic\n").unwrap();
        std::fs::write(orphan.join("commondir"), "../missing\n").unwrap();
        assert!(!is_git_entry(&orphan));
    }

    #[test]
    fn git_root_failed_discovery_falls_back_only_to_a_structural_repository() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        structural_git_dir(&base.join("repo/.git"));
        std::fs::create_dir_all(base.join("repo/stray/.git")).unwrap();
        std::fs::create_dir_all(base.join("repo/stray/src")).unwrap();
        assert_eq!(
            evidence_ancestor(&base.join("repo/stray/src"), false, || {
                GitDiscovery::Failed
            }),
            Some(base.join("repo"))
        );

        std::fs::create_dir_all(base.join("lone/.git")).unwrap();
        std::fs::create_dir_all(base.join("lone/src")).unwrap();
        let found = evidence_ancestor(&base.join("lone/src"), false, || GitDiscovery::Failed);
        if base
            .ancestors()
            .any(|ancestor| is_git_entry(&ancestor.join(".git")))
        {
            assert!(
                found.as_ref().is_some_and(|root| !root.starts_with(&base)),
                "{found:?}"
            );
        } else {
            assert_eq!(found, None);
        }

        std::fs::create_dir_all(base.join("linked/src")).unwrap();
        std::fs::write(base.join("linked/.git"), "gitdir: /elsewhere/worktrees/w\n").unwrap();
        std::fs::create_dir_all(base.join("linked/src/junk")).unwrap();
        std::fs::write(base.join("linked/src/junk/.git"), "not a pointer\n").unwrap();
        assert_eq!(
            evidence_ancestor(&base.join("linked/src/junk"), false, || {
                GitDiscovery::Failed
            }),
            Some(base.join("linked"))
        );
    }

    #[test]
    fn git_root_is_shared_by_edit_check_and_evidence_root_outside_a_core_worktree() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let repo = base.join("repo");
        init_repository(&repo);
        std::fs::create_dir_all(repo.join("sub")).unwrap();
        let status = std::process::Command::new("git")
            .args(["config", "core.worktree"])
            .arg(repo.join("sub"))
            .current_dir(&repo)
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(evidence_root(&repo).unwrap(), repo);
        assert_eq!(git_root(&repo), Some(repo.clone()));
        assert_eq!(git_root(&repo.join("sub")), Some(repo.join("sub")));
    }

    #[test]
    fn git_root_classification_excludes_the_filesystem_boundary_refusal() {
        assert!(is_no_repository(
            Some(128),
            b"fatal: not a git repository (or any of the parent directories): .git\n"
        ));
        assert!(is_no_repository(
            Some(128),
            b"warning: safe.directory 'x' not absolute\n\
              fatal: not a git repository (or any of the parent directories): .git\n"
        ));
        assert!(!is_no_repository(
            Some(128),
            b"fatal: not a git repository (or any parent up to mount point /mnt)\n\
              Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).\n"
        ));
        assert!(!is_no_repository(
            Some(128),
            b"fatal: detected dubious ownership in repository at '/repo'\n"
        ));
        assert!(!is_no_repository(
            Some(1),
            b"fatal: not a git repository (or any of the parent directories): .git\n"
        ));
    }

    #[test]
    fn git_root_toplevel_above_the_git_holder_yields_to_a_nearer_marker() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let top = base.join("top");
        std::fs::create_dir_all(top.join("mid/.codesage")).unwrap();
        std::fs::create_dir_all(top.join("mid/skipped/.git")).unwrap();
        std::fs::create_dir_all(top.join("mid/skipped/src")).unwrap();
        let start = top.join("mid/skipped/src");
        assert_eq!(
            evidence_ancestor(&start, true, || GitDiscovery::Toplevel(top.clone())),
            Some(top.join("mid"))
        );
        assert_eq!(
            evidence_ancestor(&start, false, || GitDiscovery::Toplevel(top.clone())),
            Some(top.clone())
        );
    }

    #[test]
    fn git_root_takes_a_core_worktree_below_the_git_holder() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let repo = base.join("repo");
        init_repository(&repo);
        std::fs::create_dir_all(repo.join("sub/x")).unwrap();
        let status = std::process::Command::new("git")
            .args(["config", "core.worktree"])
            .arg(repo.join("sub"))
            .current_dir(&repo)
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(
            evidence_root(&repo.join("sub/x")).unwrap(),
            repo.join("sub")
        );
    }

    #[test]
    fn git_root_skips_a_nearer_git_entry_that_git_rejects() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(base.join(".codesage")).unwrap();
        std::fs::create_dir_all(base.join("stray/.git")).unwrap();
        std::fs::create_dir_all(base.join("stray/src")).unwrap();
        assert_eq!(
            evidence_ancestor(&base.join("stray/src"), true, || {
                GitDiscovery::NotARepository
            }),
            Some(base.clone())
        );
        // Real Git from here on: each answer is a repository found below any
        // mount point, so it does not depend on the host's temp ancestry.
        init_repository(&base.join("outer"));
        std::fs::create_dir_all(base.join("outer/stray/.git")).unwrap();
        std::fs::create_dir_all(base.join("outer/stray/src")).unwrap();
        assert_eq!(
            evidence_root(&base.join("outer/stray/src")).unwrap(),
            base.join("outer")
        );
        init_repository(&base.join("stray/src/repo"));
        std::fs::create_dir_all(base.join("stray/src/repo/lib")).unwrap();
        assert_eq!(
            evidence_root(&base.join("stray/src/repo/lib")).unwrap(),
            base.join("stray/src/repo")
        );
    }
}
