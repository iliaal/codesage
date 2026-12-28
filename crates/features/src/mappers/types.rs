//! Seed types produced by per-language mappers, plus the `FeatureMapper`
//! trait. Mappers run deterministically (no LLM); each seed maps 1:1 to a
//! [`codesage_protocol::FeatureRecord`] after the orchestrator resolves
//! nearby tests and trust boundaries.

use std::collections::HashMap;
use std::path::Path;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use codesage_protocol::{FeatureConfidence, FeatureEntrypoint, FeatureKind, Language};
use globset::GlobSet;

use crate::java_roles::JavaTypeContext;
use crate::mappers::shared::{
    BoundedRead, DirSelfCheck, ParentDirSnapshot, SubtreeStart, WalkOutcome,
    list_dir_children_outcome, list_dir_subdirs_snapshot, path_excluded, read_file_bounded_checked,
    rel_path, resolve_subtree_start, validate_eligible_dir_self, verify_dir_path_within_root,
    walk_files_bounded_matching,
};

/// A mapper stopped at a file limit. Unlike other mapper errors this repeats on
/// every pass over the same tree, so it must not fail the index.
#[derive(Debug)]
pub(crate) struct LimitReached(pub String);

impl std::fmt::Display for LimitReached {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LimitReached {}

/// Project root and compiled `[index].exclude_patterns`, shared with the
/// structural indexer's exclusion contract.
pub struct MapperContext<'a> {
    pub root: &'a Path,
    pub excludes: Option<&'a GlobSet>,
    pub(crate) root_files: Option<&'a [String]>,
    walk_issues: Mutex<Vec<String>>,
    reached_limits: Mutex<Vec<String>>,
    dir_snapshots: Mutex<HashMap<String, Arc<ParentDirSnapshot>>>,
    dir_self_checks: Mutex<HashMap<String, Arc<DirSelfCheck>>>,
    java_context: Mutex<Option<(Vec<String>, Arc<JavaTypeContext>)>>,
    #[cfg(test)]
    dir_snapshot_loads: AtomicUsize,
}

impl<'a> MapperContext<'a> {
    /// Context with no project exclusion globs.
    pub fn for_root(root: &'a Path) -> Self {
        Self::with_excludes(root, None)
    }

    /// Context carrying optional compiled exclusion globs.
    pub fn with_excludes(root: &'a Path, excludes: Option<&'a GlobSet>) -> Self {
        Self {
            root,
            excludes,
            root_files: None,
            walk_issues: Mutex::new(Vec::new()),
            reached_limits: Mutex::new(Vec::new()),
            dir_snapshots: Mutex::new(HashMap::new()),
            dir_self_checks: Mutex::new(HashMap::new()),
            java_context: Mutex::new(None),
            #[cfg(test)]
            dir_snapshot_loads: AtomicUsize::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn dir_snapshot_loads(&self) -> usize {
        self.dir_snapshot_loads.load(Ordering::Relaxed)
    }

    /// Java declaration context for `paths`, reused while callers pass the
    /// same list. The Maven mapper (when a `pom.xml` exists) and the boundary
    /// update in `map_features_detailed` both pass the allowed `.java` paths
    /// of the same bounded walk, so one mapping pass parses them once. A
    /// different list rebuilds and replaces the entry; a failed build returns
    /// the error and leaves the entry as it was.
    pub(crate) fn java_type_context(&self, paths: &[String]) -> Result<Arc<JavaTypeContext>> {
        let mut guard = self
            .java_context
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((cached_paths, context)) = guard.as_ref()
            && cached_paths.as_slice() == paths
        {
            return Ok(Arc::clone(context));
        }
        let context = Arc::new(JavaTypeContext::from_files(self.root, paths)?);
        *guard = Some((paths.to_vec(), Arc::clone(&context)));
        Ok(context)
    }

    fn parent_snapshot(&self, parent_rel: &str) -> Arc<ParentDirSnapshot> {
        {
            let guard = self
                .dir_snapshots
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(existing) = guard.get(parent_rel) {
                return Arc::clone(existing);
            }
        }
        #[cfg(test)]
        self.dir_snapshot_loads.fetch_add(1, Ordering::Relaxed);
        let snapshot = Arc::new(list_dir_subdirs_snapshot(
            self.root,
            parent_rel,
            self.excludes,
        ));
        let mut guard = self
            .dir_snapshots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Arc::clone(
            guard
                .entry(parent_rel.to_string())
                .or_insert_with(|| snapshot),
        )
    }

    fn dir_self_check(&self, dir_rel: &str) -> Arc<DirSelfCheck> {
        let cached = {
            let guard = self
                .dir_self_checks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.get(dir_rel).cloned()
        };
        if let Some(existing) = cached {
            if matches!(existing.as_ref(), DirSelfCheck::Eligible) {
                return match verify_dir_path_within_root(self.root, dir_rel) {
                    Ok(Some(_)) => existing,
                    Ok(None) => Arc::new(DirSelfCheck::Ineligible),
                    Err(msg) => Arc::new(DirSelfCheck::Errors(vec![msg])),
                };
            }
            return existing;
        }
        let check = Arc::new(validate_eligible_dir_self(self.root, dir_rel));
        let mut guard = self
            .dir_self_checks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.insert(dir_rel.to_string(), Arc::clone(&check));
        check
    }

    /// Test the supplied repo-relative file path against the configured
    /// excludes. Returns `false` when no excludes are set.
    pub fn excluded(&self, rel: &str) -> bool {
        // The sorted walk already matched each file and its parents against
        // these globs. Manifest paths and stored paths can still be absent.
        self.excludes.is_some_and(|g| {
            !self
                .root_files
                .is_some_and(|files| files.binary_search_by(|p| p.as_str().cmp(rel)).is_ok())
                && path_excluded(g, rel, false)
        })
    }

    /// Test a repo-relative directory path against the configured excludes,
    /// including directory-shaped globs (`dir/`, `dir/**`).
    pub fn dir_excluded(&self, rel: &str) -> bool {
        self.excludes.is_some_and(|g| path_excluded(g, rel, true))
    }

    /// Inverse of [`excluded`]. Empty paths pass here; blank entry paths
    /// are rejected downstream.
    pub fn allowed(&self, rel: &str) -> bool {
        if rel.is_empty() {
            return true;
        }
        !self.excluded(rel)
    }

    pub(crate) fn walk(
        &self,
        start: &Path,
        max_files: usize,
        pred: impl Fn(&str) -> bool,
    ) -> WalkOutcome {
        if start == self.root
            && let Some(paths) = self.root_files
        {
            let mut matches = paths.iter().filter(|p| pred(p));
            return WalkOutcome {
                files: matches.by_ref().take(max_files).cloned().collect(),
                truncated: matches.next().is_some(),
                errors: Vec::new(),
            };
        }
        walk_files_bounded_matching(self.root, start, max_files, self.excludes, pred)
    }

    /// Bounded walk honoring `self.excludes` and applying `max_files` only to
    /// files matching `pred`. A reached limit and all traversal and ignore-file
    /// errors are recorded on the context, so the orchestrator keeps stored
    /// features and ownership on an incomplete pass.
    pub(crate) fn walk_files_matching(
        &self,
        start: &Path,
        max_files: usize,
        pred: impl Fn(&str) -> bool,
    ) -> Vec<String> {
        let outcome = self.walk(start, max_files, pred);
        if outcome.truncated {
            self.record_truncation(start, max_files);
        }
        for err in outcome.errors {
            self.record_walk_error(err);
        }
        outcome.files
    }

    /// Depth-1 file listing honoring `self.excludes` and recording traversal
    /// errors on the context.
    pub fn list_dir_files(&self, dir: &Path, pred: impl Fn(&str) -> bool) -> Vec<String> {
        let outcome = list_dir_children_outcome(self.root, dir, self.excludes, false, &pred);
        for err in outcome.errors {
            self.record_walk_error(err);
        }
        outcome.files
    }

    /// Depth-1 subdirectory listing honoring `self.excludes` and recording
    /// traversal errors on the context. Results are memoized per parent
    /// directory so repeated sibling eligibility checks remain O(1).
    pub fn list_dir_subdirs(&self, dir: &Path) -> Vec<String> {
        let dir_rel = match resolve_subtree_start(self.root, dir, self.excludes) {
            SubtreeStart::Eligible(rel) => rel,
            SubtreeStart::Ineligible => return Vec::new(),
            SubtreeStart::Error(msg) => {
                self.record_walk_error(msg);
                return Vec::new();
            }
        };
        let snapshot = self.parent_snapshot(&dir_rel);
        for err in &snapshot.errors {
            self.record_walk_error(err.clone());
        }
        snapshot.subdirs_sorted.clone()
    }

    /// True when `dir` and every ancestor below `self.root` are real
    /// non-symlink directories not excluded by skips, `[index].exclude_patterns`,
    /// or `.gitignore`/`.ignore` rules. Records permission or ignore-loading
    /// errors on `self` rather than collapsing them to a clean `false`.
    pub(crate) fn is_eligible_dir(&self, dir: &Path) -> bool {
        let dir_rel = match resolve_subtree_start(self.root, dir, self.excludes) {
            SubtreeStart::Eligible(rel) => rel,
            SubtreeStart::Ineligible => return false,
            SubtreeStart::Error(msg) => {
                self.record_walk_error(msg);
                return false;
            }
        };
        if !dir_rel.is_empty() {
            let parent_rel = dir_rel.rsplit_once('/').map(|(p, _)| p).unwrap_or("");
            let snapshot = self.parent_snapshot(parent_rel);
            if !snapshot.errors.is_empty() {
                for err in &snapshot.errors {
                    self.record_walk_error(err.clone());
                }
                return false;
            }
            if !snapshot.subdirs_set.contains(&dir_rel) {
                return false;
            }
        }
        match self.dir_self_check(&dir_rel).as_ref() {
            DirSelfCheck::Eligible => true,
            DirSelfCheck::Ineligible => false,
            DirSelfCheck::Errors(errors) => {
                for err in errors {
                    self.record_walk_error(err.clone());
                }
                false
            }
        }
    }

    /// Read a discovered source or manifest file within the 1 MB mapper cap.
    /// Missing, oversized, and non-UTF-8 files return `None`: size and
    /// encoding are properties of the content, so skipping them yields the
    /// same map on every pass. Recording them as read errors would mark the
    /// pass partial on every run for trees that ship such files (php-src
    /// vendors a 10 MB generated C table and a Latin-1 test source). Only
    /// I/O failures record a read error, so the orchestrator preserves
    /// existing features and route edges.
    pub(crate) fn read_source_file(&self, path: &Path) -> Option<String> {
        let rel = rel_path(self.root, path);
        if !self.allowed(&rel) {
            return None;
        }
        match read_file_bounded_checked(path) {
            BoundedRead::Content(raw) => Some(raw),
            BoundedRead::Missing => None,
            BoundedRead::TooLarge { bytes, cap } => {
                tracing::debug!(path = %rel, bytes, cap, "mapper skipped file over read limit");
                None
            }
            BoundedRead::NotUtf8 => {
                tracing::debug!(path = %rel, "mapper skipped non-UTF-8 file");
                None
            }
            BoundedRead::Error(err) => {
                self.record_read_error(format!("cannot read `{rel}`: {err}"));
                None
            }
        }
    }

    pub(crate) fn record_truncation(&self, dir: &Path, limit: usize) {
        let rel = rel_path(self.root, dir);
        let target = if rel.is_empty() || rel == "." {
            "."
        } else {
            rel.as_str()
        };
        push_new(
            &self.reached_limits,
            format!("directory walk of `{target}` exceeded {limit}-file limit"),
        );
    }

    pub(crate) fn record_walk_error(&self, error: impl Into<String>) {
        self.record_issue(format!("directory traversal error: {}", error.into()));
    }

    pub(crate) fn record_read_error(&self, error: impl Into<String>) {
        self.record_issue(format!("source read error: {}", error.into()));
    }

    fn record_issue(&self, note: String) {
        push_new(&self.walk_issues, note);
    }

    pub(crate) fn take_walk_issues(&self) -> Vec<String> {
        take_all(&self.walk_issues)
    }

    /// File limits that cut a walk short since the last call.
    pub(crate) fn take_reached_limits(&self) -> Vec<String> {
        take_all(&self.reached_limits)
    }

    /// Forget recorded issues and limits before the next mapper runs.
    pub(crate) fn clear_walk_issues(&self) {
        self.take_walk_issues();
        self.take_reached_limits();
    }
}

fn push_new(notes: &Mutex<Vec<String>>, note: String) {
    let mut guard = notes
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !guard.contains(&note) {
        guard.push(note);
    }
}

fn take_all(notes: &Mutex<Vec<String>>) -> Vec<String> {
    std::mem::take(
        &mut *notes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
    )
}

/// A file the mapper attaches to the seed with an explicit role hint and
/// a one-line reason. The orchestrator later folds these into the
/// `FeatureRecord.files[]` array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedFile {
    pub path: String,
    pub reason: String,
}

/// A test file associated with a feature. `command` is the language-native
/// "how would you run it?" hint (e.g. `cargo test --package foo`) or `None`
/// when the framework doesn't expose one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedTest {
    pub path: String,
    pub command: Option<String>,
}

/// Mapper output before the orchestrator resolves nearby tests, trust
/// boundaries, and assigns a stable `feature_id`. The orchestrator merges
/// seeds by `(kind, source, entry_path, command|route|symbol|target)` so two
/// mappers seeding the same shape deduplicate naturally.
#[derive(Debug, Clone)]
pub struct FeatureSeed {
    pub title: String,
    pub summary: String,
    pub kind: FeatureKind,
    pub source: &'static str,
    pub confidence: FeatureConfidence,
    pub entry_path: String,
    pub entry_symbol: Option<String>,
    pub entrypoints: Vec<FeatureEntrypoint>,
    pub entry_route: Option<String>,
    pub entry_command: Option<String>,
    /// Named build target when it has no runnable command, route, or symbol.
    /// Keeps targets sharing sources distinct without hashing display text.
    pub target_name: Option<String>,
    /// Test command, or `None` when unknown. Separate from `entry_command`
    /// so test configuration changes do not alter the feature-ID hash.
    pub test_command: Option<String>,
    pub language: Language,
    pub tags: Vec<String>,
    /// Files that implement this feature, attached as `Owned`. File anchors
    /// are added separately as `Entry`; source-group directory anchors are not.
    pub owned_files: Vec<SeedFile>,
    /// Files the feature reads but doesn't own (imports, configs, shared
    /// helpers). Folded in as `Context`.
    pub context_files: Vec<SeedFile>,
    /// Hand-attached tests. Orchestrator also runs `nearby_tests` and
    /// merges; explicit seed tests take precedence on path collision.
    pub tests: Vec<SeedTest>,
    /// Glob-style directories the nearby-test walker should consult for
    /// this seed in addition to its language defaults. Empty when the
    /// language conventions are sufficient.
    pub test_prefixes: Vec<String>,
}

impl FeatureSeed {
    /// Defaults to medium confidence and empty optional fields.
    pub fn new(
        kind: FeatureKind,
        language: Language,
        title: impl Into<String>,
        entry_path: impl Into<String>,
    ) -> Self {
        Self {
            title: title.into(),
            summary: String::new(),
            kind,
            source: "",
            confidence: FeatureConfidence::Medium,
            entry_path: entry_path.into(),
            entry_symbol: None,
            entrypoints: Vec::new(),
            entry_route: None,
            entry_command: None,
            target_name: None,
            test_command: None,
            language,
            tags: Vec::new(),
            owned_files: Vec::new(),
            context_files: Vec::new(),
            tests: Vec::new(),
            test_prefixes: Vec::new(),
        }
    }

    /// Discriminator used in both the orchestrator's dedup key and the
    /// feature-id hash: the entry command, route, symbol, or build target
    /// (first present), else empty.
    pub fn discriminator(&self) -> String {
        self.entry_command
            .clone()
            .or_else(|| self.entry_route.clone())
            .or_else(|| self.entry_symbol.clone())
            .or_else(|| self.target_name.clone())
            .unwrap_or_default()
    }
}

/// One mapper module. `name` is the language/source tag used in logs;
/// `map` returns deterministic seeds. The `ctx` carries the repo root
/// plus the project's exclude globs so every walker honors the same
/// filter contract.
pub trait FeatureMapper: Send + Sync {
    fn name(&self) -> &'static str;
    fn map(&self, ctx: &MapperContext) -> Result<Vec<FeatureSeed>>;
}
