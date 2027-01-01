//! One response envelope shared by every successful `tools/call` result.
//!
//! The envelope keys (`tool`, `index`, `completeness`, `cost`, `target`) are
//! added alongside the unchanged legacy payload. Silence means the good case:
//! `completeness` is absent when the answer is exact, `index.structural` and
//! `index.semantic` are absent when fresh, `index.dirty_paths` is absent when
//! nothing in the response changed on disk, and `target` is absent unless the
//! tool resolved its input to several entities.
//!
//! `completeness` is derived here from the legacy incompleteness fields the
//! tools already emit, so one vocabulary covers all of them. The legacy fields
//! are deprecated and still emitted.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use codesage_protocol::Handle;
use rmcp::model::CallToolResult;
use serde_json::{Map, Value, json};

use super::CodeSageServer;

/// Tools whose payload is machine-internal (raw vectors, reranker scores,
/// daemon counters) and whose only consumers are CodeSage's own CLI paths.
/// `daemon_stats` also returns before the envelope step in `dispatch_tool`.
const UNENVELOPED_TOOLS: &[&str] = &["embed_texts", "rerank_pairs", "daemon_stats"];

/// Recompute the per-project index facts at most this often. The generation
/// alone cannot expire them: moving HEAD does not touch `index.db`, so a
/// commit without a reindex would otherwise keep reporting `fresh`.
const INDEX_FACTS_TTL: Duration = Duration::from_secs(30);

/// Bound the facts cache; the daemon serves many projects over its lifetime.
const INDEX_FACTS_MAX_PROJECTS: usize = 64;

/// Cap a `recover` payload that echoes caller arguments.
const MAX_RECOVER_BYTES: usize = 1024;

/// Keep per-input reason lists from re-inflating a response the budget trimmed.
const MAX_RECOVER_LIST: usize = 20;

/// `CODESAGE_ENVELOPE=legacy` suppresses every envelope key. Read once, when
/// the daemon builds its server state, like `RUST_LOG`.
pub(crate) fn enabled_from(value: Option<&str>) -> bool {
    value != Some("legacy")
}

/// One incompleteness class. Ordered most to least severe.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Truncated,
    Bounded,
    Partial,
    Clamped,
    Unscored,
    Floor,
}

impl Kind {
    /// Severity order, most severe first: a truncated page dropped rows that
    /// exist, a bounded walk stopped early, a partial answer skipped inputs or
    /// a retrieval source, a clamped parameter still answered the question asked,
    /// an unscored file lacks one term, and a floor is exact about everything it found.
    const SEVERITY: [Kind; 6] = [
        Kind::Truncated,
        Kind::Bounded,
        Kind::Partial,
        Kind::Clamped,
        Kind::Unscored,
        Kind::Floor,
    ];

    fn as_str(self) -> &'static str {
        match self {
            Kind::Truncated => "truncated",
            Kind::Bounded => "bounded",
            Kind::Partial => "partial",
            Kind::Clamped => "clamped",
            Kind::Unscored => "unscored",
            Kind::Floor => "floor",
        }
    }
}

/// Everything the payload scan found, kept as evidence for `recover`.
#[derive(Default)]
pub(super) struct Signals {
    kinds: Vec<Kind>,
    truncated_field: Option<String>,
    total_results: Option<u64>,
    returned: Option<u64>,
    clamps: Vec<Value>,
    reason_lists: Vec<(&'static str, Vec<Value>)>,
    coverage: bool,
    lexical_fallback: bool,
    floor_reason: Option<&'static str>,
    stale_paths: Vec<String>,
    ambiguous: bool,
    candidates_total: Option<u64>,
}

impl Signals {
    fn mark(&mut self, kind: Kind) {
        if !self.kinds.contains(&kind) {
            self.kinds.push(kind);
        }
    }

    /// Most severe applicable kind; `None` when the answer is exact.
    fn severest(&self) -> Option<Kind> {
        Kind::SEVERITY
            .iter()
            .copied()
            .find(|kind| self.kinds.contains(kind))
    }
}

/// Bound the walk; response payloads are shallow, a cycle cannot occur in JSON.
const MAX_SCAN_DEPTH: usize = 16;

fn non_empty_array(value: &Value) -> Option<&Vec<Value>> {
    value.as_array().filter(|items| !items.is_empty())
}

fn is_true(value: &Value) -> bool {
    value.as_bool() == Some(true)
}

/// Collect every incompleteness signal the payload already carries.
/// Keys are matched at any depth: `unscored` is top-level on `assess_risk` and
/// per row on `assess_risk`, and `_meta` nests `truncated` and `clamps`.
pub(super) fn scan(payload: &Map<String, Value>, out: &mut Signals) {
    scan_object_at(payload, 0, out);
}

fn scan_at(value: &Value, depth: usize, out: &mut Signals) {
    if depth > MAX_SCAN_DEPTH {
        return;
    }
    match value {
        Value::Object(map) => scan_object_at(map, depth, out),
        Value::Array(items) => {
            for item in items {
                scan_at(item, depth + 1, out);
            }
        }
        _ => {}
    }
}

fn scan_object_at(map: &Map<String, Value>, depth: usize, out: &mut Signals) {
    if depth > MAX_SCAN_DEPTH {
        return;
    }
    for (key, child) in map {
        match key.as_str() {
            "counts_floor" if is_true(child) => {
                out.mark(Kind::Floor);
                out.floor_reason.get_or_insert("name_based_edges");
            }
            "unmodelled" if child.as_u64().is_some_and(|n| n > 0) => {
                out.mark(Kind::Floor);
                out.floor_reason.get_or_insert("unmodelled_test_edges");
            }
            "bounded" | "reach_walk_capped" | "frontier_capped" | "callers_truncated"
            | "capped"
                if is_true(child) =>
            {
                out.mark(Kind::Bounded);
            }
            "_meta" => {
                if let Some(field) = child.get("field").and_then(Value::as_str) {
                    out.truncated_field.get_or_insert_with(|| field.to_owned());
                }
            }
            "truncated" | "reachable_capped" if is_true(child) => {
                out.mark(Kind::Truncated);
            }
            "total_results" => out.total_results = out.total_results.or(child.as_u64()),
            "returned" => out.returned = out.returned.or(child.as_u64()),
            "clamps" => {
                if let Some(items) = non_empty_array(child) {
                    out.mark(Kind::Clamped);
                    out.clamps = items.clone();
                }
            }
            "unscored" if is_true(child) => out.mark(Kind::Unscored),
            "completeness" if child.get("kind").and_then(Value::as_str) == Some("unscored") => {
                out.mark(Kind::Unscored)
            }
            "completeness" if child.get("kind").and_then(Value::as_str) == Some("truncated") => {
                out.mark(Kind::Truncated)
            }
            "unscored_files" if non_empty_array(child).is_some() => {
                out.mark(Kind::Unscored);
            }
            "unwalked_files" | "partial_files" | "unindexed_files" | "no_symbol_files" => {
                if let Some(items) = non_empty_array(child) {
                    out.mark(Kind::Partial);
                    let name = match key.as_str() {
                        "unwalked_files" => "unwalked_files",
                        "partial_files" => "partial_files",
                        "unindexed_files" => "unindexed_files",
                        _ => "no_symbol_files",
                    };
                    out.reason_lists
                        .push((name, items.iter().take(MAX_RECOVER_LIST).cloned().collect()));
                }
            }
            "coverage" if coverage_gap(child) => {
                out.mark(Kind::Partial);
                out.coverage = true;
            }
            "lexical_fallback_reason"
                if child.as_str().is_some_and(|reason| !reason.is_empty()) =>
            {
                out.mark(Kind::Partial);
                out.lexical_fallback = true;
            }
            "stale_files" => {
                if let Some(items) = non_empty_array(child) {
                    out.stale_paths
                        .extend(items.iter().filter_map(|v| v.as_str()).map(str::to_owned));
                }
            }
            "ambiguous" if is_true(child) => out.ambiguous = true,
            "definition_count" | "candidates_total" => {
                out.candidates_total = out.candidates_total.or(child.as_u64());
            }
            _ => {}
        }
        scan_at(child, depth + 1, out);
    }
}

/// `_meta.coverage` rides along on every empty `search` / `find_symbol` /
/// `find_references` / `find_similar` page as an explanatory note, so its mere
/// presence is not an incompleteness. Only a measured gap is: nothing indexed
/// at all, or an active-model semantic set that does not cover the indexed
/// files.
fn coverage_gap(coverage: &Value) -> bool {
    let Some(indexed) = coverage
        .as_object()
        .and_then(|map| map.get("indexed_files"))
        .and_then(Value::as_u64)
    else {
        return false;
    };
    if indexed == 0 {
        return true;
    }
    coverage
        .get("semantically_indexed_files")
        .and_then(Value::as_u64)
        .is_some_and(|semantic| semantic < indexed)
}

/// Broader CLI equivalent of an MCP tool. MCP caps are tighter than the
/// operator surface, so the CLI is the documented remedy when a walk or a page
/// stopped at an MCP bound. No argument is interpolated into the string;
/// arguments only select which command answers the call's question.
fn cli_command(tool: &str, arguments: &Map<String, Value>) -> Option<&'static str> {
    let has = |key: &str| arguments.get(key).is_some_and(|value| !value.is_null());
    Some(match tool {
        "describe" => "codesage describe",
        "project_overview" => "codesage overview",
        "search" => "codesage search",
        "find_symbol" => "codesage find-symbol",
        "find_references" => "codesage find-references",
        "find_similar" => "codesage similar",
        "list_dependencies" => "codesage dependencies",
        "impact_analysis" => "codesage impact",
        "trace_call_path" => "codesage trace",
        "from_trace" => "codesage from-trace",
        "bundle" if has("feature_id") => "codesage feature-bundle",
        "bundle" => "codesage export",
        "find_coupling" => "codesage coupling",
        "assess_risk" if arguments.get("aggregate") == Some(&Value::Bool(true)) => {
            "codesage risk-diff"
        }
        "assess_risk" => "codesage risk-batch",
        "recommend_tests" => "codesage tests-for",
        "review_rehearsal" => "codesage rehearse",
        "session" if arguments.get("action").and_then(Value::as_str) == Some("end") => {
            "codesage session-end"
        }
        "session" => "codesage session-start",
        "features" if has("target") || has("file_path") => "codesage feature-for",
        "features" => "codesage features-list",
        _ => return None,
    })
}

/// Tools that accept `offset`, the only ones for which advancing the page is
/// a satisfiable retry. Mirrors `render::OFFSET_PAGED_KINDS`.
fn offset_paged(tool: &str) -> bool {
    super::render::OFFSET_PAGED_KINDS.contains(&tool)
}

fn fits(value: &Value) -> bool {
    serde_json::to_vec(value).is_ok_and(|bytes| bytes.len() <= MAX_RECOVER_BYTES)
}

/// What the caller can do about the selected kind. Never prose.
fn recover(
    kind: Kind,
    tool: &str,
    arguments: &Map<String, Value>,
    signals: &Signals,
) -> Option<Value> {
    let mut recovery = match kind {
        Kind::Truncated => {
            let mut out = Map::new();
            if let Some(total) = signals.total_results {
                out.insert("total".into(), json!(total));
            }
            if let Some(returned) = signals.returned {
                out.insert("returned".into(), json!(returned));
            }
            if offset_paged(tool)
                && signals
                    .truncated_field
                    .as_deref()
                    .is_none_or(|field| field == "results")
                && let Some(returned) = signals.returned
                && returned > 0
            {
                let offset = arguments
                    .get("offset")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    .saturating_add(returned);
                let mut retry = arguments.clone();
                retry.insert("offset".into(), json!(offset));
                let retry = json!({"tool": tool, "arguments": retry});
                if fits(&retry) {
                    out.insert("arguments".into(), retry["arguments"].clone());
                }
            }
            (!out.is_empty()).then_some(Value::Object(out))
        }
        Kind::Bounded => match cli_command(tool, arguments) {
            Some(command) => Some(json!({"command": command})),
            None => {
                let retry = json!({"tool": tool, "arguments": arguments});
                fits(&retry).then_some(retry)
            }
        },
        Kind::Clamped => {
            let mut requested = Map::new();
            let mut applied = Map::new();
            for clamp in &signals.clamps {
                let Some(param) = clamp.get("param").and_then(Value::as_str) else {
                    continue;
                };
                if let Some(value) = clamp.get("requested") {
                    requested.insert(param.to_owned(), value.clone());
                }
                if let Some(value) = clamp.get("applied") {
                    applied.insert(param.to_owned(), value.clone());
                }
            }
            (!requested.is_empty() || !applied.is_empty())
                .then(|| json!({"requested": requested, "applied": applied}))
        }
        Kind::Unscored => Some(json!({"command": "codesage git-index"})),
        Kind::Partial => {
            let mut out = Map::new();
            for (name, items) in &signals.reason_lists {
                out.insert((*name).to_owned(), Value::Array(items.clone()));
            }
            if signals.coverage {
                out.insert("command".into(), json!("codesage index"));
            }
            (!out.is_empty()).then_some(Value::Object(out))
        }
        Kind::Floor => signals.floor_reason.map(|reason| json!({"reason": reason})),
    };
    if signals.lexical_fallback {
        let recovery = recovery.get_or_insert_with(|| json!({}));
        recovery["command"] = json!("codesage index --full");
        recovery["reason"] = json!("lexical_lookup_failed");
    }
    recovery
}

fn completeness(tool: &str, arguments: &Map<String, Value>, signals: &Signals) -> Option<Value> {
    let kind = signals.severest()?;
    let mut out = Map::new();
    out.insert("kind".into(), json!(kind.as_str()));
    let kinds: Vec<Value> = Kind::SEVERITY
        .iter()
        .filter(|k| signals.kinds.contains(k))
        .map(|k| json!(k.as_str()))
        .collect();
    out.insert("kinds".into(), Value::Array(kinds));
    if let Some(recover) = recover(kind, tool, arguments, signals) {
        out.insert("recover".into(), recover);
    }
    Some(Value::Object(out))
}

/// Per-project index state, recomputed at most once per [`INDEX_FACTS_TTL`].
#[derive(Clone)]
pub(super) struct IndexFacts {
    generation: Option<u64>,
    /// Short indexed SHA; `None` when the index carries no stamp.
    head: Option<String>,
    /// How the index stands against HEAD, before this response's own dirty
    /// paths are considered.
    structural: Structural,
    /// Indexed files whose HEAD content differs; `None` when the comparison
    /// could not run.
    files_behind: Option<usize>,
    /// `files_behind` is a lower bound: the comparison stopped at its
    /// candidate cap or time budget.
    files_behind_bounded: bool,
    /// `None` means every indexed file has chunks; `unknown` is an unavailable measurement.
    semantic: Option<&'static str>,
    computed_at: Instant,
}

/// Where the structural index stands against HEAD.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Structural {
    /// Every indexed file's content matches HEAD.
    Fresh,
    /// At least one indexed file's HEAD content differs from the indexed
    /// content. When the content comparison could not run, or stopped before
    /// finding one, this falls back to the SHA-level test: the indexed SHA is
    /// not HEAD.
    Behind,
    /// Drift could not be determined: git failed, the index carries no commit
    /// stamp, or the index could not be opened. Reported rather than omitted,
    /// so silence keeps meaning `fresh`.
    Unknown,
}

/// Cache key is the canonical project root.
#[derive(Default)]
pub(crate) struct IndexFactsCache {
    entries: parking_lot::Mutex<HashMap<PathBuf, IndexFacts>>,
}

impl IndexFactsCache {
    fn get(&self, root: &Path, generation: Option<u64>) -> Option<IndexFacts> {
        let generation = generation?;
        let entries = self.entries.lock();
        let facts = entries.get(root)?;
        (facts.generation == Some(generation) && facts.computed_at.elapsed() < INDEX_FACTS_TTL)
            .then(|| facts.clone())
    }

    fn put(&self, root: &Path, facts: IndexFacts) {
        if facts.generation.is_none() {
            return;
        }
        let mut entries = self.entries.lock();
        if entries.len() >= INDEX_FACTS_MAX_PROJECTS && !entries.contains_key(root) {
            let victim = entries
                .iter()
                .min_by_key(|(_, facts)| facts.computed_at)
                .map(|(path, _)| path.clone());
            if let Some(victim) = victim {
                entries.remove(&victim);
            }
        }
        entries.insert(root.to_owned(), facts);
    }
}

/// Classify drift for the envelope. A complete comparison that found no
/// differing indexed file is fresh; one that stopped before its first record
/// proved nothing and falls back to the SHA-level test.
fn structural_from_drift(drift: &codesage_graph::drift::DriftReport) -> Structural {
    use codesage_graph::drift::DriftKind;
    match (drift.kind, drift.indexed_files_behind) {
        // A project outside Git has no HEAD to fall behind.
        (DriftKind::NotGit | DriftKind::Fresh, _) => Structural::Fresh,
        (_, Some(0)) if !drift.indexed_files_behind_bounded => Structural::Fresh,
        (_, Some(_)) => Structural::Behind,
        (DriftKind::NeverIndexed | DriftKind::Unknown, None) => Structural::Unknown,
        (DriftKind::BehindHead | DriftKind::UnrelatedAncestor, None) => Structural::Behind,
    }
}

/// 12 hex characters, matching `codesage_graph::drift`'s display form.
/// A malformed stamp is left verbatim rather than silently reshaped.
fn short_sha(sha: &str) -> String {
    if sha.len() > 12 && sha.chars().all(|c| c.is_ascii_hexdigit()) {
        sha[..12].to_string()
    } else {
        sha.to_string()
    }
}

/// Files carrying chunks against the indexed file set, for the paths where
/// per-file semantic freshness is unavailable.
fn coverage_of(semantic: usize, files: usize) -> Option<&'static str> {
    if semantic == 0 {
        Some("none")
    } else if semantic < files {
        Some("partial")
    } else {
        None
    }
}

/// Result of resolving a project's configured embedding model for envelope facts.
enum ConfiguredModel {
    Named(String),
    None,
    Invalid,
}

use super::overview_cache::GenerationProbeResult;

fn configured_model_from_config_bytes(bytes: Option<&[u8]>) -> ConfiguredModel {
    let Some(bytes) = bytes else {
        let model = codesage_embed::config::EmbeddingConfig::default().model;
        return if model.is_empty() {
            ConfiguredModel::None
        } else {
            ConfiguredModel::Named(model)
        };
    };
    let Ok(text) = std::str::from_utf8(bytes) else {
        return ConfiguredModel::Invalid;
    };
    match super::state::parse_embedding_config(text) {
        Ok(loaded) if loaded.config.model.is_empty() => ConfiguredModel::None,
        Ok(loaded) => ConfiguredModel::Named(loaded.config.model),
        Err(_) => ConfiguredModel::Invalid,
    }
}

impl CodeSageServer {
    /// Measure drift and semantic coverage once per generation (or per TTL),
    /// so the per-call envelope costs a stat and a `PRAGMA data_version`.
    fn index_facts(
        &self,
        root: &Path,
        db_path: &Path,
        probe: &GenerationProbeResult,
        read_only: bool,
    ) -> IndexFacts {
        self.index_facts_with_hooks(root, db_path, probe, read_only, || {}, || {}, || {}, || {})
    }

    #[allow(clippy::too_many_arguments)]
    fn index_facts_with_hooks(
        &self,
        root: &Path,
        db_path: &Path,
        probe: &GenerationProbeResult,
        read_only: bool,
        after_probe: impl FnOnce(),
        before_scoped_open: impl FnOnce(),
        after_scoped_open: impl FnOnce(),
        after_measure: impl FnOnce(),
    ) -> IndexFacts {
        let generation = match probe {
            GenerationProbeResult::Available(g, _) => Some(g.id()),
            GenerationProbeResult::ConfigRejected | GenerationProbeResult::Unavailable => None,
        };
        if let Some(cached) = self.state.index_facts.get(root, generation) {
            return cached;
        }
        after_probe();
        // Propagate guarded config rejections (symlinks, dangling symlinks,
        // FIFOs, oversized files) directly rather than falling back to cached
        // project state where a dangling symlink could be masked as missing.
        let configured_model = match probe {
            GenerationProbeResult::Available(_, config_snapshot) => {
                configured_model_from_config_bytes(config_snapshot.bytes.as_deref())
            }
            GenerationProbeResult::ConfigRejected => ConfiguredModel::Invalid,
            GenerationProbeResult::Unavailable => self.configured_model(root, read_only),
        };
        // An index this call cannot read is an undetermined index, not a
        // fresh one; the arms below narrow it.
        let mut facts = IndexFacts {
            generation,
            head: None,
            structural: Structural::Unknown,
            files_behind: None,
            files_behind_bounded: false,
            semantic: matches!(configured_model, ConfiguredModel::Invalid).then_some("unknown"),
            computed_at: Instant::now(),
        };
        let expected_identity = match probe {
            GenerationProbeResult::Available(g, _) => Some(g.file_identity()),
            GenerationProbeResult::ConfigRejected | GenerationProbeResult::Unavailable => None,
        };
        let opened = if read_only {
            codesage_storage::Database::open_read_only(db_path)
        } else {
            codesage_storage::Database::open_existing(db_path)
        };
        let mut generation_verified = false;
        match opened {
            Ok(db) => {
                let drift = codesage_graph::drift::check_drift(root, &db);
                facts.head = drift.stored_sha.as_deref().map(short_sha);
                facts.files_behind = drift.indexed_files_behind;
                facts.files_behind_bounded = drift.indexed_files_behind_bounded;
                facts.structural = structural_from_drift(&drift);
                let (semantic, scoped_matches) = self.semantic_state_with_model(
                    db_path,
                    &db,
                    configured_model,
                    read_only,
                    expected_identity,
                    before_scoped_open,
                    after_scoped_open,
                );
                facts.semantic = semantic;
                after_measure();
                if let GenerationProbeResult::Available(expected_gen, _) = probe {
                    let (expected_dev, expected_ino) = expected_gen.file_identity();
                    generation_verified = scoped_matches
                        && db
                            .matches_open_file_identity(db_path, expected_dev, expected_ino)
                            .unwrap_or(false)
                        && self
                            .index_generation_snapshot(root, db_path)
                            .is_some_and(|current| current == *expected_gen);
                }
            }
            Err(error) => {
                before_scoped_open();
                after_scoped_open();
                after_measure();
                tracing::debug!(error = %error, "envelope index facts skipped");
            }
        }
        // Omit the stale generation from the response as well as skipping cache
        // insertion whenever verification failed (e.g. concurrent DB swap/write).
        if !generation_verified {
            facts.generation = None;
        }
        // Never cache unverified measurements: require a concrete generation
        // that still matches the measured DB/config snapshot and a resolved semantic state.
        if generation_verified && facts.semantic != Some("unknown") {
            self.state.index_facts.put(root, facts.clone());
        }
        facts
    }

    /// Semantic coverage of the model this project searches with. A model
    /// switch leaves the previous model's rows in place, so a count across
    /// every chunk table would report coverage that `search` cannot use, and a
    /// file reindexed structurally but not semantically would stay invisible.
    #[allow(clippy::too_many_arguments)]
    fn semantic_state_with_model(
        &self,
        db_path: &Path,
        db: &codesage_storage::Database,
        configured_model: ConfiguredModel,
        read_only: bool,
        expected_identity: Option<(u64, u64)>,
        before_scoped_open: impl FnOnce(),
        after_scoped_open: impl FnOnce(),
    ) -> (Option<&'static str>, bool) {
        if matches!(configured_model, ConfiguredModel::Invalid) {
            return (Some("unknown"), true);
        }
        let files = match db.file_count() {
            Ok(0) => return (None, true),
            Ok(files) => files,
            Err(error) => {
                tracing::debug!(error = %error, "envelope file count unavailable");
                return (Some("unknown"), true);
            }
        };
        let model = match configured_model {
            ConfiguredModel::Invalid => unreachable!("handled before zero-file shortcut"),
            ConfiguredModel::None => {
                // Nothing to scope by: every chunk table is equally plausible.
                return (
                    match db.semantic_file_count() {
                        Ok(count) => coverage_of(count, files),
                        Err(error) => {
                            tracing::debug!(
                                error = %error,
                                "envelope semantic file count unavailable"
                            );
                            Some("unknown")
                        }
                    },
                    true,
                );
            }
            ConfiguredModel::Named(model) => model,
        };
        before_scoped_open();
        let scoped = if read_only {
            codesage_storage::Database::open_read_only_for_existing_model(db_path, &model)
        } else {
            codesage_storage::Database::open_for_existing_model(db_path, &model)
        };
        let mut scoped_matches = true;
        let freshness = scoped.and_then(|scoped| {
            let freshness = scoped.semantic_freshness();
            after_scoped_open();
            scoped_matches = match expected_identity {
                Some((dev, ino)) => scoped
                    .matches_open_file_identity(db_path, dev, ino)
                    .unwrap_or(false),
                None => scoped
                    .path_still_matches_open_file(db_path)
                    .unwrap_or(false),
            };
            freshness
        });
        let state = match freshness {
            Ok(None) => Some("none"),
            Ok(Some(freshness)) if freshness.indexed_files == 0 => Some("none"),
            Ok(Some(freshness)) if !freshness.is_fresh() => Some("partial"),
            Ok(Some(_)) => None,
            Err(error) => {
                if read_only {
                    tracing::debug!(error = %error, "read-only semantic freshness unavailable");
                    return (Some("unknown"), scoped_matches);
                }
                // Ambiguous or pre-registry chunk tables: the fallback count is
                // coarser but stays scoped to the configured model.
                tracing::debug!(error = %error, "envelope semantic freshness fell back to a count");
                match db.semantic_file_count_for_model(&model) {
                    Ok(count) => coverage_of(count, files),
                    Err(count_err) => {
                        tracing::debug!(
                            error = %count_err,
                            "envelope semantic model file count unavailable"
                        );
                        Some("unknown")
                    }
                }
            }
        };
        (state, scoped_matches)
    }

    /// The project's configured embedding model, without the watcher side
    /// effect `resolve_project` carries: `edit_check` is enveloped too.
    fn configured_model(&self, root: &Path, read_only: bool) -> ConfiguredModel {
        let state = if read_only {
            self.resolve_project_read_only(&root.to_string_lossy())
        } else {
            self.resolve_project_inner(&root.to_string_lossy())
        };
        match state {
            Ok(state) if state.embedding_config_error.is_some() => ConfiguredModel::Invalid,
            Ok(state) if state.embedding_config.model.is_empty() => ConfiguredModel::None,
            Ok(state) => ConfiguredModel::Named(state.embedding_config.model),
            Err(error) => {
                tracing::debug!(error = %error, "envelope project config unavailable");
                ConfiguredModel::Invalid
            }
        }
    }

    fn index_generation_snapshot(
        &self,
        root: &Path,
        db_path: &Path,
    ) -> Option<super::overview_cache::Generation> {
        let control = codesage_protocol::work::WorkControl::new(None);
        self.state
            .overview_cache
            .generation_in_execution(root, db_path, &control)
            .ok()
    }

    fn index_generation_with_config(&self, root: &Path, db_path: &Path) -> GenerationProbeResult {
        let control = codesage_protocol::work::WorkControl::new(None);
        // The probe stats the index, reads `config.toml` once with symlink guards,
        // and reads `PRAGMA data_version` on the cache's own read-only connection.
        self.state
            .overview_cache
            .probe_generation_with_config_in_execution(root, db_path, &control)
    }

    /// Index generation. Equal values mean two responses describe the same
    /// index state, and are only meaningful within one daemon's lifetime.
    pub(super) fn index_generation(&self, root: &Path, db_path: &Path) -> Option<u64> {
        self.index_generation_snapshot(root, db_path)
            .map(|generation| generation.id())
    }

    fn index_block(
        &self,
        project: Option<&str>,
        stale: &[String],
        read_only: bool,
    ) -> Option<Value> {
        let root = crate::evidence_root(Path::new(project?)).ok()?;
        let db_path = crate::db_path(&root);
        if !db_path.is_file() {
            return None;
        }
        let probe = self.index_generation_with_config(&root, &db_path);
        let facts = self.index_facts(&root, &db_path, &probe, read_only);
        let mut out = Map::new();
        if let Some(generation) = facts.generation {
            out.insert("generation".into(), json!(generation));
        }
        if let Some(head) = &facts.head {
            out.insert("head".into(), json!(head));
        }
        // Silence is the good case: a commit range that changed no indexed
        // file reports nothing here.
        if let Some(files_behind) = facts.files_behind.filter(|n| *n > 0) {
            out.insert("files_behind".into(), json!(files_behind));
        }
        if facts.files_behind_bounded {
            out.insert("files_behind_bounded".into(), json!(true));
        }
        // `dirty` is the stronger claim about *this* response, so it wins over
        // a repository-wide `behind` or `unknown`.
        let structural = if !stale.is_empty() {
            Some("dirty")
        } else {
            match facts.structural {
                Structural::Fresh => None,
                Structural::Behind => Some("behind"),
                Structural::Unknown => Some("unknown"),
            }
        };
        if let Some(structural) = structural {
            out.insert("structural".into(), json!(structural));
            if matches!(structural, "dirty" | "behind") {
                out.insert(
                    "recover".into(),
                    json!({
                        "command": "codesage index", "cwd": root,
                        "why": "Refresh indexed evidence before relying on these results"
                    }),
                );
            }
        }
        if let Some(semantic) = facts.semantic {
            out.insert("semantic".into(), json!(semantic));
        }
        if !stale.is_empty() {
            out.insert("dirty_paths".into(), json!(stale));
        }
        (!out.is_empty()).then_some(Value::Object(out))
    }

    /// Add the envelope keys to a successful result. Best effort: a failure to
    /// read the index leaves the payload intact rather than failing the call.
    pub(super) fn annotate_envelope(
        &self,
        mut result: CallToolResult,
        tool: &str,
        arguments: &Map<String, Value>,
        elapsed: Duration,
    ) -> CallToolResult {
        if result.is_error == Some(true) || UNENVELOPED_TOOLS.contains(&tool) {
            return result;
        }
        if !self.state.envelope_enabled {
            if tool == "describe"
                && let Some(Value::Object(payload)) = result.structured_content.as_mut()
            {
                update_describe_cost(payload, elapsed);
                super::render::rerender_json_text(&mut result);
            }
            return result;
        }
        let Some(Value::Object(payload)) = result.structured_content.as_ref() else {
            return result;
        };
        let bytes = serde_json::to_vec(payload).map(|b| b.len()).unwrap_or(0);
        let mut signals = Signals::default();
        scan(payload, &mut signals);

        let project = arguments.get("project").and_then(Value::as_str);
        let overlay_evidence = payload
            .get("_meta")
            .and_then(|meta| meta.get("working_tree_overlay"));
        let mut index = if tool == "help" {
            None
        } else {
            self.index_block(project, &signals.stale_paths, tool != "search")
        };
        if let Some(overlay) = overlay_evidence {
            let mut dirty_paths = signals.stale_paths.clone();
            dirty_paths.extend(
                overlay["dirty_paths"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .map(str::to_owned),
            );
            dirty_paths.sort();
            dirty_paths.dedup();
            let block = index.get_or_insert_with(|| json!({}));
            block["structural"] = overlay["state"].clone();
            block["dirty_paths"] = json!(dirty_paths);
            block["overlay"] = overlay.clone();
            if block.get("semantic").is_none() {
                block["semantic"] = json!("indexed");
            }
            block["history"] = json!("indexed");
            if matches!(
                tool,
                "bundle" | "features" | "describe" | "review_rehearsal" | "project_overview"
            ) {
                block["features"] = json!("indexed");
            }
            if overlay["state"] == "overlay" {
                if let Some(block) = block.as_object_mut() {
                    block.remove("recover");
                }
            } else if let Some(project) = project {
                block["recover"] = json!({"command": "codesage index", "cwd": project,
                    "why": "The bounded working-tree overlay could not be completed; these are indexed facts"});
            }
        }
        let completeness = completeness(tool, arguments, &signals);
        let target = signals.ambiguous.then(|| {
            let mut out = Map::new();
            out.insert("ambiguous".into(), json!(true));
            if let Some(total) = signals.candidates_total {
                out.insert("candidates_total".into(), json!(total));
            }
            Value::Object(out)
        });

        let Some(Value::Object(payload)) = result.structured_content.as_mut() else {
            return result;
        };
        insert_absent(payload, "tool", json!(tool));
        if let Some(index) = index {
            insert_absent(payload, "index", index);
        }
        if let Some(target) = target {
            insert_absent(payload, "target", target);
        }
        if let Some(completeness) = completeness {
            insert_absent(payload, "completeness", completeness);
        }
        insert_absent(
            payload,
            "cost",
            json!({"ms": elapsed.as_millis() as u64, "bytes": bytes}),
        );
        if tool == "describe" {
            let recoveries = payload
                .get("card")
                .and_then(|card| card.get("sections"))
                .and_then(Value::as_object)
                .map(|sections| {
                    sections
                        .iter()
                        .filter_map(|(name, section)| {
                            section
                                .pointer("/completeness/recover")
                                .map(|recover| json!({"section": name, "recover": recover}))
                        })
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            if !recoveries.is_empty()
                && let Some(completeness) = payload.get_mut("completeness")
            {
                completeness["recover"] = json!({"sections": recoveries});
            }
            update_describe_cost(payload, elapsed);
        }
        super::render::rerender_json_text(&mut result);
        result
    }
}

fn update_describe_cost(payload: &mut Map<String, Value>, elapsed: Duration) {
    payload["cost"]["ms"] = json!(elapsed.as_millis() as u64);
    for _ in 0..4 {
        let bytes = serde_json::to_vec(payload).map(|b| b.len()).unwrap_or(0);
        if payload["cost"]["bytes"] == bytes {
            break;
        }
        payload["cost"]["bytes"] = json!(bytes);
    }
}

/// A tool that already owns one of these names keeps its own value; the
/// envelope never overwrites payload evidence.
fn insert_absent(payload: &mut Map<String, Value>, key: &str, value: Value) {
    if payload.contains_key(key) {
        tracing::debug!(key, "envelope key already present in payload");
        return;
    }
    payload.insert(key.to_owned(), value);
}

pub(super) fn trimmed_schema(prefix: &str) -> Value {
    let description = |suffix: &str| super::help::field_description(&format!("{prefix}{suffix}"));
    json!({
        "type": "array", "description": description(""),
        "items": {
            "type": "object", "required": ["field", "returned", "omitted"],
            "properties": {
                "field": {"type": "string", "description": description(".field")},
                "returned": {"type": "integer", "minimum": 0, "description": description(".returned")},
                "omitted": {"type": "integer", "minimum": 0, "description": description(".omitted")},
                "omitted_handles": {"type": "array", "items": {"type": "string"}, "description": description(".omitted_handles")}
            }
        }
    })
}

pub(super) fn shortened_schema(prefix: &str) -> Value {
    json!({"type": "array", "description": super::help::field_description(prefix), "items": {"type": "string"}})
}

fn recovery_schema() -> Value {
    let description =
        |field: &str| super::help::field_description(&format!("completeness.recover.{field}"));
    let mut properties = Map::new();
    for field in ["tool", "command", "cwd", "reason"] {
        properties.insert(
            field.into(),
            json!({"type": "string", "description": description(field)}),
        );
    }
    for field in ["arguments", "requested", "applied"] {
        properties.insert(
            field.into(),
            json!({"type": "object", "description": description(field)}),
        );
    }
    for field in ["total", "returned"] {
        properties.insert(
            field.into(),
            json!({"type": "integer", "minimum": 0, "description": description(field)}),
        );
    }
    for field in [
        "unwalked_files",
        "partial_files",
        "unindexed_files",
        "no_symbol_files",
    ] {
        properties.insert(field.into(), json!({"type": "array", "items": {"type": "string"}, "description": description(field)}));
    }
    properties.insert("detail".into(), json!({"type": "string", "enum": ["compact", "standard", "full"], "description": description("detail")}));
    properties.insert(
        "trimmed".into(),
        trimmed_schema("completeness.recover.trimmed"),
    );
    properties.insert(
        "shortened".into(),
        shortened_schema("completeness.recover.shortened"),
    );
    properties.insert("sections".into(), json!({"type": "array", "description": description("sections"), "items": {"type": "object", "properties": {
        "section": {"type": "string", "description": description("sections.section")},
        "recover": {"$ref": "#/properties/completeness/properties/recover", "description": description("sections.recover")}
    }}}));
    json!({"type": "object", "description": "Recovery preserves paging and reindex repairs together. Row and source-text budget omissions are separate from earlier evidence limitations in completeness.prior.", "properties": properties})
}

/// Schema fragment advertised on every tool's `outputSchema`.
pub(super) fn schema_properties() -> Vec<(&'static str, Value)> {
    vec![
        (
            "tool",
            json!({
                "type": "string",
                "description": "Name of the tool that produced this response."
            }),
        ),
        (
            "index",
            json!({
                "type": "object",
                "description": "Which index state this answer describes. `structural`, `files_behind`, `files_behind_bounded`, `semantic`, and `dirty_paths` are omitted when everything is fresh. Successor of `_meta.stale_files` / `_meta.stale_warning`.",
                "properties": {
                    "generation": {"type": "integer", "minimum": 0, "description": "48-bit digest of the index state: file identity, observer epoch, `data_version`, config digest, and coupling policy. Unequal values prove the state changed; equal values are only meaningful within one daemon's lifetime, since a restarted daemon can reproduce an earlier value."},
                    "head": {"type": "string", "description": "Short SHA the structural index was built against."},
                    "files_behind": {"type": "integer", "minimum": 1, "description": "Indexed files whose content at HEAD differs from the indexed content, plus supported source files committed since indexing. Absent when none do, including when HEAD has moved by commits that touched nothing indexed."},
                    "files_behind_bounded": {"const": true, "description": "`files_behind` (0 when absent) is a lower bound: the content comparison stopped at its 2,000-path cap or 500 ms budget before checking every candidate. Absent when the comparison completed."},
                    "structural": {"enum": ["behind", "dirty", "unknown", "overlay"], "description": "`overlay`: current structural facts for changed indexed files, with at most 50 affected files, 2 MiB of source, and a cooperative 500 ms preparation budget; embeddings, feature membership, and history retain indexed evidence. `dirty`: an overlay was unavailable; inspect overlay.reason and known dirty_paths. `behind`: indexed HEAD content differs. `unknown`: drift could not be determined. Absent when fresh."},
                    "semantic": {"enum": ["partial", "none", "unknown", "indexed"], "description": "Semantic coverage of the indexed file set by the configured embedding model: none when that model has no chunks, partial when some indexed files lack current chunks, unknown when coverage could not be measured, indexed when a structural overlay leaves embeddings unchanged. Absent when the configured model covers every indexed file."},
                    "dirty_paths": {"type": "array", "items": {"type": "string"}, "description": "Indexed paths known to differ on disk. overlay.checked_all=false means enumeration was incomplete."},
                    "overlay": {"type": "object", "description": "Bounded working-tree preparation: state, dirty_paths, checked_all, elapsed_ms, and optional fallback reason."},
                    "history": {"enum": ["indexed"], "description": "Git history was not recomputed by the working-tree overlay."},
                    "features": {"enum": ["indexed"], "description": "Feature membership remains indexed; source and structural facts use the overlay."},
                    "recover": {"type": "object", "description": "CLI recovery for a stale index; this is not an MCP tool call and does not authorize execution.", "required": ["command", "cwd", "why"], "properties": {"command": {"const": "codesage index"}, "cwd": {"type": "string", "description": "Absolute project directory where the command runs."}, "why": {"type": "string"}}}
                }
            }),
        ),
        (
            "target",
            json!({
                "type": "object",
                "description": "Present only when the input resolved to several entities.",
                "properties": {
                    "ambiguous": {"type": "boolean"},
                    "candidates_total": {"type": "integer", "minimum": 0}
                }
            }),
        ),
        (
            "completeness",
            json!({
                "type": "object",
                "description": "Absent when the answer is exact. One vocabulary replacing `counts_floor`, `bounded`, `truncated`, `_meta.truncated`, `callers_truncated`, `reachable_capped`, `reach_walk_capped`, `unmodelled`, `unscored`, `_meta.clamps`, `_meta.coverage`, and the per-input reason lists, all of which are deprecated and still emitted. `kind` is the most severe of `kinds` in the order truncated > bounded > partial > clamped > unscored > floor.",
                "properties": {
                    "kind": {"enum": ["truncated", "bounded", "partial", "clamped", "unscored", "floor"]},
                    "kinds": {"type": "array", "items": {"enum": ["truncated", "bounded", "partial", "clamped", "unscored", "floor"]}},
                    "recover": recovery_schema(),
                    "prior": {"$ref": "#/properties/completeness", "description": super::help::field_description("completeness.prior")}
                }
            }),
        ),
        (
            "cost",
            json!({
                "type": "object",
                "description": "Wall time from request receipt including admission wait, and final structured payload size in UTF-8 bytes (not the duplicated MCP text/structured transport).",
                "properties": {
                    "ms": {"type": "integer", "minimum": 0},
                    "bytes": {"type": "integer", "minimum": 0},
                    "detail": {"enum": ["compact", "standard", "full"]},
                    "budget_tokens": {"type": "integer", "minimum": 0},
                    "budget_exceeded": {"const": true, "description": "The response cannot fit without dropping its remaining result or evidence."},
                    "notes": {"type": "array", "items": {"type": "string"}, "description": super::help::field_description("cost.notes")}
                }
            }),
        ),
    ]
}

/// Repository-relative paths named by any handle anywhere in the payload.
/// Handle-carrying rows cannot drift out of staleness checking the way a
/// hand-maintained key allowlist can.
pub(super) fn collect_handle_paths(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(text) => {
            if let Some(path) =
                Handle::parse(text).and_then(|handle| handle.path().map(str::to_owned))
            {
                out.push(path);
            }
        }
        Value::Object(map) => {
            for child in map.values() {
                collect_handle_paths(child, out);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_handle_paths(item, out);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use codesage_protocol::{FileInfo, Language};
    use codesage_storage::Database;
    use tempfile::TempDir;

    use super::*;
    use crate::mcp::{CodeSageServerState, render::render_with_kind};

    /// Envelope keys, in the order [`CodeSageServer::annotate_envelope`]
    /// inserts them.
    const ENVELOPE_KEYS: &[&str] = &["tool", "index", "target", "completeness", "cost"];

    fn signals_of(payload: Value) -> Signals {
        let mut signals = Signals::default();
        scan(payload.as_object().expect("object payload"), &mut signals);
        signals
    }

    fn envelope_of(payload: Value, tool: &str, arguments: Value) -> Value {
        let arguments = arguments.as_object().cloned().unwrap_or_default();
        let mut signals = Signals::default();
        scan(payload.as_object().expect("object payload"), &mut signals);
        let mut out = Map::new();
        if let Some(completeness) = completeness(tool, &arguments, &signals) {
            out.insert("completeness".into(), completeness);
        }
        Value::Object(out)
    }

    #[test]
    fn legacy_mode_is_the_only_recognized_opt_out() {
        assert!(!enabled_from(Some("legacy")));
        assert!(enabled_from(None));
        assert!(enabled_from(Some("")));
        assert!(enabled_from(Some("1")));
    }

    #[test]
    fn an_exact_payload_derives_no_completeness_block() {
        let signals = signals_of(json!({"results": [{"file_path": "src/a.rs"}]}));
        assert!(signals.severest().is_none());
        assert_eq!(
            envelope_of(json!({"results": []}), "search", json!({})),
            json!({})
        );
    }

    #[test]
    fn lexical_fallback_maps_cli_search_json_to_partial_mcp_pages() {
        for populated in [false, true] {
            let db = Database::open_in_memory().unwrap();
            let embedding = vec![0.0; codesage_storage::db::DEFAULT_EMBEDDING_DIM];
            if populated {
                db.insert_chunks("src/a.rs", "rust", &[("fn a() {}", 1, 1, &embedding)])
                    .unwrap();
            }
            let fts = codesage_storage::schema::fts_table_name(db.chunk_table_name());
            for failed in [false, true] {
                if failed {
                    db.execute_raw_for_tests(&format!("DROP TABLE \"{fts}\""))
                        .unwrap();
                }
                for explain in [false, true] {
                    let request = codesage_protocol::SearchRequest {
                        query: "use `AbsentNeedle` here".into(),
                        limit: Some(10),
                        offset: None,
                        languages: None,
                        paths: None,
                        adaptive_limit: false,
                        explain,
                        name_more_files: false,
                    };
                    let page =
                        codesage_graph::search_page(&db, &embedding, None, &request).unwrap();
                    let cli_json: Value =
                        serde_json::from_str(&serde_json::to_string_pretty(&page).unwrap())
                            .unwrap();
                    let mcp = server(true).annotate_envelope(
                        render_with_kind(Ok(&page), "search"),
                        "search",
                        &Map::new(),
                        Duration::from_millis(1),
                    );
                    let payload = mcp.structured_content.as_ref().unwrap();
                    assert_eq!(
                        payload.get("lexical_fallback_reason"),
                        cli_json.get("lexical_fallback_reason")
                    );
                    assert_eq!(
                        payload["results"].as_array().unwrap().is_empty(),
                        !populated
                    );
                    if failed {
                        assert_eq!(payload["completeness"]["kind"], "partial");
                        assert_eq!(
                            payload["completeness"]["recover"],
                            json!({"reason": "lexical_lookup_failed", "command": "codesage index --full"})
                        );
                    } else {
                        assert!(payload.get("completeness").is_none(), "{payload}");
                    }
                    let text = &mcp.content.last().unwrap().as_text().unwrap().text;
                    assert_eq!(serde_json::from_str::<Value>(text).unwrap(), *payload);
                }
            }
        }
    }

    #[test]
    fn lexical_failure_requires_full_reindex_while_coverage_only_remains_incremental() {
        for (coverage, lexical, command) in [
            (true, false, "codesage index"),
            (false, true, "codesage index --full"),
            (true, true, "codesage index --full"),
        ] {
            let mut page = json!({"results": []});
            if coverage {
                page["_meta"] = json!({"coverage": {"indexed_files": 0}});
            }
            if lexical {
                page["lexical_fallback_reason"] = json!("Lexical lookup failed: missing sidecar");
            }
            let envelope = envelope_of(page, "search", json!({}));
            assert_eq!(envelope["completeness"]["kind"], "partial");
            assert_eq!(envelope["completeness"]["recover"]["command"], command);
            assert_eq!(
                envelope["completeness"]["recover"].get("reason"),
                lexical.then_some(&json!("lexical_lookup_failed"))
            );
        }
    }

    #[test]
    fn lexical_repair_survives_paging_and_combined_coverage_recovery() {
        for coverage in [false, true] {
            let mut page = json!({
                "results": [],
                "lexical_fallback_reason": "Lexical lookup failed: missing sidecar",
                "_meta": {"truncated": true, "total_results": 50, "returned": 11}
            });
            if coverage {
                page["_meta"]["coverage"] =
                    json!({"indexed_files": 10, "semantically_indexed_files": 5});
            }
            let envelope = envelope_of(
                page,
                "search",
                json!({"project": "/project", "query": "use `needle`", "offset": 5, "limit": 50}),
            );
            assert_eq!(envelope["completeness"]["kind"], "truncated");
            assert_eq!(
                envelope["completeness"]["kinds"],
                json!(["truncated", "partial"])
            );
            let recover = &envelope["completeness"]["recover"];
            assert_eq!(recover["total"], 50);
            assert_eq!(recover["returned"], 11);
            assert_eq!(recover["arguments"]["offset"], 16);
            assert_eq!(recover["arguments"]["query"], "use `needle`");
            assert_eq!(recover["command"], "codesage index --full");
            assert_eq!(recover["reason"], "lexical_lookup_failed");
        }
    }

    #[test]
    fn each_legacy_field_maps_onto_its_completeness_kind() {
        let cases: Vec<(Value, &str)> = vec![
            (json!({"counts_floor": true}), "floor"),
            (json!({"unmodelled": 45}), "floor"),
            (json!({"bounded": true}), "bounded"),
            (json!({"reach_walk_capped": true}), "bounded"),
            (json!({"callers_truncated": true}), "bounded"),
            (
                json!({"to_resolution": {"resolved_pairs": 256, "capped": true}}),
                "bounded",
            ),
            (json!({"truncated": true}), "truncated"),
            (json!({"_meta": {"truncated": true}}), "truncated"),
            (json!({"reachable_capped": true}), "truncated"),
            (
                json!({"_meta": {"clamps": [{"param": "limit", "requested": 500, "applied": 100}]}}),
                "clamped",
            ),
            (json!({"unscored": true}), "unscored"),
            (json!({"unscored_files": ["src/new.rs"]}), "unscored"),
            (json!({"unwalked_files": ["src/a.rs"]}), "partial"),
            (json!({"partial_files": ["src/a.rs"]}), "partial"),
            (json!({"unindexed_files": ["src/a.rs"]}), "partial"),
            (json!({"no_symbol_files": ["src/a.rs"]}), "partial"),
            (
                json!({"_meta": {"coverage": {"indexed_files": 0}}}),
                "partial",
            ),
        ];
        for (payload, expected) in cases {
            let envelope = envelope_of(payload.clone(), "find_references", json!({}));
            assert_eq!(
                envelope["completeness"]["kind"], expected,
                "payload {payload} should derive {expected}"
            );
        }
    }

    #[test]
    fn an_explanatory_coverage_note_on_a_full_index_is_not_an_incompleteness() {
        let (_dir, project) = indexed_project(&[("src/a.rs", "fn a() {}")]);
        let srv = server(true);
        let arguments = json!({"project": project}).as_object().cloned().unwrap();

        let symbols = srv.render(&project, Ok(json!({"results": []})), "find_symbol");
        let symbols = srv
            .annotate_envelope(symbols, "find_symbol", &arguments, Duration::from_millis(1))
            .structured_content
            .unwrap();
        assert!(
            symbols["_meta"]["coverage"]["indexed_files"]
                .as_u64()
                .is_some_and(|n| n > 0),
            "{symbols}"
        );
        assert!(symbols.get("completeness").is_none(), "{symbols}");

        let references = srv.render(
            &project,
            Ok(json!({"results": [], "counts_floor": true})),
            "find_references",
        );
        let references = srv
            .annotate_envelope(
                references,
                "find_references",
                &arguments,
                Duration::from_millis(1),
            )
            .structured_content
            .unwrap();
        assert!(references["_meta"]["coverage"].is_object(), "{references}");
        assert_eq!(references["completeness"]["kind"], "floor", "{references}");
        assert_eq!(references["completeness"]["kinds"], json!(["floor"]));
    }

    #[test]
    fn a_measured_coverage_gap_is_still_partial() {
        for coverage in [
            json!({"indexed_files": 0, "indexed_by_language": {}}),
            json!({"indexed_files": 3, "semantically_indexed_files": 0}),
            json!({"indexed_files": 3, "semantically_indexed_files": 2}),
        ] {
            let envelope = envelope_of(
                json!({"results": [], "_meta": {"coverage": coverage.clone()}}),
                "search",
                json!({}),
            );
            assert_eq!(envelope["completeness"]["kind"], "partial", "{coverage}");
            assert_eq!(
                envelope["completeness"]["recover"],
                json!({"command": "codesage index"}),
                "{coverage}"
            );
        }
        let covered = envelope_of(
            json!({"results": [], "_meta": {"coverage":
                {"indexed_files": 3, "semantically_indexed_files": 3}}}),
            "search",
            json!({}),
        );
        assert_eq!(covered, json!({}));
    }

    #[test]
    fn an_empty_reason_list_is_not_an_incompleteness() {
        let signals = signals_of(json!({
            "unwalked_files": [], "unscored_files": [], "counts_floor": false, "bounded": false
        }));
        assert!(signals.severest().is_none());
    }

    #[test]
    fn kind_is_the_most_severe_and_kinds_lists_every_applicable_one() {
        let envelope = envelope_of(
            json!({
                "counts_floor": true,
                "unscored": true,
                "bounded": true,
                "unwalked_files": ["src/a.rs"],
                "_meta": {"truncated": true, "total_results": 69, "returned": 5,
                          "clamps": [{"param": "limit", "requested": 500, "applied": 100}]}
            }),
            "recommend_tests",
            json!({}),
        );
        assert_eq!(envelope["completeness"]["kind"], "truncated");
        assert_eq!(
            envelope["completeness"]["kinds"],
            json!([
                "truncated",
                "bounded",
                "partial",
                "clamped",
                "unscored",
                "floor"
            ])
        );
    }

    #[test]
    fn severity_order_holds_pairwise() {
        let pairs = [
            (json!({"truncated": true, "bounded": true}), "truncated"),
            (json!({"bounded": true, "unwalked_files": ["a"]}), "bounded"),
            (
                json!({"unwalked_files": ["a"], "_meta": {"clamps": [{"param": "limit"}]}}),
                "partial",
            ),
            (
                json!({"_meta": {"clamps": [{"param": "limit"}]}, "unscored": true}),
                "clamped",
            ),
            (json!({"unscored": true, "counts_floor": true}), "unscored"),
        ];
        for (payload, expected) in pairs {
            assert_eq!(
                envelope_of(payload.clone(), "search", json!({}))["completeness"]["kind"],
                expected,
                "{payload}"
            );
        }
    }

    #[test]
    fn truncated_recover_advances_the_offset_only_for_paged_tools() {
        let payload = json!({"_meta": {"truncated": true, "total_results": 69, "returned": 5}});
        let paged = envelope_of(
            payload.clone(),
            "search",
            json!({"project": "/p", "query": "q", "offset": 10, "limit": 5}),
        );
        let recover = &paged["completeness"]["recover"];
        assert_eq!(recover["total"], 69);
        assert_eq!(recover["returned"], 5);
        assert_eq!(recover["arguments"]["offset"], 15);
        assert_eq!(recover["arguments"]["query"], "q");

        let unpaged = envelope_of(payload, "assess_risk", json!({"project": "/p"}));
        let recover = &unpaged["completeness"]["recover"];
        assert_eq!(recover["total"], 69);
        assert!(recover.get("arguments").is_none());
    }

    #[test]
    fn truncated_more_files_does_not_fabricate_results_offset_recovery() {
        let payload = json!({
            "results": [{"file_path": "src/a.rs"}],
            "more_files": ["src/f10.rs", "src/f11.rs"],
            "_meta": {
                "truncated": true,
                "field": "more_files",
                "total_results": 8,
                "returned": 2
            }
        });
        let enveloped = envelope_of(
            payload,
            "search",
            json!({"project": "/p", "query": "q", "offset": 0, "limit": 10}),
        );
        let recover = &enveloped["completeness"]["recover"];
        assert_eq!(enveloped["completeness"]["kind"], "truncated");
        assert_eq!(recover["total"], 8);
        assert_eq!(recover["returned"], 2);
        assert!(
            recover.get("arguments").is_none(),
            "more_files truncation must not advance results offset: {recover}"
        );
    }

    #[test]
    fn bounded_recover_names_the_broader_cli_surface() {
        let envelope = envelope_of(json!({"bounded": true}), "trace_call_path", json!({}));
        assert_eq!(
            envelope["completeness"]["recover"],
            json!({"command": "codesage trace"})
        );
        let envelope = envelope_of(
            json!({"callers_truncated": true}),
            "edit_check",
            json!({"project": "/p", "file_path": "src/a.rs"}),
        );
        assert_eq!(envelope["completeness"]["recover"]["tool"], "edit_check");
        assert_eq!(
            envelope["completeness"]["recover"]["arguments"]["file_path"],
            "src/a.rs"
        );
    }

    #[test]
    fn clamped_recover_pairs_requested_with_applied_for_every_param() {
        let envelope = envelope_of(
            json!({"_meta": {"clamps": [
                {"param": "limit", "requested": 500, "applied": 100},
                {"param": "offset", "requested": 5000, "applied": 1000}
            ]}}),
            "search",
            json!({}),
        );
        assert_eq!(
            envelope["completeness"]["recover"],
            json!({
                "requested": {"limit": 500, "offset": 5000},
                "applied": {"limit": 100, "offset": 1000}
            })
        );
    }

    #[test]
    fn unscored_and_partial_and_floor_carry_actionable_recovery() {
        assert_eq!(
            envelope_of(json!({"unscored": true}), "assess_risk", json!({}))["completeness"]["recover"],
            json!({"command": "codesage git-index"})
        );
        assert_eq!(
            envelope_of(
                json!({"unwalked_files": ["src/a.rs"], "no_symbol_files": ["src/b.rs"]}),
                "recommend_tests",
                json!({})
            )["completeness"]["recover"],
            json!({"unwalked_files": ["src/a.rs"], "no_symbol_files": ["src/b.rs"]})
        );
        assert_eq!(
            envelope_of(json!({"counts_floor": true}), "find_references", json!({}))["completeness"]
                ["recover"],
            json!({"reason": "name_based_edges"})
        );
    }

    #[test]
    fn handles_anywhere_in_a_payload_yield_their_paths() {
        let payload = json!({
            "entrypoints": [{"entry_path": "src/main.rs", "handle": "file:src/main.rs"}],
            "top_coupled": [{"file": "src/b.rs", "handle": "file:src/b.rs"}],
            "steps": [{"handle": "sym:src/c.rs#Worker::run"}],
            "results": [{"handle": "chunk:src/d.rs:10-20"}],
            "clustered_directories": [{"handle": "dir:crates/graph"}],
            "feature": "feat_0123456789abcdef",
            "prose": "see src/not_a_handle.rs for details"
        });
        let mut paths = Vec::new();
        collect_handle_paths(&payload, &mut paths);
        paths.sort();
        assert_eq!(
            paths,
            vec![
                "crates/graph",
                "src/b.rs",
                "src/c.rs",
                "src/d.rs",
                "src/main.rs"
            ]
        );
    }

    #[test]
    fn a_handle_naming_an_escaping_path_is_not_collected() {
        let mut paths = Vec::new();
        collect_handle_paths(
            &json!({"handle": "file:../outside.rs", "other": "file:/etc/passwd"}),
            &mut paths,
        );
        assert!(paths.is_empty());
    }

    #[test]
    fn ambiguity_mirrors_onto_target() {
        let signals = signals_of(json!({"ambiguous": true, "definition_count": 3}));
        assert!(signals.ambiguous);
        assert_eq!(signals.candidates_total, Some(3));
        let signals = signals_of(json!({"ambiguous": false, "definition_count": 1}));
        assert!(!signals.ambiguous);
    }

    #[test]
    fn stale_meta_feeds_dirty_paths() {
        let signals = signals_of(json!({"_meta": {"stale_files": ["src/a.rs", "src/b.rs"]}}));
        assert_eq!(signals.stale_paths, vec!["src/a.rs", "src/b.rs"]);
    }

    #[test]
    fn short_sha_trims_only_hex_stamps() {
        assert_eq!(
            short_sha("4cff7e281f4a9be9fb32dd1ea326bf9d"),
            "4cff7e281f4a"
        );
        assert_eq!(short_sha("not-a-sha"), "not-a-sha");
    }

    #[test]
    fn envelope_keys_are_the_ones_the_schema_advertises() {
        let advertised: Vec<&str> = schema_properties().iter().map(|(name, _)| *name).collect();
        assert_eq!(advertised, ENVELOPE_KEYS);
    }

    /// An indexed temp project whose files match disk, so freshness is the
    /// default and any `index.structural` is a real finding.
    fn indexed_project(files: &[(&str, &str)]) -> (TempDir, String) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let codesage = root.join(".codesage");
        std::fs::create_dir_all(&codesage).unwrap();
        let db = Database::open(&codesage.join("index.db")).unwrap();
        for (rel, body) in files {
            let abs = root.join(rel);
            std::fs::create_dir_all(abs.parent().unwrap()).unwrap();
            std::fs::write(&abs, body).unwrap();
            db.upsert_file(&FileInfo {
                path: (*rel).to_string(),
                language: Language::Rust,
                content_hash: codesage_parser::discover::content_hash(body.as_bytes()),
                is_test: false,
            })
            .unwrap();
        }
        drop(db);
        let project = root.to_str().unwrap().to_owned();
        (dir, project)
    }

    /// Two registered models over one indexed file; only `chunks/populated`
    /// holds semantic rows, and `active` is what the project config selects.
    fn project_with_two_models(active: &str) -> (TempDir, String) {
        const BODY: &str = "fn a() {}";
        let (dir, project) = indexed_project(&[("src/a.rs", BODY)]);
        let db_path = Path::new(&project).join(".codesage").join("index.db");
        drop(Database::open_for_model(&db_path, "chunks/empty", 4).unwrap());
        let populated = Database::open_for_model(&db_path, "chunks/populated", 4).unwrap();
        populated
            .upsert_semantic_file_hash(
                "src/a.rs",
                &codesage_parser::discover::content_hash(BODY.as_bytes()),
            )
            .unwrap();
        drop(populated);
        std::fs::write(
            Path::new(&project).join(".codesage").join("config.toml"),
            format!("[embedding]\nmodel = \"{active}\"\ndevice = \"cpu\"\n"),
        )
        .unwrap();
        (dir, project)
    }

    fn semantic_state_for(active: &str) -> Value {
        let (_dir, project) = project_with_two_models(active);
        let out = enveloped(
            &server(true),
            "find_symbol",
            &project,
            json!({"results": [{"file_path": "src/a.rs"}]}),
        );
        out["index"].clone()
    }

    #[test]
    fn semantic_coverage_reads_the_active_model_not_every_chunk_table() {
        // A model switch without a reindex leaves the retired model's rows
        // covering every file; the active model has none, and `search` with it
        // returns nothing.
        let index = semantic_state_for("chunks/empty");
        assert_eq!(index["semantic"], "none", "{index}");
    }

    #[test]
    fn a_model_whose_chunks_cover_the_index_reports_no_semantic_gap() {
        let index = semantic_state_for("chunks/populated");
        assert!(index.get("semantic").is_none(), "{index}");
    }

    fn git(root: &Path, args: &[&str]) -> String {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(root)
            .output()
            .expect("git runs");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap().trim().to_owned()
    }

    /// The same project inside a hermetic repository, indexed and stamped at
    /// HEAD, so drift is measurable rather than `not_git`.
    fn indexed_git_project(files: &[(&str, &str)]) -> (TempDir, String) {
        let (dir, project) = indexed_project(files);
        let root = PathBuf::from(&project);
        git(&root, &["init", "-q"]);
        git(&root, &["config", "user.email", "envelope@example.invalid"]);
        git(&root, &["config", "user.name", "Envelope"]);
        git(&root, &["config", "commit.gpgsign", "false"]);
        std::fs::create_dir_all(root.join(".git/disabled-hooks")).unwrap();
        git(&root, &["config", "core.hooksPath", ".git/disabled-hooks"]);
        commit(&root, &[], "base");
        let db = Database::open(&root.join(".codesage/index.db")).unwrap();
        db.set_structural_index_state(&git(&root, &["rev-parse", "HEAD"]))
            .unwrap();
        (dir, project)
    }

    fn commit(root: &Path, files: &[(&str, &str)], message: &str) {
        for (rel, body) in files {
            let abs = root.join(rel);
            std::fs::create_dir_all(abs.parent().unwrap()).unwrap();
            std::fs::write(abs, body).unwrap();
        }
        git(root, &["add", "-A", "--", ":(exclude).codesage"]);
        git(root, &["commit", "-q", "-m", message]);
    }

    #[test]
    fn commits_over_unindexed_paths_leave_the_index_block_silent() {
        let (_dir, project) = indexed_git_project(&[("src/a.rs", "fn a() {}")]);
        commit(
            Path::new(&project),
            &[("CHANGELOG.md", "# 0.2.0\n")],
            "changelog",
        );
        let out = enveloped(
            &server(true),
            "find_symbol",
            &project,
            json!({"results": [{"file_path": "src/a.rs", "line": 1}]}),
        );

        assert!(
            out["index"].get("structural").is_none(),
            "HEAD moved over no indexed file: {out}"
        );
        assert!(out["index"].get("files_behind").is_none(), "{out}");
        assert!(out["index"]["head"].is_string(), "{out}");
    }

    #[test]
    fn a_changed_indexed_file_reports_behind_with_a_count() {
        let (_dir, project) = indexed_git_project(&[("src/a.rs", "fn a() {}")]);
        commit(
            Path::new(&project),
            &[("src/a.rs", "fn edited() {}")],
            "edit",
        );
        let out = enveloped(
            &server(true),
            "find_symbol",
            &project,
            json!({"results": [{"line": 1}]}),
        );

        assert_eq!(out["index"]["structural"], "behind", "{out}");
        assert_eq!(out["index"]["files_behind"], 1, "{out}");
    }

    #[test]
    fn an_unstamped_index_reports_unknown_rather_than_silence() {
        let (_dir, project) = indexed_project(&[("src/a.rs", "fn a() {}")]);
        let root = PathBuf::from(&project);
        git(&root, &["init", "-q"]);
        git(&root, &["config", "user.email", "envelope@example.invalid"]);
        git(&root, &["config", "user.name", "Envelope"]);
        git(&root, &["config", "commit.gpgsign", "false"]);
        std::fs::create_dir_all(root.join(".git/disabled-hooks")).unwrap();
        git(&root, &["config", "core.hooksPath", ".git/disabled-hooks"]);
        commit(&root, &[], "base");

        let out = enveloped(
            &server(true),
            "find_symbol",
            &project,
            json!({"results": [{"line": 1}]}),
        );

        assert_eq!(
            out["index"]["structural"], "unknown",
            "an index with no commit stamp must not read as fresh: {out}"
        );
    }

    fn drift_behind(
        files_behind: Option<usize>,
        bounded: bool,
    ) -> codesage_graph::drift::DriftReport {
        codesage_graph::drift::DriftReport {
            stored_sha: Some("1111111111111111".to_string()),
            head_sha: Some("2222222222222222".to_string()),
            stored_at: Some(0),
            commits_between: Some(3),
            indexed_files_behind: files_behind,
            indexed_files_behind_sample: Vec::new(),
            indexed_files_behind_bounded: bounded,
            kind: codesage_graph::drift::DriftKind::BehindHead,
        }
    }

    #[test]
    fn a_bounded_zero_count_is_behind_not_fresh() {
        assert_eq!(
            structural_from_drift(&drift_behind(Some(0), false)),
            Structural::Fresh
        );
        assert_eq!(
            structural_from_drift(&drift_behind(Some(0), true)),
            Structural::Behind,
            "a comparison that stopped before its first record proved nothing"
        );
        assert_eq!(
            structural_from_drift(&drift_behind(Some(2), true)),
            Structural::Behind
        );
        assert_eq!(
            structural_from_drift(&drift_behind(None, false)),
            Structural::Behind
        );
    }

    #[test]
    fn a_bounded_comparison_discloses_the_lower_bound() {
        let (_dir, project) = indexed_git_project(&[("src/a.rs", "fn a() {}")]);
        let server = server(true);
        let root = crate::evidence_root(Path::new(&project)).unwrap();
        let db_path = crate::db_path(&root);
        let generation = server.index_generation(&root, &db_path);
        let mut drift = drift_behind(Some(0), true);
        drift.stored_sha = Some(git(&root, &["rev-parse", "HEAD"]));
        server.state.index_facts.put(
            &root,
            IndexFacts {
                generation,
                head: drift.stored_sha.as_deref().map(short_sha),
                structural: structural_from_drift(&drift),
                files_behind: drift.indexed_files_behind,
                files_behind_bounded: drift.indexed_files_behind_bounded,
                semantic: None,
                computed_at: Instant::now(),
            },
        );

        let out = enveloped(
            &server,
            "find_symbol",
            &project,
            json!({"results": [{"line": 1}]}),
        );

        assert_eq!(out["index"]["structural"], "behind", "{out}");
        assert_eq!(out["index"]["files_behind_bounded"], true, "{out}");
        assert!(
            out["index"].get("files_behind").is_none(),
            "a zero count is not emitted: {out}"
        );
    }

    fn server(envelope_enabled: bool) -> CodeSageServer {
        let mut state = CodeSageServerState::new();
        state.envelope_enabled = envelope_enabled;
        CodeSageServer::with_state(Arc::new(state))
    }

    fn enveloped(server: &CodeSageServer, tool: &str, project: &str, payload: Value) -> Value {
        let arguments = json!({"project": project}).as_object().cloned().unwrap();
        let result = server.annotate_envelope(
            render_with_kind(Ok(payload), tool),
            tool,
            &arguments,
            Duration::from_millis(11),
        );
        result.structured_content.unwrap()
    }

    #[test]
    fn a_fresh_exact_response_adds_only_tool_generation_and_cost() {
        let (_dir, project) = indexed_project(&[("src/a.rs", "fn a() {}")]);
        let srv = server(true);
        let payload = json!({"results": [{"file_path": "src/a.rs", "line": 1}]});
        let before = serde_json::to_vec(&payload).unwrap().len();
        let out = enveloped(&srv, "find_symbol", &project, payload);

        assert_eq!(out["tool"], "find_symbol");
        assert!(out["index"]["generation"].is_u64());
        assert!(out["index"].get("structural").is_none(), "{out}");
        assert!(out["index"].get("dirty_paths").is_none(), "{out}");
        assert!(out.get("completeness").is_none(), "{out}");
        assert!(out.get("target").is_none(), "{out}");
        assert_eq!(out["cost"]["ms"], 11);
        assert!(out["cost"]["bytes"].as_u64().unwrap() > 0);

        let mut keys: Vec<&str> = out
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(keys, vec!["cost", "index", "results", "tool"]);
        let after = serde_json::to_vec(&out).unwrap().len();
        assert!(
            after - before < 120,
            "envelope added {} bytes over {before}",
            after - before
        );
    }

    #[test]
    fn legacy_mode_suppresses_every_envelope_key() {
        let (_dir, project) = indexed_project(&[("src/a.rs", "fn a() {}")]);
        let payload = json!({"results": [], "counts_floor": true, "_meta": {"truncated": true}});
        let out = enveloped(&server(false), "find_references", &project, payload.clone());
        for key in ["tool", "index", "target", "completeness", "cost"] {
            assert!(
                out.get(key).is_none(),
                "`{key}` survived legacy mode: {out}"
            );
        }
        assert_eq!(out["counts_floor"], true);

        let on = enveloped(&server(true), "find_references", &project, payload);
        assert_eq!(on["completeness"]["kind"], "truncated");
    }

    #[test]
    fn internal_tools_keep_their_raw_payload() {
        let (_dir, project) = indexed_project(&[("src/a.rs", "fn a() {}")]);
        for tool in ["embed_texts", "rerank_pairs"] {
            let out = enveloped(&server(true), tool, &project, json!({"scores": [0.5]}));
            assert!(out.get("tool").is_none(), "{tool} was enveloped: {out}");
            assert!(out.get("cost").is_none(), "{tool} was enveloped: {out}");
        }
    }

    #[test]
    fn edit_check_carries_the_index_block() {
        let (_dir, project) = indexed_project(&[("src/a.rs", "fn a() {}")]);
        let out = enveloped(
            &server(true),
            "edit_check",
            &project,
            json!({"file_path": "src/a.rs", "symbol_name": "a", "callers": []}),
        );
        assert_eq!(out["tool"], "edit_check");
        assert!(out["index"]["generation"].is_u64(), "{out}");
    }

    #[test]
    fn a_project_without_an_index_still_reports_tool_and_cost() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir
            .path()
            .canonicalize()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        let out = enveloped(
            &server(true),
            "edit_check",
            &project,
            json!({"found": true}),
        );
        assert_eq!(out["tool"], "edit_check");
        assert!(out.get("index").is_none(), "{out}");
        assert!(out["cost"]["bytes"].as_u64().is_some());
    }

    #[test]
    fn a_changed_file_becomes_a_dirty_path_and_marks_the_index_dirty() {
        let (dir, project) = indexed_project(&[("src/a.rs", "fn a() {}")]);
        std::fs::write(dir.path().join("src/a.rs"), "fn a() { edited() }").unwrap();
        let srv = server(true);
        // `annotate_staleness` is what populates `_meta.stale_files`; the
        // envelope promotes it to `index.dirty_paths`.
        let rendered = srv.annotate_staleness(
            &project,
            render_with_kind(
                Ok(json!({"results": [{"file_path": "src/a.rs"}]})),
                "search",
            ),
        );
        let arguments = json!({"project": project}).as_object().cloned().unwrap();
        let out = srv
            .annotate_envelope(rendered, "search", &arguments, Duration::from_millis(1))
            .structured_content
            .unwrap();
        assert_eq!(out["index"]["dirty_paths"], json!(["src/a.rs"]));
        assert_eq!(out["index"]["structural"], "dirty");
    }

    #[test]
    fn handle_free_path_fields_and_handles_both_reach_staleness() {
        let (dir, project) = indexed_project(&[
            ("src/entry.rs", "fn main() {}"),
            ("tests/reach.rs", "fn t() {}"),
            ("src/coupled.rs", "fn c() {}"),
        ]);
        for rel in ["src/entry.rs", "tests/reach.rs", "src/coupled.rs"] {
            std::fs::write(dir.path().join(rel), "// edited\n").unwrap();
        }
        let srv = server(true);
        // `entry_path` (project_overview) and `via` (recommend_tests) carry no
        // handle; `top_coupled[].file` carries one.
        let payload = json!({
            "entrypoints": [{"entry_path": "src/entry.rs", "feature_id": "feat_0123456789abcdef"}],
            "reachable": [{"path": "tests/other.rs", "via": "tests/reach.rs"}],
            "top_coupled": [{"handle": "file:src/coupled.rs"}],
            "snapshot_path": dir.path().join(".codesage/sessions/default.json").to_string_lossy(),
        });
        let out = srv
            .annotate_staleness(&project, render_with_kind(Ok(payload), "project_overview"))
            .structured_content
            .unwrap();
        let stale = out["_meta"]["stale_files"].as_array().unwrap();
        let stale: Vec<&str> = stale.iter().filter_map(Value::as_str).collect();
        assert!(stale.contains(&"src/entry.rs"), "{stale:?}");
        assert!(stale.contains(&"tests/reach.rs"), "{stale:?}");
        assert!(stale.contains(&"src/coupled.rs"), "{stale:?}");
    }

    #[test]
    fn an_ambiguous_result_mirrors_onto_the_target_block() {
        let (_dir, project) = indexed_project(&[("src/a.rs", "fn a() {}")]);
        let out = enveloped(
            &server(true),
            "find_references",
            &project,
            json!({"results": [], "counts_floor": true, "ambiguous": true, "definition_count": 3}),
        );
        assert_eq!(
            out["target"],
            json!({"ambiguous": true, "candidates_total": 3})
        );
        assert_eq!(out["completeness"]["kind"], "floor");
    }

    #[test]
    fn an_envelope_key_already_owned_by_a_payload_is_never_overwritten() {
        let (_dir, project) = indexed_project(&[("src/a.rs", "fn a() {}")]);
        let out = enveloped(
            &server(true),
            "search",
            &project,
            json!({"tool": "payload owns this", "results": []}),
        );
        assert_eq!(out["tool"], "payload owns this");
    }

    #[test]
    fn the_text_block_clients_read_carries_the_envelope() {
        let (_dir, project) = indexed_project(&[("src/a.rs", "fn a() {}")]);
        let arguments = json!({"project": project}).as_object().cloned().unwrap();
        let result = server(true).annotate_envelope(
            render_with_kind(Ok(json!({"results": []})), "search"),
            "search",
            &arguments,
            Duration::from_millis(3),
        );
        let text = &result.content.last().unwrap().as_text().unwrap().text;
        let parsed: Value = serde_json::from_str(text).unwrap();
        assert_eq!(parsed["tool"], "search");
        assert_eq!(parsed["cost"]["ms"], 3);
    }

    #[test]
    fn read_only_tools_populate_index_facts_cache_without_calling_search() {
        let (_dir, project) = indexed_git_project(&[("src/a.rs", "fn a() {}")]);
        let srv = server(true);
        let root = crate::evidence_root(Path::new(&project)).unwrap();
        let db_path = crate::db_path(&root);
        let generation = srv.index_generation(&root, &db_path);
        assert!(
            srv.state.index_facts.get(&root, generation).is_none(),
            "cache starts empty before any tool runs"
        );

        let out = enveloped(
            &srv,
            "find_symbol",
            &project,
            json!({"results": [{"file_path": "src/a.rs", "line": 1}]}),
        );
        assert_eq!(out["tool"], "find_symbol");
        assert!(out["index"]["generation"].is_u64(), "{out}");
        assert!(
            srv.state.index_facts.get(&root, generation).is_some(),
            "read-only tool `find_symbol` must populate IndexFactsCache on first call"
        );
    }

    #[test]
    fn read_only_unknown_semantic_does_not_poison_index_facts_cache() {
        let (dir, project) = indexed_project(&[("src/a.rs", "fn a() {}")]);
        let root = crate::evidence_root(Path::new(&project)).unwrap();
        let db_path = crate::db_path(&root);
        // Drop `semantic_models` and create a legacy chunk table so read-only
        // `open_read_only_for_existing_model` errors and reports `semantic = "unknown"`.
        let db = codesage_storage::Database::open_for_model(
            &db_path,
            &codesage_embed::config::EmbeddingConfig::default().model,
            4,
        )
        .unwrap();
        db.insert_chunks("src/a.rs", "rust", &[("fn a() {}", 1, 1, &[0.25; 4])])
            .unwrap();
        db.execute_raw_for_tests("DROP TABLE semantic_models;")
            .unwrap();
        drop(db);
        let _ = dir;

        let srv = server(true);
        let generation = srv.index_generation(&root, &db_path);
        let out = enveloped(
            &srv,
            "find_symbol",
            &project,
            json!({"results": [{"file_path": "src/a.rs", "line": 1}]}),
        );
        assert_eq!(out["index"]["semantic"], "unknown", "{out}");
        assert!(
            srv.state.index_facts.get(&root, generation).is_none(),
            "read-only `unknown` semantic state must not poison IndexFactsCache for later `search`"
        );
    }

    #[test]
    fn missing_generation_put_and_get_guards_are_independent() {
        let (_dir, project) = indexed_git_project(&[("src/a.rs", "fn a() {}")]);
        let root = crate::evidence_root(Path::new(&project)).unwrap();
        let db_path = crate::db_path(&root);
        let srv = server(true);

        // Insertion guard tested directly against the backing map so `get` cannot mask it.
        srv.state.index_facts.put(
            &root,
            IndexFacts {
                generation: None,
                head: None,
                structural: Structural::Fresh,
                files_behind: None,
                files_behind_bounded: false,
                semantic: None,
                computed_at: Instant::now(),
            },
        );
        assert!(
            srv.state.index_facts.entries.lock().is_empty(),
            "put must refuse to store entries with generation = None"
        );

        let _ = srv.index_facts(&root, &db_path, &GenerationProbeResult::Unavailable, true);
        let _ = srv.index_facts(&root, &db_path, &GenerationProbeResult::Unavailable, false);
        assert!(
            srv.state.index_facts.entries.lock().is_empty(),
            "index_facts without a concrete generation must never insert into the cache"
        );

        // Lookup guard tested independently by pre-seeding a `generation: None` entry directly
        // into the backing map so `put` cannot mask `get`.
        srv.state.index_facts.entries.lock().insert(
            root.clone(),
            IndexFacts {
                generation: None,
                head: None,
                structural: Structural::Fresh,
                files_behind: None,
                files_behind_bounded: false,
                semantic: None,
                computed_at: Instant::now(),
            },
        );
        assert!(
            srv.state.index_facts.get(&root, None).is_none(),
            "get(None) must never match even if a None-generation entry exists"
        );
    }

    #[test]
    fn malformed_config_reports_unknown_semantic_and_is_not_cached() {
        const BODY: &str = "fn a() {}";
        let (_dir, project) = indexed_project(&[("src/a.rs", BODY)]);
        let root = crate::evidence_root(Path::new(&project)).unwrap();
        let db_path = crate::db_path(&root);
        // Populate the default model so ignoring `embedding_config_error` would falsely
        // report fresh coverage for the fallback default model.
        let default_model = codesage_embed::config::EmbeddingConfig::default().model;
        let populated = Database::open_for_model(&db_path, &default_model, 4).unwrap();
        populated
            .upsert_semantic_file_hash(
                "src/a.rs",
                &codesage_parser::discover::content_hash(BODY.as_bytes()),
            )
            .unwrap();
        drop(populated);
        std::fs::write(root.join(".codesage/config.toml"), "[embedding\nbroken = ").unwrap();

        let srv = server(true);
        let generation = srv.index_generation(&root, &db_path);
        assert!(generation.is_some());

        let out = enveloped(&srv, "find_symbol", &project, json!({"results": []}));
        assert_eq!(
            out["index"]["semantic"], "unknown",
            "malformed config.toml must report unknown semantic state, not fallback model coverage: {out}"
        );
        assert!(
            srv.state.index_facts.get(&root, generation).is_none(),
            "malformed-config unknown semantic state must not be cached"
        );

        // Empty index (0 files) must still check malformed config before the zero-file shortcut.
        let (_empty_dir, empty_project) = indexed_project(&[]);
        let empty_root = crate::evidence_root(Path::new(&empty_project)).unwrap();
        let empty_db_path = crate::db_path(&empty_root);
        std::fs::write(
            empty_root.join(".codesage/config.toml"),
            "[embedding\nbroken = ",
        )
        .unwrap();

        let empty_srv = server(true);
        let empty_gen = empty_srv.index_generation(&empty_root, &empty_db_path);
        assert!(empty_gen.is_some());

        let empty_out = enveloped(
            &empty_srv,
            "find_symbol",
            &empty_project,
            json!({"results": []}),
        );
        assert_eq!(
            empty_out["index"]["semantic"], "unknown",
            "empty index with malformed config.toml must report unknown semantic state: {empty_out}"
        );
        assert!(
            empty_srv
                .state
                .index_facts
                .get(&empty_root, empty_gen)
                .is_none(),
            "empty index with malformed config.toml must not be cached"
        );
    }

    #[test]
    fn index_facts_uses_single_config_snapshot_and_verifies_db_generation_before_caching() {
        const BODY: &str = "fn a() {}";
        let (_dir, project) = indexed_project(&[("src/a.rs", BODY)]);
        let root = crate::evidence_root(Path::new(&project)).unwrap();
        let db_path = crate::db_path(&root);
        let config_path = root.join(".codesage/config.toml");

        // Model A is fully embedded (semantic = None); Model B has no semantic coverage ("none").
        let model_a = "codesage-test/model-a";
        let model_b = "codesage-test/model-b";
        let db_a = Database::open_for_model(&db_path, model_a, 4).unwrap();
        db_a.upsert_semantic_file_hash(
            "src/a.rs",
            &codesage_parser::discover::content_hash(BODY.as_bytes()),
        )
        .unwrap();
        drop(db_a);
        std::fs::write(
            &config_path,
            format!("[embedding]\nmodel = {model_a:?}\ndevice = \"cpu\"\n"),
        )
        .unwrap();

        // Case 1: Config changes A -> B right after the generation probe. Measurement must
        // parse the probed snapshot (Model A -> fresh `None`, NOT Model B's `"none"`), and
        // post-measurement generation verification must reject caching the now-stale snapshot.
        let srv = server(true);
        let probe_a = srv.index_generation_with_config(&root, &db_path);
        assert!(matches!(probe_a, GenerationProbeResult::Available(_, _)));
        let facts = srv.index_facts_with_hooks(
            &root,
            &db_path,
            &probe_a,
            true,
            || {
                std::fs::write(
                    &config_path,
                    format!("[embedding]\nmodel = {model_b:?}\ndevice = \"cpu\"\n"),
                )
                .unwrap();
            },
            || {},
            || {},
            || {},
        );
        assert_eq!(
            facts.semantic, None,
            "measurement must use the probed config snapshot (Model A), not re-read Model B"
        );
        assert_eq!(
            facts.generation, None,
            "failed post-measurement verification must omit the stale generation"
        );
        assert!(
            srv.state.index_facts.entries.lock().is_empty(),
            "config change after generation probe must prevent caching"
        );

        // Restore Model A and verify an uncontended probe caches cleanly.
        std::fs::write(
            &config_path,
            format!("[embedding]\nmodel = {model_a:?}\ndevice = \"cpu\"\n"),
        )
        .unwrap();
        let probe_stable = srv.index_generation_with_config(&root, &db_path);
        let stable_gen_id = match &probe_stable {
            GenerationProbeResult::Available(g, _) => g.id(),
            _ => panic!("expected available generation probe"),
        };
        let stable_facts = srv.index_facts(&root, &db_path, &probe_stable, true);
        assert_eq!(stable_facts.semantic, None);
        assert_eq!(stable_facts.generation, Some(stable_gen_id));
        assert!(
            srv.state
                .index_facts
                .get(&root, Some(stable_gen_id))
                .is_some(),
            "matching post-measurement generation must populate the cache"
        );

        // Case 2: DB mutates right after the generation probe (advancing `PRAGMA data_version`).
        // Post-measurement generation check must refuse to poison the cache.
        let srv2 = server(true);
        let probe_before_db_write = srv2.index_generation_with_config(&root, &db_path);
        assert!(matches!(
            probe_before_db_write,
            GenerationProbeResult::Available(_, _)
        ));
        let facts_after_write = srv2.index_facts_with_hooks(
            &root,
            &db_path,
            &probe_before_db_write,
            true,
            || {
                let writer = Database::open_existing(&db_path).unwrap();
                writer
                    .upsert_file(&codesage_protocol::FileInfo {
                        path: "src/b.rs".to_string(),
                        language: codesage_protocol::Language::Rust,
                        content_hash: "deadbeef".to_string(),
                        is_test: false,
                    })
                    .unwrap();
            },
            || {},
            || {},
            || {},
        );
        assert_eq!(facts_after_write.generation, None);
        assert!(
            srv2.state.index_facts.entries.lock().is_empty(),
            "DB write after generation probe must prevent caching under the stale generation"
        );
    }

    #[cfg(unix)]
    #[test]
    fn index_facts_rejects_db_and_scoped_handle_aba_swaps_independently() {
        const BODY: &str = "fn a() {}";

        // Subtest 1: `db` handle ONLY (`model = ""` -> `ConfiguredModel::None`, so `scoped`
        // is never opened). Swap A -> B before `db` opens and restore B -> A before final
        // verification. Only `db`'s open-handle `(dev, ino)` can catch this.
        {
            let (_dir, project) = indexed_project(&[("src/a.rs", BODY)]);
            let root = crate::evidence_root(Path::new(&project)).unwrap();
            let db_path = crate::db_path(&root);
            let config_path = root.join(".codesage/config.toml");
            std::fs::write(
                &config_path,
                "[embedding]\nmodel = \"\"\ndevice = \"cpu\"\n",
            )
            .unwrap();

            let db_a = Database::open_for_model(&db_path, "codesage-test/any", 4).unwrap();
            db_a.insert_chunks("src/a.rs", "rust", &[("fn a() {}", 1, 1, &[0.25; 4])])
                .unwrap();
            drop(db_a);

            let db_b_path = root.join(".codesage/index-b.db");
            let db_saved_a = root.join(".codesage/index-a-saved.db");
            let db_b = Database::open(&db_b_path).unwrap();
            db_b.upsert_file(&codesage_protocol::FileInfo {
                path: "src/a.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: codesage_parser::discover::content_hash(BODY.as_bytes()),
                is_test: false,
            })
            .unwrap();
            drop(db_b);

            let srv = server(true);
            let probe_a = srv.index_generation_with_config(&root, &db_path);
            assert!(matches!(probe_a, GenerationProbeResult::Available(_, _)));
            let facts = srv.index_facts_with_hooks(
                &root,
                &db_path,
                &probe_a,
                true,
                || {
                    std::fs::rename(&db_path, &db_saved_a).unwrap();
                    std::fs::rename(&db_b_path, &db_path).unwrap();
                },
                || {},
                || {},
                || {
                    std::fs::rename(&db_path, &db_b_path).unwrap();
                    std::fs::rename(&db_saved_a, &db_path).unwrap();
                },
            );
            assert_eq!(facts.semantic, Some("none"));
            assert_eq!(
                facts.generation, None,
                "db-only A -> B -> A swap must omit the stale generation"
            );
            assert!(
                srv.state.index_facts.entries.lock().is_empty(),
                "db-only A -> B -> A swap must never cache B's facts under A"
            );
        }

        // Subtest 2: `scoped` handle ONLY (`db` genuinely opens A!). Swap A -> B right before
        // `scoped` opens, and restore B -> A immediately after `scoped` reads BEFORE `scoped`
        // is attested. Now `db` holds A, `db_path` is A, and the final probe sees A — only
        // `scoped`'s own open-fd `(dev, ino)` can catch that `scoped` measured B.
        {
            let (_dir, project) = indexed_project(&[("src/a.rs", BODY)]);
            let root = crate::evidence_root(Path::new(&project)).unwrap();
            let db_path = crate::db_path(&root);
            let config_path = root.join(".codesage/config.toml");
            let model = "codesage-test/aba-model";
            std::fs::write(
                &config_path,
                format!("[embedding]\nmodel = {model:?}\ndevice = \"cpu\"\n"),
            )
            .unwrap();

            let db_a = Database::open_for_model(&db_path, model, 4).unwrap();
            db_a.upsert_semantic_file_hash(
                "src/a.rs",
                &codesage_parser::discover::content_hash(BODY.as_bytes()),
            )
            .unwrap();
            drop(db_a);

            let db_b_path = root.join(".codesage/index-b.db");
            let db_saved_a = root.join(".codesage/index-a-saved.db");
            let db_b = Database::open(&db_b_path).unwrap();
            db_b.upsert_file(&codesage_protocol::FileInfo {
                path: "src/a.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: codesage_parser::discover::content_hash(BODY.as_bytes()),
                is_test: false,
            })
            .unwrap();
            drop(db_b);

            let srv = server(true);
            let probe_a = srv.index_generation_with_config(&root, &db_path);
            assert!(matches!(probe_a, GenerationProbeResult::Available(_, _)));
            let facts = srv.index_facts_with_hooks(
                &root,
                &db_path,
                &probe_a,
                true,
                || {},
                || {
                    std::fs::rename(&db_path, &db_saved_a).unwrap();
                    std::fs::rename(&db_b_path, &db_path).unwrap();
                },
                || {
                    std::fs::rename(&db_path, &db_b_path).unwrap();
                    std::fs::rename(&db_saved_a, &db_path).unwrap();
                },
                || {},
            );
            assert_eq!(facts.semantic, Some("none"));
            assert_eq!(
                facts.generation, None,
                "scoped-only A -> B -> A swap must omit the stale generation even when db holds A"
            );
            assert!(
                srv.state.index_facts.entries.lock().is_empty(),
                "scoped-only A -> B -> A swap must never cache B's facts under A"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlink_config_reports_unknown_semantic_and_is_not_cached() {
        const BODY: &str = "fn a() {}";
        let (dir, project) = indexed_project(&[("src/a.rs", BODY)]);
        let root = crate::evidence_root(Path::new(&project)).unwrap();
        let db_path = crate::db_path(&root);
        let config_path = root.join(".codesage/config.toml");
        let default_model = codesage_embed::config::EmbeddingConfig::default().model;
        let populated = Database::open_for_model(&db_path, &default_model, 4).unwrap();
        populated
            .upsert_semantic_file_hash(
                "src/a.rs",
                &codesage_parser::discover::content_hash(BODY.as_bytes()),
            )
            .unwrap();
        drop(populated);

        // Warm BOTH `ProjectCache` and `IndexFactsCache` while `config.toml` is absent,
        // so a subsequent dangling symlink cannot be masked by cached missing-config defaults.
        let srv = server(true);
        let _ = srv.resolve_project_inner(&project).unwrap();
        let warm_out = enveloped(&srv, "find_symbol", &project, json!({"results": []}));
        assert!(
            warm_out["index"].get("semantic").is_none(),
            "missing config.toml should report fresh default coverage: {warm_out}"
        );
        assert!(
            warm_out["index"].get("generation").is_some(),
            "warm call must record generation: {warm_out}"
        );
        assert!(
            !srv.state.index_facts.entries.lock().is_empty(),
            "IndexFactsCache must be warm before planting symlinks"
        );

        // Case 1: dangling symlink planted over a previously missing `config.toml`
        // must defeat BOTH warm `ProjectCache` and warm `IndexFactsCache`.
        std::os::unix::fs::symlink(dir.path().join("missing-config.toml"), &config_path).unwrap();
        let out_dangling = enveloped(&srv, "find_symbol", &project, json!({"results": []}));
        assert_eq!(
            out_dangling["index"]["semantic"], "unknown",
            "dangling symlink after warm cache must report unknown semantic state: {out_dangling}"
        );
        assert!(
            out_dangling["index"].get("generation").is_none(),
            "dangling symlink config.toml must not emit a generation: {out_dangling}"
        );

        // Case 2: symlink pointing to a valid config file outside `.codesage/`.
        std::fs::remove_file(&config_path).unwrap();
        let target = dir.path().join("external-config.toml");
        std::fs::write(
            &target,
            format!("[embedding]\nmodel = {default_model:?}\ndevice = \"cpu\"\n"),
        )
        .unwrap();
        std::os::unix::fs::symlink(&target, &config_path).unwrap();

        let out_valid_link = enveloped(&srv, "find_symbol", &project, json!({"results": []}));
        assert_eq!(
            out_valid_link["index"]["semantic"], "unknown",
            "valid-target symlink config.toml must report unknown semantic state: {out_valid_link}"
        );
        assert!(
            out_valid_link["index"].get("generation").is_none(),
            "rejected symlink config.toml must not emit a generation: {out_valid_link}"
        );

        // Case 3: rejected config symlink alongside an unreadable DB must STILL report
        // `semantic = "unknown"` even when `Database::open_read_only` fails.
        std::fs::remove_file(&db_path).unwrap();
        std::fs::write(&db_path, b"not-a-sqlite-database").unwrap();
        assert!(
            Database::open_read_only(&db_path).is_err(),
            "test precondition: DB open must fail on corrupt/unreadable index.db"
        );

        let out_valid_unreadable = enveloped(&srv, "find_symbol", &project, json!({"results": []}));
        assert_eq!(
            out_valid_unreadable["index"]["semantic"], "unknown",
            "valid-target config symlink with unreadable DB must still report unknown semantic: {out_valid_unreadable}"
        );
        assert!(
            out_valid_unreadable["index"].get("generation").is_none(),
            "rejected config symlink with unreadable DB must omit generation: {out_valid_unreadable}"
        );

        std::fs::remove_file(&config_path).unwrap();
        std::os::unix::fs::symlink(dir.path().join("missing-config.toml"), &config_path).unwrap();
        let out_dangling_unreadable =
            enveloped(&srv, "find_symbol", &project, json!({"results": []}));
        assert_eq!(
            out_dangling_unreadable["index"]["semantic"], "unknown",
            "dangling config symlink with unreadable DB must still report unknown semantic: {out_dangling_unreadable}"
        );
        assert!(
            out_dangling_unreadable["index"].get("generation").is_none(),
            "dangling config symlink with unreadable DB must omit generation: {out_dangling_unreadable}"
        );
        assert!(
            srv.state.index_facts.entries.lock().len() <= 1,
            "rejected config symlink responses must never overwrite or add cache entries"
        );
    }

    #[test]
    fn file_count_error_reports_unknown_semantic_and_is_not_cached() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let codesage = root.join(".codesage");
        std::fs::create_dir_all(&codesage).unwrap();
        let db_path = codesage.join("index.db");
        // Valid empty SQLite database: open_read_only and generation probe succeed,
        // while `db.file_count()` fails with `no such table: files`.
        std::fs::write(&db_path, b"").unwrap();
        let project = root.to_str().unwrap().to_owned();

        let srv = server(true);
        let generation = srv.index_generation(&root, &db_path);
        assert!(
            generation.is_some(),
            "empty SQLite file still probes generation"
        );

        let out = enveloped(&srv, "find_symbol", &project, json!({"results": []}));
        assert_eq!(
            out["index"]["semantic"], "unknown",
            "file_count failure must surface as unknown rather than fresh: {out}"
        );
        assert!(
            srv.state.index_facts.get(&root, generation).is_none(),
            "failed file_count measurement must not be cached"
        );
    }
}
