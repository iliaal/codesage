use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::Read;
use std::path::{Component, Path};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use codesage_protocol::work::{StopReason, WorkControl, answer_budget};
use codesage_protocol::{
    DescribeCard, DescribeCost, DescribeDetail, DescribeExpansion, DescribeIncomplete,
    DescribeResult, DescribeSection, FeatureFileRole, FeatureRecord, FileCategory, Handle,
    ReferenceKind, Symbol, TargetKind,
};
use codesage_storage::Database;
use serde_json::{Value, json};

use crate::CompleteRiskRanking;
use crate::git_history::{RiskRequestScope, assess_risk_with_scope};
use crate::impact::WalkCache;
use crate::resolver::{ResolveOptions, TargetError, require_one, resolve_symbols};

fn raw_file_expansion_target(path: &str) -> String {
    let trimmed = path.trim();
    let needs_escape = !path.starts_with('/')
        && !path.starts_with("./")
        && (Handle::parse(path).is_some()
            || Handle::parse(trimmed).is_some()
            || trimmed.starts_with("route:")
            || trimmed.starts_with("cmd:"));
    if needs_escape {
        format!("./{path}")
    } else {
        path.to_string()
    }
}

fn file_expansion_target(path: &str) -> String {
    Handle::file(path)
        .map(|h| h.to_string())
        .unwrap_or_else(|| raw_file_expansion_target(path))
}

const MAX_READ: u64 = 10 * 1024 * 1024;
const SECTION_BUDGET: Duration = Duration::from_millis(500);
const RISK_BUDGET: Duration = Duration::from_millis(250);
const MAX_FINDINGS: usize = 4_096;

#[derive(Debug, Clone)]
pub struct DescribeOptions {
    pub detail: DescribeDetail,
    pub sections: Option<Vec<String>>,
    pub section_budget: Duration,
    pub risk_budget: Duration,
}

impl Default for DescribeOptions {
    fn default() -> Self {
        Self {
            detail: DescribeDetail::Compact,
            sections: None,
            section_budget: answer_budget(SECTION_BUDGET),
            risk_budget: answer_budget(RISK_BUDGET),
        }
    }
}

#[derive(Debug)]
pub struct DescribeParameterError(pub String);

impl std::fmt::Display for DescribeParameterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DescribeParameterError {}

fn row_limit(detail: DescribeDetail) -> usize {
    match detail {
        DescribeDetail::Compact => 1,
        DescribeDetail::Standard => 5,
        DescribeDetail::Full => 100,
    }
}

pub fn describe(
    root: &Path,
    db: &Database,
    target: &str,
    options: &DescribeOptions,
) -> Result<DescribeResult> {
    describe_with_ranking(root, db, target, options, None)
}

pub fn describe_with_ranking(
    root: &Path,
    db: &Database,
    target: &str,
    options: &DescribeOptions,
    ranking: Option<&CompleteRiskRanking>,
) -> Result<DescribeResult> {
    let started = Instant::now();
    codesage_protocol::work::checkpoint()?;
    let (resolution, resolved_symbols) = resolve_symbols(db, target, ResolveOptions::default())?;
    let mut result = DescribeResult {
        card: None,
        target: None,
        cost: DescribeCost {
            ms: 0,
            bytes: 0,
            detail: options.detail,
        },
    };
    if resolution.ambiguous && !resolution.guessed() {
        result.target = Some(resolution);
    } else {
        let resolved = require_one(&resolution)?;
        let mut handle = resolved.handle.clone();
        let kind = match resolution.kind {
            TargetKind::Route | TargetKind::Command => TargetKind::Feature,
            kind => kind,
        };
        let names: &[&str] = match kind {
            TargetKind::File => &[
                "identity",
                "symbols",
                "public_api",
                "dependencies",
                "features",
                "risk",
                "coupling",
                "tests",
                "boundaries",
                "findings",
            ],
            TargetKind::Symbol => &[
                "identity",
                "references",
                "callees",
                "clones",
                "features",
                "hotness",
                "cycles",
            ],
            TargetKind::Feature => &["identity", "risk", "tests", "boundaries", "findings"],
            TargetKind::Dir => &["module_map", "fan_in", "features", "risk"],
            _ => {
                return Err(TargetError::Unsupported {
                    input: target.to_string(),
                    kind,
                    accepted: "a file, symbol, feature, or directory",
                }
                .into());
            }
        };
        if let Some(requested) = &options.sections {
            for name in requested {
                if !names.contains(&name.as_str()) {
                    return Err(DescribeParameterError(format!(
                        "describe: section {name:?} is not available for {kind:?}; choose {}",
                        names.join(", ")
                    ))
                    .into());
                }
            }
        }
        let expansion_target = if !handle.is_empty() {
            handle.clone()
        } else if let Some(path) = resolved.path.as_deref() {
            file_expansion_target(path)
        } else {
            target.to_string()
        };
        let mut builder = Builder {
            root,
            db,
            options,
            ranking,
            input_target: target,
            handle: expansion_target,
            cache: WalkCache::default(),
            sections: BTreeMap::new(),
        };
        match kind {
            TargetKind::File => {
                let path = match Handle::parse(&handle) {
                    Some(Handle::File { path }) => path,
                    _ => resolved
                        .path
                        .clone()
                        .context("resolved file is missing its path")?,
                };
                builder.file(&path)?;
            }
            TargetKind::Symbol => {
                if let [only] = resolved_symbols.as_slice() {
                    handle = builder.symbol(only)?.unwrap_or_default();
                } else {
                    let Some(Handle::Symbol {
                        path,
                        qualified: name,
                        line,
                    }) = Handle::parse(&handle)
                    else {
                        anyhow::bail!("resolver emitted an invalid symbol handle");
                    };
                    let symbols = db.symbols_for_file(&path)?;
                    let symbol = symbols
                        .into_iter()
                        .find(|s| {
                            s.qualified_name == name && line.is_none_or(|l| s.line_start == l)
                        })
                        .context("resolved definition is missing from the read snapshot")?;
                    handle = builder.symbol(&symbol)?.unwrap_or_default();
                }
            }
            TargetKind::Feature => {
                let feature = db
                    .load_feature(&handle)?
                    .context("resolved feature is missing from the read snapshot")?;
                builder.feature(&feature)?;
            }
            TargetKind::Dir => {
                let Some(Handle::Dir { path }) = Handle::parse(&handle) else {
                    anyhow::bail!("resolver emitted an invalid directory handle");
                };
                builder.directory(&path)?;
            }
            _ => unreachable!("unsupported kinds were refused before card construction"),
        }
        result.card = Some(DescribeCard {
            handle,
            kind,
            sections: builder.sections,
        });
    }
    result.cost.ms = started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
    for _ in 0..4 {
        let bytes = serde_json::to_vec(&result)?.len();
        if bytes == result.cost.bytes {
            break;
        }
        result.cost.bytes = bytes;
    }
    Ok(result)
}

fn same_line_handle_collisions(symbols: &[Symbol]) -> HashSet<(String, u32)> {
    let mut counts: HashMap<(String, u32), usize> = HashMap::new();
    for sym in symbols {
        if sym.overloaded {
            let qualified = if sym.qualified_name.is_empty() {
                sym.name.clone()
            } else {
                sym.qualified_name.clone()
            };
            *counts.entry((qualified, sym.line_start)).or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .filter_map(|(key, count)| (count > 1).then_some(key))
        .collect()
}

fn unique_symbol_handle(sym: &Symbol, collisions: &HashSet<(String, u32)>) -> Option<String> {
    let handle = sym.try_handle()?.to_string();
    if sym.overloaded {
        let qualified = if sym.qualified_name.is_empty() {
            sym.name.clone()
        } else {
            sym.qualified_name.clone()
        };
        if collisions.contains(&(qualified, sym.line_start)) {
            return None;
        }
    }
    Some(handle)
}

#[derive(Clone, Copy)]
struct CallerSpan {
    line_start: u32,
    line_end: u32,
    col_start: u32,
    col_end: u32,
    same_line_collision: bool,
    overloaded: bool,
    qualified_idx: usize,
}

impl CallerSpan {
    fn resolution(self) -> CallerResolution {
        CallerResolution {
            line_start: self.line_start,
            line_end: self.line_end,
            span_col_start: self.col_start,
            span_col_end: self.col_end,
            col_start: self.same_line_collision.then_some(self.col_start),
            same_line_collision: self.same_line_collision,
            overloaded: self.overloaded,
            qualified_idx: self.qualified_idx,
        }
    }
}

struct CallerSpanGroup {
    /// Coordinate-compressed elementary segments for exact half-open
    /// `[(line_start, col_start), (line_end, col_end))` lookup matching
    /// `index::populate_from_symbol`, queried in strict O(log k).
    exact_segments: Vec<((u32, u32), Option<CallerResolution>)>,
    /// Line-only fallback segments `[line_start, line_end]` for synthetic
    /// symbol rows without column spans, queried in strict O(log k).
    line_segments: Vec<(u32, Option<CallerResolution>)>,
}

type SpanPriorityKey = ((u32, u32), std::cmp::Reverse<(u32, u32)>, usize);

impl CallerSpanGroup {
    fn from_spans(spans: Vec<CallerSpan>) -> Self {
        let mut exact_events: Vec<((u32, u32), bool, usize)> = Vec::with_capacity(spans.len() * 2);
        let mut line_events: Vec<(u32, bool, usize)> = Vec::with_capacity(spans.len() * 2);
        for (idx, span) in spans.iter().enumerate() {
            let start = (span.line_start, span.col_start);
            let end = (span.line_end, span.col_end);
            if start < end {
                exact_events.push((start, true, idx));
                exact_events.push((end, false, idx));
            }
            if span.line_start <= span.line_end {
                line_events.push((span.line_start, true, idx));
                if let Some(end_excl) = span.line_end.checked_add(1) {
                    line_events.push((end_excl, false, idx));
                }
            }
        }
        exact_events.sort_unstable_by_key(|&(pos, enter, idx)| (pos, enter, idx));
        let mut active: BTreeSet<SpanPriorityKey> = BTreeSet::new();
        let mut exact_segments: Vec<((u32, u32), Option<CallerResolution>)> = Vec::new();
        let mut i = 0;
        while i < exact_events.len() {
            let pos = exact_events[i].0;
            while i < exact_events.len() && exact_events[i].0 == pos {
                let (_, enter, idx) = exact_events[i];
                let span = spans[idx];
                let key = (
                    (span.line_start, span.col_start),
                    std::cmp::Reverse((span.line_end, span.col_end)),
                    idx,
                );
                if enter {
                    active.insert(key);
                } else {
                    active.remove(&key);
                }
                i += 1;
            }
            let top = active.last().map(|&(_, _, idx)| spans[idx].resolution());
            if exact_segments.last().map(|(_, v)| *v) != Some(top) {
                exact_segments.push((pos, top));
            }
        }

        line_events.sort_unstable_by_key(|&(line, enter, idx)| (line, enter, idx));
        let mut line_active: BTreeSet<SpanPriorityKey> = BTreeSet::new();
        let mut line_segments: Vec<(u32, Option<CallerResolution>)> = Vec::new();
        let mut j = 0;
        while j < line_events.len() {
            let line = line_events[j].0;
            while j < line_events.len() && line_events[j].0 == line {
                let (_, enter, idx) = line_events[j];
                let span = spans[idx];
                let key = (
                    (span.line_start, span.col_start),
                    std::cmp::Reverse((span.line_end, span.col_end)),
                    idx,
                );
                if enter {
                    line_active.insert(key);
                } else {
                    line_active.remove(&key);
                }
                j += 1;
            }
            let top = line_active
                .last()
                .map(|&(_, _, idx)| spans[idx].resolution());
            if line_segments.last().map(|(_, v)| *v) != Some(top) {
                line_segments.push((line, top));
            }
        }

        Self {
            exact_segments,
            line_segments,
        }
    }

    fn resolve_exact(&self, ref_line: u32, ref_col: u32) -> Option<CallerResolution> {
        let pos = (ref_line, ref_col);
        let exact_idx = self.exact_segments.partition_point(|(p, _)| *p <= pos);
        exact_idx
            .checked_sub(1)
            .and_then(|i| self.exact_segments[i].1)
    }

    fn resolve_line(&self, ref_line: u32) -> Option<CallerResolution> {
        let line_idx = self.line_segments.partition_point(|(l, _)| *l <= ref_line);
        line_idx
            .checked_sub(1)
            .and_then(|i| self.line_segments[i].1)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct CallerResolution {
    pub(crate) line_start: u32,
    line_end: u32,
    span_col_start: u32,
    span_col_end: u32,
    pub(crate) col_start: Option<u32>,
    pub(crate) same_line_collision: bool,
    pub(crate) overloaded: bool,
    qualified_idx: usize,
}

/// Per-file lookup of symbol spans so `describe` and `find_references` resolve
/// caller overloads in strict O(log k) while distinguishing same-line overloads
/// by half-open column span and never linking a legacy bare caller inside a
/// namespaced definition to an unrelated global namesake elsewhere in the file.
pub(crate) struct FileCallerIndex {
    qualified_names: Vec<String>,
    non_overloaded_qualified: HashMap<String, CallerSpanGroup>,
    overloaded_by_qualified: HashMap<String, CallerSpanGroup>,
    overloaded_by_bare: HashMap<String, CallerSpanGroup>,
    non_overloaded_by_bare: HashMap<String, CallerSpanGroup>,
}

impl FileCallerIndex {
    pub(crate) fn from_symbols(symbols: &[Symbol]) -> Self {
        let mut line_counts: HashMap<(&str, u32), usize> = HashMap::new();
        for sym in symbols {
            if sym.overloaded {
                let key_name = if sym.qualified_name.is_empty() {
                    sym.name.as_str()
                } else {
                    sym.qualified_name.as_str()
                };
                *line_counts.entry((key_name, sym.line_start)).or_insert(0) += 1;
            }
        }
        let mut qualified_names: Vec<String> = Vec::new();
        let mut qualified_ids: HashMap<String, usize> = HashMap::new();
        let mut raw_non_overloaded_qualified: HashMap<String, Vec<CallerSpan>> = HashMap::new();
        let mut raw_qualified: HashMap<String, Vec<CallerSpan>> = HashMap::new();
        let mut raw_bare: HashMap<String, Vec<CallerSpan>> = HashMap::new();
        let mut raw_non_overloaded_bare: HashMap<String, Vec<CallerSpan>> = HashMap::new();
        for sym in symbols {
            let key_name = if sym.qualified_name.is_empty() {
                sym.name.as_str()
            } else {
                sym.qualified_name.as_str()
            };
            let qualified_idx = if let Some(&idx) = qualified_ids.get(key_name) {
                idx
            } else {
                let idx = qualified_names.len();
                qualified_names.push(key_name.to_string());
                qualified_ids.insert(key_name.to_string(), idx);
                idx
            };
            let same_line_collision = sym.overloaded
                && line_counts
                    .get(&(key_name, sym.line_start))
                    .copied()
                    .unwrap_or(0)
                    > 1;
            let span = CallerSpan {
                line_start: sym.line_start,
                line_end: sym.line_end,
                col_start: sym.col_start,
                col_end: sym.col_end,
                same_line_collision,
                overloaded: sym.overloaded,
                qualified_idx,
            };
            if sym.overloaded {
                raw_qualified
                    .entry(key_name.to_string())
                    .or_default()
                    .push(span);
                if !sym.name.is_empty() && sym.name != key_name {
                    raw_bare.entry(sym.name.clone()).or_default().push(span);
                }
            } else {
                raw_non_overloaded_qualified
                    .entry(key_name.to_string())
                    .or_default()
                    .push(span);
                if !sym.name.is_empty() && sym.name != key_name {
                    raw_non_overloaded_bare
                        .entry(sym.name.clone())
                        .or_default()
                        .push(span);
                }
            }
        }
        let non_overloaded_qualified = raw_non_overloaded_qualified
            .into_iter()
            .map(|(name, spans)| (name, CallerSpanGroup::from_spans(spans)))
            .collect();
        let overloaded_by_qualified = raw_qualified
            .into_iter()
            .map(|(name, spans)| (name, CallerSpanGroup::from_spans(spans)))
            .collect();
        let overloaded_by_bare = raw_bare
            .into_iter()
            .map(|(name, spans)| (name, CallerSpanGroup::from_spans(spans)))
            .collect();
        let non_overloaded_by_bare = raw_non_overloaded_bare
            .into_iter()
            .map(|(name, spans)| (name, CallerSpanGroup::from_spans(spans)))
            .collect();
        Self {
            qualified_names,
            non_overloaded_qualified,
            overloaded_by_qualified,
            overloaded_by_bare,
            non_overloaded_by_bare,
        }
    }

    pub(crate) fn qualified_name(&self, hit: &CallerResolution) -> &str {
        &self.qualified_names[hit.qualified_idx]
    }

    pub(crate) fn resolve(
        &self,
        caller: &str,
        ref_line: u32,
        ref_col: u32,
    ) -> Option<CallerResolution> {
        let pick_innermost = |candidates: [Option<(CallerResolution, bool)>; 4]| {
            candidates
                .into_iter()
                .flatten()
                .max_by_key(|(hit, is_qualified)| {
                    (
                        (hit.line_start, hit.span_col_start),
                        std::cmp::Reverse((hit.line_end, hit.span_col_end)),
                        *is_qualified,
                    )
                })
        };

        // Pass 1: exact half-open `(line, col)` spans across every bucket, picking
        // the innermost enclosing span so a nested `Worker::run` inside global `run`
        // (or a same-line `ns::run` beside global `run`) beats the outer/earlier
        // global definition, with exact qualified matches breaking identical ties.
        if let Some((hit, is_qualified)) = pick_innermost([
            self.overloaded_by_qualified
                .get(caller)
                .and_then(|g| g.resolve_exact(ref_line, ref_col))
                .map(|h| (h, true)),
            self.non_overloaded_qualified
                .get(caller)
                .and_then(|g| g.resolve_exact(ref_line, ref_col))
                .map(|h| (h, true)),
            self.overloaded_by_bare
                .get(caller)
                .and_then(|g| g.resolve_exact(ref_line, ref_col))
                .map(|h| (h, false)),
            self.non_overloaded_by_bare
                .get(caller)
                .and_then(|g| g.resolve_exact(ref_line, ref_col))
                .map(|h| (h, false)),
        ]) {
            return (!is_qualified || hit.overloaded).then_some(hit);
        }

        // Pass 2: line-only fallback for synthetic symbol rows without column spans.
        if let Some((hit, is_qualified)) = pick_innermost([
            self.overloaded_by_qualified
                .get(caller)
                .and_then(|g| g.resolve_line(ref_line))
                .map(|h| (h, true)),
            self.non_overloaded_qualified
                .get(caller)
                .and_then(|g| g.resolve_line(ref_line))
                .map(|h| (h, true)),
            self.overloaded_by_bare
                .get(caller)
                .and_then(|g| g.resolve_line(ref_line))
                .map(|h| (h, false)),
            self.non_overloaded_by_bare
                .get(caller)
                .and_then(|g| g.resolve_line(ref_line))
                .map(|h| (h, false)),
        ]) {
            return (!is_qualified || hit.overloaded).then_some(hit);
        }

        None
    }
}

struct Builder<'a> {
    root: &'a Path,
    db: &'a Database,
    options: &'a DescribeOptions,
    ranking: Option<&'a CompleteRiskRanking>,
    input_target: &'a str,
    handle: String,
    cache: WalkCache,
    sections: BTreeMap<String, DescribeSection>,
}

impl Builder<'_> {
    fn wanted(&self, name: &str) -> bool {
        self.options
            .sections
            .as_ref()
            .is_none_or(|sections| sections.iter().any(|s| s == name))
    }

    fn expansion(&self, tool: &str, arguments: Value) -> DescribeExpansion {
        let mut arguments: BTreeMap<String, Value> = arguments
            .as_object()
            .into_iter()
            .flat_map(|map| map.iter().map(|(k, v)| (k.clone(), v.clone())))
            .collect();
        arguments.insert("project".into(), json!(self.root));
        DescribeExpansion {
            tool: tool.to_string(),
            arguments,
        }
    }

    fn own_expansion(&self, name: &str) -> DescribeExpansion {
        self.expansion(
            "describe",
            json!({"target": self.handle, "detail": "full", "sections": [name]}),
        )
    }

    fn section(
        &mut self,
        name: &str,
        expand: DescribeExpansion,
        budget: Duration,
        build: impl FnOnce(&mut Self) -> Result<Value>,
    ) -> Result<()> {
        if !self.wanted(name) {
            return Ok(());
        }
        codesage_protocol::work::checkpoint()?;
        let parent = codesage_protocol::work::current();
        let budget = match self.options.detail {
            DescribeDetail::Compact => budget,
            DescribeDetail::Standard => budget.saturating_mul(2),
            DescribeDetail::Full => budget.saturating_mul(10),
        };
        let mut deadline = Instant::now() + budget;
        if let Some(parent_deadline) = parent.as_ref().and_then(WorkControl::deadline) {
            deadline = deadline.min(
                parent_deadline
                    .checked_sub(Duration::from_millis(25))
                    .unwrap_or(parent_deadline),
            );
        }
        let control = WorkControl::new(Some(deadline));
        let _propagation = parent.as_ref().map(|parent| {
            let child = control.clone();
            let outer = parent.clone();
            parent.on_cancel(std::sync::Arc::new(move || {
                child.cancel(outer.reason().unwrap_or(StopReason::ClientCancelled));
            }))
        });
        let attempt = {
            let _scope = control.enter();
            control
                .check()
                .map_err(anyhow::Error::from)
                .and_then(|()| build(self))
        };
        codesage_protocol::work::checkpoint()?;
        let section = match attempt {
            Ok(data) if control.reason().is_none() => {
                if name == "findings" && data.is_null() {
                    return Ok(());
                }
                let mut completeness = data.get("unavailable").map(|_| DescribeIncomplete {
                    kind: "unscored".into(),
                    reason: "optional_schema_unavailable".into(),
                    recover: expand.clone(),
                });
                if name == "findings" && data.get("truncated") == Some(&Value::Bool(true)) {
                    completeness = Some(DescribeIncomplete {
                        kind: "truncated".into(),
                        reason: "findings_row_limit".into(),
                        recover: expand.clone(),
                    });
                }
                if matches!(name, "references" | "callees") && self.cache.context_capped() {
                    completeness = Some(DescribeIncomplete {
                        kind: "bounded".into(),
                        reason: "reference_resolution_limit".into(),
                        recover: expand.clone(),
                    });
                }
                DescribeSection {
                    data,
                    expand,
                    completeness,
                }
            }
            attempt => {
                let reason = if control.reason() == Some(StopReason::DeadlineExceeded) {
                    "section_deadline".to_string()
                } else {
                    attempt
                        .err()
                        .map(|e| format!("section_failed: {e}"))
                        .unwrap_or_else(|| "section_incomplete".to_string())
                };
                DescribeSection {
                    data: json!({"unscored": true}),
                    completeness: Some(DescribeIncomplete {
                        kind: "unscored".into(),
                        reason,
                        recover: expand.clone(),
                    }),
                    expand,
                }
            }
        };
        self.sections.insert(name.to_string(), section);
        Ok(())
    }

    fn file(&mut self, path: &str) -> Result<()> {
        let file = file_expansion_target(path);
        let budget = self.options.section_budget;
        self.section("identity", self.own_expansion("identity"), budget, |b| {
            let language = b.db.all_files_with_id_and_language()?.into_iter().find(|(_, p, _)| p == path).map(|(_, _, l)| l);
            let source = read_regular(b.root, path, MAX_READ)?;
            let dirty = b.db.get_indexed_file_hash(path)?.is_none_or(|hash| hash != codesage_parser::discover::content_hash(&source));
            let head = b.db.get_structural_index_state()?.map(|(sha, _)| sha);
            let is_test = b.file_is_test(path);
            let interpretation = b.db.file_interpretation_matches(path, crate::STRUCTURAL_INTERPRETATION);
            let mut data = json!({"language": language, "lines": line_count(&source), "is_test": is_test.as_ref().ok(), "indexed": {"head": head, "dirty": dirty, "interpretation_current": interpretation.as_ref().ok()}});
            let unavailable: Vec<&str> = [("is_test", is_test.is_err()), ("interpretation_current", interpretation.is_err())].into_iter().filter_map(|(name, failed)| failed.then_some(name)).collect();
            if !unavailable.is_empty() {
                data["unavailable"] = json!(unavailable);
            }
            Ok(data)
        })?;
        self.section("symbols", self.own_expansion("symbols"), budget, |b| {
            b.symbols(path)
        })?;
        self.section("public_api", self.own_expansion("public_api"), budget, |b| {
            let symbols = b.db.symbols_for_file(path)?;
            let collisions = same_line_handle_collisions(&symbols);
            let public: Vec<_> = symbols.iter().filter(|symbol| symbol.visibility == Some(codesage_protocol::Visibility::Public)).collect();
            let limit = row_limit(b.options.detail);
            let rows: Vec<_> = public
                .iter()
                .take(limit)
                .map(|symbol| {
                    let mut row = json!({"kind": symbol.kind, "signature": symbol.signature});
                    if let Some(handle) = unique_symbol_handle(symbol, &collisions) {
                        row["handle"] = json!(handle);
                    } else {
                        row["name"] = json!(symbol.name);
                        if !symbol.qualified_name.is_empty() && symbol.qualified_name != symbol.name
                        {
                            row["qualified_name"] = json!(symbol.qualified_name);
                        }
                        row["line"] = json!(symbol.line_start);
                        row["col"] = json!(symbol.col_start);
                    }
                    row
                })
                .collect();
            Ok(json!({"total": public.len(), "symbols": rows, "truncated": public.len() > limit, "unknown_visibility": symbols.iter().filter(|symbol| symbol.visibility.is_none()).count(), "missing_signatures": public.iter().filter(|symbol| symbol.signature.is_none()).count(), "counts_floor": true}))
        })?;
        self.section(
            "dependencies",
            self.expansion("list_dependencies", json!({"target": file})),
            budget,
            |b| b.dependencies(path),
        )?;
        self.section("features", self.expansion("features", json!({"target": file})), budget, |b| {
            let features = b.db.features_for_file(path)?;
            Ok(json!({"total": features.len(), "top": features.iter().take(row_limit(b.options.detail)).map(|f| &f.feature_id).collect::<Vec<_>>()}))
        })?;
        self.section("coupling", self.expansion("find_coupling", json!({"target": file})), budget, |b| {
            let report = crate::find_coupling(b.db, path, row_limit(b.options.detail))?;
            let top: Vec<_> = report
                .coupled
                .iter()
                .map(|r| {
                    let mut row = json!({"p_cochange": r.p_cochange, "recurring": r.recurring, "span_known": r.span_known});
                    if Handle::parse(&r.handle).is_some() {
                        row["handle"] = json!(r.handle);
                    }
                    row
                })
                .collect();
            Ok(json!({"top": top, "history_indexed": b.db.git_file(path)?.is_some()}))
        })?;
        self.section(
            "tests",
            self.expansion("recommend_tests", json!({"targets": [file]})),
            budget,
            |b| b.tests(&[path.to_string()]),
        )?;
        self.section(
            "boundaries",
            self.expansion("assess_risk", json!({"targets": [file]})),
            budget,
            |b| Ok(json!(b.db.trust_boundaries_for_file_path(path)?)),
        )?;
        self.section("findings", self.own_expansion("findings"), budget, |b| {
            b.findings(Some(path), &b.db.features_for_file(path)?)
        })?;
        self.section(
            "risk",
            self.expansion("assess_risk", json!({"targets": [file]})),
            self.options.risk_budget,
            |b| b.risk(&[path.to_string()], false),
        )?;
        Ok(())
    }

    fn file_is_test(&self, path: &str) -> Result<bool> {
        Ok(self
            .db
            .file_test_flags(&[path.to_string()])?
            .get(path)
            .map(|(is_test, interpretation)| {
                *is_test
                    || (interpretation.as_deref() != Some(crate::STRUCTURAL_INTERPRETATION)
                        && FileCategory::classify(path) == FileCategory::Test)
            })
            .unwrap_or(false))
    }

    fn symbols(&mut self, path: &str) -> Result<Value> {
        let mut symbols = self.db.symbols_for_file(path)?;
        let names: Vec<String> = symbols.iter().map(|s| s.name.clone()).collect();
        let counts = self.db.reference_counts_for_names_excluding(
            &names,
            &crate::rust_modules::shadowed_reference_files(self.db)?,
        )?;
        symbols.sort_by(|a, b| {
            counts
                .get(&b.name)
                .cmp(&counts.get(&a.name))
                .then_with(|| {
                    a.try_handle()
                        .map(|h| h.to_string())
                        .cmp(&b.try_handle().map(|h| h.to_string()))
                })
                .then_with(|| {
                    (&a.file_path, &a.qualified_name, a.line_start).cmp(&(
                        &b.file_path,
                        &b.qualified_name,
                        b.line_start,
                    ))
                })
        });
        let collisions = same_line_handle_collisions(&symbols);
        let test = symbols.iter().filter(|s| s.is_test).count();
        let top: Vec<_> = symbols
            .iter()
            .take(row_limit(self.options.detail))
            .map(|s| {
                let mut row =
                    json!({"kind": s.kind, "fan_in": counts.get(&s.name).copied().unwrap_or(0)});
                if let Some(handle) = unique_symbol_handle(s, &collisions) {
                    row["handle"] = json!(handle);
                } else {
                    row["name"] = json!(s.name);
                    if !s.qualified_name.is_empty() && s.qualified_name != s.name {
                        row["qualified_name"] = json!(s.qualified_name);
                    }
                    row["line"] = json!(s.line_start);
                    row["col"] = json!(s.col_start);
                }
                row
            })
            .collect();
        Ok(
            json!({"total": symbols.len(), "product": symbols.len() - test, "test": test,
            "top": top, "counts_floor": true}),
        )
    }

    fn dependencies(&mut self, path: &str) -> Result<Value> {
        let dependency = crate::list_dependencies(self.db, path)?;
        let raw = dependency.raw_imports.as_ref().cloned().unwrap_or_default();
        let indexed: HashSet<String> = self.db.all_file_paths()?.into_iter().collect();
        let modules = crate::rust_modules::RustModules::load(self.db)?;
        let packages = if path.ends_with(".rs") {
            self.indexed_rust_packages()?
        } else {
            HashMap::new()
        };
        let mut internal = 0;
        let mut top = BTreeSet::new();
        let python_refs = if crate::python_bindings::is_python_file(self.db, path)? {
            Some(self.db.references_in_file_range(path, 1, u32::MAX)?)
        } else {
            None
        };
        let js_paths = crate::bundle::JsAliases::load(self.db)?;
        for name in &raw.imports {
            codesage_protocol::work::checkpoint()?;
            let mut targets = BTreeSet::new();
            if let Some(rows) = &python_refs {
                for row in rows.iter().filter(|row| row.to_name == *name) {
                    if row.kind == ReferenceKind::Import {
                        targets.extend(self.db.python_import_targets(row)?);
                    } else if row.kind == ReferenceKind::ImportBinding {
                        targets.extend(
                            self.cache
                                .resolve_reference(self.db, row)?
                                .into_iter()
                                .map(|s| s.file_path),
                        );
                    }
                }
            } else {
                targets.extend(
                    self.cache
                        .resolve_symbols(self.db, path, name)?
                        .into_iter()
                        .map(|s| s.file_path),
                );
                let specs = js_paths.effective(ReferenceKind::Import, name, path)?;
                if specs.iter().nth(1).is_some() {
                    targets.extend(specs.candidates(path).into_iter().flatten());
                } else {
                    targets.extend(specs.iter().flat_map(|spec| {
                        crate::bundle::resolved_path_import_candidates(spec, path, &indexed)
                    }));
                }
            }
            targets.extend(modules.candidates(path, name).unwrap_or_default());
            if let Some((package, rest)) = name.split_once("::")
                && let Some(prefix) = packages.get(package)
            {
                let tail = rest.rsplit("::").next().unwrap_or(rest);
                targets.extend(
                    self.db
                        .find_symbols(tail, None)?
                        .into_iter()
                        .filter(|symbol| symbol.file_path.starts_with(prefix))
                        .map(|symbol| symbol.file_path),
                );
            }
            targets.retain(|p| indexed.contains(p));
            targets.remove(path);
            if !targets.is_empty() {
                internal += 1;
            }
            top.extend(
                targets
                    .into_iter()
                    .filter_map(|p| Handle::file(p).map(|h| h.to_string())),
            );
        }
        Ok(
            json!({"imports": {"internal": internal, "external": raw.imports.len().saturating_sub(internal), "test_only": raw.test_imports.len(), "top_internal": top.into_iter().take(row_limit(self.options.detail)).collect::<Vec<_>>()},
            "imported_by": {"total": dependency.imported_by.len(), "top": file_handles(&dependency.imported_by, row_limit(self.options.detail))}, "counts_floor": true}),
        )
    }

    fn indexed_rust_packages(&self) -> Result<HashMap<String, String>> {
        let manifests = self
            .db
            .list_features(None, None, None, 0)?
            .into_iter()
            .filter(|feature| feature.language == codesage_protocol::Language::Rust)
            .flat_map(|feature| feature.files)
            .filter(|file| file.path.ends_with("Cargo.toml"))
            .map(|file| file.path)
            .collect::<BTreeSet<_>>();
        let mut packages = HashMap::new();
        for manifest in manifests {
            codesage_protocol::work::checkpoint()?;
            let bytes = read_regular(self.root, &manifest, 1024 * 1024)?;
            let document: toml::Table = toml::from_str(std::str::from_utf8(&bytes)?)?;
            if let Some(name) = document
                .get("package")
                .and_then(|package| package.get("name"))
                .and_then(toml::Value::as_str)
            {
                let parent = Path::new(&manifest)
                    .parent()
                    .and_then(Path::to_str)
                    .unwrap_or("");
                packages.insert(
                    name.replace('-', "_"),
                    if parent.is_empty() {
                        String::new()
                    } else {
                        format!("{parent}/")
                    },
                );
            }
        }
        Ok(packages)
    }

    fn tests(&mut self, paths: &[String]) -> Result<Value> {
        let recs = crate::git_history::recommend_tests_with_commands(self.root, self.db, paths)?;
        Ok(
            json!({"primary_total": recs.primary.len(), "primary": file_handles(&recs.primary, row_limit(self.options.detail)), "command": recs.commands.first().map(|c| &c.command), "commands_total": recs.commands.len(), "inline_tests": recs.inline_test_modules.iter().map(|m| m.test_count).sum::<usize>()}),
        )
    }

    fn risk(&mut self, paths: &[String], rollup: bool) -> Result<Value> {
        self.risk_with_reuse(paths, rollup).map(|(data, _)| data)
    }

    fn risk_with_reuse(&mut self, paths: &[String], rollup: bool) -> Result<(Value, usize)> {
        let cached: HashMap<&str, &crate::session::CachedRiskAssessment> = self
            .ranking
            .into_iter()
            .flat_map(|r| r.assessments())
            .map(|assessment| (assessment.file.as_str(), assessment))
            .collect();
        let mut scope = RiskRequestScope::score_only(&mut self.cache);
        let mut scores = Vec::new();
        let mut unscored = 0;
        let mut notes = Vec::new();
        let mut reused = 0;
        for path in paths {
            codesage_protocol::work::checkpoint()?;
            let uncached;
            let risk = if let Some(assessment) = cached.get(path.as_str()) {
                reused += 1;
                *assessment
            } else {
                uncached = crate::session::CachedRiskAssessment::from(assess_risk_with_scope(
                    self.db, path, &mut scope,
                )?);
                &uncached
            };
            if risk.unscored {
                unscored += 1;
            } else {
                scores.push(risk.score);
            }
            if !rollup {
                notes.extend(
                    risk.notes
                        .iter()
                        .take(row_limit(self.options.detail))
                        .map(|note| brief(note, self.options.detail)),
                );
                if risk.unscored {
                    return Ok((
                        json!({"score": risk.score, "unscored": true, "history_terms": "unmeasured", "notes": notes, "recover": {"command": "codesage git-index"}}),
                        reused,
                    ));
                }
            }
        }
        if !rollup {
            return Ok((json!({"score": scores.first(), "notes": notes}), reused));
        }
        let mean = (!scores.is_empty()).then(|| scores.iter().sum::<f64>() / scores.len() as f64);
        let max = scores.iter().copied().max_by(f64::total_cmp);
        Ok((
            json!({"max": max, "mean": mean, "files": paths.len(), "scored": scores.len(), "unmeasured_files": unscored, "unscored": unscored > 0}),
            reused,
        ))
    }

    fn symbol(&mut self, symbol: &Symbol) -> Result<Option<String>> {
        let budget = self.options.section_budget;
        let raw_handle = symbol.try_handle().map(|h| h.to_string());
        let file_ref = file_expansion_target(&symbol.file_path);
        // For `find_symbol` and `bundle`, validate every non-unique or legacy
        // target spelling through `resolve_symbols(..., ResolveOptions::default())`
        // so neither same-line overloads sharing `@line` nor same-named indexed
        // files (such as root file `Client.go` shadowing method `Client.go`)
        // can capture or break the expansion.
        let resolves_to_this_symbol = |candidate: &str| {
            resolve_symbols(self.db, candidate, ResolveOptions::default())
                .ok()
                .is_some_and(|(resolution, syms)| {
                    resolution.kind == TargetKind::Symbol
                        && !resolution.ambiguous
                        && !resolution.guessed()
                        && matches!(
                            syms.as_slice(),
                            [only]
                                if only.file_path == symbol.file_path
                                    && only.qualified_name == symbol.qualified_name
                                    && only.line_start == symbol.line_start
                                    && only.col_start == symbol.col_start
                        )
                })
        };
        let handle = match raw_handle {
            Some(h) if !symbol.overloaded || resolves_to_this_symbol(&h) => Some(h),
            _ => None,
        };
        let fallback_scoped_target = if handle.is_none() {
            let location = format!(
                "{}:{}",
                raw_file_expansion_target(&symbol.file_path),
                symbol.line_start
            );
            let has_valid_handle_shape = Handle::is_valid_path(&symbol.file_path)
                && !(symbol.qualified_name.is_empty() && symbol.name.is_empty());
            let candidates: [&str; 4] = if has_valid_handle_shape {
                // Colliding same-line `@line` handle: preserve the caller's own
                // working target (such as an interior `path:line`) first.
                [
                    self.input_target,
                    location.as_str(),
                    symbol.qualified_name.as_str(),
                    symbol.name.as_str(),
                ]
            } else {
                [
                    location.as_str(),
                    symbol.qualified_name.as_str(),
                    symbol.name.as_str(),
                    self.input_target,
                ]
            };
            candidates
                .into_iter()
                .find(|candidate| resolves_to_this_symbol(candidate))
                .map(str::to_string)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no unambiguous symbol expansion target for definition {} at {}:{}",
                        symbol.qualified_name,
                        symbol.file_path,
                        symbol.line_start
                    )
                })?
        } else {
            String::new()
        };
        let scoped_target_ref = handle.as_deref().unwrap_or(&fallback_scoped_target);
        // `find_references` and `find_similar` use `ResolveOptions::symbol()`,
        // which skips `path:line`; fall back to the symbol's reference spelling
        // (matching `WalkCache::references` and `find_references`'s `sym:`
        // handle path, so bare calls to `ns::run` are never dropped by sending
        // a qualified spelling) and bare name for clones when no `sym:` handle
        // exists.
        let legacy_refs_name =
            crate::bundle::c_abi_function_name(self.db, symbol)?.unwrap_or(&symbol.name);
        let refs_target_ref = handle.as_deref().unwrap_or(legacy_refs_name);
        let clones_target_ref = handle.as_deref().unwrap_or(&symbol.name);
        let expansion_for =
            |this: &Self, tool: &str, target_value: &str, extra: &[(&str, Value)]| {
                let mut map = serde_json::Map::new();
                map.insert("target".to_string(), json!(target_value));
                for (k, v) in extra {
                    map.insert((*k).to_string(), v.clone());
                }
                this.expansion(tool, Value::Object(map))
            };
        let identity_exp = expansion_for(self, "find_symbol", scoped_target_ref, &[]);
        self.section("identity", identity_exp, budget, |b| {
            Ok(json!({"kind": symbol.kind, "lines": [symbol.line_start, symbol.line_end], "is_test": symbol.is_test, "visibility": symbol.visibility, "signature": symbol.signature, "rationale_total": symbol.rationale.len(), "rationale": symbol.rationale.iter().take(row_limit(b.options.detail)).map(|r| json!({"kind": r.kind, "text": brief(&r.text, b.options.detail), "line": r.line_start})).collect::<Vec<_>>()}))
        })?;
        let refs_exp = expansion_for(self, "find_references", refs_target_ref, &[]);
        self.section("references", refs_exp, budget, |b| {
            let refs = b.cache.references(b.db, symbol)?;
            let mut counts: BTreeMap<&str, [usize; 2]> = BTreeMap::new();
            let mut caller_ids = BTreeSet::new();
            let mut callers = BTreeMap::<String, usize>::new();
            let mut file_indexes: HashMap<String, FileCallerIndex> = HashMap::new();
            for reference in refs.iter() {
                codesage_protocol::work::checkpoint()?;
                counts.entry(reference.kind.as_str()).or_default()[usize::from(reference.is_test)] += 1;
                if matches!(reference.kind, ReferenceKind::Call | ReferenceKind::MacroCall | ReferenceKind::Instantiation)
                    && let Some(from_sym) = reference.from_symbol.as_deref()
                {
                    if !file_indexes.contains_key(&reference.from_file) {
                        let syms = b.db.symbols_for_file(&reference.from_file)?;
                        file_indexes.insert(
                            reference.from_file.clone(),
                            FileCallerIndex::from_symbols(&syms),
                        );
                    }
                    let idx = file_indexes.get(&reference.from_file);
                    let resolved =
                        idx.and_then(|idx| idx.resolve(from_sym, reference.line, reference.col));
                    let (caller_name, from_line, from_col, same_line_collision) =
                        match (idx, resolved) {
                            (Some(idx), Some(hit)) => (
                                idx.qualified_name(&hit),
                                hit.overloaded.then_some(hit.line_start),
                                hit.col_start,
                                hit.same_line_collision,
                            ),
                            _ => (
                                from_sym,
                                reference.from_line.filter(|&l| {
                                    l != codesage_protocol::Reference::AMBIGUOUS_FROM_LINE
                                }),
                                None,
                                reference.from_line
                                    == Some(codesage_protocol::Reference::AMBIGUOUS_FROM_LINE),
                            ),
                        };
                    caller_ids.insert((
                        reference.from_file.clone(),
                        caller_name.to_string(),
                        from_line,
                        from_col,
                    ));
                    if !same_line_collision
                        && let Some(caller) =
                            Handle::try_symbol(&reference.from_file, caller_name, from_line)
                    {
                        *callers.entry(caller.to_string()).or_default() += 1;
                    }
                }
            }
            let mut callers: Vec<_> = callers.into_iter().collect();
            callers.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            Ok(json!({"by_kind": counts.into_iter().map(|(k, [product, test])| (k, json!({"product": product, "test": test}))).collect::<BTreeMap<_, _>>(), "callers_total": caller_ids.len(), "callers": callers.iter().take(row_limit(b.options.detail)).map(|(h, _)| h).collect::<Vec<_>>(), "counts_floor": true}))
        })?;
        let callees_exp = expansion_for(
            self,
            "bundle",
            scoped_target_ref,
            &[("include_callees", json!(true))],
        );
        self.section("callees", callees_exp, budget, |b| {
            let refs = b.db.references_in_file_range(&symbol.file_path, symbol.line_start, symbol.line_end)?;
            let mut callee_ids = BTreeMap::new();
            let mut file_collisions: HashMap<String, HashSet<(String, u32)>> = HashMap::new();
            for reference in refs.iter().filter(|r| matches!(r.kind, ReferenceKind::Call | ReferenceKind::MacroCall | ReferenceKind::Instantiation) && r.from_symbol.as_deref() == Some(symbol.qualified_name.as_str()) && crate::impact::reference_within_symbol(r, symbol)) {
                codesage_protocol::work::checkpoint()?;
                for callee in b.cache.resolve_reference(b.db, reference)? {
                    let qualified = if callee.qualified_name.is_empty() {
                        callee.name.clone()
                    } else {
                        callee.qualified_name.clone()
                    };
                    let handle = if callee.overloaded {
                        if !file_collisions.contains_key(&callee.file_path) {
                            let syms = b.db.symbols_for_file(&callee.file_path)?;
                            file_collisions.insert(
                                callee.file_path.clone(),
                                same_line_handle_collisions(&syms),
                            );
                        }
                        file_collisions
                            .get(&callee.file_path)
                            .and_then(|collisions| unique_symbol_handle(&callee, collisions))
                    } else {
                        callee.try_handle().map(|h| h.to_string())
                    };
                    callee_ids
                        .entry((
                            callee.file_path.clone(),
                            qualified,
                            callee.line_start,
                            callee.col_start,
                        ))
                        .or_insert(handle);
                }
            }
            let callees: BTreeSet<&str> = callee_ids
                .values()
                .flatten()
                .map(String::as_str)
                .collect();
            Ok(json!({"total": callee_ids.len(), "top": callees.into_iter().take(row_limit(b.options.detail)).collect::<Vec<_>>(), "counts_floor": true}))
        })?;
        let clones_exp = expansion_for(
            self,
            "find_similar",
            clones_target_ref,
            &[("min_jaccard", json!(0.85))],
        );
        let clone_query = handle.as_deref().unwrap_or(&symbol.name);
        self.section("clones", clones_exp, budget, |b| {
            #[derive(Clone)]
            enum CloneHandleSlot {
                Unique(Option<String>),
                Ambiguous,
            }
            type CloneFileMap = HashMap<(u32, u32, String, String), CloneHandleSlot>;

            let limit = row_limit(b.options.detail);
            let (clones, seeds) = crate::similar::find_similar_with_seeds(b.db, clone_query, 0.85, usize::MAX)?;
            let is_target = |seed: &codesage_storage::db::StoredFingerprint| {
                seed.file_path == symbol.file_path
                    && seed.line_start == symbol.line_start
                    && seed.line_end == symbol.line_end
                    && seed.kind == symbol.kind.as_str()
                    && seed.name == symbol.name
            };
            let mut file_clone_handles: HashMap<String, CloneFileMap> = HashMap::new();
            let mut resolve_clone_handle = |db: &Database,
                                            file_path: &str,
                                            line_start: u32,
                                            line_end: u32,
                                            kind: &str,
                                            name: &str|
             -> Result<Option<String>> {
                if !file_clone_handles.contains_key(file_path) {
                    let syms = db.symbols_for_file(file_path)?;
                    let collisions = same_line_handle_collisions(&syms);
                    let mut by_key: CloneFileMap = HashMap::with_capacity(syms.len());
                    for sym in &syms {
                        let key = (
                            sym.line_start,
                            sym.line_end,
                            sym.kind.as_str().to_string(),
                            sym.name.clone(),
                        );
                        by_key
                            .entry(key)
                            .and_modify(|slot| *slot = CloneHandleSlot::Ambiguous)
                            .or_insert_with(|| {
                                CloneHandleSlot::Unique(unique_symbol_handle(sym, &collisions))
                            });
                    }
                    file_clone_handles.insert(file_path.to_string(), by_key);
                }
                Ok(file_clone_handles
                    .get(file_path)
                    .and_then(|map| {
                        map.get(&(line_start, line_end, kind.to_string(), name.to_string()))
                    })
                    .and_then(|slot| match slot {
                        CloneHandleSlot::Unique(handle) => handle.clone(),
                        CloneHandleSlot::Ambiguous => None,
                    }))
            };
            let mut seed_definitions = Vec::new();
            for seed in seeds.iter().take(limit) {
                codesage_protocol::work::checkpoint()?;
                let mut row = serde_json::Map::new();
                if let Some(h) = resolve_clone_handle(
                    b.db,
                    &seed.file_path,
                    seed.line_start,
                    seed.line_end,
                    &seed.kind,
                    &seed.name,
                )? {
                    row.insert("handle".to_string(), json!(h));
                }
                if let Some(h) = Handle::file(&seed.file_path) {
                    row.insert("file".to_string(), json!(h.to_string()));
                }
                row.insert("line".to_string(), json!(seed.line_start));
                seed_definitions.push(Value::Object(row));
            }
            let mut top = Vec::new();
            for clone in clones.results {
                if top.len() >= limit {
                    break;
                }
                codesage_protocol::work::checkpoint()?;
                if let Some(h) = resolve_clone_handle(
                    b.db,
                    &clone.file_path,
                    clone.line_start,
                    clone.line_end,
                    &clone.kind,
                    &clone.name,
                )? {
                    top.push(json!({"handle": h, "jaccard": clone.jaccard}));
                }
            }
            Ok(json!({"top": top, "counts_floor": true, "name_union": seeds.iter().any(|seed| !is_target(seed)), "target_seeded": seeds.iter().any(is_target), "seed_scope": "bare_name", "seed_total": seeds.len(), "seeds": seed_definitions}))
        })?;
        let features_exp = self.expansion(
            "features",
            json!({"target": handle.as_deref().unwrap_or(&file_ref)}),
        );
        self.section("features", features_exp, budget, |b| {
            let features = b.db.features_for_file(&symbol.file_path)?;
            Ok(json!({"total": features.len(), "top": features.iter().take(row_limit(b.options.detail)).map(|f| &f.feature_id).collect::<Vec<_>>()}))
        })?;
        self.section("hotness", self.expansion("describe", json!({"target": file_ref, "detail": "full", "sections": ["symbols"]})), budget, |b| {
            let symbols = b.db.symbols_for_file(&symbol.file_path)?;
            let names = symbols.iter().map(|s| s.name.clone()).collect::<Vec<_>>();
            let counts = b.db.reference_counts_for_names_excluding(&names, &crate::rust_modules::shadowed_reference_files(b.db)?)?;
            let fan_in = counts.get(&symbol.name).copied().unwrap_or(0);
            let rank = 1 + symbols.iter().filter(|s| counts.get(&s.name).copied().unwrap_or(0) > fan_in).count();
            Ok(json!({"rank_in_file": rank, "symbols": symbols.len(), "fan_in": fan_in, "counts_floor": true}))
        })?;
        self.section("cycles", self.expansion("assess_risk", json!({"targets": [file_ref]})), budget, |b| {
            let cycles = crate::git_history::ImportCycles::load(b.db)?;
            let component = cycles.components.iter().find(|c| c.contains(&symbol.file_path));
            Ok(json!({"scope": "file_imports", "member": component.is_some(), "size": component.map_or(0, Vec::len), "files": component.map(|c| file_handles(c, row_limit(b.options.detail))).unwrap_or_default()}))
        })?;
        Ok(handle)
    }

    fn feature(&mut self, feature: &FeatureRecord) -> Result<()> {
        let budget = self.options.section_budget;
        let owned_candidates = feature
            .files
            .iter()
            .filter(|f| matches!(f.role, FeatureFileRole::Entry | FeatureFileRole::Owned))
            .map(|f| f.path.clone())
            .collect::<Vec<_>>();
        let mut owned = Vec::new();
        for path in owned_candidates {
            if self.db.get_file_hash(&path)?.is_some() {
                owned.push(path);
            } else {
                owned.extend(self.directory_files(&path)?);
            }
        }
        owned.sort();
        owned.dedup();
        self.section(
            "identity",
            self.expansion("bundle", json!({"target": feature.feature_id})),
            budget,
            |b| {
                let mut record = serde_json::to_value(feature)?;
                let total = feature.files.len();
                record["files_total"] = json!(total);
                record["files"] = json!(
                    feature
                        .files
                        .iter()
                        .take(row_limit(b.options.detail))
                        .collect::<Vec<_>>()
                );
                Ok(record)
            },
        )?;
        self.section("tests", self.expansion("bundle", json!({"target": feature.feature_id})), budget, |b| {
            let mapped = feature.files.iter().filter(|f| f.role == FeatureFileRole::Test).map(|f| f.path.clone()).collect::<Vec<_>>();
            let command = if feature.test_command.is_some() { feature.test_command.clone() } else {
                let path = owned.iter().find(|path| b.root.join(path).is_file()).cloned();
                path.map(|path| b.tests(&[path])).transpose()?.and_then(|tests| tests["command"].as_str().map(str::to_owned))
            };
            Ok(json!({"primary_total": mapped.len(), "primary": file_handles(&mapped, row_limit(b.options.detail)), "command": command}))
        })?;
        self.section(
            "boundaries",
            self.expansion("bundle", json!({"target": feature.feature_id})),
            budget,
            |_| Ok(json!(feature.trust_boundaries)),
        )?;
        self.section("findings", self.own_expansion("findings"), budget, |b| {
            b.findings(None, std::slice::from_ref(feature))
        })?;
        let risk_expand = self.own_expansion("risk");
        self.section("risk", risk_expand, self.options.risk_budget, |b| {
            b.risk(&owned, true)
        })?;
        Ok(())
    }

    fn directory(&mut self, path: &str) -> Result<()> {
        let path = path.trim_end_matches('/');
        let budget = self.options.section_budget;
        self.section(
            "module_map",
            self.own_expansion("module_map"),
            budget,
            |b| b.module_map(path),
        )?;
        self.section("fan_in", self.own_expansion("fan_in"), budget, |b| {
            let paths = b.directory_files(path)?;
            let symbols_by_file = b.db.symbols_for_files(&paths)?;
            let names = symbols_by_file
                .values()
                .flatten()
                .map(|symbol| symbol.name.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>();
            let mut counts = HashMap::new();
            let shadowed = crate::rust_modules::shadowed_reference_files(b.db)?;
            for batch in names.chunks(500) {
                counts.extend(b.db.reference_counts_for_names_excluding(batch, &shadowed)?);
            }
            let mut rows = Vec::new();
            for (path, symbols) in symbols_by_file {
                let names = symbols.iter().map(|s| &s.name).collect::<BTreeSet<_>>();
                rows.push((
                    path,
                    names
                        .into_iter()
                        .map(|name| u64::from(counts.get(name).copied().unwrap_or(0)))
                        .sum::<u64>(),
                ));
            }
            rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            Ok(json!({
                "top": rows
                    .iter()
                    .take(row_limit(b.options.detail))
                    .map(|(p, n)| {
                        let mut row = serde_json::Map::new();
                        if let Some(h) = Handle::file(p) {
                            row.insert("handle".to_string(), json!(h.to_string()));
                        }
                        row.insert("fan_in".to_string(), json!(n));
                        Value::Object(row)
                    })
                    .collect::<Vec<_>>(),
                "counts_floor": true
            }))
        })?;
        self.section("features", self.own_expansion("features"), budget, |b| {
            let path = path.trim_end_matches('/');
            let prefix = format!("{path}/");
            let features = b.db.list_features(None, None, None, 0)?.into_iter().filter(|f| f.entry_path == path || f.entry_path.starts_with(&prefix)).collect::<Vec<_>>();
            Ok(json!({"total": features.len(), "top": features.iter().take(row_limit(b.options.detail)).map(|f| &f.feature_id).collect::<Vec<_>>()}))
        })?;
        self.section(
            "risk",
            self.own_expansion("risk"),
            self.options.risk_budget,
            |b| {
                let paths = b.directory_files(path)?;
                let flags = b.db.file_test_flags(&paths)?;
                let product = paths
                    .into_iter()
                    .filter(|p| {
                        !flags.get(p).is_some_and(|(test, _)| *test)
                            && FileCategory::classify(p) != FileCategory::Test
                    })
                    .collect::<Vec<_>>();
                b.risk(&product, true)
            },
        )?;
        Ok(())
    }

    fn directory_files(&self, path: &str) -> Result<Vec<String>> {
        let prefix = format!("{}/", path.trim_end_matches('/'));
        // SQLite LIKE folds ASCII case; indexed path ancestry is literal.
        Ok(self
            .db
            .indexed_files_with_prefix(&prefix)?
            .into_iter()
            .filter(|file| file.starts_with(&prefix))
            .collect())
    }

    fn module_map(&mut self, path: &str) -> Result<Value> {
        let paths = self.directory_files(path)?;
        let flags = self.db.file_test_flags(&paths)?;
        let symbols = self.db.symbols_for_files(&paths)?;
        let languages: HashMap<String, _> = self
            .db
            .all_files_with_id_and_language()?
            .into_iter()
            .map(|(_, p, l)| (p, l))
            .collect();
        let prefix = format!("{}/", path.trim_end_matches('/'));
        let mut modules: BTreeMap<String, Module> = BTreeMap::new();
        let mut total = Module::default();
        for file in &paths {
            codesage_protocol::work::checkpoint()?;
            let relative = file.strip_prefix(&prefix).unwrap_or(file);
            let key = relative
                .split_once('/')
                .map(|(first, _)| format!("{prefix}{first}"))
                .unwrap_or_else(|| path.to_string());
            let count = symbols.get(file).map_or(0, Vec::len);
            let test_symbols = symbols
                .get(file)
                .map_or(0, |rows| rows.iter().filter(|s| s.is_test).count());
            let is_test = flags.get(file).is_some_and(|(test, _)| *test)
                || FileCategory::classify(file) == FileCategory::Test;
            let source = read_regular(self.root, file, MAX_READ)?;
            let lines = line_count(&source);
            let language = languages.get(file).map(|l| l.as_str()).unwrap_or("unknown");
            for row in [&mut total, modules.entry(key).or_default()] {
                row.files += 1;
                row.lines += lines;
                row.symbols += count;
                row.test_symbols += test_symbols;
                row.test_files += usize::from(is_test);
                *row.languages.entry(language.to_string()).or_default() += 1;
            }
        }
        let mut modules = modules.into_iter().collect::<Vec<_>>();
        modules.sort_by(|a, b| {
            (b.1.symbols - b.1.test_symbols)
                .cmp(&(a.1.symbols - a.1.test_symbols))
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut data = total.value();
        data["modules_total"] = json!(modules.len());
        data["modules"] = json!(
            modules
                .iter()
                .take(row_limit(self.options.detail))
                .map(|(p, m)| {
                    let mut v = m.value();
                    if let Some(h) = Handle::dir(p) {
                        v["handle"] = json!(h.to_string());
                    }
                    v
                })
                .collect::<Vec<_>>()
        );
        Ok(data)
    }

    fn findings(&self, path: Option<&str>, features: &[FeatureRecord]) -> Result<Value> {
        let directory = self.root.join(".codesage/findings");
        if !findings_path_exists(self.root, ".codesage/findings", true)? {
            return Ok(Value::Null);
        }
        let mut by_id = BTreeMap::new();
        let mut stores = if path.is_some() {
            let mut stores = Vec::new();
            for (index, entry) in std::fs::read_dir(&directory)?.enumerate() {
                codesage_protocol::work::checkpoint()?;
                ensure!(index < 512, "findings store exceeds describe scan limit");
                let path = entry?.path();
                if path.extension().is_some_and(|e| e == "json")
                    && let Some(name) = path.file_name().and_then(|n| n.to_str())
                {
                    stores.push(format!(".codesage/findings/{name}"));
                }
            }
            stores
        } else {
            features
                .iter()
                .map(|feature| format!(".codesage/findings/{}.json", feature.feature_id))
                .collect()
        };
        stores.sort();
        ensure!(
            stores.len() <= 512,
            "findings store exceeds describe scan limit"
        );
        let mut bytes_read = 0;
        let mut records_read = 0;
        let mut stores_read = 0;
        for relative in stores {
            codesage_protocol::work::checkpoint()?;
            if !findings_path_exists(self.root, &relative, false)? {
                continue;
            }
            let bytes = read_regular(self.root, &relative, 1024 * 1024)?;
            bytes_read += bytes.len() as u64;
            ensure!(
                bytes_read <= MAX_READ,
                "findings store exceeds describe read limit"
            );
            stores_read += 1;
            let document: Value = serde_json::from_slice(&bytes)?;
            let findings = document
                .get("findings")
                .and_then(Value::as_array)
                .context("findings store has no findings array")?;
            for finding in findings {
                codesage_protocol::work::checkpoint()?;
                records_read += 1;
                ensure!(
                    records_read <= MAX_FINDINGS,
                    "findings store exceeds describe record limit"
                );
                let status = finding.get("status").and_then(Value::as_str);
                ensure!(
                    matches!(
                        status,
                        Some("open" | "fixed" | "false-positive" | "wont-fix")
                    ),
                    "finding has invalid status"
                );
                if status != Some("open") {
                    continue;
                }
                if let Some(transfer) = finding.get("ack_transferred_to").filter(|v| !v.is_null()) {
                    let destinations = transfer
                        .as_array()
                        .context("open finding has invalid transfer metadata")?;
                    ensure!(
                        !destinations.is_empty()
                            && destinations.iter().all(|destination| {
                                [("feature_id", "feat_", 16), ("finding_id", "fnd_", 8)]
                                    .into_iter()
                                    .all(|(field, prefix, length)| {
                                        destination
                                            .get(field)
                                            .and_then(Value::as_str)
                                            .and_then(|id| id.strip_prefix(prefix))
                                            .is_some_and(|suffix| {
                                                suffix.len() == length
                                                    && suffix.bytes().all(|byte| {
                                                        byte.is_ascii_digit()
                                                            || (b'a'..=b'f').contains(&byte)
                                                    })
                                            })
                                    })
                            }),
                        "open finding has invalid transfer metadata"
                    );
                    continue;
                }
                let file = finding
                    .get("file")
                    .or_else(|| finding.pointer("/location/file"))
                    .or_else(|| finding.pointer("/location/file_path"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .context("open finding has no file")?;
                if path.is_some_and(|p| file != p) {
                    continue;
                }
                let id = finding
                    .get("finding_id")
                    .or_else(|| finding.get("id"))
                    .and_then(Value::as_str)
                    .filter(|s| s.starts_with("fnd_") && s.len() > 4 && s.len() <= 128)
                    .context("open finding has no stable id")?;
                let severity = finding
                    .get("severity")
                    .and_then(Value::as_str)
                    .context("open finding has no severity")?;
                let rank = match severity {
                    "high" => 0,
                    "medium" => 1,
                    "low" => 2,
                    _ => anyhow::bail!("open finding has invalid severity"),
                };
                let title = finding
                    .get("title")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .context("open finding has no title")?;
                let line = finding
                    .get("line")
                    .or_else(|| finding.pointer("/location/line"))
                    .and_then(Value::as_u64)
                    .filter(|line| *line > 0)
                    .context("open finding has no positive line")?;
                let summary = (rank, file.to_string(), line, title.to_string());
                if let Some(previous) = by_id.insert(id.to_string(), summary.clone()) {
                    ensure!(previous == summary, "conflicting records for finding {id}");
                }
            }
        }
        if stores_read == 0 {
            return Ok(Value::Null);
        }
        let mut findings: Vec<_> = by_id.into_iter().collect();
        findings.sort_by(|(left_id, left), (right_id, right)| {
            (&left.0, &left.1, &left.2, left_id).cmp(&(&right.0, &right.1, &right.2, right_id))
        });
        let limit = row_limit(self.options.detail);
        let ids: Vec<_> = findings.iter().take(limit).map(|(id, _)| id).collect();
        let top: Vec<_> = findings.iter().take(limit).map(|(id, (rank, _, line, title))| {
            let severity = ["high", "medium", "low"][*rank];
            json!({"id": id, "severity": severity, "title": brief(title, self.options.detail), "line": line})
        }).collect();
        let mut result = json!({"open": findings.len(), "ids": ids, "top": top});
        if findings.len() > limit {
            result["truncated"] = json!(true);
        }
        Ok(result)
    }
}

fn findings_path_exists(root: &Path, relative: &str, directory: bool) -> Result<bool> {
    let components: Vec<_> = Path::new(relative).components().collect();
    ensure!(
        components.iter().all(|c| matches!(c, Component::Normal(_))),
        "invalid findings path"
    );
    let mut path = root.to_path_buf();
    for (index, component) in components.iter().enumerate() {
        path.push(component.as_os_str());
        let metadata = match std::fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        ensure!(!metadata.is_symlink(), "findings path contains a symlink");
        if directory || index + 1 < components.len() {
            ensure!(metadata.is_dir(), "findings path is not a directory");
        }
    }
    Ok(true)
}

#[derive(Default)]
struct Module {
    files: usize,
    lines: usize,
    symbols: usize,
    test_files: usize,
    test_symbols: usize,
    languages: BTreeMap<String, usize>,
}

impl Module {
    fn value(&self) -> Value {
        json!({"files": self.files, "lines": self.lines, "symbols": {"total": self.symbols, "product": self.symbols - self.test_symbols, "test": self.test_symbols}, "languages": self.languages, "test_share": if self.files == 0 { 0.0 } else { self.test_files as f64 / self.files as f64 }})
    }
}

fn file_handles(paths: &[String], limit: usize) -> Vec<String> {
    paths
        .iter()
        .take(limit)
        .filter_map(|p| Handle::file(p).map(|h| h.to_string()))
        .collect()
}

fn line_count(bytes: &[u8]) -> usize {
    bytes.iter().filter(|b| **b == b'\n').count()
        + usize::from(!bytes.is_empty() && !bytes.ends_with(b"\n"))
}

fn brief(text: &str, detail: DescribeDetail) -> String {
    let limit = match detail {
        DescribeDetail::Compact => 160,
        DescribeDetail::Standard => 400,
        DescribeDetail::Full => 4_000,
    };
    if text.len() <= limit {
        return text.to_string();
    }
    let mut end = limit;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &text[..end])
}

pub(crate) fn read_regular_counted(
    root: &Path,
    relative: &str,
    limit: u64,
) -> std::result::Result<Vec<u8>, (anyhow::Error, u64)> {
    let err_zero = |error: anyhow::Error| (error, 0u64);
    if Path::new(relative).is_absolute()
        || !Path::new(relative)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
    {
        return Err((anyhow::anyhow!("invalid repository-relative path"), 0));
    }
    let root = root.canonicalize().map_err(|e| err_zero(e.into()))?;
    let path = root.join(relative);
    if !path
        .canonicalize()
        .map_err(|e| err_zero(e.into()))?
        .starts_with(&root)
    {
        return Err((anyhow::anyhow!("path escapes project root"), 0));
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    let file = options.open(path).map_err(|e| err_zero(e.into()))?;
    if !file.metadata().map_err(|e| err_zero(e.into()))?.is_file() {
        return Err((anyhow::anyhow!("path is not a regular file"), 0));
    }
    let mut bytes = Vec::new();
    if let Err(error) = file.take(limit.saturating_add(1)).read_to_end(&mut bytes) {
        return Err((error.into(), (bytes.len() as u64).min(limit)));
    }
    if bytes.len() as u64 > limit {
        return Err((anyhow::anyhow!("file exceeds describe read limit"), limit));
    }
    Ok(bytes)
}

pub(crate) fn read_regular(root: &Path, relative: &str, limit: u64) -> Result<Vec<u8>> {
    read_regular_counted(root, relative, limit).map_err(|(error, _)| error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use codesage_protocol::{FeatureConfidence, FeatureFileRef, FeatureKind, Language};

    fn fixture() -> (tempfile::TempDir, Database, FeatureRecord) {
        let root = tempfile::tempdir().unwrap();
        for (path, source) in [
            (
                "Cargo.toml",
                "[package]\nname = \"describe_fixture\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[workspace]\nmembers=[\"dependency\"]\n[dependencies]\ndep-package={path=\"dependency\"}\n",
            ),
            (
                "src/lib.rs",
                "pub mod helper;\nuse crate::helper::leaf;\nuse dep_package::Shared;\nuse std::collections::HashMap;\npub fn caller() { leaf(); }\n",
            ),
            (
                "src/helper.rs",
                "// WHY: preserve fixture rationale\npub fn leaf() { target(); }\npub fn target() {}\n#[cfg(test)]\nmod tests {\n    use super::leaf;\n    #[test]\n    fn exercises_leaf() { leaf(); }\n}\n",
            ),
            ("src/other.rs", "pub fn duplicate() {}\n"),
            ("other.rs", "pub fn duplicate() {}\n"),
            ("single/one.rs", "pub fn only() {}\n"),
            (
                "single-tests/tests/only_test.rs",
                "#[test] fn only_test() {}\n",
            ),
            (
                "dependency/Cargo.toml",
                "[package]\nname='dep-package'\nversion='0.1.0'\n",
            ),
            ("dependency/src/lib.rs", "pub struct Shared;\n"),
        ] {
            let file = root.path().join(path);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, source).unwrap();
        }
        let db = Database::open_in_memory().unwrap();
        crate::full_index(root.path(), &db, &[], false).unwrap();
        codesage_features::map_features(root.path(), &db, &[]).unwrap();
        let feature = FeatureRecord {
            feature_id: "feat_1111111111111111".into(),
            title: "Fixture".into(),
            summary: "Fixture functions".into(),
            kind: FeatureKind::Library,
            source: "cargo-lib".into(),
            confidence: FeatureConfidence::High,
            entry_path: "src/lib.rs".into(),
            entry_symbol: None,
            entrypoints: Vec::new(),
            entry_route: None,
            entry_command: None,
            test_command: Some("cargo test -p describe_fixture".into()),
            language: Language::Rust,
            tags: vec![],
            trust_boundaries: vec![],
            files: vec![
                FeatureFileRef {
                    path: "src/lib.rs".into(),
                    role: FeatureFileRole::Entry,
                    reason: None,
                },
                FeatureFileRef {
                    path: "src/helper.rs".into(),
                    role: FeatureFileRole::Owned,
                    reason: None,
                },
            ],
        };
        db.upsert_feature(&feature).unwrap();
        (root, db, feature)
    }

    fn card(root: &Path, db: &Database, target: &str) -> DescribeCard {
        // The default section and risk budgets can cut a section short on a loaded test runner.
        let options = DescribeOptions {
            section_budget: Duration::from_secs(3600),
            risk_budget: Duration::from_secs(3600),
            ..Default::default()
        };
        describe(root, db, target, &options).unwrap().card.unwrap()
    }

    #[test]
    fn describe_file_and_symbol_expose_test_split_relationships_and_commands() {
        let (root, db, _) = fixture();
        let file = card(root.path(), &db, "file:src/helper.rs");
        assert_eq!(file.sections.len(), 9);
        assert!(!file.sections.contains_key("findings"));
        assert_eq!(file.sections["public_api"].data["total"], 2);
        let symbols = &file.sections["symbols"].data;
        assert!(symbols["test"].as_u64().unwrap() >= 2);
        assert_eq!(
            symbols["total"].as_u64().unwrap(),
            symbols["product"].as_u64().unwrap() + symbols["test"].as_u64().unwrap()
        );
        assert_eq!(file.sections["identity"].data["indexed"]["dirty"], false);
        assert!(
            file.sections["tests"].data["command"]
                .as_str()
                .unwrap()
                .starts_with("cargo test -p describe_fixture")
        );
        assert!(file.sections["risk"].data["unscored"].as_bool().unwrap());
        let symbol = card(root.path(), &db, "sym:src/helper.rs#leaf");
        assert_eq!(symbol.sections.len(), 7);
        let counts = &symbol.sections["references"].data["by_kind"]["call"];
        assert_eq!(counts["product"], 1);
        assert_eq!(counts["test"], 1);
        assert_eq!(
            symbol.sections["callees"].data["top"][0],
            "sym:src/helper.rs#target"
        );
        assert!(
            symbol.sections["identity"].data["rationale"][0]["text"]
                .as_str()
                .unwrap()
                .contains("fixture rationale")
        );
        assert_eq!(symbol.sections["cycles"].data["scope"], "file_imports");
        let dependencies = card(root.path(), &db, "file:src/lib.rs");
        let imports = &dependencies.sections["dependencies"].data["imports"];
        assert!(imports["external"].as_u64().unwrap() > 0);
        assert!(imports["internal"].as_u64().unwrap() >= 2, "{imports}");
        assert_eq!(imports["top_internal"][0], "file:dependency/src/lib.rs");
        for handle in imports["top_internal"].as_array().unwrap() {
            let Handle::File { path } = Handle::parse(handle.as_str().unwrap()).unwrap() else {
                panic!("internal dependency must be a file");
            };
            assert!(db.get_file_hash(&path).unwrap().is_some());
        }
    }

    #[test]
    fn describe_ambiguity_is_candidates_only_and_section_selection_is_strict() {
        let (root, db, _) = fixture();
        let result = describe(root.path(), &db, "duplicate", &DescribeOptions::default()).unwrap();
        assert!(result.card.is_none());
        assert_eq!(result.target.unwrap().candidates_total, 2);
        let options = DescribeOptions {
            sections: Some(vec!["identity".into()]),
            ..Default::default()
        };
        assert_eq!(
            describe(root.path(), &db, "src/helper.rs", &options)
                .unwrap()
                .card
                .unwrap()
                .sections
                .len(),
            1
        );
        let wrong = DescribeOptions {
            sections: Some(vec!["module_map".into()]),
            ..Default::default()
        };
        assert!(
            describe(root.path(), &db, "src/helper.rs", &wrong)
                .unwrap_err()
                .is::<DescribeParameterError>()
        );
    }

    #[test]
    fn describe_directory_rolls_up_only_its_subtree_and_feature_retains_metadata() {
        let (root, db, feature) = fixture();
        let directory = card(root.path(), &db, "dir:src");
        assert_eq!(directory.sections["module_map"].data["files"], 3);
        assert_eq!(
            directory.sections["features"].data["top"][0],
            feature.feature_id
        );
        let feature_card = card(root.path(), &db, &feature.feature_id);
        assert_eq!(feature_card.sections["identity"].data["files_total"], 2);
        assert_eq!(
            feature_card.sections["tests"].data["command"],
            feature.test_command.unwrap()
        );
        assert_eq!(feature_card.sections["risk"].data["scored"], 0);
        assert!(feature_card.sections["risk"].data["max"].is_null());
    }

    #[test]
    fn describe_directory_consumers_use_literal_component_ancestry() {
        let (root, db, template) = fixture();
        for (path, source) in [
            (
                "src-other/outside.rs",
                "pub fn outsider() { outsider(); outsider(); outsider(); }\n",
            ),
            ("SRC/case.rs", "pub fn uppercase() {}\n"),
            ("literal_/only.rs", "pub fn under() {}\n"),
            ("literal_-other/outside.rs", "pub fn under_sibling() {}\n"),
            ("literalX/outside.rs", "pub fn under_wildcard() {}\n"),
            ("literal%/only.rs", "pub fn percent() {}\n"),
            ("literal%-other/outside.rs", "pub fn percent_sibling() {}\n"),
            ("literalXYZ/outside.rs", "pub fn percent_wildcard() {}\n"),
        ] {
            let file = root.path().join(path);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, source).unwrap();
        }
        crate::full_index(root.path(), &db, &[], false).unwrap();
        for path in db.all_file_paths().unwrap() {
            let outside = path.contains("outside") || path.starts_with("SRC/");
            db.upsert_git_file(
                &path,
                if outside { 100.0 } else { 1.0 },
                u32::from(outside) * 5,
                10,
                Some(1_700_000_000),
            )
            .unwrap();
        }
        let options = DescribeOptions {
            detail: DescribeDetail::Full,
            sections: Some(vec!["module_map".into(), "fan_in".into(), "risk".into()]),
            ..Default::default()
        };
        for (index, (scope, paths)) in [
            ("src", vec!["src/helper.rs", "src/lib.rs", "src/other.rs"]),
            ("src/", vec!["src/helper.rs", "src/lib.rs", "src/other.rs"]),
            ("literal_", vec!["literal_/only.rs"]),
            ("literal%", vec!["literal%/only.rs"]),
        ]
        .into_iter()
        .enumerate()
        {
            let expected_scores = paths
                .iter()
                .map(|path| crate::assess_risk(&db, path).unwrap().score)
                .collect::<Vec<_>>();
            let expected_max = expected_scores
                .iter()
                .copied()
                .max_by(f64::total_cmp)
                .unwrap();
            let expected_mean = expected_scores.iter().sum::<f64>() / paths.len() as f64;
            let expected_symbols = paths
                .iter()
                .map(|path| db.symbols_for_file(path).unwrap().len())
                .sum::<usize>();
            let expected_lines = paths
                .iter()
                .map(|path| {
                    std::fs::read_to_string(root.path().join(path))
                        .unwrap()
                        .lines()
                        .count()
                })
                .sum::<usize>();
            let target = Handle::dir(scope).unwrap().to_string();
            let result = describe(root.path(), &db, &target, &options)
                .unwrap()
                .card
                .unwrap();
            assert!(
                result
                    .sections
                    .values()
                    .all(|section| section.completeness.is_none())
            );
            let modules = &result.sections["module_map"].data;
            assert_eq!(modules["files"], paths.len());
            assert_eq!(modules["lines"], expected_lines);
            assert_eq!(modules["symbols"]["total"], expected_symbols);
            assert_eq!(modules["modules_total"], 1);
            assert_eq!(
                modules["modules"][0]["handle"],
                Handle::dir(scope.trim_end_matches('/'))
                    .unwrap()
                    .to_string()
            );
            let mut actual_handles = result.sections["fan_in"].data["top"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["handle"].as_str().unwrap().to_string())
                .collect::<Vec<_>>();
            actual_handles.sort();
            let mut expected_handles = paths
                .iter()
                .map(|path| Handle::file(*path).unwrap().to_string())
                .collect::<Vec<_>>();
            expected_handles.sort();
            assert_eq!(actual_handles, expected_handles);
            let risk = &result.sections["risk"].data;
            assert_eq!(risk["files"], paths.len());
            assert_eq!(risk["scored"], paths.len());
            assert_eq!(risk["max"], expected_max);
            assert_eq!(risk["mean"], expected_mean);
            let mut feature = template.clone();
            feature.feature_id = format!("feat_{:016x}", index + 2);
            feature.source = "fixture".into();
            feature.entry_path = scope.into();
            feature.files = vec![FeatureFileRef {
                path: scope.into(),
                role: FeatureFileRole::Entry,
                reason: None,
            }];
            db.upsert_feature(&feature).unwrap();
            let feature_card = describe(
                root.path(),
                &db,
                &feature.feature_id,
                &DescribeOptions {
                    sections: Some(vec!["risk".into()]),
                    ..options.clone()
                },
            )
            .unwrap()
            .card
            .unwrap();
            assert_eq!(feature_card.sections["risk"].data["files"], paths.len());
            assert_eq!(feature_card.sections["risk"].data["max"], expected_max);
            assert_eq!(feature_card.sections["risk"].data["mean"], expected_mean);
        }
        let mut exact_file = template;
        exact_file.feature_id = "feat_9999999999999999".into();
        exact_file.files.truncate(1);
        db.upsert_feature(&exact_file).unwrap();
        let file_score = crate::assess_risk(&db, &exact_file.entry_path)
            .unwrap()
            .score;
        let exact = describe(
            root.path(),
            &db,
            &exact_file.feature_id,
            &DescribeOptions {
                detail: DescribeDetail::Full,
                sections: Some(vec!["risk".into()]),
                ..Default::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(exact.sections["risk"].data["files"], 1);
        assert_eq!(exact.sections["risk"].data["max"], file_score);
    }

    #[test]
    fn describe_single_file_and_empty_risk_rollups_retain_aggregate_fields() {
        let (root, db, mut feature) = fixture();
        feature.feature_id = "feat_2222222222222222".into();
        feature.entry_path = "single/one.rs".into();
        feature.files[0].path = "single/one.rs".into();
        feature.files[1].role = FeatureFileRole::Test;
        db.upsert_feature(&feature).unwrap();
        let options = DescribeOptions {
            detail: DescribeDetail::Full,
            sections: Some(vec!["risk".into()]),
            ..Default::default()
        };
        for target in [&feature.feature_id, "dir:single"] {
            let result = describe(root.path(), &db, target, &options)
                .unwrap()
                .card
                .unwrap();
            let risk = &result.sections["risk"];
            assert!(risk.completeness.is_none());
            assert_eq!(risk.data["files"], 1);
            assert_eq!(risk.data["scored"], 0);
            assert_eq!(risk.data["unmeasured_files"], 1);
            assert!(risk.data["max"].is_null());
            assert!(risk.data["mean"].is_null());
            assert_eq!(risk.data["unscored"], true);
            assert!(risk.data.get("score").is_none());
        }
        db.upsert_git_file("single/one.rs", 8.0, 3, 10, Some(1_700_000_000))
            .unwrap();
        let expected = crate::assess_risk(&db, "single/one.rs").unwrap();
        assert!(!expected.unscored);
        assert!(expected.score > 0.0);
        for target in [&feature.feature_id, "dir:single"] {
            let result = describe(root.path(), &db, target, &options)
                .unwrap()
                .card
                .unwrap();
            let risk = &result.sections["risk"];
            assert!(risk.completeness.is_none());
            assert_eq!(risk.data["files"], 1);
            assert_eq!(risk.data["scored"], 1);
            assert_eq!(risk.data["unmeasured_files"], 0);
            assert_eq!(risk.data["max"], expected.score);
            assert_eq!(risk.data["mean"], expected.score);
            assert!(risk.data.get("score").is_none());
        }
        feature.files = vec![feature.files[1].clone()];
        db.upsert_feature(&feature).unwrap();
        for target in [&feature.feature_id, "dir:single-tests"] {
            let result = describe(root.path(), &db, target, &options)
                .unwrap()
                .card
                .unwrap();
            let risk = &result.sections["risk"];
            assert!(risk.completeness.is_none());
            assert_eq!(risk.data["files"], 0);
            assert_eq!(risk.data["scored"], 0);
            assert_eq!(risk.data["unmeasured_files"], 0);
            assert!(risk.data["max"].is_null());
            assert!(risk.data["mean"].is_null());
        }
        let file = describe(root.path(), &db, "file:single/one.rs", &options)
            .unwrap()
            .card
            .unwrap();
        assert_eq!(file.sections["risk"].data["score"], expected.score);
        assert!(file.sections["risk"].data.get("max").is_none());
    }

    #[test]
    fn describe_directory_features_include_self_and_expand_only_the_subtree() {
        let (root, db, feature) = fixture();
        for (id, path) in [
            ("feat_2222222222222222", "single"),
            ("feat_3333333333333333", "single/one.rs"),
            ("feat_4444444444444444", "single-other"),
            ("feat_5555555555555555", "src"),
        ] {
            let mut record = feature.clone();
            record.feature_id = id.into();
            record.entry_path = path.into();
            db.upsert_feature(&record).unwrap();
        }
        let compact = card(root.path(), &db, "dir:single");
        let section = &compact.sections["features"];
        assert_eq!(section.data["total"], 2);
        assert_eq!(section.data["top"], json!(["feat_2222222222222222"]));
        assert_eq!(section.expand.tool, "describe");
        assert_eq!(section.expand.arguments["target"], "dir:single");
        assert_eq!(section.expand.arguments["detail"], "full");
        assert_eq!(section.expand.arguments["sections"], json!(["features"]));
        let expanded = describe(
            root.path(),
            &db,
            section.expand.arguments["target"].as_str().unwrap(),
            &DescribeOptions {
                detail: DescribeDetail::Full,
                sections: Some(vec!["features".into()]),
                ..Default::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(expanded.sections.len(), 1);
        assert_eq!(expanded.sections["features"].data["total"], 2);
        assert_eq!(
            expanded.sections["features"].data["top"],
            json!(["feat_2222222222222222", "feat_3333333333333333"])
        );
    }

    #[test]
    fn describe_risk_rollups_measure_owned_files_and_keep_missing_history_explicit() {
        let (root, db, feature) = fixture();
        db.upsert_git_file("src/lib.rs", 8.0, 3, 10, Some(1_700_000_000))
            .unwrap();
        db.upsert_git_file("src/helper.rs", 1.0, 0, 2, Some(1_700_000_000))
            .unwrap();
        let expected: Vec<f64> = ["src/lib.rs", "src/helper.rs"]
            .into_iter()
            .map(|path| {
                let assessment = crate::assess_risk(&db, path).unwrap();
                assert!(!assessment.unscored);
                assessment.score
            })
            .collect();
        let max = expected.iter().copied().max_by(f64::total_cmp).unwrap();
        let mean = expected.iter().sum::<f64>() / 2.0;
        for target in [&feature.feature_id, "dir:src"] {
            let result = describe(
                root.path(),
                &db,
                target,
                &DescribeOptions {
                    detail: DescribeDetail::Full,
                    ..Default::default()
                },
            )
            .unwrap()
            .card
            .unwrap();
            let risk = &result.sections["risk"];
            assert!(risk.completeness.is_none(), "{target}: {risk:?}");
            assert_eq!(risk.data["scored"], 2);
            assert_eq!(risk.data["max"], max);
            assert_eq!(risk.data["mean"], mean);
            assert_eq!(
                risk.data["unmeasured_files"],
                usize::from(target == "dir:src")
            );
        }
    }

    #[test]
    fn describe_cached_assessments_preserve_missing_partial_and_measured_history() {
        let (root, db, feature) = fixture();
        let paths: Vec<String> = ["src/lib.rs", "src/helper.rs", "src/other.rs"]
            .into_iter()
            .map(String::from)
            .collect();
        let options = DescribeOptions {
            detail: DescribeDetail::Full,
            sections: Some(vec!["risk".into()]),
            ..Default::default()
        };
        for measured in [0, 1, 3] {
            for path in paths.iter().take(measured) {
                db.upsert_git_file(path, 8.0, 3, 10, Some(1_700_000_000))
                    .unwrap();
            }
            let ranking = crate::top_risk_ranking(&db).unwrap();
            for assessment in ranking.assessments() {
                let fresh = crate::assess_risk(&db, &assessment.file).unwrap();
                assert_eq!(assessment.score, fresh.score);
                assert_eq!(assessment.unscored, fresh.unscored);
                assert_eq!(assessment.notes, fresh.notes);
            }
            let mut builder = Builder {
                root: root.path(),
                db: &db,
                options: &options,
                ranking: Some(&ranking),
                input_target: "dir:src",
                handle: "dir:src".into(),
                cache: WalkCache::default(),
                sections: BTreeMap::new(),
            };
            let (aggregate, reused) = builder.risk_with_reuse(&paths, true).unwrap();
            assert_eq!(reused, paths.len());
            assert_eq!(aggregate["scored"], measured);
            assert_eq!(aggregate["unmeasured_files"], paths.len() - measured);
            assert_eq!(aggregate["unscored"], measured < paths.len());
            assert_eq!(aggregate["max"].is_null(), measured == 0);
            assert_eq!(aggregate["mean"].is_null(), measured == 0);
            for target in paths
                .iter()
                .map(|path| format!("file:{path}"))
                .chain([feature.feature_id.clone(), "dir:src".into()])
            {
                let fresh = describe(root.path(), &db, &target, &options)
                    .unwrap()
                    .card
                    .unwrap();
                let cached =
                    describe_with_ranking(root.path(), &db, &target, &options, Some(&ranking))
                        .unwrap()
                        .card
                        .unwrap();
                assert_eq!(
                    serde_json::to_value(&cached.sections).unwrap(),
                    serde_json::to_value(&fresh.sections).unwrap(),
                    "{measured}: {target}"
                );
                assert!(cached.sections["risk"].completeness.is_none());
                if let Some(path) = target.strip_prefix("file:") {
                    let expected = crate::assess_risk(&db, path).unwrap();
                    let (data, reused) = builder.risk_with_reuse(&[path.into()], false).unwrap();
                    assert_eq!(reused, 1);
                    assert_eq!(data["notes"], json!(expected.notes));
                    if expected.unscored {
                        assert_eq!(data["unscored"], true);
                        assert_eq!(data["history_terms"], "unmeasured");
                        assert_eq!(data["recover"]["command"], "codesage git-index");
                    }
                }
            }
        }
    }

    #[test]
    fn describe_deadline_cut_has_executable_recover_and_outer_cancellation_fails() {
        let (root, db, _) = fixture();
        let options = DescribeOptions {
            risk_budget: Duration::ZERO,
            ..Default::default()
        };
        let result = describe(root.path(), &db, "src/helper.rs", &options).unwrap();
        let risk = &result.card.unwrap().sections["risk"];
        assert_eq!(risk.data["unscored"], true);
        let incomplete = risk.completeness.as_ref().unwrap();
        assert_eq!(incomplete.reason, "section_deadline");
        assert_eq!(incomplete.recover.tool, "assess_risk");
        assert_eq!(
            incomplete.recover.arguments["targets"],
            json!(["file:src/helper.rs"])
        );
        let cancelled = WorkControl::new(None);
        let _scope = cancelled.enter();
        cancelled.cancel(StopReason::ClientCancelled);
        assert!(
            describe(root.path(), &db, "src/helper.rs", &options)
                .unwrap_err()
                .is::<codesage_protocol::work::WorkStopped>()
        );
    }

    #[test]
    fn describe_findings_lists_existing_open_records_and_discloses_bad_store() {
        let (root, db, feature) = fixture();
        let directory = root.path().join(".codesage/findings");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join(format!("{}.json", feature.feature_id));
        std::fs::write(
            &path,
            serde_json::to_vec(&json!({"findings": [
                {"finding_id": "fnd_a", "file": "src/helper.rs", "status": "open", "severity": "medium", "title": "Helper defect", "line": 2},
                {"finding_id": "fnd_b", "file": "src/lib.rs", "status": "open", "severity": "high", "title": "Library defect", "line": 1},
                {"finding_id": "fnd_c", "file": "src/helper.rs", "status": "fixed"}
            ]}))
            .unwrap(),
        )
        .unwrap();
        let file = card(root.path(), &db, "src/helper.rs");
        assert_eq!(
            file.sections["findings"].data,
            json!({"open": 1, "ids": ["fnd_a"], "top": [{"id": "fnd_a", "severity": "medium", "title": "Helper defect", "line": 2}]})
        );
        let feature_card = card(root.path(), &db, &feature.feature_id);
        assert_eq!(feature_card.sections["findings"].data["open"], 2);
        assert_eq!(
            feature_card.sections["findings"].data["ids"],
            json!(["fnd_b"])
        );
        assert_eq!(
            feature_card.sections["findings"]
                .completeness
                .as_ref()
                .unwrap()
                .kind,
            "truncated"
        );
        std::fs::write(path, "malformed").unwrap();
        let result = card(root.path(), &db, "src/helper.rs");
        assert_eq!(result.sections["findings"].data["unscored"], true);
        assert!(result.sections["findings"].completeness.is_some());
    }

    #[test]
    fn describe_findings_missing_and_empty_stores_are_distinct() {
        let (root, db, feature) = fixture();
        let directory = root.path().join(".codesage/findings");
        for target in ["src/helper.rs", feature.feature_id.as_str()] {
            assert!(
                !card(root.path(), &db, target)
                    .sections
                    .contains_key("findings")
            );
        }
        std::fs::create_dir_all(&directory).unwrap();
        for target in ["src/helper.rs", feature.feature_id.as_str()] {
            assert!(
                !card(root.path(), &db, target)
                    .sections
                    .contains_key("findings")
            );
        }
        std::fs::write(
            directory.join(format!("{}.json", feature.feature_id)),
            r#"{"findings":[]}"#,
        )
        .unwrap();
        for target in ["src/helper.rs", feature.feature_id.as_str()] {
            assert_eq!(
                card(root.path(), &db, target).sections["findings"].data,
                json!({"open": 0, "ids": [], "top": []})
            );
        }
    }

    #[test]
    fn describe_findings_deduplicates_and_orders_severity_location_then_id() {
        let (root, db, feature) = fixture();
        let directory = root.path().join(".codesage/findings");
        std::fs::create_dir_all(&directory).unwrap();
        let records = json!([
            {"finding_id":"fnd_low", "file":"src/helper.rs", "line":1, "severity":"low", "title":"Low", "status":"open"},
            {"finding_id":"fnd_b", "file":"src/helper.rs", "line":2, "severity":"high", "title":"High B", "status":"open"},
            {"finding_id":"fnd_a", "file":"src/helper.rs", "line":2, "severity":"high", "title":"High A", "status":"open"},
            {"finding_id":"fnd_first", "file":"src/helper.rs", "line":1, "severity":"high", "title":"High first", "status":"open"},
            {"finding_id":"fnd_other", "file":"src/lib.rs", "line":1, "severity":"high", "title":"Other file", "status":"open"},
            {"finding_id":"fnd_fixed", "file":"src/helper.rs", "status":"fixed"},
            {"finding_id":"fnd_false", "file":"src/helper.rs", "status":"false-positive"},
            {"finding_id":"fnd_wont", "file":"src/helper.rs", "status":"wont-fix"},
            {"finding_id":"fnd_transferred", "file":"src/helper.rs", "status":"open", "ack_transferred_to": [{"feature_id":"feat_1111111111111111", "finding_id":"fnd_11111111"}]}
        ]);
        let document = serde_json::to_vec(&json!({"findings": records})).unwrap();
        std::fs::write(
            directory.join(format!("{}.json", feature.feature_id)),
            &document,
        )
        .unwrap();
        std::fs::write(directory.join("duplicate.json"), &document).unwrap();
        let options = DescribeOptions {
            detail: DescribeDetail::Full,
            sections: Some(vec!["findings".into()]),
            ..Default::default()
        };
        let file = describe(root.path(), &db, "src/helper.rs", &options)
            .unwrap()
            .card
            .unwrap();
        assert_eq!(file.sections["findings"].data["open"], 4);
        assert_eq!(
            file.sections["findings"].data["ids"],
            json!(["fnd_first", "fnd_a", "fnd_b", "fnd_low"])
        );
        assert!(file.sections["findings"].completeness.is_none());
        let feature_card = describe(root.path(), &db, &feature.feature_id, &options)
            .unwrap()
            .card
            .unwrap();
        assert_eq!(feature_card.sections["findings"].data["open"], 5);
        assert_eq!(
            feature_card.sections["findings"].data["ids"],
            json!(["fnd_first", "fnd_a", "fnd_b", "fnd_other", "fnd_low"])
        );
    }

    #[test]
    fn describe_findings_bounds_rows_and_refuses_malformed_records() {
        let (root, db, feature) = fixture();
        let directory = root.path().join(".codesage/findings");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join(format!("{}.json", feature.feature_id));
        let record = json!({"finding_id":"fnd_a", "file":"src/helper.rs", "line":1, "severity":"high", "title":"A defect", "status":"open"});
        let records: Vec<_> = (0..101)
            .map(|i| {
                let mut r = record.clone();
                r["finding_id"] = json!(format!("fnd_{i:03}"));
                r
            })
            .collect();
        std::fs::write(
            &path,
            serde_json::to_vec(&json!({"findings": records})).unwrap(),
        )
        .unwrap();
        for (detail, limit) in [
            (DescribeDetail::Compact, 1),
            (DescribeDetail::Standard, 5),
            (DescribeDetail::Full, 100),
        ] {
            let options = DescribeOptions {
                detail,
                sections: Some(vec!["findings".into()]),
                ..Default::default()
            };
            let card = describe(root.path(), &db, "src/helper.rs", &options)
                .unwrap()
                .card
                .unwrap();
            let section = &card.sections["findings"];
            assert_eq!(section.data["open"], 101);
            assert_eq!(section.data["ids"].as_array().unwrap().len(), limit);
            assert_eq!(section.data["top"].as_array().unwrap().len(), limit);
            assert_eq!(section.completeness.as_ref().unwrap().kind, "truncated");
        }
        for (field, value) in [
            ("finding_id", json!("")),
            ("severity", json!("critical")),
            ("title", json!(null)),
            ("line", json!(true)),
            ("line", json!(0)),
            ("status", json!("unknown")),
        ] {
            let mut invalid = record.clone();
            invalid[field] = value;
            std::fs::write(
                &path,
                serde_json::to_vec(&json!({"findings": [invalid]})).unwrap(),
            )
            .unwrap();
            assert_eq!(
                card(root.path(), &db, "src/helper.rs").sections["findings"].data,
                json!({"unscored":true}),
                "{field}"
            );
        }
        std::fs::write(
            &path,
            serde_json::to_vec(&json!({"findings": vec![record.clone(); MAX_FINDINGS + 1]}))
                .unwrap(),
        )
        .unwrap();
        assert!(
            card(root.path(), &db, "src/helper.rs").sections["findings"]
                .completeness
                .as_ref()
                .unwrap()
                .reason
                .contains("record limit")
        );
        std::fs::write(&path, " ".repeat(1024 * 1024 + 1)).unwrap();
        assert!(
            card(root.path(), &db, "src/helper.rs").sections["findings"]
                .completeness
                .as_ref()
                .unwrap()
                .reason
                .contains("read limit")
        );
        let mut conflict = record.clone();
        conflict["title"] = json!("Different defect");
        std::fs::write(
            &path,
            serde_json::to_vec(&json!({"findings": [record, conflict]})).unwrap(),
        )
        .unwrap();
        assert!(
            card(root.path(), &db, "src/helper.rs").sections["findings"]
                .completeness
                .as_ref()
                .unwrap()
                .reason
                .contains("conflicting records")
        );
    }

    #[test]
    fn describe_findings_refuses_malformed_transfer_metadata() {
        let (root, db, feature) = fixture();
        let directory = root.path().join(".codesage/findings");
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join(format!("{}.json", feature.feature_id));
        let mut record = json!({"finding_id":"fnd_11111111", "file":"src/helper.rs", "line":1, "severity":"high", "title":"A defect", "status":"open"});
        for transfer in [
            json!(false),
            json!(0),
            json!(""),
            json!({}),
            json!([]),
            json!([{}]),
            json!([{"feature_id":"feat_1111111111111111"}]),
            json!([{"feature_id":"", "finding_id":"fnd_22222222"}]),
            json!([{"feature_id":"feat_1111111111111111", "finding_id":false}]),
            json!([{"feature_id":"feat_1111111111111111", "finding_id":"fnd_abcdefgh"}]),
        ] {
            record["ack_transferred_to"] = transfer.clone();
            std::fs::write(
                &path,
                serde_json::to_vec(&json!({"findings":[record]})).unwrap(),
            )
            .unwrap();
            for target in ["src/helper.rs", feature.feature_id.as_str()] {
                let card = card(root.path(), &db, target);
                let section = &card.sections["findings"];
                assert_eq!(section.data, json!({"unscored":true}), "{transfer}");
                assert!(
                    section
                        .completeness
                        .as_ref()
                        .unwrap()
                        .reason
                        .contains("transfer metadata")
                );
            }
        }
        record["ack_transferred_to"] = Value::Null;
        std::fs::write(
            &path,
            serde_json::to_vec(&json!({"findings":[record]})).unwrap(),
        )
        .unwrap();
        for target in ["src/helper.rs", feature.feature_id.as_str()] {
            let card = card(root.path(), &db, target);
            assert_eq!(card.sections["findings"].data["open"], 1);
            assert_eq!(
                card.sections["findings"].data["ids"],
                json!(["fnd_11111111"])
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn describe_findings_refuses_symlinked_components_and_nonregular_stores() {
        use std::os::unix::fs::symlink;
        for component in [
            ".codesage",
            ".codesage/findings",
            ".codesage/findings/feat_1111111111111111.json",
        ] {
            for dangling in [false, true] {
                let (root, db, feature) = fixture();
                let destination = root.path().join("inside");
                if !dangling {
                    std::fs::create_dir_all(&destination).unwrap();
                }
                let link = root.path().join(component);
                std::fs::create_dir_all(link.parent().unwrap()).unwrap();
                symlink(&destination, &link).unwrap();
                for target in ["src/helper.rs", feature.feature_id.as_str()] {
                    let result = card(root.path(), &db, target);
                    let section = &result.sections["findings"];
                    assert_eq!(section.data, json!({"unscored":true}));
                    assert!(
                        section
                            .completeness
                            .as_ref()
                            .unwrap()
                            .reason
                            .contains("symlink"),
                        "{component}"
                    );
                }
            }
        }
        let (root, db, _) = fixture();
        std::fs::create_dir_all(root.path().join(".codesage/findings/directory.json")).unwrap();
        assert!(
            card(root.path(), &db, "src/helper.rs").sections["findings"]
                .completeness
                .as_ref()
                .unwrap()
                .reason
                .contains("not a regular file")
        );
    }

    #[test]
    fn describe_clones_omits_unparseable_clone_handles() {
        let (root, db, _) = fixture();
        let make_file = |path: &str, hash: &str| codesage_protocol::FileInfo {
            path: path.to_string(),
            language: codesage_protocol::Language::Rust,
            content_hash: hash.to_string(),
            is_test: false,
        };
        let ok_file = db
            .upsert_file(&make_file("src/alpha.rs", "h_alpha"))
            .unwrap();
        let ok_clone_file = db.upsert_file(&make_file("src/beta.rs", "h_beta")).unwrap();
        let bad_clone_file = db
            .upsert_file(&make_file("src/bad\\legacy.rs", "h_bad"))
            .unwrap();

        let make_sym = |path: &str, name: &str, line_start: u32| Symbol {
            name: name.to_string(),
            qualified_name: name.to_string(),
            kind: codesage_protocol::SymbolKind::Function,
            file_path: path.to_string(),
            line_start,
            line_end: line_start + 4,
            col_start: 0,
            col_end: 0,
            signature: None,
            is_test: false,
            visibility: Some(codesage_protocol::Visibility::Public),
            overloaded: false,
            same_line_overload: false,
            rationale: Vec::new(),
        };
        db.insert_symbols(ok_file, &[make_sym("src/alpha.rs", "target_fn", 1)])
            .unwrap();
        db.insert_symbols(ok_clone_file, &[make_sym("src/beta.rs", "valid_clone", 1)])
            .unwrap();
        db.insert_symbols(
            bad_clone_file,
            &[
                make_sym("src/bad\\legacy.rs", "bad_clone", 1),
                make_sym("src/bad\\legacy.rs", "target_fn", 10),
            ],
        )
        .unwrap();

        let sig: Vec<u64> = (1..=64).collect();
        let sig_other: Vec<u64> = (1001..=1064).collect();
        fn make_fp<'a>(
            name: &'a str,
            line_start: u32,
            fp: &'a [u64],
        ) -> codesage_storage::db::FingerprintInput<'a> {
            codesage_storage::db::FingerprintInput {
                name,
                kind: "function",
                line_start,
                line_end: line_start + 4,
                leaf_count: 20,
                fp,
            }
        }
        db.insert_fingerprints(ok_file, &[make_fp("target_fn", 1, &sig)])
            .unwrap();
        db.insert_fingerprints(ok_clone_file, &[make_fp("valid_clone", 1, &sig)])
            .unwrap();
        db.insert_fingerprints(
            bad_clone_file,
            &[
                make_fp("bad_clone", 1, &sig),
                make_fp("target_fn", 10, &sig_other),
            ],
        )
        .unwrap();

        let sym_card = card(root.path(), &db, "sym:src/alpha.rs#target_fn");
        let top = sym_card.sections["clones"].data["top"]
            .as_array()
            .expect("clones.top array");
        let handles: Vec<&str> = top
            .iter()
            .filter_map(|row| row["handle"].as_str())
            .collect();
        assert_eq!(
            handles,
            vec!["sym:src/beta.rs#valid_clone"],
            "clones.top must omit legacy definitions whose path cannot form a valid handle: {top:?}"
        );

        let standard_card = describe(
            root.path(),
            &db,
            "sym:src/alpha.rs#target_fn",
            &DescribeOptions {
                detail: DescribeDetail::Standard,
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .expect("standard describe card");
        let seeds = standard_card.sections["clones"].data["seeds"]
            .as_array()
            .expect("clones.seeds array");
        let legacy_seed = seeds
            .iter()
            .find(|row| row["line"] == 10)
            .unwrap_or_else(|| panic!("expected legacy same-named seed at line 10 in {seeds:?}"));
        assert!(
            legacy_seed.get("handle").is_none(),
            "clones.seeds must omit unparseable handle key instead of emitting null: {legacy_seed:?}"
        );
        assert!(
            legacy_seed.get("file").is_none(),
            "clones.seeds must omit unparseable file key instead of emitting null: {legacy_seed:?}"
        );
        let valid_seed = seeds
            .iter()
            .find(|row| row["line"] == 1)
            .unwrap_or_else(|| panic!("expected valid seed at line 1 in {seeds:?}"));
        assert_eq!(valid_seed["handle"], "sym:src/alpha.rs#target_fn");
        assert_eq!(valid_seed["file"], "file:src/alpha.rs");
    }

    #[test]
    fn describe_unique_legacy_symbol_builds_card_without_handle() {
        let (root, db, _) = fixture();
        let bad_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/bad\\legacy.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: "h_bad_unique".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            bad_file,
            &[Symbol {
                name: "legacy_unique_fn".to_string(),
                qualified_name: "legacy_unique_fn".to_string(),
                kind: codesage_protocol::SymbolKind::Function,
                file_path: "src/bad\\legacy.rs".to_string(),
                line_start: 1,
                line_end: 5,
                col_start: 0,
                col_end: 0,
                signature: None,
                is_test: false,
                visibility: Some(codesage_protocol::Visibility::Public),
                overloaded: false,
                same_line_overload: false,
                rationale: Vec::new(),
            }],
        )
        .unwrap();

        let res = describe(
            root.path(),
            &db,
            "legacy_unique_fn",
            &DescribeOptions::default(),
        )
        .expect("uniquely resolved legacy symbol must build a card instead of E_INTERNAL");
        let sym_card = res
            .card
            .as_ref()
            .expect("card present for unique legacy symbol");
        assert_eq!(sym_card.handle, "");
        assert!(sym_card.sections.contains_key("identity"));
        assert_eq!(
            sym_card.sections["identity"].expand.arguments["target"],
            "src/bad\\legacy.rs:1"
        );
        assert_eq!(
            sym_card.sections["callees"].expand.arguments["target"],
            "src/bad\\legacy.rs:1"
        );
        assert_eq!(
            sym_card.sections["references"].expand.arguments["target"], "legacy_unique_fn",
            "find_references uses ResolveOptions::symbol() and must receive the symbol name, not path:line"
        );
        assert_eq!(
            sym_card.sections["clones"].expand.arguments["target"], "legacy_unique_fn",
            "find_similar uses ResolveOptions::symbol() and must receive the symbol name, not path:line"
        );
        assert_eq!(
            sym_card.sections["features"].expand.arguments["target"], "src/bad\\legacy.rs",
            "legacy symbol features expansion must target the file path rather than the symbol name"
        );
        let wire = serde_json::to_value(sym_card).unwrap();
        assert!(
            wire.get("handle").is_none(),
            "card with unparseable legacy handle must omit wire handle key: {wire}"
        );

        // When another file shares the same qualified name, a legacy symbol selected by
        // `path:line` preserves its `(file, line)` scope in `callees` so `bundle` does not
        // turn `E_AMBIGUOUS`.
        let other_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/other.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: "h_other".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            other_file,
            &[Symbol {
                name: "legacy_unique_fn".to_string(),
                qualified_name: "legacy_unique_fn".to_string(),
                kind: codesage_protocol::SymbolKind::Function,
                file_path: "src/other.rs".to_string(),
                line_start: 1,
                line_end: 5,
                col_start: 0,
                col_end: 0,
                signature: None,
                is_test: false,
                visibility: Some(codesage_protocol::Visibility::Public),
                overloaded: false,
                same_line_overload: false,
                rationale: Vec::new(),
            }],
        )
        .unwrap();
        let scoped_card = describe(
            root.path(),
            &db,
            "src/bad\\legacy.rs:1",
            &DescribeOptions::default(),
        )
        .unwrap()
        .card
        .unwrap();
        let callees_target = scoped_card.sections["callees"].expand.arguments["target"]
            .as_str()
            .unwrap();
        assert_eq!(callees_target, "src/bad\\legacy.rs:1");
        let bundled = crate::export_context_for_target(
            &db,
            &codesage_protocol::ExportRequest::from_target(
                callees_target.to_string(),
                false,
                10,
                false,
                true,
            ),
        )
        .expect("callees expansion on path:line must stay unambiguous")
        .expect("bundle must resolve legacy path:line target");
        assert!(
            bundled
                .symbol_definitions
                .iter()
                .any(|s| s.file_path == "src/bad\\legacy.rs" && s.name == "legacy_unique_fn"),
            "bundle must answer for the scoped legacy definition: {bundled:?}"
        );

        // Legacy paths prefixed with `cmd:` or parseable as target handles (e.g. `sym:...`)
        // must be `./`-prefixed in file expansions so resolvers do not misinterpret them.
        for (legacy_path, sym_name, expected_target) in [
            (
                "cmd:demo\\legacy.rs",
                "cmd_legacy_fn",
                "./cmd:demo\\legacy.rs",
            ),
            (
                "sym:src/a.php#Ns\\run",
                "sym_like_legacy_fn",
                "./sym:src/a.php#Ns\\run",
            ),
        ] {
            let legacy_file = db
                .upsert_file(&codesage_protocol::FileInfo {
                    path: legacy_path.to_string(),
                    language: codesage_protocol::Language::Rust,
                    content_hash: format!("h_{sym_name}"),
                    is_test: false,
                })
                .unwrap();
            db.insert_symbols(
                legacy_file,
                &[Symbol {
                    name: sym_name.to_string(),
                    qualified_name: sym_name.to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: legacy_path.to_string(),
                    line_start: 1,
                    line_end: 5,
                    col_start: 0,
                    col_end: 0,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: false,
                    same_line_overload: false,
                    rationale: Vec::new(),
                }],
            )
            .unwrap();
            let card = describe(root.path(), &db, sym_name, &DescribeOptions::default())
                .unwrap()
                .card
                .unwrap();
            let features_target = card.sections["features"].expand.arguments["target"]
                .as_str()
                .unwrap();
            assert_eq!(features_target, expected_target);
            let resolved_back =
                crate::resolver::resolve_target(&db, features_target, ResolveOptions::file())
                    .unwrap();
            assert_eq!(
                resolved_back.sole().and_then(|c| c.path.as_deref()),
                Some(legacy_path)
            );
        }

        // Two legacy definitions on the same line: neither card may emit a `path:line`
        // expansion that silently resolves to the other definition.
        let same_line_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/same\\line.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: "h_same_line".to_string(),
                is_test: false,
            })
            .unwrap();
        let make_same_line = |name: &str, col_start: u32| Symbol {
            name: name.to_string(),
            qualified_name: name.to_string(),
            kind: codesage_protocol::SymbolKind::Function,
            file_path: "src/same\\line.rs".to_string(),
            line_start: 4,
            line_end: 4,
            col_start,
            col_end: col_start + 10,
            signature: None,
            is_test: false,
            visibility: Some(codesage_protocol::Visibility::Public),
            overloaded: false,
            same_line_overload: false,
            rationale: Vec::new(),
        };
        db.insert_symbols(
            same_line_file,
            &[
                make_same_line("first_on_line", 0),
                make_same_line("second_on_line", 20),
            ],
        )
        .unwrap();
        for sym_name in ["first_on_line", "second_on_line"] {
            let same_card = describe(root.path(), &db, sym_name, &DescribeOptions::default())
                .unwrap()
                .card
                .unwrap();
            let id_target = same_card.sections["identity"].expand.arguments["target"]
                .as_str()
                .unwrap();
            let (_, resolved_syms) =
                resolve_symbols(&db, id_target, ResolveOptions::default()).unwrap();
            assert_eq!(
                resolved_syms.len(),
                1,
                "same-line expansion {id_target:?} for {sym_name} must resolve uniquely"
            );
            assert_eq!(
                resolved_syms[0].qualified_name, sym_name,
                "same-line expansion {id_target:?} must never silently select the other function"
            );
        }

        // Same-line legacy method whose qualified name (`Client.go`) collides with an indexed
        // root file must validate its fallback through `resolve_symbols` so `find_symbol` and
        // `bundle` never silently select file `Client.go`.
        db.upsert_file(&codesage_protocol::FileInfo {
            path: "Client.go".to_string(),
            language: codesage_protocol::Language::Go,
            content_hash: "h_client_go".to_string(),
            is_test: false,
        })
        .unwrap();
        let shadow_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/shadow\\client.js".to_string(),
                language: codesage_protocol::Language::JavaScript,
                content_hash: "h_shadow_client".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            shadow_file,
            &[
                Symbol {
                    name: "go".to_string(),
                    qualified_name: "Client.go".to_string(),
                    kind: codesage_protocol::SymbolKind::Method,
                    file_path: "src/shadow\\client.js".to_string(),
                    line_start: 4,
                    line_end: 6,
                    col_start: 0,
                    col_end: 10,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: false,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
                Symbol {
                    name: "stop".to_string(),
                    qualified_name: "Client.stop".to_string(),
                    kind: codesage_protocol::SymbolKind::Method,
                    file_path: "src/shadow\\client.js".to_string(),
                    line_start: 4,
                    line_end: 4,
                    col_start: 12,
                    col_end: 24,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: false,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
            ],
        )
        .unwrap();
        let shadowed_card = describe(root.path(), &db, "go", &DescribeOptions::default())
            .unwrap()
            .card
            .unwrap();
        for section_name in ["identity", "callees"] {
            let exp_target = shadowed_card.sections[section_name].expand.arguments["target"]
                .as_str()
                .unwrap();
            assert_ne!(
                exp_target, "Client.go",
                "{section_name} expansion must not fall back to shadowed root file name"
            );
            let (res, syms) = resolve_symbols(&db, exp_target, ResolveOptions::default()).unwrap();
            assert_eq!(res.kind, TargetKind::Symbol);
            assert_eq!(syms.len(), 1);
            assert_eq!(syms[0].qualified_name, "Client.go");
            assert_eq!(syms[0].file_path, "src/shadow\\client.js");
        }
        let find_res = crate::find_symbol(
            &db,
            &codesage_protocol::FindSymbolRequest {
                name: shadowed_card.sections["identity"].expand.arguments["target"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(find_res.target.unwrap().kind, TargetKind::Symbol);
        assert_eq!(find_res.results.len(), 1);
        assert_eq!(find_res.results[0].qualified_name, "Client.go");
        let bundle_res = crate::export_context_for_target(
            &db,
            &codesage_protocol::ExportRequest::from_target(
                shadowed_card.sections["callees"].expand.arguments["target"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                false,
                10,
                false,
                true,
            ),
        )
        .unwrap()
        .unwrap();
        assert!(
            bundle_res
                .symbol_definitions
                .iter()
                .any(|s| s.file_path == "src/shadow\\client.js" && s.qualified_name == "Client.go"),
            "callees bundle must answer for Client.go symbol, not root file Client.go: {bundle_res:?}"
        );

        // Even when BOTH `Client.go` and `go` are indexed files, describing via a unique
        // interior line (`src/shadow\client.js:5`) must fall back to the validated caller target.
        db.upsert_file(&codesage_protocol::FileInfo {
            path: "go".to_string(),
            language: codesage_protocol::Language::Go,
            content_hash: "h_go_file".to_string(),
            is_test: false,
        })
        .unwrap();
        let line_card = describe(
            root.path(),
            &db,
            "src/shadow\\client.js:5",
            &DescribeOptions::default(),
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            line_card.sections["identity"].expand.arguments["target"],
            "src/shadow\\client.js:5"
        );
        assert_eq!(
            line_card.sections["callees"].expand.arguments["target"],
            "src/shadow\\client.js:5"
        );

        // Legacy qualified symbol (`ns::run`, bare name `run`) with a bare `run()` call:
        // `references` expansion must send the bare reference spelling (`run`), matching
        // `WalkCache::references`, so expanding the card never drops bare calls counted on it.
        let qual_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/qual\\legacy.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: "h_qual_legacy".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            qual_file,
            &[Symbol {
                name: "run_bare_target".to_string(),
                qualified_name: "ns::run_bare_target".to_string(),
                kind: codesage_protocol::SymbolKind::Function,
                file_path: "src/qual\\legacy.rs".to_string(),
                line_start: 1,
                line_end: 3,
                col_start: 0,
                col_end: 10,
                signature: None,
                is_test: false,
                visibility: Some(codesage_protocol::Visibility::Public),
                overloaded: false,
                same_line_overload: false,
                rationale: Vec::new(),
            }],
        )
        .unwrap();
        db.insert_references(
            qual_file,
            &[codesage_protocol::Reference {
                from_file: "src/qual\\legacy.rs".to_string(),
                from_symbol: None,
                to_name: "run_bare_target".to_string(),
                kind: ReferenceKind::Call,
                line: 2,
                col: 4,
                lazy: false,
                type_checking: false,
                is_test: false,
                to: None,
                from_line: None,
                macro_mask: 0,
            }],
        )
        .unwrap();
        let qual_card = describe(
            root.path(),
            &db,
            "ns::run_bare_target",
            &DescribeOptions::default(),
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            qual_card.sections["references"].data["by_kind"]["call"]["product"],
            1
        );
        let refs_target = qual_card.sections["references"].expand.arguments["target"]
            .as_str()
            .unwrap();
        assert_eq!(refs_target, "run_bare_target");
        let expanded_refs = crate::find_references(
            &db,
            &codesage_protocol::FindReferencesRequest {
                symbol_name: refs_target.to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert!(
            expanded_refs
                .results
                .iter()
                .any(|r| r.from_file == "src/qual\\legacy.rs" && r.to_name == "run_bare_target"),
            "expanding references must include bare calls counted on the card: {expanded_refs:?}"
        );

        // Resolved legacy callees and callers whose paths cannot form handles must still be
        // counted in `callees.total` and `references.callers_total` while omitting invalid
        // handles from `top` and `callers`.
        let caller_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/normal_caller.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: "h_normal_caller".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            caller_file,
            &[Symbol {
                name: "invokes_legacy_only".to_string(),
                qualified_name: "invokes_legacy_only".to_string(),
                kind: codesage_protocol::SymbolKind::Function,
                file_path: "src/normal_caller.rs".to_string(),
                line_start: 1,
                line_end: 5,
                col_start: 0,
                col_end: 10,
                signature: None,
                is_test: false,
                visibility: Some(codesage_protocol::Visibility::Public),
                overloaded: false,
                same_line_overload: false,
                rationale: Vec::new(),
            }],
        )
        .unwrap();
        db.insert_references(
            caller_file,
            &[codesage_protocol::Reference {
                from_file: "src/normal_caller.rs".to_string(),
                from_symbol: Some("invokes_legacy_only".to_string()),
                to_name: "run_bare_target".to_string(),
                kind: ReferenceKind::Call,
                line: 3,
                col: 4,
                lazy: false,
                type_checking: false,
                is_test: false,
                to: None,
                from_line: None,
                macro_mask: 0,
            }],
        )
        .unwrap();
        // Also record a legacy caller calling `invokes_legacy_only` to verify `callers_total`.
        db.insert_references(
            qual_file,
            &[codesage_protocol::Reference {
                from_file: "src/qual\\legacy.rs".to_string(),
                from_symbol: Some("ns::run_bare_target".to_string()),
                to_name: "invokes_legacy_only".to_string(),
                kind: ReferenceKind::Call,
                line: 3,
                col: 4,
                lazy: false,
                type_checking: false,
                is_test: false,
                to: None,
                from_line: None,
                macro_mask: 0,
            }],
        )
        .unwrap();
        let caller_card = describe(
            root.path(),
            &db,
            "invokes_legacy_only",
            &DescribeOptions::default(),
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            caller_card.sections["callees"].data["total"], 1,
            "resolved legacy callee must be counted in callees.total"
        );
        assert_eq!(
            caller_card.sections["callees"].data["top"],
            json!([]),
            "unparseable legacy callee handle must be omitted from callees.top"
        );
        assert_eq!(
            caller_card.sections["references"].data["callers_total"], 1,
            "legacy caller must be counted in references.callers_total"
        );
        assert_eq!(
            caller_card.sections["references"].data["callers"],
            json!([]),
            "unparseable legacy caller handle must be omitted from references.callers"
        );

        // Two same-file caller overloads calling the same target must be counted separately
        // in `references.callers_total` and carry disambiguated `@line` handles.
        let overload_caller_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/overloaded_callers.cpp".to_string(),
                language: codesage_protocol::Language::Cpp,
                content_hash: "h_overload_callers".to_string(),
                is_test: false,
            })
            .unwrap();
        let make_overload = |line_start: u32, line_end: u32| Symbol {
            name: "dispatch".to_string(),
            qualified_name: "dispatch".to_string(),
            kind: codesage_protocol::SymbolKind::Function,
            file_path: "src/overloaded_callers.cpp".to_string(),
            line_start,
            line_end,
            col_start: 0,
            col_end: 10,
            signature: None,
            is_test: false,
            visibility: Some(codesage_protocol::Visibility::Public),
            overloaded: true,
            same_line_overload: false,
            rationale: Vec::new(),
        };
        db.insert_symbols(
            overload_caller_file,
            &[
                make_overload(1, 3),
                make_overload(5, 7),
                Symbol {
                    name: "shared_callee_target".to_string(),
                    qualified_name: "shared_callee_target".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/overloaded_callers.cpp".to_string(),
                    line_start: 10,
                    line_end: 12,
                    col_start: 0,
                    col_end: 10,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: false,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
            ],
        )
        .unwrap();
        db.insert_references(
            overload_caller_file,
            &[
                codesage_protocol::Reference {
                    from_file: "src/overloaded_callers.cpp".to_string(),
                    from_symbol: Some("dispatch".to_string()),
                    to_name: "shared_callee_target".to_string(),
                    kind: ReferenceKind::Call,
                    line: 2,
                    col: 4,
                    lazy: false,
                    type_checking: false,
                    is_test: false,
                    to: None,
                    from_line: None,
                    macro_mask: 0,
                },
                codesage_protocol::Reference {
                    from_file: "src/overloaded_callers.cpp".to_string(),
                    from_symbol: Some("dispatch".to_string()),
                    to_name: "shared_callee_target".to_string(),
                    kind: ReferenceKind::Call,
                    line: 6,
                    col: 4,
                    lazy: false,
                    type_checking: false,
                    is_test: false,
                    to: None,
                    from_line: None,
                    macro_mask: 0,
                },
            ],
        )
        .unwrap();
        let overloaded_target_card = describe(
            root.path(),
            &db,
            "shared_callee_target",
            &DescribeOptions {
                detail: DescribeDetail::Standard,
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            overloaded_target_card.sections["references"].data["callers_total"], 2,
            "distinct same-file caller overloads must not be merged into one caller"
        );
        assert_eq!(
            overloaded_target_card.sections["references"].data["callers"],
            json!([
                "sym:src/overloaded_callers.cpp#dispatch@1",
                "sym:src/overloaded_callers.cpp#dispatch@5",
            ])
        );

        // Two caller overloads declared on the SAME line must still count as two callers
        // in `callers_total` (disambiguated by column span) while omitting the colliding
        // `@1` handle from `callers`, and a third unique-line overload keeps its `@5` handle.
        let same_line_caller_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/same_line_callers.cpp".to_string(),
                language: codesage_protocol::Language::Cpp,
                content_hash: "h_same_line_callers".to_string(),
                is_test: false,
            })
            .unwrap();
        let make_inline_ov =
            |line_start: u32, line_end: u32, col_start: u32, col_end: u32| Symbol {
                name: "inline_ov".to_string(),
                qualified_name: "inline_ov".to_string(),
                kind: codesage_protocol::SymbolKind::Function,
                file_path: "src/same_line_callers.cpp".to_string(),
                line_start,
                line_end,
                col_start,
                col_end,
                signature: None,
                is_test: false,
                visibility: Some(codesage_protocol::Visibility::Public),
                overloaded: true,
                same_line_overload: false,
                rationale: Vec::new(),
            };
        db.insert_symbols(
            same_line_caller_file,
            &[
                make_inline_ov(1, 1, 0, 25),
                make_inline_ov(1, 1, 27, 55),
                make_inline_ov(5, 7, 0, 20),
                Symbol {
                    name: "same_line_callee_target".to_string(),
                    qualified_name: "same_line_callee_target".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/same_line_callers.cpp".to_string(),
                    line_start: 10,
                    line_end: 12,
                    col_start: 0,
                    col_end: 10,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: false,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
            ],
        )
        .unwrap();
        db.insert_references(
            same_line_caller_file,
            &[
                codesage_protocol::Reference {
                    from_file: "src/same_line_callers.cpp".to_string(),
                    from_symbol: Some("inline_ov".to_string()),
                    to_name: "same_line_callee_target".to_string(),
                    kind: ReferenceKind::Call,
                    line: 1,
                    col: 12,
                    lazy: false,
                    type_checking: false,
                    is_test: false,
                    to: None,
                    from_line: None,
                    macro_mask: 0,
                },
                codesage_protocol::Reference {
                    from_file: "src/same_line_callers.cpp".to_string(),
                    from_symbol: Some("inline_ov".to_string()),
                    to_name: "same_line_callee_target".to_string(),
                    kind: ReferenceKind::Call,
                    line: 1,
                    col: 40,
                    lazy: false,
                    type_checking: false,
                    is_test: false,
                    to: None,
                    from_line: None,
                    macro_mask: 0,
                },
                codesage_protocol::Reference {
                    from_file: "src/same_line_callers.cpp".to_string(),
                    from_symbol: Some("inline_ov".to_string()),
                    to_name: "same_line_callee_target".to_string(),
                    kind: ReferenceKind::Call,
                    line: 6,
                    col: 4,
                    lazy: false,
                    type_checking: false,
                    is_test: false,
                    to: None,
                    from_line: None,
                    macro_mask: 0,
                },
            ],
        )
        .unwrap();
        let same_line_target_card = describe(
            root.path(),
            &db,
            "same_line_callee_target",
            &DescribeOptions {
                detail: DescribeDetail::Standard,
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            same_line_target_card.sections["references"].data["callers_total"], 3,
            "both same-line caller overloads plus the unique-line overload must count separately"
        );
        assert_eq!(
            same_line_target_card.sections["references"].data["callers"],
            json!(["sym:src/same_line_callers.cpp#inline_ov@5"]),
            "colliding same-line @1 caller handle must be omitted while unique @5 stays"
        );

        // An ordinary global `run()` on the same line as two `ns::run` overloads must NOT
        // be hidden by the overloads' bare-name bucket.
        let ns_shadow_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/ns_shadow.cpp".to_string(),
                language: codesage_protocol::Language::Cpp,
                content_hash: "h_ns_shadow".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            ns_shadow_file,
            &[
                Symbol {
                    name: "run".to_string(),
                    qualified_name: "ns::run".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/ns_shadow.cpp".to_string(),
                    line_start: 1,
                    line_end: 1,
                    col_start: 0,
                    col_end: 15,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: true,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
                Symbol {
                    name: "run".to_string(),
                    qualified_name: "ns::run".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/ns_shadow.cpp".to_string(),
                    line_start: 1,
                    line_end: 1,
                    col_start: 17,
                    col_end: 35,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: true,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
                Symbol {
                    name: "run".to_string(),
                    qualified_name: "run".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/ns_shadow.cpp".to_string(),
                    line_start: 1,
                    line_end: 1,
                    col_start: 37,
                    col_end: 65,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: false,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
                Symbol {
                    name: "global_caller_target".to_string(),
                    qualified_name: "global_caller_target".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/ns_shadow.cpp".to_string(),
                    line_start: 4,
                    line_end: 6,
                    col_start: 0,
                    col_end: 10,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: false,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
            ],
        )
        .unwrap();
        db.insert_references(
            ns_shadow_file,
            &[codesage_protocol::Reference {
                from_file: "src/ns_shadow.cpp".to_string(),
                from_symbol: Some("run".to_string()),
                to_name: "global_caller_target".to_string(),
                kind: ReferenceKind::Call,
                line: 1,
                col: 50,
                lazy: false,
                type_checking: false,
                is_test: false,
                to: None,
                from_line: None,
                macro_mask: 0,
            }],
        )
        .unwrap();
        let ns_shadow_card = describe(
            root.path(),
            &db,
            "global_caller_target",
            &DescribeOptions {
                detail: DescribeDetail::Standard,
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            ns_shadow_card.sections["references"].data["callers_total"],
            1
        );
        assert_eq!(
            ns_shadow_card.sections["references"].data["callers"],
            json!(["sym:src/ns_shadow.cpp#run"]),
            "ordinary global caller must not be suppressed by namespaced same-line overloads"
        );

        // Rust same-line function + macro pair: a normal call resolves only to the function,
        // but `callees.top` must omit the colliding `@1` handle while keeping `callees.total == 1`.
        let rust_pair_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/fn_macro_pair.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: "h_fn_macro_pair".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            rust_pair_file,
            &[
                Symbol {
                    name: "pair_sym".to_string(),
                    qualified_name: "pair_sym".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/fn_macro_pair.rs".to_string(),
                    line_start: 1,
                    line_end: 1,
                    col_start: 0,
                    col_end: 15,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: true,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
                Symbol {
                    name: "pair_sym".to_string(),
                    qualified_name: "pair_sym".to_string(),
                    kind: codesage_protocol::SymbolKind::Macro,
                    file_path: "src/fn_macro_pair.rs".to_string(),
                    line_start: 1,
                    line_end: 1,
                    col_start: 17,
                    col_end: 40,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: true,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
                Symbol {
                    name: "calls_pair_sym".to_string(),
                    qualified_name: "calls_pair_sym".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/fn_macro_pair.rs".to_string(),
                    line_start: 3,
                    line_end: 6,
                    col_start: 0,
                    col_end: 10,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: false,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
            ],
        )
        .unwrap();
        db.insert_references(
            rust_pair_file,
            &[codesage_protocol::Reference {
                from_file: "src/fn_macro_pair.rs".to_string(),
                from_symbol: Some("calls_pair_sym".to_string()),
                to_name: "pair_sym".to_string(),
                kind: ReferenceKind::Call,
                line: 4,
                col: 4,
                lazy: false,
                type_checking: false,
                is_test: false,
                to: None,
                from_line: None,
                macro_mask: 0,
            }],
        )
        .unwrap();
        let pair_card = describe(
            root.path(),
            &db,
            "calls_pair_sym",
            &DescribeOptions {
                detail: DescribeDetail::Standard,
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(pair_card.sections["callees"].data["total"], 1);
        assert_eq!(
            pair_card.sections["callees"].data["top"],
            json!([]),
            "colliding same-line fn/macro @1 handle must be omitted from callees.top"
        );
        // The file card's `public_api` and `symbols` rows for that same-line fn/macro pair
        // must also omit the colliding `@1` handle while keeping totals and unique handles.
        let pair_file_card = describe(
            root.path(),
            &db,
            "file:src/fn_macro_pair.rs",
            &DescribeOptions {
                detail: DescribeDetail::Full,
                sections: Some(vec!["public_api".to_string(), "symbols".to_string()]),
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(pair_file_card.sections["public_api"].data["total"], 3);
        let pub_handles: Vec<_> = pair_file_card.sections["public_api"].data["symbols"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|r| r.get("handle").and_then(|v| v.as_str()))
            .collect();
        assert_eq!(pub_handles, vec!["sym:src/fn_macro_pair.rs#calls_pair_sym"]);
        let sym_handles: Vec<_> = pair_file_card.sections["symbols"].data["top"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|r| r.get("handle").and_then(|v| v.as_str()))
            .collect();
        assert_eq!(sym_handles, vec!["sym:src/fn_macro_pair.rs#calls_pair_sym"]);

        // Exclusive end columns: `fn run() { fn run() { sink(); }sink(); }` places the outer
        // call at exact col == inner.col_end; it must attribute to the outer function so
        // `callers_total == 2`, not 1.
        let nested_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/nested_excl.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: "h_nested_excl".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            nested_file,
            &[
                Symbol {
                    name: "run".to_string(),
                    qualified_name: "run".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/nested_excl.rs".to_string(),
                    line_start: 1,
                    line_end: 1,
                    col_start: 0,
                    col_end: 41,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: true,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
                Symbol {
                    name: "run".to_string(),
                    qualified_name: "run".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/nested_excl.rs".to_string(),
                    line_start: 1,
                    line_end: 1,
                    col_start: 11,
                    col_end: 33,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: true,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
                Symbol {
                    name: "nested_sink".to_string(),
                    qualified_name: "nested_sink".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/nested_excl.rs".to_string(),
                    line_start: 3,
                    line_end: 5,
                    col_start: 0,
                    col_end: 10,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: false,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
            ],
        )
        .unwrap();
        db.insert_references(
            nested_file,
            &[
                codesage_protocol::Reference {
                    from_file: "src/nested_excl.rs".to_string(),
                    from_symbol: Some("run".to_string()),
                    to_name: "nested_sink".to_string(),
                    kind: ReferenceKind::Call,
                    line: 1,
                    col: 22,
                    lazy: false,
                    type_checking: false,
                    is_test: false,
                    to: None,
                    from_line: None,
                    macro_mask: 0,
                },
                codesage_protocol::Reference {
                    from_file: "src/nested_excl.rs".to_string(),
                    from_symbol: Some("run".to_string()),
                    to_name: "nested_sink".to_string(),
                    kind: ReferenceKind::Call,
                    line: 1,
                    col: 33,
                    lazy: false,
                    type_checking: false,
                    is_test: false,
                    to: None,
                    from_line: None,
                    macro_mask: 0,
                },
            ],
        )
        .unwrap();
        let nested_card = describe(
            root.path(),
            &db,
            "nested_sink",
            &DescribeOptions {
                detail: DescribeDetail::Standard,
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            nested_card.sections["references"].data["callers_total"], 2,
            "call starting at inner.col_end must belong to the enclosing outer caller"
        );
        assert_eq!(
            nested_card.sections["references"].data["callers"],
            json!([]),
            "colliding same-line @1 handles must stay omitted"
        );
        let nested_file_card = describe(
            root.path(),
            &db,
            "src/nested_excl.rs",
            &DescribeOptions {
                detail: DescribeDetail::Standard,
                sections: Some(vec!["symbols".to_string(), "public_api".to_string()]),
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        let sym_rows = nested_file_card.sections["symbols"].data["top"]
            .as_array()
            .unwrap();
        let handleless_syms: Vec<_> = sym_rows
            .iter()
            .filter(|row| row.get("handle").is_none())
            .collect();
        assert_eq!(handleless_syms.len(), 2, "{sym_rows:?}");
        let mut sym_cols: Vec<u64> = handleless_syms
            .iter()
            .map(|row| {
                assert_eq!(row["name"], "run", "{row}");
                assert_eq!(row["line"], 1, "{row}");
                row["col"].as_u64().unwrap()
            })
            .collect();
        sym_cols.sort_unstable();
        assert_eq!(sym_cols, vec![0, 11], "{sym_rows:?}");
        let api_rows = nested_file_card.sections["public_api"].data["symbols"]
            .as_array()
            .unwrap();
        let handleless_api: Vec<_> = api_rows
            .iter()
            .filter(|row| row.get("handle").is_none())
            .collect();
        assert_eq!(handleless_api.len(), 2, "{api_rows:?}");
        let mut api_cols: Vec<u64> = handleless_api
            .iter()
            .map(|row| {
                assert_eq!(row["name"], "run", "{row}");
                assert_eq!(row["line"], 1, "{row}");
                row["col"].as_u64().unwrap()
            })
            .collect();
        api_cols.sort_unstable();
        assert_eq!(api_cols, vec![0, 11], "{api_rows:?}");

        // Two distinct qualified functions (`a::clone_run` lines 1..=5, `b::clone_run` lines
        // 1..=1) starting on the same line: the clone cache must distinguish them by `line_end`
        // so `b::clone_run`'s clone row receives `sym:...#b::clone_run` (not `a::clone_run`),
        // and omit `handle` when two definitions share the exact same `(line_start, line_end, kind, name)`.
        let clone_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/clone_same_start.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: "h_clone_same_start".to_string(),
                is_test: false,
            })
            .unwrap();
        let clone_seed_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/clone_seed.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: "h_clone_seed".to_string(),
                is_test: false,
            })
            .unwrap();
        let make_clone_sym =
            |path: &str, name: &str, qual: &str, line_start: u32, line_end: u32| Symbol {
                name: name.to_string(),
                qualified_name: qual.to_string(),
                kind: codesage_protocol::SymbolKind::Function,
                file_path: path.to_string(),
                line_start,
                line_end,
                col_start: 0,
                col_end: 20,
                signature: None,
                is_test: false,
                visibility: Some(codesage_protocol::Visibility::Public),
                overloaded: false,
                same_line_overload: false,
                rationale: Vec::new(),
            };
        db.insert_symbols(
            clone_seed_file,
            &[make_clone_sym(
                "src/clone_seed.rs",
                "seed_clone_target",
                "seed_clone_target",
                1,
                5,
            )],
        )
        .unwrap();
        db.insert_symbols(
            clone_file,
            &[
                make_clone_sym("src/clone_same_start.rs", "clone_run", "a::clone_run", 1, 5),
                make_clone_sym("src/clone_same_start.rs", "clone_run", "b::clone_run", 1, 1),
                make_clone_sym(
                    "src/clone_same_start.rs",
                    "ambig_run",
                    "c::ambig_run",
                    10,
                    10,
                ),
                make_clone_sym(
                    "src/clone_same_start.rs",
                    "ambig_run",
                    "d::ambig_run",
                    10,
                    10,
                ),
            ],
        )
        .unwrap();
        let shared_fp = [42u64; 64];
        let mut slightly_lower_fp = [42u64; 64];
        for slot in slightly_lower_fp.iter_mut().take(4) {
            *slot = 99;
        }
        db.insert_fingerprints(
            clone_seed_file,
            &[codesage_storage::db::FingerprintInput {
                name: "seed_clone_target",
                kind: "function",
                line_start: 1,
                line_end: 5,
                leaf_count: 40,
                fp: &shared_fp,
            }],
        )
        .unwrap();
        db.insert_fingerprints(
            clone_file,
            &[
                codesage_storage::db::FingerprintInput {
                    name: "clone_run",
                    kind: "function",
                    line_start: 1,
                    line_end: 5,
                    leaf_count: 40,
                    fp: &slightly_lower_fp,
                },
                codesage_storage::db::FingerprintInput {
                    name: "clone_run",
                    kind: "function",
                    line_start: 1,
                    line_end: 1,
                    leaf_count: 40,
                    fp: &shared_fp,
                },
                codesage_storage::db::FingerprintInput {
                    name: "ambig_run",
                    kind: "function",
                    line_start: 10,
                    line_end: 10,
                    leaf_count: 40,
                    fp: &shared_fp,
                },
            ],
        )
        .unwrap();
        let clone_card = describe(
            root.path(),
            &db,
            "seed_clone_target",
            &DescribeOptions {
                detail: DescribeDetail::Standard,
                sections: Some(vec!["clones".to_string()]),
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        let clone_rows: Vec<_> = clone_card.sections["clones"].data["top"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                (
                    row["handle"].as_str().unwrap().to_string(),
                    row["jaccard"].as_f64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            clone_rows.len(),
            2,
            "both a::clone_run (1..5) and b::clone_run (1..1) must stay distinct while ambig_run is omitted: {:?}",
            clone_card.sections["clones"].data
        );
        assert_eq!(clone_rows[0].0, "sym:src/clone_same_start.rs#b::clone_run");
        assert!((clone_rows[0].1 - 1.0).abs() < 1e-6);
        assert_eq!(clone_rows[1].0, "sym:src/clone_same_start.rs#a::clone_run");
        assert!((clone_rows[1].1 - (60.0 / 64.0)).abs() < 1e-6);

        let (same_start_sim, same_start_seeds) =
            crate::similar::find_similar_with_seeds(&db, "clone_run", 0.85, 10).unwrap();
        assert_eq!(
            same_start_seeds.len(),
            2,
            "seed deduplication must keep both same-start definitions with distinct line_end: {same_start_seeds:?}"
        );
        assert!(
            same_start_sim
                .results
                .iter()
                .any(|r| r.file_path == "src/clone_same_start.rs"
                    && r.line_start == 1
                    && r.line_end == 5)
                && same_start_sim
                    .results
                    .iter()
                    .any(|r| r.file_path == "src/clone_same_start.rs"
                        && r.line_start == 1
                        && r.line_end == 1),
            "same-start definitions with distinct line_end must stay distinct in find_similar: {:?}",
            same_start_sim.results
        );

        // Interior `path:line` uniquely selecting one of two same-line-start overloads must
        // preserve that working `path:line` in `identity` and `callees` expansions rather than
        // replacing it with the colliding `@1` handle.
        let interior_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/interior_ov.cpp".to_string(),
                language: codesage_protocol::Language::Cpp,
                content_hash: "h_interior_ov".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            interior_file,
            &[
                Symbol {
                    name: "split_ov".to_string(),
                    qualified_name: "split_ov".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/interior_ov.cpp".to_string(),
                    line_start: 1,
                    line_end: 5,
                    col_start: 0,
                    col_end: 20,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: true,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
                Symbol {
                    name: "split_ov".to_string(),
                    qualified_name: "split_ov".to_string(),
                    kind: codesage_protocol::SymbolKind::Function,
                    file_path: "src/interior_ov.cpp".to_string(),
                    line_start: 1,
                    line_end: 1,
                    col_start: 22,
                    col_end: 45,
                    signature: None,
                    is_test: false,
                    visibility: Some(codesage_protocol::Visibility::Public),
                    overloaded: true,
                    same_line_overload: false,
                    rationale: Vec::new(),
                },
            ],
        )
        .unwrap();
        let interior_card = describe(
            root.path(),
            &db,
            "src/interior_ov.cpp:3",
            &DescribeOptions::default(),
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            interior_card.handle, "",
            "card for colliding same-line overload must omit ambiguous @1 handle"
        );
        assert_eq!(
            interior_card.sections["identity"].expand.arguments["target"],
            "src/interior_ov.cpp:3"
        );
        assert_eq!(
            interior_card.sections["callees"].expand.arguments["target"],
            "src/interior_ov.cpp:3"
        );
        let interior_bundle = crate::export_context_for_target(
            &db,
            &codesage_protocol::ExportRequest::from_target(
                interior_card.sections["callees"].expand.arguments["target"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                false,
                10,
                false,
                true,
            ),
        )
        .expect("callees expansion preserving interior path:line must stay unambiguous")
        .expect("bundle must resolve interior path:line target");
        assert!(
            interior_bundle
                .symbol_definitions
                .iter()
                .any(|s| s.file_path == "src/interior_ov.cpp" && s.line_end == 5),
            "bundle must answer for the interior-line overload: {interior_bundle:?}"
        );
    }

    #[test]
    fn legacy_bare_caller_inside_overloaded_namespaced_fn_does_not_link_to_global() {
        use codesage_protocol::{Reference, SymbolKind, Visibility};

        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let file_id = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/ns_caller.cpp".to_string(),
                language: codesage_protocol::Language::Cpp,
                content_hash: "h_ns_caller".to_string(),
                is_test: false,
            })
            .unwrap();
        let make_sym = |name: &str, qualified: &str, line_start: u32, line_end: u32| Symbol {
            name: name.to_string(),
            qualified_name: qualified.to_string(),
            kind: SymbolKind::Function,
            file_path: "src/ns_caller.cpp".to_string(),
            line_start,
            line_end,
            col_start: 0,
            col_end: 20,
            rationale: Vec::new(),
            visibility: Some(Visibility::Public),
            signature: None,
            is_test: false,
            overloaded: false,
            same_line_overload: false,
        };
        db.insert_symbols(
            file_id,
            &[
                make_sym("run", "run", 1, 5),
                make_sym("run", "ns::run", 10, 15),
                make_sym("run", "ns::run", 20, 25),
                make_sym("target_fn", "target_fn", 30, 32),
            ],
        )
        .unwrap();
        // Legacy reference row inside overloaded `ns::run` (lines 10-15) recorded
        // with bare `from_symbol = Some("run")`, alongside a global `fn run()` at
        // lines 1-5 that does NOT call `target_fn`.
        db.insert_references(
            file_id,
            &[Reference {
                macro_mask: 0,
                from_file: "src/ns_caller.cpp".to_string(),
                from_symbol: Some("run".to_string()),
                to_name: "target_fn".to_string(),
                kind: ReferenceKind::Call,
                line: 12,
                col: 4,
                lazy: false,
                type_checking: false,
                is_test: false,
                to: None,
                from_line: None,
            }],
        )
        .unwrap();

        let card = describe(
            root.path(),
            &db,
            "sym:src/ns_caller.cpp#target_fn",
            &DescribeOptions {
                detail: DescribeDetail::Full,
                sections: Some(vec!["references".to_string()]),
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            card.sections["references"].data["callers"],
            json!(["sym:src/ns_caller.cpp#ns::run@10"]),
            "legacy bare caller inside ns::run must resolve to ns::run@10, not global run"
        );

        let refs = crate::find_references(
            &db,
            &codesage_protocol::FindReferencesRequest {
                symbol_name: "sym:src/ns_caller.cpp#target_fn".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(refs.results.len(), 1);
        assert_eq!(
            refs.results[0].from_handle(),
            None,
            "bare `from_symbol` pointing inside `ns::run` must not emit global `sym:...#run`"
        );

        // Same-line case: global `run` ends at col 13 on line 1 while `ns::run`
        // spans cols 20..50 on the same line. A bare `run` call at col 35 must
        // match `ns::run`'s exact span instead of global `run`'s line fallback,
        // while a call at col 8 inside global `run` still emits `#run`.
        let same_line_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/same_line_ns.cpp".to_string(),
                language: codesage_protocol::Language::Cpp,
                content_hash: "h_same_line_ns".to_string(),
                is_test: false,
            })
            .unwrap();
        let make_col =
            |name: &str, qualified: &str, line: u32, col_start: u32, col_end: u32| Symbol {
                name: name.to_string(),
                qualified_name: qualified.to_string(),
                kind: SymbolKind::Function,
                file_path: "src/same_line_ns.cpp".to_string(),
                line_start: line,
                line_end: line,
                col_start,
                col_end,
                rationale: Vec::new(),
                visibility: Some(Visibility::Public),
                signature: None,
                is_test: false,
                overloaded: false,
                same_line_overload: false,
            };
        db.insert_symbols(
            same_line_file,
            &[
                make_col("run", "run", 1, 0, 13),
                make_col("run", "ns::run", 1, 20, 50),
                make_col("run", "ns::run", 2, 0, 20),
                make_col("same_line_target", "same_line_target", 5, 0, 20),
                make_col("global_target", "global_target", 6, 0, 20),
            ],
        )
        .unwrap();
        db.insert_references(
            same_line_file,
            &[
                Reference {
                    macro_mask: 0,
                    from_file: "src/same_line_ns.cpp".to_string(),
                    from_symbol: Some("run".to_string()),
                    to_name: "same_line_target".to_string(),
                    kind: ReferenceKind::Call,
                    line: 1,
                    col: 35,
                    lazy: false,
                    type_checking: false,
                    is_test: false,
                    to: None,
                    from_line: None,
                },
                Reference {
                    macro_mask: 0,
                    from_file: "src/same_line_ns.cpp".to_string(),
                    from_symbol: Some("run".to_string()),
                    to_name: "global_target".to_string(),
                    kind: ReferenceKind::Call,
                    line: 1,
                    col: 8,
                    lazy: false,
                    type_checking: false,
                    is_test: false,
                    to: None,
                    from_line: None,
                },
            ],
        )
        .unwrap();

        let same_card = describe(
            root.path(),
            &db,
            "sym:src/same_line_ns.cpp#same_line_target",
            &DescribeOptions {
                detail: DescribeDetail::Full,
                sections: Some(vec!["references".to_string()]),
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            same_card.sections["references"].data["callers"],
            json!(["sym:src/same_line_ns.cpp#ns::run@1"]),
            "same-line bare caller inside ns::run must beat global run's line-only fallback"
        );
        let same_refs = crate::find_references(
            &db,
            &codesage_protocol::FindReferencesRequest {
                symbol_name: "sym:src/same_line_ns.cpp#same_line_target".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(same_refs.results.len(), 1);
        assert_eq!(same_refs.results[0].from_handle(), None);

        let global_refs = crate::find_references(
            &db,
            &codesage_protocol::FindReferencesRequest {
                symbol_name: "sym:src/same_line_ns.cpp#global_target".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(global_refs.results.len(), 1);
        assert_eq!(
            global_refs.results[0]
                .from_handle()
                .map(|h| h.to_string())
                .as_deref(),
            Some("sym:src/same_line_ns.cpp#run")
        );

        // Nested case: a local class's `Worker::run` (lines 10..15) sits inside
        // global `fn run()` (lines 1..30). A legacy bare `run` call at line 12
        // must select the innermost `Worker::run` span rather than outer `run`,
        // while a call at line 3 outside `Worker::run` still selects global `run`.
        let nested_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/nested_local.cpp".to_string(),
                language: codesage_protocol::Language::Cpp,
                content_hash: "h_nested_local".to_string(),
                is_test: false,
            })
            .unwrap();
        let make_nested = |name: &str, qualified: &str, line_start: u32, line_end: u32| Symbol {
            name: name.to_string(),
            qualified_name: qualified.to_string(),
            kind: SymbolKind::Function,
            file_path: "src/nested_local.cpp".to_string(),
            line_start,
            line_end,
            col_start: 0,
            col_end: 20,
            rationale: Vec::new(),
            visibility: Some(Visibility::Public),
            signature: None,
            is_test: false,
            overloaded: false,
            same_line_overload: false,
        };
        db.insert_symbols(
            nested_file,
            &[
                make_nested("run", "run", 1, 30),
                make_nested("run", "Worker::run", 10, 15),
                make_nested("nested_inner_target", "nested_inner_target", 40, 42),
                make_nested("nested_outer_target", "nested_outer_target", 45, 47),
            ],
        )
        .unwrap();
        db.insert_references(
            nested_file,
            &[
                Reference {
                    macro_mask: 0,
                    from_file: "src/nested_local.cpp".to_string(),
                    from_symbol: Some("run".to_string()),
                    to_name: "nested_inner_target".to_string(),
                    kind: ReferenceKind::Call,
                    line: 12,
                    col: 4,
                    lazy: false,
                    type_checking: false,
                    is_test: false,
                    to: None,
                    from_line: None,
                },
                Reference {
                    macro_mask: 0,
                    from_file: "src/nested_local.cpp".to_string(),
                    from_symbol: Some("run".to_string()),
                    to_name: "nested_outer_target".to_string(),
                    kind: ReferenceKind::Call,
                    line: 3,
                    col: 4,
                    lazy: false,
                    type_checking: false,
                    is_test: false,
                    to: None,
                    from_line: None,
                },
            ],
        )
        .unwrap();

        let inner_card = describe(
            root.path(),
            &db,
            "sym:src/nested_local.cpp#nested_inner_target",
            &DescribeOptions {
                detail: DescribeDetail::Full,
                sections: Some(vec!["references".to_string()]),
                ..DescribeOptions::default()
            },
        )
        .unwrap()
        .card
        .unwrap();
        assert_eq!(
            inner_card.sections["references"].data["callers"],
            json!(["sym:src/nested_local.cpp#Worker::run"]),
            "innermost Worker::run must beat enclosing global run"
        );
        let inner_refs = crate::find_references(
            &db,
            &codesage_protocol::FindReferencesRequest {
                symbol_name: "sym:src/nested_local.cpp#nested_inner_target".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(inner_refs.results.len(), 1);
        assert_eq!(inner_refs.results[0].from_handle(), None);

        let outer_refs = crate::find_references(
            &db,
            &codesage_protocol::FindReferencesRequest {
                symbol_name: "sym:src/nested_local.cpp#nested_outer_target".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(outer_refs.results.len(), 1);
        assert_eq!(
            outer_refs.results[0]
                .from_handle()
                .map(|h| h.to_string())
                .as_deref(),
            Some("sym:src/nested_local.cpp#run")
        );
    }
}
