use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::Result;
use codesage_protocol::js_paths::{
    JsImportLoads, JsImportMapping, JsImportMappings, JsLoad, lexical_join,
};
use codesage_protocol::php::PhpNameKind;
use codesage_protocol::{
    ContextBundle, ExportRequest, Language, ReferenceKind, SearchRequest, SearchResult, Symbol,
    SymbolKind, SymbolSummary, TargetKind, TargetResolution, Visibility,
};
use codesage_storage::Database;

use crate::impact::{WalkCache, is_qualified_symbol_name};
use crate::resolver::{ResolveOptions, TargetError, matched_symbols, require_one, resolve_symbols};
use crate::search::{
    RerankDefaults, RerankFn, annotate_with_symbols, env_default_on, parse_db_language,
    search_with_rerank_defaults,
};

mod named;
pub(crate) use named::{CallerImports, NamedDefinitions};

/// Default-on; opt-out via `CODESAGE_BUNDLE_LINE_NUMBERS=0` (or "false").
static BUNDLE_LINE_NUMBERS_ENABLED: OnceLock<bool> = OnceLock::new();

fn bundle_line_numbers_enabled() -> bool {
    *BUNDLE_LINE_NUMBERS_ENABLED.get_or_init(|| env_default_on("CODESAGE_BUNDLE_LINE_NUMBERS"))
}

/// `SymbolKind` render strings, used to recognize a chunk-augmentation
/// header's `# <name> (<kind>)` lines without mistaking a source comment
/// like `# cleanup (later)` for one.
const SYMBOL_KIND_STRS: [&str; 11] = [
    "function",
    "method",
    "class",
    "trait",
    "interface",
    "struct",
    "enum",
    "constant",
    "macro",
    "module",
    "namespace",
];

fn is_symbol_header_line(line: &str) -> bool {
    let Some(rest) = line.strip_prefix("# ") else {
        return false;
    };
    let Some(open) = rest.rfind(" (") else {
        return false;
    };
    let Some(kind) = rest[open + 2..].strip_suffix(')') else {
        return false;
    };
    SYMBOL_KIND_STRS.contains(&kind)
}

/// Add source line numbers at read time, leaving stored embeddings unchanged.
/// Skip augmentation headers only when anchored by this chunk's file path.
fn number_chunk_lines(content: &str, file_path: &str, start_line: u32, augmented: bool) -> String {
    if content.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = content.lines().collect();
    let mut idx = 0;
    let header_anchor = format!("# {file_path}");
    if augmented && lines.first() == Some(&header_anchor.as_str()) {
        idx = 1;
        while idx < lines.len() && is_symbol_header_line(lines[idx]) {
            idx += 1;
        }
    }
    let body_count = lines.len() - idx;
    let last_no = start_line as usize + body_count.saturating_sub(1);
    let width = last_no.to_string().len().max(4);

    let mut out = String::with_capacity(content.len() + body_count * (width + 4));
    for header_line in &lines[..idx] {
        out.push_str(header_line);
        out.push('\n');
    }
    for (offset, body_line) in lines[idx..].iter().enumerate() {
        let n = start_line as usize + offset;
        out.push_str(&format!("{n:>width$} | {body_line}\n"));
    }
    // Preserve the original trailing-newline shape after `lines()` drops it.
    if !content.ends_with('\n') {
        out.pop();
    }
    out
}

fn finalize_bundle(db: &Database, mut bundle: ContextBundle) -> Result<ContextBundle> {
    if bundle_line_numbers_enabled() {
        let raw_paths: HashSet<_> = db.structural_overlay_paths()?.into_iter().collect();
        for r in bundle.primary.iter_mut().chain(bundle.related.iter_mut()) {
            r.content = number_chunk_lines(
                &r.content,
                &r.file_path,
                r.start_line,
                !raw_paths.contains(&r.file_path),
            );
        }
    }
    Ok(bundle)
}

pub fn export_context(
    db: &Database,
    query_embedding: &[f32],
    rerank: Option<RerankFn<'_>>,
    req: &ExportRequest,
) -> Result<ContextBundle> {
    export_context_with_rerank_defaults(db, query_embedding, rerank, RerankDefaults::default(), req)
}

pub fn export_context_with_rerank_defaults(
    db: &Database,
    query_embedding: &[f32],
    rerank: Option<RerankFn<'_>>,
    rerank_defaults: RerankDefaults,
    req: &ExportRequest,
) -> Result<ContextBundle> {
    if let Some(bundle) = export_context_for_target(db, req)? {
        return Ok(bundle);
    }

    let query = req.query.as_deref().unwrap_or_default();
    if query.is_empty() {
        anyhow::bail!("bundle (CLI: export) requires a non-empty target");
    }

    let search_req = SearchRequest {
        query: query.to_string(),
        limit: Some(req.limit),
        offset: Some(0),
        languages: None,
        paths: None,
        adaptive_limit: false,
        explain: false,
        name_more_files: false,
    };
    let primary =
        search_with_rerank_defaults(db, query_embedding, rerank, rerank_defaults, &search_req)?;

    let mut symbol_defs: Vec<Symbol> = Vec::new();
    let mut seen_sym: HashSet<(String, String, SymbolKind, u32, u32)> = HashSet::new();
    let mut related: Vec<SearchResult> = Vec::new();
    let mut related_keys: HashSet<(String, u32)> = primary
        .iter()
        .map(|r| (r.file_path.clone(), r.start_line))
        .collect();

    let mut seen_summary: HashSet<(&str, u32, u32, &str, &str, SymbolKind)> = HashSet::new();
    let mut summary_cache = SummaryDefinitionCache::default();
    for result in &primary {
        for sum in &result.symbols {
            if !seen_summary.insert((
                result.file_path.as_str(),
                result.start_line,
                result.end_line,
                sum.name.as_str(),
                sum.qualified_name.as_str(),
                sum.kind,
            )) {
                continue;
            }
            for d in summary_cache.definitions_for_summary(
                db,
                sum,
                &result.file_path,
                result.start_line,
                result.end_line,
            )? {
                if seen_sym.insert(symbol_dedup_key(&d)) {
                    symbol_defs.push(d);
                }
            }
        }
    }

    let mut bounded = false;
    if req.include_callees || req.include_callers {
        let related_symbols: Vec<Symbol> = symbol_defs.iter().take(5).cloned().collect();
        bounded = add_related_for_symbols(
            db,
            &related_symbols,
            req.include_callers,
            req.include_callees,
            req.limit,
            &mut related,
            &mut related_keys,
        )?;
    }

    finalize_bundle(
        db,
        ContextBundle {
            bounded,
            found: true,
            target_description: format!("query: {query}"),
            primary,
            related,
            symbol_definitions: symbol_defs,
        },
    )
}

/// Resolve an entity bundle without inference; only unresolved text returns `None`.
pub fn export_context_for_target(
    db: &Database,
    req: &ExportRequest,
) -> Result<Option<ContextBundle>> {
    let input = req
        .symbol
        .as_deref()
        .or(req.query.as_deref())
        .unwrap_or_default();
    if input.trim().is_empty() {
        anyhow::bail!("bundle (CLI: export) requires a non-empty target");
    }
    let (resolution, symbols) = resolve_symbols(db, input, ResolveOptions::default())?;
    if resolution.kind == TargetKind::Text {
        return req
            .symbol
            .as_deref()
            .map(|symbol| export_context_for_symbol(db, symbol, req))
            .transpose();
    }
    let target = require_one(&resolution)?;
    let bundle = match resolution.kind {
        TargetKind::Symbol => symbol_bundle(db, input, symbols, req)?,
        TargetKind::Feature | TargetKind::Route | TargetKind::Command => build_feature_bundle(
            db,
            &target.handle,
            req.include_callers,
            req.include_callees,
            req.limit,
            true,
        )?,
        TargetKind::File | TargetKind::Dir | TargetKind::Chunk => {
            let path = target.path.as_deref().ok_or_else(|| {
                anyhow::anyhow!("resolved context target carries no indexed path")
            })?;
            let mut paths = if resolution.kind == TargetKind::Dir {
                let prefix = format!("{path}/");
                db.indexed_files_with_prefix(&prefix)?
                    .into_iter()
                    .filter(|file| file.starts_with(&prefix))
                    .collect()
            } else {
                vec![path.to_string()]
            };
            paths.sort();
            let limit = if req.limit == 0 { 5 } else { req.limit };
            let overlaps = |start: u32, end: u32| {
                target.line_start.is_none_or(|line| end >= line)
                    && target.line_end.is_none_or(|line| start <= line)
            };
            let mut primary = Vec::new();
            let mut definitions = Vec::new();
            for path in paths {
                codesage_protocol::work::checkpoint()?;
                if primary.len() < limit {
                    let mut chunks = db.chunks_for_file(&path)?;
                    chunks.sort_by_key(|chunk| chunk.start_line);
                    for chunk in chunks
                        .into_iter()
                        .filter(|chunk| overlaps(chunk.start_line, chunk.end_line))
                        .take(limit - primary.len())
                    {
                        primary.push(SearchResult {
                            file_path: chunk.file_path,
                            language: parse_db_language(&chunk.language),
                            content: chunk.content,
                            start_line: chunk.start_line,
                            end_line: chunk.end_line,
                            score: 0.0,
                            symbols: Vec::new(),
                            trace: None,
                        });
                    }
                }
                if definitions.len() < limit {
                    definitions.extend(
                        db.symbols_for_file(&path)?
                            .into_iter()
                            .filter(|symbol| overlaps(symbol.line_start, symbol.line_end))
                            .take(limit - definitions.len()),
                    );
                }
                if primary.len() >= limit && definitions.len() >= limit {
                    break;
                }
            }
            annotate_with_symbols(db, &mut primary)?;
            let mut related = Vec::new();
            let mut keys = primary
                .iter()
                .map(|chunk| (chunk.file_path.clone(), chunk.start_line))
                .collect();
            let bounded = if req.include_callers || req.include_callees {
                add_related_for_symbols(
                    db,
                    &definitions,
                    req.include_callers,
                    req.include_callees,
                    limit,
                    &mut related,
                    &mut keys,
                )?
            } else {
                false
            };
            finalize_bundle(
                db,
                ContextBundle {
                    bounded,
                    found: true,
                    target_description: format!("{}: {input}", target.kind),
                    primary,
                    related,
                    symbol_definitions: definitions,
                },
            )?
        }
        TargetKind::Text => unreachable!("text returned before requiring an entity"),
    };
    Ok(Some(bundle))
}

/// `"<what>: <input> (not found)"`, naming the resolver's nearest candidates
/// when it found leads, so a renamed target says what it probably became.
fn not_found_description(what: &str, resolution: &TargetResolution) -> String {
    let nearest = resolution.handles();
    if nearest.is_empty() {
        format!("{what}: {} (not found)", resolution.input)
    } else {
        format!(
            "{what}: {} (not found; nearest: {})",
            resolution.input,
            nearest.join(", ")
        )
    }
}

fn symbol_dedup_key(sym: &Symbol) -> (String, String, SymbolKind, u32, u32) {
    (
        sym.file_path.clone(),
        sym.qualified_name.clone(),
        sym.kind,
        sym.line_start,
        sym.col_start,
    )
}

struct CenteredNode {
    mid: u32,
    /// Indices into `IntervalTree::syms` crossing `mid`, sorted by `line_start` ascending.
    center_by_start: Vec<usize>,
    /// Indices into `IntervalTree::syms` crossing `mid`, sorted by `line_end` descending.
    center_by_end: Vec<usize>,
    left: Option<usize>,
    right: Option<usize>,
}

/// Static centered interval tree (de Berg et al. §10.1) answering range-overlap
/// queries `[start_line, end_line]` in strict worst-case `O(log N + k)` node and
/// entry visits, regardless of interval nesting or match sparsity.
struct IntervalTree {
    syms: Vec<Symbol>,
    nodes: Vec<CenteredNode>,
    root: Option<usize>,
}

impl IntervalTree {
    fn new(mut syms: Vec<Symbol>) -> Self {
        // Drop malformed reversed spans (`line_start > line_end`) from the
        // backing list and tree so neither queries nor fallbacks ever emit them
        // and the centered-tree partition invariant holds unconditionally.
        syms.retain(|s| s.line_start <= s.line_end);
        syms.sort_by_key(|s| (s.line_start, s.line_end, s.col_start));
        let indices: Vec<usize> = (0..syms.len()).collect();
        let mut nodes = Vec::new();
        let root = Self::build(&syms, indices, &mut nodes);
        Self { syms, nodes, root }
    }

    fn build(syms: &[Symbol], indices: Vec<usize>, nodes: &mut Vec<CenteredNode>) -> Option<usize> {
        if indices.is_empty() {
            return None;
        }
        // Median of all `2 * M` endpoints ensures at most `M / 2` intervals fall
        // strictly left (`line_end < mid`) and at most `M / 2` fall strictly
        // right (`line_start > mid`), bounding tree height to `<= floor(log2 N) + 1`.
        let mut endpoints: Vec<u32> = Vec::with_capacity(indices.len() * 2);
        for &idx in &indices {
            endpoints.push(syms[idx].line_start);
            endpoints.push(syms[idx].line_end);
        }
        let median_pos = endpoints.len() / 2;
        let (_, mid_ref, _) = endpoints.select_nth_unstable(median_pos);
        let mid = *mid_ref;

        let mut left_indices = Vec::new();
        let mut right_indices = Vec::new();
        let mut center = Vec::new();
        for idx in indices {
            let sym = &syms[idx];
            if sym.line_end < mid {
                left_indices.push(idx);
            } else if sym.line_start > mid {
                right_indices.push(idx);
            } else {
                center.push(idx);
            }
        }
        let mut center_by_start = center;
        center_by_start.sort_unstable_by_key(|&idx| (syms[idx].line_start, idx));
        let mut center_by_end = center_by_start.clone();
        center_by_end.sort_unstable_by_key(|&idx| (std::cmp::Reverse(syms[idx].line_end), idx));

        let left = Self::build(syms, left_indices, nodes);
        let right = Self::build(syms, right_indices, nodes);
        let node_id = nodes.len();
        nodes.push(CenteredNode {
            mid,
            center_by_start,
            center_by_end,
            left,
            right,
        });
        Some(node_id)
    }

    fn query_overlapping(&self, start_line: u32, end_line: u32) -> Vec<Symbol> {
        let mut hit_indices = Vec::new();
        let mut _visited = 0usize;
        self.query_range(
            self.root,
            start_line,
            end_line,
            &mut hit_indices,
            &mut _visited,
        );
        hit_indices.sort_unstable();
        hit_indices
            .into_iter()
            .map(|idx| self.syms[idx].clone())
            .collect()
    }

    #[cfg(test)]
    fn query_overlapping_with_count(&self, start_line: u32, end_line: u32) -> (Vec<Symbol>, usize) {
        let mut hit_indices = Vec::new();
        let mut visited = 0usize;
        self.query_range(
            self.root,
            start_line,
            end_line,
            &mut hit_indices,
            &mut visited,
        );
        hit_indices.sort_unstable();
        let out = hit_indices
            .into_iter()
            .map(|idx| self.syms[idx].clone())
            .collect();
        (out, visited)
    }

    fn query_range(
        &self,
        mut cur: Option<usize>,
        start_line: u32,
        end_line: u32,
        out: &mut Vec<usize>,
        visited: &mut usize,
    ) {
        while let Some(id) = cur {
            *visited += 1;
            let node = &self.nodes[id];
            if end_line < node.mid {
                for &idx in &node.center_by_start {
                    if self.syms[idx].line_start <= end_line {
                        out.push(idx);
                    } else {
                        break;
                    }
                }
                cur = node.left;
            } else if start_line > node.mid {
                for &idx in &node.center_by_end {
                    if self.syms[idx].line_end >= start_line {
                        out.push(idx);
                    } else {
                        break;
                    }
                }
                cur = node.right;
            } else {
                // Split node: `start_line <= node.mid <= end_line`. Every center
                // interval overlaps; left subtree has `line_end < node.mid <= end_line`
                // and right subtree has `line_start > node.mid >= start_line`.
                out.extend_from_slice(&node.center_by_start);
                self.query_left_suffix(node.left, start_line, out, visited);
                self.query_right_prefix(node.right, end_line, out, visited);
                return;
            }
        }
    }

    /// Report every interval with `line_end >= start_line` inside a subtree whose
    /// intervals all already satisfy `line_end <= end_line`.
    fn query_left_suffix(
        &self,
        mut cur: Option<usize>,
        start_line: u32,
        out: &mut Vec<usize>,
        visited: &mut usize,
    ) {
        while let Some(id) = cur {
            *visited += 1;
            let node = &self.nodes[id];
            if start_line <= node.mid {
                out.extend_from_slice(&node.center_by_start);
                self.report_all(node.right, out, visited);
                cur = node.left;
            } else {
                for &idx in &node.center_by_end {
                    if self.syms[idx].line_end >= start_line {
                        out.push(idx);
                    } else {
                        break;
                    }
                }
                cur = node.right;
            }
        }
    }

    /// Report every interval with `line_start <= end_line` inside a subtree whose
    /// intervals all already satisfy `line_start >= start_line`.
    fn query_right_prefix(
        &self,
        mut cur: Option<usize>,
        end_line: u32,
        out: &mut Vec<usize>,
        visited: &mut usize,
    ) {
        while let Some(id) = cur {
            *visited += 1;
            let node = &self.nodes[id];
            if end_line >= node.mid {
                out.extend_from_slice(&node.center_by_start);
                self.report_all(node.left, out, visited);
                cur = node.right;
            } else {
                for &idx in &node.center_by_start {
                    if self.syms[idx].line_start <= end_line {
                        out.push(idx);
                    } else {
                        break;
                    }
                }
                cur = node.left;
            }
        }
    }

    fn report_all(&self, root: Option<usize>, out: &mut Vec<usize>, visited: &mut usize) {
        let Some(start) = root else {
            return;
        };
        let mut stack = vec![start];
        while let Some(id) = stack.pop() {
            *visited += 1;
            let node = &self.nodes[id];
            out.extend_from_slice(&node.center_by_start);
            if let Some(right) = node.right {
                stack.push(right);
            }
            if let Some(left) = node.left {
                stack.push(left);
            }
        }
    }
}

struct CachedSummarySymbols {
    by_file: HashMap<String, IntervalTree>,
    fallback: Option<Symbol>,
}

#[derive(Default)]
struct SummaryDefinitionCache {
    by_key: HashMap<(String, SymbolKind, String), CachedSummarySymbols>,
}

impl SummaryDefinitionCache {
    fn definitions_for_summary(
        &mut self,
        db: &Database,
        summary: &SymbolSummary,
        file_path: &str,
        start_line: u32,
        end_line: u32,
    ) -> Result<Vec<Symbol>> {
        let key = (
            summary.name.clone(),
            summary.kind,
            summary.qualified_name.clone(),
        );
        let entry = match self.by_key.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(vacant) => {
                let candidates: Vec<Symbol> = db
                    .find_symbols(&summary.name, Some(summary.kind))?
                    .into_iter()
                    .filter(|d| {
                        d.qualified_name == summary.qualified_name && d.line_start <= d.line_end
                    })
                    .collect();
                let fallback = candidates.first().cloned();
                let mut grouped: HashMap<String, Vec<Symbol>> = HashMap::new();
                for sym in candidates {
                    grouped.entry(sym.file_path.clone()).or_default().push(sym);
                }
                let by_file = grouped
                    .into_iter()
                    .map(|(path, syms)| (path, IntervalTree::new(syms)))
                    .collect();
                vacant.insert(CachedSummarySymbols { by_file, fallback })
            }
        };

        if let Some(tree) = entry.by_file.get(file_path) {
            return Ok(tree.query_overlapping(start_line, end_line));
        }

        Ok(entry.fallback.clone().into_iter().collect())
    }
}

#[cfg(test)]
fn find_definition_for_summary(
    db: &Database,
    summary: &SymbolSummary,
    file_path: &str,
) -> Result<Option<Symbol>> {
    Ok(SummaryDefinitionCache::default()
        .definitions_for_summary(db, summary, file_path, 1, u32::MAX)?
        .into_iter()
        .next())
}

/// A curated bundle around one named symbol.
///
/// `sym_name` accepts the whole target grammar (see [`crate::resolver`]): a
/// `sym:` handle or `path:line` names one definition outright. A name several
/// definitions share is [`TargetError::Ambiguous`], since a bundle welded
/// from all of them would answer no question. One that names nothing keeps
/// the `found: false` bundle, naming the resolver's nearest candidates.
pub fn export_context_for_symbol(
    db: &Database,
    sym_name: &str,
    req: &ExportRequest,
) -> Result<ContextBundle> {
    let (resolution, symbols) = resolve_symbols(db, sym_name, ResolveOptions::symbol())?;
    if let Some(error @ TargetError::Ambiguous { .. }) = TargetError::of(&resolution) {
        return Err(error.into());
    }
    let defs = matched_symbols(&resolution, symbols);
    if defs.is_empty() {
        return Ok(ContextBundle {
            bounded: false,
            found: false,
            target_description: not_found_description("symbol", &resolution),
            primary: Vec::new(),
            related: Vec::new(),
            symbol_definitions: Vec::new(),
        });
    }

    symbol_bundle(db, sym_name, defs, req)
}

fn symbol_bundle(
    db: &Database,
    sym_name: &str,
    defs: Vec<Symbol>,
    req: &ExportRequest,
) -> Result<ContextBundle> {
    // Match feature_bundle's zero-limit default instead of returning an empty hit.
    let limit = if req.limit == 0 { 5 } else { req.limit };
    let defs: Vec<Symbol> = defs.into_iter().take(limit).collect();
    let mut primary: Vec<SearchResult> = Vec::new();
    let mut primary_keys: HashSet<(String, u32)> = HashSet::new();
    for def in &defs {
        if primary.len() >= limit {
            break;
        }
        add_related_from_file(
            db,
            &def.file_path,
            def.line_start,
            &mut primary,
            &mut primary_keys,
        )?;
    }

    let mut related: Vec<SearchResult> = Vec::new();
    let mut related_keys: HashSet<(String, u32)> = primary_keys.clone();

    let mut bounded = false;
    if req.include_callers || req.include_callees {
        bounded = add_related_for_symbols(
            db,
            &defs,
            req.include_callers,
            req.include_callees,
            limit,
            &mut related,
            &mut related_keys,
        )?;
    }

    finalize_bundle(
        db,
        ContextBundle {
            bounded,
            found: true,
            target_description: format!("symbol: {sym_name}"),
            primary,
            related,
            symbol_definitions: defs,
        },
    )
}

/// Build a [`ContextBundle`] from a feature's curated files and symbol graph.
///
/// Layout:
/// - `primary[]`: chunks from owned + entry files, capped at `limit`.
/// - `related[]`: up to two requested caller/callee chunks, then chunks
///   from tests and context files. The combined list is capped by `limit`.
/// - `symbol_definitions[]`: entry-symbol definition (when present) +
///   any symbol definitions discovered while building primary chunks.
/// - `target_description`: `"feature: <title> (<feature_id>)"`.
///
/// Unknown feature IDs return an empty bundle with `found=false`.
pub fn feature_bundle(
    db: &Database,
    feature_id: &str,
    include_callers: bool,
    include_callees: bool,
    limit: usize,
) -> Result<ContextBundle> {
    build_feature_bundle(
        db,
        feature_id,
        include_callers,
        include_callees,
        limit,
        false,
    )
}

/// [`feature_bundle`] with the export fallback: when entry-symbol and
/// stored-chunk lookup yield no definitions, collect the available Entry and
/// Owned definitions up to `limit`. This is the feature arm of
/// [`export_context_for_target`], reached through a feature lookup, so an
/// unknown ID still returns `found=false` rather than a resolver error.
pub fn feature_bundle_with_definitions(
    db: &Database,
    feature_id: &str,
    include_callers: bool,
    include_callees: bool,
    limit: usize,
) -> Result<ContextBundle> {
    build_feature_bundle(
        db,
        feature_id,
        include_callers,
        include_callees,
        limit,
        true,
    )
}

fn build_feature_bundle(
    db: &Database,
    feature_id: &str,
    include_callers: bool,
    include_callees: bool,
    limit: usize,
    structural_definitions: bool,
) -> Result<ContextBundle> {
    use codesage_protocol::FeatureFileRole;
    let limit = if limit == 0 { 5 } else { limit };

    let resolution = crate::resolver::resolve_target(
        db,
        feature_id,
        ResolveOptions {
            kind_hint: Some(TargetKind::Feature),
            ..ResolveOptions::default()
        },
    )?;
    if let Some(error @ TargetError::Ambiguous { .. }) = TargetError::of(&resolution) {
        return Err(error.into());
    }
    let feature = match resolution
        .sole()
        .map(|candidate| db.load_feature(&candidate.handle))
        .transpose()?
        .flatten()
    {
        Some(f) => f,
        None => {
            return Ok(ContextBundle {
                bounded: false,
                found: false,
                target_description: not_found_description("feature", &resolution),
                primary: Vec::new(),
                related: Vec::new(),
                symbol_definitions: Vec::new(),
            });
        }
    };

    let mut primary: Vec<SearchResult> = Vec::new();
    let mut primary_keys: HashSet<(String, u32)> = HashSet::new();
    // Prefer the entry symbol's body over file-leading imports.
    for entry in &feature.entrypoints {
        if primary.len() >= limit {
            break;
        }
        codesage_protocol::work::checkpoint()?;
        if let Some(line) = entry_symbol_line(db, &entry.symbol, &entry.path)? {
            add_chunk_at_line(db, &entry.path, line, &mut primary, &mut primary_keys)?;
        }
    }
    let entry_line = feature.entry_symbol.as_ref().and_then(|sym| {
        entry_symbol_line(db, sym, &feature.entry_path)
            .ok()
            .flatten()
    });
    for f in feature
        .files
        .iter()
        .filter(|f| matches!(f.role, FeatureFileRole::Entry | FeatureFileRole::Owned))
    {
        if primary.len() >= limit {
            break;
        }
        if f.role == FeatureFileRole::Entry
            && let Some(line) = entry_line
        {
            add_chunk_at_line(db, &f.path, line, &mut primary, &mut primary_keys)?;
            if primary.is_empty() {
                add_first_chunk_of_file(db, &f.path, &mut primary, &mut primary_keys)?;
            }
        } else {
            add_first_chunk_of_file(db, &f.path, &mut primary, &mut primary_keys)?;
        }
    }

    let mut related: Vec<SearchResult> = Vec::new();
    let mut related_keys: HashSet<(String, u32)> = primary_keys.clone();

    // Prefer the entry file to avoid unrelated homonyms such as `main`.
    let mut symbol_definitions: Vec<Symbol> = Vec::new();
    let mut seen_sym: HashSet<(String, String, SymbolKind, u32, u32)> = HashSet::new();
    for entry in &feature.entrypoints {
        if symbol_definitions.len() >= limit {
            break;
        }
        codesage_protocol::work::checkpoint()?;
        for definition in db
            .find_symbols(&entry.symbol, None)?
            .into_iter()
            .filter(|definition| definition.file_path == entry.path)
        {
            if seen_sym.insert(symbol_dedup_key(&definition)) {
                symbol_definitions.push(definition);
                if symbol_definitions.len() >= limit {
                    break;
                }
            }
        }
    }
    if let Some(entry_sym) = &feature.entry_symbol {
        let all_defs = db.find_symbols(entry_sym, None)?;
        let in_entry_file: Vec<Symbol> = all_defs
            .iter()
            .filter(|d| d.file_path == feature.entry_path)
            .cloned()
            .collect();
        let preferred = if in_entry_file.is_empty() {
            all_defs
        } else {
            in_entry_file
        };
        for def in preferred {
            if seen_sym.insert(symbol_dedup_key(&def)) {
                symbol_definitions.push(def);
            }
        }
    }
    let mut seen_summary: HashSet<(&str, u32, u32, &str, &str, SymbolKind)> = HashSet::new();
    let mut summary_cache = SummaryDefinitionCache::default();
    for r in &primary {
        for sum in &r.symbols {
            if !feature.entrypoints.is_empty() && symbol_definitions.len() >= limit {
                break;
            }
            if !seen_summary.insert((
                r.file_path.as_str(),
                r.start_line,
                r.end_line,
                sum.name.as_str(),
                sum.qualified_name.as_str(),
                sum.kind,
            )) {
                continue;
            }
            for d in summary_cache.definitions_for_summary(
                db,
                sum,
                &r.file_path,
                r.start_line,
                r.end_line,
            )? {
                if !feature.entrypoints.is_empty() && symbol_definitions.len() >= limit {
                    break;
                }
                if seen_sym.insert(symbol_dedup_key(&d)) {
                    symbol_definitions.push(d);
                }
            }
        }
    }

    if structural_definitions && symbol_definitions.is_empty() {
        let mut seen = HashSet::new();
        for role in [FeatureFileRole::Entry, FeatureFileRole::Owned] {
            for file in feature.files.iter().filter(|file| file.role == role) {
                if symbol_definitions.len() >= limit {
                    break;
                }
                codesage_protocol::work::checkpoint()?;
                let mut definitions = db.symbols_for_file(&file.path)?;
                crate::resolver::retain_definitions(&mut definitions, false);
                for definition in definitions {
                    if seen.insert(symbol_dedup_key(&definition)) {
                        symbol_definitions.push(definition);
                        if symbol_definitions.len() >= limit {
                            break;
                        }
                    }
                }
            }
        }
    }

    let mut bounded = false;
    if (include_callers || include_callees) && !symbol_definitions.is_empty() {
        let anchors: Vec<Symbol> = symbol_definitions.iter().take(3).cloned().collect();
        bounded = add_related_for_symbols(
            db,
            &anchors,
            include_callers,
            include_callees,
            limit.min(2),
            &mut related,
            &mut related_keys,
        )?;
    }

    // Give unused caller/callee capacity to tests, then context.
    for role in [FeatureFileRole::Test, FeatureFileRole::Context] {
        for f in feature.files.iter().filter(|f| f.role == role) {
            if related.len() >= limit {
                break;
            }
            add_first_chunk_of_file(db, &f.path, &mut related, &mut related_keys)?;
        }
        if related.len() >= limit {
            break;
        }
    }

    finalize_bundle(
        db,
        ContextBundle {
            found: true,
            target_description: format!("feature: {} ({})", feature.title, feature.feature_id),
            bounded,
            primary,
            related,
            symbol_definitions,
        },
    )
}

/// Add a covering chunk, leaving first-chunk fallback to the caller on a miss.
fn add_chunk_at_line(
    db: &Database,
    file_path: &str,
    line: u32,
    out: &mut Vec<SearchResult>,
    seen: &mut HashSet<(String, u32)>,
) -> Result<()> {
    let Some(c) = chunk_at_line(db, file_path, line)? else {
        return Ok(());
    };
    let key = (c.file_path.clone(), c.start_line);
    if !seen.insert(key) {
        return Ok(());
    }
    let mut result = SearchResult {
        file_path: c.file_path,
        language: parse_db_language(&c.language),
        content: c.content,
        start_line: c.start_line,
        end_line: c.end_line,
        score: 0.0,
        symbols: Vec::new(),
        trace: None,
    };
    annotate_with_symbols(db, std::slice::from_mut(&mut result))?;
    out.push(result);
    Ok(())
}

/// Locate the first matching definition in the feature's entry file.
fn entry_symbol_line(db: &Database, entry_symbol: &str, entry_path: &str) -> Result<Option<u32>> {
    let defs = db.find_symbols(entry_symbol, None)?;
    Ok(defs
        .into_iter()
        .find(|d| d.file_path == entry_path)
        .map(|d| d.line_start))
}

/// Add the first stored chunk, deduplicated by path and start line.
fn add_first_chunk_of_file(
    db: &Database,
    file_path: &str,
    out: &mut Vec<SearchResult>,
    seen: &mut HashSet<(String, u32)>,
) -> Result<()> {
    let chunks = db.chunks_for_file(file_path)?;
    let Some(c) = chunks.into_iter().min_by_key(|c| c.start_line) else {
        return Ok(());
    };
    let key = (c.file_path.clone(), c.start_line);
    if !seen.insert(key) {
        return Ok(());
    }
    let mut result = SearchResult {
        file_path: c.file_path,
        language: parse_db_language(&c.language),
        content: c.content,
        start_line: c.start_line,
        end_line: c.end_line,
        score: 0.0,
        symbols: Vec::new(),
        trace: None,
    };
    annotate_with_symbols(db, std::slice::from_mut(&mut result))?;
    out.push(result);
    Ok(())
}

fn add_related_for_symbols(
    db: &Database,
    symbols: &[Symbol],
    include_callers: bool,
    include_callees: bool,
    limit: usize,
    related: &mut Vec<SearchResult>,
    related_keys: &mut HashSet<(String, u32)>,
) -> Result<bool> {
    let mut cache = WalkCache::default();
    let mut seen_callee_defs: HashSet<(String, String, u32)> = HashSet::new();
    for sym in symbols {
        if include_callers {
            add_callers_for_symbol(db, sym, limit, related, related_keys, &mut cache)?;
        }
        if related.len() >= limit {
            break;
        }
        if include_callees {
            add_callees_for_symbol(
                db,
                sym,
                limit,
                related,
                related_keys,
                &mut seen_callee_defs,
                &mut cache,
            )?;
        }
        if related.len() >= limit {
            break;
        }
    }
    Ok(cache.context_capped())
}

fn add_callers_for_symbol(
    db: &Database,
    sym: &Symbol,
    limit: usize,
    related: &mut Vec<SearchResult>,
    related_keys: &mut HashSet<(String, u32)>,
    cache: &mut WalkCache,
) -> Result<()> {
    let refs = cache.references(db, sym)?;
    for r in refs.iter() {
        if related.len() >= limit {
            break;
        }
        add_related_from_file(db, &r.from_file, r.line, related, related_keys)?;
    }
    Ok(())
}

fn add_callees_for_symbol(
    db: &Database,
    sym: &Symbol,
    limit: usize,
    related: &mut Vec<SearchResult>,
    related_keys: &mut HashSet<(String, u32)>,
    seen_defs: &mut HashSet<(String, String, u32)>,
    cache: &mut WalkCache,
) -> Result<()> {
    let refs = db.references_in_file_range(&sym.file_path, sym.line_start, sym.line_end)?;
    for r in refs {
        if related.len() >= limit {
            break;
        }
        if !is_callee_reference(r.kind) || !crate::impact::reference_within_symbol(&r, sym) {
            continue;
        }
        for def in cache.resolve_reference(db, &r)? {
            let key = (
                def.file_path.clone(),
                def.qualified_name.clone(),
                def.line_start,
            );
            if !seen_defs.insert(key) {
                continue;
            }
            add_related_from_file(db, &def.file_path, def.line_start, related, related_keys)?;
            if related.len() >= limit {
                break;
            }
        }
    }
    Ok(())
}

/// Case-insensitive qualified-name equality for the second tier of
/// [`resolve_callee_definitions`]. ASCII-only by design: symbol spellings
/// that differ beyond ASCII case are different symbols, not spelling
/// variants, and must fall through to the import-evidence filter instead.
fn qualified_name_matches_normalized(sym: &Symbol, to_name: &str) -> bool {
    sym.qualified_name.eq_ignore_ascii_case(to_name) || sym.name.eq_ignore_ascii_case(to_name)
}

pub(crate) fn resolve_callee_definitions(
    db: &Database,
    caller_file: &str,
    to_name: &str,
) -> Result<Vec<Symbol>> {
    resolve_callee_definitions_with_imports(db, caller_file, to_name, &mut || {
        Ok(Arc::new(import_refs_for_file(db, caller_file)?.into()))
    })
}

pub(crate) fn resolve_callee_definitions_with_imports(
    db: &Database,
    caller_file: &str,
    to_name: &str,
    load_imports: &mut dyn FnMut() -> Result<Arc<CallerImports>>,
) -> Result<Vec<Symbol>> {
    let modules = if caller_file.ends_with(".rs") {
        crate::rust_modules::RustModules::load(db)?
    } else {
        crate::rust_modules::RustModules::default()
    };
    resolve_callee_definitions_with_modules(
        db,
        caller_file,
        to_name,
        load_imports,
        &modules,
        None,
        &mut HeaderIncludes::default(),
    )
}

pub(crate) fn resolve_callee_definitions_with_modules(
    db: &Database,
    caller_file: &str,
    to_name: &str,
    load_imports: &mut dyn FnMut() -> Result<Arc<CallerImports>>,
    modules: &crate::rust_modules::RustModules,
    kind: Option<ReferenceKind>,
    header_includes: &mut HeaderIncludes,
) -> Result<Vec<Symbol>> {
    resolve_callee_definitions_with_lookup(
        db,
        caller_file,
        to_name,
        load_imports,
        &mut |name| {
            Ok(Arc::new(NamedDefinitions::once(
                db.find_symbols(name, None)?,
            )))
        },
        CalleeContext {
            modules,
            kind,
            header_includes,
        },
    )
}

pub(crate) struct CalleeContext<'a> {
    pub modules: &'a crate::rust_modules::RustModules,
    pub kind: Option<ReferenceKind>,
    pub header_includes: &'a mut HeaderIncludes,
}

/// [`resolve_callee_definitions_with_modules`] with the same-name definition
/// lookup supplied by the caller, so a request can read each name's rows once
/// however many caller files spell it. `find_named` must return what
/// `db.find_symbols(name, None)` returns.
///
/// A C or C++ macro never competes with a function or type of its name: a
/// header often wraps a function in a macro of the same name, and callers of
/// the macro reach both. Each group binds as if the other did not exist.
pub(crate) fn resolve_callee_definitions_with_lookup(
    db: &Database,
    caller_file: &str,
    to_name: &str,
    load_imports: &mut dyn FnMut() -> Result<Arc<CallerImports>>,
    find_named: &mut dyn FnMut(&str) -> Result<Arc<NamedDefinitions>>,
    context: CalleeContext<'_>,
) -> Result<Vec<Symbol>> {
    if importer_dialect(caller_file) != ImporterDialect::CFamily {
        return resolve_definitions_apart_from_macros(
            db,
            caller_file,
            to_name,
            load_imports,
            find_named,
            context,
        );
    }
    let CalleeContext {
        modules,
        kind,
        header_includes,
    } = context;
    let named = find_named(to_name)?;
    let mut resolved = resolve_definitions_apart_from_macros(
        db,
        caller_file,
        to_name,
        load_imports,
        &mut |name| {
            if name == to_name {
                Ok(Arc::clone(&named))
            } else {
                find_named(name)
            }
        },
        CalleeContext {
            modules,
            kind,
            header_includes: &mut *header_includes,
        },
    )?;
    let macros = resolve_c_macros(
        db,
        caller_file,
        to_name,
        load_imports,
        &named,
        CalleeContext {
            modules,
            kind,
            header_includes,
        },
    )?;
    resolved.extend(macros);
    Ok(resolved)
}

/// The macros named `to_name` that a C or C++ `caller_file` can expand: those
/// of the file itself and of files it includes. A name defined in a single
/// header and nowhere else needs no include evidence, as a lone function
/// definition needs none; the arms of an `#if` are several definitions.
fn resolve_c_macros(
    db: &Database,
    caller_file: &str,
    to_name: &str,
    load_imports: &mut dyn FnMut() -> Result<Arc<CallerImports>>,
    named: &NamedDefinitions,
    context: CalleeContext<'_>,
) -> Result<Vec<Symbol>> {
    if named.symbols.iter().all(|s| s.kind != SymbolKind::Macro) {
        return Ok(Vec::new());
    }
    let caller_language =
        codesage_parser::detect::detect_language(std::path::Path::new(caller_file));
    let mut admitted = Vec::new();
    for symbol in &named.symbols {
        if language_admits(caller_file, caller_language, symbol)
            && reference_definition_admits(db, caller_file, to_name, context.kind, symbol)?
        {
            admitted.push(symbol);
        }
    }
    let lone_header = admitted.first().is_some_and(|first| {
        is_c_header(&first.file_path) && admitted.iter().all(|s| s.file_path == first.file_path)
    });
    let mut import_refs = None;
    let importer = Importer::new(caller_file);
    let mut expanded = Vec::new();
    for symbol in admitted {
        if symbol.kind != SymbolKind::Macro {
            continue;
        }
        let path = symbol.file_path.as_str();
        let reached = path == caller_file || lone_header || {
            let import_refs = match &mut import_refs {
                Some(loaded) => loaded,
                unset => unset.insert(load_imports()?),
            };
            import_refs.iter().any(|imp| {
                prepared_import_targets_symbol(
                    &ImportRef::new(imp, importer),
                    importer,
                    to_name,
                    symbol,
                    context.modules,
                )
            }) || context.header_includes.contains(db, caller_file, path)? == Some(true)
        };
        if reached {
            expanded.push(symbol.clone());
        }
    }
    Ok(expanded)
}

/// Whether binding for this caller keeps `symbol` apart; see
/// [`resolve_c_macros`].
fn is_macro_for_c_caller(caller: Option<Language>, symbol: &Symbol) -> bool {
    symbol.kind == SymbolKind::Macro && matches!(caller, Some(Language::C | Language::Cpp))
}

fn resolve_definitions_apart_from_macros(
    db: &Database,
    caller_file: &str,
    to_name: &str,
    load_imports: &mut dyn FnMut() -> Result<Arc<CallerImports>>,
    find_named: &mut dyn FnMut(&str) -> Result<Arc<NamedDefinitions>>,
    context: CalleeContext<'_>,
) -> Result<Vec<Symbol>> {
    let CalleeContext {
        modules,
        kind,
        header_includes,
    } = context;
    if caller_file.ends_with(".rs") && modules.macro_shadowed(db, caller_file, to_name)? {
        return Ok(Vec::new());
    }
    if caller_file.ends_with(".rs")
        && let Some(mut resolved) = modules.external_definitions(db, caller_file, to_name)?
    {
        let bound = !resolved.is_empty();
        resolved.retain(|symbol| reference_kind_admits(caller_file, kind, symbol));
        // A `use` binding that names only another namespace's item (a
        // function imported under a macro's name) leaves this spelling to
        // whatever else binds it in its own namespace.
        if !resolved.is_empty() || !bound {
            return Ok(resolved);
        }
    }
    if crate::python_bindings::is_python_file(db, caller_file)? {
        let mut resolved = Vec::new();
        let mut seen = HashSet::new();
        for row in db.references_in_file_range(caller_file, 1, u32::MAX)? {
            if row.to_name != to_name {
                continue;
            }
            for symbol in crate::python_bindings::resolve_reference(db, &row)?.unwrap_or_default() {
                if seen.insert((
                    symbol.file_path.clone(),
                    symbol.qualified_name.clone(),
                    symbol.line_start,
                )) {
                    resolved.push(symbol);
                }
            }
        }
        return Ok(resolved);
    }
    if let Some(global) = php_global_class_name(caller_file, to_name) {
        return Ok(db
            .find_symbols_named_ignore_case(global)?
            .into_iter()
            .filter(|symbol| names_php_global_class(symbol, global))
            .collect());
    }
    // Gate before any strategy runs: a candidate the caller cannot name must
    // not resurface through a looser tier (lone-candidate return, case fold,
    // import evidence). The lone-candidate shortcut keys on the pre-visibility
    // count, so a homonym set the gate thins to one survivor still owes the
    // same import evidence as the full set did.
    let caller_language =
        codesage_parser::detect::detect_language(std::path::Path::new(caller_file));
    let admits = |symbol: &Symbol| -> Result<bool> {
        Ok(language_admits(caller_file, caller_language, symbol)
            && !is_macro_for_c_caller(caller_language, symbol)
            && reference_definition_admits(db, caller_file, to_name, kind, symbol)?)
    };
    let named = find_named(to_name)?;
    let admitted = named.admitted(db, caller_file, caller_language, to_name, kind)?;
    if let Some(admitted) = &admitted
        && admitted.visible_everywhere
        && !is_qualified_symbol_name(to_name)
    {
        return resolve_prepared_definitions(
            db,
            caller_file,
            to_name,
            load_imports,
            &named,
            admitted,
            modules,
        );
    }
    let mut all_candidates = Vec::new();
    match &admitted {
        Some(admitted) => all_candidates.extend(admitted.all.iter().map(|ix| named.at(*ix))),
        None => {
            for symbol in &named.symbols {
                if admits(symbol)? {
                    all_candidates.push(symbol);
                }
            }
        }
    }
    let mut module_qualified = false;
    let tail_named;
    if caller_file.ends_with(".rs")
        && all_candidates.is_empty()
        && let Some((_, tail)) = to_name.rsplit_once("::")
    {
        tail_named = find_named(tail)?;
        let mut tail_candidates = Vec::new();
        for symbol in &tail_named.symbols {
            if admits(symbol)? {
                tail_candidates.push(symbol);
            }
        }
        let mut seen = HashSet::new();
        let mut ambiguous = HashSet::new();
        for symbol in &tail_candidates {
            let key = (&symbol.file_path, &symbol.qualified_name, symbol.line_start);
            if !seen.insert(key) {
                ambiguous.insert(key);
            }
        }
        for symbol in &tail_candidates {
            codesage_protocol::work::checkpoint()?;
            if !ambiguous.contains(&(&symbol.file_path, &symbol.qualified_name, symbol.line_start))
                && modules.qualified_target(db, caller_file, to_name, symbol)?
            {
                all_candidates.push(symbol);
            }
        }
        module_qualified = true;
    }
    let total_candidates = all_candidates.len();
    let mut php_bound = Vec::new();
    if caller_language == Some(Language::Php) && !to_name.contains('\\') {
        let classes;
        (classes, all_candidates) = all_candidates
            .into_iter()
            .partition(|symbol| is_php_class_like(symbol));
        php_bound = if classes.is_empty() {
            Vec::new()
        } else {
            php_bare_class_bindings(db, caller_file, to_name, classes, load_imports)?
        };
        if all_candidates.is_empty() {
            return Ok(php_bound);
        }
    }
    let mut candidates = Vec::new();
    for symbol in all_candidates {
        let admitted = if is_header_static(symbol) && symbol.file_path != caller_file {
            let Some(admitted) = header_includes.contains(db, caller_file, &symbol.file_path)?
            else {
                return Ok(Vec::new());
            };
            admitted
        } else if symbol.visibility == Some(Visibility::Module)
            && let Some(admits) = modules.module_contains(&symbol.file_path, caller_file)
        {
            admits
        } else if symbol.visibility == Some(Visibility::Crate)
            && let Some(admits) = modules.same_crate(caller_file, &symbol.file_path)
        {
            admits
        } else {
            visibility_admits(symbol, caller_file)
        };
        if admitted {
            candidates.push(symbol);
        }
    }
    let owned = |symbols: Vec<&Symbol>| symbols.into_iter().cloned().collect();
    if module_qualified {
        return Ok(owned(candidates));
    }
    if is_qualified_symbol_name(to_name) {
        let exact: Vec<&Symbol> = candidates
            .iter()
            .copied()
            .filter(|s| s.qualified_name == to_name || s.name == to_name)
            .collect();
        if !exact.is_empty() {
            return Ok(owned(exact));
        }
        // Case-only mismatches may resolve; otherwise try import evidence.
        let folded: Vec<&Symbol> = candidates
            .iter()
            .copied()
            .filter(|s| qualified_name_matches_normalized(s, to_name))
            .collect();
        if !folded.is_empty() {
            return Ok(owned(folded));
        }
    }
    if total_candidates <= 1 {
        php_bound.extend(owned(candidates));
        return Ok(php_bound);
    }
    let import_refs = load_imports()?;
    let importer = Importer::new(caller_file);
    let prepared: Vec<ImportRef<'_>> = import_refs
        .iter()
        .map(|imp| ImportRef::new(imp, importer))
        .collect();

    // Local calls need no import edge.
    let is_local = |s: &Symbol| s.file_path == caller_file;

    // Import refs do not associate bindings with specifiers. Keep both forms
    // of evidence so an unrelated path import cannot suppress a real target.
    let filtered: Vec<&Symbol> = candidates
        .into_iter()
        .filter(|s| {
            is_local(s)
                || is_header_static(s)
                || prepared
                    .iter()
                    .any(|imp| prepared_import_targets_symbol(imp, importer, to_name, s, modules))
        })
        .collect();
    php_bound.extend(owned(filtered));
    Ok(php_bound)
}

/// The end of [`resolve_callee_definitions_with_lookup`] for a bare name whose
/// admitted definitions are visible from every file: the same selection, made
/// by looking each import up among the definitions.
fn resolve_prepared_definitions(
    db: &Database,
    caller_file: &str,
    to_name: &str,
    load_imports: &mut dyn FnMut() -> Result<Arc<CallerImports>>,
    named: &NamedDefinitions,
    admitted: &named::Admitted,
    modules: &crate::rust_modules::RustModules,
) -> Result<Vec<Symbol>> {
    let mut resolved = if admitted.php_classes.is_empty() {
        Vec::new()
    } else {
        let classes = admitted
            .php_classes
            .iter()
            .map(|ix| named.at(*ix))
            .collect();
        php_bare_class_bindings(db, caller_file, to_name, classes, load_imports)?
    };
    if admitted.others.is_empty() {
        return Ok(resolved);
    }
    let mut kept: Vec<u32>;
    if admitted.all.len() == 1 {
        kept = admitted.others.clone();
    } else {
        kept = named.in_file(admitted, caller_file).to_vec();
        let import_refs = load_imports()?;
        let importer = Importer::new(caller_file);
        named.extend_with_named(admitted, import_refs.symbol_names(), &mut kept);
        for import in import_refs.patterns() {
            let import = ImportRef::new(import, importer);
            kept.extend(admitted.others.iter().filter(|ix| {
                prepared_import_targets_symbol(&import, importer, to_name, named.at(**ix), modules)
            }));
        }
        kept.sort_unstable();
        kept.dedup();
    }
    resolved.extend(kept.into_iter().map(|ix| named.at(ix).clone()));
    Ok(resolved)
}

pub(crate) fn is_php_class_like(symbol: &Symbol) -> bool {
    matches!(
        symbol.kind,
        SymbolKind::Class | SymbolKind::Interface | SymbolKind::Trait | SymbolKind::Enum
    ) && codesage_parser::detect::detect_language(std::path::Path::new(&symbol.file_path))
        == Some(Language::Php)
}

/// The PHP classes among `classes` that the bare class name `to_name` in
/// `caller_file` names, by PHP's compile-time rule rather than name
/// uniqueness: a class `use` binding that name (explicitly, or by its last
/// segment when not renamed) decides the class; without one, the name is the
/// caller's namespace plus `to_name`. A class in the caller's own file always
/// binds. The `use` clauses and namespaces come from the index's
/// `php_names` rows, so a file changed or truncated on disk since indexing
/// resolves as indexed. A file not indexed under the current structural
/// interpretation falls back to its import rows (matched by last segment) and its definitions'
/// namespaces.
fn php_bare_class_bindings(
    db: &Database,
    caller_file: &str,
    to_name: &str,
    classes: Vec<&Symbol>,
    load_imports: &mut dyn FnMut() -> Result<Arc<CallerImports>>,
) -> Result<Vec<Symbol>> {
    let names =
        if db.file_interpretation_matches(caller_file, crate::index::STRUCTURAL_INTERPRETATION)? {
            db.php_names_for_file(caller_file)?
        } else {
            Vec::new()
        };
    let expected = if names.is_empty() {
        php_legacy_bare_class_names(db, caller_file, to_name, &load_imports()?)?
    } else {
        let imported: Vec<String> = names
            .iter()
            .filter(|name| {
                name.kind == PhpNameKind::Class && name.name.eq_ignore_ascii_case(to_name)
            })
            .map(|name| name.target.clone())
            .collect();
        if imported.is_empty() {
            names
                .iter()
                .filter(|name| name.kind == PhpNameKind::Namespace)
                .map(|name| php_join(&name.name, to_name))
                .collect()
        } else {
            imported
        }
    };
    Ok(classes
        .into_iter()
        .filter(|class| {
            class.file_path == caller_file
                || expected
                    .iter()
                    .any(|name| name.eq_ignore_ascii_case(&class.qualified_name))
        })
        .cloned()
        .collect())
}

/// Whether the bare class name `to_name` in `caller_file` names one of
/// `classes`; see [`php_bare_class_bindings`].
pub(crate) fn php_bare_name_binds(
    db: &Database,
    caller_file: &str,
    to_name: &str,
    classes: &[&Symbol],
    load_imports: &mut dyn FnMut() -> Result<Arc<CallerImports>>,
) -> Result<bool> {
    Ok(
        codesage_parser::detect::detect_language(std::path::Path::new(caller_file))
            == Some(Language::Php)
            && !php_bare_class_bindings(db, caller_file, to_name, classes.to_vec(), load_imports)?
                .is_empty(),
    )
}

fn php_join(namespace: &str, name: &str) -> String {
    if namespace.is_empty() {
        name.to_string()
    } else {
        format!("{namespace}\\{name}")
    }
}

/// [`php_bare_class_bindings`]'s names for a file without `php_names` rows:
/// an import row ending in `to_name`, otherwise `to_name` in each namespace
/// the file's class-like and function definitions declare.
fn php_legacy_bare_class_names(
    db: &Database,
    caller_file: &str,
    to_name: &str,
    imports: &[String],
) -> Result<Vec<String>> {
    let imported: Vec<String> = imports
        .iter()
        .filter(|name| {
            name.contains('\\')
                && name
                    .rsplit('\\')
                    .next()
                    .is_some_and(|tail| tail.eq_ignore_ascii_case(to_name))
        })
        .map(|name| name.trim_start_matches('\\').to_string())
        .collect();
    if !imported.is_empty() {
        return Ok(imported);
    }
    let mut expected = Vec::new();
    for symbol in db.symbols_for_file(caller_file)? {
        if !matches!(
            symbol.kind,
            SymbolKind::Class
                | SymbolKind::Interface
                | SymbolKind::Trait
                | SymbolKind::Enum
                | SymbolKind::Function
        ) {
            continue;
        }
        let Some(namespace) = symbol.qualified_name.strip_suffix(symbol.name.as_str()) else {
            continue;
        };
        let resolved = match namespace.strip_suffix('\\') {
            Some(namespace) => php_join(namespace, to_name),
            None if namespace.is_empty() => to_name.to_string(),
            None => continue,
        };
        if !expected.contains(&resolved) {
            expected.push(resolved);
        }
    }
    Ok(expected)
}

/// Whether one of `import_refs` (the caller's import rows) names `symbol`
/// under the spelling `to_name`: the import evidence tier of
/// [`resolve_callee_definitions_with_lookup`].
pub(crate) fn imports_name_symbol(
    import_refs: &[String],
    caller_file: &str,
    to_name: &str,
    symbol: &Symbol,
    modules: &crate::rust_modules::RustModules,
) -> bool {
    let importer = Importer::new(caller_file);
    import_refs.iter().any(|imp| {
        prepared_import_targets_symbol(
            &ImportRef::new(imp, importer),
            importer,
            to_name,
            symbol,
            modules,
        )
    })
}

/// The class a PHP reference spelled `\Name` names in the global namespace.
/// The parser keeps the leading `\` only on fully qualified single-segment
/// class names, so such a row means exactly the global `Name`, never a
/// same-named class in some namespace.
pub(crate) fn php_global_class_name<'a>(caller_file: &str, to_name: &'a str) -> Option<&'a str> {
    let rest = to_name.strip_prefix('\\')?;
    (!rest.is_empty()
        && !rest.contains('\\')
        && codesage_parser::detect::detect_language(std::path::Path::new(caller_file))
            == Some(Language::Php))
    .then_some(rest)
}

pub(crate) fn names_php_global_class(symbol: &Symbol, name: &str) -> bool {
    symbol.qualified_name.eq_ignore_ascii_case(name)
        && matches!(
            symbol.kind,
            SymbolKind::Class | SymbolKind::Interface | SymbolKind::Trait | SymbolKind::Enum
        )
        && codesage_parser::detect::detect_language(std::path::Path::new(&symbol.file_path))
            == Some(Language::Php)
}

pub(crate) fn reference_kind_admits(
    caller_file: &str,
    kind: Option<ReferenceKind>,
    symbol: &Symbol,
) -> bool {
    if kind == Some(ReferenceKind::FunctionValue) {
        return symbol.file_path == caller_file
            && symbol.kind == SymbolKind::Function
            && symbol.visibility == Some(Visibility::File);
    }
    if kind == Some(ReferenceKind::ValueUse) {
        return matches!(
            symbol.kind,
            SymbolKind::Function | SymbolKind::Method | SymbolKind::Constant
        );
    }
    if !caller_file.ends_with(".rs") {
        return true;
    }
    match kind {
        Some(ReferenceKind::MacroCall) => symbol.kind == SymbolKind::Macro,
        Some(ReferenceKind::Call) => symbol.kind != SymbolKind::Macro,
        _ => true,
    }
}

/// True for a JS/TS private method spelling (`#save` or `Class.#save`).
pub(crate) fn is_js_private_name(name: &str) -> bool {
    name.starts_with('#') || name.contains(".#")
}

/// True for a call row whose spelling names a JS/TS private method.
pub(crate) fn is_js_private_reference(row: &codesage_protocol::Reference) -> bool {
    row.kind == ReferenceKind::Call
        && is_js_private_name(&row.to_name)
        && matches!(
            codesage_parser::detect::detect_language(std::path::Path::new(&row.from_file)),
            Some(Language::JavaScript | Language::TypeScript)
        )
}

#[derive(Default)]
pub(crate) struct JsPrivateMethodCache {
    files: HashMap<String, JsPrivateFileMethods>,
    #[cfg(test)]
    file_loads: usize,
}

struct JsPrivateFileMethods {
    interpretation_matches: bool,
    by_name_and_line: HashMap<(String, u32), Vec<Symbol>>,
    by_name: HashMap<String, Vec<Symbol>>,
}

impl JsPrivateMethodCache {
    /// Resolve a JS/TS private method call strictly to the lexically enclosing
    /// class's private method in the same file. Under the current
    /// interpretation, an absent per-callsite binding means the call targets a
    /// private field or has no enclosing declaration and stays unbound. When
    /// multiple private methods share the matched name and declaration line,
    /// the call stays unresolved rather than binding to both.
    pub(crate) fn resolve(
        &mut self,
        db: &Database,
        row: &codesage_protocol::Reference,
    ) -> Result<Vec<Symbol>> {
        let target = db.python_reference_binding(row)?;
        if !self.files.contains_key(&row.from_file) {
            let interpretation_matches = db.file_interpretation_matches(
                &row.from_file,
                crate::index::STRUCTURAL_INTERPRETATION,
            )?;
            let mut by_name_and_line: HashMap<(String, u32), Vec<Symbol>> = HashMap::new();
            let mut by_name: HashMap<String, Vec<Symbol>> = HashMap::new();
            for sym in db.symbols_for_file(&row.from_file)? {
                if sym.kind == SymbolKind::Method && sym.name.starts_with('#') {
                    by_name_and_line
                        .entry((sym.qualified_name.clone(), sym.line_start))
                        .or_default()
                        .push(sym.clone());
                    by_name
                        .entry(sym.qualified_name.clone())
                        .or_default()
                        .push(sym);
                }
            }
            #[cfg(test)]
            {
                self.file_loads += 1;
            }
            self.files.insert(
                row.from_file.clone(),
                JsPrivateFileMethods {
                    interpretation_matches,
                    by_name_and_line,
                    by_name,
                },
            );
        }
        let file = &self.files[&row.from_file];
        let matched = match target {
            None if file.interpretation_matches => return Ok(Vec::new()),
            None => file.by_name.get(&row.to_name),
            Some(target) => match target.definition_line {
                Some(line) => file.by_name_and_line.get(&(target.name, line)),
                None => file.by_name.get(&target.name),
            },
        };
        Ok(match matched.map(Vec::as_slice) {
            Some([only]) => vec![only.clone()],
            _ => Vec::new(),
        })
    }
}

pub(crate) fn reference_definition_admits(
    db: &Database,
    caller_file: &str,
    spelling: &str,
    kind: Option<ReferenceKind>,
    symbol: &Symbol,
) -> Result<bool> {
    if !reference_kind_admits(caller_file, kind, symbol) {
        return Ok(false);
    }
    if symbol.name.starts_with('#') {
        return Ok(symbol.file_path == caller_file && symbol.qualified_name == spelling);
    }
    if symbol.kind == SymbolKind::Method && is_c_definition(db, symbol)? {
        // A C extension macro's qualified display name identifies its body,
        // while a C++ method in a shared header names a real lexical target.
        return Ok(false);
    }
    Ok(c_abi_function_name(db, symbol)?.is_none_or(|name| spelling == name))
}

pub(crate) fn c_abi_function_name<'a>(
    db: &Database,
    symbol: &'a Symbol,
) -> Result<Option<&'a str>> {
    if symbol.kind == SymbolKind::Function
        && symbol.name != symbol.qualified_name
        && is_c_definition(db, symbol)?
    {
        return Ok(Some(&symbol.qualified_name));
    }
    Ok(None)
}

fn is_c_definition(db: &Database, symbol: &Symbol) -> Result<bool> {
    Ok(
        codesage_parser::detect::detect_language(std::path::Path::new(&symbol.file_path))
            == Some(Language::C)
            && db.file_language_matches(&symbol.file_path, Language::C)?,
    )
}

fn language_admits(caller_file: &str, caller: Option<Language>, symbol: &Symbol) -> bool {
    let Some(caller) = caller else { return true };
    let Some(target) =
        codesage_parser::detect::detect_language(std::path::Path::new(&symbol.file_path))
    else {
        return true;
    };
    if caller_file.ends_with(".c") && symbol.kind == SymbolKind::Method {
        return false;
    }
    // Shared headers and emitted JavaScript preserve these source-language
    // boundaries. Other FFI bindings need evidence beyond a matching name.
    caller == target
        || matches!(
            (caller, target),
            (Language::C | Language::Cpp, Language::C | Language::Cpp)
                | (
                    Language::JavaScript | Language::TypeScript,
                    Language::JavaScript | Language::TypeScript
                )
        )
}

pub(crate) fn is_header_static(symbol: &Symbol) -> bool {
    symbol.visibility == Some(Visibility::File) && is_c_header(&symbol.file_path)
}

fn is_c_header(path: &str) -> bool {
    path.rsplit_once('.')
        .is_some_and(|(_, ext)| codesage_parser::detect::is_c_header_extension(ext))
}

/// Whether a reference in `caller_file` may name `sym` under its recorded
/// visibility. Unknown visibility, and an undecidable crate boundary, admit:
/// this filter narrows the candidate set and never adds evidence, so the
/// tiers after it still apply.
pub(crate) fn visibility_admits(sym: &Symbol, caller_file: &str) -> bool {
    if sym.file_path == caller_file {
        return true;
    }
    if sym.name.starts_with('#') {
        return false;
    }
    match sym.visibility {
        None | Some(Visibility::Public | Visibility::Private | Visibility::Protected) => true,
        Some(Visibility::File) => false,
        Some(Visibility::Module) => rust_module_subtree(&sym.file_path)
            .is_some_and(|prefix| caller_file.starts_with(&prefix)),
        // Shared modules can belong to several targets. Compare conventional
        // target directories; custom Cargo paths remain undecidable.
        Some(Visibility::Crate) => match (
            rust_crate_layout(caller_file).map(|layout| layout.0),
            rust_crate_layout(&sym.file_path).map(|layout| layout.0),
        ) {
            (Some(a), Some(b)) => {
                a == b || rust_shared_target_module(a, b) || rust_shared_target_module(b, a)
            }
            (None, Some(def_root)) => {
                let package_dir = def_root.strip_suffix("src/").unwrap_or(def_root);
                if package_dir.is_empty() {
                    !is_root_sibling_target(caller_file)
                } else {
                    !caller_file.starts_with(package_dir)
                }
            }
            (_, None) => true,
        },
    }
}

fn rust_shared_target_module(container: &str, nested: &str) -> bool {
    ["src/bin/", "tests/", "benches/", "examples/"]
        .iter()
        .any(|marker| container == *marker || container.ends_with(&format!("/{marker}")))
        && nested.starts_with(container)
}

/// Cargo's conventional non-`src/` targets of a root-level package.
fn is_root_sibling_target(caller_file: &str) -> bool {
    caller_file == "build.rs"
        || ["tests/", "benches/", "examples/"]
            .iter()
            .any(|dir| caller_file.starts_with(dir))
}

/// Path approximation of a Rust module's descendants: `a/b.rs` owns `a/b/`,
/// while `mod.rs`, `lib.rs`, and `main.rs` own their own directory. `#[path]`
/// attributes and `include!` are not modelled; `pub(super)` and `pub(in path)`
/// are recorded as Crate rather than squeezed into this rule.
fn rust_module_subtree(def_file: &str) -> Option<String> {
    let (dir, name) = def_file
        .rsplit_once('/')
        .map_or(("", def_file), |(dir, name)| (dir, name));
    let stem = name.strip_suffix(".rs")?;
    let dir_prefix = if dir.is_empty() {
        String::new()
    } else {
        format!("{dir}/")
    };
    if matches!(stem, "mod" | "lib" | "main")
        || rust_crate_layout(def_file).is_some_and(|(_, is_root)| is_root)
    {
        Some(dir_prefix)
    } else {
        Some(format!("{dir_prefix}{stem}/"))
    }
}

/// A Go `import` names a package path (`"errors"`, `"C"`, `"example.com/m/util"`),
/// never a symbol, so it must not bind to a project symbol that happens to
/// share the spelling. The Go package resolver supplies file edges separately.
/// A Go `import` or a bare JavaScript/TypeScript module specifier
/// (`'debounce'`, `'lodash/fp'`) names a package, never a project symbol.
pub(crate) fn is_package_import(kind: ReferenceKind, from_file: &str, to_name: &str) -> bool {
    if kind != ReferenceKind::Import {
        return false;
    }
    if from_file.ends_with(".go") || codesage_protocol::python::is_python_path(from_file) {
        return true;
    }
    matches!(
        importer_dialect(from_file),
        ImporterDialect::JavaScript | ImporterDialect::TypeScript
    ) && !(is_relative_specifier(to_name) || to_name.starts_with('/'))
}

// Fetch outgoing imports without computing list_file_dependencies' reverse edges.
pub(crate) fn import_refs_for_file(db: &Database, caller_file: &str) -> Result<Vec<String>> {
    let mut refs = Vec::new();
    if let Some(file_id) = db.file_id_for_path(caller_file)? {
        let aliases = JsAliases::load(db)?;
        for (to_name, kind) in db.import_refs_for_file_id(file_id)? {
            // Bindings retain evidence when a specifier names a re-exporting barrel.
            if !matches!(
                kind,
                ReferenceKind::Import
                    | ReferenceKind::ImportBinding
                    | ReferenceKind::Include
                    | ReferenceKind::TraitUse
            ) {
                continue;
            }
            for spec in aliases.effective(kind, &to_name, caller_file, None)?.iter() {
                if !is_package_import(kind, caller_file, &spec) {
                    refs.push(spec.into_owned());
                }
            }
        }
    }
    refs.sort();
    refs.dedup();
    Ok(refs)
}

/// An import ref with its shape read once, so matching it against every
/// candidate of a name repeats no substring search. A path specifier is
/// joined onto `importer`'s directory at most once, on first use.
pub(crate) struct ImportRef<'a> {
    text: &'a str,
    importer_file: &'a str,
    module_tail: Option<(&'a str, &'a str)>,
    rust_glob: bool,
    python_glob: bool,
    path_specifier: bool,
    path_target: std::cell::OnceCell<PathTarget>,
}

impl<'a> ImportRef<'a> {
    pub(crate) fn new(text: &'a str, importer: Importer<'a>) -> Self {
        Self {
            text,
            importer_file: importer.file,
            module_tail: text.rsplit_once("::"),
            rust_glob: text.ends_with("::*"),
            python_glob: text.ends_with(".*"),
            path_specifier: is_path_specifier(text),
            path_target: std::cell::OnceCell::new(),
        }
    }

    fn path_target(&self) -> &PathTarget {
        self.path_target
            .get_or_init(|| PathTarget::new(self.text, self.importer_file))
    }
}

/// The importing file's language facts that every import ref match reads.
#[derive(Clone, Copy)]
pub(crate) struct Importer<'a> {
    file: &'a str,
    rust: bool,
    python: bool,
}

impl<'a> Importer<'a> {
    pub(crate) fn new(file: &'a str) -> Self {
        Self {
            file,
            rust: file.ends_with(".rs"),
            python: codesage_protocol::python::is_python_path(file),
        }
    }
}

/// True when `import_ref` (e.g. `crate::helpers_a::helper`) names `sym` in
/// `sym_file` even if the symbol table only stores the bare tail (`helper`).
fn import_ref_targets_symbol(
    import_ref: &ImportRef<'_>,
    importer: Importer<'_>,
    callee_name: &str,
    sym: &Symbol,
) -> bool {
    let caller_file = importer.file;
    if import_ref.rust_glob || (importer.python && import_ref.python_glob) {
        return import_ref_targets_file(import_ref.text, caller_file, &sym.file_path);
    }
    if import_ref.text == sym.qualified_name || import_ref.text == sym.name {
        return true;
    }
    // JS/TS imports and C/C++ includes can name a file instead of a symbol.
    if import_ref.path_specifier {
        debug_assert_eq!(import_ref.importer_file, caller_file);
        return import_ref
            .path_target()
            .matches(import_ref.text, &sym.file_path);
    }
    let Some((module, tail)) = import_ref.module_tail else {
        return import_ref.text == callee_name && import_ref.text == sym.name;
    };
    if tail != callee_name && tail != sym.name {
        return false;
    }
    rust_module_candidates(module, caller_file)
        .iter()
        .any(|c| c == &sym.file_path)
}

pub(crate) fn import_ref_targets_symbol_with_modules(
    import_ref: &str,
    caller_file: &str,
    callee_name: &str,
    sym: &Symbol,
    modules: &crate::rust_modules::RustModules,
) -> bool {
    let importer = Importer::new(caller_file);
    prepared_import_targets_symbol(
        &ImportRef::new(import_ref, importer),
        importer,
        callee_name,
        sym,
        modules,
    )
}

/// [`import_ref_targets_symbol_with_modules`] over an import ref and
/// importer whose shapes were read once.
pub(crate) fn prepared_import_targets_symbol(
    import_ref: &ImportRef<'_>,
    importer: Importer<'_>,
    callee_name: &str,
    sym: &Symbol,
    modules: &crate::rust_modules::RustModules,
) -> bool {
    if importer.rust {
        if import_ref.text.starts_with("./") {
            return false;
        }
        if import_ref.rust_glob {
            return import_ref_targets_file_with_modules(
                import_ref.text,
                importer.file,
                &sym.file_path,
                modules,
            );
        }
        if let Some((module, tail)) = import_ref.module_tail
            && (tail == callee_name || tail == sym.name)
            && let Some(candidates) = modules.candidates(importer.file, module)
        {
            return candidates.contains(&sym.file_path);
        }
    }
    import_ref_targets_symbol(import_ref, importer, callee_name, sym)
}

/// Resolve conventional Cargo targets without crossing into the library's `src/`.
fn rust_module_candidates(module: &str, importer_file: &str) -> Vec<String> {
    if module == "crate"
        || module.starts_with("crate::")
        || module == "self"
        || module.starts_with("self::")
        || module == "super"
        || module.starts_with("super::")
    {
        return rust_glob_module_candidates(module, importer_file);
    }
    let module = module.strip_prefix("crate::").unwrap_or(module);
    if module.is_empty() || module == "crate" {
        return Vec::new();
    }
    let module_path = module.replace("::", "/");
    if let Some((src_root, _)) = rust_crate_layout(importer_file) {
        return vec![
            format!("{src_root}{module_path}.rs"),
            format!("{src_root}{module_path}/mod.rs"),
        ];
    }
    vec![
        format!("{module_path}.rs"),
        format!("{module_path}/mod.rs"),
        format!("src/{module_path}.rs"),
        format!("src/{module_path}/mod.rs"),
    ]
}

/// Conventional target directory and whether this file is its root. Shared
/// modules and manifest `path` overrides cannot establish unique crate membership.
pub(crate) fn rust_crate_layout(file: &str) -> Option<(&str, bool)> {
    let source_start = file
        .rfind("/src/")
        .map(|i| i + 1)
        .or_else(|| file.starts_with("src/").then_some(0));
    if let Some(start) = source_start
        && !file[start..].starts_with("src/bin/")
    {
        let root_end = start + "src/".len();
        return Some((
            &file[..root_end],
            matches!(&file[root_end..], "lib.rs" | "main.rs"),
        ));
    }
    for marker in ["src/bin/", "tests/", "benches/", "examples/"] {
        let start = file
            .rfind(&format!("/{marker}"))
            .map(|i| i + 1)
            .or_else(|| file.starts_with(marker).then_some(0));
        if let Some(start) = start {
            let end = start + marker.len();
            return Some(match file[end..].find('/') {
                Some(subdir) => {
                    let root_end = end + subdir + 1;
                    (&file[..root_end], &file[root_end..] == "main.rs")
                }
                None => (&file[..end], true),
            });
        }
    }
    None
}

/// File-level counterpart of [`import_ref_targets_symbol`]: true when the
/// import/include ref recorded in `importer_file` resolves to `target_file`.
/// Backs `list_dependencies`' `imported_by`, whose SQL half only joins refs
/// that name a symbol. Path specifiers (`./util.js`, `dir/foo.h`) and Rust
/// `use crate::…` module paths name a file or module and never join.
pub(crate) fn import_ref_targets_file(
    import_ref: &str,
    importer_file: &str,
    target_file: &str,
) -> bool {
    if codesage_protocol::python::is_python_path(importer_file)
        && codesage_protocol::python::is_python_path(target_file)
    {
        return crate::python_bindings::module_candidates(import_ref, importer_file)
            .iter()
            .any(|candidate| candidate == target_file);
    }
    if is_relative_specifier(import_ref) {
        return import_path_targets_file(import_ref, importer_file, target_file);
    }
    if import_ref.contains("::") {
        if let Some(module) = import_ref.strip_suffix("::*") {
            return rust_glob_module_candidates(module, importer_file)
                .iter()
                .any(|candidate| candidate == target_file);
        }
        // `use crate::util` names util.rs directly; `use crate::util::helper`
        // names it through the parent of the imported item. External paths
        // (`std::io::Read`) derive candidates that match no indexed file.
        if rust_module_candidates(import_ref, importer_file)
            .iter()
            .any(|c| c == target_file)
        {
            return true;
        }
        return import_ref.rsplit_once("::").is_some_and(|(module, _)| {
            rust_module_candidates(module, importer_file)
                .iter()
                .any(|c| c == target_file)
        });
    }
    // A bare JavaScript/TypeScript specifier (`lodash/fp`, `lib/b.js`) names a
    // package here; callers rewrite a `baseUrl`/`paths` alias to its relative
    // form first (`JsAliases::effective`).
    importer_dialect(importer_file) == ImporterDialect::CFamily
        && quoted_include_candidates(import_ref, importer_file)
            .iter()
            .any(|c| c == target_file)
}

/// How an importer's directives name files, from its extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImporterDialect {
    JavaScript,
    TypeScript,
    CFamily,
    Other,
}

pub(crate) fn is_js_importer(importer_file: &str) -> bool {
    matches!(
        importer_dialect(importer_file),
        ImporterDialect::JavaScript | ImporterDialect::TypeScript
    )
}

fn importer_dialect(importer_file: &str) -> ImporterDialect {
    match codesage_parser::detect::detect_language(std::path::Path::new(importer_file)) {
        Some(codesage_protocol::Language::JavaScript) => ImporterDialect::JavaScript,
        Some(codesage_protocol::Language::TypeScript) => ImporterDialect::TypeScript,
        Some(codesage_protocol::Language::C | codesage_protocol::Language::Cpp) => {
            ImporterDialect::CFamily
        }
        _ => ImporterDialect::Other,
    }
}

/// Conventional quoted-include candidates, without assuming compiler flags.
/// Only the includer's own directory has known precedence; indexed fallback
/// candidates must be checked for ambiguity before becoming edges.
fn quoted_include_candidates(import_ref: &str, importer_file: &str) -> Vec<String> {
    if import_ref.starts_with(['<', '/']) || !(import_ref.contains('/') || import_ref.contains('.'))
    {
        return Vec::new();
    }
    let base = importer_file.rsplit_once('/').map_or("", |(dir, _)| dir);
    let mut candidates: Vec<String> = lexical_join(base, import_ref).into_iter().collect();
    candidates.extend(lexical_join("", import_ref));
    let mut ancestor = base;
    loop {
        let include = if ancestor.is_empty() {
            "include".to_string()
        } else {
            format!("{ancestor}/include")
        };
        candidates.extend(lexical_join(&include, import_ref));
        if ancestor.is_empty() {
            break;
        }
        ancestor = ancestor.rsplit_once('/').map_or("", |(parent, _)| parent);
    }
    candidates.extend(lexical_join("src", import_ref));
    let mut seen = HashSet::new();
    candidates.retain(|candidate| seen.insert(candidate.clone()));
    candidates
}

/// The indexed paths a JavaScript/TypeScript module specifier or a C/C++
/// include may name. JavaScript/TypeScript retain resolver order; C/C++
/// conventional roots after the includer's directory have unknown precedence. For a
/// JS/TS or C/C++ importer and a specifier without `::`,
/// `import_ref_targets_file(spec, importer, t)` holds exactly when `t` is in
/// this list. Indexed consumers must use [`indexed_path_import_candidates`]
/// or [`resolved_path_import_candidates`] to apply C/C++ selection and ambiguity.
/// Every other importer (Rust, Go, Python, ...) yields nothing. May repeat a path.
pub(crate) fn path_import_candidates(import_ref: &str, importer_file: &str) -> Vec<String> {
    let dialect = importer_dialect(importer_file);
    let relative = is_relative_specifier(import_ref);
    match dialect {
        ImporterDialect::JavaScript | ImporterDialect::TypeScript | ImporterDialect::CFamily
            if relative =>
        {
            join_relative_specifier(import_ref, importer_file)
                .map(|resolved| relative_file_candidates(&resolved, dialect))
                .unwrap_or_default()
        }
        ImporterDialect::CFamily if !import_ref.contains("::") => {
            quoted_include_candidates(import_ref, importer_file)
        }
        _ => Vec::new(),
    }
}

pub(crate) fn indexed_path_import_candidates(
    import_ref: &str,
    importer_file: &str,
    indexed: &HashSet<String>,
) -> Vec<String> {
    let candidates = path_import_candidates(import_ref, importer_file);
    let base = importer_file.rsplit_once('/').map_or("", |(dir, _)| dir);
    if importer_dialect(importer_file) == ImporterDialect::CFamily
        && let Some(local) = lexical_join(base, import_ref)
        && candidates.first() == Some(&local)
        && indexed.contains(&local)
    {
        return vec![local];
    }
    candidates
        .into_iter()
        .filter(|candidate| indexed.contains(candidate))
        .collect()
}

pub(crate) fn resolved_path_import_candidates(
    import_ref: &str,
    importer_file: &str,
    indexed: &HashSet<String>,
) -> Vec<String> {
    let candidates = indexed_path_import_candidates(import_ref, importer_file, indexed);
    if importer_dialect(importer_file) == ImporterDialect::CFamily && candidates.len() > 1 {
        Vec::new()
    } else {
        candidates
    }
}

const MAX_HEADER_INCLUDE_WORK: u32 = 1024;
const MAX_HEADER_INCLUDE_CACHE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug)]
pub(crate) struct HeaderIncludeDeadline;

impl std::fmt::Display for HeaderIncludeDeadline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("C/C++ header include walk reached its deadline")
    }
}

impl std::error::Error for HeaderIncludeDeadline {}

struct IncludedHeaders {
    paths: HashSet<String>,
    complete: bool,
}

impl IncludedHeaders {
    fn contains(&self, path: &str) -> Option<bool> {
        if self.paths.contains(path) {
            Some(true)
        } else {
            self.complete.then_some(false)
        }
    }
}

#[derive(Default)]
pub(crate) struct HeaderIncludes {
    reached: HashMap<String, IncludedHeaders>,
    cached_bytes: usize,
    deadline: Option<Instant>,
    capped: bool,
}

impl HeaderIncludes {
    pub(crate) fn with_deadline(deadline: Instant) -> Self {
        Self {
            deadline: Some(deadline),
            ..Self::default()
        }
    }

    pub(crate) fn capped(&self) -> bool {
        self.capped
    }

    pub(crate) fn replace_deadline(&mut self, deadline: Option<Instant>) -> Option<Instant> {
        std::mem::replace(&mut self.deadline, deadline)
    }

    /// None means the caller's include walk left this candidate unexamined.
    fn contains(&mut self, db: &Database, caller: &str, header: &str) -> Result<Option<bool>> {
        if let Some(reached) = self.reached.get(caller) {
            return Ok(reached.contains(header));
        }
        let reached = self.walk(db, caller)?;
        self.capped |= !reached.complete;
        let found = reached.contains(header);
        let bytes = caller
            .len()
            .saturating_add(std::mem::size_of::<(String, IncludedHeaders)>())
            .saturating_add(
                reached
                    .paths
                    .capacity()
                    .saturating_mul(std::mem::size_of::<String>() + 1),
            );
        let bytes = reached
            .paths
            .iter()
            .fold(bytes, |total, path| total.saturating_add(path.capacity()));
        if bytes <= MAX_HEADER_INCLUDE_CACHE_BYTES.saturating_sub(self.cached_bytes) {
            self.cached_bytes += bytes;
            self.reached.insert(caller.to_string(), reached);
        }
        Ok(found)
    }

    fn walk(&self, db: &Database, caller: &str) -> Result<IncludedHeaders> {
        let mut paths = HashSet::new();
        if importer_dialect(caller) != ImporterDialect::CFamily {
            return Ok(IncludedHeaders {
                paths,
                complete: true,
            });
        }
        let mut remaining = MAX_HEADER_INCLUDE_WORK;
        let mut frontier = VecDeque::from([caller.to_string()]);
        let complete = 'walk: loop {
            let Some(file) = frontier.pop_front() else {
                break true;
            };
            self.check_deadline()?;
            let directory = file.rsplit_once('/').map_or("", |(dir, _)| dir);
            for spec in db.include_refs_for_file(&file, remaining + 1)? {
                if !self.take_step(&mut remaining)? {
                    break 'walk false;
                }
                // An unindexed local header may shadow every compiler search root.
                if spec.starts_with(['<', '/']) {
                    continue;
                }
                let Some(target) = lexical_join(directory, &spec) else {
                    continue;
                };
                if !self.take_step(&mut remaining)? {
                    break 'walk false;
                }
                if target != caller
                    && !paths.contains(&target)
                    && db.file_id_for_path(&target)?.is_some()
                {
                    paths.insert(target.clone());
                    frontier.push_back(target);
                }
            }
        };
        Ok(IncludedHeaders { paths, complete })
    }

    fn check_deadline(&self) -> Result<()> {
        codesage_protocol::work::checkpoint()?;
        if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return Err(HeaderIncludeDeadline.into());
        }
        Ok(())
    }

    fn take_step(&self, remaining: &mut u32) -> Result<bool> {
        self.check_deadline()?;
        if *remaining == 0 {
            return Ok(false);
        }
        *remaining -= 1;
        Ok(true)
    }
}

/// False only when [`import_ref_targets_file_with_indexed`] rejects
/// `import_ref` from `importer_file` for every target file, so a caller
/// matching one row against many targets can skip it without asking.
pub(crate) fn import_ref_may_target_file(import_ref: &str, importer_file: &str) -> bool {
    importer_file.ends_with(".rs")
        || codesage_protocol::python::is_python_path(importer_file)
        || importer_dialect(importer_file) == ImporterDialect::CFamily
        || is_relative_specifier(import_ref)
        || import_ref.contains("::")
}

pub(crate) fn import_ref_targets_file_with_indexed(
    import_ref: &str,
    importer_file: &str,
    target_file: &str,
    modules: &crate::rust_modules::RustModules,
    indexed: &HashSet<String>,
) -> bool {
    if importer_dialect(importer_file) == ImporterDialect::CFamily {
        resolved_path_import_candidates(import_ref, importer_file, indexed)
            .iter()
            .any(|candidate| candidate == target_file)
    } else {
        import_ref_targets_file_with_modules(import_ref, importer_file, target_file, modules)
    }
}

/// The files [`import_ref_targets_file_with_indexed`] accepts for a Rust or
/// C/C++ importer, independent of the target: for those importers that
/// predicate holds for `t` exactly when the result contains `t`. None for
/// every other importer and for a Rust `../` specifier, whose match depends
/// on the target. Lets a caller testing one row against many files derive
/// the row's candidates once.
pub(crate) fn import_ref_file_candidates(
    import_ref: &str,
    importer_file: &str,
    modules: &crate::rust_modules::RustModules,
    indexed: &HashSet<String>,
) -> Option<Vec<String>> {
    if importer_dialect(importer_file) == ImporterDialect::CFamily {
        return Some(resolved_path_import_candidates(
            import_ref,
            importer_file,
            indexed,
        ));
    }
    if !importer_file.ends_with(".rs") {
        return None;
    }
    // `import_ref_targets_file_with_modules`, then `import_ref_targets_file`.
    if let Some(declaration) = import_ref.strip_prefix("./") {
        let module = format!("self::{}", declaration.replace('/', "::"));
        if let Some(candidates) = modules.candidates(importer_file, &module) {
            return Some(candidates);
        }
    } else if import_ref.contains("::") {
        let module = import_ref.strip_suffix("::*").unwrap_or(import_ref);
        if let Some(mut candidates) = modules.candidates(importer_file, module) {
            if !import_ref.ends_with("::*")
                && let Some((parent, _)) = module.rsplit_once("::")
                && let Some(parent_candidates) = modules.candidates(importer_file, parent)
            {
                candidates.extend(parent_candidates);
            }
            return Some(candidates);
        }
    }
    if import_ref.starts_with("./") {
        return Some(
            rust_module_subtree(importer_file)
                .and_then(|base| lexical_join(base.trim_end_matches('/'), import_ref))
                .map(|path| vec![format!("{path}.rs"), format!("{path}/mod.rs")])
                .unwrap_or_default(),
        );
    }
    if import_ref.starts_with("../") {
        return None;
    }
    if import_ref.contains("::") {
        if let Some(module) = import_ref.strip_suffix("::*") {
            return Some(rust_glob_module_candidates(module, importer_file));
        }
        let mut candidates = rust_module_candidates(import_ref, importer_file);
        if let Some((module, _)) = import_ref.rsplit_once("::") {
            candidates.extend(rust_module_candidates(module, importer_file));
        }
        return Some(candidates);
    }
    Some(Vec::new())
}

pub(crate) fn import_ref_targets_file_with_modules(
    import_ref: &str,
    importer_file: &str,
    target_file: &str,
    modules: &crate::rust_modules::RustModules,
) -> bool {
    if importer_file.ends_with(".rs") {
        if let Some(declaration) = import_ref.strip_prefix("./") {
            let module = format!("self::{}", declaration.replace('/', "::"));
            if let Some(candidates) = modules.candidates(importer_file, &module) {
                return candidates.iter().any(|candidate| candidate == target_file);
            }
        } else if import_ref.contains("::") {
            let module = import_ref.strip_suffix("::*").unwrap_or(import_ref);
            if let Some(mut candidates) = modules.candidates(importer_file, module) {
                if !import_ref.ends_with("::*")
                    && let Some((parent, _)) = module.rsplit_once("::")
                    && let Some(parent_candidates) = modules.candidates(importer_file, parent)
                {
                    candidates.extend(parent_candidates);
                }
                return candidates.iter().any(|candidate| candidate == target_file);
            }
        }
    }
    import_ref_targets_file(import_ref, importer_file, target_file)
}

fn rust_glob_module_candidates(module: &str, importer_file: &str) -> Vec<String> {
    let (root, is_root) = rust_crate_layout(importer_file).unwrap_or(("", false));
    let relative = &importer_file[root.len()..];
    let mut parts: Vec<&str> = relative.trim_end_matches(".rs").split('/').collect();
    if is_root {
        parts.clear();
    } else if matches!(parts.last(), Some(&"lib" | &"main" | &"mod")) {
        parts.pop();
    }
    let mut module_parts = module.split("::").peekable();
    match module_parts.peek().copied() {
        Some("crate") => {
            parts.clear();
            module_parts.next();
        }
        Some("self") => {
            module_parts.next();
        }
        Some("super") => {
            while module_parts.peek() == Some(&"super") {
                if parts.pop().is_none() {
                    return Vec::new();
                }
                module_parts.next();
            }
        }
        _ => return rust_module_candidates(module, importer_file),
    }
    parts.extend(module_parts);
    if parts.is_empty() {
        if is_root {
            vec![importer_file.to_string()]
        } else {
            vec![format!("{root}lib.rs"), format!("{root}main.rs")]
        }
    } else {
        let path = parts.join("/");
        vec![format!("{root}{path}.rs"), format!("{root}{path}/mod.rs")]
    }
}

fn is_path_specifier(s: &str) -> bool {
    is_relative_specifier(s) || s.contains('/')
}

/// `./x`, `../x`, or a JavaScript/TypeScript `.` or `..`, which name the
/// importer's own directory and its parent.
pub(crate) fn is_relative_specifier(spec: &str) -> bool {
    matches!(spec, "." | "..") || spec.starts_with("./") || spec.starts_with("../")
}

/// Joins a relative specifier onto its importer's directory. A specifier
/// whose last part is empty, `.`, or `..` names a directory, and its joined
/// path keeps a trailing `/` (the project root is `""`): JavaScript and
/// TypeScript resolvers load that directory's index file for it, never a
/// file that shares the directory's name.
fn join_relative_specifier(spec: &str, importer_file: &str) -> Option<String> {
    let base = importer_file.rsplit_once('/').map_or("", |(dir, _)| dir);
    let mut joined = lexical_join(base, spec)?;
    if !joined.is_empty() && matches!(spec.rsplit('/').next(), Some("" | "." | "..")) {
        joined.push('/');
    }
    Some(joined)
}

/// Whether a joined path can only be a directory: one that keeps the trailing
/// `/` of [`join_relative_specifier`], or the project root.
fn names_directory(joined: &str) -> bool {
    joined.is_empty() || joined.ends_with('/')
}

/// Extensions a bare relative JavaScript/TypeScript specifier (`./foo`) may
/// omit, in resolver order: TypeScript tries its own sources and declarations
/// before JavaScript, Node-style JavaScript resolution the reverse. The same
/// list, in the same order, is tried for the directory-index form
/// (`./utils` -> `utils/index.ts`).
const TS_EXTENSION_ORDER: [&str; 9] =
    ["ts", "tsx", "d.ts", "js", "jsx", "mts", "cts", "mjs", "cjs"];
const JS_EXTENSION_ORDER: [&str; 9] =
    ["js", "jsx", "mjs", "cjs", "ts", "tsx", "d.ts", "mts", "cts"];

/// The source files an emitted JavaScript extension may stand for. TypeScript
/// ESM requires the *emitted* extension in the specifier, so `./foo.js`
/// routinely names `foo.ts` on disk; `./foo.mjs` names `foo.mts`, `./foo.cjs`
/// names `foo.cts`, and `./foo.jsx` names `foo.tsx`. No other extension is
/// swapped.
fn emitted_extension_sources(ext: &str) -> &'static [&'static str] {
    match ext {
        "js" => &["ts", "tsx", "d.ts"],
        "jsx" => &["tsx"],
        "mjs" => &["mts"],
        "cjs" => &["cts"],
        _ => &[],
    }
}

fn import_path_targets_file(spec: &str, caller_file: &str, sym_file: &str) -> bool {
    PathTarget::new(spec, caller_file).matches(spec, sym_file)
}

/// The part of [`import_path_targets_file`] that depends only on the
/// specifier and its importer, so one import ref matched against many
/// candidate files joins its path once.
enum PathTarget {
    /// Rust `./x` from a module file: the module path under its subtree.
    RustModule(Option<String>),
    /// `./x`, `../x`, `.`, or `..`, joined onto the importer's directory.
    Relative(Option<ResolvedRelative>, ImporterDialect),
    /// A bare JavaScript/TypeScript specifier names a package.
    Package,
    /// A C/C++ include or other bare path, matched as written.
    Include,
}

/// A relative specifier joined onto its importer's directory, with the
/// position of its complete module extension's dot read once.
struct ResolvedRelative {
    path: String,
    ext_dot: Option<usize>,
}

impl ResolvedRelative {
    fn new(path: String) -> Self {
        let ext_dot = complete_extension_dot(&path);
        Self { path, ext_dot }
    }
}

impl PathTarget {
    fn new(spec: &str, caller_file: &str) -> Self {
        if caller_file.ends_with(".rs") && spec.starts_with("./") {
            return Self::RustModule(
                rust_module_subtree(caller_file)
                    .and_then(|base| lexical_join(base.trim_end_matches('/'), spec)),
            );
        }
        if is_relative_specifier(spec) {
            let dialect = importer_dialect(caller_file);
            return Self::Relative(
                join_relative_specifier(spec, caller_file).map(ResolvedRelative::new),
                dialect,
            );
        }
        // A bare JavaScript/TypeScript specifier names a package, matching
        // `import_ref_targets_file`; aliases arrive already rewritten.
        if matches!(
            importer_dialect(caller_file),
            ImporterDialect::JavaScript | ImporterDialect::TypeScript
        ) {
            return Self::Package;
        }
        Self::Include
    }

    fn matches(&self, spec: &str, sym_file: &str) -> bool {
        match self {
            Self::RustModule(path) => path.as_deref().is_some_and(|path| {
                sym_file.strip_suffix(".rs") == Some(path)
                    || sym_file.strip_suffix("/mod.rs") == Some(path)
            }),
            Self::Relative(resolved, dialect) => resolved.as_ref().is_some_and(|resolved| {
                relative_file_matches_at(&resolved.path, resolved.ext_dot, sym_file, *dialect)
            }),
            Self::Package => false,
            // Do not infer extensions for package paths. Include suffixes
            // require a separator boundary so `net/utils.h` cannot claim
            // `net_utils.h`.
            Self::Include => spec == sym_file || sym_file.ends_with(&format!("/{spec}")),
        }
    }
}

/// The importer-relative forms (`./x`, `../lib/y`) of a bare JavaScript or
/// TypeScript import specifier, sorted. One that the importer's governing
/// `tsconfig`/`jsconfig` maps through `compilerOptions.paths` or `baseUrl` has
/// one: the first mapped path, in TypeScript's order, whose extension or
/// directory-index candidates name a file `exists` accepts. Every
/// relative-specifier consumer then resolves the alias as it resolves `./x`.
/// One that the nearest `package.json` maps through `imports`, or that names a
/// workspace package, has the file TypeScript reads for types and the file that
/// runs, for each way in `loads`. Those are files, taken as they stand. A source
/// read for types stands for code that isn't indexed, such as build output.
pub(crate) fn js_mapped_specifiers(
    configs: &codesage_protocol::js_paths::JsPathConfigs,
    spec: &str,
    importer_file: &str,
    loads: JsImportLoads,
    indexed: &dyn IndexedPaths,
) -> Result<Vec<JsImportMapping>> {
    let dialect = importer_dialect(importer_file);
    let mut out: Vec<JsImportMapping> = Vec::new();
    if configs.maps_nothing()
        || !matches!(
            dialect,
            ImporterDialect::JavaScript | ImporterDialect::TypeScript
        )
    {
        return Ok(out);
    }
    if !codesage_protocol::js_paths::is_bare_specifier(spec) {
        return Ok(out);
    }
    let dir = codesage_protocol::js_paths::parent_dir(importer_file);
    for path in configs.module_paths(spec, importer_file) {
        if first_relative_candidate(&path, dialect, &mut |file| indexed.file(file))?.is_some() {
            out.push(JsImportMapping {
                specifier: relative_specifier(dir, &path),
                file_for: None,
            });
            return Ok(out);
        }
    }
    for load in loads.iter() {
        let paths = configs.package_paths(spec, importer_file, load);
        // Node runs the file a target names, and TypeScript reads the source it
        // stands for first. The order for JavaScript has both right, since only
        // TypeScript files are types. A target without an extension takes the one
        // a relative specifier would. The flag tells that a directory ended the
        // search, which Node loads through neither `imports` nor `exports`.
        let first = |targets: &[String], accepts: fn(&str) -> bool| {
            for path in targets {
                if !paths.directories && indexed.directory(path)? {
                    return Ok((None, true));
                }
                let mut takes = |file: &str| Ok(accepts(file) && indexed.file(file)?);
                let order = if complete_extension_dot(path).is_some() {
                    ImporterDialect::JavaScript
                } else {
                    dialect
                };
                let found = first_relative_candidate(path, order, &mut takes)?;
                if found.is_some() {
                    return Ok((found, false));
                }
                if let Some(declarations) = declarations_beside(path)
                    && takes(&declarations)?
                {
                    return Ok((Some(declarations), false));
                }
            }
            anyhow::Ok((None, false))
        };
        // TypeScript passes over JavaScript while a later target has types.
        let (mut types, _) = first(&paths.types, is_typescript_file)?;
        let runs = |file: &str| !is_declaration_file(file);
        let (mut runtime, ended) = match completed_by_node(&paths.probed, indexed)? {
            Some(file) => (Some(file), false),
            None => first(&paths.runtime, runs)?,
        };
        if !ended && runtime.is_none() && types.as_deref().is_none_or(is_declaration_file) {
            (runtime, _) = first(&paths.fallback, runs)?;
            if types.is_none() {
                (types, _) = first(&paths.fallback, is_typescript_file)?;
            }
        }
        if runtime.is_none() && !ended && !paths.runtime.is_empty() {
            runtime = types.take_if(|file| !is_declaration_file(file));
        }
        types = types.filter(|file| runtime.as_ref() != Some(file));
        for (file, runs) in [(types, false), (runtime, true)] {
            let Some(file) = file else { continue };
            let specifier = relative_specifier(dir, &file);
            let known = out.iter().position(|known| known.specifier == specifier);
            let at = known.unwrap_or_else(|| {
                out.push(JsImportMapping {
                    specifier,
                    file_for: None,
                });
                out.len() - 1
            });
            let file_for = out[at].file_for.get_or_insert_default();
            if runs {
                file_for.runs.add(load);
            } else {
                file_for.types.add(load);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// The first file Node loads for one of `paths` as `main` or as a path in a
/// package without `exports`.
fn completed_by_node(paths: &[String], indexed: &dyn IndexedPaths) -> Result<Option<String>> {
    for path in paths {
        let files = if names_directory(path) {
            vec![format!("{path}index.js")]
        } else {
            vec![
                path.clone(),
                format!("{path}.js"),
                format!("{path}/index.js"),
            ]
        };
        for file in files {
            if !is_declaration_file(&file) && indexed.file(&file)? {
                return Ok(Some(file));
            }
        }
    }
    Ok(None)
}

/// The declarations TypeScript reads for a package target in place of a `.mjs`,
/// `.cjs` or `.jsx` file. [`emitted_extension_sources`] has those of a `.js`.
fn declarations_beside(target: &str) -> Option<String> {
    [(".mjs", ".d.mts"), (".cjs", ".d.cts"), (".jsx", ".d.ts")]
        .iter()
        .find_map(|(code, types)| Some(format!("{}{types}", target.strip_suffix(code)?)))
}

/// The indexed files and the directories they lie in.
pub(crate) trait IndexedPaths {
    fn file(&self, path: &str) -> Result<bool>;
    fn directory(&self, path: &str) -> Result<bool>;
}

impl IndexedPaths for Database {
    fn file(&self, path: &str) -> Result<bool> {
        Ok(self.file_id_for_path(path)?.is_some())
    }

    fn directory(&self, path: &str) -> Result<bool> {
        self.has_files_below(path)
    }
}

fn is_typescript_file(path: &str) -> bool {
    [".ts", ".tsx", ".mts", ".cts"]
        .iter()
        .any(|suffix| path.ends_with(suffix))
}

/// A TypeScript declaration file, which loads nothing at runtime.
pub(crate) fn is_declaration_file(path: &str) -> bool {
    [".d.ts", ".d.mts", ".d.cts"]
        .iter()
        .any(|suffix| path.ends_with(suffix))
}

/// The first of [`relative_file_candidates`] that `exists` accepts, tried in
/// order through one reused buffer instead of the whole list.
fn first_relative_candidate(
    resolved: &str,
    dialect: ImporterDialect,
    exists: &mut dyn FnMut(&str) -> Result<bool>,
) -> Result<Option<String>> {
    let order = match dialect {
        ImporterDialect::TypeScript => &TS_EXTENSION_ORDER,
        ImporterDialect::JavaScript => &JS_EXTENSION_ORDER,
        ImporterDialect::CFamily | ImporterDialect::Other => {
            return Ok(exists(resolved)?.then(|| resolved.to_string()));
        }
    };
    if names_directory(resolved) || complete_extension_dot(resolved).is_some() {
        for candidate in relative_file_candidates(resolved, dialect) {
            if exists(&candidate)? {
                return Ok(Some(candidate));
            }
        }
        return Ok(None);
    }
    if exists(resolved)? {
        return Ok(Some(resolved.to_string()));
    }
    let mut buffer = String::with_capacity(resolved.len() + 12);
    for separator in [".", "/index."] {
        for ext in order {
            buffer.clear();
            buffer.push_str(resolved);
            buffer.push_str(separator);
            buffer.push_str(ext);
            if exists(&buffer)? {
                return Ok(Some(buffer));
            }
        }
    }
    Ok(None)
}

/// Ends an importer-relative specifier that names one file as it stands, with
/// no probing: `./lib.js` stays that file beside a `lib.ts`. No path holds it.
const EXACT_FILE: char = '\0';

/// What an import row's module specifier resolves as.
pub(crate) enum ImportSpecs<'a> {
    Written(&'a str),
    /// The importer-relative specifiers it maps to for one load, or for all.
    Mapped(Cow<'a, [JsImportMapping]>, Option<JsLoad>),
}

impl ImportSpecs<'_> {
    /// Relative specifiers for the functions that match an importer's
    /// specifiers with files; one that ends in [`EXACT_FILE`] matches one.
    pub(crate) fn iter(&self) -> impl Iterator<Item = Cow<'_, str>> {
        self.matching(maps_for)
    }

    /// [`Self::iter`] without the files that only give types.
    pub(crate) fn running(&self) -> impl Iterator<Item = Cow<'_, str>> {
        self.matching(|mapping, load| match (mapping.file_for, load) {
            (Some(loads), Some(load)) => loads.runs.contains(load),
            (Some(loads), None) => loads.runs != JsImportLoads::default(),
            (None, _) => true,
        })
    }

    fn matching(
        &self,
        accepts: fn(&JsImportMapping, Option<JsLoad>) -> bool,
    ) -> impl Iterator<Item = Cow<'_, str>> {
        let (written, mapped, load) = match self {
            Self::Written(spec) => (Some(Cow::Borrowed(*spec)), &[][..], None),
            Self::Mapped(mapped, load) => (None, mapped.as_ref(), *load),
        };
        written.into_iter().chain(
            mapped
                .iter()
                .filter(move |mapping| accepts(mapping, load))
                .map(|mapping| match mapping.file_for {
                    Some(_) => Cow::Owned(format!("{}{EXACT_FILE}", mapping.specifier)),
                    None => Cow::Borrowed(mapping.specifier.as_str()),
                }),
        )
    }
}

fn maps_for(mapping: &JsImportMapping, load: Option<JsLoad>) -> bool {
    match (mapping.file_for, load) {
        (Some(loads), Some(load)) => loads.contains(load),
        _ => true,
    }
}

/// How import rows' JavaScript/TypeScript module specifiers resolve for one
/// query: the mappings the last index pass stored, and, for files a
/// working-tree overlay replaced since then, the governing configs applied
/// on the spot.
pub(crate) struct JsAliases<'db> {
    db: &'db Database,
    mappings: Arc<JsImportMappings>,
    overlay: HashSet<String>,
    configs: std::cell::OnceCell<Arc<codesage_protocol::js_paths::JsPathConfigs>>,
    /// How each overlay file read so far loads its specifiers.
    loads: std::cell::RefCell<HashMap<String, SpecifierLoads>>,
}

type SpecifierLoads = HashMap<String, JsImportLoads>;

impl<'db> JsAliases<'db> {
    pub(crate) fn load(db: &'db Database) -> Result<Self> {
        let overlay = if db.has_structural_overlay()? {
            db.structural_overlay_paths()?.into_iter().collect()
        } else {
            HashSet::new()
        };
        Ok(Self {
            db,
            mappings: db.js_import_mappings()?,
            overlay,
            configs: std::cell::OnceCell::new(),
            loads: std::cell::RefCell::default(),
        })
    }

    /// [`Self::effective`] for how `row` itself loads its specifier.
    pub(crate) fn of_row<'a>(
        &'a self,
        row: &'a codesage_protocol::Reference,
    ) -> Result<ImportSpecs<'a>> {
        self.effective(
            row.kind,
            &row.to_name,
            &row.from_file,
            Some(JsLoad::of_mask(row.macro_mask)),
        )
    }

    /// The specifiers an import row resolves as: for a module specifier
    /// (`Import`) the importer's configs map, its importer-relative forms;
    /// `spec` itself otherwise. Binding names never map. Without a `load`, the
    /// forms for every way the file loads the specifier.
    pub(crate) fn effective<'a>(
        &'a self,
        kind: ReferenceKind,
        spec: &'a str,
        importer_file: &str,
        load: Option<JsLoad>,
    ) -> Result<ImportSpecs<'a>> {
        if kind != ReferenceKind::Import {
            return Ok(ImportSpecs::Written(spec));
        }
        if !self.overlay.contains(importer_file) {
            return Ok(match self.mappings.get(importer_file, spec) {
                Some(mapped) => ImportSpecs::Mapped(Cow::Borrowed(mapped), load),
                None => ImportSpecs::Written(spec),
            });
        }
        let configs = match self.configs.get() {
            Some(configs) => configs,
            None => {
                let loaded = self.db.js_path_configs()?;
                self.configs.get_or_init(|| loaded)
            }
        };
        let db = self.db;
        let loads = self.overlay_loads(spec, importer_file)?;
        let mapped = js_mapped_specifiers(configs, spec, importer_file, loads, db)?;
        Ok(if mapped.is_empty() {
            ImportSpecs::Written(spec)
        } else {
            ImportSpecs::Mapped(Cow::Owned(mapped), load)
        })
    }

    fn overlay_loads(&self, spec: &str, importer_file: &str) -> Result<JsImportLoads> {
        if !self.loads.borrow().contains_key(importer_file) {
            let mut loads = SpecifierLoads::new();
            for row in self
                .db
                .references_in_file_range(importer_file, 1, u32::MAX)?
            {
                if row.kind == ReferenceKind::Import {
                    loads
                        .entry(row.to_name)
                        .or_default()
                        .add(JsLoad::of_mask(row.macro_mask));
                }
            }
            self.loads
                .borrow_mut()
                .insert(importer_file.to_string(), loads);
        }
        Ok(self.loads.borrow()[importer_file]
            .get(spec)
            .copied()
            .unwrap_or_default())
    }
}

/// `./target` or `../../target` from directory `from_dir` to project path
/// `to`. `from_dir` itself or a directory above it is spelled by name
/// (`../src` from `src`), since `./` and `../` name only a directory and `to`
/// may also be a file beside it (`src.ts`).
fn relative_specifier(from_dir: &str, to: &str) -> String {
    let from: Vec<&str> = from_dir.split('/').filter(|s| !s.is_empty()).collect();
    let to_parts: Vec<&str> = to.split('/').filter(|s| !s.is_empty()).collect();
    let common = from
        .iter()
        .zip(&to_parts)
        .take_while(|(a, b)| a == b)
        .count()
        .min(to_parts.len().saturating_sub(1));
    let ups = from.len() - common;
    let rest = to_parts[common..].join("/");
    if ups == 0 {
        format!("./{rest}")
    } else {
        format!("{}{rest}", "../".repeat(ups))
    }
}

/// The project path a JavaScript/TypeScript relative specifier joins to from
/// its importer, before extension and directory-index probing. One that names
/// a directory keeps a trailing `/`; see [`join_relative_specifier`].
pub(crate) fn js_relative_join(spec: &str, importer_file: &str) -> Option<String> {
    join_relative_specifier(spec, importer_file)
}

/// Whether a relative specifier joined to `joined` in `importer_file` loads
/// `target` under that importer's probing rules.
pub(crate) fn js_joined_path_loads(joined: &str, importer_file: &str, target: &str) -> bool {
    relative_file_matches(joined, target, importer_dialect(importer_file))
}

/// Every joined path whose probing can reach `target`: the target itself, also
/// as an [`EXACT_FILE`], the target without each module extension it ends with, its directory
/// (as `dir` and `dir/`) when it is an `index` file, and the emitted
/// JavaScript names a TypeScript source stands for. A superset;
/// [`js_joined_path_loads`] decides each.
pub(crate) fn js_joined_paths_loading(target: &str) -> Vec<String> {
    let mut out = vec![target.to_string(), format!("{target}{EXACT_FILE}")];
    let (dir, name) = target.rsplit_once('/').unwrap_or(("", target));
    for ext in TS_EXTENSION_ORDER {
        if let Some(stem) = target.strip_suffix(ext).and_then(|s| s.strip_suffix('.')) {
            out.push(stem.to_string());
            for (source, emitted) in [
                ("ts", "js"),
                ("tsx", "js"),
                ("d.ts", "js"),
                ("tsx", "jsx"),
                ("mts", "mjs"),
                ("cts", "cjs"),
            ] {
                if ext == source {
                    out.push(format!("{stem}.{emitted}"));
                }
            }
        }
        if name.strip_prefix("index.") == Some(ext) {
            out.push(dir.to_string());
            out.push(format!("{dir}/"));
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Whether `sym_file` is one of [`relative_file_candidates`] for `resolved`,
/// reading the extension dot itself. Outside tests only
/// [`js_joined_path_loads`] calls it; call resolution keeps the dot in
/// [`ResolvedRelative`] and calls [`relative_file_matches_at`].
fn relative_file_matches(resolved: &str, sym_file: &str, dialect: ImporterDialect) -> bool {
    relative_file_matches_at(
        resolved,
        complete_extension_dot(resolved),
        sym_file,
        dialect,
    )
}

use module_extension::complete_extension_dot;

/// Private so that [`complete_extension_dot`] is the only code that decides
/// whether an extension is complete.
mod module_extension {
    /// Extensions the resolver takes as written, never appending another:
    /// every JavaScript/TypeScript module flavor plus JSON.
    fn is_complete_module_extension(ext: &str) -> bool {
        matches!(
            ext,
            "js" | "jsx" | "mjs" | "cjs" | "ts" | "tsx" | "mts" | "cts" | "json"
        )
    }

    /// The offset of the dot before `resolved`'s extension when that
    /// extension is a complete module extension. A dot in a directory name
    /// leaves a `/` in the extension, which no complete module extension
    /// contains. A joined path matched against many files reads it once.
    pub(super) fn complete_extension_dot(resolved: &str) -> Option<usize> {
        let dot = resolved.rfind('.')?;
        is_complete_module_extension(&resolved[dot + 1..]).then_some(dot)
    }
}

/// [`relative_file_matches`] with `dot` from [`complete_extension_dot`],
/// decided without building the list: call resolution runs this once per
/// import ref per candidate definition, through [`PathTarget::matches`].
fn relative_file_matches_at(
    resolved: &str,
    dot: Option<usize>,
    sym_file: &str,
    dialect: ImporterDialect,
) -> bool {
    if let Some(file) = resolved.strip_suffix(EXACT_FILE) {
        return file == sym_file;
    }
    let order = match dialect {
        ImporterDialect::TypeScript => &TS_EXTENSION_ORDER,
        ImporterDialect::JavaScript => &JS_EXTENSION_ORDER,
        ImporterDialect::CFamily | ImporterDialect::Other => return resolved == sym_file,
    };
    if let Some(dot) = dot {
        return resolved == sym_file
            || sym_file
                .strip_prefix(&resolved[..dot])
                .and_then(|rest| rest.strip_prefix('.'))
                .is_some_and(|ext| emitted_extension_sources(&resolved[dot + 1..]).contains(&ext));
    }
    let Some(rest) = sym_file.strip_prefix(resolved) else {
        return false;
    };
    if names_directory(resolved) {
        return rest
            .strip_prefix("index.")
            .is_some_and(|ext| order.contains(&ext));
    }
    let ext = match (rest.strip_prefix("/index."), rest.strip_prefix('.')) {
        (Some(ext), _) => ext,
        (None, Some(ext)) => ext,
        (None, None) => return rest.is_empty(),
    };
    order.contains(&ext)
}

/// The files a relative specifier, already joined onto the importer's
/// directory, may name, in resolver order. A C/C++ include and any importer
/// outside JavaScript/TypeScript name exactly `resolved`. For JavaScript and
/// TypeScript, an emitted extension also names its TypeScript source (see
/// [`emitted_extension_sources`]), tried first from a TypeScript importer; a
/// complete module extension is never appended to (`foo.js` must not claim
/// `foo.js.ts`); anything else, including no extension or a non-module one
/// (`./vite.config`, `./logo.svg`), gains each JS/TS extension and then the
/// directory-index form. A joined path that names a directory (`src/`, or
/// `""` for the project root) has only that form. Directory dots are not
/// extensions (`dir.v1/foo` must not claim `dir.ts`). An [`EXACT_FILE`] names
/// only itself.
fn relative_file_candidates(resolved: &str, dialect: ImporterDialect) -> Vec<String> {
    if let Some(file) = resolved.strip_suffix(EXACT_FILE) {
        return vec![file.to_string()];
    }
    let order = match dialect {
        ImporterDialect::TypeScript => &TS_EXTENSION_ORDER,
        ImporterDialect::JavaScript => &JS_EXTENSION_ORDER,
        ImporterDialect::CFamily | ImporterDialect::Other => return vec![resolved.to_string()],
    };
    if names_directory(resolved) {
        return order
            .iter()
            .map(|ext| format!("{resolved}index.{ext}"))
            .collect();
    }
    if let Some(dot) = complete_extension_dot(resolved) {
        let stem = &resolved[..dot];
        let sources = emitted_extension_sources(&resolved[dot + 1..])
            .iter()
            .map(|source| format!("{stem}.{source}"));
        return if dialect == ImporterDialect::TypeScript {
            sources
                .chain(std::iter::once(resolved.to_string()))
                .collect()
        } else {
            std::iter::once(resolved.to_string())
                .chain(sources)
                .collect()
        };
    }
    std::iter::once(resolved.to_string())
        .chain(order.iter().map(|ext| format!("{resolved}.{ext}")))
        .chain(order.iter().map(|ext| format!("{resolved}/index.{ext}")))
        .collect()
}

pub(crate) fn is_callee_reference(kind: ReferenceKind) -> bool {
    matches!(
        kind,
        ReferenceKind::Call
            | ReferenceKind::MacroCall
            | ReferenceKind::Instantiation
            | ReferenceKind::Import
            | ReferenceKind::ImportBinding
            | ReferenceKind::Include
            | ReferenceKind::Inheritance
            | ReferenceKind::TraitUse
            | ReferenceKind::TypeHint
    )
}

fn add_related_from_file(
    db: &Database,
    file_path: &str,
    line: u32,
    out: &mut Vec<SearchResult>,
    seen: &mut HashSet<(String, u32)>,
) -> Result<()> {
    let best = chunk_at_line(db, file_path, line)?;
    if let Some(c) = best {
        let key = (c.file_path.clone(), c.start_line);
        if seen.insert(key) {
            let mut result = SearchResult {
                file_path: c.file_path,
                language: parse_db_language(&c.language),
                content: c.content,
                start_line: c.start_line,
                end_line: c.end_line,
                score: 0.0,
                symbols: Vec::new(),
                trace: None,
            };
            annotate_with_symbols(db, std::slice::from_mut(&mut result))?;
            out.push(result);
        }
    }
    Ok(())
}

fn chunk_at_line(
    db: &Database,
    path: &str,
    line: u32,
) -> Result<Option<codesage_storage::RawSearchRow>> {
    if let Some(chunk) = db.overlay_source_chunk_at_line(path, line)? {
        return Ok(Some(chunk));
    }
    Ok(db
        .chunks_for_file(path)?
        .into_iter()
        .find(|chunk| chunk.start_line <= line && chunk.end_line >= line))
}

#[cfg(test)]
pub(crate) mod import_path_tests {
    use super::*;

    #[test]
    fn relative_path_target_matches_exactly_its_candidates() {
        let joined_paths = [
            "src/a",
            "src/a.js",
            "src/a.jsx",
            "src/a.mjs",
            "src/a.cjs",
            "src/a.ts",
            "src/a.d.ts",
            "src/a.json",
            "src/a.config",
            "src/a.config.js",
            "src/dir.v1/a",
            "src/dir.v1/a.js",
            "src/lib.js/a",
            "src/lib.ts/a.js",
            "src/.js",
            "a.js/index",
            "src/logo.svg",
            "src/a.css",
            "src/logo.png",
            "a",
            "src/",
            "src/lib.js/",
            "",
        ];
        let importers = ["main.ts", "main.js", "main.c", "main.py"];
        // Near misses fixed here, so a candidate list that drops a file
        // still has that file compared.
        let mut files: Vec<String> = [
            "src/ab.ts",
            "src/a.foo.ts",
            "src/a.js.ts",
            "src/a.d.ts.ts",
            "src/dir.ts",
            "src/logo.svg.ts",
            "src/logo.svg.js",
            "src/logo.svg/index.ts",
            "src/logo.ts",
            "src/a.css.ts",
            "src/a.css.js",
            "src/logo.png.ts",
            "src.ts",
            "src/index/index.ts",
            "src/index",
        ]
        .map(String::from)
        .to_vec();
        for joined in joined_paths {
            for importer in importers {
                files.extend(relative_file_candidates(joined, importer_dialect(importer)));
            }
        }
        for joined in joined_paths {
            let spec = format!("./{joined}");
            for importer in importers {
                let target = PathTarget::new(&spec, importer);
                let candidates = relative_file_candidates(joined, importer_dialect(importer));
                let mut probed = Vec::new();
                let found =
                    first_relative_candidate(joined, importer_dialect(importer), &mut |file| {
                        probed.push(file.to_string());
                        Ok(false)
                    })
                    .unwrap();
                assert!(found.is_none());
                assert_eq!(probed, candidates, "{importer} probes for {joined}");
                for file in &files {
                    assert_eq!(
                        target.matches(&spec, file),
                        candidates.contains(file),
                        "{importer} imports {spec}, file {file}"
                    );
                }
            }
        }
    }

    #[test]
    fn complete_extension_dot_accepts_only_module_extensions() {
        let complete: Vec<&str> = TS_EXTENSION_ORDER
            .iter()
            .chain(&JS_EXTENSION_ORDER)
            .chain(&["json"])
            .copied()
            .collect();
        for ext in &complete {
            let path = format!("src/a.{ext}");
            assert_eq!(complete_extension_dot(&path), path.rfind('.'), "{path}");
        }
        // Every extension of up to four lowercase letters, so adding one
        // outside the probe orders and JSON (`png`) fails here.
        let mut exts = vec![String::new()];
        let mut last = exts.clone();
        for _ in 0..4 {
            last = last
                .iter()
                .flat_map(|ext| ('a'..='z').map(move |c| format!("{ext}{c}")))
                .collect();
            exts.extend(last.iter().cloned());
        }
        let mut path = String::new();
        for ext in &exts {
            path.clear();
            path.push_str("src/a.");
            path.push_str(ext);
            let expected = complete.contains(&ext.as_str()).then_some("src/a".len());
            assert_eq!(complete_extension_dot(&path), expected, "{path}");
        }
    }

    #[test]
    fn joined_paths_loading_a_target_cover_every_candidate() {
        for joined in [
            "src/a",
            "src/a.js",
            "src/a.jsx",
            "src/a.mjs",
            "src/a.cjs",
            "src/a.json",
            "src/a.config",
            "src/dir",
            "a",
        ] {
            for dialect in [ImporterDialect::TypeScript, ImporterDialect::JavaScript] {
                for candidate in relative_file_candidates(joined, dialect) {
                    assert!(
                        js_joined_paths_loading(&candidate).contains(&joined.to_string()),
                        "{joined} -> {candidate}"
                    );
                    assert!(relative_file_matches(joined, &candidate, dialect));
                }
            }
        }
        assert!(!relative_file_matches(
            "src/a",
            "src/ab.ts",
            ImporterDialect::TypeScript
        ));
        assert!(!relative_file_matches(
            "src/a",
            "src/a.foo.ts",
            ImporterDialect::TypeScript
        ));
    }

    /// The cycle graph looks candidates up in the file set; `list_dependencies`
    /// tests each file with the predicate. Both must name the same targets.
    #[test]
    fn path_import_candidates_agree_with_the_file_predicate() {
        let targets = [
            "lib/b.js",
            "lib/b.ts",
            "lib/b.d.ts",
            "lib/b/index.js",
            "lib/b/index.tsx",
            "lib/b.js.ts",
            "b.js",
            "lib/dir.v1/foo.ts",
            "lib/dir.ts",
            "src/x.h",
            "x.h",
            "sub/y.h",
            "src/sub/y.h",
            "other/sub/y.h",
            "stdio.h",
            "src/stdio.h",
            "src/<stdio.h>",
        ];
        let cases = [
            ("./b", "lib/a.js"),
            ("./b.js", "lib/a.ts"),
            ("../b.js", "lib/sub/a.js"),
            ("./b.js", "a.js"),
            ("./dir.v1/foo", "lib/a.ts"),
            ("../../escape.js", "lib/a.js"),
            (".", "lib/b/c.ts"),
            ("./", "lib/b/c.js"),
            ("..", "lib/b/d/e.ts"),
            ("../..", "lib/b/d/f/g.ts"),
            ("..", "a.js"),
            ("lodash/fp", "lib/a.js"),
            ("x.h", "src/main.c"),
            ("sub/y.h", "src/main.c"),
            ("sub/y.h", "main.c"),
            ("<stdio.h>", "src/main.c"),
            ("stdio.h", "src/main.c"),
        ];
        for (spec, importer) in cases {
            let candidates = path_import_candidates(spec, importer);
            for target in targets {
                assert_eq!(
                    candidates.iter().any(|c| c == target),
                    import_ref_targets_file(spec, importer, target),
                    "{spec} from {importer} -> {target}: {candidates:?}"
                );
            }
        }
        assert!(path_import_candidates("<stdio.h>", "src/main.c").is_empty());
    }

    #[test]
    fn candidates_follow_each_resolvers_order() {
        let first = |spec: &str, importer: &str| path_import_candidates(spec, importer)[0].clone();
        assert_eq!(first("./b.js", "lib/a.ts"), "lib/b.ts");
        assert_eq!(first("./b.js", "lib/a.js"), "lib/b.js");
        assert_eq!(first("./b", "lib/a.ts"), "lib/b");
        assert_eq!(path_import_candidates("./b", "lib/a.ts")[1], "lib/b.ts");
        assert_eq!(path_import_candidates("./b", "lib/a.js")[1], "lib/b.js");
        assert_eq!(
            path_import_candidates("x.h", "src/main.c"),
            vec!["src/x.h", "x.h", "src/include/x.h", "include/x.h"]
        );
    }

    #[test]
    fn a_directory_specifier_names_only_that_directorys_index() {
        for (spec, importer, dir) in [
            (".", "src/a.ts", "src/"),
            ("./", "src/a.js", "src/"),
            ("./.", "src/a.ts", "src/"),
            ("..", "src/b/a.ts", "src/"),
            ("../", "src/b/a.ts", "src/"),
            ("../..", "src/b/c/a.js", "src/"),
            ("../../", "src/b/c/a.ts", "src/"),
            ("./b/", "src/a.ts", "src/b/"),
            ("./b/..", "src/a.ts", "src/"),
            (".", "a.ts", ""),
            ("./", "a.js", ""),
            ("..", "src/a.ts", ""),
            ("../", "src/a.js", ""),
        ] {
            let candidates = path_import_candidates(spec, importer);
            assert_eq!(candidates.len(), 9, "{spec} from {importer}");
            for candidate in &candidates {
                assert!(
                    candidate.starts_with(&format!("{dir}index.")),
                    "{spec} from {importer}: {candidate}"
                );
            }
            assert!(import_ref_may_target_file(spec, importer), "{spec}");
            assert!(!is_package_import(ReferenceKind::Import, importer, spec));
        }
        // Without the trailing slash, a file beside the directory comes first.
        assert_eq!(path_import_candidates("./b", "src/a.ts")[1], "src/b.ts");
        for escaping in ["..", "../"] {
            assert!(path_import_candidates(escaping, "a.ts").is_empty());
        }
        for package in ["...", ".a", "..a"] {
            assert!(path_import_candidates(package, "src/a.ts").is_empty());
        }
    }

    #[test]
    fn a_mapped_path_joins_back_to_itself() {
        for to in ["src", "src/a", "src/a/b", "lib", "a", ""] {
            for from in ["", "src", "src/a", "src/a/b", "lib/x"] {
                let importer = if from.is_empty() {
                    "f.ts".to_string()
                } else {
                    format!("{from}/f.ts")
                };
                let spec = relative_specifier(from, to);
                assert!(is_relative_specifier(&spec), "{spec}");
                assert_eq!(js_relative_join(&spec, &importer).as_deref(), Some(to));
            }
        }
    }

    #[test]
    fn only_emitted_javascript_extensions_are_swapped() {
        // A C include names exactly one path: no `.h` -> `.hpp` swap.
        assert_eq!(
            path_import_candidates("../inc/foo.h", "src/a.c"),
            vec!["inc/foo.h".to_string()]
        );
        assert!(!import_ref_targets_file(
            "../inc/foo.h",
            "src/a.c",
            "inc/foo.hpp"
        ));
        // Non-module extensions never swap to a code sibling.
        assert!(!import_ref_targets_file(
            "./logo.svg",
            "src/a.tsx",
            "src/logo.tsx"
        ));
        assert!(!import_ref_targets_file("./x.json", "src/a.js", "src/x.js"));
        assert_eq!(
            path_import_candidates("./x.json", "src/a.js"),
            vec!["src/x.json".to_string()]
        );
        // A non-module extension is appended to, as TypeScript does.
        assert!(import_ref_targets_file(
            "./vite.config",
            "a.ts",
            "vite.config.ts"
        ));
        // An extensionless JavaScript specifier gains only JS/TS extensions.
        assert!(!import_ref_targets_file("./x", "src/a.js", "src/x.py"));
        assert!(!import_ref_targets_file("./x", "src/a.js", "src/x.h"));
        assert!(import_ref_targets_file("./x", "src/a.js", "src/x.mjs"));
        // Each emitted extension maps only to its own source flavor.
        assert!(import_ref_targets_file("./c.jsx", "a.ts", "c.tsx"));
        assert!(!import_ref_targets_file("./c.jsx", "a.ts", "c.ts"));
        assert!(!import_ref_targets_file("./c.mjs", "a.ts", "c.ts"));
    }

    #[test]
    fn bare_javascript_specifiers_and_non_js_c_importers_name_no_file() {
        assert!(!import_ref_targets_file(
            "lib/b.js",
            "src/a.js",
            "src/lib/b.js"
        ));
        assert!(!import_ref_targets_file("lib/b.js", "src/a.js", "lib/b.js"));
        assert!(path_import_candidates("lib/b.js", "src/a.js").is_empty());
        // Rust module declarations and Python/Go importers are resolved elsewhere.
        assert!(path_import_candidates("./foo", "src/lib.rs").is_empty());
        assert!(path_import_candidates("./util", "cmd/main.go").is_empty());
        assert!(path_import_candidates("x.h", "a.py").is_empty());
    }

    #[test]
    fn glob_imports_resolve_only_the_named_module() {
        for (import, caller, target, unrelated) in [
            ("crate::api::*", "src/client.rs", "src/api.rs", "src/lib.rs"),
            (
                "super::*",
                "src/api/client.rs",
                "src/api.rs",
                "src/other/api.rs",
            ),
            (
                "super::super::*",
                "src/api/nested/client.rs",
                "src/api.rs",
                "other/src/lib.rs",
            ),
            ("self::*", "src/api/mod.rs", "src/api/mod.rs", "src/lib.rs"),
            (
                "crate::foo::*",
                "src/bin/tool.rs",
                "src/bin/foo.rs",
                "src/foo.rs",
            ),
            (
                "self::*",
                "src/bin/tool.rs",
                "src/bin/tool.rs",
                "src/bin/tool/mod.rs",
            ),
            ("crate::*", "tests/t.rs", "tests/t.rs", "src/lib.rs"),
            (
                "self::support::*",
                "tests/t.rs",
                "tests/support.rs",
                "tests/t/support.rs",
            ),
            (
                "crate::*",
                "crates/app/src/client.rs",
                "crates/app/src/lib.rs",
                "src/lib.rs",
            ),
            ("pkg.api.*", "client.py", "pkg/api.py", "other/pkg/api.py"),
            (".api.*", "pkg/client.py", "pkg/api.py", "api.py"),
            (
                "..*",
                "pkg/nested/client.py",
                "pkg/__init__.py",
                "pkg/nested/__init__.py",
            ),
            (".*", "pkg/client.py", "pkg/__init__.py", "__init__.py"),
        ] {
            assert!(
                import_ref_targets_file(import, caller, target),
                "{import} from {caller} -> {target}"
            );
            assert!(
                !import_ref_targets_file(import, caller, unrelated),
                "{import} from {caller} -> {unrelated}"
            );
        }
    }

    #[test]
    fn bare_javascript_specifiers_name_no_file_for_symbol_resolution() {
        assert!(!import_path_targets_file(
            "lib/b.js",
            "src/a.js",
            "src/lib/b.js"
        ));
        assert!(!import_path_targets_file("lib/b", "src/a.ts", "lib/b.ts"));
        assert!(import_path_targets_file("util.h", "src/a.c", "src/util.h"));
        assert!(import_path_targets_file(
            "net/utils.h",
            "src/a.cpp",
            "include/net/utils.h"
        ));
    }

    #[test]
    fn relative_specifier_resolves_against_the_caller_directory() {
        assert!(import_path_targets_file(
            "./headers.js",
            "lib/core/client.js",
            "lib/core/headers.js"
        ));
        assert!(import_path_targets_file(
            "../helpers/util.js",
            "lib/core/client.js",
            "lib/helpers/util.js"
        ));
        assert!(!import_path_targets_file(
            "./headers.js",
            "lib/core/client.js",
            "lib/other/headers.js"
        ));
    }

    #[test]
    fn specifier_extension_may_differ_from_the_file_on_disk() {
        assert!(import_path_targets_file(
            "./foo.js",
            "src/client.ts",
            "src/foo.ts"
        ));
        assert!(import_path_targets_file(
            "./foo",
            "src/client.ts",
            "src/foo.tsx"
        ));
        assert!(import_path_targets_file(
            "./utils",
            "src/client.js",
            "src/utils/index.js"
        ));
    }

    #[test]
    fn mts_cts_extensions_resolve_like_their_emit_targets() {
        assert!(import_path_targets_file(
            "./foo",
            "src/client.ts",
            "src/foo.mts"
        ));
        assert!(import_path_targets_file(
            "./foo",
            "src/client.ts",
            "src/foo.cts"
        ));
        assert!(import_path_targets_file(
            "./foo.mjs",
            "src/client.ts",
            "src/foo.mts"
        ));
        assert!(import_path_targets_file(
            "./foo.cjs",
            "src/client.ts",
            "src/foo.cts"
        ));
        assert!(import_path_targets_file(
            "./utils",
            "src/client.ts",
            "src/utils/index.mts"
        ));
    }

    #[test]
    fn go_import_path_does_not_match_an_unrelated_file() {
        assert!(!import_path_targets_file(
            "github.com/x/y",
            "cmd/app/main.go",
            "github.py"
        ));
        assert!(!import_path_targets_file(
            "github.com/x/y",
            "cmd/app/main.go",
            "github.h"
        ));
    }

    #[test]
    fn escaping_above_the_root_resolves_to_nothing() {
        assert!(!import_path_targets_file(
            "../../x.js",
            "a/client.js",
            "x.js"
        ));
        assert!(import_path_targets_file(
            "../../x.js",
            "a/b/client.js",
            "x.js"
        ));
    }

    #[test]
    fn declaration_files_resolve_through_both_branches() {
        assert!(import_path_targets_file(
            "./foo",
            "src/client.ts",
            "src/foo.d.ts"
        ));
        assert!(import_path_targets_file(
            "./foo.js",
            "src/client.ts",
            "src/foo.d.ts"
        ));
    }

    #[test]
    fn specifier_with_an_extension_is_not_also_appended_to() {
        assert!(!import_path_targets_file(
            "./foo.js",
            "src/client.ts",
            "src/foo.js.ts"
        ));
    }

    #[test]
    fn rust_use_paths_resolve_to_module_files() {
        assert!(import_ref_targets_file(
            "crate::util::helper",
            "src/lib.rs",
            "src/util.rs"
        ));
        assert!(import_ref_targets_file(
            "crate::util::helper",
            "lib.rs",
            "util/mod.rs"
        ));
        assert!(import_ref_targets_file(
            "crate::util",
            "src/lib.rs",
            "src/util.rs"
        ));
        assert!(import_ref_targets_file(
            "crate::util::helper",
            "crates/app/src/lib.rs",
            "crates/app/src/util.rs"
        ));
        assert!(!import_ref_targets_file(
            "crate::util::helper",
            "crates/app/src/lib.rs",
            "crates/other/src/util.rs"
        ));
        assert!(!import_ref_targets_file(
            "crate::util::helper",
            "crates/app/src/lib.rs",
            "src/util.rs"
        ));
        assert!(!import_ref_targets_file(
            "std::io::Read",
            "src/lib.rs",
            "src/io.rs"
        ));
    }

    /// Differential: wherever `import_ref_file_candidates` answers, its
    /// candidates accept exactly the targets `import_ref_targets_file_with_indexed`
    /// accepts. Returns how many (importer, ref) pairs it answered.
    pub(crate) fn assert_file_candidates_match(
        modules: &crate::rust_modules::RustModules,
        importers: &[&str],
        refs: &[&str],
        targets: &[&str],
    ) -> usize {
        let indexed: HashSet<String> = targets.iter().map(|t| t.to_string()).collect();
        let mut answered = 0;
        for importer in importers {
            for import in refs {
                let Some(candidates) =
                    import_ref_file_candidates(import, importer, modules, &indexed)
                else {
                    continue;
                };
                answered += 1;
                for target in targets {
                    assert_eq!(
                        candidates.iter().any(|c| c == target),
                        import_ref_targets_file_with_indexed(
                            import, importer, target, modules, &indexed
                        ),
                        "{import} from {importer} against {target}: candidates {candidates:?}"
                    );
                }
            }
        }
        answered
    }

    pub(crate) const CANDIDATE_TARGETS: &[&str] = &[
        "src/util.rs",
        "src/util/mod.rs",
        "src/util/*.rs",
        "src/*.rs",
        "src/a/util.rs",
        "src/a/util/mod.rs",
        "src/lib.rs",
        "src/main.rs",
        "src/a.rs",
        "src/api.rs",
        "src/nested.rs",
        "src/nested/mod.rs",
        "src/nested/child.rs",
        "src/nested/child/util.rs",
        "src/other.rs",
        "lib/b.rs",
        "util.rs",
        "util/mod.rs",
        "crates/app/src/util.rs",
        "tests/util.rs",
        "src/util.h",
        "util.h",
        "include/util.h",
        "src/include/util.h",
        "src/a/util.h",
        "src/a/b.h",
        "src/util.ts",
        "lib/b.js",
    ];

    #[test]
    fn row_candidates_match_the_per_target_matcher() {
        let importers = [
            "src/a.rs",
            "src/lib.rs",
            "src/nested/child.rs",
            "src/bin/tool/main.rs",
            "tests/it.rs",
            "crates/app/src/lib.rs",
            "src/a.c",
            "src/a/b.c",
            "src/a.h",
            "src/a.ts",
            "app/A.php",
        ];
        let refs = [
            "./util",
            "./util/inner",
            "../lib/b.rs",
            "../util.h",
            "crate::util",
            "crate::util::helper",
            "crate::util::*",
            "crate",
            "self::util",
            "super::util",
            "super::*",
            "util::helper",
            "util::*",
            "std::io::Read",
            "util.h",
            "a/b.h",
            "<util.h>",
            "lodash",
            "User",
        ];
        let modules = crate::rust_modules::RustModules::default();
        let answered = assert_file_candidates_match(&modules, &importers, &refs, CANDIDATE_TARGETS);
        // Every Rust and C/C++ pair answers except Rust importers' two `../` refs.
        assert_eq!(answered, 9 * refs.len() - 2 * 6);
    }

    #[test]
    fn rows_skipped_by_the_file_shape_filter_name_no_file() {
        let importers = [
            "app/Http/A.php",
            "src/a.rs",
            "src/a.ts",
            "src/a.js",
            "src/a.c",
            "src/a.h",
            "cmd/a.go",
            "src/A.java",
        ];
        let refs = [
            "App\\Models\\User",
            "./util",
            "../lib/b.js",
            "crate::util::helper",
            "util::*",
            "util.h",
            "lib/b.js",
            "lodash",
            "User",
        ];
        let targets = [
            "app/Models/User.php",
            "src/util.rs",
            "src/util/mod.rs",
            "src/util.ts",
            "src/util.js",
            "lib/b.js",
            "src/lib/b.js",
            "util.h",
            "src/util.h",
            "include/util.h",
            "src/User.java",
        ];
        let indexed: HashSet<String> = targets.iter().map(|t| t.to_string()).collect();
        let modules = crate::rust_modules::RustModules::default();
        let mut matched_with_shape = 0;
        for importer in importers {
            for import in refs {
                let may = import_ref_may_target_file(import, importer);
                for target in targets {
                    let hit = import_ref_targets_file_with_indexed(
                        import, importer, target, &modules, &indexed,
                    );
                    assert!(
                        may || !hit,
                        "{import} from {importer} names {target} but was skipped"
                    );
                    matched_with_shape += usize::from(hit);
                }
            }
        }
        assert!(matched_with_shape > 0, "the matrix exercises no match");
        assert!(!import_ref_may_target_file(
            "App\\Models\\User",
            "app/Http/A.php"
        ));
    }

    #[test]
    fn bare_includes_resolve_against_the_includer_directory() {
        assert!(import_ref_targets_file(
            "util.h",
            "src/main.c",
            "src/util.h"
        ));
        assert!(import_ref_targets_file("util.h", "main.c", "util.h"));
        assert!(!import_ref_targets_file(
            "util.h",
            "src/main.c",
            "other/util.h"
        ));
        assert!(import_ref_targets_file("util", "main.py", "util.py"));
        assert!(!import_ref_targets_file("util", "main.c", "util.c"));
    }

    #[test]
    fn directory_includes_resolve_exactly_never_by_suffix() {
        assert!(import_ref_targets_file(
            "sub/foo.h",
            "app/main.c",
            "app/sub/foo.h"
        ));
        assert!(import_ref_targets_file(
            "sub/foo.h",
            "app/main.c",
            "sub/foo.h"
        ));
        assert!(!import_ref_targets_file(
            "sub/foo.h",
            "app/main.c",
            "vendor/sub/foo.h"
        ));
    }

    #[test]
    fn path_specifiers_route_through_the_relative_matcher() {
        assert!(import_ref_targets_file(
            "./util.js",
            "lib/main.js",
            "lib/util.js"
        ));
        assert!(!import_ref_targets_file(
            "./util.js",
            "lib/main.js",
            "other/util.js"
        ));
    }

    #[test]
    fn a_dot_in_a_directory_component_is_not_an_extension() {
        assert!(!import_path_targets_file(
            "./dir.v1/foo",
            "src/client.ts",
            "src/dir.ts"
        ));
        assert!(import_path_targets_file(
            "./dir.v1/foo",
            "src/client.ts",
            "src/dir.v1/foo.ts"
        ));
        // A directory named like a complete module extension is still a
        // directory: `lib.js/a` gains extensions, `lib.ts/a.js` keeps its own.
        for (spec, file, targets) in [
            ("./lib.js/a", "src/lib.js/a.ts", true),
            ("./lib.js/a", "src/lib.js/a/index.ts", true),
            ("./lib.js/a", "src/lib.ts", false),
            ("./lib.ts/a.js", "src/lib.ts/a.ts", true),
            ("./lib.ts/a.js", "src/lib.ts/a.js.ts", false),
        ] {
            assert_eq!(
                import_path_targets_file(spec, "src/client.ts", file),
                targets,
                "{spec} -> {file}"
            );
            assert_eq!(
                relative_file_candidates(
                    &format!("src/{}", &spec[2..]),
                    ImporterDialect::TypeScript
                )
                .contains(&file.to_string()),
                targets,
                "candidates of {spec} -> {file}"
            );
        }
    }

    #[test]
    fn package_specifiers_do_not_claim_same_named_project_files() {
        assert!(!import_path_targets_file(
            "pkg/sub",
            "src/client.ts",
            "pkg/sub.ts"
        ));
        assert!(!import_path_targets_file(
            "github.com/x/y",
            "cmd/app/main.go",
            "github.com/x/y.ts"
        ));
    }

    #[test]
    fn non_relative_include_matches_on_a_separator_boundary() {
        assert!(import_path_targets_file(
            "net/utils.h",
            "src/main.c",
            "include/net/utils.h"
        ));
        assert!(!import_path_targets_file(
            "net/utils.h",
            "src/main.c",
            "include/net_utils.h"
        ));
        assert!(import_path_targets_file("utils.h", "src/main.c", "utils.h"));
        assert!(!import_path_targets_file(
            "utils.h",
            "src/main.c",
            "src/net_utils.h"
        ));
    }

    #[test]
    fn rust_mod_specifiers_name_the_module_file_under_the_declaring_module() {
        for (spec, caller, target, expected) in [
            ("./client", "src/api.rs", "src/api/client.rs", true),
            ("./client", "src/api.rs", "src/api/client/mod.rs", true),
            ("./client", "src/api.rs", "src/client.rs", false),
            ("./client", "src/api.rs", "src/api/client.rsx", false),
            ("./util", "src/lib.rs", "src/util.rs", true),
            ("./util", "src/lib.rs", "src/util/mod.rs", true),
            ("./util", "src/lib.rs", "src/lib/util.rs", false),
            ("./../../util", "src/lib.rs", "util.rs", false),
            ("util/x.rs", "src/lib.rs", "src/util/x.rs", true),
        ] {
            assert_eq!(
                import_path_targets_file(spec, caller, target),
                expected,
                "{spec} from {caller} -> {target}"
            );
        }
    }

    #[test]
    fn one_prepared_path_specifier_matches_each_candidate_file_on_its_own() {
        let importer = Importer::new("src/client.ts");
        let import_ref = ImportRef::new("../lib/util", importer);
        let sym = |file: &str| Symbol {
            name: "helper".to_string(),
            qualified_name: "helper".to_string(),
            kind: SymbolKind::Function,
            file_path: file.to_string(),
            line_start: 1,
            line_end: 1,
            col_start: 0,
            col_end: 0,
            rationale: vec![],
            visibility: None,
            is_test: false,
            signature: None,
            overloaded: false,
            same_line_overload: false,
        };
        for (file, expected) in [
            ("src/lib/util.ts", false),
            ("lib/util.ts", true),
            ("lib/other.ts", false),
            ("lib/util/index.tsx", true),
            ("src/lib/util.ts", false),
        ] {
            assert_eq!(
                import_ref_targets_symbol(&import_ref, importer, "helper", &sym(file)),
                expected,
                "../lib/util from src/client.ts -> {file}"
            );
        }
        for (spec, target) in [(".", "src/index.ts"), ("..", "index.ts")] {
            let import_ref = ImportRef::new(spec, importer);
            for file in ["src/index.ts", "index.ts", "src.ts", "src/client.ts"] {
                assert_eq!(
                    import_ref_targets_symbol(&import_ref, importer, "helper", &sym(file)),
                    file == target,
                    "{spec} from src/client.ts -> {file}"
                );
            }
        }
    }
}

#[cfg(test)]
mod line_number_tests {
    use super::*;

    #[test]
    fn numbers_body_after_augmentation_header() {
        let content = "# app/Svc.php\n# App\\Svc (class)\n<?php\nclass Svc {}";
        let out = number_chunk_lines(content, "app/Svc.php", 10, true);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "# app/Svc.php");
        assert_eq!(lines[1], "# App\\Svc (class)");
        assert_eq!(lines[2], "  10 | <?php");
        assert_eq!(lines[3], "  11 | class Svc {}");
    }

    #[test]
    fn numbers_from_line_one_when_no_header() {
        let content = "fn main() {\n    let x = 1;\n}";
        let out = number_chunk_lines(content, "src/main.rs", 42, true);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "  42 | fn main() {");
        assert_eq!(lines[1], "  43 |     let x = 1;");
        assert_eq!(lines[2], "  44 | }");
    }

    #[test]
    fn source_comment_resembling_header_is_not_stripped() {
        let content = "# app/x.py\n# cleanup (later)\nx = 1";
        let out = number_chunk_lines(content, "app/x.py", 5, true);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "# app/x.py");
        assert_eq!(lines[1], "   5 | # cleanup (later)");
        assert_eq!(lines[2], "   6 | x = 1");
    }

    #[test]
    fn header_anchor_must_match_this_files_path() {
        let content = "# not a path\ncode";
        let out = number_chunk_lines(content, "app/x.py", 1, true);
        assert_eq!(out.lines().next().unwrap(), "   1 | # not a path");
    }

    #[test]
    fn preserves_trailing_newline_shape() {
        assert!(number_chunk_lines("a\nb\n", "f.rs", 1, true).ends_with("b\n"));
        assert!(!number_chunk_lines("a\nb", "f.rs", 1, true).ends_with('\n'));
        assert_eq!(number_chunk_lines("", "f.rs", 1, true), "");
    }

    #[test]
    fn raw_source_path_and_symbol_comments_keep_their_line_numbers() {
        let content = "# app/x.py\n# changed (function)\ndef changed(): pass\n";
        assert_eq!(
            number_chunk_lines(content, "app/x.py", 1, false),
            "   1 | # app/x.py\n   2 | # changed (function)\n   3 | def changed(): pass\n"
        );
    }

    #[test]
    fn is_symbol_header_line_matches_known_kinds_only() {
        assert!(is_symbol_header_line("# App\\Svc (class)"));
        assert!(is_symbol_header_line("# foo (function)"));
        assert!(!is_symbol_header_line("# cleanup (later)"));
        assert!(!is_symbol_header_line("not a comment"));
        assert!(!is_symbol_header_line("# no parens here"));
    }
}

#[cfg(test)]
mod overlay_source_tests {
    use super::*;
    use codesage_protocol::python::PythonBindings;
    use codesage_protocol::{FileInfo, Language, SymbolKind};
    use codesage_storage::db::StructuralOverlayFile;

    fn overlay(source: &str, definition_line: u32) -> (tempfile::TempDir, Database) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("index.db");
        let file = FileInfo {
            path: "app/x.py".into(),
            language: Language::Python,
            content_hash: "indexed".into(),
            is_test: false,
        };
        let writer = Database::open(&path).unwrap();
        writer.upsert_file(&file).unwrap();
        drop(writer);
        let reader = Database::open_read_only(&path).unwrap();
        let definition = Symbol {
            name: "changed".into(),
            qualified_name: "changed".into(),
            kind: SymbolKind::Function,
            file_path: file.path.clone(),
            line_start: definition_line,
            line_end: source.lines().count() as u32,
            col_start: 0,
            col_end: 0,
            rationale: Vec::new(),
            visibility: None,
            is_test: false,
            signature: None,
            overloaded: false,
            same_line_overload: false,
        };
        reader
            .install_structural_overlay(
                std::slice::from_ref(&file.path),
                &[StructuralOverlayFile {
                    file: &file,
                    symbols: &[definition],
                    references: &[],
                    python_bindings: &PythonBindings::default(),
                    php_names: &[],
                    fingerprints: &[],
                    trust_boundaries: &[],
                    interpretation: "current",
                    source,
                }],
            )
            .unwrap();
        (directory, reader)
    }

    #[test]
    fn late_overlay_symbol_and_body_line_export_fit_ordinary_budget() {
        let source = format!(
            "{}def changed():\n    return 42\n",
            "# preceding commentary\n".repeat(1500)
        );
        let (_directory, db) = overlay(&source, 1501);
        for target in ["changed", "app/x.py:1502", "chunk:app/x.py:1501-1502"] {
            let request = ExportRequest::from_target(target.into(), false, 5, false, false);
            let bundle = export_context_for_target(&db, &request).unwrap().unwrap();
            assert!(bundle.found, "{target}");
            assert_eq!(bundle.primary.len(), 1, "{target}");
            assert!(bundle.primary[0].start_line <= 1501);
            assert_eq!(bundle.primary[0].end_line, 1502);
            assert!(
                bundle.primary[0]
                    .content
                    .ends_with("1501 | def changed():\n1502 |     return 42\n")
            );
            assert!(serde_json::to_vec(&bundle).unwrap().len() < 16_000);
        }
    }

    #[test]
    fn raw_overlay_path_comment_is_numbered_as_source() {
        let (_directory, db) = overlay("# app/x.py\ndef changed(): pass\n", 2);
        let request = ExportRequest::from_target("file:app/x.py".into(), false, 5, false, false);
        let bundle = export_context_for_target(&db, &request).unwrap().unwrap();
        let contents = bundle
            .primary
            .iter()
            .map(|chunk| chunk.content.as_str())
            .collect::<String>();
        assert_eq!(contents, "   1 | # app/x.py\n   2 | def changed(): pass\n");
    }

    #[test]
    fn overlay_definition_at_chunk_boundary_retains_its_body() {
        let prefixes = ["#\n".repeat(63), format!("#{}\n", "x".repeat(2000))];
        for prefix in prefixes {
            let line = prefix.lines().count() as u32 + 1;
            let source = format!("{prefix}def changed():\n    return '{}'\n", "y".repeat(80));
            let (_directory, db) = overlay(&source, line);
            for target in ["changed".into(), format!("app/x.py:{}", line + 1)] {
                let request = ExportRequest::from_target(target, false, 5, false, false);
                let bundle = export_context_for_target(&db, &request).unwrap().unwrap();
                assert_eq!(bundle.primary.len(), 1);
                let chunk = &bundle.primary[0];
                assert_eq!(chunk.start_line, line);
                assert_eq!(chunk.end_line, line + 1);
                assert!(chunk.content.contains("def changed():"));
                assert!(
                    chunk
                        .content
                        .contains(&format!("return '{}'", "y".repeat(80)))
                );
            }
        }
    }
}

#[cfg(test)]
mod context_export_tests {
    use super::*;
    use codesage_protocol::{FileInfo, Language, Reference, ReferenceKind, SymbolKind};

    fn symbol(name: &str, qualified_name: &str, file_path: &str) -> Symbol {
        Symbol {
            name: name.to_string(),
            qualified_name: qualified_name.to_string(),
            kind: SymbolKind::Method,
            file_path: file_path.to_string(),
            line_start: 1,
            line_end: 1,
            col_start: 0,
            col_end: 0,
            rationale: vec![],
            visibility: None,
            is_test: false,
            signature: None,
            overloaded: false,
            same_line_overload: false,
        }
    }

    fn reference(to_name: &str, file_path: &str) -> Reference {
        Reference {
            macro_mask: 0,
            from_file: file_path.to_string(),
            from_symbol: None,
            to_name: to_name.to_string(),
            kind: ReferenceKind::Call,
            line: 5,
            col: 12,
            lazy: false,
            type_checking: false,
            to: None,
            from_line: None,
            is_test: false,
        }
    }

    #[test]
    fn import_refs_for_file_covers_list_file_dependencies_imports() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db
            .upsert_file(&FileInfo {
                path: "app/a.php".to_string(),
                language: Language::Php,
                content_hash: "a".to_string(),
                is_test: false,
            })
            .unwrap();
        let mk = |to: &str, kind| Reference {
            macro_mask: 0,
            from_file: "app/a.php".to_string(),
            from_symbol: None,
            to_name: to.to_string(),
            kind,
            line: 1,
            col: 0,
            lazy: false,
            type_checking: false,
            to: None,
            from_line: None,
            is_test: false,
        };
        db.insert_references(
            file_id,
            &[
                mk("App\\Imported", ReferenceKind::Import),
                mk("inc.php", ReferenceKind::Include),
                mk("App\\SomeTrait", ReferenceKind::TraitUse),
                mk("helper", ReferenceKind::Call),
                // Change the line to test name deduplication without violating row identity.
                Reference {
                    line: 2,
                    ..mk("App\\Imported", ReferenceKind::Import)
                },
            ],
        )
        .unwrap();

        let refs = import_refs_for_file(&db, "app/a.php").unwrap();
        assert_eq!(
            refs,
            vec![
                "App\\Imported".to_string(),
                "App\\SomeTrait".to_string(),
                "inc.php".to_string(),
            ],
            "import/include/trait_use names, sorted and deduped; calls excluded"
        );

        // The cheaper lookup must retain every import from list_file_dependencies.
        let deps = db.list_file_dependencies("app/a.php").unwrap();
        assert!(!deps.imports.is_empty(), "fixture must produce imports");
        for imp in &deps.imports {
            assert!(
                refs.contains(imp),
                "list_file_dependencies import {imp} missing from import_refs_for_file: {refs:?}"
            );
        }
    }

    #[test]
    fn import_refs_for_file_empty_for_unindexed_file() {
        let db = Database::open_in_memory().unwrap();
        let refs = import_refs_for_file(&db, "no/such/file.rs").unwrap();
        assert!(
            refs.is_empty(),
            "unindexed file must yield no imports: {refs:?}"
        );
    }

    #[test]
    fn qualified_symbol_without_exact_refs_does_not_fallback_to_bare_tail() {
        let db = Database::open_in_memory().unwrap();
        let repo_file = db
            .upsert_file(&FileInfo {
                path: "app/repo_controller.py".to_string(),
                language: Language::Python,
                content_hash: "repo".to_string(),
                is_test: false,
            })
            .unwrap();
        let cache_file = db
            .upsert_file(&FileInfo {
                path: "app/cache_controller.py".to_string(),
                language: Language::Python,
                content_hash: "cache".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_references(repo_file, &[reference("find", "app/repo_controller.py")])
            .unwrap();
        db.insert_references(cache_file, &[reference("find", "app/cache_controller.py")])
            .unwrap();

        let refs = crate::impact::references_for_symbol(
            &db,
            &symbol("find", "Repository.find", "app/models.py"),
        )
        .unwrap();

        assert!(
            refs.is_empty(),
            "qualified method without exact refs must not fall back to all bare `find` references: {refs:?}"
        );
    }

    fn visible(name: &str, file: &str, visibility: Option<Visibility>) -> Symbol {
        Symbol {
            kind: SymbolKind::Function,
            visibility,
            ..symbol(name, name, file)
        }
    }

    #[test]
    fn visibility_gate_by_level() {
        let unknown = visible("f", "src/a.rs", None);
        assert!(visibility_admits(&unknown, "tests/t.rs"));
        let public = visible("f", "src/a.rs", Some(Visibility::Public));
        assert!(visibility_admits(&public, "tests/t.rs"));

        let file = visible("f", "util.c", Some(Visibility::File));
        assert!(visibility_admits(&file, "util.c"));
        assert!(!visibility_admits(&file, "main.c"));

        let module = visible("f", "src/store.rs", Some(Visibility::Module));
        assert!(visibility_admits(&module, "src/store.rs"));
        assert!(visibility_admits(&module, "src/store/cache.rs"));
        assert!(visibility_admits(&module, "src/store/deep/leaf.rs"));
        assert!(!visibility_admits(&module, "src/api.rs"));
        assert!(!visibility_admits(&module, "src/storefront.rs"));
        let root_module = visible("f", "src/lib.rs", Some(Visibility::Module));
        assert!(visibility_admits(&root_module, "src/any/depth.rs"));
        assert!(!visibility_admits(&root_module, "tests/t.rs"));
        let mod_rs = visible("f", "crates/x/src/net/mod.rs", Some(Visibility::Module));
        assert!(visibility_admits(&mod_rs, "crates/x/src/net/tcp.rs"));
        assert!(!visibility_admits(&mod_rs, "crates/x/src/lib.rs"));

        let crate_level = visible("f", "crates/a/src/x.rs", Some(Visibility::Crate));
        assert!(visibility_admits(&crate_level, "crates/a/src/y/z.rs"));
        assert!(!visibility_admits(&crate_level, "crates/b/src/y.rs"));
        assert!(!visibility_admits(&crate_level, "crates/a/tests/t.rs"));
        let top_crate = visible("f", "src/x.rs", Some(Visibility::Crate));
        assert!(visibility_admits(&top_crate, "src/y.rs"));
        assert!(!visibility_admits(&top_crate, "build.rs"));
        assert!(!visibility_admits(&top_crate, "tests/t.rs"));
        assert!(!visibility_admits(&top_crate, "src/bin/tool.rs"));
        assert!(!visibility_admits(&crate_level, "crates/a/src/bin/tool.rs"));
        let binary = visible("f", "src/bin/tool/helper.rs", Some(Visibility::Crate));
        assert!(visibility_admits(&binary, "src/bin/tool/main.rs"));
        assert!(!visibility_admits(&binary, "src/lib.rs"));
        assert!(!visibility_admits(&binary, "src/bin/other/main.rs"));
        let test_root = visible("f", "tests/t.rs", Some(Visibility::Module));
        assert!(visibility_admits(&test_root, "tests/support.rs"));
        assert!(!visibility_admits(&test_root, "src/lib.rs"));
        // No `src/` root on the definition side is undecidable, and
        // undecidable admits; so is a rootless caller outside the package.
        let flat = visible("f", "helper.rs", Some(Visibility::Crate));
        assert!(visibility_admits(&flat, "main.rs"));
        assert!(visibility_admits(&flat, "sub/other.rs"));
        let flat_def = visible("f", "lib/helper.rs", Some(Visibility::Crate));
        assert!(visibility_admits(&flat_def, "src/main.rs"));
        // Rootless callers outside the package get the same answer under a
        // nested and a root-level package layout.
        for caller in ["tools/gen.rs", "lib/foo.rs", "xtask/main.rs"] {
            assert!(visibility_admits(&crate_level, caller), "{caller}");
            assert!(visibility_admits(&top_crate, caller), "{caller}");
        }
        for caller in ["tests/t.rs", "benches/b.rs", "examples/e.rs", "build.rs"] {
            assert!(!visibility_admits(&top_crate, caller), "{caller}");
        }
        assert!(!visibility_admits(&crate_level, "crates/a/benches/b.rs"));
        assert!(!visibility_admits(&crate_level, "crates/a/build.rs"));
    }

    #[test]
    fn flat_layout_crate_item_resolves() {
        let db = Database::open_in_memory().unwrap();
        let helper = db
            .upsert_file(&FileInfo {
                path: "helper.rs".to_string(),
                language: Language::Rust,
                content_hash: "h".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            helper,
            &[visible("shared", "helper.rs", Some(Visibility::Crate))],
        )
        .unwrap();
        assert_eq!(
            resolve_callee_definitions(&db, "main.rs", "shared")
                .unwrap()
                .len(),
            1
        );
    }

    /// The gate may thin a homonym set to one survivor; that survivor still
    /// owes the import evidence the full set owed, so no edge is invented.
    #[test]
    fn gate_survivor_of_homonym_set_still_needs_import_evidence() {
        let db = Database::open_in_memory().unwrap();
        let add = |path: &str, visibility| {
            let id = db
                .upsert_file(&FileInfo {
                    path: path.to_string(),
                    language: Language::Rust,
                    content_hash: path.to_string(),
                    is_test: false,
                })
                .unwrap();
            db.insert_symbols(id, &[visible("parse", path, visibility)])
                .unwrap();
        };
        add("b.rs", Some(Visibility::Module));
        add("c.rs", Some(Visibility::Public));

        let no_imports = &mut || Ok(Arc::default());
        let one_survivor =
            resolve_callee_definitions_with_imports(&db, "a.rs", "parse", no_imports).unwrap();
        assert!(one_survivor.is_empty(), "{one_survivor:?}");

        let mut imported = || Ok(Arc::new(vec!["c::parse".to_string()].into()));
        let evidenced =
            resolve_callee_definitions_with_imports(&db, "a.rs", "parse", &mut imported).unwrap();
        assert_eq!(evidenced.len(), 1);
        assert_eq!(evidenced[0].file_path, "c.rs");

        add("d.rs", Some(Visibility::Public));
        let two_survivors =
            resolve_callee_definitions_with_imports(&db, "a.rs", "parse", no_imports).unwrap();
        assert!(two_survivors.is_empty(), "{two_survivors:?}");
        let evidenced =
            resolve_callee_definitions_with_imports(&db, "a.rs", "parse", &mut imported).unwrap();
        assert_eq!(evidenced.len(), 1);
        assert_eq!(evidenced[0].file_path, "c.rs");
    }

    #[test]
    fn lone_file_visible_candidate_is_rejected_cross_file() {
        let db = Database::open_in_memory().unwrap();
        let util = db
            .upsert_file(&FileInfo {
                path: "util.c".to_string(),
                language: Language::C,
                content_hash: "u".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(util, &[visible("helper", "util.c", Some(Visibility::File))])
            .unwrap();
        assert!(
            resolve_callee_definitions(&db, "main.c", "helper")
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            resolve_callee_definitions(&db, "util.c", "helper")
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn same_file_definition_resolves_when_name_is_ambiguous() {
        let db = Database::open_in_memory().unwrap();
        let a = db
            .upsert_file(&FileInfo {
                path: "a.rs".to_string(),
                language: Language::Rust,
                content_hash: "a".to_string(),
                is_test: false,
            })
            .unwrap();
        let b = db
            .upsert_file(&FileInfo {
                path: "b.rs".to_string(),
                language: Language::Rust,
                content_hash: "b".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(a, &[symbol("helper", "helper", "a.rs")])
            .unwrap();
        db.insert_symbols(b, &[symbol("helper", "helper", "b.rs")])
            .unwrap();

        let resolved = resolve_callee_definitions(&db, "a.rs", "helper").unwrap();
        assert!(
            resolved.iter().any(|s| s.file_path == "a.rs"),
            "same-file ambiguous call must resolve to the local definition: {resolved:?}"
        );
        assert!(
            !resolved.iter().any(|s| s.file_path == "b.rs"),
            "the unimported homonym must not be resolved: {resolved:?}"
        );
    }

    #[test]
    fn summary_definition_lookup_uses_qualified_name_and_file() {
        let db = Database::open_in_memory().unwrap();
        let cpp_file = db
            .upsert_file(&FileInfo {
                path: "fixtures/sample.cpp".to_string(),
                language: Language::Cpp,
                content_hash: "cpp".to_string(),
                is_test: false,
            })
            .unwrap();
        let rust_file = db
            .upsert_file(&FileInfo {
                path: "src/db.rs".to_string(),
                language: Language::Rust,
                content_hash: "rust".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            cpp_file,
            &[symbol(
                "open",
                "app::net::Connection::open",
                "fixtures/sample.cpp",
            )],
        )
        .unwrap();
        db.insert_symbols(rust_file, &[symbol("open", "Database::open", "src/db.rs")])
            .unwrap();

        let summary = SymbolSummary {
            name: "open".to_string(),
            qualified_name: "Database::open".to_string(),
            kind: codesage_protocol::SymbolKind::Method,
        };
        let found = find_definition_for_summary(&db, &summary, "src/db.rs")
            .unwrap()
            .expect("definition should match the summary");

        assert_eq!(found.qualified_name, "Database::open");
        assert_eq!(found.file_path, "src/db.rs");
    }

    #[test]
    fn feature_bundle_keeps_same_line_macro_and_function_definitions() {
        let db = Database::open_in_memory().unwrap();
        let file_id = db
            .upsert_file(&FileInfo {
                path: "src/main.rs".to_string(),
                language: Language::Rust,
                content_hash: "h_main".to_string(),
                is_test: false,
            })
            .unwrap();
        let macro_def = Symbol {
            name: "main".to_string(),
            qualified_name: "main".to_string(),
            kind: SymbolKind::Macro,
            file_path: "src/main.rs".to_string(),
            line_start: 1,
            line_end: 1,
            col_start: 0,
            col_end: 25,
            rationale: Vec::new(),
            visibility: None,
            signature: None,
            is_test: false,
            overloaded: false,
            same_line_overload: false,
        };
        let fn_def = Symbol {
            name: "main".to_string(),
            qualified_name: "main".to_string(),
            kind: SymbolKind::Function,
            file_path: "src/main.rs".to_string(),
            line_start: 1,
            line_end: 1,
            col_start: 26,
            col_end: 38,
            rationale: Vec::new(),
            visibility: Some(codesage_protocol::Visibility::Public),
            signature: None,
            is_test: false,
            overloaded: false,
            same_line_overload: false,
        };
        db.insert_symbols(file_id, &[macro_def, fn_def]).unwrap();
        let feature = codesage_protocol::FeatureRecord {
            feature_id: "feat_0123456789abcdef".to_string(),
            title: "main".to_string(),
            summary: String::new(),
            kind: codesage_protocol::FeatureKind::CliCommand,
            source: "test".to_string(),
            confidence: codesage_protocol::FeatureConfidence::High,
            entry_path: "src/main.rs".to_string(),
            entry_symbol: Some("main".to_string()),
            entrypoints: Vec::new(),
            entry_route: None,
            entry_command: None,
            test_command: None,
            language: Language::Rust,
            tags: Vec::new(),
            trust_boundaries: Vec::new(),
            files: vec![codesage_protocol::FeatureFileRef {
                path: "src/main.rs".to_string(),
                role: codesage_protocol::FeatureFileRole::Entry,
                reason: None,
            }],
        };
        db.upsert_feature(&feature).unwrap();

        let bundle = feature_bundle(&db, "feat_0123456789abcdef", false, false, 10).unwrap();
        assert!(bundle.found);
        assert_eq!(
            bundle.symbol_definitions.len(),
            2,
            "same-line macro and function must both be kept: {:?}",
            bundle.symbol_definitions
        );
        let kinds: Vec<SymbolKind> = bundle.symbol_definitions.iter().map(|s| s.kind).collect();
        assert!(kinds.contains(&SymbolKind::Macro));
        assert!(kinds.contains(&SymbolKind::Function));
        assert!(
            bundle
                .symbol_definitions
                .iter()
                .all(|s| s.try_handle().is_none()),
            "colliding @1 handles must be omitted: {:?}",
            bundle.symbol_definitions
        );

        // Same-line C++ overloads discovered through an owned chunk must also
        // both survive in `symbol_definitions` when `entry_symbol` is absent.
        let cpp_db = Database::open_in_memory().unwrap();
        let cpp_file = cpp_db
            .upsert_file(&FileInfo {
                path: "src/overloads.cpp".to_string(),
                language: Language::Cpp,
                content_hash: "h_cpp_ov".to_string(),
                is_test: false,
            })
            .unwrap();
        let ov1 = Symbol {
            name: "dup".to_string(),
            qualified_name: "dup".to_string(),
            kind: SymbolKind::Function,
            file_path: "src/overloads.cpp".to_string(),
            line_start: 1,
            line_end: 1,
            col_start: 0,
            col_end: 13,
            rationale: Vec::new(),
            visibility: None,
            signature: None,
            is_test: false,
            overloaded: false,
            same_line_overload: false,
        };
        let ov2 = Symbol {
            col_start: 14,
            col_end: 30,
            ..ov1.clone()
        };
        cpp_db.insert_symbols(cpp_file, &[ov1, ov2]).unwrap();
        let emb = vec![0.1f32; codesage_storage::db::DEFAULT_EMBEDDING_DIM];
        cpp_db
            .insert_chunks(
                "src/overloads.cpp",
                "cpp",
                &[("void dup() {} void dup(int) {}", 1, 1, emb.as_slice())],
            )
            .unwrap();
        let cpp_feature = codesage_protocol::FeatureRecord {
            feature_id: "feat_abcdef0123456789".to_string(),
            title: "overloads".to_string(),
            summary: String::new(),
            kind: codesage_protocol::FeatureKind::Library,
            source: "test".to_string(),
            confidence: codesage_protocol::FeatureConfidence::High,
            entry_path: "src/overloads.cpp".to_string(),
            entry_symbol: None,
            entrypoints: Vec::new(),
            entry_route: None,
            entry_command: None,
            test_command: None,
            language: Language::Cpp,
            tags: Vec::new(),
            trust_boundaries: Vec::new(),
            files: vec![codesage_protocol::FeatureFileRef {
                path: "src/overloads.cpp".to_string(),
                role: codesage_protocol::FeatureFileRole::Owned,
                reason: None,
            }],
        };
        cpp_db.upsert_feature(&cpp_feature).unwrap();

        let cpp_bundle =
            feature_bundle(&cpp_db, "feat_abcdef0123456789", false, false, 10).unwrap();
        assert!(cpp_bundle.found);
        assert_eq!(cpp_bundle.primary.len(), 1);
        assert_eq!(
            cpp_bundle.symbol_definitions.len(),
            2,
            "chunk-discovered same-line C++ overloads must both survive: {:?}",
            cpp_bundle.symbol_definitions
        );
        let cols: Vec<u32> = cpp_bundle
            .symbol_definitions
            .iter()
            .map(|s| s.col_start)
            .collect();
        assert!(cols.contains(&0) && cols.contains(&14), "{cols:?}");
    }

    #[test]
    fn summary_interval_tree_prunes_nested_non_overlapping_intervals_in_log_time() {
        let mut syms = Vec::with_capacity(10_001);
        let mut outer = symbol("dup", "dup", "src/nested.cpp");
        outer.line_start = 1;
        outer.line_end = 100_000;
        syms.push(outer);
        for i in 1..=10_000u32 {
            let mut short = symbol("dup", "dup", "src/nested.cpp");
            short.line_start = i * 10;
            short.line_end = i * 10;
            syms.push(short);
        }
        let tree = IntervalTree::new(syms);
        let (hits, visited) = tree.query_overlapping_with_count(99_995, 99_996);
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].line_start, hits[0].line_end), (1, 100_000));
        assert!(
            visited < 64,
            "centered interval tree must visit O(log N + k) nodes for 1 hit, visited {visited}"
        );

        // Spread-out multi-hit query (512 hits across 262,144 intervals):
        // must stay strictly O(log N + k), avoiding Theta(k log(N/k)) visits.
        let n = 262_144u32;
        let stride = n / 512;
        let mut sparse = Vec::with_capacity(n as usize);
        for i in 0..n {
            let mut s = symbol("dup", "dup", "src/sparse.cpp");
            s.line_start = i * 2 + 1;
            s.line_end = if i % stride == 0 { n * 3 } else { i * 2 + 1 };
            sparse.push(s);
        }
        let sparse_tree = IntervalTree::new(sparse);
        let (sparse_hits, sparse_visited) =
            sparse_tree.query_overlapping_with_count(n * 2 + 10, n * 2 + 20);
        assert_eq!(sparse_hits.len(), 512);
        assert!(
            sparse_visited < 128,
            "centered interval tree must visit O(log N + k) nodes for 512 sparse hits, visited {sparse_visited}"
        );
        // Range spanning 512 disjoint short intervals exercises split + left/right
        // suffixes + report_all, still visiting O(log N + k) nodes in total.
        let (range_hits, range_visited) = sparse_tree.query_overlapping_with_count(1, 1024);
        assert_eq!(range_hits.len(), 512);
        assert!(
            range_visited <= 2 * range_hits.len() + 128,
            "range query must visit O(log N + k) nodes, visited {range_visited}"
        );

        // Reversed stored spans (`line_start > line_end`) must not cause
        // unbounded recursion during tree construction or querying.
        let mut reversed = symbol("dup", "dup", "src/corrupt.cpp");
        reversed.line_start = 2;
        reversed.line_end = 1;
        let singleton_bad = IntervalTree::new(vec![reversed.clone()]);
        assert!(singleton_bad.query_overlapping(1, 5).is_empty());

        let mut valid = symbol("dup", "dup", "src/corrupt.cpp");
        valid.line_start = 3;
        valid.line_end = 4;
        let mixed = IntervalTree::new(vec![reversed.clone(), valid.clone()]);
        let mixed_hits = mixed.query_overlapping(1, 5);
        assert_eq!(mixed_hits.len(), 1);
        assert_eq!((mixed_hits[0].line_start, mixed_hits[0].line_end), (3, 4));

        // End-to-end check: a 1..2 chunk in a file containing reversed (2, 1)
        // and non-overlapping (3, 4) rows must neither annotate (2, 1) nor fall
        // back to emitting (2, 1) or (3, 4) through SummaryDefinitionCache.
        let db = Database::open_in_memory().unwrap();
        let file_id = db
            .upsert_file(&FileInfo {
                path: "src/corrupt.cpp".to_string(),
                language: Language::Cpp,
                content_hash: "h_corrupt".to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(file_id, &[reversed, valid]).unwrap();
        let mut results = vec![SearchResult {
            trace: None,
            file_path: "src/corrupt.cpp".to_string(),
            language: Language::Cpp,
            content: "void dup() {}".to_string(),
            start_line: 1,
            end_line: 2,
            score: 1.0,
            symbols: Vec::new(),
        }];
        annotate_with_symbols(&db, &mut results).unwrap();
        assert!(
            results[0].symbols.is_empty(),
            "reversed (2, 1) span must not annotate chunk 1..2: {:?}",
            results[0].symbols
        );
        let summary = SymbolSummary {
            name: "dup".to_string(),
            qualified_name: "dup".to_string(),
            kind: SymbolKind::Function,
        };
        let mut cache = SummaryDefinitionCache::default();
        let defs = cache
            .definitions_for_summary(&db, &summary, "src/corrupt.cpp", 1, 2)
            .unwrap();
        assert!(
            defs.is_empty(),
            "chunk 1..2 must not fall back to reversed (2, 1) or non-overlapping (3, 4): {defs:?}"
        );
    }

    #[test]
    fn js_private_method_cache_loads_file_symbols_once() {
        let dir = tempfile::tempdir().unwrap();
        let mut src = String::from("class Big {\n  #send() {}\n");
        for i in 0..50 {
            src.push_str(&format!("  m{i}() {{ this.#send(); }}\n"));
        }
        src.push_str("}\n");
        std::fs::write(dir.path().join("big.js"), src).unwrap();

        let db = Database::open_in_memory().unwrap();
        crate::full_index(dir.path(), &db, &[], false).unwrap();

        let rows = db
            .find_references("Big.#send", Some(ReferenceKind::Call))
            .unwrap();
        assert_eq!(rows.len(), 50);

        let mut cache = JsPrivateMethodCache::default();
        for row in &rows {
            let resolved = cache.resolve(&db, row).unwrap();
            assert_eq!(resolved.len(), 1);
            assert_eq!(resolved[0].qualified_name, "Big.#send");
        }
        assert_eq!(
            cache.file_loads, 1,
            "resolving 50 private calls in one file must load its symbols once"
        );
    }
}
