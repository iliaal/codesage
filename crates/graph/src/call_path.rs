//! Shortest call chain between two symbols.

use std::collections::{HashMap, HashSet, VecDeque};

use anyhow::Result;
use codesage_protocol::{
    CallPathReport, CallPathRequest, CallPathStep, ReferenceKind, Symbol, SymbolKind,
};
use codesage_storage::Database;

use crate::impact::WalkCache;
use crate::resolver::{ResolveOptions, TargetError, matched_symbols, resolve_symbols};

/// Control-flow edges only: imports and type relationships do not prove a call.
/// Route handlers count as framework dispatch.
fn is_call_edge(kind: ReferenceKind) -> bool {
    matches!(
        kind,
        ReferenceKind::Call
            | ReferenceKind::MacroCall
            | ReferenceKind::Instantiation
            | ReferenceKind::RouteHandler
    )
}

/// Bound graph expansion; report exhaustion as incomplete evidence.
const MAX_VISITED: usize = 4000;

/// Bound examined call sites per symbol, including cached duplicate names.
const MAX_REFS_PER_SYMBOL: usize = 200;

/// Match the namespace-aware definition identity used by impact walks.
type SymbolKey = (String, String, u32, u32, SymbolKind);

fn key_of(s: &Symbol) -> SymbolKey {
    (
        s.file_path.clone(),
        s.qualified_name.clone(),
        s.line_start,
        s.col_start,
        s.kind,
    )
}

/// Breadth-first over callee edges, so the first path found is a shortest one.
///
/// `from` and `to` take the whole target grammar (see [`crate::resolver`]).
/// Either naming several definitions is [`TargetError::Ambiguous`]: the chain
/// the walk would report names one of them, so the answer is not a union.
pub fn trace_call_path(db: &Database, req: &CallPathRequest) -> Result<CallPathReport> {
    codesage_protocol::work::checkpoint()?;
    let origins = match resolve_endpoint(db, &req.from)? {
        Endpoint::Found(symbols) => symbols,
        Endpoint::Missing(note) => return Ok(unfound(note, false)),
    };
    let targets = match resolve_endpoint(db, &req.to)? {
        Endpoint::Found(symbols) => symbols,
        Endpoint::Missing(note) => return Ok(unfound(note, false)),
    };
    let target_keys: HashSet<SymbolKey> = targets.iter().map(key_of).collect();

    let mut queue: VecDeque<(Symbol, usize)> = VecDeque::new();
    let mut visited: HashSet<SymbolKey> = HashSet::new();
    // child -> (parent, line in parent's body where the child is called)
    let mut parents: HashMap<SymbolKey, (Symbol, u32)> = HashMap::new();
    let mut origin_keys: HashSet<SymbolKey> = HashSet::new();

    for o in &origins {
        codesage_protocol::work::checkpoint()?;
        let k = key_of(o);
        origin_keys.insert(k.clone());
        if target_keys.contains(&k) {
            return Ok(CallPathReport {
                found: true,
                steps: vec![step_of(o, None)],
                length: 0,
                note: Some("origin and target are the same symbol".to_string()),
                bounded: false,
                counts_floor: true,
            });
        }
        if visited.insert(k) {
            queue.push_back((o.clone(), 0));
        }
    }

    let mut hit_bound = false;
    let mut cache = WalkCache::default();
    while let Some((sym, depth)) = queue.pop_front() {
        codesage_protocol::work::checkpoint()?;
        if depth >= req.max_depth {
            hit_bound = true;
            continue;
        }
        if visited.len() >= MAX_VISITED {
            hit_bound = true;
            break;
        }
        let callees = callees_of(db, &sym, &mut cache, &mut hit_bound)?;
        hit_bound |= cache.context_capped();
        for callee in callees {
            codesage_protocol::work::checkpoint()?;
            let (def, call_line) = callee;
            let k = key_of(&def);
            if target_keys.contains(&k) {
                parents.insert(k.clone(), (sym.clone(), call_line));
                let steps = reconstruct(&def, &parents, &origin_keys);
                let length = steps.len().saturating_sub(1);
                return Ok(CallPathReport {
                    found: true,
                    steps,
                    length,
                    note: hit_bound.then(|| "A call chain was found, but a resolution bound may have hidden a shorter chain.".to_string()),
                    bounded: hit_bound,
                    counts_floor: true,
                });
            }
            if visited.insert(k.clone()) {
                parents.insert(k, (sym.clone(), call_line));
                queue.push_back((def, depth + 1));
            }
        }
    }

    let note = if hit_bound {
        format!(
            "no call chain within {} hop{} via resolved name-based edges (search stopped at a \
             bound, so an omitted path may exist)",
            req.max_depth,
            if req.max_depth == 1 { "" } else { "s" }
        )
    } else {
        format!(
            "'{}' does not reach '{}' through any resolved name-based call edge in the index; \
             dynamic dispatch, reflection, and callbacks leave no edge, so this is not proof no \
             path exists",
            req.from, req.to
        )
    };
    Ok(unfound(note, hit_bound))
}

enum Endpoint {
    Found(Vec<Symbol>),
    /// Why the endpoint named nothing, naming the resolver's nearest
    /// candidates so a renamed endpoint reads as a rename rather than as an
    /// absent call chain.
    Missing(String),
}

/// The definitions one endpoint names. Several is
/// [`TargetError::Ambiguous`]; none is [`Endpoint::Missing`].
fn resolve_endpoint(db: &Database, input: &str) -> Result<Endpoint> {
    let (resolution, symbols) = resolve_symbols(db, input, ResolveOptions::symbol())?;
    if let Some(error @ TargetError::Ambiguous { .. }) = TargetError::of(&resolution) {
        return Err(error.into());
    }
    let symbols = matched_symbols(&resolution, symbols);
    if !symbols.is_empty() {
        return Ok(Endpoint::Found(symbols));
    }
    let nearest = resolution.handles();
    Ok(Endpoint::Missing(if nearest.is_empty() {
        format!("symbol '{input}' not found")
    } else {
        format!(
            "symbol '{input}' not found; nearest: {}",
            nearest.join(", ")
        )
    }))
}

/// Callee definitions invoked inside `sym`'s body, each with the line of the
/// call site. Routes through `resolve_callee_definitions`, so a name with
/// several definitions is narrowed by the calling file's imports rather than
/// fanning out to every same-named symbol.
fn callees_of(
    db: &Database,
    sym: &Symbol,
    resolver: &mut WalkCache,
    hit_bound: &mut bool,
) -> Result<Vec<(Symbol, u32)>> {
    let refs = db.references_in_file_range(&sym.file_path, sym.line_start, sym.line_end)?;
    let mut out = Vec::new();
    let mut seen: HashSet<SymbolKey> = HashSet::new();
    let mut cache: HashMap<(String, String), Vec<Symbol>> = HashMap::new();
    let mut examined = 0usize;
    for r in refs {
        codesage_protocol::work::checkpoint()?;
        if !is_call_edge(r.kind) || !crate::impact::reference_within_symbol(&r, sym) {
            continue;
        }
        // Exclude nested functions' calls; retain rows whose owner is unknown.
        if let Some(owner) = &r.from_symbol
            && owner != &sym.qualified_name
        {
            continue;
        }
        examined += 1;
        if examined > MAX_REFS_PER_SYMBOL {
            *hit_bound = true;
            tracing::debug!(
                symbol = %sym.qualified_name,
                cap = MAX_REFS_PER_SYMBOL,
                "call-path fan-out capped"
            );
            break;
        }
        if crate::impact::needs_reference_resolution(&r) {
            for def in resolver.resolve_reference(db, &r)? {
                let k = key_of(&def);
                if seen.insert(k) {
                    out.push((def, r.line));
                }
            }
            continue;
        }
        let cache_key = (sym.file_path.clone(), r.to_name.clone());
        if !cache.contains_key(&cache_key) {
            let resolved = resolver.resolve_symbols(db, &sym.file_path, &r.to_name)?;
            cache.insert(cache_key.clone(), resolved);
        }
        for def in &cache[&cache_key] {
            codesage_protocol::work::checkpoint()?;
            if def.file_path == sym.file_path
                && def.qualified_name == sym.qualified_name
                && def.line_start == sym.line_start
                && def.col_start == sym.col_start
                && def.kind == sym.kind
            {
                continue;
            }
            let k = key_of(def);
            if seen.insert(k) {
                out.push((def.clone(), r.line));
            }
        }
    }
    Ok(out)
}

fn reconstruct(
    target: &Symbol,
    parents: &HashMap<SymbolKey, (Symbol, u32)>,
    origin_keys: &HashSet<SymbolKey>,
) -> Vec<CallPathStep> {
    let mut chain: Vec<(Symbol, Option<u32>)> = Vec::new();
    let mut cur = target.clone();
    let mut call_line = parents.get(&key_of(target)).map(|(_, l)| *l);
    loop {
        let k = key_of(&cur);
        chain.push((cur.clone(), call_line));
        if origin_keys.contains(&k) {
            break;
        }
        match parents.get(&k) {
            Some((parent, _)) => {
                let parent_key = key_of(parent);
                call_line = parents.get(&parent_key).map(|(_, l)| *l);
                cur = parent.clone();
            }
            None => break,
        }
    }
    chain.reverse();
    chain
        .into_iter()
        .map(|(s, line)| step_of(&s, line))
        .collect()
}

fn step_of(s: &Symbol, call_line: Option<u32>) -> CallPathStep {
    CallPathStep {
        handle: s.try_handle().map(|h| h.to_string()).unwrap_or_default(),
        name: s.name.clone(),
        qualified_name: s.qualified_name.clone(),
        file_path: s.file_path.clone(),
        line_start: s.line_start,
        call_line,
    }
}

fn unfound(note: String, bounded: bool) -> CallPathReport {
    CallPathReport {
        found: false,
        steps: Vec::new(),
        length: 0,
        note: Some(note),
        bounded,
        counts_floor: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use codesage_protocol::{FileInfo, Language, SymbolKind};

    fn define(db: &Database, name: &str, path: &str) {
        let id = db
            .upsert_file(&FileInfo {
                path: path.to_string(),
                language: Language::Rust,
                content_hash: path.to_string(),
                is_test: false,
            })
            .unwrap();
        db.insert_symbols(
            id,
            &[Symbol {
                name: name.to_string(),
                qualified_name: name.to_string(),
                kind: SymbolKind::Function,
                file_path: path.to_string(),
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
            }],
        )
        .unwrap();
    }

    #[test]
    fn not_found_reads_as_floor_over_name_based_edges() {
        let db = Database::open_in_memory().unwrap();
        define(&db, "entry", "entry.rs");
        define(&db, "sink", "sink.rs");
        let req = CallPathRequest {
            from: "entry".to_string(),
            to: "sink".to_string(),
            max_depth: 6,
        };

        let report = trace_call_path(&db, &req).unwrap();
        assert!(!report.found);
        assert!(!report.bounded);
        assert!(report.counts_floor);
        let note = report.note.as_deref().expect("unfound path carries a note");
        assert!(note.contains("name-based"), "{note}");
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["counts_floor"], serde_json::Value::Bool(true));
    }
}
