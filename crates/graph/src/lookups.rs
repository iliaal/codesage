use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use codesage_protocol::{
    DependencyEntry, FindReferencesRequest, FindReferencesResults, FindSymbolRequest,
    FindSymbolResults, Reference, ReferenceKind, Symbol, SymbolKind, ToResolution,
};
use codesage_storage::Database;

use crate::bundle::{
    CallerImports, HeaderIncludeDeadline, HeaderIncludes, import_ref_targets_file_with_indexed,
    import_ref_targets_symbol_with_modules, import_refs_for_file,
    resolve_callee_definitions_with_modules,
};
use crate::impact::is_qualified_symbol_name;
use crate::resolver::{ResolveOptions, matched_symbols, resolve_symbols, retain_definitions};

/// Opt-in widenings for [`find_symbol_with_options`].
#[derive(Debug, Clone, Default)]
pub struct FindSymbolOptions {
    /// Keep module declarations (`mod x;`). Off by default: a declaration is
    /// not the definition a name lookup is after. Asking for
    /// [`SymbolKind::Module`] or [`SymbolKind::Namespace`] keeps them too.
    pub include_modules: bool,
}

/// Definitions named by `req.name`, plus the resolution that found them.
///
/// `req.name` accepts the whole target grammar (see [`crate::resolver`]), so
/// a `sym:` handle or `path:line` names one definition outright. The returned
/// `target` carries every candidate's handle, `ambiguous`, and
/// `candidates_total`; when the resolver could only guess (a case- or
/// suffix-matched near miss) `results` stays empty and the guesses appear in
/// `target` as leads.
pub fn find_symbol(db: &Database, req: &FindSymbolRequest) -> Result<FindSymbolResults> {
    find_symbol_with_options(db, req, &FindSymbolOptions::default())
}

/// [`find_symbol`] with module declarations included on request.
pub fn find_symbol_with_options(
    db: &Database,
    req: &FindSymbolRequest,
    opts: &FindSymbolOptions,
) -> Result<FindSymbolResults> {
    let include_modules = opts.include_modules
        || matches!(req.kind, Some(SymbolKind::Module | SymbolKind::Namespace));
    // `kind` narrows the resolution itself, so `target` describes the
    // definitions the caller asked about rather than every one sharing the
    // name.
    let (target, symbols) = resolve_symbols(
        db,
        &req.name,
        ResolveOptions::default()
            .with_modules(include_modules)
            .with_kind(req.kind),
    )?;
    let results = matched_symbols(&target, symbols);
    Ok(FindSymbolResults {
        results,
        target: Some(target),
    })
}

/// Name-based references, with homonym counts and incomplete-count disclosure.
pub fn find_references(
    db: &Database,
    req: &FindReferencesRequest,
) -> Result<FindReferencesResults> {
    let budget = codesage_protocol::work::answer_budget(TO_RESOLUTION_BUDGET);
    find_references_with_budget(db, req, budget)
}

/// [`find_references`] with an explicit wall-clock budget for `to`
/// resolution; the enclosing work deadline still wins when sooner.
pub fn find_references_with_budget(
    db: &Database,
    req: &FindReferencesRequest,
    to_budget: Duration,
) -> Result<FindReferencesResults> {
    // Repeated Python calls share module and symbol reads. Keep them and
    // the reference rows on the same revision if another process indexes.
    let _snapshot = db.read_snapshot()?;
    let _python_memo = db.python_memo_scope();
    let (target, candidates) = resolve_symbols(
        db,
        &req.symbol_name,
        ResolveOptions::symbol().with_limit(MAX_TARGET_CANDIDATES),
    )?;
    let mut definitions = matched_symbols(&target, candidates);
    // Rows are keyed on how call sites spell the name. A spelling that is
    // itself a definition's name or qualified name (or matched nothing) is
    // queried as written, so a qualified input keeps its narrower rows; a
    // `sym:` handle or other grammar form is queried by the definitions'
    // source spellings, including native ABI names where they differ. So is a
    // PHP function or member by its qualified name, which no call site
    // spells. The disclosure (`definition_count`, `ambiguous`, `note`, `to`) then covers
    // every definition behind those spellings, not only the ones the input
    // resolved to; `target` alone keeps the input's own resolution.
    let spelling = req.symbol_name.trim();
    let php_member = spelling.contains('\\')
        && !definitions.is_empty()
        && !definitions.iter().any(crate::bundle::is_php_class_like);
    let as_written = !php_member
        && (definitions.is_empty()
            || definitions.iter().any(|s| {
                s.name == spelling
                    || s.qualified_name == spelling
                    || (spelling.contains('\\') && s.qualified_name.eq_ignore_ascii_case(spelling))
            }));
    let mut caches = EvidenceCaches::new(db);
    let mut results = if as_written {
        let mut rows = db.find_references(spelling, req.kind)?;
        if spelling.contains('\\') {
            extend_php_bare_class_references(db, &mut caches, &definitions, req.kind, &mut rows)?;
        }
        if !is_qualified_symbol_name(spelling) {
            for definition in &definitions {
                crate::construction::extend_php_qualified_references(db, definition, &mut rows)?;
            }
            if let Some(k) = req.kind {
                rows.retain(|row| row.kind == k);
            }
        }
        rows
    } else {
        let names = definitions
            .iter()
            .map(|symbol| {
                if symbol.name.starts_with('#') && !symbol.qualified_name.is_empty() {
                    return Ok(symbol.qualified_name.as_str());
                }
                Ok(crate::bundle::c_abi_function_name(db, symbol)?.unwrap_or(&symbol.name))
            })
            .collect::<Result<Vec<_>>>()?;
        let names = distinct_sorted(names.into_iter());
        let mut rows = Vec::new();
        let mut named = Vec::new();
        for name in names {
            rows.extend(db.find_references(name, req.kind)?);
            named.extend(db.find_symbols(name, None)?);
        }
        retain_definitions(&mut named, false);
        for definition in &named {
            crate::construction::extend_php_qualified_references(db, definition, &mut rows)?;
        }
        if let Some(k) = req.kind {
            rows.retain(|row| row.kind == k);
        }
        definitions = named;
        rows
    };
    let definition_count = definitions.len();
    // Rows spelled with a Rust `use` alias of a definition stay only when
    // their `to` resolves to one of the definitions.
    let mut aliased = HashSet::new();
    for name in distinct_sorted(
        definitions
            .iter()
            .filter(|s| s.file_path.ends_with(".rs"))
            .map(|s| s.name.as_str()),
    ) {
        // Aliases are found from the item's imports whatever kind the rows
        // are filtered to.
        let imports;
        let seed: &[Reference] = if req.kind.is_none_or(|kind| kind == ReferenceKind::Import) {
            &results
        } else {
            imports = db.find_references(name, Some(ReferenceKind::Import))?;
            &imports
        };
        if !crate::construction::rust_imports_name(seed, name) {
            continue;
        }
        let modules = caches.modules(db)?;
        for row in modules.alias_references(db, name, seed)? {
            if req.kind.is_none_or(|kind| kind == row.kind)
                && aliased.insert((
                    row.from_file.clone(),
                    row.line,
                    row.col,
                    row.to_name.clone(),
                ))
            {
                results.push(row);
            }
        }
    }
    #[cfg(test)]
    tests::before_handle_pass(db);
    let (to_resolution, resolved_targets) = attach_handles(
        db,
        &mut caches,
        &mut results,
        &definitions,
        req.kind,
        to_budget,
    )?;
    if !aliased.is_empty() {
        let definition_ids: HashSet<SymbolIdentity> =
            definitions.iter().map(symbol_identity).collect();
        let mut resolved_iter = resolved_targets.into_iter();
        results.retain(|row| {
            let resolved_id = resolved_iter.next().flatten();
            !aliased.contains(&(
                row.from_file.clone(),
                row.line,
                row.col,
                row.to_name.clone(),
            )) || resolved_id.is_some_and(|id| definition_ids.contains(&id))
        });
    }
    let ambiguous = definition_count > 1;
    // The name the rows are keyed on, which is the spelling itself when the
    // query used it: a qualified input keeps `Foo::run`, while a `sym:`
    // handle or `path:line` input is quoted as the bare name its rows share
    // rather than as a shared name it is not.
    let shared_name = if as_written {
        spelling
    } else {
        definitions
            .first()
            .map(|s| s.name.as_str())
            .unwrap_or(spelling)
    };
    let note = if ambiguous {
        // Bare candidates cannot disambiguate impact_analysis; offer files instead.
        let qualified: Vec<&str> =
            distinct_sorted(definitions.iter().map(|s| s.qualified_name.as_str()))
                .into_iter()
                .filter(|q| is_qualified_symbol_name(q))
                .collect();
        let bare_only = definitions
            .iter()
            .filter(|s| !is_qualified_symbol_name(&s.qualified_name))
            .count();
        if qualified.len() > 1 {
            let bare_note = if bare_only > 0 {
                format!(
                    " {bare_only} of them carry only the bare name and are reachable by file alone."
                )
            } else {
                String::new()
            };
            Some(format!(
                "{definition_count} definitions share the name '{}'; rows are the union across \
                 all of them. Use find_symbol to list them and impact_analysis with one \
                 qualified name ({}) to scope to one.{bare_note}",
                shared_name,
                sample_list(&qualified, 5)
            ))
        } else {
            let files = distinct_sorted(definitions.iter().map(|s| s.file_path.as_str()));
            let why = if bare_only == definitions.len() || bare_only == 0 {
                "are indistinguishable by qualified name"
            } else {
                "not every definition carries the one qualified name among them"
            };
            Some(format!(
                "{definition_count} definitions share the name '{}' and {why}; rows are the \
                 union across all of them. Use find_symbol to list them and scope by file \
                 instead (impact_analysis on the file, or filter rows by from_file): {}.",
                shared_name,
                sample_list(&files, 5)
            ))
        }
    } else if definition_count == 0 {
        Some(format!(
            "no indexed definition named '{}'; references may target an external or unindexed \
             symbol.",
            req.symbol_name
        ))
    } else {
        None
    };
    // The machine-usable half of the same disclosure: one handle per
    // definition, which every target-taking tool accepts.
    let note = match (ambiguous, note) {
        (true, Some(note)) => {
            let mut all_handles: Vec<String> = Vec::with_capacity(definitions.len());
            for s in &definitions {
                if let Some(h) = caches.unique_handle(s)? {
                    all_handles.push(h);
                }
            }
            let mut handle_counts: HashMap<&str, usize> = HashMap::with_capacity(all_handles.len());
            for handle in &all_handles {
                *handle_counts.entry(handle.as_str()).or_insert(0) += 1;
            }
            let handles: Vec<&str> = all_handles
                .iter()
                .filter(|h| handle_counts.get(h.as_str()).copied() == Some(1))
                .map(String::as_str)
                .collect();
            if handles.is_empty() {
                Some(note)
            } else {
                Some(format!(
                    "{note} Scope impact_analysis to one with its handle: {}.",
                    sample_list(&handles, MAX_TARGET_CANDIDATES)
                ))
            }
        }
        (_, note) => note,
    };
    Ok(FindReferencesResults {
        results,
        counts_floor: true,
        definition_count,
        ambiguous,
        note,
        to_resolution,
        target: Some(target),
    })
}

/// Add the rows that spell one of the PHP classes in `definitions` by its bare
/// name and bind to it under PHP's own rule (a `use` clause, the caller's
/// namespace, or the class's own file). They share no spelling with the
/// qualified name, and a bare row that names another class stays out.
fn extend_php_bare_class_references(
    db: &Database,
    caches: &mut EvidenceCaches<'_>,
    definitions: &[Symbol],
    kind: Option<ReferenceKind>,
    rows: &mut Vec<Reference>,
) -> Result<()> {
    let classes: Vec<&Symbol> = definitions
        .iter()
        .filter(|s| crate::bundle::is_php_class_like(s))
        .collect();
    let mut binds: HashMap<String, bool> = HashMap::new();
    for name in distinct_sorted(classes.iter().map(|s| s.name.as_str())) {
        let named: Vec<&Symbol> = classes.iter().copied().filter(|s| s.name == name).collect();
        binds.clear();
        for row in db.find_references(name, kind)? {
            codesage_protocol::work::checkpoint()?;
            if row.to_name != name {
                continue;
            }
            let bound = match binds.get(&row.from_file) {
                Some(bound) => *bound,
                None => {
                    let bound = crate::bundle::php_bare_name_binds(
                        db,
                        &row.from_file,
                        name,
                        &named,
                        &mut || caches.imports(&row.from_file),
                    )?;
                    binds.insert(row.from_file.clone(), bound);
                    bound
                }
            };
            if bound {
                rows.push(row);
            }
        }
    }
    Ok(())
}

/// Definition handles carried on a `find_references` envelope. Wider than the
/// resolver default because the rows are already the union across all of
/// them, so the list is what an agent splits the union by.
const MAX_TARGET_CANDIDATES: usize = 25;

/// Distinct (caller file, spelling) pairs `find_references` resolves before
/// leaving the remaining rows without `to`.
pub const MAX_TO_RESOLUTION_PAIRS: usize = 256;

/// Wall-clock budget for the whole handle pass; the enclosing work deadline
/// wins when it is sooner.
const TO_RESOLUTION_BUDGET: Duration = Duration::from_millis(750);

/// Fill each row's handles.
///
/// `from` gains `@line` when the enclosing definition is one of several
/// same-named definitions in its file, so it matches the handle
/// `find_symbol` emits for that caller. This pass loads symbols once per
/// caller file and runs for every row, unbounded by the `to` budget.
///
/// `to` is the handle of the one definition the callsite resolves to. It is
/// evidence-gated: bundle resolution may return a lone candidate purely
/// because nothing else shares the name (the rule `impact_analysis` relies
/// on), so the candidate is accepted only when the spelling is qualified and
/// equals its qualified name, when it lives in the caller's file, or when the
/// caller file imports it. Resolution is cached per (caller file, spelling, kind),
/// stops after [`MAX_TO_RESOLUTION_PAIRS`] distinct pairs, and stops at
/// `budget`; either stop is reported through [`ToResolution`] and rows after
/// it carry no `to`.
type SymbolIdentity = (String, String, SymbolKind, u32, u32);
type ResolvedTargetEntry = (Option<String>, SymbolIdentity);

fn symbol_identity(symbol: &Symbol) -> SymbolIdentity {
    (
        symbol.file_path.clone(),
        symbol.qualified_name.clone(),
        symbol.kind,
        symbol.line_start,
        symbol.col_start,
    )
}

/// Populate `from_line` for overloaded callers and `to` for rows that resolve
/// uniquely to one definition, returning both any resolution cap note and the
/// per-row resolved internal symbol identity (which remains populated even
/// when a legacy definition path cannot form a serialized `to` handle).
fn attach_handles(
    db: &Database,
    caches: &mut EvidenceCaches<'_>,
    rows: &mut Vec<Reference>,
    definitions: &[Symbol],
    kind: Option<ReferenceKind>,
    budget: Duration,
) -> Result<(Option<ToResolution>, Vec<Option<SymbolIdentity>>)> {
    let mut resolved_targets: Vec<Option<SymbolIdentity>> = vec![None; rows.len()];
    for row in rows.iter_mut() {
        codesage_protocol::work::checkpoint()?;
        let Some(caller) = row.from_symbol.as_deref() else {
            continue;
        };
        row.from_line = caches.caller_line(&row.from_file, caller, row.line, row.col)?;
    }
    let mut deadline = Instant::now() + budget;
    if let Some(work) = codesage_protocol::work::current().and_then(|w| w.deadline()) {
        deadline = deadline.min(work);
    }
    let mut capped = false;
    let redirectable = if definitions.is_empty() {
        let (flags, screen_capped) = redirectable_rows(db, rows, kind)?;
        capped |= screen_capped;
        if !flags.contains(&true) {
            return Ok((
                capped.then_some(ToResolution {
                    resolved_pairs: 0,
                    capped,
                }),
                resolved_targets,
            ));
        }
        flags
    } else {
        Vec::new()
    };

    let sole_definition = match definitions {
        [only] => Some(only),
        _ => None,
    };
    let mut resolved: HashMap<(String, String, ReferenceKind), Option<ResolvedTargetEntry>> =
        HashMap::new();
    let mut rust_calls = HashMap::new();
    let mut resolved_pairs = HashSet::new();
    let mut go_calls = crate::go_modules::GoCalls::with_deadline(deadline);
    let mut header_includes = HeaderIncludes::with_deadline(deadline);
    let mut blood_names = crate::blood_names::BloodNames::default();
    let mut js_private = crate::bundle::JsPrivateMethodCache::default();
    for (index, row) in rows.iter_mut().enumerate() {
        codesage_protocol::work::checkpoint()?;
        if redirectable.get(index) == Some(&false) || crate::blood_names::unbound_name(row) {
            continue;
        }
        if Instant::now() >= deadline {
            capped = true;
            break;
        }
        if crate::python_bindings::is_python_file(db, &row.from_file)? {
            if row.kind == ReferenceKind::Import {
                continue;
            }
            let pair = (row.from_file.clone(), row.to_name.clone());
            if !resolved_pairs.contains(&pair) && resolved_pairs.len() >= MAX_TO_RESOLUTION_PAIRS {
                capped = true;
                continue;
            }
            let candidates =
                crate::python_bindings::resolve_reference(db, row)?.unwrap_or_default();
            match candidates.as_slice() {
                [only] => {
                    row.to = caches.unique_handle(only)?;
                    resolved_targets[index] = Some(symbol_identity(only));
                }
                _ => {
                    row.to = None;
                }
            }
            resolved_pairs.insert(pair);
            continue;
        }
        if crate::bundle::is_package_import(row.kind, &row.from_file, &row.to_name) {
            continue;
        }
        if crate::bundle::is_js_private_reference(row) {
            let pair = (row.from_file.clone(), row.to_name.clone());
            if !resolved_pairs.contains(&pair) && resolved_pairs.len() >= MAX_TO_RESOLUTION_PAIRS {
                capped = true;
                continue;
            }
            let candidates = js_private.resolve(db, row)?;
            match candidates.as_slice() {
                [only] => {
                    row.to = caches.unique_handle(only)?;
                    resolved_targets[index] = Some(symbol_identity(only));
                }
                _ => {
                    row.to = None;
                }
            }
            resolved_pairs.insert(pair);
            continue;
        }
        if row.from_file.ends_with(".rs")
            && let Some(declared) = caches.modules(db)?.declared_targets(db, row)?
        {
            let pair = (row.from_file.clone(), row.to_name.clone());
            if !resolved_pairs.contains(&pair) && resolved_pairs.len() >= MAX_TO_RESOLUTION_PAIRS {
                capped = true;
                continue;
            }
            if let [only] = declared.as_slice() {
                row.to = caches.unique_handle(only)?;
                resolved_targets[index] = Some(symbol_identity(only));
            }
            resolved_pairs.insert(pair);
            continue;
        }
        let rust_qualified_call = row.kind == ReferenceKind::Call
            && row.from_file.ends_with(".rs")
            && row.to_name.contains("::");
        // Trivially same-file: the sole definition, spelled as it is defined.
        if let Some(only) = sole_definition
            && only.file_path == row.from_file
            && !crate::go_modules::scoped_reference(row)
            && !(row.from_file.ends_with(".rs")
                && caches
                    .modules(db)?
                    .macro_shadowed(db, &row.from_file, &row.to_name)?)
            && spelling_names(&row.to_name, only)
            && crate::bundle::reference_definition_admits(
                db,
                &row.from_file,
                &row.to_name,
                Some(row.kind),
                only,
            )?
        {
            if rust_qualified_call {
                let modules = caches.modules(db)?;
                let unrelated = modules.unrelated_external_type_method(db, row, only)?;
                capped |= modules.capped();
                if unrelated {
                    continue;
                }
            }
            row.to = caches.unique_handle(only)?;
            resolved_targets[index] = Some(symbol_identity(only));
            continue;
        }
        let pair = (row.from_file.clone(), row.to_name.clone());
        if !resolved_pairs.contains(&pair) && resolved_pairs.len() >= MAX_TO_RESOLUTION_PAIRS {
            capped = true;
            continue;
        }
        let from_file = row.from_file.as_str();
        if rust_qualified_call {
            let modules = caches.modules(db)?;
            let candidates = match rust_calls.entry(pair.clone()) {
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let candidates = resolve_callee_definitions_with_modules(
                        db,
                        from_file,
                        &row.to_name,
                        &mut || caches.imports(from_file),
                        &modules,
                        Some(row.kind),
                        &mut header_includes,
                    )?;
                    entry.insert((candidates.len() <= MAX_TARGET_CANDIDATES).then_some(candidates))
                }
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            };
            resolved_pairs.insert(pair);
            let Some(candidates) = candidates else {
                capped = true;
                continue;
            };
            let mut only = None;
            for candidate in candidates {
                if modules.unrelated_external_type_method(db, row, candidate)? {
                    continue;
                }
                if only.replace(candidate).is_some() {
                    only = None;
                    break;
                }
            }
            if let Some(candidate) = only
                && caches.has_evidence(from_file, &row.to_name, candidate)?
            {
                row.to = caches.unique_handle(candidate)?;
                resolved_targets[index] = Some(symbol_identity(candidate));
            }
            capped |= modules.capped();
            continue;
        }
        if crate::go_modules::scoped_reference(row) {
            let definitions = go_calls.resolve(db, row)?.into_targets();
            capped |= go_calls.capped();
            if let Some(definitions) = definitions {
                match definitions.as_slice() {
                    [only] => {
                        row.to = caches.unique_handle(only)?;
                        resolved_targets[index] = Some(symbol_identity(only));
                    }
                    _ => {
                        row.to = None;
                    }
                }
                resolved_pairs.insert(pair);
                continue;
            }
        }
        // Not cached by spelling: one file can hold several namespaces.
        if let Some(only) = blood_names.target(db, row)? {
            row.to = caches.unique_handle(&only)?;
            resolved_targets[index] = Some(symbol_identity(&only));
            resolved_pairs.insert(pair);
            continue;
        }
        let key = (row.from_file.clone(), row.to_name.clone(), row.kind);
        if let Some(cached) = resolved.get(&key) {
            if let Some((handle, id)) = cached {
                row.to = handle.clone();
                resolved_targets[index] = Some(id.clone());
            } else {
                row.to = None;
            }
            continue;
        }
        let modules = if from_file.ends_with(".rs") {
            caches.modules(db)?
        } else {
            Arc::new(crate::rust_modules::RustModules::default())
        };
        let mut candidates = match resolve_callee_definitions_with_modules(
            db,
            from_file,
            &row.to_name,
            &mut || caches.imports(from_file),
            &modules,
            Some(row.kind),
            &mut header_includes,
        ) {
            Ok(candidates) => candidates,
            Err(error) if error.is::<HeaderIncludeDeadline>() => {
                capped = true;
                break;
            }
            Err(error) => return Err(error),
        };
        go_calls.retain_fallback_targets(db, row, &mut candidates)?;
        capped |= go_calls.capped();
        capped |= modules.capped();
        capped |= header_includes.capped();
        let resolved_entry = match candidates.as_slice() {
            [only] if caches.has_evidence(from_file, &row.to_name, only)? => {
                Some((caches.unique_handle(only)?, symbol_identity(only)))
            }
            _ => None,
        };
        if let Some((handle, id)) = &resolved_entry {
            row.to = handle.clone();
            resolved_targets[index] = Some(id.clone());
        } else {
            row.to = None;
        }
        resolved_pairs.insert(pair);
        resolved.insert(key, resolved_entry);
    }
    let mut constructors = crate::construction::Constructors::default();
    let mut resolver = crate::impact::WalkCache::default();
    let mut added = HashSet::new();
    for definition in definitions {
        if Instant::now() >= deadline {
            capped = true;
            break;
        }
        let Some(owner) = constructors.owner(db, definition)? else {
            continue;
        };
        for mut row in db.find_references(&owner.name, kind)? {
            if !matches!(row.kind, ReferenceKind::Call | ReferenceKind::Instantiation) {
                continue;
            }
            codesage_protocol::work::checkpoint()?;
            if Instant::now() >= deadline {
                capped = true;
                break;
            }
            let pair = (row.from_file.clone(), row.to_name.clone());
            if !resolved_pairs.contains(&pair) && resolved_pairs.len() >= MAX_TO_RESOLUTION_PAIRS {
                capped = true;
                continue;
            }
            resolved_pairs.insert(pair);
            let candidates = resolver.resolve_reference(db, &row)?;
            if !candidates
                .iter()
                .any(|s| crate::construction::same_symbol(s, definition))
            {
                continue;
            }
            let handle = caches.unique_handle(definition)?;
            let dedup_key = handle.clone().unwrap_or_else(|| {
                format!(
                    "{}#{}@{}",
                    definition.file_path, definition.qualified_name, definition.line_start
                )
            });
            if !added.insert((row.from_file.clone(), row.line, row.col, dedup_key)) {
                continue;
            }
            if let Some(caller) = row.from_symbol.as_deref() {
                row.from_line = caches.caller_line(&row.from_file, caller, row.line, row.col)?;
            }
            row.to = handle;
            resolved_targets.push(Some(symbol_identity(definition)));
            rows.push(row);
        }
    }
    capped |= resolver.context_capped();
    Ok((
        capped.then_some(ToResolution {
            resolved_pairs: resolved_pairs.len(),
            capped,
        }),
        resolved_targets,
    ))
}

/// Caller files read per spelling head, and per query, to screen for a
/// `use … as` rename.
const MAX_RENAME_SCREEN_FILES: usize = 32;
const MAX_RENAME_SCREEN_READS: usize = 64;

/// For a query no definition carries, which rows a binding can redirect:
/// Python rows, Rust type and value uses by path, and Rust call or macro rows
/// whose file renames an import to the spelling's first segment or, for a
/// bare spelling, imports it by a `crate::`, `self::`, or `super::` path (a
/// re-export alias defined elsewhere). The import test is one indexed lookup per spelling head; the
/// rename test reads at most [`MAX_RENAME_SCREEN_FILES`] caller files per
/// head and [`MAX_RENAME_SCREEN_READS`] per query, and reports `true` as
/// capped when a head needs more. Its time counts against the caller's
/// resolution deadline.
fn redirectable_rows(
    db: &Database,
    rows: &[Reference],
    kind: Option<ReferenceKind>,
) -> Result<(Vec<bool>, bool)> {
    let rust_call = |row: &Reference| {
        row.from_file.ends_with(".rs")
            && matches!(row.kind, ReferenceKind::Call | ReferenceKind::MacroCall)
    };
    let head_of = |row: &Reference| {
        row.to_name
            .split("::")
            .next()
            .unwrap_or_default()
            .to_string()
    };
    // Sorted, so the read cap admits the same heads and files on every call.
    let mut callers: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for row in rows.iter().filter(|row| rust_call(row)) {
        callers
            .entry(head_of(row))
            .or_default()
            .insert(row.from_file.clone());
    }
    let mut capped = false;
    let mut reads = 0;
    let mut imported: HashSet<(String, String)> = HashSet::new();
    let mut renamed: HashSet<(String, String)> = HashSet::new();
    // Rows of a bare spelling carry its import rows unless the request
    // filtered them out.
    let carried = kind.is_none_or(|kind| kind == ReferenceKind::Import);
    for (head, files) in &callers {
        codesage_protocol::work::checkpoint()?;
        let fetched;
        let imports: &[Reference] = if carried {
            rows
        } else {
            fetched = db.find_references(head, Some(ReferenceKind::Import))?;
            &fetched
        };
        for row in imports {
            if row.kind == ReferenceKind::Import
                && files.contains(&row.from_file)
                && ["crate::", "self::", "super::"]
                    .iter()
                    .any(|prefix| row.to_name.starts_with(prefix))
                && last_segment(&row.to_name) == head
            {
                imported.insert((row.from_file.clone(), head.clone()));
            }
        }
        let unscreened: Vec<&String> = files
            .iter()
            .filter(|file| !imported.contains(&((*file).clone(), head.clone())))
            .collect();
        if unscreened.len() > MAX_RENAME_SCREEN_FILES
            || reads + unscreened.len() > MAX_RENAME_SCREEN_READS
        {
            capped = true;
            continue;
        }
        reads += unscreened.len();
        for file in unscreened {
            codesage_protocol::work::checkpoint()?;
            if crate::rust_modules::source_renames_to(db, file, head) {
                renamed.insert((file.clone(), head.clone()));
            }
        }
    }
    let mut flags = Vec::with_capacity(rows.len());
    for row in rows {
        if crate::python_bindings::is_python_file(db, &row.from_file)? {
            flags.push(true);
            continue;
        }
        if crate::go_modules::scoped_reference(row) {
            flags.push(true);
            continue;
        }
        if row.from_file.ends_with(".rs")
            && matches!(row.kind, ReferenceKind::TypeHint | ReferenceKind::ValueUse)
        {
            flags.push(row.to_name.contains("::"));
            continue;
        }
        if !rust_call(row) {
            flags.push(false);
            continue;
        }
        let key = (row.from_file.clone(), head_of(row));
        flags
            .push(renamed.contains(&key) || !row.to_name.contains("::") && imported.contains(&key));
    }
    Ok((flags, capped))
}

/// `spelling` names `sym` as defined: its qualified name, or its bare name
/// when the spelling itself is bare. A qualified spelling that differs from
/// the definition's qualified name (`String::newy` vs `newy`) names something
/// else.
fn spelling_names(spelling: &str, sym: &Symbol) -> bool {
    if is_qualified_symbol_name(spelling) {
        sym.qualified_name == spelling
    } else {
        sym.name == spelling || sym.qualified_name == spelling
    }
}

/// Per-caller-file lookups shared by the `from` and `to` passes, each loaded
/// at most once per file.
struct EvidenceCaches<'a> {
    db: &'a Database,
    symbols: HashMap<String, Arc<Vec<Symbol>>>,
    caller_indexes: HashMap<String, crate::describe::FileCallerIndex>,
    same_line_collisions: HashMap<String, HashSet<(String, u32)>>,
    imports: HashMap<String, Arc<CallerImports>>,
    outgoing: HashMap<String, Arc<Vec<(String, ReferenceKind)>>>,
    modules: Option<Arc<crate::rust_modules::RustModules>>,
}

impl<'a> EvidenceCaches<'a> {
    fn new(db: &'a Database) -> Self {
        Self {
            db,
            symbols: HashMap::new(),
            caller_indexes: HashMap::new(),
            same_line_collisions: HashMap::new(),
            imports: HashMap::new(),
            outgoing: HashMap::new(),
            modules: None,
        }
    }

    fn caller_line(
        &mut self,
        file: &str,
        caller: &str,
        line: u32,
        col: u32,
    ) -> Result<Option<u32>> {
        if !self.caller_indexes.contains_key(file) {
            let syms = self.symbols(file)?;
            let idx = crate::describe::FileCallerIndex::from_symbols(&syms);
            self.caller_indexes.insert(file.to_string(), idx);
        }
        let Some(idx) = self.caller_indexes.get(file) else {
            return Ok(None);
        };
        Ok(idx.resolve(caller, line, col).and_then(|hit| {
            if hit.same_line_collision || idx.qualified_name(&hit) != caller {
                Some(Reference::AMBIGUOUS_FROM_LINE)
            } else if hit.overloaded {
                Some(hit.line_start)
            } else {
                None
            }
        }))
    }

    fn unique_handle(&mut self, sym: &Symbol) -> Result<Option<String>> {
        let Some(handle) = sym.try_handle().map(|h| h.to_string()) else {
            return Ok(None);
        };
        if !sym.overloaded {
            return Ok(Some(handle));
        }
        if !self.same_line_collisions.contains_key(&sym.file_path) {
            let syms = self.symbols(&sym.file_path)?;
            let mut counts: HashMap<(String, u32), usize> = HashMap::new();
            for s in syms.iter() {
                if s.overloaded {
                    let q = if s.qualified_name.is_empty() {
                        s.name.clone()
                    } else {
                        s.qualified_name.clone()
                    };
                    *counts.entry((q, s.line_start)).or_insert(0) += 1;
                }
            }
            let colliding: HashSet<(String, u32)> = counts
                .into_iter()
                .filter_map(|(key, count)| (count > 1).then_some(key))
                .collect();
            self.same_line_collisions
                .insert(sym.file_path.clone(), colliding);
        }
        let q = if sym.qualified_name.is_empty() {
            sym.name.clone()
        } else {
            sym.qualified_name.clone()
        };
        let collides = self
            .same_line_collisions
            .get(&sym.file_path)
            .is_some_and(|set| set.contains(&(q, sym.line_start)));
        Ok((!collides).then_some(handle))
    }

    fn modules(&mut self, db: &Database) -> Result<Arc<crate::rust_modules::RustModules>> {
        if let Some(modules) = &self.modules {
            return Ok(Arc::clone(modules));
        }
        let modules = Arc::new(crate::rust_modules::RustModules::load(db)?);
        self.modules = Some(Arc::clone(&modules));
        Ok(modules)
    }

    fn symbols(&mut self, file: &str) -> Result<Arc<Vec<Symbol>>> {
        if let Some(cached) = self.symbols.get(file) {
            return Ok(Arc::clone(cached));
        }
        let loaded = Arc::new(self.db.symbols_for_file(file)?);
        self.symbols.insert(file.to_string(), Arc::clone(&loaded));
        Ok(loaded)
    }

    /// The import-shaped refs bundle resolution consumes.
    fn imports(&mut self, file: &str) -> Result<Arc<CallerImports>> {
        if let Some(cached) = self.imports.get(file) {
            return Ok(Arc::clone(cached));
        }
        let loaded = Arc::new(CallerImports::from(import_refs_for_file(self.db, file)?));
        self.imports.insert(file.to_string(), Arc::clone(&loaded));
        Ok(loaded)
    }

    /// Every outgoing ref of `file`, with its kind.
    fn outgoing(&mut self, file: &str) -> Result<Arc<Vec<(String, ReferenceKind)>>> {
        if let Some(cached) = self.outgoing.get(file) {
            return Ok(Arc::clone(cached));
        }
        let rows = match self.db.file_id_for_path(file)? {
            Some(id) => self.db.refs_outgoing_for_file_id(id)?,
            None => Vec::new(),
        };
        let loaded = Arc::new(rows);
        self.outgoing.insert(file.to_string(), Arc::clone(&loaded));
        Ok(loaded)
    }

    /// Evidence that `candidate` is the definition `spelling` at `caller_file`
    /// refers to, beyond being the only one with that name: a qualified
    /// spelling that matches, the caller's own file, an import edge into the
    /// symbol, an import or type reference naming its owner, a bare PHP class
    /// name, or (C/C++) an include of the header that pairs with its file
    /// (`util.h` for `util.c`). Header statics already required an indexed include path
    /// during callee resolution.
    fn has_evidence(
        &mut self,
        caller_file: &str,
        spelling: &str,
        candidate: &Symbol,
    ) -> Result<bool> {
        if is_qualified_symbol_name(spelling)
            && (candidate.qualified_name == spelling
                || spelling.contains('\\')
                    && candidate.qualified_name.eq_ignore_ascii_case(spelling))
        {
            return Ok(true);
        }
        if crate::bundle::php_global_class_name(caller_file, spelling)
            .is_some_and(|name| crate::bundle::names_php_global_class(candidate, name))
        {
            return Ok(true);
        }
        if candidate.file_path == caller_file || crate::bundle::is_header_static(candidate) {
            return Ok(true);
        }
        // Callee resolution binds a bare PHP class name only by PHP's own rule.
        if caller_file_is_php(caller_file) && crate::bundle::is_php_class_like(candidate) {
            return Ok(true);
        }
        if crate::bundle::c_abi_function_name(self.db, candidate)? == Some(spelling) {
            return Ok(true);
        }
        let imports = self.imports(caller_file)?;
        let modules = if caller_file.ends_with(".rs") {
            self.modules(self.db)?
        } else {
            Arc::new(crate::rust_modules::RustModules::default())
        };
        if modules.qualified_target(self.db, caller_file, spelling, candidate)? {
            return Ok(true);
        }
        if imports.iter().any(|imp| {
            import_ref_targets_symbol_with_modules(imp, caller_file, spelling, candidate, &modules)
        }) {
            return Ok(true);
        }
        if let Some(owner) = owner_of(&candidate.qualified_name) {
            if imports.iter().any(|imp| names_owner(imp, owner)) {
                return Ok(true);
            }
            if candidate.kind == SymbolKind::Method {
                let owner_tail = last_segment(owner);
                let outgoing = self.outgoing(caller_file)?;
                if outgoing.iter().any(|(name, kind)| {
                    matches!(
                        kind,
                        ReferenceKind::Import
                            | ReferenceKind::ImportBinding
                            | ReferenceKind::TypeHint
                            | ReferenceKind::Instantiation
                    ) && !crate::bundle::is_package_import(*kind, caller_file, name)
                        && last_segment(name) == owner_tail
                }) {
                    return Ok(true);
                }
            }
        }
        if is_c_family(caller_file) && is_c_family(&candidate.file_path) {
            let candidate_stem = file_stem(&candidate.file_path);
            let outgoing = self.outgoing(caller_file)?;
            if outgoing.iter().any(|(name, kind)| {
                *kind == ReferenceKind::Include
                    && file_stem(name.trim_matches(|c| matches!(c, '<' | '>' | '"')))
                        == candidate_stem
            }) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn caller_file_is_php(path: &str) -> bool {
    codesage_parser::detect::detect_language(std::path::Path::new(path))
        == Some(codesage_protocol::Language::Php)
}

const SEGMENT_SEPARATORS: [&str; 3] = ["::", "\\", "."];

/// `qualified` without its last segment: `App\Lib\Foo::bar` → `App\Lib\Foo`,
/// `Database::open` → `Database`; `None` for a bare name.
fn owner_of(qualified: &str) -> Option<&str> {
    SEGMENT_SEPARATORS
        .iter()
        .filter_map(|sep| qualified.rfind(sep))
        .max()
        .map(|pos| &qualified[..pos])
        .filter(|owner| !owner.is_empty())
}

/// The last segment of a qualified or path-like name.
fn last_segment(name: &str) -> &str {
    let cut = SEGMENT_SEPARATORS
        .iter()
        .map(|sep| (sep, name.rfind(sep)))
        .filter_map(|(sep, pos)| pos.map(|p| p + sep.len()))
        .chain(name.rfind('/').map(|p| p + 1))
        .max()
        .unwrap_or(0);
    &name[cut..]
}

/// An import target names `owner` when it is the owner or ends in the owner
/// at a segment boundary (`use codesage_storage::Database` for
/// `Database::open`). A namespace import (`use App\Lib;`) is an ancestor,
/// not the owner, and names nothing here.
fn names_owner(import: &str, owner: &str) -> bool {
    if import == owner {
        return true;
    }
    SEGMENT_SEPARATORS.iter().any(|sep| {
        import
            .strip_suffix(owner)
            .is_some_and(|head| head.ends_with(sep))
    })
}

fn is_c_family(path: &str) -> bool {
    matches!(
        codesage_parser::detect::detect_language(std::path::Path::new(path)),
        Some(codesage_protocol::Language::C | codesage_protocol::Language::Cpp)
    )
}

fn file_stem(path: &str) -> &str {
    let name = path.rsplit_once('/').map_or(path, |(_, name)| name);
    name.rsplit_once('.').map_or(name, |(stem, _)| stem)
}

/// The innermost definition named `caller` (as `from_symbol` stores it: the
/// qualified name, or the bare name for older rows) whose range holds `line`.
fn distinct_sorted<'a>(items: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut out: Vec<&str> = items.collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn sample_list(items: &[&str], max: usize) -> String {
    let shown = items[..items.len().min(max)].join(", ");
    if items.len() > max {
        format!("{shown}, +{} more", items.len() - max)
    } else {
        shown
    }
}

pub fn list_dependencies(db: &Database, file_path: &str) -> Result<DependencyEntry> {
    let mut out = list_dependencies_batch(db, &[file_path])?;
    Ok(out.pop().expect("batch returns one entry per input path"))
}

/// Resolve dependencies in input order, sharing one project-wide import query.
pub fn list_dependencies_batch(db: &Database, file_paths: &[&str]) -> Result<Vec<DependencyEntry>> {
    let all_refs = db.file_import_references()?;
    let indexed: HashSet<String> = db.all_file_paths()?.into_iter().collect();
    let aliases = crate::bundle::JsAliases::load(db)?;
    let mut pairs = Vec::with_capacity(all_refs.len());
    for row in &all_refs {
        let specs = aliases.effective(row.kind, &row.to_name, &row.from_file)?;
        pairs.extend(
            specs
                .iter()
                .map(|spec| (row.from_file.clone(), spec.to_string())),
        );
    }
    let modules = crate::rust_modules::RustModules::from_imports(db, &pairs)?;
    let go = if file_paths.iter().any(|path| path.ends_with(".go")) {
        crate::go_modules::GoModules::load(db, indexed.iter().map(String::as_str))?
    } else {
        crate::go_modules::GoModules::default()
    };
    let mut go_headers = crate::go_modules::GoFileHeaders::default();
    let mut symbol_imports: HashMap<String, HashSet<String>> = HashMap::new();
    let mut symbols: HashMap<String, Vec<Symbol>> = HashMap::new();
    for row in all_refs
        .iter()
        .filter(|row| row.kind == ReferenceKind::Import && is_c_family(&row.from_file))
    {
        if !symbols.contains_key(&row.to_name) {
            let mut candidates = Vec::new();
            for symbol in db.find_symbols(&row.to_name, None)? {
                if crate::bundle::reference_definition_admits(
                    db,
                    &row.from_file,
                    &row.to_name,
                    Some(row.kind),
                    &symbol,
                )? {
                    candidates.push(symbol);
                }
            }
            symbols.insert(row.to_name.clone(), candidates);
        }
        let candidates = &symbols[&row.to_name];
        for candidate in candidates {
            let exact = candidate.qualified_name == row.to_name;
            let unique_name = candidate.name == row.to_name
                && candidates.iter().all(|other| {
                    other.name != row.to_name || other.file_path == candidate.file_path
                });
            if exact || unique_name {
                symbol_imports
                    .entry(candidate.file_path.clone())
                    .or_default()
                    .insert(row.from_file.clone());
            }
        }
    }
    let probes = codesage_storage::db::PythonPackageProbes::default();
    let mut out = Vec::with_capacity(file_paths.len());
    for file_path in file_paths {
        let mut entry = db.list_file_dependencies(file_path)?;
        if entry.found {
            crate::dependencies::resolve_outgoing(
                db,
                &mut entry,
                &modules,
                &indexed,
                &probes,
                (&go, &mut go_headers),
            )?;
            resolve_path_imported_by(
                db,
                &mut entry,
                &pairs,
                &modules,
                &indexed,
                &symbol_imports,
                (&go, &mut go_headers),
            )?;
            if let Some(note) = modules.note(&entry.file_path, &entry.imported_by) {
                entry.note = Some(match entry.note.take() {
                    Some(existing) => format!("{existing} {note}"),
                    None => note.to_string(),
                });
            }
        }
        out.push(entry);
    }
    Ok(out)
}

/// Resolve path imports that cannot join against symbol names in SQL.
fn resolve_path_imported_by(
    db: &Database,
    entry: &mut DependencyEntry,
    all_refs: &[(String, String)],
    modules: &crate::rust_modules::RustModules,
    indexed: &HashSet<String>,
    symbol_imports: &HashMap<String, HashSet<String>>,
    go: (
        &crate::go_modules::GoModules,
        &mut crate::go_modules::GoFileHeaders,
    ),
) -> Result<()> {
    let (go, go_headers) = go;
    entry.imported_by.retain(|path| !is_c_family(path));
    if let Some(importers) = symbol_imports.get(&entry.file_path) {
        entry.imported_by.extend(
            importers
                .iter()
                .filter(|path| *path != &entry.file_path)
                .cloned(),
        );
    }
    let mut known: HashSet<String> = entry.imported_by.iter().cloned().collect();
    known.insert(entry.file_path.clone());
    for (from_path, to_name) in all_refs {
        if crate::python_bindings::is_python_file(db, from_path)? {
            continue;
        }
        if known.contains(from_path) {
            continue;
        }
        let loads = if from_path.ends_with(".go") {
            go.targets(from_path, to_name)
                .binary_search(&entry.file_path)
                .is_ok()
                && !go_headers.excludes(db, &entry.file_path)?
                && !go_headers.excludes(db, from_path)?
        } else {
            import_ref_targets_file_with_indexed(
                to_name,
                from_path,
                &entry.file_path,
                modules,
                indexed,
            )
        };
        if loads {
            known.insert(from_path.clone());
            entry.imported_by.push(from_path.clone());
        }
    }
    entry.imported_by.sort();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use codesage_protocol::{FileInfo, Language, Reference, ReferenceKind, SymbolKind};

    fn file(db: &Database, path: &str) -> i64 {
        db.upsert_file(&FileInfo {
            path: path.to_string(),
            language: Language::Rust,
            content_hash: path.to_string(),
            is_test: false,
        })
        .unwrap()
    }

    fn symbol(name: &str, file_path: &str) -> Symbol {
        qualified_symbol(name, name, file_path)
    }

    fn qualified_symbol(name: &str, qualified_name: &str, file_path: &str) -> Symbol {
        Symbol {
            name: name.to_string(),
            qualified_name: qualified_name.to_string(),
            kind: SymbolKind::Function,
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

    fn reference_at(
        to_name: &str,
        file_path: &str,
        from_symbol: Option<&str>,
        line: u32,
        kind: ReferenceKind,
    ) -> Reference {
        Reference {
            macro_mask: 0,
            lazy: false,
            type_checking: false,
            from_file: file_path.to_string(),
            from_symbol: from_symbol.map(str::to_string),
            to_name: to_name.to_string(),
            kind,
            line,
            col: 0,
            to: None,
            from_line: None,
            is_test: false,
        }
    }

    fn symbol_at(name: &str, file_path: &str, line_start: u32, line_end: u32) -> Symbol {
        let mut s = symbol(name, file_path);
        s.line_start = line_start;
        s.line_end = line_end;
        s
    }

    fn to_of(out: &FindReferencesResults, from_file: &str, to_name: &str) -> Option<String> {
        out.results
            .iter()
            .find(|r| r.from_file == from_file && r.to_name == to_name)
            .unwrap_or_else(|| panic!("row {from_file} -> {to_name} in {:?}", out.results))
            .to
            .clone()
    }

    fn lookup(db: &Database, name: &str) -> FindReferencesResults {
        find_references(
            db,
            &FindReferencesRequest {
                symbol_name: name.to_string(),
                kind: None,
            },
        )
        .unwrap()
    }

    /// `open` is a function in one file and a constant in another: asking
    /// for functions must not report the constant as an ambiguity.
    #[test]
    fn find_symbol_kind_filter_narrows_target_as_well_as_results() {
        let db = Database::open_in_memory().unwrap();
        let a = file(&db, "a.rs");
        let b = file(&db, "b.rs");
        db.insert_symbols(a, &[symbol("open", "a.rs")]).unwrap();
        let mut constant = symbol("open", "b.rs");
        constant.kind = SymbolKind::Constant;
        db.insert_symbols(b, &[constant]).unwrap();

        let unfiltered = find_symbol(
            &db,
            &FindSymbolRequest {
                name: "open".to_string(),
                kind: None,
            },
        )
        .unwrap();
        let target = unfiltered.target.expect("target");
        assert_eq!(unfiltered.results.len(), 2);
        assert!(target.ambiguous);

        let functions = find_symbol(
            &db,
            &FindSymbolRequest {
                name: "open".to_string(),
                kind: Some(SymbolKind::Function),
            },
        )
        .unwrap();
        let target = functions.target.expect("target");
        assert_eq!(functions.results.len(), 1);
        assert_eq!(functions.results[0].file_path, "a.rs");
        assert!(!target.ambiguous, "{target:?}");
        assert_eq!(target.candidates_total, 1);
        assert_eq!(target.handles(), ["sym:a.rs#open"]);
    }

    #[test]
    fn envelope_with_no_definition_flags_external_target() {
        let db = Database::open_in_memory().unwrap();
        let caller = file(&db, "caller.rs");
        db.insert_references(caller, &[reference("helper", "caller.rs")])
            .unwrap();

        let out = lookup(&db, "helper");
        assert_eq!(out.results.len(), 1);
        assert!(out.counts_floor);
        assert_eq!(out.definition_count, 0);
        assert!(!out.ambiguous);
        let note = out.note.expect("zero definitions must carry a note");
        assert!(note.contains("no indexed definition"), "{note}");
    }

    #[test]
    fn envelope_with_one_definition_is_unambiguous_and_silent() {
        let db = Database::open_in_memory().unwrap();
        let a = file(&db, "a.rs");
        db.insert_symbols(a, &[symbol("helper", "a.rs")]).unwrap();

        let out = lookup(&db, "helper");
        assert!(out.results.is_empty());
        assert!(out.counts_floor, "a zero must still read as a floor");
        assert_eq!(out.definition_count, 1);
        assert!(!out.ambiguous);
        assert!(out.note.is_none(), "note: {:?}", out.note);
        let json = serde_json::to_value(&out).unwrap();
        assert_eq!(json["counts_floor"], serde_json::Value::Bool(true));
        assert!(json.get("note").is_none(), "{json}");
    }

    #[test]
    fn envelope_with_same_qualified_name_in_two_files_scopes_by_file() {
        let db = Database::open_in_memory().unwrap();
        let a = file(&db, "a.rs");
        let b = file(&db, "b.rs");
        db.insert_symbols(a, &[symbol("helper", "a.rs")]).unwrap();
        db.insert_symbols(b, &[symbol("helper", "b.rs")]).unwrap();
        db.insert_references(a, &[reference("helper", "a.rs")])
            .unwrap();
        db.insert_references(b, &[reference("helper", "b.rs")])
            .unwrap();

        let out = lookup(&db, "helper");
        assert_eq!(
            out.results.len(),
            2,
            "rows are the union: {:?}",
            out.results
        );
        assert_eq!(out.definition_count, 2);
        assert!(out.ambiguous);
        let note = out.note.expect("ambiguous lookup must carry a note");
        assert!(
            note.starts_with("2 definitions share the name 'helper'"),
            "{note}"
        );
        assert!(note.contains("find_symbol"), "{note}");
        assert!(note.contains("impact_analysis"), "{note}");
        assert!(note.contains("indistinguishable"), "{note}");
        assert!(note.contains("a.rs, b.rs"), "{note}");
        assert!(!note.contains("qualified name ("), "{note}");
    }

    #[test]
    fn envelope_with_two_distinct_qualified_names_lists_them() {
        let db = Database::open_in_memory().unwrap();
        let a = file(&db, "a.rs");
        let b = file(&db, "b.rs");
        db.insert_symbols(a, &[qualified_symbol("helper", "alpha::helper", "a.rs")])
            .unwrap();
        db.insert_symbols(b, &[qualified_symbol("helper", "beta::helper", "b.rs")])
            .unwrap();

        let out = lookup(&db, "helper");
        assert_eq!(out.definition_count, 2);
        assert!(out.ambiguous);
        let note = out.note.expect("ambiguous lookup must carry a note");
        assert!(note.contains("impact_analysis"), "{note}");
        assert!(note.contains("alpha::helper, beta::helper"), "{note}");
        assert!(!note.contains("indistinguishable"), "{note}");
    }

    #[test]
    fn envelope_with_one_bare_and_one_qualified_name_scopes_by_file() {
        let db = Database::open_in_memory().unwrap();
        let a = file(&db, "a.rs");
        let b = file(&db, "b.rs");
        db.insert_symbols(a, &[symbol("helper", "a.rs")]).unwrap();
        db.insert_symbols(b, &[qualified_symbol("helper", "beta::helper", "b.rs")])
            .unwrap();

        let out = lookup(&db, "helper");
        assert_eq!(out.definition_count, 2);
        assert!(out.ambiguous);
        let note = out.note.expect("ambiguous lookup must carry a note");
        assert!(
            note.contains("not every definition carries the one qualified name among them"),
            "{note}"
        );
        assert!(!note.contains("indistinguishable"), "{note}");
        assert!(note.contains("a.rs, b.rs"), "{note}");
        assert!(!note.contains("qualified name ("), "{note}");
        // A qualified name only one of them carries cannot scope the set;
        // a handle per definition can, which is what the note offers.
        assert!(
            note.ends_with("Scope impact_analysis to one with its handle: sym:a.rs#helper, sym:b.rs#beta::helper."),
            "{note}"
        );
    }

    #[test]
    fn envelope_with_two_qualified_and_one_bare_counts_the_bare_one() {
        let db = Database::open_in_memory().unwrap();
        let a = file(&db, "a.rs");
        let b = file(&db, "b.rs");
        let c = file(&db, "c.rs");
        db.insert_symbols(a, &[qualified_symbol("build", "Foo::build", "a.rs")])
            .unwrap();
        db.insert_symbols(b, &[qualified_symbol("build", "Bar::build", "b.rs")])
            .unwrap();
        db.insert_symbols(c, &[symbol("build", "c.rs")]).unwrap();

        let out = lookup(&db, "build");
        assert_eq!(out.definition_count, 3);
        let note = out.note.expect("ambiguous lookup must carry a note");
        assert!(note.contains("Bar::build, Foo::build"), "{note}");
        assert!(
            note.contains("1 of them carry only the bare name"),
            "{note}"
        );
    }

    /// Two same-named definitions in different files force real resolution
    /// for every caller file; past the pair cap, rows keep no `to` and the
    /// envelope says so.
    #[test]
    fn to_resolution_caps_distinct_pairs_and_discloses_it() {
        let db = Database::open_in_memory().unwrap();
        let a = file(&db, "def_a.rs");
        let b = file(&db, "def_b.rs");
        db.insert_symbols(a, &[symbol("target", "def_a.rs")])
            .unwrap();
        db.insert_symbols(b, &[symbol("target", "def_b.rs")])
            .unwrap();
        let callers = MAX_TO_RESOLUTION_PAIRS + 3;
        for i in 0..callers {
            let path = format!("caller_{i:03}.rs");
            let id = file(&db, &path);
            db.insert_references(id, &[reference("target", &path)])
                .unwrap();
        }

        // The default wall-clock budget can stop resolution first on a loaded test runner.
        let out = find_references_with_budget(
            &db,
            &FindReferencesRequest {
                symbol_name: "target".to_string(),
                kind: None,
            },
            Duration::from_secs(3600),
        )
        .unwrap();
        assert_eq!(out.results.len(), callers);
        assert_eq!(
            out.to_resolution,
            Some(ToResolution {
                resolved_pairs: MAX_TO_RESOLUTION_PAIRS,
                capped: true,
            })
        );
        let json = serde_json::to_value(&out).unwrap();
        assert_eq!(json["to_resolution"]["capped"], true, "{json}");
    }

    #[test]
    fn to_resolution_is_silent_under_the_cap() {
        let db = Database::open_in_memory().unwrap();
        let a = file(&db, "def_a.rs");
        let b = file(&db, "def_b.rs");
        db.insert_symbols(a, &[symbol("target", "def_a.rs")])
            .unwrap();
        db.insert_symbols(b, &[symbol("target", "def_b.rs")])
            .unwrap();
        for i in 0..3 {
            let path = format!("caller_{i}.rs");
            let id = file(&db, &path);
            db.insert_references(id, &[reference("target", &path)])
                .unwrap();
        }

        let out = lookup(&db, "target");
        assert_eq!(out.results.len(), 3);
        assert_eq!(out.to_resolution, None);
        let json = serde_json::to_value(&out).unwrap();
        assert!(json.get("to_resolution").is_none(), "{json}");
    }

    /// One definition in the caller's own file resolves without a
    /// resolution pass at all.
    #[test]
    fn same_file_sole_definition_resolves_to_without_pairs() {
        let db = Database::open_in_memory().unwrap();
        let a = file(&db, "a.rs");
        db.insert_symbols(a, &[symbol("helper", "a.rs")]).unwrap();
        db.insert_references(a, &[reference("helper", "a.rs")])
            .unwrap();

        let out = lookup(&db, "helper");
        assert_eq!(out.results[0].to.as_deref(), Some("sym:a.rs#helper"));
        assert_eq!(out.to_resolution, None);
    }

    /// The same-file shortcut applies only when the spelling names the sole
    /// definition as it is defined: `String::newy` is not `newy`.
    #[test]
    fn same_file_shortcut_requires_the_spelling_to_name_the_definition() {
        let db = Database::open_in_memory().unwrap();
        let e = file(&db, "src/e.rs");
        db.insert_symbols(e, &[symbol("newy", "src/e.rs")]).unwrap();
        db.insert_references(
            e,
            &[
                reference_at("String::newy", "src/e.rs", None, 5, ReferenceKind::Call),
                reference_at("newy", "src/e.rs", None, 6, ReferenceKind::Call),
            ],
        )
        .unwrap();

        let out = lookup(&db, "newy");
        assert_eq!(out.definition_count, 1);
        assert_eq!(to_of(&out, "src/e.rs", "String::newy"), None);
        assert_eq!(
            to_of(&out, "src/e.rs", "newy").as_deref(),
            Some("sym:src/e.rs#newy")
        );
    }

    /// A lone candidate is not evidence: `spawn` from a file that does not
    /// import it, or spelled `tokio::spawn`, stays unresolved; the caller's
    /// own file and an import edge resolve it.
    #[test]
    fn to_requires_qualified_same_file_or_import_evidence() {
        let db = Database::open_in_memory().unwrap();
        let util = file(&db, "src/util.rs");
        let a = file(&db, "src/a.rs");
        let b = file(&db, "src/b.rs");
        let c = file(&db, "src/c.rs");
        db.insert_symbols(util, &[symbol("spawn", "src/util.rs")])
            .unwrap();
        db.insert_references(
            util,
            &[reference_at(
                "spawn",
                "src/util.rs",
                None,
                9,
                ReferenceKind::Call,
            )],
        )
        .unwrap();
        db.insert_references(
            a,
            &[reference_at(
                "spawn",
                "src/a.rs",
                None,
                3,
                ReferenceKind::Call,
            )],
        )
        .unwrap();
        db.insert_references(
            b,
            &[reference_at(
                "tokio::spawn",
                "src/b.rs",
                None,
                3,
                ReferenceKind::Call,
            )],
        )
        .unwrap();
        db.insert_references(
            c,
            &[
                reference_at(
                    "crate::util::spawn",
                    "src/c.rs",
                    None,
                    1,
                    ReferenceKind::Import,
                ),
                reference_at("spawn", "src/c.rs", None, 4, ReferenceKind::Call),
            ],
        )
        .unwrap();

        let out = lookup(&db, "spawn");
        assert_eq!(out.definition_count, 1);
        assert_eq!(
            to_of(&out, "src/a.rs", "spawn"),
            None,
            "no import, no evidence"
        );
        assert_eq!(
            to_of(&out, "src/b.rs", "tokio::spawn"),
            None,
            "other namespace"
        );
        assert_eq!(
            to_of(&out, "src/util.rs", "spawn").as_deref(),
            Some("sym:src/util.rs#spawn"),
            "same file"
        );
        assert_eq!(
            to_of(&out, "src/c.rs", "spawn").as_deref(),
            Some("sym:src/util.rs#spawn"),
            "imported"
        );
        assert_eq!(out.to_resolution, None);
    }

    fn method_symbol(name: &str, qualified_name: &str, file_path: &str) -> Symbol {
        let mut s = qualified_symbol(name, qualified_name, file_path);
        s.kind = SymbolKind::Method;
        s
    }

    /// PHP: `use App\Lib\Foo;` names the owner of `App\Lib\Foo\phpbar`, so
    /// a call spelled by the bare method name resolves from that file only.
    #[test]
    fn owner_import_resolves_a_method_of_the_imported_class() {
        let db = Database::open_in_memory().unwrap();
        let foo = file(&db, "src/Lib/Foo.php");
        let ctl = file(&db, "src/Ctl.php");
        let stranger = file(&db, "src/Other.php");
        db.insert_symbols(
            foo,
            &[method_symbol(
                "phpbar",
                "App\\Lib\\Foo\\phpbar",
                "src/Lib/Foo.php",
            )],
        )
        .unwrap();
        db.insert_references(
            ctl,
            &[
                reference_at(
                    "App\\Lib\\Foo",
                    "src/Ctl.php",
                    None,
                    3,
                    ReferenceKind::Import,
                ),
                reference_at("phpbar", "src/Ctl.php", None, 9, ReferenceKind::Call),
            ],
        )
        .unwrap();
        db.insert_references(
            stranger,
            &[reference_at(
                "phpbar",
                "src/Other.php",
                None,
                9,
                ReferenceKind::Call,
            )],
        )
        .unwrap();
        let namespace_only = file(&db, "src/Ns.php");
        db.insert_references(
            namespace_only,
            &[
                reference_at("App\\Lib", "src/Ns.php", None, 3, ReferenceKind::Import),
                reference_at("phpbar", "src/Ns.php", None, 9, ReferenceKind::Call),
            ],
        )
        .unwrap();

        let out = lookup(&db, "phpbar");
        assert_eq!(
            to_of(&out, "src/Ns.php", "phpbar"),
            None,
            "`use App\\Lib;` is an ancestor namespace, not the owner"
        );
        assert_eq!(
            to_of(&out, "src/Ctl.php", "phpbar").as_deref(),
            Some("sym:src/Lib/Foo.php#App\\Lib\\Foo\\phpbar")
        );
        assert_eq!(
            to_of(&out, "src/Other.php", "phpbar"),
            None,
            "no import names the owner"
        );
    }

    /// C: `#include "util.h"` pairs with `util.c`; an unrelated include is
    /// not evidence.
    #[test]
    fn include_stem_resolves_c_definitions() {
        let db = Database::open_in_memory().unwrap();
        let util = file(&db, "src/util.c");
        let a = file(&db, "src/a.c");
        let c = file(&db, "src/c.c");
        db.insert_symbols(util, &[symbol("do_work", "src/util.c")])
            .unwrap();
        db.insert_references(
            a,
            &[
                reference_at("util.h", "src/a.c", None, 1, ReferenceKind::Include),
                reference_at("do_work", "src/a.c", None, 7, ReferenceKind::Call),
            ],
        )
        .unwrap();
        db.insert_references(
            c,
            &[
                reference_at("<stdio.h>", "src/c.c", None, 1, ReferenceKind::Include),
                reference_at("do_work", "src/c.c", None, 7, ReferenceKind::Call),
            ],
        )
        .unwrap();

        let out = lookup(&db, "do_work");
        assert_eq!(
            to_of(&out, "src/a.c", "do_work").as_deref(),
            Some("sym:src/util.c#do_work")
        );
        assert_eq!(to_of(&out, "src/c.c", "do_work"), None, "unrelated include");
    }

    /// Rust: `use codesage_storage::Database;` or a `Database` type hint
    /// vouches for `db.upsert_file()` resolving to `Database::upsert_file`;
    /// `String::new` and a bare `new` without owner evidence stay unresolved.
    #[test]
    fn owner_tail_and_type_reference_resolve_cross_file_methods() {
        let db = Database::open_in_memory().unwrap();
        let storage = file(&db, "crates/storage/src/db/mod.rs");
        let importer = file(&db, "crates/graph/src/x.rs");
        let hinted = file(&db, "crates/graph/src/y.rs");
        let stranger = file(&db, "crates/graph/src/z.rs");
        db.insert_symbols(
            storage,
            &[
                method_symbol(
                    "upsert_file",
                    "Database::upsert_file",
                    "crates/storage/src/db/mod.rs",
                ),
                method_symbol("new", "OverviewCache::new", "crates/storage/src/db/mod.rs"),
            ],
        )
        .unwrap();
        db.insert_references(
            importer,
            &[
                reference_at(
                    "codesage_storage::Database",
                    "crates/graph/src/x.rs",
                    None,
                    1,
                    ReferenceKind::Import,
                ),
                reference_at(
                    "upsert_file",
                    "crates/graph/src/x.rs",
                    None,
                    8,
                    ReferenceKind::Call,
                ),
                reference_at(
                    "String::new",
                    "crates/graph/src/x.rs",
                    None,
                    9,
                    ReferenceKind::Call,
                ),
                reference_at(
                    "new",
                    "crates/graph/src/x.rs",
                    None,
                    10,
                    ReferenceKind::Call,
                ),
            ],
        )
        .unwrap();
        db.insert_references(
            hinted,
            &[
                reference_at(
                    "Database",
                    "crates/graph/src/y.rs",
                    None,
                    2,
                    ReferenceKind::TypeHint,
                ),
                reference_at(
                    "upsert_file",
                    "crates/graph/src/y.rs",
                    None,
                    8,
                    ReferenceKind::Call,
                ),
            ],
        )
        .unwrap();
        db.insert_references(
            stranger,
            &[reference_at(
                "upsert_file",
                "crates/graph/src/z.rs",
                None,
                8,
                ReferenceKind::Call,
            )],
        )
        .unwrap();

        let out = lookup(&db, "upsert_file");
        let expected = Some("sym:crates/storage/src/db/mod.rs#Database::upsert_file");
        assert_eq!(
            to_of(&out, "crates/graph/src/x.rs", "upsert_file").as_deref(),
            expected
        );
        assert_eq!(
            to_of(&out, "crates/graph/src/y.rs", "upsert_file").as_deref(),
            expected
        );
        assert_eq!(to_of(&out, "crates/graph/src/z.rs", "upsert_file"), None);

        let out = lookup(&db, "new");
        assert_eq!(to_of(&out, "crates/graph/src/x.rs", "String::new"), None);
        assert_eq!(to_of(&out, "crates/graph/src/x.rs", "new"), None);
    }

    #[test]
    fn owner_helpers_split_on_language_separators() {
        assert_eq!(owner_of("App\\Lib\\Foo::bar"), Some("App\\Lib\\Foo"));
        assert_eq!(owner_of("Database::open"), Some("Database"));
        assert_eq!(owner_of("pkg.Class.method"), Some("pkg.Class"));
        assert_eq!(owner_of("bare"), None);
        assert_eq!(last_segment("codesage_storage::Database"), "Database");
        assert_eq!(last_segment("App\\Lib\\Foo"), "Foo");
        assert_eq!(last_segment("pkg.Class"), "Class");
        assert!(names_owner("codesage_storage::Database", "Database"));
        assert!(
            !names_owner("App\\Lib", "App\\Lib\\Foo"),
            "a namespace import is an ancestor, not the owner"
        );
        assert!(!names_owner("App\\Library", "App\\Lib\\Foo"));
        assert!(names_owner("App\\Lib\\Foo", "App\\Lib\\Foo"));
        assert!(!names_owner("tokio", "OverviewCache"));
        assert_eq!(file_stem("src/util.c"), "util");
        assert_eq!(file_stem("util.h"), "util");
    }

    /// `from` handles are computed for every row before the `to` budget is
    /// consulted, so an exhausted budget caps `to` without dropping `@line`.
    #[test]
    fn from_line_survives_an_exhausted_to_budget() {
        let db = Database::open_in_memory().unwrap();
        let a = file(&db, "a.cpp");
        let b = file(&db, "b.cpp");
        let c = file(&db, "c.cpp");
        db.insert_symbols(
            a,
            &[
                symbol_at("run", "a.cpp", 1, 5),
                symbol_at("run", "a.cpp", 10, 15),
            ],
        )
        .unwrap();
        db.insert_symbols(b, &[symbol("helper", "b.cpp")]).unwrap();
        db.insert_symbols(c, &[symbol("helper", "c.cpp")]).unwrap();
        db.insert_references(
            a,
            &[
                reference_at("helper", "a.cpp", Some("run"), 3, ReferenceKind::Call),
                reference_at("helper", "a.cpp", Some("run"), 12, ReferenceKind::Call),
            ],
        )
        .unwrap();

        let out = find_references_with_budget(
            &db,
            &FindReferencesRequest {
                symbol_name: "helper".to_string(),
                kind: None,
            },
            Duration::ZERO,
        )
        .unwrap();
        assert_eq!(
            out.to_resolution,
            Some(ToResolution {
                resolved_pairs: 0,
                capped: true,
            })
        );
        let mut froms: Vec<String> = out
            .results
            .iter()
            .map(|r| r.from_handle().unwrap().to_string())
            .collect();
        froms.sort();
        assert_eq!(froms, ["sym:a.cpp#run@1", "sym:a.cpp#run@10"]);
        assert!(out.results.iter().all(|r| r.to.is_none()));
    }

    /// A zero-definition query resolves nothing and must not claim a cap.
    #[test]
    fn no_definitions_means_no_to_resolution_envelope() {
        let db = Database::open_in_memory().unwrap();
        let caller = file(&db, "caller.rs");
        db.insert_references(caller, &[reference("helper", "caller.rs")])
            .unwrap();
        let out = find_references_with_budget(
            &db,
            &FindReferencesRequest {
                symbol_name: "helper".to_string(),
                kind: None,
            },
            Duration::ZERO,
        )
        .unwrap();
        assert_eq!(out.to_resolution, None);
    }

    #[test]
    fn list_dependencies_omits_handle_for_paths_outside_the_repository() {
        let db = Database::open_in_memory().unwrap();
        for hostile in ["../../../etc/passwd", "/etc/passwd"] {
            let entry = list_dependencies(&db, hostile).unwrap();
            assert!(!entry.found);
            assert_eq!(entry.handle, "");
            let json = serde_json::to_value(&entry).unwrap();
            assert!(json.get("handle").is_none(), "{json}");
        }
    }

    #[test]
    fn sample_list_counts_the_overflow() {
        let items = ["a", "b", "c", "d", "e", "f", "g"];
        assert_eq!(sample_list(&items, 5), "a, b, c, d, e, +2 more");
        assert_eq!(sample_list(&items[..2], 5), "a, b");
    }

    #[test]
    fn find_references_ambiguity_note_omits_unparseable_handles() {
        let db = Database::open_in_memory().unwrap();
        let bad1 = file(&db, "src/bad1\\legacy.rs");
        let bad2 = file(&db, "src/bad2\\legacy.rs");
        db.insert_symbols(bad1, &[symbol("dup", "src/bad1\\legacy.rs")])
            .unwrap();
        db.insert_symbols(bad2, &[symbol("dup", "src/bad2\\legacy.rs")])
            .unwrap();

        let all_bad = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "dup".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert!(all_bad.ambiguous);
        let note_all_bad = all_bad.note.as_deref().unwrap_or_default();
        assert!(
            !note_all_bad.contains("Scope impact_analysis to one with its handle"),
            "ambiguity note must not recommend unparseable handles: {note_all_bad}"
        );
        assert!(!note_all_bad.contains("sym:src/bad1"), "{note_all_bad}");

        let ok = file(&db, "src/ok.rs");
        db.insert_symbols(ok, &[symbol("dup", "src/ok.rs")])
            .unwrap();
        let mixed = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "dup".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert!(mixed.ambiguous);
        let note_mixed = mixed.note.as_deref().unwrap_or_default();
        assert!(
            note_mixed.contains("Scope impact_analysis to one with its handle: sym:src/ok.rs#dup."),
            "ambiguity note must list only usable handles: {note_mixed}"
        );
        assert!(!note_mixed.contains("sym:src/bad"), "{note_mixed}");
    }

    #[test]
    fn find_references_retains_rust_alias_rows_for_legacy_targets_without_handle() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join(".codesage")).unwrap();
        std::fs::create_dir_all(root.join("caller/src")).unwrap();
        std::fs::create_dir_all(root.join("bad\\crate/src")).unwrap();
        std::fs::write(
            root.join("Cargo.toml"),
            "[workspace]\nmembers = [\"caller\", \"bad\\\\crate\"]\n",
        )
        .unwrap();
        std::fs::write(
            root.join("bad\\crate/Cargo.toml"),
            "[package]\nname = \"legacy_crate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        let legacy_src = "pub fn legacy_fn() {}\n";
        std::fs::write(root.join("bad\\crate/src/lib.rs"), legacy_src).unwrap();
        std::fs::write(
            root.join("caller/Cargo.toml"),
            "[package]\nname = \"caller\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nlegacy_crate = { path = \"../bad\\\\crate\" }\n",
        )
        .unwrap();
        let caller_src =
            "use legacy_crate::legacy_fn as aliased_fn;\npub fn caller() {\n    aliased_fn();\n}\n";
        std::fs::write(root.join("caller/src/lib.rs"), caller_src).unwrap();

        let db = Database::open(&root.join(".codesage/index.db")).unwrap();
        crate::full_index(root, &db, &[], false).unwrap();
        let legacy_path = "bad\\crate/src/lib.rs";
        let caller_path = "caller/src/lib.rs";
        let legacy_id = db
            .upsert_file(&FileInfo {
                path: legacy_path.to_string(),
                language: Language::Rust,
                content_hash: codesage_parser::discover::content_hash(legacy_src.as_bytes()),
                is_test: false,
            })
            .unwrap();
        let mut legacy_sym = symbol("legacy_fn", legacy_path);
        legacy_sym.visibility = Some(codesage_protocol::Visibility::Public);
        db.insert_symbols(legacy_id, &[legacy_sym]).unwrap();

        let out = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "legacy_fn".to_string(),
                kind: None,
            },
        )
        .unwrap();
        let aliased_call = out
            .results
            .iter()
            .find(|r| r.to_name == "aliased_fn" && r.kind == ReferenceKind::Call)
            .unwrap_or_else(|| {
                panic!(
                    "resolved Rust alias row for legacy target must be retained; got results={:?}",
                    out.results
                )
            });
        assert_eq!(aliased_call.from_file, caller_path);
        assert_eq!(
            aliased_call.to, None,
            "unparseable legacy target handle must be omitted from serialized `to`"
        );
    }

    #[test]
    fn find_references_ambiguity_note_omits_colliding_same_line_handles() {
        let db = Database::open_in_memory().unwrap();
        let file_id = file(&db, "src/overloads.cpp");
        let make_ov = |name: &str, line: u32, col: u32| {
            let mut s = symbol_at(name, "src/overloads.cpp", line, line);
            s.col_start = col;
            s.col_end = col + 10;
            s.overloaded = true;
            s
        };
        db.insert_symbols(
            file_id,
            &[
                make_ov("same_line_fn", 1, 0),
                make_ov("same_line_fn", 1, 20),
                make_ov("mixed_fn", 2, 0),
                make_ov("mixed_fn", 2, 20),
                make_ov("mixed_fn", 8, 0),
            ],
        )
        .unwrap();

        let all_same = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "same_line_fn".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert!(all_same.ambiguous);
        let note = all_same.note.as_deref().unwrap_or_default();
        assert!(
            !note.contains("Scope impact_analysis to one with its handle"),
            "ambiguity note must not advertise colliding same-line @1 handle: {note}"
        );

        let mixed = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "mixed_fn".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert!(mixed.ambiguous);
        let mixed_note = mixed.note.as_deref().unwrap_or_default();
        assert!(
            mixed_note.contains("sym:src/overloads.cpp#mixed_fn@8"),
            "ambiguity note must retain unique @8 handle: {mixed_note}"
        );
        assert!(
            !mixed_note.contains("mixed_fn@2"),
            "ambiguity note must omit colliding @2 handle: {mixed_note}"
        );

        // Rust same-line function + macro pair: a normal call resolves only to the
        // function, but `row.to` must omit the colliding `@1` handle.
        let rust_file = file(&db, "src/fn_macro_pair.rs");
        let mut fn_sym = symbol_at("pair_sym", "src/fn_macro_pair.rs", 1, 1);
        fn_sym.kind = SymbolKind::Function;
        fn_sym.col_start = 0;
        fn_sym.col_end = 15;
        fn_sym.overloaded = true;
        let mut mac_sym = symbol_at("pair_sym", "src/fn_macro_pair.rs", 1, 1);
        mac_sym.kind = SymbolKind::Macro;
        mac_sym.col_start = 17;
        mac_sym.col_end = 40;
        mac_sym.overloaded = true;
        db.insert_symbols(rust_file, &[fn_sym, mac_sym]).unwrap();
        db.insert_references(
            rust_file,
            &[reference_at(
                "pair_sym",
                "src/fn_macro_pair.rs",
                None,
                4,
                ReferenceKind::Call,
            )],
        )
        .unwrap();
        let pair_refs = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "pair_sym".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(pair_refs.results.len(), 1);
        assert_eq!(
            pair_refs.results[0].to, None,
            "colliding same-line fn/macro @1 handle must be omitted from find_references.to: {:?}",
            pair_refs.results[0]
        );

        // Same-file shortcut (`mod dual; fn dual() { dual(); }`): `mod dual;` is excluded from
        // `definitions` so `sole_definition` hits the same-file shortcut, yet `row.to` must
        // still omit the colliding `#dual@1` handle.
        let dual_file = file(&db, "src/dual_mod_fn.rs");
        let mut mod_decl = symbol_at("dual", "src/dual_mod_fn.rs", 1, 1);
        mod_decl.kind = SymbolKind::Module;
        mod_decl.col_start = 0;
        mod_decl.col_end = 9;
        mod_decl.overloaded = true;
        let mut dual_fn = symbol_at("dual", "src/dual_mod_fn.rs", 1, 1);
        dual_fn.kind = SymbolKind::Function;
        dual_fn.col_start = 10;
        dual_fn.col_end = 30;
        dual_fn.overloaded = true;
        db.insert_symbols(dual_file, &[mod_decl, dual_fn]).unwrap();
        db.insert_references(
            dual_file,
            &[Reference {
                col: 21,
                ..reference_at(
                    "dual",
                    "src/dual_mod_fn.rs",
                    Some("dual"),
                    1,
                    ReferenceKind::Call,
                )
            }],
        )
        .unwrap();
        let dual_refs = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "dual".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(dual_refs.results.len(), 1);
        assert_eq!(
            dual_refs.results[0].to, None,
            "same-file shortcut must omit colliding mod/fn @1 handle from `to`: {:?}",
            dual_refs.results[0]
        );
        assert_eq!(
            dual_refs.results[0].from_handle(),
            None,
            "colliding same-line caller handle must be omitted from `from`: {:?}",
            dual_refs.results[0]
        );
        let wire = serde_json::to_value(&dual_refs.results[0]).unwrap();
        assert!(
            wire.get("from").is_none(),
            "wire JSON must omit `from`: {wire}"
        );
        assert!(wire.get("to").is_none(), "wire JSON must omit `to`: {wire}");
        assert_eq!(wire["from_symbol"], "dual");

        // Nested same-line callers (`fn run() { fn run() { sink(); }sink(); }`) must omit
        // the colliding `#run@1` handle from `from` for both calls.
        let nested_file = file(&db, "src/nested_refs.rs");
        let mut outer_run = symbol_at("run", "src/nested_refs.rs", 1, 1);
        outer_run.col_start = 0;
        outer_run.col_end = 41;
        outer_run.overloaded = true;
        let mut inner_run = symbol_at("run", "src/nested_refs.rs", 1, 1);
        inner_run.col_start = 11;
        inner_run.col_end = 33;
        inner_run.overloaded = true;
        let sink_fn = symbol_at("nested_ref_sink", "src/nested_refs.rs", 3, 5);
        db.insert_symbols(nested_file, &[outer_run, inner_run, sink_fn])
            .unwrap();
        db.insert_references(
            nested_file,
            &[
                Reference {
                    col: 22,
                    ..reference_at(
                        "nested_ref_sink",
                        "src/nested_refs.rs",
                        Some("run"),
                        1,
                        ReferenceKind::Call,
                    )
                },
                Reference {
                    col: 33,
                    ..reference_at(
                        "nested_ref_sink",
                        "src/nested_refs.rs",
                        Some("run"),
                        1,
                        ReferenceKind::Call,
                    )
                },
            ],
        )
        .unwrap();
        let nested_refs = find_references(
            &db,
            &FindReferencesRequest {
                symbol_name: "nested_ref_sink".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(nested_refs.results.len(), 2);
        for row in &nested_refs.results {
            assert_eq!(
                row.from_handle(),
                None,
                "colliding #run@1 must be omitted: {row:?}"
            );
            let row_json = serde_json::to_value(row).unwrap();
            assert!(row_json.get("from").is_none(), "{row_json}");
            assert_eq!(row_json["from_symbol"], "run");
        }

        // `find_symbol` must omit colliding same-line `@1` handles from BOTH
        // `target.resolved[0]` AND `results[0]` when `mod solo; fn solo() {}`
        // share line 1, across bare-name, `path:line`, and kind-filtered handle queries.
        let solo_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/solo.rs".to_string(),
                language: codesage_protocol::Language::Rust,
                content_hash: "h_solo_find".to_string(),
                is_test: false,
            })
            .unwrap();
        let mut solo_mod = symbol("solo", "src/solo.rs");
        solo_mod.kind = SymbolKind::Module;
        solo_mod.line_start = 1;
        solo_mod.line_end = 1;
        solo_mod.col_start = 0;
        solo_mod.col_end = 9;
        let mut solo_fn = symbol("solo", "src/solo.rs");
        solo_fn.kind = SymbolKind::Function;
        solo_fn.line_start = 1;
        solo_fn.line_end = 1;
        solo_fn.col_start = 10;
        solo_fn.col_end = 25;
        db.insert_symbols(solo_file, &[solo_mod, solo_fn]).unwrap();
        for (query, kind) in [
            ("solo", None),
            ("src/solo.rs:1", None),
            ("sym:src/solo.rs#solo@1", Some(SymbolKind::Function)),
        ] {
            let found = find_symbol(
                &db,
                &FindSymbolRequest {
                    name: query.to_string(),
                    kind,
                },
            )
            .unwrap();
            assert_eq!(found.results.len(), 1, "{query} must return fn solo");
            assert_eq!(found.results[0].kind, SymbolKind::Function);
            assert_eq!(
                found.results[0].try_handle(),
                None,
                "{query} result must suppress colliding @1 handle"
            );
            let json = serde_json::to_value(&found).unwrap();
            assert!(
                json["results"][0].get("handle").is_none(),
                "{query} results[0] JSON must omit colliding handle: {json}"
            );
            assert!(
                json["target"]["resolved"][0].get("handle").is_none(),
                "{query} target.resolved[0] JSON must omit colliding handle: {json}"
            );
        }

        // Bare-name lookup of a C frameless definition (`name = "flf_fn"`,
        // `qualified_name = "zflf_flf_fn_0"`) must derive BOTH `overloaded` and
        // `same_line_overload` from the full file so a sibling `struct zflf_flf_fn_0`
        // (different `name`, same `qualified_name`) is never missed:
        // - on different lines: emits disambiguating `@line` handle;
        // - on the same line: omits the ambiguous handle from BOTH target and results.
        let c_diff_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/c_diff.c".to_string(),
                language: codesage_protocol::Language::C,
                content_hash: "h_c_diff".to_string(),
                is_test: false,
            })
            .unwrap();
        let mut c_fn_diff = symbol("flf_diff", "src/c_diff.c");
        c_fn_diff.qualified_name = "zflf_flf_diff_0".to_string();
        c_fn_diff.kind = SymbolKind::Function;
        c_fn_diff.line_start = 10;
        c_fn_diff.line_end = 15;
        let mut c_struct_diff = symbol("zflf_flf_diff_0", "src/c_diff.c");
        c_struct_diff.qualified_name = "zflf_flf_diff_0".to_string();
        c_struct_diff.kind = SymbolKind::Struct;
        c_struct_diff.line_start = 2;
        c_struct_diff.line_end = 4;
        db.insert_symbols(c_diff_file, &[c_struct_diff, c_fn_diff])
            .unwrap();

        let diff_found = find_symbol(
            &db,
            &FindSymbolRequest {
                name: "flf_diff".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(diff_found.results.len(), 1);
        assert!(diff_found.results[0].overloaded);
        assert!(!diff_found.results[0].same_line_overload);
        let diff_json = serde_json::to_value(&diff_found).unwrap();
        assert_eq!(
            diff_json["results"][0]["handle"],
            "sym:src/c_diff.c#zflf_flf_diff_0@10"
        );
        assert_eq!(
            diff_json["target"]["resolved"][0]["handle"],
            "sym:src/c_diff.c#zflf_flf_diff_0@10"
        );

        let c_same_file = db
            .upsert_file(&codesage_protocol::FileInfo {
                path: "src/c_same.c".to_string(),
                language: codesage_protocol::Language::C,
                content_hash: "h_c_same".to_string(),
                is_test: false,
            })
            .unwrap();
        let mut c_fn_same = symbol("flf_same", "src/c_same.c");
        c_fn_same.qualified_name = "zflf_flf_same_0".to_string();
        c_fn_same.kind = SymbolKind::Function;
        c_fn_same.line_start = 10;
        c_fn_same.line_end = 10;
        let mut c_struct_same = symbol("zflf_flf_same_0", "src/c_same.c");
        c_struct_same.qualified_name = "zflf_flf_same_0".to_string();
        c_struct_same.kind = SymbolKind::Struct;
        c_struct_same.line_start = 10;
        c_struct_same.line_end = 10;
        db.insert_symbols(c_same_file, &[c_struct_same, c_fn_same])
            .unwrap();

        let same_found = find_symbol(
            &db,
            &FindSymbolRequest {
                name: "flf_same".to_string(),
                kind: None,
            },
        )
        .unwrap();
        assert_eq!(same_found.results.len(), 1);
        assert!(same_found.results[0].overloaded);
        assert!(same_found.results[0].same_line_overload);
        let same_json = serde_json::to_value(&same_found).unwrap();
        assert!(
            same_json["results"][0].get("handle").is_none(),
            "same-line C frameless/struct collision must omit handle from results[0]: {same_json}"
        );
        assert!(
            same_json["target"]["resolved"][0].get("handle").is_none(),
            "same-line C frameless/struct collision must omit handle from target: {same_json}"
        );
    }

    type BeforeHandlesHook = Box<dyn FnMut(&Database)>;

    thread_local! {
        static BEFORE_HANDLES: std::cell::RefCell<Option<BeforeHandlesHook>> =
            const { std::cell::RefCell::new(None) };
    }

    pub(super) fn before_handle_pass(db: &Database) {
        BEFORE_HANDLES.with(|hook| {
            if let Some(callback) = hook.borrow_mut().as_mut() {
                callback(db);
            }
        });
    }

    struct ResetBeforeHandles;
    impl Drop for ResetBeforeHandles {
        fn drop(&mut self) {
            BEFORE_HANDLES.with(|hook| {
                *hook.borrow_mut() = None;
            });
        }
    }

    #[test]
    fn find_references_pins_read_snapshot_and_python_memo_scope() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join("mod_a.py"), "def helper():\n    return 1\n").unwrap();
        std::fs::write(root.join("mod_b.py"), "def helper():\n    return 2\n").unwrap();
        std::fs::write(
            root.join("app.py"),
            "from mod_a import helper\n\ndef run():\n    return helper()\n",
        )
        .unwrap();
        std::fs::create_dir_all(root.join(".codesage")).unwrap();
        let db_path = root.join(".codesage/index.db");
        let writer = Database::open(&db_path).unwrap();
        crate::index::full_index(root, &writer, &[], false).unwrap();
        let reader = Database::open_read_only(&db_path).unwrap();

        let observed = std::sync::Arc::new(std::sync::Mutex::new(None));
        let observed_cb = std::sync::Arc::clone(&observed);
        let root_cb = root.to_path_buf();
        let db_path_cb = db_path.clone();
        BEFORE_HANDLES.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move |db: &Database| {
                let snap = db.read_snapshot_active();
                let first = db.python_indexed_files().unwrap();
                let second = db.python_indexed_files().unwrap();
                let memo_reused = std::sync::Arc::ptr_eq(&first, &second);
                // Commit a new Python import target while `find_references` is mid-request.
                std::fs::write(
                    root_cb.join("app.py"),
                    "from mod_b import helper\n\ndef run():\n    return helper()\n",
                )
                .unwrap();
                let concurrent = Database::open(&db_path_cb).unwrap();
                crate::index::full_index(&root_cb, &concurrent, &[], false).unwrap();
                *observed_cb.lock().unwrap() = Some((snap, memo_reused, first));
            }));
        });
        let _reset = ResetBeforeHandles;

        let req = FindReferencesRequest {
            symbol_name: "helper".into(),
            kind: Some(ReferenceKind::Call),
        };
        let first_res = find_references(&reader, &req).unwrap();
        drop(_reset);

        let (snap_active, memo_reused, in_call_indexed) =
            observed.lock().unwrap().take().expect("hook ran");
        assert!(
            snap_active,
            "find_references must hold a read snapshot across definition, ref, and binding reads"
        );
        assert!(
            memo_reused,
            "find_references must open a PythonMemoScope so python_indexed_files reuses its Arc"
        );
        assert!(
            !reader.read_snapshot_active(),
            "find_references must release its read snapshot before returning"
        );
        assert!(
            !std::sync::Arc::ptr_eq(&in_call_indexed, &reader.python_indexed_files().unwrap()),
            "find_references must drop its PythonMemoScope before returning"
        );
        let first_to: Vec<_> = first_res.results.iter().map(|r| r.to.as_deref()).collect();
        assert_eq!(first_to, vec![Some("sym:mod_a.py#helper")]);

        // After return, the next lookup observes the concurrent commit cleanly.
        let second_res = find_references(&reader, &req).unwrap();
        let second_to: Vec<_> = second_res.results.iter().map(|r| r.to.as_deref()).collect();
        assert_eq!(second_to, vec![Some("sym:mod_b.py#helper")]);

        // An outer PythonMemoScope is preserved across nested find_references calls.
        let outer = reader.python_memo_scope();
        let outer_indexed = reader.python_indexed_files().unwrap();
        let nested_res = find_references(&reader, &req).unwrap();
        assert_eq!(
            nested_res
                .results
                .iter()
                .map(|r| r.to.as_deref())
                .collect::<Vec<_>>(),
            second_to
        );
        assert!(
            std::sync::Arc::ptr_eq(&outer_indexed, &reader.python_indexed_files().unwrap()),
            "nested find_references must preserve an outer PythonMemoScope"
        );
        drop(outer);
    }
}
