use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use codesage_protocol::{
    CategoryCount, DistanceCount, FileCategory, Handle, ImpactEntry, ImpactOptions, ImpactReason,
    ImpactReport, ImpactRequest, ImpactSummary, ImpactTarget, Reference, ReferenceKind,
    SiblingSymbol, Symbol, SymbolKind, TargetKind, TargetResolution,
};
use codesage_storage::Database;

use crate::bundle::{
    CalleeContext, CallerImports, HeaderIncludeDeadline, HeaderIncludes, NamedDefinitions,
    import_ref_targets_file_with_indexed, import_refs_for_file, resolve_callee_definitions,
    resolve_callee_definitions_with_lookup,
};
use crate::resolver::{ResolveOptions, TargetError, matched_symbols, resolve_symbols};

pub(crate) fn is_qualified_symbol_name(name: &str) -> bool {
    name.contains('\\') || name.contains('.') || name.contains("::")
}

/// Bound per-level fan-out; capped walks report counts as lower bounds.
pub(crate) const MAX_FRONTIER: usize = 512;

/// What an impact target names, plus the definitions behind it.
///
/// `nearest` buys case- and suffix-matched leads for a miss at the cost of a
/// full path scan, so only the user-facing entry points ask for it: the
/// internal reachability walks resolve unindexed paths constantly and read a
/// miss as "no seeds", not as an error.
fn resolve_impact_target(
    db: &Database,
    target: &ImpactTarget,
    nearest: bool,
) -> Result<(TargetResolution, Vec<Symbol>)> {
    let (input, opts) = match target {
        ImpactTarget::Symbol { name } => (name.as_str(), ResolveOptions::symbol()),
        ImpactTarget::File { path } => (path.as_str(), ResolveOptions::file()),
    };
    resolve_symbols(db, input, opts.with_nearest(nearest))
}

/// The target kinds an impact walk has an answer for, for the refusal text.
const ACCEPTED_IMPACT_TARGETS: &str =
    "a `sym:` or `file:` handle, an indexed path, a qualified name, or a bare name";

/// Refuse a user-facing impact call whose target names several entities,
/// none, or a kind the walk cannot seed from (`dir:`, `chunk:`, `feat_`),
/// before the walk spends anything on it.
fn require_impact_target(
    db: &Database,
    target: &ImpactTarget,
) -> Result<(TargetResolution, Vec<Symbol>)> {
    let (resolution, candidates) = resolve_impact_target(db, target, true)?;
    if !matches!(
        resolution.kind,
        TargetKind::Symbol | TargetKind::File | TargetKind::Text
    ) {
        return Err(TargetError::Unsupported {
            input: resolution.input,
            kind: resolution.kind,
            accepted: ACCEPTED_IMPACT_TARGETS,
        }
        .into());
    }
    crate::resolver::require_one(&resolution)?;
    Ok((resolution, candidates))
}

pub fn impact_analysis(db: &Database, req: &ImpactRequest) -> Result<Vec<ImpactEntry>> {
    require_impact_target(db, &req.target)?;
    Ok(impact_analysis_walk(db, req, MAX_FRONTIER)?.0)
}

/// [`impact_analysis`] plus a `frontier_capped` flag: `true` when any level's
/// frontier was truncated at `max_frontier`, meaning entries at deeper
/// distances may be missing and every derived count is a lower bound.
pub(crate) fn impact_analysis_walk(
    db: &Database,
    req: &ImpactRequest,
    max_frontier: usize,
) -> Result<(Vec<ImpactEntry>, bool)> {
    let outcome = impact_analysis_walk_budgeted(db, req, max_frontier, None)?;
    Ok((outcome.entries, outcome.capped))
}

#[derive(Debug)]
pub(crate) struct WalkOutcome {
    pub entries: Vec<ImpactEntry>,
    /// Frontier cap, work budget, or deadline stopped the walk early; every
    /// derived count is a lower bound.
    pub capped: bool,
    /// Distinct resolved edges per dependent file, uncapped (an
    /// `ImpactEntry` keeps at most 10 `reasons`, so its length saturates on
    /// hub files and cannot rank them).
    pub edge_counts: HashMap<String, u32>,
    /// Symbol seeds, or one for a file-only root with a resolved import edge.
    pub seed_count: usize,
    /// An edge came from a [`Reference::type_checking`] row, so a
    /// `runtime_only` walk could return fewer entries.
    pub type_checking_edges: bool,
}

pub(crate) type DefinitionKey = (String, String, u32, u32, SymbolKind);
type ResolvedDefinitions = Arc<Vec<DefinitionKey>>;

/// Request-local resolved edges shared across walks with different frontier
/// and work limits. Admission is still charged on cache hits.
#[derive(Default)]
pub(crate) struct WalkCache {
    references: HashMap<DefinitionKey, Arc<Vec<Reference>>>,
    /// Each distinct list retained in `references`, by
    /// [`reference_list_fingerprint`]. Definitions whose callsites resolve to
    /// an equal list share one allocation, charged to `MAX_REFERENCE_BYTES`
    /// once; later keys are charged only their own key bytes.
    reference_lists: HashMap<u64, Vec<Arc<Vec<Reference>>>>,
    resolutions: HashMap<(String, String), ResolvedDefinitions>,
    /// Import rows per caller file under their own budget: a walk returns to
    /// the same callers for every name it resolves.
    caller_imports: BudgetedMemo<String, CallerImports, { WalkCache::MAX_REFERENCE_BYTES }>,
    reference_bytes: usize,
    file_imports: Option<Arc<FileImports>>,
    python_indexed: Option<Arc<HashSet<String>>>,
    python_probes: codesage_storage::db::PythonPackageProbes,
    /// Estimated bytes of import targets retained for `file_imports`: Python
    /// targets in `FileImports::python_targets` plus `path_targets`.
    import_target_bytes: usize,
    /// Candidate files of each `PathMatched` row of `file_imports`, by the
    /// row's ordinal among those rows; the inner None means the row's match
    /// depends on the target file. Table 0 serves walks without Rust modules,
    /// table 1 walks with them, and each is allocated on the first lookup of
    /// a walk that reads it. Slots and candidates are charged to
    /// `MAX_IMPORT_TARGET_BYTES`; a table or answer that does not fit is not
    /// kept, and its row is matched per target file instead.
    path_targets: [Vec<Option<Option<Vec<String>>>>; 2],
    python_references: PythonReferences,
    import_matches: HashMap<String, Arc<Vec<usize>>>,
    rust_modules: Option<Arc<crate::rust_modules::RustModules>>,
    header_includes: HeaderIncludes,
    go_calls: crate::go_modules::GoCalls,
    blood_names: crate::blood_names::BloodNames,
    constructors: crate::construction::Constructors,
    /// Raw candidate rows per spelling, read once for all definitions that
    /// share it; charged to its own budget of `MAX_REFERENCE_BYTES` and
    /// `MAX_SYMBOLS` spellings.
    named_references: crate::construction::NamedReferences,
    /// Candidates per (caller file, spelling, kind), charged to
    /// `MAX_REFERENCE_BYTES` like `resolutions`.
    reference_candidates: HashMap<(String, String, ReferenceKind), Vec<Symbol>>,
    /// The last over-budget answer, so adjacent rows sharing a key still
    /// resolve once.
    last_reference_candidates: Option<((String, String, ReferenceKind), Vec<Symbol>)>,
    symbols_named: SymbolsNamed,
    caller_symbols: CallerSymbols,
    js_private: crate::bundle::JsPrivateMethodCache,
    #[cfg(test)]
    hits: usize,
    /// Reference rows the walk's level loop examined.
    #[cfg(test)]
    walked_rows: usize,
    #[cfg(test)]
    resolution_hits: usize,
    #[cfg(test)]
    resolution_loads: usize,
    #[cfg(test)]
    caller_import_loads: usize,
    #[cfg(test)]
    reference_candidate_loads: usize,
    #[cfg(test)]
    python_memo_reused_indexed: bool,
}

impl WalkCache {
    pub(crate) fn rust_modules(
        &mut self,
        db: &Database,
    ) -> Result<Arc<crate::rust_modules::RustModules>> {
        if let Some(modules) = &self.rust_modules {
            return Ok(Arc::clone(modules));
        }
        let modules = Arc::new(crate::rust_modules::RustModules::load(db)?);
        self.rust_modules = Some(Arc::clone(&modules));
        Ok(modules)
    }

    pub(crate) const MAX_SYMBOLS: usize = 8192;
    pub(crate) const MAX_REFERENCE_BYTES: usize = 16 * 1024 * 1024;
    const MAX_IMPORT_TARGET_BYTES: usize = 16 * 1024 * 1024;

    #[cfg(test)]
    pub(crate) fn stats(&self) -> (usize, usize, usize) {
        (self.hits, self.entry_count(), self.reference_bytes)
    }

    pub(crate) fn references(
        &mut self,
        db: &Database,
        sym: &Symbol,
    ) -> Result<Arc<Vec<Reference>>> {
        codesage_protocol::work::checkpoint()?;
        let key = symbol_identity_key(sym);
        if let Some(rows) = self.references.get(&key) {
            #[cfg(test)]
            {
                self.hits += 1;
            }
            return Ok(Arc::clone(rows));
        }
        let mut named = std::mem::take(&mut self.named_references);
        let raw = crate::construction::references_for_symbol_named(
            db,
            sym,
            &mut || self.rust_modules(db),
            &mut named,
        );
        self.named_references = named;
        let raw = raw?;
        let rows = resolve_references_to_symbol(db, sym, raw, Some(self))?;
        Ok(self.retain_references(key, rows))
    }

    fn references_until(
        &mut self,
        db: &Database,
        sym: &Symbol,
        deadline: Option<Instant>,
    ) -> Result<Option<Arc<Vec<Reference>>>> {
        let previous = self.header_includes.replace_deadline(deadline);
        let result = self.references(db, sym);
        self.header_includes.replace_deadline(previous);
        match result {
            Err(error) if error.is::<HeaderIncludeDeadline>() => Ok(None),
            result => result.map(Some),
        }
    }

    /// Retain `rows` under `key` when the entry and byte budgets allow, and
    /// return them. A list equal to one already retained is stored as that
    /// list, charged only the key's bytes.
    fn retain_references(
        &mut self,
        key: DefinitionKey,
        rows: Vec<Reference>,
    ) -> Arc<Vec<Reference>> {
        let fingerprint = reference_list_fingerprint(&rows);
        let key_bytes = key.0.capacity().saturating_add(key.1.capacity());
        let retained = self
            .reference_lists
            .get(&fingerprint)
            .and_then(|lists| lists.iter().find(|list| list.as_slice() == rows.as_slice()));
        let (rows, bytes, new_list) = match retained {
            Some(list) => (Arc::clone(list), key_bytes, false),
            None => {
                let bytes = rows.iter().fold(
                    rows.capacity()
                        .saturating_mul(std::mem::size_of::<Reference>())
                        .saturating_add(key_bytes),
                    |bytes, row| {
                        bytes
                            .saturating_add(row.from_file.capacity())
                            .saturating_add(row.to_name.capacity())
                            .saturating_add(row.from_symbol.as_ref().map_or(0, String::capacity))
                    },
                );
                (Arc::new(rows), bytes, true)
            }
        };
        if self.entry_count() < Self::MAX_SYMBOLS
            && bytes <= Self::MAX_REFERENCE_BYTES.saturating_sub(self.reference_bytes)
        {
            self.reference_bytes += bytes;
            if new_list {
                self.reference_lists
                    .entry(fingerprint)
                    .or_default()
                    .push(Arc::clone(&rows));
            }
            self.references.insert(key, Arc::clone(&rows));
        }
        rows
    }

    fn entry_count(&self) -> usize {
        self.references.len()
            + self.import_matches.len()
            + self.resolutions.len()
            + self.reference_candidates.len()
    }

    /// The indexed files one Python import row loads, and whether the caller
    /// may retain the answer: [`FileImports`] keeps one answer per row, so
    /// retention is charged here against its own byte budget. An answer over
    /// budget is resolved again on each lookup.
    fn python_import_targets(
        &mut self,
        db: &Database,
        row: &Reference,
    ) -> Result<(Arc<Vec<String>>, bool)> {
        codesage_protocol::work::checkpoint()?;
        if row.kind != ReferenceKind::Import {
            return Ok((Arc::new(Vec::new()), true));
        }
        let indexed = self.indexed_files(db)?;
        let targets =
            Arc::new(db.python_import_targets_indexed(row, &indexed, &self.python_probes)?);
        let bytes = targets.iter().fold(
            targets
                .capacity()
                .saturating_mul(std::mem::size_of::<String>()),
            |bytes, path| bytes.saturating_add(path.capacity()),
        );
        Ok((targets, self.charge_import_targets(bytes)))
    }

    /// Charge `bytes` of retained import targets, or refuse when they would
    /// exceed `MAX_IMPORT_TARGET_BYTES`.
    fn charge_import_targets(&mut self, bytes: usize) -> bool {
        let fits = bytes <= Self::MAX_IMPORT_TARGET_BYTES.saturating_sub(self.import_target_bytes);
        if fits {
            self.import_target_bytes += bytes;
        }
        fits
    }

    /// Whether row `index` of `imports` loads `file`, as
    /// [`import_ref_targets_file_with_indexed`] decides it. Every frontier
    /// file tests every `PathMatched` row, so a row's candidates are derived
    /// once per cache instead of once per frontier file.
    fn path_row_loads(
        &mut self,
        imports: &FileImports,
        index: usize,
        file: &str,
        modules: &crate::rust_modules::RustModules,
        modules_loaded: bool,
        indexed: &HashSet<String>,
    ) -> bool {
        let r = &imports.rows[index];
        let loads = |candidates: Option<&Vec<String>>| match candidates {
            Some(candidates) => candidates.iter().any(|candidate| candidate == file),
            None => import_ref_targets_file_with_indexed(
                &r.to_name,
                &r.from_file,
                file,
                modules,
                indexed,
            ),
        };
        let FileImportShape::PathMatched(slot) = imports.shapes[index] else {
            return loads(None);
        };
        let table = usize::from(modules_loaded);
        if self.path_targets[table].is_empty()
            && self.charge_import_targets(
                imports
                    .path_rows
                    .saturating_mul(std::mem::size_of::<Option<Option<Vec<String>>>>()),
            )
        {
            self.path_targets[table] = vec![None; imports.path_rows];
        }
        let slot = slot as usize;
        if let Some(Some(kept)) = self.path_targets[table].get(slot) {
            return loads(kept.as_ref());
        }
        let fresh =
            crate::bundle::import_ref_file_candidates(&r.to_name, &r.from_file, modules, indexed);
        let answer = loads(fresh.as_ref());
        let bytes = fresh.as_ref().map_or(0, |candidates| {
            candidates.iter().fold(
                candidates
                    .capacity()
                    .saturating_mul(std::mem::size_of::<String>()),
                |bytes, path| bytes.saturating_add(path.capacity()),
            )
        });
        if slot < self.path_targets[table].len() && self.charge_import_targets(bytes) {
            self.path_targets[table][slot] = Some(fresh);
        }
        answer
    }

    fn indexed_files(&mut self, db: &Database) -> Result<Arc<HashSet<String>>> {
        Ok(match &self.python_indexed {
            Some(indexed) => Arc::clone(indexed),
            None => {
                let indexed = db.python_indexed_files()?;
                #[cfg(test)]
                {
                    self.python_memo_reused_indexed |=
                        Arc::ptr_eq(&indexed, &db.python_indexed_files()?);
                }
                let bytes = indexed.iter().fold(
                    indexed
                        .capacity()
                        .saturating_mul(std::mem::size_of::<String>()),
                    |bytes, path| bytes.saturating_add(path.capacity()),
                );
                if bytes <= Self::MAX_REFERENCE_BYTES.saturating_sub(self.reference_bytes) {
                    self.reference_bytes += bytes;
                    self.python_indexed = Some(Arc::clone(&indexed));
                }
                indexed
            }
        })
    }

    pub(crate) fn context_capped(&self) -> bool {
        self.rust_modules
            .as_ref()
            .is_some_and(|modules| modules.capped())
            || self.constructors.capped()
            || self.go_calls.capped()
            || self.header_includes.capped()
    }

    pub(crate) fn resolve_symbols(
        &mut self,
        db: &Database,
        caller_file: &str,
        spelling: &str,
    ) -> Result<Vec<Symbol>> {
        self.resolve_symbols_for_kind(db, caller_file, spelling, None)
    }

    fn resolve_symbols_for_kind(
        &mut self,
        db: &Database,
        caller_file: &str,
        spelling: &str,
        kind: Option<ReferenceKind>,
    ) -> Result<Vec<Symbol>> {
        let modules = if caller_file.ends_with(".rs") {
            self.rust_modules(db)?
        } else {
            Arc::new(crate::rust_modules::RustModules::default())
        };
        // The name memo leaves `self` for the call so the import loader can
        // borrow it; it goes back whether or not resolution succeeds.
        let mut named = std::mem::take(&mut self.symbols_named);
        let mut header_includes = std::mem::take(&mut self.header_includes);
        let resolved = resolve_callee_definitions_with_lookup(
            db,
            caller_file,
            spelling,
            &mut || self.caller_imports(db, caller_file),
            &mut |name| named.get(db, name),
            CalleeContext {
                modules: &modules,
                kind,
                header_includes: &mut header_includes,
            },
        );
        self.symbols_named = named;
        self.header_includes = header_includes;
        let resolved = resolved?;
        if resolved.is_empty() && caller_file.ends_with(".rs") {
            return modules.path_targets(db, caller_file, spelling, kind);
        }
        Ok(resolved)
    }

    pub(crate) fn resolve_reference(
        &mut self,
        db: &Database,
        row: &Reference,
    ) -> Result<Vec<Symbol>> {
        self.resolve_reference_within(db, row, None)
    }

    fn resolve_reference_within(
        &mut self,
        db: &Database,
        row: &Reference,
        target: Option<&DefinitionKey>,
    ) -> Result<Vec<Symbol>> {
        if crate::blood_names::unbound_name(row) {
            return Ok(Vec::new());
        }
        if crate::bundle::is_js_private_reference(row) {
            let mut resolved = self.js_private.resolve(db, row)?;
            if let Some(target) = target {
                resolved.retain(|candidate| symbol_identity_key(candidate) == *target);
            }
            return Ok(resolved);
        }
        if row.from_file.ends_with(".rs")
            && let Some(mut resolved) = self.rust_modules(db)?.declared_targets(db, row)?
        {
            if let Some(target) = target {
                resolved.retain(|candidate| symbol_identity_key(candidate) == *target);
            }
            return Ok(resolved);
        }
        if let Some(mut resolved) = self.go_package_resolution(db, row)?.into_targets() {
            if let Some(target) = target {
                resolved.retain(|candidate| symbol_identity_key(candidate) == *target);
            }
            return Ok(resolved);
        }
        if let Some(only) = self.blood_names.target(db, row)? {
            let mut resolved = vec![only];
            if let Some(target) = target {
                resolved.retain(|candidate| symbol_identity_key(candidate) == *target);
            }
            return Ok(resolved);
        }
        let mut resolved = match self.python_reference(db, row)? {
            Some(resolved) => resolved,
            None => {
                let key = (row.from_file.clone(), row.to_name.clone(), row.kind);
                if let Some(candidates) = self.reference_candidates.get(&key) {
                    candidates.clone()
                } else if let Some((last, candidates)) = &self.last_reference_candidates
                    && last == &key
                {
                    candidates.clone()
                } else {
                    #[cfg(test)]
                    {
                        self.reference_candidate_loads += 1;
                    }
                    let candidates = self.resolve_symbols_for_kind(
                        db,
                        &row.from_file,
                        &row.to_name,
                        Some(row.kind),
                    )?;
                    let bytes = codesage_protocol::symbols_heap_bytes(&candidates)
                        .saturating_add(std::mem::size_of_val(&key))
                        .saturating_add(key.0.capacity())
                        .saturating_add(key.1.capacity());
                    if self.entry_count() < Self::MAX_SYMBOLS
                        && bytes <= Self::MAX_REFERENCE_BYTES.saturating_sub(self.reference_bytes)
                    {
                        self.reference_bytes += bytes;
                        self.reference_candidates.insert(key, candidates.clone());
                    } else {
                        self.last_reference_candidates = Some((key, candidates.clone()));
                    }
                    candidates
                }
            }
        };
        self.go_calls
            .retain_fallback_targets(db, row, &mut resolved)?;
        self.constructors.append_targets(db, row, &mut resolved)?;
        if let Some(target) = target {
            resolved.retain(|candidate| symbol_identity_key(candidate) == *target);
        }
        if row.kind == ReferenceKind::Call
            && row.from_file.ends_with(".rs")
            && row.to_name.contains("::")
            && !resolved.is_empty()
        {
            let modules = self.rust_modules(db)?;
            let mut kept = Vec::with_capacity(resolved.len());
            for candidate in resolved {
                if !modules.unrelated_external_type_method(db, row, &candidate)? {
                    kept.push(candidate);
                }
            }
            resolved = kept;
        }
        Ok(resolved)
    }

    pub(crate) fn go_package_resolution(
        &mut self,
        db: &Database,
        row: &Reference,
    ) -> Result<crate::go_modules::GoResolution> {
        self.go_calls.resolve(db, row)
    }

    pub(crate) fn go_context_capped(&self) -> bool {
        self.go_calls.capped()
    }

    fn python_reference(&mut self, db: &Database, row: &Reference) -> Result<Option<Vec<Symbol>>> {
        if !crate::python_bindings::is_python_file(db, &row.from_file)? {
            return Ok(None);
        }
        codesage_protocol::work::checkpoint()?;
        let key = (
            row.from_file.clone(),
            row.kind,
            row.to_name.clone(),
            row.line,
            row.col,
        );
        if let Some(resolved) = self.python_references.rows.get(&key) {
            return Ok(resolved.as_ref().clone());
        }
        let resolved = Arc::new(crate::python_bindings::resolve_reference(db, row)?);
        let bytes = resolved
            .as_ref()
            .as_ref()
            .map_or(0, codesage_protocol::symbols_heap_bytes)
            .saturating_add(std::mem::size_of_val(&key))
            .saturating_add(key.0.capacity())
            .saturating_add(key.2.capacity());
        let value = resolved.as_ref().clone();
        self.python_references.admit(key, &resolved, bytes);
        Ok(value)
    }

    fn resolve(
        &mut self,
        db: &Database,
        caller_file: &str,
        spelling: &str,
    ) -> Result<ResolvedDefinitions> {
        codesage_protocol::work::checkpoint()?;
        let key = (caller_file.to_string(), spelling.to_string());
        if let Some(rows) = self.resolutions.get(&key) {
            #[cfg(test)]
            {
                self.resolution_hits += 1;
            }
            return Ok(Arc::clone(rows));
        }
        #[cfg(test)]
        {
            self.resolution_loads += 1;
        }
        let rows = definition_keys(self.resolve_symbols(db, caller_file, spelling)?);
        let bytes = rows.iter().fold(
            rows.capacity()
                .saturating_mul(std::mem::size_of::<DefinitionKey>())
                .saturating_add(key.0.capacity())
                .saturating_add(key.1.capacity()),
            |bytes, row| {
                bytes
                    .saturating_add(row.0.capacity())
                    .saturating_add(row.1.capacity())
            },
        );
        if self.entry_count() < Self::MAX_SYMBOLS
            && bytes <= Self::MAX_REFERENCE_BYTES.saturating_sub(self.reference_bytes)
        {
            self.reference_bytes += bytes;
            self.resolutions.insert(key, Arc::clone(&rows));
        }
        Ok(rows)
    }

    /// Definitions one reference row resolves to, by the same rule
    /// [`resolve_references_to_symbol`] applies; `None` for a package import,
    /// which names no definition.
    pub(crate) fn reference_targets(
        &mut self,
        db: &Database,
        row: &Reference,
    ) -> Result<Option<Vec<DefinitionKey>>> {
        if needs_reference_resolution(row) {
            let resolved = self.resolve_reference(db, row)?;
            return Ok(Some(resolved.iter().map(symbol_identity_key).collect()));
        }
        if crate::bundle::is_package_import(row.kind, &row.from_file, &row.to_name) {
            return Ok(None);
        }
        Ok(Some(
            self.resolve(db, &row.from_file, &row.to_name)?.to_vec(),
        ))
    }

    /// [`Self::reference_targets`] as symbols, for callers that weigh each
    /// target's binding evidence.
    pub(crate) fn reference_target_symbols(
        &mut self,
        db: &Database,
        row: &Reference,
    ) -> Result<Option<Vec<Symbol>>> {
        if needs_reference_resolution(row) {
            return Ok(Some(self.resolve_reference(db, row)?));
        }
        if crate::bundle::is_package_import(row.kind, &row.from_file, &row.to_name) {
            return Ok(None);
        }
        Ok(Some(self.resolve_symbols(
            db,
            &row.from_file,
            &row.to_name,
        )?))
    }

    /// Whether `row` names `sym` through more than a shared bare name: a
    /// Python binding, a Go scope, a qualified spelling, the same file, or one of the
    /// caller's imports naming `sym` or its owner.
    /// Without any of these, resolution rests on the name being unique.
    pub(crate) fn binding_evidence(
        &mut self,
        db: &Database,
        row: &Reference,
        sym: &Symbol,
    ) -> Result<bool> {
        if crate::blood_names::unbound_name(row) {
            return Ok(false);
        }
        if crate::python_bindings::is_python_file(db, &row.from_file)?
            || is_qualified_symbol_name(&row.to_name)
            || row.from_file == sym.file_path
            || !matches!(
                self.go_calls.resolve(db, row)?,
                crate::go_modules::GoResolution::Unrelated
            )
            || self
                .blood_names
                .target(db, row)?
                .is_some_and(|only| symbol_identity_key(&only) == symbol_identity_key(sym))
        {
            return Ok(true);
        }
        let imports = self.caller_imports(db, &row.from_file)?;
        // A member spelled bare (`Provider::lock()` records `lock`) is held by
        // an import of its owner (`use App\Models\Provider`).
        let owner = ["::", "\\", "."]
            .iter()
            .filter_map(|sep| sym.qualified_name.rfind(sep))
            .max()
            .map(|cut| &sym.qualified_name[..cut]);
        if owner.is_some_and(|owner| imports.iter().any(|import| import == owner)) {
            return Ok(true);
        }
        let modules = if row.from_file.ends_with(".rs") {
            self.rust_modules(db)?
        } else {
            Arc::new(crate::rust_modules::RustModules::default())
        };
        Ok(crate::bundle::imports_name_symbol(
            &imports,
            &row.from_file,
            &row.to_name,
            sym,
            &modules,
        ))
    }

    fn caller_imports(&mut self, db: &Database, caller_file: &str) -> Result<Arc<CallerImports>> {
        codesage_protocol::work::checkpoint()?;
        if let Some(imports) = self.caller_imports.rows.get(caller_file) {
            return Ok(Arc::clone(imports));
        }
        #[cfg(test)]
        {
            self.caller_import_loads += 1;
        }
        let imports = Arc::new(CallerImports::from(import_refs_for_file(db, caller_file)?));
        let key = caller_file.to_string();
        let bytes = imports.heap_bytes().saturating_add(key.capacity());
        self.caller_imports.admit(key, &imports, bytes);
        Ok(imports)
    }

    fn remember_imports(&mut self, file: &str, matches: Vec<usize>) {
        let bytes = matches
            .capacity()
            .saturating_mul(std::mem::size_of::<usize>())
            .saturating_add(file.len());
        if self.entry_count() < Self::MAX_SYMBOLS
            && bytes <= Self::MAX_REFERENCE_BYTES.saturating_sub(self.reference_bytes)
        {
            self.reference_bytes += bytes;
            self.import_matches
                .insert(file.to_string(), Arc::new(matches));
        }
    }
}

/// `file_import_references` rows with each importer's matcher shape read
/// once, since a file-rooted walk tests each frontier file against every row
/// [`FileImports::rows_to_match`] returns for it.
#[derive(Debug, Default)]
pub(crate) struct FileImports {
    rows: Vec<Reference>,
    shapes: Vec<FileImportShape>,
    /// Rows of [`FileImportShape::JsPath`] by the project path their
    /// specifier joins to, ascending.
    js_targets: HashMap<String, Vec<usize>>,
    go_targets: HashMap<String, Vec<usize>>,
    go_modules: Option<Arc<crate::go_modules::GoModules>>,
    go_excluded: HashSet<String>,
    go_headers_capped: bool,
    /// Files each Python row loads, by row index and filled on first use; empty
    /// when no row is Python. Every frontier file tests every Python row, so
    /// indexing by row avoids building and hashing an import-site key per row
    /// per frontier file. One pointer-sized slot per row of `rows`; the
    /// retained targets are charged to `WalkCache::MAX_IMPORT_TARGET_BYTES`.
    python_targets: Vec<std::sync::OnceLock<Arc<Vec<String>>>>,
    /// Number of `PathMatched` rows, which `WalkCache::path_targets` keeps
    /// one candidate slot for.
    path_rows: usize,
    /// Rows of [`FileImportShape::Python`] or [`FileImportShape::PathMatched`],
    /// ascending: with [`FileImports::js_rows_loading`], the only rows a
    /// frontier file can match. One index per such row, like `shapes`: at most
    /// one `usize` per row of `rows`, uncharged like `shapes` and `rows`.
    matchable: Vec<usize>,
    /// Some importer is C or C++, so path matching needs the indexed paths.
    c_family: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileImportShape {
    /// Resolved by module path through the Python binding probes.
    Python,
    /// The path matcher decides per target file. Carries the row's ordinal
    /// among `PathMatched` rows, its slot in `WalkCache::path_targets`.
    PathMatched(u32),
    /// A JavaScript/TypeScript relative specifier, or an alias stored with
    /// its relative forms; listed in `js_targets` by each joined path.
    JsPath,
    /// A Go import indexed by its package directory in `go_targets`.
    GoPackage,
    /// The path matcher rejects this row for every target file.
    NoFile,
}

impl FileImports {
    fn load(db: &Database) -> Result<Self> {
        let rows = db.file_import_references()?;
        let aliases = crate::bundle::JsAliases::load(db)?;
        let mut c_family = false;
        let mut shapes = Vec::with_capacity(rows.len());
        let mut js_targets: HashMap<String, Vec<usize>> = HashMap::new();
        let mut go_targets: HashMap<String, Vec<usize>> = HashMap::new();
        let mut go_modules = None;
        let mut go_headers = crate::go_modules::GoFileHeaders::default();
        let mut go_excluded = HashSet::new();
        let mut path_rows = 0usize;
        for (index, row) in rows.iter().enumerate() {
            c_family |= matches!(
                codesage_parser::detect::detect_language(std::path::Path::new(&row.from_file)),
                Some(codesage_protocol::Language::C | codesage_protocol::Language::Cpp)
            );
            let specs = aliases.of_row(row)?;
            let first = specs.iter().next();
            let spec = first.as_deref().unwrap_or(&row.to_name);
            shapes.push(
                if crate::python_bindings::is_python_file(db, &row.from_file)? {
                    FileImportShape::Python
                } else if row.from_file.ends_with(".go") && row.kind == ReferenceKind::Import {
                    if go_modules.is_none() {
                        let files = db.all_file_paths()?;
                        go_modules = Some(Arc::new(crate::go_modules::GoModules::load(
                            db,
                            files.iter().map(String::as_str),
                        )?));
                    }
                    let targets = go_modules
                        .as_ref()
                        .expect("Go modules loaded")
                        .targets(&row.from_file, spec);
                    if let Some(dir) = targets
                        .first()
                        .and_then(|file| crate::go_modules::package_dir(file))
                        && !go_headers.excludes(db, &row.from_file)?
                    {
                        let sites = go_targets.entry(dir.to_owned()).or_default();
                        if sites.is_empty() {
                            for target in targets {
                                codesage_protocol::work::checkpoint()?;
                                if go_headers.excludes(db, target)? {
                                    go_excluded.insert(target.clone());
                                }
                            }
                        }
                        sites.push(index);
                        FileImportShape::GoPackage
                    } else {
                        FileImportShape::NoFile
                    }
                } else if crate::bundle::is_js_importer(&row.from_file)
                    && crate::bundle::is_relative_specifier(spec)
                {
                    let mut shape = FileImportShape::NoFile;
                    for spec in specs.iter() {
                        if let Some(joined) = crate::bundle::js_relative_join(&spec, &row.from_file)
                        {
                            js_targets.entry(joined).or_default().push(index);
                            shape = FileImportShape::JsPath;
                        }
                    }
                    shape
                } else if crate::bundle::import_ref_may_target_file(spec, &row.from_file) {
                    path_rows += 1;
                    FileImportShape::PathMatched(
                        u32::try_from(path_rows - 1).expect("import rows fit in u32"),
                    )
                } else {
                    FileImportShape::NoFile
                },
            );
        }
        let matchable = shapes
            .iter()
            .enumerate()
            .filter(|(_, shape)| {
                matches!(
                    shape,
                    FileImportShape::Python | FileImportShape::PathMatched(_)
                )
            })
            .map(|(index, _)| index)
            .collect();
        let python_targets = if shapes.contains(&FileImportShape::Python) {
            rows.iter().map(|_| std::sync::OnceLock::new()).collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            python_targets,
            path_rows,
            matchable,
            rows,
            shapes,
            js_targets,
            go_targets,
            go_modules,
            go_excluded,
            go_headers_capped: go_headers.capped,
            c_family,
        })
    }

    /// The rows `file` may match, ascending: every row of `matchable` and
    /// the indexed JavaScript and Go rows whose specifier loads `file`.
    fn rows_to_match(&self, file: &str) -> Vec<usize> {
        let mut loading = self.js_rows_loading(file);
        if !file.ends_with("_test.go")
            && !self.go_excluded.contains(file)
            && let Some(rows) =
                crate::go_modules::package_dir(file).and_then(|dir| self.go_targets.get(dir))
        {
            loading.extend_from_slice(rows);
            loading.sort_unstable();
        }
        let mut rows = Vec::with_capacity(self.matchable.len() + loading.len());
        let (mut a, mut b) = (0, 0);
        while a < self.matchable.len() && b < loading.len() {
            if self.matchable[a] < loading[b] {
                rows.push(self.matchable[a]);
                a += 1;
            } else {
                rows.push(loading[b]);
                b += 1;
            }
        }
        rows.extend_from_slice(&self.matchable[a..]);
        rows.extend_from_slice(&loading[b..]);
        rows
    }

    /// The `JsPath` rows whose specifier loads `file`, ascending.
    fn js_rows_loading(&self, file: &str) -> Vec<usize> {
        let mut rows: Vec<usize> = crate::bundle::js_joined_paths_loading(file)
            .iter()
            .filter_map(|joined| self.js_targets.get(joined).map(|rows| (joined, rows)))
            .flat_map(|(joined, rows)| {
                rows.iter().copied().filter(move |&row| {
                    crate::bundle::js_joined_path_loads(joined, &self.rows[row].from_file, file)
                })
            })
            .collect();
        rows.sort_unstable();
        rows.dedup();
        rows
    }

    fn python_targets(
        &self,
        db: &Database,
        index: usize,
        cache: &mut WalkCache,
    ) -> Result<Arc<Vec<String>>> {
        if let Some(targets) = self.python_targets[index].get() {
            return Ok(Arc::clone(targets));
        }
        let (targets, retain) = cache.python_import_targets(db, &self.rows[index])?;
        if retain {
            let _ = self.python_targets[index].set(Arc::clone(&targets));
        }
        Ok(targets)
    }
}

/// Request-local answers under a byte budget separate from the edge evidence
/// in [`WalkCache`], for lookups that recur once per frontier file or per
/// same-named definition and would otherwise compete for the shared entry
/// cap. An answer that does not fit is computed again on each lookup.
pub(crate) struct BudgetedMemo<K, V, const MAX_BYTES: usize> {
    pub(crate) rows: HashMap<K, Arc<V>>,
    bytes: usize,
}

impl<K, V, const MAX_BYTES: usize> Default for BudgetedMemo<K, V, MAX_BYTES> {
    fn default() -> Self {
        Self {
            rows: HashMap::new(),
            bytes: 0,
        }
    }
}

impl<K: std::hash::Hash + Eq, V, const MAX_BYTES: usize> BudgetedMemo<K, V, MAX_BYTES> {
    pub(crate) fn admit(&mut self, key: K, value: &Arc<V>, bytes: usize) {
        if bytes <= MAX_BYTES.saturating_sub(self.bytes) {
            self.bytes += bytes;
            self.rows.insert(key, Arc::clone(value));
        }
    }
}

/// Request-local `find_symbols(name, None)` rows. Every caller file that
/// spells a name reads the same definitions before its own filters run, so a
/// walk that resolves one name from many files hydrates its rows once.
#[derive(Default)]
struct SymbolsNamed(BudgetedMemo<String, NamedDefinitions, { 32 * 1024 * 1024 }>);

impl SymbolsNamed {
    fn get(&mut self, db: &Database, name: &str) -> Result<Arc<NamedDefinitions>> {
        codesage_protocol::work::checkpoint()?;
        if let Some(rows) = self.0.rows.get(name) {
            return Ok(Arc::clone(rows));
        }
        let symbols = db.find_symbols(name, None)?;
        let bytes = codesage_protocol::symbols_heap_bytes(&symbols)
            .saturating_add(
                symbols
                    .len()
                    .saturating_mul(NamedDefinitions::PREPARED_BYTES_PER_SYMBOL),
            )
            .saturating_add(name.len());
        let rows = Arc::new(NamedDefinitions::shared(symbols));
        self.0.admit(name.to_string(), &rows, bytes);
        Ok(rows)
    }
}

/// Request-local `symbols_for_files` rows per caller file. Each walk of a
/// batch hydrates the symbols of the files its callers sit in, and walks from
/// neighbouring targets reach the same caller files, so each file's rows are
/// read once. A file whose rows do not fit is read again on each lookup.
#[derive(Default)]
struct CallerSymbols {
    memo: BudgetedMemo<String, Vec<Symbol>, CALLER_SYMBOL_BYTES>,
    /// Files read from the database.
    #[cfg(test)]
    loads: usize,
}

const CALLER_SYMBOL_BYTES: usize = 32 * 1024 * 1024;

impl CallerSymbols {
    fn get(
        &mut self,
        db: &Database,
        files: &[String],
    ) -> Result<HashMap<String, Arc<Vec<Symbol>>>> {
        let mut out = HashMap::with_capacity(files.len());
        let mut missing = Vec::new();
        for file in files {
            match self.memo.rows.get(file) {
                Some(rows) => {
                    out.insert(file.clone(), Arc::clone(rows));
                }
                None => missing.push(file.clone()),
            }
        }
        #[cfg(test)]
        {
            self.loads += missing.len();
        }
        for (file, rows) in db.symbols_for_files(&missing)? {
            let rows = Arc::new(rows);
            let bytes = codesage_protocol::symbols_heap_bytes(&rows).saturating_add(file.len());
            self.memo.admit(file.clone(), &rows, bytes);
            out.insert(file, rows);
        }
        Ok(out)
    }
}

/// Python reference row `(file, kind, spelling, line, col)` to the definitions
/// its recorded binding resolves to. Raw reference rows are read by tail
/// name, so every same-named definition re-resolves the same rows.
type PythonReferences = BudgetedMemo<
    (String, ReferenceKind, String, u32, u32),
    Option<Vec<Symbol>>,
    { 16 * 1024 * 1024 },
>;

/// Hard work budget for a walk, counted in resolution steps (see
/// [`WalkBudget::cost`]), plus an optional wall-clock deadline. One instance
/// serves several walks: [`WalkBudget::reset`] refills the steps between
/// inputs while the deadline and the per-name cost memo carry over.
#[derive(Debug)]
pub(crate) struct WalkBudget {
    pub remaining: usize,
    /// Steps spent or deadline passed; the current walk stops and later
    /// walks return immediately until `reset`.
    pub exhausted: bool,
    pub deadline: Option<Instant>,
    /// Sticky: once the deadline has passed, `reset` cannot revive a budget.
    pub deadline_hit: bool,
    candidate_counts: HashMap<String, usize>,
    caller_file_counts: HashMap<String, usize>,
    symbol_reference_names: HashMap<DefinitionKey, Vec<String>>,
    file_imports: Option<Arc<FileImports>>,
}

impl WalkBudget {
    pub(crate) fn new(steps: usize, deadline: Option<Instant>) -> Self {
        Self {
            remaining: steps,
            exhausted: steps == 0,
            deadline,
            deadline_hit: false,
            candidate_counts: HashMap::new(),
            caller_file_counts: HashMap::new(),
            symbol_reference_names: HashMap::new(),
            file_imports: None,
        }
    }

    /// Refill the step budget for the next input. The deadline and the cost
    /// memo persist; a passed deadline stays exhausted.
    pub(crate) fn reset(&mut self, steps: usize) {
        self.remaining = steps;
        self.exhausted = steps == 0 || self.deadline_hit;
    }

    /// Charge `steps` for an admitted symbol. Spending the budget to exactly
    /// zero is not exhaustion: `exhausted` means something was skipped, and
    /// only the admission loop (or the deadline) can know that.
    fn charge(&mut self, steps: usize) {
        self.remaining = self.remaining.saturating_sub(steps);
    }

    /// `true` (and exhausted) once the wall-clock deadline has passed.
    pub(crate) fn over_deadline(&mut self) -> bool {
        if self.deadline_hit {
            return true;
        }
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            self.deadline_hit = true;
            self.exhausted = true;
            return true;
        }
        false
    }

    /// Price resolution as caller files × same-name definitions, not reference rows.
    /// Memoized COUNT queries avoid hydrating candidates just to price them.
    fn cost(&mut self, db: &Database, sym: &Symbol) -> Result<usize> {
        let key = symbol_identity_key(sym);
        if !self.symbol_reference_names.contains_key(&key) {
            let names = crate::construction::Constructors::default().reference_names(db, sym)?;
            self.symbol_reference_names.insert(key.clone(), names);
        }
        let mut cost = 0usize;
        for name in &self.symbol_reference_names[&key] {
            let files = match self.caller_file_counts.get(name) {
                Some(n) => *n,
                None => {
                    let n = db.count_referencing_files(name)?;
                    self.caller_file_counts.insert(name.clone(), n);
                    n
                }
            };
            let candidates = match self.candidate_counts.get(name) {
                Some(n) => *n,
                None => {
                    let n = db.count_symbols_named(name)?.max(1);
                    self.candidate_counts.insert(name.clone(), n);
                    n
                }
            };
            cost = cost.saturating_add(files.saturating_mul(candidates));
        }
        Ok(cost)
    }
}

/// Admit cheaper symbols first within the budget, then resolve in frontier order.
/// Unrestricted walks retain their original result ordering.
pub(crate) fn impact_analysis_walk_budgeted(
    db: &Database,
    req: &ImpactRequest,
    max_frontier: usize,
    budget: Option<&mut WalkBudget>,
) -> Result<WalkOutcome> {
    impact_analysis_walk_shared(db, req, max_frontier, budget, None, false)
}

/// `runtime_only` skips edges from rows that never execute
/// ([`Reference::type_checking`]); the cache stays shareable across modes.
pub(crate) fn impact_analysis_walk_shared(
    db: &Database,
    req: &ImpactRequest,
    max_frontier: usize,
    mut budget: Option<&mut WalkBudget>,
    cache: Option<&mut WalkCache>,
    runtime_only: bool,
) -> Result<WalkOutcome> {
    // Reuse Python binding and file-set reads across the walk; nested calls
    // share the caller's scope and only the outermost drop clears it.
    let _python_memo = db.python_memo_scope();
    let mut local_cache = WalkCache::default();
    let mut cache = Some(cache.unwrap_or(&mut local_cache));
    codesage_protocol::work::checkpoint()?;
    if let Some(b) = budget.as_deref_mut()
        && (b.exhausted || b.over_deadline())
    {
        return Ok(WalkOutcome {
            entries: Vec::new(),
            capped: true,
            edge_counts: HashMap::new(),
            seed_count: 0,
            type_checking_edges: false,
        });
    }
    // One resolution decides both seeds and origin: a union across several
    // definitions would answer a question nobody asked, so an ambiguous
    // target refuses with their handles instead.
    let (resolution, candidates) = resolve_impact_target(db, &req.target, false)?;
    if let Some(error @ TargetError::Ambiguous { .. }) = TargetError::of(&resolution) {
        return Err(error.into());
    }
    let (seed_symbols, mut file_frontier): (Vec<Symbol>, Vec<String>) = match resolution.kind {
        TargetKind::Symbol => (matched_symbols(&resolution, candidates), Vec::new()),
        _ => match resolution.sole().and_then(|c| c.path.clone()) {
            Some(path) => (db.symbols_for_file(&path)?, vec![path]),
            None => (Vec::new(), Vec::new()),
        },
    };
    if seed_symbols.is_empty() && file_frontier.is_empty() {
        return Ok(WalkOutcome {
            entries: Vec::new(),
            capped: false,
            edge_counts: HashMap::new(),
            seed_count: 0,
            type_checking_edges: false,
        });
    }

    let rust_modules_loaded = file_frontier.iter().any(|file| file.ends_with(".rs"))
        || seed_symbols
            .iter()
            .any(|symbol| symbol.file_path.ends_with(".rs"));
    let rust_modules = if rust_modules_loaded {
        match cache.as_deref_mut() {
            Some(cache) => cache.rust_modules(db)?,
            None => Arc::new(crate::rust_modules::RustModules::load(db)?),
        }
    } else {
        Arc::new(crate::rust_modules::RustModules::default())
    };
    let origin_files: HashSet<String> = if file_frontier.is_empty() {
        seed_symbols.iter().map(|s| s.file_path.clone()).collect()
    } else {
        file_frontier.iter().cloned().collect()
    };

    // Per dependent file: shortest distance, the first 10 distinct reasons
    // (the wire projection), and the full set of distinct reasons keyed on
    // (via_symbol, kind, line) so the edge count neither caps at 10 nor
    // double-counts a reason that repeats after the tenth.
    type ReasonKey = (String, ReferenceKind, u32);
    let mut file_reasons: HashMap<String, (u32, Vec<ImpactReason>, HashSet<ReasonKey>)> =
        HashMap::new();
    let mut seed_count = seed_symbols.len();
    let file_imports = if file_frontier.is_empty() {
        Arc::new(FileImports::default())
    } else if let Some(cache) = cache.as_deref_mut() {
        if cache.file_imports.is_none() {
            cache.file_imports = Some(Arc::new(FileImports::load(db)?));
        }
        Arc::clone(
            cache
                .file_imports
                .as_ref()
                .expect("file imports initialized"),
        )
    } else if let Some(b) = budget.as_deref_mut() {
        if b.file_imports.is_none() {
            b.file_imports = Some(Arc::new(FileImports::load(db)?));
        }
        Arc::clone(b.file_imports.as_ref().expect("file imports initialized"))
    } else {
        Arc::new(FileImports::load(db)?)
    };
    if let Some(modules) = &file_imports.go_modules
        && let Some(cache) = cache.as_deref_mut()
    {
        cache.go_calls.use_modules(modules);
    }
    let indexed = if file_imports.c_family {
        cache
            .as_deref_mut()
            .expect("walk cache initialized")
            .indexed_files(db)?
    } else {
        Arc::new(HashSet::new())
    };
    let mut visited_files = HashSet::new();
    let mut frontier: Vec<Symbol> = seed_symbols;
    let mut visited_symbols: HashSet<DefinitionKey> = HashSet::new();
    let mut frontier_capped = false;
    let mut type_checking_edges = false;

    for depth in 1..=req.depth as u32 {
        codesage_protocol::work::checkpoint()?;
        let mut next_files = Vec::new();
        let mut pending_callers: Vec<(String, Option<String>, u32, u32)> = Vec::new();
        let mut budget_spent = false;
        let mut level: Vec<(&Symbol, Arc<Vec<Reference>>)> = Vec::new();
        if let Some(b) = budget.as_deref_mut() {
            let mut priced: Vec<(usize, usize)> = Vec::new();
            for (idx, sym) in frontier.iter().enumerate() {
                codesage_protocol::work::checkpoint()?;
                // Pricing alone can exhaust the deadline on wide frontiers.
                if idx % 256 == 0 && b.over_deadline() {
                    break;
                }
                if !visited_symbols.insert(symbol_identity_key(sym)) {
                    continue;
                }
                priced.push((b.cost(db, sym)?, idx));
            }
            priced.sort_unstable();
            let mut admitted = vec![false; frontier.len()];
            for (cost, idx) in priced {
                codesage_protocol::work::checkpoint()?;
                if cost > b.remaining {
                    b.exhausted = true;
                    break;
                }
                b.charge(cost);
                admitted[idx] = true;
            }
            for (idx, sym) in frontier.iter().enumerate() {
                if !admitted[idx] {
                    codesage_protocol::work::checkpoint()?;
                    continue;
                }
                if b.over_deadline() {
                    break;
                }
                let rows = match cache.as_deref_mut() {
                    Some(cache) => {
                        let Some(rows) = cache.references_until(db, sym, b.deadline)? else {
                            b.over_deadline();
                            break;
                        };
                        rows
                    }
                    None => Arc::new(references_for_symbol(db, sym)?),
                };
                level.push((sym, rows));
            }
            budget_spent = b.exhausted;
        } else {
            for sym in &frontier {
                codesage_protocol::work::checkpoint()?;
                if !visited_symbols.insert(symbol_identity_key(sym)) {
                    continue;
                }
                let rows = match cache.as_deref_mut() {
                    Some(cache) => cache.references(db, sym)?,
                    None => Arc::new(references_for_symbol(db, sym)?),
                };
                level.push((sym, rows));
            }
        }
        // Same-named seeds that share one reference list repeat every effect
        // below: same reasons, same callers, same files.
        let mut walked: HashSet<(&str, *const Vec<Reference>)> = HashSet::new();
        for (sym, refs) in &level {
            codesage_protocol::work::checkpoint()?;
            if !walked.insert((sym.name.as_str(), Arc::as_ptr(refs))) {
                continue;
            }
            #[cfg(test)]
            if let Some(cache) = cache.as_deref_mut() {
                cache.walked_rows += refs.len();
            }
            for r in refs.iter() {
                codesage_protocol::work::checkpoint()?;
                if origin_files.contains(&r.from_file) || (runtime_only && r.type_checking) {
                    continue;
                }
                type_checking_edges |= r.type_checking;
                let entry = file_reasons
                    .entry(r.from_file.clone())
                    .or_insert_with(|| (depth, Vec::new(), HashSet::new()));
                if entry.0 > depth {
                    entry.0 = depth;
                }
                // Same-named seeds can repeat a row; duplicates must not inflate ranking.
                let reason = ImpactReason {
                    via_symbol: sym.name.clone(),
                    kind: r.kind,
                    line: r.line,
                };
                let distinct =
                    entry
                        .2
                        .insert((reason.via_symbol.clone(), reason.kind, reason.line));
                if distinct && entry.1.len() < 10 {
                    entry.1.push(reason);
                }
                if depth < req.depth as u32 {
                    if matches!(req.target, ImpactTarget::File { .. }) {
                        next_files.push(r.from_file.clone());
                    }
                    pending_callers.push((
                        r.from_file.clone(),
                        r.from_symbol.clone(),
                        r.line,
                        r.col,
                    ));
                }
            }
        }

        for file in &file_frontier {
            codesage_protocol::work::checkpoint()?;
            if !visited_files.insert(file.clone()) {
                continue;
            }
            if let Some(b) = budget.as_deref_mut() {
                if b.exhausted || b.over_deadline() || file_imports.rows.len() > b.remaining {
                    b.exhausted = true;
                    budget_spent = true;
                    break;
                }
                b.charge(file_imports.rows.len());
            }
            let cached_matches = cache
                .as_deref()
                .and_then(|cache| cache.import_matches.get(file))
                .cloned();
            let mut matches = Vec::new();
            // Rows no shape lets `file` match are never visited.
            let candidates = match &cached_matches {
                Some(_) => Vec::new(),
                None => file_imports.rows_to_match(file),
            };
            for index in 0..cached_matches
                .as_ref()
                .map_or(candidates.len(), |rows| rows.len())
            {
                codesage_protocol::work::checkpoint()?;
                if index % 256 == 0
                    && let Some(b) = budget.as_deref_mut()
                    && b.over_deadline()
                {
                    budget_spent = true;
                    break;
                }
                let reference_index = match &cached_matches {
                    Some(rows) => rows[index],
                    None => candidates[index],
                };
                let r = &file_imports.rows[reference_index];
                let shape = file_imports.shapes[reference_index];
                if cached_matches.is_none()
                    && shape == FileImportShape::Python
                    && !file_imports
                        .python_targets(
                            db,
                            reference_index,
                            cache.as_deref_mut().expect("walk cache initialized"),
                        )?
                        .iter()
                        .any(|target| target == file)
                {
                    continue;
                }
                if cached_matches.is_none()
                    && match shape {
                        FileImportShape::NoFile => {
                            unreachable!("rows_to_match never returns a NoFile row")
                        }
                        FileImportShape::PathMatched(_) => !cache
                            .as_deref_mut()
                            .expect("walk cache initialized")
                            .path_row_loads(
                                &file_imports,
                                reference_index,
                                file,
                                &rust_modules,
                                rust_modules_loaded,
                                &indexed,
                            ),
                        FileImportShape::Python
                        | FileImportShape::JsPath
                        | FileImportShape::GoPackage => false,
                    }
                {
                    continue;
                }
                if cache.is_some() && cached_matches.is_none() {
                    matches.push(reference_index);
                }
                if origin_files.contains(&r.from_file) || (runtime_only && r.type_checking) {
                    continue;
                }
                type_checking_edges |= r.type_checking;
                seed_count = seed_count.max(1);
                let entry = file_reasons
                    .entry(r.from_file.clone())
                    .or_insert_with(|| (depth, Vec::new(), HashSet::new()));
                entry.0 = entry.0.min(depth);
                if entry.2.insert((r.to_name.clone(), r.kind, r.line)) && entry.1.len() < 10 {
                    entry.1.push(ImpactReason {
                        via_symbol: r.to_name.clone(),
                        kind: r.kind,
                        line: r.line,
                    });
                }
                if depth < req.depth as u32 {
                    next_files.push(r.from_file.clone());
                    pending_callers.push((
                        r.from_file.clone(),
                        r.from_symbol.clone(),
                        r.line,
                        r.col,
                    ));
                }
            }
            if !budget_spent
                && cached_matches.is_none()
                && let Some(cache) = cache.as_deref_mut()
            {
                cache.remember_imports(file, matches);
            }
        }

        if budget_spent {
            frontier_capped = true;
            break;
        }
        if pending_callers.is_empty() && next_files.is_empty() {
            break;
        }

        let distinct_files: Vec<String> = {
            let mut set: HashSet<String> = HashSet::new();
            pending_callers.iter().for_each(|(f, _, _, _)| {
                set.insert(f.clone());
            });
            set.into_iter().collect()
        };
        // Caller hydration is not included in the step price.
        if let Some(b) = budget.as_deref_mut()
            && b.over_deadline()
        {
            frontier_capped = true;
            break;
        }
        let syms_by_file = cache
            .as_deref_mut()
            .expect("walk cache initialized")
            .caller_symbols
            .get(db, &distinct_files)?;

        let mut next_frontier: Vec<Symbol> = Vec::new();
        for (from_file, from_symbol, line, col) in &pending_callers {
            codesage_protocol::work::checkpoint()?;
            let Some(syms) = syms_by_file.get(from_file) else {
                continue;
            };
            // Prefer the recorded owner over enclosing classes or functions.
            if let Some(qn) = from_symbol
                && let Some(s) = syms
                    .iter()
                    .find(|s| &s.qualified_name == qn && symbol_contains_position(s, *line, *col))
            {
                next_frontier.push(s.clone());
                continue;
            }
            // Fallback for references with no recorded enclosing symbol: the
            // innermost symbol whose range contains the reference position.
            let mut best: Option<&Symbol> = None;
            for s in syms.iter() {
                codesage_protocol::work::checkpoint()?;
                if symbol_contains_position(s, *line, *col) {
                    let start = (s.line_start, s.col_start);
                    match best {
                        Some(b)
                            if (b.line_start, b.col_start) > start
                                || ((b.line_start, b.col_start) == start
                                    && (b.line_end, b.col_end) <= (s.line_end, s.col_end)) => {}
                        _ => best = Some(s),
                    }
                }
            }
            if let Some(s) = best {
                next_frontier.push(s.clone());
            }
        }

        let mut seen_symbols: HashSet<DefinitionKey> = HashSet::new();
        next_frontier.retain(|s| seen_symbols.insert(symbol_identity_key(s)));
        if next_frontier.len() > max_frontier {
            tracing::debug!(
                frontier = next_frontier.len(),
                cap = max_frontier,
                depth,
                "impact_analysis frontier capped"
            );
            next_frontier.truncate(max_frontier);
            frontier_capped = true;
        }

        next_files.sort();
        next_files.dedup();
        next_files.retain(|file| !visited_files.contains(file));
        if next_files.len() > max_frontier {
            next_files.truncate(max_frontier);
            frontier_capped = true;
        }
        if next_frontier.is_empty() && next_files.is_empty() {
            break;
        }
        frontier = next_frontier;
        file_frontier = next_files;
    }

    let edge_counts: HashMap<String, u32> = file_reasons
        .iter()
        .map(|(path, (_, _, edges))| (path.clone(), edges.len() as u32))
        .collect();
    let mut entries: Vec<ImpactEntry> = file_reasons
        .into_iter()
        .map(|(path, (distance, reasons, _))| {
            let category = FileCategory::classify(&path);
            ImpactEntry {
                handle: Handle::file(path.as_str())
                    .map(|h| h.to_string())
                    .unwrap_or_default(),
                file_path: path,
                distance,
                category,
                reasons,
            }
        })
        .filter(|e| !req.source_only || e.category == FileCategory::Source)
        .collect();

    // Break ties before callers truncate, keeping identical queries deterministic.
    entries.sort_by(|a, b| {
        a.distance
            .cmp(&b.distance)
            .then_with(|| b.reasons.len().cmp(&a.reasons.len()))
            .then_with(|| a.file_path.cmp(&b.file_path))
    });
    Ok(WalkOutcome {
        entries,
        capped: frontier_capped
            || file_imports.go_headers_capped
            || cache.as_ref().is_some_and(|cache| cache.context_capped()),
        edge_counts,
        seed_count,
        type_checking_edges,
    })
}

/// Cap on `sibling_symbols` to keep dense files from blowing up the response.
const SIBLING_SYMBOL_CAP: usize = 60;

/// `impact_analysis` plus the adaptive extras requested via [`ImpactOptions`]:
/// forward dependencies, same-file sibling symbols, a result `limit`, and a
/// `summary_only` rollup. With all options default, the `results` field equals
/// the classic `impact_analysis` output.
pub fn impact_analysis_report(
    db: &Database,
    req: &ImpactRequest,
    opts: &ImpactOptions,
) -> Result<ImpactReport> {
    let (resolution, candidates) = require_impact_target(db, &req.target)?;
    let (mut entries, bounded) = impact_analysis_walk(db, req, MAX_FRONTIER)?;

    // Summary reflects the full result set, before any limit truncation.
    let summary = if opts.summary_only {
        Some(build_impact_summary(&entries))
    } else {
        None
    };

    let mut truncated = false;
    if let Some(limit) = opts.limit
        && entries.len() > limit
    {
        entries.truncate(limit);
        truncated = true;
    }

    if opts.summary_only {
        for e in &mut entries {
            e.reasons.truncate(1);
        }
    }

    let mut forward_dependencies = Vec::new();
    let mut sibling_symbols = Vec::new();
    if opts.include_forward || opts.include_siblings {
        let (target_files, target_name) = impact_target_files(&resolution, candidates);
        if opts.include_forward {
            let mut fwd: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
            for f in &target_files {
                codesage_protocol::work::checkpoint()?;
                // Avoid the wrapper's imported_by resolution; only imports are needed.
                // Test-scope targets sit in `test_imports`, so a test file's
                // forward deps live entirely in that second list.
                let deps = db.list_file_dependencies(f)?;
                for imp in deps.imports.into_iter().chain(deps.test_imports) {
                    fwd.insert(imp);
                }
            }
            for f in &target_files {
                fwd.remove(f);
            }
            forward_dependencies = fwd.into_iter().collect();
        }
        if opts.include_siblings {
            sibling_symbols = collect_sibling_symbols(db, target_name.as_deref(), &target_files)?;
        }
    }

    Ok(ImpactReport {
        bounded,
        results: entries,
        forward_dependencies,
        sibling_symbols,
        truncated,
        summary,
        counts_floor: true,
    })
}

/// The files a resolved target lives in, and the bare name to exclude from
/// its siblings (`None` for a file target).
fn impact_target_files(
    resolution: &TargetResolution,
    symbols: Vec<Symbol>,
) -> (Vec<String>, Option<String>) {
    if resolution.kind != TargetKind::Symbol {
        let files = resolution
            .sole()
            .and_then(|c| c.path.clone())
            .into_iter()
            .collect();
        return (files, None);
    }
    let symbols = matched_symbols(resolution, symbols);
    let mut files: Vec<String> = symbols.iter().map(|s| s.file_path.clone()).collect();
    files.sort();
    files.dedup();
    (files, symbols.first().map(|s| s.name.clone()))
}

/// Symbols defined in the target's file(s), excluding the target symbol itself.
/// Repetitive same-name definitions (overloads) collapse to one entry, and the
/// list is capped at [`SIBLING_SYMBOL_CAP`].
fn collect_sibling_symbols(
    db: &Database,
    target_name: Option<&str>,
    target_files: &[String],
) -> Result<Vec<SiblingSymbol>> {
    let mut seen_names: HashSet<String> = HashSet::new();
    let mut out: Vec<SiblingSymbol> = Vec::new();
    for f in target_files {
        codesage_protocol::work::checkpoint()?;
        for s in db.symbols_for_file(f)? {
            codesage_protocol::work::checkpoint()?;
            if let Some(n) = target_name
                && (s.name == n || s.qualified_name == n)
            {
                continue;
            }
            let key = format!("{}::{}", s.kind.as_str(), s.name);
            if !seen_names.insert(key) {
                continue;
            }
            out.push(SiblingSymbol {
                handle: s.try_handle().map(|h| h.to_string()).unwrap_or_default(),
                name: s.name,
                kind: s.kind,
                line: s.line_start,
            });
            if out.len() >= SIBLING_SYMBOL_CAP {
                break;
            }
        }
        if out.len() >= SIBLING_SYMBOL_CAP {
            break;
        }
    }
    out.sort_by_key(|s| s.line);
    Ok(out)
}

fn build_impact_summary(entries: &[ImpactEntry]) -> ImpactSummary {
    let mut by_distance: HashMap<u32, usize> = HashMap::new();
    let (mut src, mut test, mut cfg) = (0usize, 0usize, 0usize);
    for e in entries {
        *by_distance.entry(e.distance).or_insert(0) += 1;
        match e.category {
            FileCategory::Source => src += 1,
            FileCategory::Test => test += 1,
            FileCategory::Config => cfg += 1,
        }
    }
    let mut by_distance: Vec<DistanceCount> = by_distance
        .into_iter()
        .map(|(distance, count)| DistanceCount { distance, count })
        .collect();
    by_distance.sort_by_key(|d| d.distance);
    let by_category: Vec<CategoryCount> = [
        (FileCategory::Source, src),
        (FileCategory::Test, test),
        (FileCategory::Config, cfg),
    ]
    .into_iter()
    .filter(|(_, count)| *count > 0)
    .map(|(category, count)| CategoryCount { category, count })
    .collect();
    ImpactSummary {
        total_affected: entries.len(),
        by_distance,
        by_category,
    }
}

pub(crate) fn references_for_symbol(db: &Database, sym: &Symbol) -> Result<Vec<Reference>> {
    // Source references may use a bare spelling even for qualified definitions.
    // Tail lookup admits both; import-aware resolution filters candidates below.
    let raw = crate::construction::references_for_symbol(db, sym, &mut || {
        Ok(Arc::new(crate::rust_modules::RustModules::load(db)?))
    })?;
    resolve_references_to_symbol(db, sym, raw, None)
}

/// Rows sharing a Go method's name from which reading the import graph is
/// cheaper than binding each receiver.
const GO_METHOD_ROWS_UNFILTERED: usize = 256;

/// Second half of [`references_for_symbol`]: keep only the raw rows whose
/// callsite actually resolves to `sym`.
fn resolve_references_to_symbol(
    db: &Database,
    sym: &Symbol,
    raw: impl Into<crate::construction::RawReferences>,
    mut shared: Option<&mut WalkCache>,
) -> Result<Vec<Reference>> {
    // A reverse edge must agree with forward import-aware resolution.
    // Cache repeated (caller file, spelling) lookups.
    let raw = raw.into();
    let mut out = Vec::new();
    let mut cache = HashMap::new();
    // Rows of one file and spelling are adjacent, so most need no lookup.
    let mut last: Option<((&str, &str), bool)> = None;
    let mut local = WalkCache::default();
    let identity = symbol_identity_key(sym);
    let go_method = sym.kind == SymbolKind::Method && sym.file_path.ends_with(".go");
    let dependents = if go_method && raw.len() > GO_METHOD_ROWS_UNFILTERED {
        shared
            .as_deref_mut()
            .unwrap_or(&mut local)
            .go_calls
            .dependent_packages(db, crate::go_modules::directory(&sym.file_path))?
    } else {
        None
    };
    for r in raw.iter() {
        codesage_protocol::work::checkpoint()?;
        if let Some(dependents) = &dependents
            && !dependents.contains(crate::go_modules::directory(&r.from_file))
        {
            continue;
        }
        if !crate::go_modules::selector_may_target(r, sym)
            && !(sym.kind == SymbolKind::Method && db.python_reference_binding(r)?.is_some())
        {
            continue;
        }
        if needs_reference_resolution(r) {
            let resolved = shared
                .as_deref_mut()
                .unwrap_or(&mut local)
                .resolve_reference_within(db, r, Some(&identity))?;
            if !resolved.is_empty() {
                out.push(r.clone());
            }
            continue;
        }
        if crate::bundle::is_package_import(r.kind, &r.from_file, &r.to_name) {
            continue;
        }
        let key = (r.from_file.as_str(), r.to_name.as_str());
        let named = match last {
            Some((known, named)) if known == key => named,
            _ => {
                let resolved = match cache.entry(key) {
                    std::collections::hash_map::Entry::Occupied(known) => known.into_mut(),
                    std::collections::hash_map::Entry::Vacant(open) => {
                        open.insert(match shared.as_deref_mut() {
                            Some(shared) => shared.resolve(db, &r.from_file, &r.to_name)?,
                            None => resolved_definition_keys(db, &r.from_file, &r.to_name)?,
                        })
                    }
                };
                resolved.contains(&identity)
            }
        };
        last = Some((key, named));
        if named {
            out.push(r.clone());
        }
    }
    Ok(out)
}

pub(crate) fn needs_reference_resolution(row: &Reference) -> bool {
    codesage_protocol::python::is_python_path(&row.from_file)
        || codesage_parser::detect::is_extensionless(std::path::Path::new(&row.from_file))
        || crate::go_modules::scoped_reference(row)
        || crate::blood_names::scoped_reference(row)
        || crate::blood_names::unbound_name(row)
        || crate::bundle::is_js_private_reference(row)
        || matches!(
            row.kind,
            ReferenceKind::Instantiation | ReferenceKind::FunctionValue | ReferenceKind::ValueUse
        )
        || (row.from_file.ends_with(".rs")
            && matches!(
                row.kind,
                ReferenceKind::Call | ReferenceKind::MacroCall | ReferenceKind::TypeHint
            ))
}

fn resolved_definition_keys(
    db: &Database,
    caller_file: &str,
    spelling: &str,
) -> Result<ResolvedDefinitions> {
    Ok(definition_keys(resolve_callee_definitions(
        db,
        caller_file,
        spelling,
    )?))
}

fn definition_keys(symbols: Vec<Symbol>) -> ResolvedDefinitions {
    Arc::new(
        symbols
            .into_iter()
            .map(|sym| {
                (
                    sym.file_path,
                    sym.qualified_name,
                    sym.line_start,
                    sym.col_start,
                    sym.kind,
                )
            })
            .collect(),
    )
}

/// Hash of each row's callsite position (file, line, column), used to find
/// an equal list already retained by [`WalkCache::references`]; equality is
/// still checked on the whole rows.
fn reference_list_fingerprint(rows: &[Reference]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for row in rows {
        row.from_file.hash(&mut hasher);
        row.line.hash(&mut hasher);
        row.col.hash(&mut hasher);
    }
    hasher.finish()
}

/// Source columns separate same-line methods; kind separates macro and value namespaces.
pub(crate) fn symbol_identity_key(sym: &Symbol) -> DefinitionKey {
    (
        sym.file_path.clone(),
        sym.qualified_name.clone(),
        sym.line_start,
        sym.col_start,
        sym.kind,
    )
}

pub(crate) fn reference_within_symbol(reference: &Reference, symbol: &Symbol) -> bool {
    reference.from_file == symbol.file_path
        && symbol_contains_position(symbol, reference.line, reference.col)
}

fn symbol_contains_position(symbol: &Symbol, line: u32, col: u32) -> bool {
    let position = (line, col);
    (symbol.line_start, symbol.col_start) <= position
        && position < (symbol.line_end, symbol.col_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_include_deadline_does_not_cache_an_incomplete_reference_walk() {
        let root = std::path::PathBuf::from(
            std::env::var_os("CARGO_MANIFEST_DIR").expect("run tests with Cargo"),
        )
        .join("tests/fixtures/visibility/c");
        let db = Database::open_in_memory().unwrap();
        crate::full_index(&root, &db, &[], false).unwrap();
        let definitions = db.find_symbols("clamp", None).unwrap();
        let [header_static] = definitions.as_slice() else {
            panic!("expected one clamp definition: {definitions:?}");
        };
        let mut cache = WalkCache::default();
        assert!(
            cache
                .references_until(&db, header_static, Some(Instant::now()))
                .unwrap()
                .is_none()
        );
        assert!(
            !cache
                .references
                .contains_key(&symbol_identity_key(header_static))
        );
        let rows = cache.references(&db, header_static).unwrap();
        assert!(rows.iter().any(|row| row.from_file == "main.c"));
        assert!(rows.iter().any(|row| row.from_file == "util.c"));
    }

    #[test]
    fn same_line_static_constructor_has_no_instance_call_in_either_cache_order() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join(".codesage")).unwrap();
        std::fs::write(
            root.path().join("models.js"),
            "export class C { constructor() {} static constructor() {} }\n",
        )
        .unwrap();
        std::fs::write(
            root.path().join("use.js"),
            "import { C } from './models.js';\nfunction run() { new C(); }\n",
        )
        .unwrap();
        let db = Database::open(&root.path().join(".codesage/index.db")).unwrap();
        crate::full_index(root.path(), &db, &[], false).unwrap();
        let methods = db.find_symbols("constructor", None).unwrap();
        assert_eq!(methods.len(), 2);
        assert_ne!(methods[0].col_start, methods[1].col_start);
        for reverse in [false, true] {
            let mut methods = methods.clone();
            if reverse {
                methods.reverse();
            }
            let mut cache = WalkCache::default();
            for method in methods
                .iter()
                .chain(methods.iter().rev())
                .chain(methods.iter())
            {
                let is_static = method
                    .signature
                    .as_ref()
                    .unwrap()
                    .declaration
                    .starts_with("static ");
                let expected = usize::from(!is_static);
                let cold = references_for_symbol(&db, method).unwrap();
                let warm = cache.references(&db, method).unwrap();
                assert_eq!(cold.len(), expected, "{method:?}: {cold:?}");
                assert_eq!(warm.len(), expected, "{method:?}: {warm:?}");
                assert!(warm.iter().all(
                    |row| row.kind == ReferenceKind::Instantiation && row.from_file == "use.js"
                ));
            }
        }
        let risk = crate::assess_risk(&db, "models.js").unwrap();
        let methods: Vec<_> = risk
            .top_symbols
            .iter()
            .filter(|symbol| symbol.name == "constructor")
            .collect();
        assert_eq!(methods.len(), 2);
        assert!(
            methods
                .iter()
                .all(|symbol| !symbol.shared && !symbol.bounded)
        );
        assert_eq!(
            methods
                .iter()
                .filter(|symbol| symbol.why.contains("1 refs"))
                .count(),
            1
        );
        assert_eq!(
            methods
                .iter()
                .filter(|symbol| symbol.why.contains("0 refs"))
                .count(),
            1
        );
    }

    #[test]
    fn rust_same_line_namespace_candidates_remain_distinct_in_a_warm_cache() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("src")).unwrap();
        std::fs::create_dir(root.path().join(".codesage")).unwrap();
        for (path, source) in [
            (
                "Cargo.toml",
                "[package]\nname = \"namespaces\"\nversion = \"0.0.0\"\nedition = \"2024\"\n[workspace]\n",
            ),
            (
                "src/lib.rs",
                "#[macro_export] macro_rules! dual { () => {} } pub fn dual() {}\npub mod caller;\n",
            ),
            (
                "src/caller.rs",
                "pub fn run() { crate::dual!(); crate::dual(); }\n",
            ),
        ] {
            std::fs::write(root.path().join(path), source).unwrap();
        }
        let db = Database::open(&root.path().join(".codesage/index.db")).unwrap();
        crate::full_index(root.path(), &db, &[], false).unwrap();
        let rows = db.find_references("dual", None).unwrap();
        assert_eq!(rows.len(), 2);
        for reverse in [false, true] {
            let mut rows = rows.clone();
            if reverse {
                rows.reverse();
            }
            let mut cache = WalkCache::default();
            for row in rows.iter().chain(rows.iter().rev()).chain(rows.iter()) {
                let candidates = cache.resolve_reference(&db, row).unwrap();
                assert_eq!(candidates.len(), 1, "{row:?}: {candidates:?}");
                assert_eq!(
                    candidates[0].kind,
                    match row.kind {
                        ReferenceKind::MacroCall => codesage_protocol::SymbolKind::Macro,
                        ReferenceKind::Call => codesage_protocol::SymbolKind::Function,
                        _ => panic!("unexpected reference: {row:?}"),
                    }
                );
            }
            let mut symbols = db.find_symbols("dual", None).unwrap();
            assert_eq!(symbols.len(), 2);
            if reverse {
                symbols.reverse();
            }
            for symbol in symbols
                .iter()
                .chain(symbols.iter().rev())
                .chain(symbols.iter())
            {
                let expected_kind = match symbol.kind {
                    SymbolKind::Macro => ReferenceKind::MacroCall,
                    SymbolKind::Function => ReferenceKind::Call,
                    _ => panic!("unexpected symbol: {symbol:?}"),
                };
                let cold = references_for_symbol(&db, symbol).unwrap();
                let warm = cache.references(&db, symbol).unwrap();
                assert_eq!(cold.len(), 1, "{symbol:?}: {cold:?}");
                assert_eq!(warm.len(), 1, "{symbol:?}: {warm:?}");
                assert_eq!(cold[0].kind, expected_kind);
                assert_eq!(warm[0].kind, expected_kind);
            }
        }
    }

    fn setup_resolution_project() -> (Database, Vec<Symbol>) {
        let db = Database::open_in_memory().unwrap();
        db.execute_raw_for_tests(
            "INSERT INTO files (id, path, language, content_hash) VALUES
                (1, 'base.ts', 'typescript', 'base'),
                (2, 'other.ts', 'typescript', 'other'),
                (3, 'caller.ts', 'typescript', 'caller'),
                (4, 'orphan.ts', 'typescript', 'orphan');
             INSERT INTO symbols
                (file_id, name, qualified_name, kind, line_start, line_end, col_start, col_end)
                VALUES (1, 'anchor', 'anchor', 'function', 1, 1, 0, 20),
                       (2, 'anchor', 'anchor', 'function', 1, 1, 0, 20);
             INSERT INTO refs (from_file_id, to_name, to_name_tail, kind, line, col) VALUES
                (3, './base', 'base', 'import', 1, 0),
                (3, 'anchor', 'anchor', 'call', 2, 0),
                (3, 'anchor', 'anchor', 'call', 3, 0),
                (4, 'anchor', 'anchor', 'call', 1, 0),
                (4, 'anchor', 'anchor', 'call', 2, 0);",
        )
        .unwrap();
        let mut symbols = db.find_symbols("anchor", None).unwrap();
        symbols.sort_by(|a, b| a.file_path.cmp(&b.file_path));
        assert_eq!(symbols.len(), 2);
        (db, symbols)
    }

    #[test]
    fn reference_candidates_resolve_each_key_once_within_the_reference_budget() {
        let (db, _) = setup_resolution_project();
        let mut rows = db.find_references("anchor", None).unwrap();
        rows.sort_by(|a, b| (a.line, &a.from_file).cmp(&(b.line, &b.from_file)));
        let files: Vec<&str> = rows.iter().map(|row| row.from_file.as_str()).collect();
        assert_eq!(files, ["orphan.ts", "caller.ts", "orphan.ts", "caller.ts"]);
        let cold: Vec<Vec<Symbol>> = rows
            .iter()
            .map(|row| WalkCache::default().resolve_reference(&db, row).unwrap())
            .collect();
        assert_eq!(cold[1].len(), 1);
        assert_eq!(cold[1][0].file_path, "base.ts");
        let charge = |row: &Reference, candidates: &Vec<Symbol>| {
            codesage_protocol::symbols_heap_bytes(candidates)
                + std::mem::size_of::<(String, String, ReferenceKind)>()
                + row.from_file.len()
                + row.to_name.len()
        };

        let warm_imports = |cache: &mut WalkCache| {
            for file in ["caller.ts", "orphan.ts"] {
                cache.caller_imports(&db, file).unwrap();
            }
            assert_eq!(cache.caller_imports.rows.len(), 2);
            assert_eq!((cache.entry_count(), cache.reference_bytes), (0, 0));
        };

        // Interleaved keys: each resolves once and stays retained.
        let mut cache = WalkCache::default();
        warm_imports(&mut cache);
        for (row, expected) in rows.iter().zip(&cold) {
            assert_eq!(&cache.resolve_reference(&db, row).unwrap(), expected);
        }
        assert_eq!(cache.reference_candidate_loads, 2);
        assert_eq!(cache.reference_candidates.len(), 2);
        assert_eq!(cache.entry_count(), 2);
        assert_eq!(
            cache.reference_bytes,
            charge(&rows[0], &cold[0]) + charge(&rows[1], &cold[1])
        );

        // One free entry slot: only the first key is retained; the second
        // lives in the last-answer slot, which a retained hit leaves intact.
        let mut cache = WalkCache::default();
        warm_imports(&mut cache);
        for index in 0..WalkCache::MAX_SYMBOLS - 1 {
            cache
                .import_matches
                .insert(index.to_string(), Arc::new(Vec::new()));
        }
        for (row, expected) in rows.iter().zip(&cold) {
            assert_eq!(&cache.resolve_reference(&db, row).unwrap(), expected);
        }
        assert_eq!(cache.reference_candidates.len(), 1);
        assert_eq!(cache.entry_count(), WalkCache::MAX_SYMBOLS);
        assert_eq!(cache.reference_candidate_loads, 2);

        // Over the byte budget nothing is retained; only an adjacent repeat
        // of the same key reuses the last answer.
        let mut cache = WalkCache {
            reference_bytes: WalkCache::MAX_REFERENCE_BYTES,
            ..WalkCache::default()
        };
        for index in [0, 2, 1, 3] {
            assert_eq!(
                cache.resolve_reference(&db, &rows[index]).unwrap(),
                cold[index]
            );
        }
        assert!(cache.reference_candidates.is_empty());
        assert_eq!(cache.reference_bytes, WalkCache::MAX_REFERENCE_BYTES);
        assert_eq!(cache.reference_candidate_loads, 2);
    }

    fn assert_same_references(actual: &[Reference], expected: &[Reference]) {
        assert_eq!(
            serde_json::to_value(actual).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
    }

    #[test]
    fn path_row_candidates_keep_walks_with_and_without_rust_modules_apart() {
        let row = Reference {
            macro_mask: 0,
            from_file: "src/nested/child.rs".to_string(),
            from_symbol: None,
            to_name: "crate::api".to_string(),
            kind: ReferenceKind::Import,
            line: 1,
            col: 0,
            lazy: false,
            type_checking: false,
            to: None,
            from_line: None,
            is_test: false,
        };
        let loaded = crate::rust_modules::tests::candidate_context();
        let unloaded = crate::rust_modules::RustModules::default();
        let indexed = HashSet::new();
        let targets = ["src/api.rs", "src/api/mod.rs", "src/lib.rs", "src/main.rs"];
        let imports = FileImports {
            rows: vec![row.clone()],
            shapes: vec![FileImportShape::PathMatched(0)],
            path_rows: 1,
            ..FileImports::default()
        };
        for loaded_first in [false, true] {
            let mut cache = WalkCache::default();
            let order = if loaded_first {
                [(&loaded, true), (&unloaded, false)]
            } else {
                [(&unloaded, false), (&loaded, true)]
            };
            for (modules, modules_loaded) in order {
                for target in targets {
                    assert_eq!(
                        cache.path_row_loads(
                            &imports,
                            0,
                            target,
                            modules,
                            modules_loaded,
                            &indexed
                        ),
                        import_ref_targets_file_with_indexed(
                            &row.to_name,
                            &row.from_file,
                            target,
                            modules,
                            &indexed
                        ),
                        "{target} with modules loaded: {modules_loaded}"
                    );
                }
            }
            // The crate's declared root is lib.rs; only the fallback admits main.rs.
            assert!(cache.path_row_loads(&imports, 0, "src/main.rs", &unloaded, false, &indexed));
            assert!(!cache.path_row_loads(&imports, 0, "src/main.rs", &loaded, true, &indexed));
        }
    }

    #[test]
    fn rows_to_match_equals_the_full_scan_filter() {
        let db = Database::open_in_memory().unwrap();
        db.execute_raw_for_tests(
            "INSERT INTO files (id, path, language, content_hash) VALUES
                (1, 'py/a.py', 'python', 'a'),
                (2, 'src/a.c', 'c', 'b'),
                (3, 'web/m.ts', 'typescript', 'c'),
                (4, 'web/n.ts', 'typescript', 'd'),
                (5, 'web/lib/x.ts', 'typescript', 'e'),
                (6, 'web/y.ts', 'typescript', 'f'),
                (7, 'app/e.ts', 'typescript', 'g'),
                (8, 'src/m.ts', 'typescript', 'h'),
                (9, 'tail/p.py', 'python', 'i');
             INSERT INTO refs (from_file_id, to_name, to_name_tail, kind, line, col) VALUES
                (3, './lib/x', 'x', 'import', 1, 0),
                (1, 'pkg.mod', 'mod', 'import', 1, 0),
                (4, './lib/x', 'x', 'import', 1, 0),
                (2, 'util.h', 'util.h', 'include', 1, 0),
                (2, 'sub/other.h', 'other.h', 'include', 2, 0),
                (3, './y', 'y', 'import', 2, 0),
                (4, '../../../../out', 'out', 'import', 2, 0),
                (6, './lib/x', 'x', 'import', 1, 0),
                (4, 'react', 'react', 'import', 3, 0),
                (1, 'pkg.other', 'other', 'import', 2, 0),
                (7, '../web/lib/x', 'x', 'import', 1, 0),
                (8, '../web/lib/x', 'x', 'import', 1, 0),
                (9, 'pkg.tail', 'tail', 'import', 1, 0);",
        )
        .unwrap();
        let imports = FileImports::load(&db).unwrap();
        let count = |wanted: FileImportShape| {
            imports
                .shapes
                .iter()
                .filter(|shape| std::mem::discriminant(*shape) == std::mem::discriminant(&wanted))
                .count()
        };
        // Every shape is present, so each arm of the filter is exercised.
        assert!(count(FileImportShape::Python) >= 2);
        assert!(count(FileImportShape::PathMatched(0)) >= 2);
        assert!(count(FileImportShape::JsPath) >= 3);
        assert!(count(FileImportShape::NoFile) >= 1);
        let mut js_hits = 0;
        for file in [
            "web/lib/x.ts",
            "web/y.ts",
            "web/lib/x.js",
            "py/a.py",
            "src/util.h",
            "elsewhere/z.ts",
        ] {
            let loading = imports.js_rows_loading(file);
            js_hits += loading.len();
            let scan: Vec<usize> = (0..imports.rows.len())
                .filter(|&index| match imports.shapes[index] {
                    FileImportShape::NoFile => false,
                    FileImportShape::JsPath => loading.binary_search(&index).is_ok(),
                    FileImportShape::GoPackage => false,
                    FileImportShape::Python | FileImportShape::PathMatched(_) => true,
                })
                .collect();
            let rows = imports.rows_to_match(file);
            assert_eq!(rows, scan, "{file}");
            assert!(rows.windows(2).all(|pair| pair[0] < pair[1]), "{file}");
        }
        assert!(js_hits >= 4, "the JsPath arm and the merge saw {js_hits}");
        // Rows with no shape that loads the file are skipped: a file nothing
        // imports keeps only the Python and path rows.
        let none = imports.rows_to_match("elsewhere/z.ts");
        assert_eq!(none, imports.matchable);
        assert!(none.len() < imports.rows.len());
        // JsPath rows interleave with matchable rows in row order: one
        // before the first, one between, one after the last.
        let both = imports.rows_to_match("web/lib/x.ts");
        let kinds: Vec<bool> = both
            .iter()
            .map(|&row| imports.shapes[row] == FileImportShape::JsPath)
            .collect();
        let first_matchable = kinds.iter().position(|js| !js).unwrap();
        let last_matchable = kinds.iter().rposition(|js| !js).unwrap();
        assert!(kinds[..first_matchable].contains(&true));
        assert!(kinds[first_matchable..last_matchable].contains(&true));
        assert!(kinds[last_matchable..].contains(&true));
    }

    #[test]
    fn loaded_path_rows_keep_their_own_candidates() {
        let db = Database::open_in_memory().unwrap();
        db.execute_raw_for_tests(
            "INSERT INTO files (id, path, language, content_hash) VALUES
                (1, 'src/a.c', 'c', 'a'),
                (2, 'src/b.c', 'c', 'b'),
                (3, 'src/x.h', 'c', 'x'),
                (4, 'src/y.h', 'c', 'y'),
                (5, 'web/m.ts', 'typescript', 'm');
             INSERT INTO refs (from_file_id, to_name, to_name_tail, kind, line, col) VALUES
                (1, 'x.h', 'x.h', 'include', 1, 0),
                (2, 'y.h', 'y.h', 'include', 1, 0),
                (5, './n', 'n', 'import', 1, 0);",
        )
        .unwrap();
        let imports = FileImports::load(&db).unwrap();
        let modules = crate::rust_modules::RustModules::default();
        let mut cache = WalkCache::default();
        let indexed = cache.indexed_files(&db).unwrap();
        let mut path_rows = 0;
        for _ in 0..2 {
            for target in ["src/x.h", "src/y.h"] {
                for (index, shape) in imports.shapes.iter().enumerate() {
                    let FileImportShape::PathMatched(_) = *shape else {
                        continue;
                    };
                    path_rows += 1;
                    let row = &imports.rows[index];
                    assert_eq!(
                        cache.path_row_loads(&imports, index, target, &modules, false, &indexed),
                        import_ref_targets_file_with_indexed(
                            &row.to_name,
                            &row.from_file,
                            target,
                            &modules,
                            &indexed
                        ),
                        "{} -> {target}",
                        row.from_file
                    );
                }
            }
        }
        assert_eq!(path_rows, 8);
    }

    #[test]
    fn path_row_candidates_are_charged_to_the_import_target_budget() {
        let row = |from_file: &str, to_name: &str| Reference {
            macro_mask: 0,
            from_file: from_file.to_string(),
            from_symbol: None,
            to_name: to_name.to_string(),
            kind: ReferenceKind::Import,
            line: 1,
            col: 0,
            lazy: false,
            type_checking: false,
            to: None,
            from_line: None,
            is_test: false,
        };
        // A JS row ahead of the path rows takes no slot and is matched per
        // target; row 2 has no target-independent candidates.
        let imports = FileImports {
            rows: vec![
                row("web/a.ts", "./b"),
                row("src/a.c", "util.h"),
                row("src/nested/child.rs", "../api"),
            ],
            shapes: vec![
                FileImportShape::JsPath,
                FileImportShape::PathMatched(0),
                FileImportShape::PathMatched(1),
            ],
            path_rows: 2,
            ..FileImports::default()
        };
        let modules = crate::rust_modules::RustModules::default();
        let indexed: HashSet<String> = ["src/util.h".to_string()].into();
        let slot_bytes = 2 * std::mem::size_of::<Option<Option<Vec<String>>>>();
        let candidates =
            crate::bundle::import_ref_file_candidates("util.h", "src/a.c", &modules, &indexed)
                .expect("C includes have target-independent candidates");
        let candidate_bytes = candidates.iter().fold(
            candidates.capacity() * std::mem::size_of::<String>(),
            |bytes, path| bytes + path.capacity(),
        );
        let lookups = |cache: &mut WalkCache| {
            for target in ["src/util.h", "src/api.rs", "src/other.h", "web/b.ts"] {
                for index in [0, 1, 2] {
                    assert_eq!(
                        cache.path_row_loads(&imports, index, target, &modules, false, &indexed),
                        import_ref_targets_file_with_indexed(
                            &imports.rows[index].to_name,
                            &imports.rows[index].from_file,
                            target,
                            &modules,
                            &indexed
                        ),
                        "row {index} -> {target}"
                    );
                }
            }
        };

        // Room for everything: one table of two slots (only the walk's own
        // table) plus row 1's candidates, charged once across lookups.
        let mut cache = WalkCache::default();
        lookups(&mut cache);
        assert_eq!(cache.import_target_bytes, slot_bytes + candidate_bytes);
        assert_eq!(cache.path_targets[0].len(), 2);
        assert!(cache.path_targets[1].is_empty());
        assert_eq!(cache.path_targets[0][0], Some(Some(candidates.clone())));
        assert_eq!(cache.path_targets[0][1], Some(None));

        // Room for the table but not the candidates: answers stay right and
        // the candidates are not kept.
        let mut cache = WalkCache {
            import_target_bytes: WalkCache::MAX_IMPORT_TARGET_BYTES - slot_bytes,
            ..WalkCache::default()
        };
        lookups(&mut cache);
        assert_eq!(
            cache.import_target_bytes,
            WalkCache::MAX_IMPORT_TARGET_BYTES
        );
        assert_eq!(cache.path_targets[0][0], None);
        assert_eq!(cache.path_targets[0][1], Some(None));

        // No room for the table: nothing is kept.
        let mut cache = WalkCache {
            import_target_bytes: WalkCache::MAX_IMPORT_TARGET_BYTES - slot_bytes + 1,
            ..WalkCache::default()
        };
        lookups(&mut cache);
        assert_eq!(
            cache.import_target_bytes,
            WalkCache::MAX_IMPORT_TARGET_BYTES - slot_bytes + 1
        );
        assert!(cache.path_targets.iter().all(Vec::is_empty));
    }

    fn setup_caller_import_project() -> Database {
        let (db, _) = setup_resolution_project();
        db.execute_raw_for_tests(
            "INSERT INTO symbols
                (file_id, name, qualified_name, kind, line_start, line_end, col_start, col_end)
                VALUES (1, 'second', 'second', 'function', 2, 2, 0, 20),
                       (2, 'second', 'second', 'function', 2, 2, 0, 20),
                       (1, 'unique', 'Scope::unique', 'function', 3, 3, 0, 20);
             INSERT INTO refs (from_file_id, to_name, to_name_tail, kind, line, col)
                VALUES (3, './base', 'base', 'import', 4, 0);",
        )
        .unwrap();
        db
    }

    #[test]
    fn caller_imports_reuse_decoded_evidence_across_spellings_without_crossing_callers() {
        let db = setup_caller_import_project();
        let mut cache = WalkCache::default();
        for (caller, expected_file) in [("caller.ts", Some("base.ts")), ("orphan.ts", None)] {
            for spelling in ["anchor", "second"] {
                let actual = cache.resolve(&db, caller, spelling).unwrap();
                assert_eq!(
                    actual,
                    resolved_definition_keys(&db, caller, spelling).unwrap()
                );
                assert_eq!(actual.first().map(|row| row.0.as_str()), expected_file);
                assert_eq!(actual.len(), usize::from(expected_file.is_some()));
            }
        }
        assert_eq!(cache.caller_import_loads, 2);
        assert_eq!(cache.caller_imports.rows["caller.ts"][..], ["./base"]);
        assert!(cache.caller_imports.rows["orphan.ts"].is_empty());
        assert_eq!(cache.entry_count(), 4);
        assert!(cache.reference_bytes <= WalkCache::MAX_REFERENCE_BYTES);
    }

    #[test]
    fn caller_imports_stay_lazy_for_unique_and_qualified_resolution() {
        let db = setup_caller_import_project();
        db.execute_raw_for_tests(
            "INSERT INTO refs (from_file_id, to_name, to_name_tail, kind, line, col)
             VALUES (3, 'unrelated_noise', 'unrelated_noise', 'invalid_resolution_kind', 5, 0);",
        )
        .unwrap();
        let mut cache = WalkCache::default();
        for spelling in ["unique", "Scope::unique", "scope::UNIQUE", "missing"] {
            assert_eq!(
                cache.resolve(&db, "caller.ts", spelling).unwrap(),
                resolved_definition_keys(&db, "caller.ts", spelling).unwrap()
            );
        }
        assert_eq!(cache.caller_import_loads, 0);
        assert!(cache.caller_imports.rows.is_empty());
        let error = cache.resolve(&db, "caller.ts", "anchor").unwrap_err();
        assert!(format!("{error:#}").contains("invalid_resolution_kind"));
    }

    #[test]
    fn caller_imports_have_a_byte_budget_apart_from_other_walk_evidence() {
        let db = setup_caller_import_project();
        let resolve_both = |cache: &mut WalkCache| {
            for spelling in ["anchor", "second"] {
                assert_eq!(
                    cache.resolve(&db, "caller.ts", spelling).unwrap(),
                    resolved_definition_keys(&db, "caller.ts", spelling).unwrap()
                );
            }
        };
        // Other evidence at its entry or byte limit leaves imports retained.
        for byte_full in [false, true] {
            let mut cache = WalkCache::default();
            if byte_full {
                cache.reference_bytes = WalkCache::MAX_REFERENCE_BYTES;
            } else {
                for index in 0..WalkCache::MAX_SYMBOLS {
                    cache
                        .import_matches
                        .insert(index.to_string(), Arc::new(Vec::new()));
                }
            }
            let retained = (cache.entry_count(), cache.reference_bytes);
            resolve_both(&mut cache);
            assert_eq!(cache.caller_import_loads, 1);
            assert!(cache.resolutions.is_empty());
            assert_eq!((cache.entry_count(), cache.reference_bytes), retained);
            let (key, imports) = cache
                .caller_imports
                .rows
                .get_key_value("caller.ts")
                .unwrap();
            assert!(
                cache.caller_imports.bytes
                    >= key.len()
                        + std::mem::size_of_val(&imports[..])
                        + imports.iter().map(String::len).sum::<usize>()
            );
        }

        let mut cache = WalkCache::default();
        cache.caller_imports.bytes = WalkCache::MAX_REFERENCE_BYTES;
        resolve_both(&mut cache);
        assert_eq!(cache.caller_import_loads, 2);
        assert!(cache.caller_imports.rows.is_empty());
        assert_eq!(cache.resolutions.len(), 2);
    }

    #[test]
    fn oversized_caller_import_evidence_falls_back_without_poisoning_small_entries() {
        let db = setup_caller_import_project();
        db.execute_raw_for_tests(&format!(
            "INSERT INTO refs (from_file_id, to_name, to_name_tail, kind, line, col)
             VALUES (3, './' || printf('%.*c', {}, 'x'), 'oversized', 'import', 5, 0)",
            WalkCache::MAX_REFERENCE_BYTES + 1
        ))
        .unwrap();
        let mut cache = WalkCache::default();
        for spelling in ["anchor", "second"] {
            let actual = cache.resolve(&db, "caller.ts", spelling).unwrap();
            assert_eq!(
                actual,
                resolved_definition_keys(&db, "caller.ts", spelling).unwrap()
            );
            assert_eq!(actual[0].0, "base.ts");
        }
        assert_eq!(cache.caller_import_loads, 2);
        assert!(cache.caller_imports.rows.is_empty());
        assert_eq!(cache.resolutions.len(), 2);
        assert!(cache.reference_bytes < WalkCache::MAX_REFERENCE_BYTES);
        assert!(cache.caller_imports(&db, "orphan.ts").unwrap().is_empty());
        assert!(cache.caller_imports.rows.contains_key("orphan.ts"));
    }

    #[test]
    fn caller_import_errors_do_not_cache_partial_evidence_or_block_retry() {
        let db = setup_caller_import_project();
        db.execute_raw_for_tests(
            "INSERT INTO refs (from_file_id, to_name, to_name_tail, kind, line, col)
             VALUES (3, 'unrelated_noise', 'unrelated_noise', 'invalid_resolution_kind', 5, 0);",
        )
        .unwrap();
        let mut cache = WalkCache::default();
        let actual = cache.resolve(&db, "caller.ts", "anchor").unwrap_err();
        let expected = resolved_definition_keys(&db, "caller.ts", "anchor").unwrap_err();
        assert_eq!(format!("{actual:#}"), format!("{expected:#}"));
        assert!(format!("{actual:#}").contains("invalid_resolution_kind"));
        assert!(cache.caller_imports.rows.is_empty());
        assert!(cache.resolutions.is_empty());
        assert_eq!(cache.reference_bytes, 0);
        db.execute_raw_for_tests("DELETE FROM refs WHERE to_name = 'unrelated_noise'")
            .unwrap();
        for spelling in ["anchor", "second"] {
            let actual = cache.resolve(&db, "caller.ts", spelling).unwrap();
            assert_eq!(
                actual,
                resolved_definition_keys(&db, "caller.ts", spelling).unwrap()
            );
            assert_eq!(actual[0].0, "base.ts");
        }
        assert_eq!(cache.caller_import_loads, 2);
    }

    #[test]
    fn cancelled_work_cannot_reuse_warm_caller_import_evidence() {
        use codesage_protocol::work::{StopReason, WorkControl, WorkStopped};

        let db = setup_caller_import_project();
        let mut cache = WalkCache::default();
        assert_eq!(
            cache.resolve(&db, "caller.ts", "anchor").unwrap()[0].0,
            "base.ts"
        );
        let control = WorkControl::new(None);
        control.cancel(StopReason::ClientCancelled);
        let _scope = control.enter();
        let error = cache.caller_imports(&db, "caller.ts").unwrap_err();
        assert_eq!(
            error.downcast_ref::<WorkStopped>().unwrap().reason,
            StopReason::ClientCancelled
        );
        assert_eq!(cache.caller_import_loads, 1);
    }

    #[test]
    fn shared_resolutions_reuse_positive_and_empty_membership_across_symbols() {
        let (db, symbols) = setup_resolution_project();
        let mut cache = WalkCache::default();
        for (sym, expected_count) in symbols.iter().zip([2, 0]) {
            let expected = references_for_symbol(&db, sym).unwrap();
            assert_eq!(expected.len(), expected_count);
            let actual = cache.references(&db, sym).unwrap();
            assert_same_references(&actual, &expected);
        }
        assert_eq!(cache.resolution_loads, 2);
        assert_eq!(cache.resolution_hits, 2);
        assert_eq!(cache.resolutions.len(), 2);
        assert!(cache.resolutions[&("orphan.ts".into(), "anchor".into())].is_empty());
        assert!(cache.reference_bytes <= WalkCache::MAX_REFERENCE_BYTES);

        let mut different_line = symbols[0].clone();
        different_line.line_start += 1;
        assert!(cache.references(&db, &different_line).unwrap().is_empty());
        let mut different_name = symbols[0].clone();
        different_name.qualified_name = "Different::anchor".into();
        assert!(cache.references(&db, &different_name).unwrap().is_empty());
        assert_eq!(cache.resolution_loads, 2);
        assert_eq!(cache.resolution_hits, 6);
    }

    /// Three same-named definitions that every callsite resolves to, so each
    /// one's reverse edges are the same list.
    fn setup_shared_callsite_project() -> (Database, Vec<Symbol>) {
        let db = Database::open_in_memory().unwrap();
        db.execute_raw_for_tests(
            "INSERT INTO files (id, path, language, content_hash) VALUES
                (1, 'a.js', 'javascript', 'a'),
                (2, 'b.js', 'javascript', 'b'),
                (3, 'c.js', 'javascript', 'c');
             INSERT INTO symbols
                (file_id, name, qualified_name, kind, line_start, line_end, col_start, col_end)
                VALUES (1, 'request', 'request', 'constant', 1, 1, 4, 34),
                       (2, 'request', 'request', 'constant', 1, 1, 4, 34),
                       (3, 'request', 'request', 'constant', 2, 2, 4, 34);
             INSERT INTO refs (from_file_id, from_symbol, to_name, to_name_tail, kind, line, col) VALUES
                (1, 'request', 'request', 'request', 'import_binding', 1, 4),
                (1, 'request', 'supertest', 'supertest', 'import', 1, 22),
                (1, NULL, 'request', 'request', 'call', 3, 2),
                (2, 'request', 'request', 'request', 'import_binding', 1, 4),
                (2, 'request', 'supertest', 'supertest', 'import', 1, 22),
                (2, NULL, 'request', 'request', 'call', 5, 2),
                (3, 'request', 'request', 'request', 'import_binding', 2, 4),
                (3, 'request', 'supertest', 'supertest', 'import', 2, 22),
                (3, NULL, 'request', 'request', 'call', 4, 2);",
        )
        .unwrap();
        let mut symbols = db.find_symbols("request", None).unwrap();
        symbols.sort_by(|a, b| a.file_path.cmp(&b.file_path));
        assert_eq!(symbols.len(), 3);
        (db, symbols)
    }

    #[test]
    fn definitions_with_equal_callsites_share_one_retained_list() {
        let (db, symbols) = setup_shared_callsite_project();
        let mut cache = WalkCache::default();
        let lists: Vec<_> = symbols
            .iter()
            .map(|sym| {
                let actual = cache.references(&db, sym).unwrap();
                assert_same_references(&actual, &references_for_symbol(&db, sym).unwrap());
                assert_eq!(actual.len(), 6);
                actual
            })
            .collect();
        assert!(lists.iter().all(|list| Arc::ptr_eq(list, &lists[0])));
        assert_eq!(cache.references.len(), 3);
        assert_eq!(
            cache.reference_lists.values().map(Vec::len).sum::<usize>(),
            1
        );
        for (sym, list) in symbols.iter().zip(&lists) {
            assert!(Arc::ptr_eq(&cache.references(&db, sym).unwrap(), list));
        }
        assert_eq!(cache.hits, 3);
    }

    fn callsite_rows() -> Vec<Reference> {
        ["a.js", "b.js"]
            .into_iter()
            .map(|file| Reference {
                macro_mask: 0,
                from_file: file.to_string(),
                from_symbol: None,
                to_name: "request".to_string(),
                kind: ReferenceKind::Call,
                line: 3,
                col: 2,
                lazy: false,
                type_checking: false,
                to: None,
                from_line: None,
                is_test: false,
            })
            .collect()
    }

    fn callsite_key(file: &str) -> DefinitionKey {
        (
            file.to_string(),
            "request".to_string(),
            1,
            4,
            SymbolKind::Constant,
        )
    }

    #[test]
    fn equal_reference_lists_after_the_first_are_charged_only_their_key() {
        let mut cache = WalkCache::default();
        let first = cache.retain_references(callsite_key("a.js"), callsite_rows());
        let key = callsite_key("b.js");
        let key_bytes = key.0.capacity() + key.1.capacity();
        assert!(cache.reference_bytes > key_bytes);
        cache.reference_bytes = WalkCache::MAX_REFERENCE_BYTES - key_bytes;
        let second = cache.retain_references(key.clone(), callsite_rows());
        assert!(Arc::ptr_eq(&first, &second));
        assert!(Arc::ptr_eq(&cache.references[&key], &first));
        assert_eq!(cache.reference_bytes, WalkCache::MAX_REFERENCE_BYTES);
        assert_eq!(
            cache.reference_lists.values().map(Vec::len).sum::<usize>(),
            1
        );
    }

    #[test]
    fn reference_lists_sharing_callsite_positions_but_not_rows_stay_apart() {
        let rows = callsite_rows();
        let mut renamed = callsite_rows();
        renamed[1].to_name = "request.agent".to_string();
        assert_eq!(
            reference_list_fingerprint(&rows),
            reference_list_fingerprint(&renamed)
        );
        let mut cache = WalkCache::default();
        let first = cache.retain_references(callsite_key("a.js"), rows.clone());
        let second = cache.retain_references(callsite_key("b.js"), renamed.clone());
        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(*first, rows);
        assert_eq!(*second, renamed);
        assert_eq!(
            cache.reference_lists.values().map(Vec::len).sum::<usize>(),
            2
        );
        assert_eq!(cache.reference_lists.len(), 1);
    }

    #[test]
    fn reference_list_fingerprint_separates_callsite_positions() {
        let rows = callsite_rows();
        let fingerprint = reference_list_fingerprint(&rows);
        let moved: [fn(&mut Reference); 3] = [
            |row| row.from_file = "c.js".to_string(),
            |row| row.line += 1,
            |row| row.col += 1,
        ];
        for edit in moved {
            let mut other = rows.clone();
            edit(&mut other[0]);
            assert_ne!(reference_list_fingerprint(&other), fingerprint);
        }
    }

    #[test]
    fn rejected_reference_lists_are_not_offered_for_sharing() {
        let mut fresh = WalkCache::default();
        fresh.retain_references(callsite_key("b.js"), callsite_rows());
        let full_charge = fresh.reference_bytes;

        let mut cache = WalkCache {
            reference_bytes: WalkCache::MAX_REFERENCE_BYTES,
            ..Default::default()
        };
        let rows = cache.retain_references(callsite_key("a.js"), callsite_rows());
        assert_eq!(*rows, callsite_rows());
        assert!(cache.references.is_empty());
        assert!(cache.reference_lists.is_empty());
        cache.reference_bytes = 0;
        cache.retain_references(callsite_key("b.js"), callsite_rows());
        assert_eq!(cache.reference_bytes, full_charge);
    }

    #[test]
    fn full_shared_resolution_pool_preserves_within_symbol_deduplication() {
        let (db, symbols) = setup_resolution_project();
        for byte_full in [false, true] {
            let mut cache = WalkCache::default();
            if byte_full {
                cache.reference_bytes = WalkCache::MAX_REFERENCE_BYTES;
            } else {
                for index in 0..WalkCache::MAX_SYMBOLS {
                    cache
                        .import_matches
                        .insert(index.to_string(), Arc::new(Vec::new()));
                }
            }
            for sym in &symbols {
                let expected = references_for_symbol(&db, sym).unwrap();
                assert_same_references(&cache.references(&db, sym).unwrap(), &expected);
            }
            assert_eq!(cache.resolution_loads, 4);
            assert_eq!(cache.resolution_hits, 0);
            assert!(cache.resolutions.is_empty());
            assert!(cache.references.is_empty());
            assert!(cache.entry_count() <= WalkCache::MAX_SYMBOLS);
        }
    }

    #[test]
    fn oversized_resolution_key_falls_back_without_retention_or_repeated_decode() {
        let (db, symbols) = setup_resolution_project();
        let mut raw = db.find_references("anchor", None).unwrap();
        raw.truncate(2);
        assert_eq!(raw.len(), 2);
        for row in &mut raw {
            row.from_file = "x".repeat(WalkCache::MAX_REFERENCE_BYTES + 1) + ".js";
        }
        let expected = resolve_references_to_symbol(&db, &symbols[0], raw.clone(), None).unwrap();
        assert!(expected.is_empty());
        let mut cache = WalkCache::default();
        let actual = resolve_references_to_symbol(&db, &symbols[0], raw, Some(&mut cache)).unwrap();
        assert_same_references(&actual, &expected);
        assert_eq!(cache.resolution_loads, 1);
        assert_eq!(cache.reference_bytes, 0);
        assert!(cache.resolutions.is_empty());
    }

    #[test]
    fn shared_resolution_errors_preserve_full_outgoing_decoder_and_allow_retry() {
        let (db, symbols) = setup_resolution_project();
        db.execute_raw_for_tests(
            "INSERT INTO refs (from_file_id, to_name, to_name_tail, kind, line, col)
             VALUES (3, 'unrelated_noise', 'unrelated_noise', 'invalid_resolution_kind', 4, 0);",
        )
        .unwrap();
        let expected = references_for_symbol(&db, &symbols[0]).unwrap_err();
        let mut cache = WalkCache::default();
        let actual = cache.references(&db, &symbols[0]).unwrap_err();
        assert_eq!(format!("{actual:#}"), format!("{expected:#}"));
        assert!(format!("{actual:#}").contains("invalid_resolution_kind"));
        assert!(
            !cache
                .resolutions
                .contains_key(&("caller.ts".into(), "anchor".into()))
        );
        db.execute_raw_for_tests("DELETE FROM refs WHERE to_name = 'unrelated_noise'")
            .unwrap();
        let retried = cache.references(&db, &symbols[0]).unwrap();
        assert_eq!(retried.len(), 2);
        assert_same_references(&retried, &references_for_symbol(&db, &symbols[0]).unwrap());
    }

    #[test]
    fn fresh_resolution_cache_observes_changed_import_targets() {
        let (db, symbols) = setup_resolution_project();
        let mut before = WalkCache::default();
        assert_eq!(before.references(&db, &symbols[0]).unwrap().len(), 2);
        db.execute_raw_for_tests(
            "UPDATE refs SET to_name = './other', to_name_tail = 'other' WHERE kind = 'import'",
        )
        .unwrap();
        let mut after = WalkCache::default();
        for (sym, count) in symbols.iter().zip([0, 2]) {
            let actual = after.references(&db, sym).unwrap();
            assert_eq!(actual.len(), count);
            assert_same_references(&actual, &references_for_symbol(&db, sym).unwrap());
        }
        assert_eq!(after.resolution_hits, 2);
    }

    #[test]
    fn cancelled_work_cannot_reuse_warm_resolutions_or_reverse_edges() {
        use codesage_protocol::work::{StopReason, WorkControl, WorkStopped};

        let (db, symbols) = setup_resolution_project();
        let mut cache = WalkCache::default();
        assert_eq!(cache.references(&db, &symbols[0]).unwrap().len(), 2);
        let control = WorkControl::new(None);
        control.cancel(StopReason::ClientCancelled);
        let _scope = control.enter();
        for error in [
            cache.resolve(&db, "caller.ts", "anchor").unwrap_err(),
            cache.references(&db, &symbols[0]).unwrap_err(),
        ] {
            assert_eq!(
                error.downcast_ref::<WorkStopped>().unwrap().reason,
                StopReason::ClientCancelled
            );
        }
        assert_eq!(cache.resolution_hits, 0);
        assert_eq!(cache.hits, 0);
    }

    /// One class with two callers, so the depth-1 pass leaves two symbols in
    /// the next frontier.
    fn setup_project() -> (tempfile::TempDir, Database) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(
            root.join("Repository.php"),
            b"<?php\nnamespace App;\nclass Repository {\n  public function find($id) { return null; }\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("Controller.php"),
            b"<?php\nnamespace App;\nuse App\\Repository;\nclass Controller {\n  public function show(Repository $r, $id) { return $r->find($id); }\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("Service.php"),
            b"<?php\nnamespace App;\nuse App\\Repository;\nclass Service {\n  public function run(Repository $r) { return $r->find(1); }\n}\n",
        )
        .unwrap();
        let db = Database::open_in_memory().unwrap();
        crate::full_index(root, &db, &[], false).unwrap();
        (dir, db)
    }

    fn file_request() -> ImpactRequest {
        ImpactRequest {
            target: ImpactTarget::File {
                path: "Repository.php".to_string(),
            },
            depth: 2,
            source_only: false,
        }
    }

    fn assert_same_walk(left: &WalkOutcome, right: &WalkOutcome) {
        assert_eq!(
            serde_json::to_value(&left.entries).unwrap(),
            serde_json::to_value(&right.entries).unwrap()
        );
        assert_eq!(left.capped, right.capped);
        assert_eq!(left.seed_count, right.seed_count);
        assert_eq!(left.edge_counts, right.edge_counts);
    }

    #[test]
    fn shared_reverse_edges_preserve_frontiers_and_budget_admission() {
        let (_dir, db) = setup_project_with_uneven_costs();
        let request = ImpactRequest {
            target: ImpactTarget::File {
                path: "Repository.php".into(),
            },
            depth: 2,
            source_only: false,
        };
        let mut cache = WalkCache::default();
        for frontier in [1, MAX_FRONTIER, 8192] {
            let plain = impact_analysis_walk_budgeted(&db, &request, frontier, None).unwrap();
            let shared =
                impact_analysis_walk_shared(&db, &request, frontier, None, Some(&mut cache), false)
                    .unwrap();
            assert_same_walk(&plain, &shared);
            for steps in [0, 1, 3, 10, usize::MAX] {
                let mut plain_budget = WalkBudget::new(steps, None);
                let mut shared_budget = WalkBudget::new(steps, None);
                let plain =
                    impact_analysis_walk_budgeted(&db, &request, frontier, Some(&mut plain_budget))
                        .unwrap();
                let shared = impact_analysis_walk_shared(
                    &db,
                    &request,
                    frontier,
                    Some(&mut shared_budget),
                    Some(&mut cache),
                    false,
                )
                .unwrap();
                assert_same_walk(&plain, &shared);
                assert_eq!(plain_budget.remaining, shared_budget.remaining);
                assert_eq!(plain_budget.exhausted, shared_budget.exhausted);
            }
        }
        assert!(
            cache.hits > 0,
            "the walks must actually reuse resolved edges"
        );
        let hits = cache.hits;
        let mut budget = WalkBudget::new(usize::MAX, Some(Instant::now()));
        let expired = impact_analysis_walk_shared(
            &db,
            &request,
            8192,
            Some(&mut budget),
            Some(&mut cache),
            false,
        )
        .unwrap();
        assert!(expired.capped);
        assert!(expired.entries.is_empty());
        assert_eq!(
            cache.hits, hits,
            "a warm cache cannot bypass an expired deadline"
        );
        let mut full_cache = WalkCache {
            reference_bytes: WalkCache::MAX_REFERENCE_BYTES,
            ..Default::default()
        };
        let plain = impact_analysis_walk_budgeted(&db, &request, 8192, None).unwrap();
        let uncached =
            impact_analysis_walk_shared(&db, &request, 8192, None, Some(&mut full_cache), false)
                .unwrap();
        assert_same_walk(&plain, &uncached);
        assert!(full_cache.references.is_empty());
    }

    #[test]
    fn caller_symbols_are_read_once_per_file_across_walks() {
        let (_dir, db) = setup_project_with_uneven_costs();
        let request = ImpactRequest {
            target: ImpactTarget::File {
                path: "Repository.php".into(),
            },
            depth: 2,
            source_only: false,
        };
        let mut cache = WalkCache::default();
        let first =
            impact_analysis_walk_shared(&db, &request, MAX_FRONTIER, None, Some(&mut cache), false)
                .unwrap();
        let loads = cache.caller_symbols.loads;
        assert!(loads > 0, "the walk must hydrate caller files");
        assert_eq!(cache.caller_symbols.memo.rows.len(), loads);
        for (file, rows) in &cache.caller_symbols.memo.rows {
            let fresh = db.symbols_for_files(std::slice::from_ref(file)).unwrap();
            assert_eq!(rows.as_slice(), fresh[file].as_slice());
        }
        let second =
            impact_analysis_walk_shared(&db, &request, MAX_FRONTIER, None, Some(&mut cache), false)
                .unwrap();
        assert_same_walk(&first, &second);
        assert_same_walk(
            &first,
            &impact_analysis_walk_budgeted(&db, &request, MAX_FRONTIER, None).unwrap(),
        );
        assert_eq!(cache.caller_symbols.loads, loads);
    }

    #[test]
    fn caller_symbols_keep_only_rows_that_fit_their_byte_budget() {
        assert_eq!(CALLER_SYMBOL_BYTES, 32 * 1024 * 1024);
        let (db, _) = setup_resolution_project();
        let files = ["base.ts".to_string()];
        let fresh = db.symbols_for_files(&files).unwrap();
        assert_eq!(fresh["base.ts"].len(), 1);
        let need = codesage_protocol::symbols_heap_bytes(&fresh["base.ts"]) + "base.ts".len();
        for (spare, kept) in [(need, true), (need - 1, false)] {
            let mut symbols = CallerSymbols::default();
            symbols.memo.bytes = CALLER_SYMBOL_BYTES - spare;
            for round in 1..=2 {
                let rows = symbols.get(&db, &files).unwrap();
                assert_eq!(rows.len(), 1);
                assert_eq!(rows["base.ts"].as_slice(), fresh["base.ts"].as_slice());
                let loads = if kept { 1 } else { round };
                assert_eq!(symbols.loads, loads, "kept={kept} round={round}");
            }
            let used = CALLER_SYMBOL_BYTES - if kept { 0 } else { spare };
            assert_eq!(symbols.memo.bytes, used);
            assert_eq!(symbols.memo.rows.contains_key("base.ts"), kept);
        }
        // Kept rows outlive an index rewrite within the same request.
        let mut symbols = CallerSymbols::default();
        symbols.get(&db, &files).unwrap();
        db.execute_raw_for_tests("DELETE FROM symbols WHERE file_id = 1;")
            .unwrap();
        assert!(db.symbols_for_files(&files).unwrap()["base.ts"].is_empty());
        let rows = symbols.get(&db, &files).unwrap();
        assert_eq!(rows["base.ts"].as_slice(), fresh["base.ts"].as_slice());
        let mut symbols = CallerSymbols::default();
        let rows = symbols.get(&db, &["orphan.ts".to_string()]).unwrap();
        assert!(rows["orphan.ts"].is_empty());
        assert_eq!(symbols.memo.bytes, "orphan.ts".len());
    }

    #[test]
    fn walk_reports_frontier_cap_and_keeps_shallow_entries() {
        let (_dir, db) = setup_project();
        let (entries, capped) = impact_analysis_walk(&db, &file_request(), 1).unwrap();
        assert!(
            capped,
            "two depth-1 callers with a frontier cap of 1 must report capped"
        );
        // Depth-1 entries are recorded before the frontier truncation, so the
        // capped walk still returns both direct dependents.
        let files: Vec<&str> = entries.iter().map(|e| e.file_path.as_str()).collect();
        assert!(files.contains(&"Controller.php"), "entries: {files:?}");
        assert!(files.contains(&"Service.php"), "entries: {files:?}");
    }

    #[test]
    fn walk_reports_no_cap_under_the_default_frontier() {
        let (_dir, db) = setup_project();
        let (entries, capped) = impact_analysis_walk(&db, &file_request(), MAX_FRONTIER).unwrap();
        assert!(!capped, "two callers must not trip the default cap");
        assert_eq!(entries.len(), 2, "entries: {entries:?}");
    }

    #[test]
    fn report_discloses_that_counts_are_a_floor() {
        let (_dir, db) = setup_project();
        let report =
            impact_analysis_report(&db, &file_request(), &ImpactOptions::default()).unwrap();
        assert!(report.counts_floor, "report: {report:?}");
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["counts_floor"], serde_json::Value::Bool(true));
    }

    #[test]
    fn walk_on_file_with_no_symbols_is_empty_and_uncapped() {
        let (_dir, db) = setup_project();
        let req = ImpactRequest {
            target: ImpactTarget::File {
                path: "no-symbols.yaml".to_string(),
            },
            depth: 2,
            source_only: false,
        };
        let (entries, capped) = impact_analysis_walk(&db, &req, MAX_FRONTIER).unwrap();
        assert!(entries.is_empty());
        assert!(!capped);
    }

    #[test]
    fn file_only_walk_discloses_budget_and_frontier_limits() {
        let dir = tempfile::tempdir().unwrap();
        for (path, source) in [
            ("api.py", "# facade\n"),
            ("a.py", "import api\n"),
            ("b.py", "import api\n"),
            ("outer.py", "import a\nimport b\n"),
        ] {
            std::fs::write(dir.path().join(path), source).unwrap();
        }
        let db = Database::open_in_memory().unwrap();
        crate::full_index(dir.path(), &db, &[], false).unwrap();
        let req = ImpactRequest {
            target: ImpactTarget::File {
                path: "api.py".into(),
            },
            depth: 2,
            source_only: false,
        };
        let complete = impact_analysis_walk_budgeted(&db, &req, MAX_FRONTIER, None).unwrap();
        assert!(!complete.capped);
        assert_eq!(complete.entries.len(), 3);
        assert_eq!(complete.seed_count, 1);
        let limited = impact_analysis_walk_budgeted(&db, &req, 1, None).unwrap();
        assert!(limited.capped);
        assert_eq!(
            limited
                .entries
                .iter()
                .filter(|entry| entry.distance == 1)
                .count(),
            2
        );
        let mut budget = WalkBudget::new(1, None);
        let limited =
            impact_analysis_walk_budgeted(&db, &req, MAX_FRONTIER, Some(&mut budget)).unwrap();
        assert!(limited.capped);
        assert!(limited.entries.is_empty());
    }

    #[test]
    fn budgeted_walk_that_skips_nothing_matches_the_unbudgeted_walk() {
        let (_dir, db) = setup_project();
        let (plain, plain_capped) =
            impact_analysis_walk(&db, &file_request(), MAX_FRONTIER).unwrap();
        let mut budget = WalkBudget::new(usize::MAX, None);
        let out =
            impact_analysis_walk_budgeted(&db, &file_request(), MAX_FRONTIER, Some(&mut budget))
                .unwrap();
        assert!(!plain_capped);
        assert!(!out.capped, "unlimited budget must not cap");
        assert_eq!(format!("{plain:?}"), format!("{:?}", out.entries));
        assert_eq!(out.edge_counts.len(), plain.len());
        for entry in &plain {
            assert_eq!(
                out.edge_counts[&entry.file_path] as usize,
                entry.reasons.len(),
                "under the reason cap the uncapped edge count equals reasons.len()"
            );
        }
    }

    #[test]
    fn budgeted_walk_reports_deadline_and_zero_budget_as_capped() {
        let (_dir, db) = setup_project();
        let mut spent = WalkBudget::new(0, None);
        let out =
            impact_analysis_walk_budgeted(&db, &file_request(), MAX_FRONTIER, Some(&mut spent))
                .unwrap();
        assert!(out.capped);
        assert!(out.entries.is_empty());

        let mut late = WalkBudget::new(usize::MAX, Some(Instant::now()));
        let out =
            impact_analysis_walk_budgeted(&db, &file_request(), MAX_FRONTIER, Some(&mut late))
                .unwrap();
        assert!(out.capped);
        assert!(late.deadline_hit);
        late.reset(usize::MAX);
        assert!(late.exhausted, "a passed deadline survives reset");
    }

    /// Repository.php defines `find` (three callers) and `save` (one caller):
    /// the seed symbols price differently, so cheapest-first admission visits
    /// `save` before `find` while frontier order is `find`, `save`.
    fn setup_project_with_uneven_costs() -> (tempfile::TempDir, Database) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(
            root.join("Repository.php"),
            b"<?php\nnamespace App;\nclass Repository {\n  public function find($id) { return null; }\n  public function save($e) { return true; }\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("Controller.php"),
            b"<?php\nnamespace App;\nuse App\\Repository;\nclass Controller {\n  public function show(Repository $r, $id) { return $r->find($id); }\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("Service.php"),
            b"<?php\nnamespace App;\nuse App\\Repository;\nclass Service {\n  public function run(Repository $r) { return $r->find(1); }\n}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("Job.php"),
            b"<?php\nnamespace App;\nuse App\\Repository;\nclass Job {\n  public function go(Repository $r) { $r->save(1); return $r->find(2); }\n}\n",
        )
        .unwrap();
        let db = Database::open_in_memory().unwrap();
        crate::full_index(root, &db, &[], false).unwrap();
        (dir, db)
    }

    #[test]
    fn constructor_owner_calls_are_priced_even_with_a_warm_resolution_cache() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("models.py"),
            "class A:\n    def __init__(self): pass\n",
        )
        .unwrap();
        for file in ["one.py", "two.py"] {
            std::fs::write(dir.path().join(file), "from models import A\nA()\n").unwrap();
        }
        let db = Database::open_in_memory().unwrap();
        crate::full_index(dir.path(), &db, &[], false).unwrap();
        let constructor = db.find_symbols("__init__", None).unwrap().remove(0);
        let request = ImpactRequest {
            target: ImpactTarget::Symbol {
                name: constructor.handle().to_string(),
            },
            depth: 1,
            source_only: false,
        };
        let mut budget = WalkBudget::new(2, None);
        assert_eq!(budget.cost(&db, &constructor).unwrap(), 2);
        let mut cache = WalkCache::default();
        let admitted = impact_analysis_walk_shared(
            &db,
            &request,
            MAX_FRONTIER,
            Some(&mut budget),
            Some(&mut cache),
            false,
        )
        .unwrap();
        assert_eq!(admitted.entries.len(), 2);
        assert!(!admitted.capped);
        assert_eq!(budget.remaining, 0);
        budget.reset(1);
        assert_eq!(budget.cost(&db, &constructor).unwrap(), 2);
        let cut = impact_analysis_walk_shared(
            &db,
            &request,
            MAX_FRONTIER,
            Some(&mut budget),
            Some(&mut cache),
            false,
        )
        .unwrap();
        assert!(cut.capped);
        assert!(cut.entries.is_empty());
        assert_eq!(budget.remaining, 1);
    }

    #[test]
    fn budgeted_walk_with_uneven_costs_still_matches_the_unbudgeted_walk() {
        let (_dir, db) = setup_project_with_uneven_costs();
        let mut probe = WalkBudget::new(usize::MAX, None);
        let find = db
            .find_symbols("find", None)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        let save = db
            .find_symbols("save", None)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        assert!(
            probe.cost(&db, &save).unwrap() < probe.cost(&db, &find).unwrap(),
            "fixture must price the symbols unevenly for this test to mean anything"
        );

        let (plain, plain_capped) =
            impact_analysis_walk(&db, &file_request(), MAX_FRONTIER).unwrap();
        let mut budget = WalkBudget::new(usize::MAX, None);
        let out =
            impact_analysis_walk_budgeted(&db, &file_request(), MAX_FRONTIER, Some(&mut budget))
                .unwrap();
        assert!(!plain_capped && !out.capped);
        assert_eq!(plain.len(), 3, "entries: {plain:?}");
        assert_eq!(format!("{plain:?}"), format!("{:?}", out.entries));
    }

    #[test]
    fn edge_count_dedupes_reasons_beyond_the_ten_kept() {
        use codesage_protocol::{FileInfo, Language, ReferenceKind, SymbolKind};

        let db = Database::open_in_memory().unwrap();
        let repo = db
            .upsert_file(&FileInfo {
                path: "Repository.php".to_string(),
                language: Language::Php,
                content_hash: "r".to_string(),
                is_test: false,
            })
            .unwrap();
        let names: Vec<String> = (1..=15).map(|i| format!("op{i:02}")).collect();
        let syms: Vec<Symbol> = names
            .iter()
            .map(|n| Symbol {
                name: n.clone(),
                qualified_name: n.clone(),
                kind: SymbolKind::Function,
                file_path: "Repository.php".to_string(),
                line_start: 1,
                line_end: 10,
                col_start: 0,
                col_end: 0,
                rationale: vec![],
                visibility: None,
                is_test: false,
                signature: None,
                overloaded: false,
                same_line_overload: false,
            })
            .collect();
        db.insert_symbols(repo, &syms).unwrap();

        let caller = db
            .upsert_file(&FileInfo {
                path: "Caller.php".to_string(),
                language: Language::Php,
                content_hash: "c".to_string(),
                is_test: false,
            })
            .unwrap();
        let mut refs: Vec<Reference> = names
            .iter()
            .enumerate()
            .map(|(i, n)| Reference {
                macro_mask: 0,
                from_file: "Caller.php".to_string(),
                from_symbol: None,
                to_name: n.clone(),
                kind: ReferenceKind::Call,
                line: 10 + i as u32,
                col: 0,
                lazy: false,
                type_checking: false,
                to: None,
                from_line: None,
                is_test: false,
            })
            .collect();
        // Five repeats of already-recorded (symbol, kind, line) reasons at a
        // different column: distinct rows, the same edge.
        for (i, n) in names.iter().enumerate().take(5) {
            refs.push(Reference {
                macro_mask: 0,
                from_file: "Caller.php".to_string(),
                from_symbol: None,
                to_name: n.clone(),
                kind: ReferenceKind::Call,
                line: 10 + i as u32,
                col: 8,
                lazy: false,
                type_checking: false,
                to: None,
                from_line: None,
                is_test: false,
            });
        }
        db.insert_references(caller, &refs).unwrap();

        let out = impact_analysis_walk_budgeted(&db, &file_request(), MAX_FRONTIER, None).unwrap();
        assert_eq!(out.entries.len(), 1);
        assert_eq!(out.entries[0].file_path, "Caller.php");
        assert_eq!(
            out.entries[0].reasons.len(),
            10,
            "wire projection stays capped"
        );
        assert_eq!(out.edge_counts["Caller.php"], 15, "15 distinct, 5 repeats");
    }

    #[test]
    fn walk_cache_reads_a_shared_spelling_once_across_definitions() {
        let (_root, db, inits) = crate::construction::tests::same_named_constructors();
        let mut cache = WalkCache::default();
        for init in &inits {
            let warm = cache.references(&db, init).unwrap();
            let cold = references_for_symbol(&db, init).unwrap();
            assert_eq!(*warm, cold, "{init:?}");
            assert_eq!(warm.len(), 1, "{init:?}: {warm:?}");
        }
        // `__init__` once for both definitions, plus each owner class once.
        assert_eq!(cache.named_references.loads(), 3);
    }

    /// `lib.js` defines `request` twice and `agent` once. Each test seeds
    /// their reference lists in the cache with `caller.js` rows.
    fn setup_repeated_seed_project() -> (Database, Vec<Symbol>) {
        let db = Database::open_in_memory().unwrap();
        db.execute_raw_for_tests(
            "INSERT INTO files (id, path, language, content_hash) VALUES
                (1, 'lib.js', 'javascript', 'a'),
                (2, 'caller.js', 'javascript', 'b');
             INSERT INTO symbols
                (file_id, name, qualified_name, kind, line_start, line_end, col_start, col_end)
                VALUES (1, 'request', 'request', 'function', 1, 3, 0, 1),
                       (1, 'request', 'request', 'function', 5, 7, 0, 1),
                       (1, 'agent', 'agent', 'function', 9, 11, 0, 1);",
        )
        .unwrap();
        let mut symbols = db.symbols_for_file("lib.js").unwrap();
        symbols.sort_by_key(|sym| sym.line_start);
        assert_eq!(symbols.len(), 3);
        (db, symbols)
    }

    fn caller_rows(to_name: &str, lines: &[u32]) -> Arc<Vec<Reference>> {
        Arc::new(
            lines
                .iter()
                .map(|&line| Reference {
                    macro_mask: 0,
                    from_file: "caller.js".to_string(),
                    from_symbol: None,
                    to_name: to_name.to_string(),
                    kind: ReferenceKind::Call,
                    line,
                    col: 2,
                    lazy: false,
                    type_checking: false,
                    to: None,
                    from_line: None,
                    is_test: false,
                })
                .collect(),
        )
    }

    #[test]
    fn a_reference_list_is_walked_once_per_level_and_spelling() {
        let shared = caller_rows("request", &[3, 7]);
        // Lists for request@1, request@5 and agent@9; rows walked; reasons.
        type Case = (
            [Arc<Vec<Reference>>; 3],
            usize,
            &'static [(&'static str, u32)],
        );
        let cases: [Case; 3] = [
            (
                [shared.clone(), shared.clone(), caller_rows("agent", &[])],
                2,
                &[("request", 3), ("request", 7)],
            ),
            (
                [
                    caller_rows("request", &[3]),
                    caller_rows("request", &[7]),
                    caller_rows("agent", &[]),
                ],
                2,
                &[("request", 3), ("request", 7)],
            ),
            (
                [shared.clone(), caller_rows("request", &[]), shared.clone()],
                4,
                &[("agent", 3), ("agent", 7), ("request", 3), ("request", 7)],
            ),
        ];
        for (lists, walked_rows, expected) in cases {
            let (db, symbols) = setup_repeated_seed_project();
            let mut cache = WalkCache::default();
            for (sym, rows) in symbols.iter().zip(lists) {
                cache.references.insert(symbol_identity_key(sym), rows);
            }
            let req = ImpactRequest {
                target: ImpactTarget::File {
                    path: "lib.js".to_string(),
                },
                depth: 1,
                source_only: false,
            };
            let out =
                impact_analysis_walk_shared(&db, &req, MAX_FRONTIER, None, Some(&mut cache), false)
                    .unwrap();
            assert_eq!(cache.walked_rows, walked_rows, "{expected:?}");
            assert_eq!(out.entries.len(), 1);
            let mut reasons: Vec<(&str, u32)> = out.entries[0]
                .reasons
                .iter()
                .map(|reason| (reason.via_symbol.as_str(), reason.line))
                .collect();
            reasons.sort_unstable();
            assert_eq!(reasons, expected);
            assert_eq!(out.edge_counts["caller.js"], expected.len() as u32);
        }
    }

    #[test]
    fn impact_walk_opens_python_memo_scope_and_preserves_outer_scope() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("lib.py"), "def helper():\n    return 1\n").unwrap();
        std::fs::write(
            root.path().join("caller.py"),
            "from lib import helper\n\ndef run():\n    return helper()\n",
        )
        .unwrap();
        let db_path = root.path().join(".codesage/index.db");
        std::fs::create_dir_all(db_path.parent().unwrap()).unwrap();
        let db = Database::open(&db_path).unwrap();
        crate::index::full_index(root.path(), &db, &[], false).unwrap();

        let req = ImpactRequest {
            target: ImpactTarget::File {
                path: "lib.py".to_string(),
            },
            depth: 1,
            source_only: false,
        };

        // Without an outer scope, the walk opens one for itself and drops it on return.
        let mut cache = WalkCache::default();
        let unscoped =
            impact_analysis_walk_shared(&db, &req, MAX_FRONTIER, None, Some(&mut cache), false)
                .unwrap();
        assert!(
            cache.python_memo_reused_indexed,
            "impact walk must open a PythonMemoScope so db.python_indexed_files() reuses its Arc"
        );
        let walk_indexed = cache
            .python_indexed
            .clone()
            .expect("Python walk loads python_indexed");
        assert!(
            !Arc::ptr_eq(&walk_indexed, &db.python_indexed_files().unwrap()),
            "impact walk must drop its PythonMemoScope before returning"
        );

        // With an outer scope, the walk reuses and preserves it, with identical output.
        let outer_scope = db.python_memo_scope();
        let outer_indexed = db.python_indexed_files().unwrap();
        let mut outer_cache = WalkCache::default();
        let scoped = impact_analysis_walk_shared(
            &db,
            &req,
            MAX_FRONTIER,
            None,
            Some(&mut outer_cache),
            false,
        )
        .unwrap();
        assert_same_walk(&unscoped, &scoped);
        assert!(
            Arc::ptr_eq(&outer_indexed, &db.python_indexed_files().unwrap()),
            "nested walk scope must not clear an outer PythonMemoScope"
        );
        drop(outer_scope);
    }
}
