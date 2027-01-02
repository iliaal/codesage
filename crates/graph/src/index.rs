use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use codesage_features::trust_boundary::{
    JavaTypeContext, derive_for_files_with_source, derive_from_tree_with_context,
};
use codesage_protocol::js_paths::JsPathConfig;
use codesage_protocol::python::PythonBindings;
use codesage_protocol::{FileInfo, IndexStats, Language, Reference, Symbol, TrustBoundary};
use codesage_storage::db::FingerprintInput;
use codesage_storage::{Database, JsPathProbe, is_unique_violation};
use rayon::prelude::*;

use codesage_parser::discover::{DiscoveryReport, discover_files_report_with_context};
use codesage_parser::extract::{extract_symbols, file_is_test_by_syntax};
use codesage_parser::fingerprint::{FunctionFingerprint, file_fingerprints_cancellable};
use codesage_parser::parse::{ParsedTree, parse_file_tolerant};
use codesage_parser::references::extract_references_and_bindings;
use codesage_parser::source::read_indexable_file;

#[derive(Debug, Clone)]
pub(crate) struct ParsedFile {
    pub(crate) info: FileInfo,
    pub(crate) symbols: Vec<Symbol>,
    pub(crate) refs: Vec<Reference>,
    pub(crate) python_bindings: PythonBindings,
    pub(crate) php_names: Vec<codesage_protocol::php::PhpName>,
    pub(crate) fingerprints: Vec<FunctionFingerprint>,
    pub(crate) boundaries: Vec<TrustBoundary>,
    /// The tree carried `ERROR` / `MISSING` nodes; everything outside them
    /// was still extracted.
    pub(crate) degraded: bool,
}

fn parse_one(
    root: &Path,
    file_info: &FileInfo,
    java_context: &JavaTypeContext,
) -> Result<ParsedFile> {
    let snapshot = read_indexable_file(root, Path::new(&file_info.path))
        .with_context(|| format!("reading {}", file_info.path))?
        .with_context(|| format!("{} exceeds the indexable file size cap", file_info.path))?;
    ensure!(
        !is_header_context_path(&file_info.path) || snapshot.content_hash == file_info.content_hash,
        "{} changed after header routing; retry indexing",
        file_info.path
    );
    if codesage_parser::detect::is_extensionless(Path::new(&file_info.path)) {
        ensure!(
            codesage_parser::detect::detect_language_for_bytes(
                Path::new(&file_info.path),
                false,
                &snapshot.bytes,
            ) == Some(file_info.language),
            "{} changed shebang during indexing; retry indexing",
            file_info.path
        );
    }
    let mut info = file_info.clone();
    info.content_hash = snapshot.content_hash;
    parse_source(&info, &snapshot.bytes, java_context)
}

pub(crate) fn parse_source(
    file_info: &FileInfo,
    source: &[u8],
    java_context: &JavaTypeContext,
) -> Result<ParsedFile> {
    codesage_protocol::work::checkpoint()?;
    let ParsedTree { tree, degraded } = parse_file_tolerant(source, file_info.language)
        .with_context(|| format!("parsing {}", file_info.path))?;
    // The discovery path heuristic and the parser's file-level verdict answer
    // the same question; either one makes the whole file test code, so the
    // stored `files.is_test` carries both rather than the path alone.
    let mut info = file_info.clone();
    info.is_test |= file_is_test_by_syntax(&tree, source, info.language);
    let mut symbols = extract_symbols(&tree, source, info.language, &info.path)
        .with_context(|| format!("extracting symbols from {}", info.path))?;
    // Every definition in a test file is test code; the parser's own marks
    // (cfg(test), @Test, describe(...)) add symbol-level detail on top.
    if info.is_test {
        for symbol in &mut symbols {
            symbol.is_test = true;
        }
    }
    codesage_protocol::work::checkpoint()?;
    let (mut refs, bindings) =
        extract_references_and_bindings(&tree, source, info.language, &info.path)
            .with_context(|| format!("extracting references from {}", info.path))?;
    dedupe_refs(&mut refs);
    populate_from_symbol(&symbols, &mut refs)?;
    let python_bindings = if info.language == codesage_protocol::Language::Python {
        codesage_parser::python_bindings::extract_python_bindings(&tree, source, &refs, &symbols)
    } else {
        bindings
    };
    let php_names = if info.language == codesage_protocol::Language::Php {
        codesage_parser::php_names::extract_php_names(&tree.root_node(), source)
    } else {
        Vec::new()
    };
    codesage_protocol::work::checkpoint()?;
    let fingerprints = file_fingerprints_cancellable(&tree, source, info.language)?;
    let boundaries = derive_from_tree_with_context(
        &refs,
        info.language,
        &tree,
        source,
        &info.path,
        java_context,
    );
    codesage_protocol::work::checkpoint()?;
    Ok(ParsedFile {
        info,
        symbols,
        refs,
        python_bindings,
        php_names,
        fingerprints,
        boundaries,
        degraded,
    })
}

/// Collapse overlapping query matches on the per-file `refs` UNIQUE key.
fn dedupe_refs(refs: &mut Vec<Reference>) {
    let mut seen = HashSet::new();
    refs.retain(|r| seen.insert((r.to_name.clone(), r.kind, r.line, r.col)));
}

pub(crate) fn fingerprint_inputs(p: &ParsedFile) -> Vec<FingerprintInput<'_>> {
    p.fingerprints
        .iter()
        .map(|f| FingerprintInput {
            name: &f.name,
            kind: f.kind.as_str(),
            line_start: f.line_start,
            line_end: f.line_end,
            leaf_count: f.leaf_count as u32,
            fp: &f.fp,
        })
        .collect()
}

/// Assign the innermost enclosing symbol; unowned references retain `None`.
fn populate_from_symbol(symbols: &[Symbol], refs: &mut [Reference]) -> Result<()> {
    if symbols.is_empty() {
        return Ok(());
    }
    let start = |symbol: &Symbol| (symbol.line_start, symbol.col_start);
    let end = |symbol: &Symbol| (symbol.line_end, symbol.col_end);
    // Outer before inner; of two equal spans the first listed comes last.
    let mut outer_first: Vec<&Symbol> = symbols.iter().rev().collect();
    outer_first.sort_by_key(|symbol| (start(symbol), std::cmp::Reverse(end(symbol))));
    let mut in_order: Vec<&mut Reference> = refs.iter_mut().collect();
    in_order.sort_by_key(|r| (r.line, r.col));
    let mut upcoming = outer_first.into_iter().peekable();
    let mut open: Vec<&Symbol> = Vec::new();
    for r in in_order {
        codesage_protocol::work::checkpoint()?;
        let position = (r.line, r.col);
        while let Some(symbol) = upcoming.next_if(|symbol| start(symbol) <= position) {
            open.push(symbol);
        }
        while open.pop_if(|symbol| end(symbol) <= position).is_some() {}
        if let Some(symbol) = open.last() {
            r.from_symbol = Some(symbol.qualified_name.clone());
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexStrategy {
    Full,
    Incremental,
}

const STRUCTURAL_INDEX_BATCH_SIZE: usize = 200;

/// Bump the relevant component whenever unchanged bytes can yield different
/// symbols, references, fingerprints, or trust boundaries. Raw hashes stay separate.
pub const STRUCTURAL_INTERPRETATION: &str = codesage_protocol::python::BINDING_INTERPRETATION;

/// Whether an indexed file is test code. Rows written under the current
/// interpretation carry a trustworthy `files.is_test`; a row indexed by an
/// older binary reads 0 for every file, so it falls back to the discovery
/// path heuristic until `codesage index` reparses it.
pub(crate) fn file_is_test(path: &str, stored: bool, interpretation: Option<&str>) -> bool {
    stored
        || (interpretation != Some(STRUCTURAL_INTERPRETATION)
            && codesage_parser::discover::is_test_like_path(path))
}

type ParseResults<'a> = Vec<(&'a FileInfo, Result<ParsedFile>)>;

fn parse_batch<'a>(
    root: &Path,
    batch: &[&'a FileInfo],
    java_context: &JavaTypeContext,
) -> ParseResults<'a> {
    batch
        .par_iter()
        .map(|f| (*f, parse_one(root, f, java_context)))
        .collect()
}

/// Skip and record unreadable or unparseable files; retain degraded parses.
fn keep_parsed(results: ParseResults<'_>, stats: &mut IndexStats) -> Vec<ParsedFile> {
    let mut parsed = Vec::with_capacity(results.len());
    for (file, result) in results {
        match result {
            Ok(p) => {
                if p.degraded {
                    tracing::debug!(
                        path = %file.path,
                        "structural parse recovered from syntax errors; symbols outside the damaged regions were extracted"
                    );
                }
                parsed.push(p);
            }
            Err(e) => {
                stats.files_failed += 1;
                stats.failed_paths.push(file.path.clone());
                tracing::warn!(
                    path = %file.path,
                    error = %format!("{e:#}"),
                    "skipping file during structural index"
                );
            }
        }
    }
    parsed
}

/// Write one file's rows inside the caller's transaction.
fn write_one(db: &Database, p: &ParsedFile) -> Result<()> {
    let file_id = db.upsert_file(&p.info)?;
    db.insert_symbols(file_id, &p.symbols)?;
    db.insert_references(file_id, &p.refs)?;
    db.insert_python_bindings(file_id, &p.python_bindings)?;
    db.insert_php_names(file_id, &p.php_names)?;
    db.insert_fingerprints(file_id, &fingerprint_inputs(p))?;
    db.replace_file_trust_boundaries(file_id, &p.boundaries)?;
    db.record_file_interpretation(file_id, STRUCTURAL_INTERPRETATION)?;
    Ok(())
}

/// Parse batch N+1 on a scoped thread while batch N is written, so the
/// serial SQLite writes overlap the parallel parse. Batches are written, and
/// failures recorded, in the same order as a sequential parse-then-write loop.
fn parse_and_write(
    root: &Path,
    db: &Database,
    files: &[&FileInfo],
    stats: &mut IndexStats,
    java_context: &JavaTypeContext,
    verbose: bool,
) -> Result<()> {
    write_batches_while_parsing(db, files, stats, verbose, |batch| {
        parse_batch(root, batch, java_context)
    })
}

fn write_batches_while_parsing<'a>(
    db: &Database,
    files: &[&'a FileInfo],
    stats: &mut IndexStats,
    verbose: bool,
    parse: impl Fn(&[&'a FileInfo]) -> ParseResults<'a> + Sync,
) -> Result<()> {
    let mut batches = files.chunks(STRUCTURAL_INDEX_BATCH_SIZE);
    let Some(first) = batches.next() else {
        return Ok(());
    };
    let parse = &parse;
    std::thread::scope(|scope| {
        let mut results = parse(first);
        loop {
            let next = batches
                .next()
                .map(|batch| scope.spawn(move || parse(batch)));
            let parsed = keep_parsed(results, stats);
            if verbose {
                tracing::info!(
                    parsed = parsed.len(),
                    failed = stats.files_failed,
                    "structural parse batch complete, writing to db"
                );
            }
            if let Err(e) = write_parsed_batch(db, &parsed, stats) {
                // The pass is aborting: drop the read-ahead batch, including a
                // panic, so the scope exit cannot replace the database error.
                if let Some(next) = next {
                    let _ = next.join();
                }
                return Err(e);
            }
            let Some(next) = next else {
                return Ok(());
            };
            results = next
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        }
    })
}

fn count_written(stats: &mut IndexStats, p: &ParsedFile) {
    stats.symbols_found += p.symbols.len();
    stats.references_found += p.refs.len();
    stats.files_indexed += 1;
    if p.degraded {
        stats.files_degraded += 1;
        *stats
            .files_degraded_by_language
            .entry(p.info.language.to_string())
            .or_default() += 1;
    }
}

/// Commit whole files in batches, retrying failed batches per file.
/// Only UNIQUE/PRIMARY KEY violations count as file failures. Other database
/// errors abort before full-pass cleanup can delete previously committed data.
fn write_parsed_batch(db: &Database, parsed: &[ParsedFile], stats: &mut IndexStats) -> Result<()> {
    if parsed.is_empty() {
        return Ok(());
    }

    let batch_result = db.execute_batch(|db| {
        for p in parsed {
            write_one(db, p)?;
        }
        Ok(())
    });
    match batch_result {
        Ok(()) => {
            for p in parsed {
                count_written(stats, p);
            }
            return Ok(());
        }
        Err(e) => tracing::warn!(
            files = parsed.len(),
            error = %format!("{e:#}"),
            "structural write batch failed; retrying each file in its own transaction"
        ),
    }

    for p in parsed {
        match db.execute_batch(|db| write_one(db, p)) {
            Ok(()) => count_written(stats, p),
            Err(e) if !is_unique_violation(&e) => {
                return Err(e).with_context(|| {
                    format!(
                        "writing structural rows for {}: database error, aborting the pass",
                        p.info.path
                    )
                });
            }
            Err(e) => {
                stats.files_failed += 1;
                stats.failed_paths.push(p.info.path.clone());
                tracing::warn!(
                    path = %p.info.path,
                    error = %format!("{e:#}"),
                    "skipping file during structural index: write rejected"
                );
            }
        }
    }
    Ok(())
}

fn index(
    root: &Path,
    db: &Database,
    exclude_patterns: &[String],
    strategy: IndexStrategy,
    verbose: bool,
) -> Result<IndexStats> {
    let cache = if strategy == IndexStrategy::Incremental {
        db.file_hash_cache()?
    } else {
        HashMap::new()
    };
    let previous = header_routing_context(db)?;
    let discovery = discover_files_report_with_context(root, exclude_patterns, &cache, &previous)?;
    db.replace_file_hash_cache(&discovery.hash_cache)?;
    let stats = index_discovery_report(root, db, &discovery, strategy, verbose)?;
    let configs_changed = db.replace_js_path_configs(&crate::js_config::read_js_path_configs(
        root,
        discovery
            .files
            .iter()
            .filter(|file| is_js_language(file.language))
            .map(|file| file.path.as_str()),
    ))?;
    // Mappings depend only on the configs, the import rows, the file set, and
    // what the disk has where a package target names no indexed file; a pass
    // that changed none of them keeps the stored ones unless an earlier pass
    // stopped between its writes and its remap.
    if strategy == IndexStrategy::Full
        || configs_changed
        || stats.files_indexed > 0
        || stats.files_removed > 0
        || stats.files_failed > 0
        || db.js_aliases_stale()?
        || js_probes_changed(root, db)?
    {
        refresh_js_import_mappings(Some(root), db)?;
    }
    Ok(stats)
}

fn is_js_language(language: Language) -> bool {
    matches!(language, Language::JavaScript | Language::TypeScript)
}

/// Map every bare JS/TS import specifier through its importer's governing
/// config and package files against the indexed file set and store the
/// results, so queries resolve an alias with one lookup. Runs after every pass
/// that can change the configs, the import rows, or the file set. Without a
/// `root`, paths on disk are as the last pass found them.
fn refresh_js_import_mappings(root: Option<&Path>, db: &Database) -> Result<()> {
    forget_emptied_js_packages(db)?;
    let configs = db.js_path_configs()?;
    let mut rows = Vec::new();
    let mut probes = Vec::new();
    if !configs.maps_nothing() {
        let indexed = IndexedSet::new(root, db)?;
        for (importer, spec, loads) in db.js_import_loads()? {
            codesage_protocol::work::checkpoint()?;
            let mapped =
                crate::bundle::js_mapped_specifiers(&configs, &spec, &importer, loads, &indexed)?;
            rows.extend(
                mapped
                    .into_iter()
                    .map(|mapping| (importer.clone(), spec.clone(), mapping)),
            );
        }
        rows.sort();
        probes = indexed.probes.into_inner().into_iter().collect();
    }
    db.replace_js_path_probes(&probes)?;
    db.replace_js_import_mappings(&rows)
}

/// Whether a path the last remap looked up on disk has changed since: a
/// directory without indexed files, or a `package.json` in one.
fn js_probes_changed(root: &Path, db: &Database) -> Result<bool> {
    let disk = crate::js_config::Disk::new(root);
    Ok(db.js_path_probes()?.iter().any(|(path, known)| {
        let manifest = known.manifest.is_some();
        disk.probe(path, manifest) != *known
    }))
}

/// Drop the package files of directories that no longer hold a JS/TS file, at
/// any depth: a full index doesn't read them, and such a package could still
/// share a name with another workspace member.
fn forget_emptied_js_packages(db: &Database) -> Result<()> {
    let configs = db.js_path_configs()?;
    if !configs
        .configs()
        .iter()
        .any(|config| crate::js_config::is_package_file(&config.path))
    {
        return Ok(());
    }
    let files = db.all_files_with_id_and_language()?;
    let dirs = crate::js_config::enclosing_dirs(
        files
            .iter()
            .filter(|(_, _, language)| is_js_language(*language))
            .map(|(_, path, _)| path.as_str()),
    );
    let (kept, emptied): (Vec<_>, Vec<_>) = configs.configs().iter().partition(|config| {
        !crate::js_config::is_package_file(&config.path)
            || dirs.contains(codesage_protocol::js_paths::parent_dir(&config.path))
    });
    if !emptied.is_empty() {
        let kept: Vec<_> = kept.into_iter().cloned().collect();
        db.replace_js_path_configs(&kept)?;
    }
    Ok(())
}

struct IndexedSet {
    files: HashSet<String>,
    directories: HashSet<String>,
    disk: Option<crate::js_config::Disk>,
    /// What was asked of the disk, or of the last pass without one.
    probes: RefCell<BTreeMap<String, JsPathProbe>>,
}

impl IndexedSet {
    fn new(root: Option<&Path>, db: &Database) -> Result<Self> {
        let files = db.all_file_paths()?;
        let mut directories = HashSet::new();
        for file in &files {
            let mut path = file.as_str();
            while let Some((dir, _)) = path.rsplit_once('/')
                && directories.insert(dir.to_string())
            {
                path = dir;
            }
        }
        let probes = match root {
            Some(_) => BTreeMap::new(),
            None => db.js_path_probes()?.into_iter().collect(),
        };
        Ok(Self {
            files: files.into_iter().collect(),
            directories,
            disk: root.map(crate::js_config::Disk::new),
            probes: RefCell::new(probes),
        })
    }

    fn probe(&self, path: &str, manifest: bool) -> JsPathProbe {
        let mut probes = self.probes.borrow_mut();
        let known = probes.get(path);
        match (&self.disk, known) {
            (_, Some(known)) if known.manifest.is_some() || !manifest => known.clone(),
            (Some(disk), _) => {
                let probe = disk.probe(path, manifest);
                probes.insert(path.to_string(), probe.clone());
                probe
            }
            (None, known) => known.cloned().unwrap_or_default(),
        }
    }
}

impl crate::bundle::IndexedPaths for IndexedSet {
    fn file(&self, path: &str) -> Result<bool> {
        Ok(self.files.contains(path))
    }

    fn directory(&self, path: &str) -> Result<bool> {
        Ok(self.directories.contains(path)
            || !self.files.contains(path) && self.probe(path, false).directory)
    }

    fn manifest(&self, dir: &str) -> Result<Option<JsPathConfig>> {
        if self.files.contains(dir) {
            return Ok(None);
        }
        Ok(self.probe(dir, true).manifest.flatten())
    }
}

/// Reread the configs after a single-file pass when an indexed JS/TS file
/// sits in or below a directory whose config files are not all recorded,
/// such as the first source file next to a new `tsconfig.json`,
/// `package.json` or `pnpm-workspace.yaml`.
fn refresh_js_path_configs_for(root: &Path, db: &Database, files: &[FileInfo]) -> Result<bool> {
    let dirs = crate::js_config::enclosing_dirs(
        files
            .iter()
            .filter(|file| is_js_language(file.language))
            .map(|file| file.path.as_str()),
    );
    if dirs.is_empty() {
        return Ok(false);
    }
    let recorded = db.js_path_configs()?;
    if crate::js_config::config_files_in(root, &dirs)
        .iter()
        .all(|path| recorded.is_input(path))
    {
        return Ok(false);
    }
    let indexed = db.all_files_with_id_and_language()?;
    db.replace_js_path_configs(&crate::js_config::read_js_path_configs(
        root,
        indexed
            .iter()
            .filter(|(_, _, language)| is_js_language(*language))
            .map(|(_, path, _)| path.as_str()),
    ))
}

fn is_js_path(path: &str) -> bool {
    codesage_parser::detect::detect_language(Path::new(path)).is_some_and(is_js_language)
}

pub(crate) fn header_routing_context(db: &Database) -> Result<Vec<FileInfo>> {
    let interpretations = db.all_file_interpretations()?;
    let files = db.overlay_file_infos()?;
    if files
        .iter()
        .filter(|file| {
            file.path.ends_with(".h")
                || codesage_parser::header::is_cpp_evidence(Path::new(&file.path))
        })
        .any(|file| {
            interpretations.get(&file.path).and_then(Option::as_deref)
                != Some(STRUCTURAL_INTERPRETATION)
        })
    {
        return Ok(Vec::new());
    }
    Ok(files)
}

/// Index an already-discovered file set. `files` is the complete set for
/// `root`: paths in the table but not in `files` are removed as orphans.
#[cfg(test)]
fn index_discovered(
    root: &Path,
    db: &Database,
    files: &[FileInfo],
    strategy: IndexStrategy,
    verbose: bool,
) -> Result<IndexStats> {
    index_discovery_report(
        root,
        db,
        &DiscoveryReport {
            files: files.to_vec(),
            failed_paths: Vec::new(),
            hash_cache: HashMap::new(),
            hashes_reused: 0,
            bytes_hashed: 0,
        },
        strategy,
        verbose,
    )
}

fn index_discovery_report(
    root: &Path,
    db: &Database,
    discovery: &DiscoveryReport,
    strategy: IndexStrategy,
    verbose: bool,
) -> Result<IndexStats> {
    let files = &discovery.files;
    let mut stats = IndexStats::default();
    let cpp_context = |files: &[FileInfo]| {
        files
            .iter()
            .filter(|file| codesage_parser::header::is_cpp_evidence(Path::new(&file.path)))
            .map(|file| {
                (
                    file.path.clone(),
                    (file.content_hash.clone(), file.language),
                )
            })
            .collect::<HashMap<_, _>>()
    };
    let headers = |files: &[FileInfo]| {
        files
            .iter()
            .filter(|file| file.path.ends_with(".h"))
            .map(|file| {
                (
                    file.path.clone(),
                    (file.content_hash.clone(), file.language),
                )
            })
            .collect::<HashMap<_, _>>()
    };
    let previous = db.overlay_file_infos()?;
    let previous_cpp = cpp_context(&previous);
    let current_cpp = cpp_context(files);
    let previous_headers = headers(&previous);
    let current_headers = headers(files);
    let header_membership_changed = previous_headers.len() != current_headers.len()
        || previous_headers
            .keys()
            .any(|path| !current_headers.contains_key(path));
    // Orphan removal is atomic. C++ edits can leave a mixed context after a
    // partial write, even when the complete old and new header decisions match.
    let only_cpp_removals = current_cpp.len() < previous_cpp.len()
        && current_cpp
            .iter()
            .all(|(path, state)| previous_cpp.get(path) == Some(state));
    let retained_headers = only_cpp_removals && previous_headers == current_headers;
    if (previous_cpp != current_cpp && !retained_headers)
        || header_membership_changed
        || discovery
            .failed_paths
            .iter()
            .any(|path| is_header_context_path(path))
    {
        mark_header_context_stale(db)?;
    }

    if verbose {
        tracing::info!(total = files.len(), "discovered files for structural index");
    }

    let discovered_paths: HashSet<&str> = files
        .iter()
        .map(|f| f.path.as_str())
        .chain(discovery.failed_paths.iter().map(String::as_str))
        .collect();
    let existing_paths = db.all_file_paths()?;
    let existing_languages: HashMap<_, _> = db
        .all_files_with_id_and_language()?
        .into_iter()
        .map(|(_, path, language)| (path, language))
        .collect();
    let orphans: Vec<&str> = existing_paths
        .iter()
        .filter(|p| !discovered_paths.contains(p.as_str()))
        .map(|p| p.as_str())
        .collect();
    if !orphans.is_empty() {
        db.mark_js_aliases_stale()?;
        db.execute_batch(|db| {
            for path in &orphans {
                db.remove_file(path)?;
            }
            Ok(())
        })?;
        stats.files_removed = orphans.len();
    }

    let unavailable_java_source = discovery.failed_paths.iter().any(|path| {
        path.ends_with(".java") || existing_languages.get(path) == Some(&Language::Java)
    });
    let unavailable_header_source = discovery
        .failed_paths
        .iter()
        .any(|path| is_header_context_path(path));
    let mut to_parse: Vec<&FileInfo> = match strategy {
        IndexStrategy::Full => files.iter().collect(),
        IndexStrategy::Incremental => {
            let existing_hashes = db.all_file_hashes()?;
            let interpretations = db.all_file_interpretations()?;
            let java_changed = unavailable_java_source
                || files.iter().any(|file| {
                    file.language == Language::Java
                        && (existing_hashes.get(&file.path) != Some(&file.content_hash)
                            || existing_languages.get(&file.path) != Some(&file.language)
                            || interpretations.get(&file.path).and_then(Option::as_deref)
                                != Some(STRUCTURAL_INTERPRETATION))
                })
                || orphans
                    .iter()
                    .any(|path| existing_languages.get(*path) == Some(&Language::Java));
            files
                .iter()
                .filter(|f| {
                    existing_hashes.get(&f.path) != Some(&f.content_hash)
                        || (f.language == Language::Java && java_changed)
                        || existing_languages.get(&f.path) != Some(&f.language)
                        || interpretations.get(&f.path).and_then(Option::as_deref)
                            != Some(STRUCTURAL_INTERPRETATION)
                })
                .collect()
        }
    };
    if strategy == IndexStrategy::Incremental {
        stats.files_skipped = files.len() - to_parse.len();
    }

    if verbose {
        tracing::info!(files_to_parse = to_parse.len(), "parsing files");
    }

    let java_paths: Vec<_> = files
        .iter()
        .filter(|file| file.language == Language::Java)
        .map(|file| file.path.clone())
        .collect();
    let mut context_failed_paths = Vec::new();
    if unavailable_header_source {
        to_parse.retain(|file| {
            if file.path.ends_with(".h") {
                context_failed_paths.push(file.path.clone());
                false
            } else {
                true
            }
        });
    }
    let java_context = if to_parse.iter().any(|file| file.language == Language::Java)
        || unavailable_java_source
    {
        let context = (|| {
            ensure!(
                !unavailable_java_source,
                "Java source unavailable during discovery"
            );
            JavaTypeContext::from_files(root, &java_paths)
        })();
        match context {
            Ok(context) => context,
            Err(error) => {
                tracing::warn!(error = %format!("{error:#}"), "Java declaration context unavailable; retaining Java rows for retry");
                mark_java_context_stale(db)?;
                to_parse.retain(|file| {
                    if file.language == Language::Java {
                        context_failed_paths.push(file.path.clone());
                        false
                    } else {
                        true
                    }
                });
                JavaTypeContext::default()
            }
        }
    } else {
        JavaTypeContext::default()
    };

    if !to_parse.is_empty() {
        db.mark_js_aliases_stale()?;
    }
    parse_and_write(root, db, &to_parse, &mut stats, &java_context, verbose)?;

    // Full passes discard failed files' stale rows and hashes so later passes retry.
    // Incremental passes retain old rows across transient read failures.
    if strategy == IndexStrategy::Full && !stats.failed_paths.is_empty() {
        db.mark_js_aliases_stale()?;
        db.execute_batch(|db| {
            for path in &stats.failed_paths {
                db.remove_structural_file(path)?;
            }
            Ok(())
        })?;
    }

    stats.files_failed += discovery.failed_paths.len();
    stats
        .failed_paths
        .extend(discovery.failed_paths.iter().cloned());
    stats.files_failed += context_failed_paths.len();
    stats.failed_paths.extend(context_failed_paths);
    if stats
        .failed_paths
        .iter()
        .any(|path| is_header_context_path(path))
    {
        mark_header_context_stale(db)?;
    }
    Ok(stats)
}

pub fn full_index(
    root: &Path,
    db: &Database,
    exclude_patterns: &[String],
    verbose: bool,
) -> Result<IndexStats> {
    index(root, db, exclude_patterns, IndexStrategy::Full, verbose)
}

pub fn incremental_index(
    root: &Path,
    db: &Database,
    exclude_patterns: &[String],
    verbose: bool,
) -> Result<IndexStats> {
    index(
        root,
        db,
        exclude_patterns,
        IndexStrategy::Incremental,
        verbose,
    )
}

/// Index the named files only. Never purges a failed file's rows: this pass
/// does not see the whole table.
pub fn index_files(
    root: &Path,
    db: &Database,
    files: &[FileInfo],
    verbose: bool,
) -> Result<IndexStats> {
    let mut stats = IndexStats::default();

    let mut normalized_files: Vec<FileInfo> = Vec::with_capacity(files.len());
    let mut seen_paths: HashSet<String> = HashSet::with_capacity(files.len());
    for file in files {
        let Some(normalized) =
            codesage_protocol::Handle::normalize_relative_path(Path::new(&file.path))
        else {
            tracing::warn!(
                path = %file.path.escape_debug(),
                "skipping unsupported path in index_files"
            );
            continue;
        };
        if seen_paths.insert(normalized.clone()) {
            normalized_files.push(FileInfo {
                path: normalized,
                ..file.clone()
            });
        }
    }
    let mut file_refs: Vec<&FileInfo> = normalized_files.iter().collect();

    if file_refs.is_empty() {
        return Ok(stats);
    }
    let known_paths: HashSet<_> = db.all_file_paths()?.into_iter().collect();
    if file_refs.iter().any(|file| {
        codesage_parser::header::is_cpp_evidence(Path::new(&file.path))
            || (file.path.ends_with(".h") && !known_paths.contains(&file.path))
    }) {
        mark_header_context_stale(db)?;
    }

    if verbose {
        tracing::info!(count = file_refs.len(), "indexing specific files");
    }

    let java_changed = file_refs.iter().any(|file| file.language == Language::Java);
    let java_paths: Vec<_> = if java_changed {
        db.all_files_with_id_and_language()?
            .into_iter()
            .filter(|(_, _, language)| *language == Language::Java)
            .map(|(_, path, _)| path)
            .chain(
                file_refs
                    .iter()
                    .filter(|file| file.language == Language::Java)
                    .map(|file| file.path.clone()),
            )
            .collect::<HashSet<_>>()
            .into_iter()
            .collect()
    } else {
        Vec::new()
    };
    let mut context_error = None;
    let java_context = match JavaTypeContext::from_files(root, &java_paths) {
        Ok(context) => context,
        Err(error) => {
            mark_java_context_stale(db)?;
            file_refs.retain(|file| file.language != Language::Java);
            context_error = Some(error);
            JavaTypeContext::default()
        }
    };
    // A new file of any language can make a path a directory, where a `#` or a
    // package specifier then leads nowhere.
    let js_touched = file_refs
        .iter()
        .any(|file| is_js_language(file.language) || !known_paths.contains(&file.path));
    if js_touched {
        db.mark_js_aliases_stale()?;
    }
    parse_and_write(root, db, &file_refs, &mut stats, &java_context, false)?;
    // Only JS/TS rows and the file set feed the alias mappings; an edit to a
    // file of another language keeps them unless an earlier pass left them stale.
    let valid_owned: Vec<FileInfo> = file_refs.iter().map(|f| (*f).clone()).collect();
    if refresh_js_path_configs_for(root, db, &valid_owned)?
        || js_touched
        || db.js_aliases_stale()?
    {
        refresh_js_import_mappings(Some(root), db)?;
    }
    if let Some(error) = context_error {
        return Err(error)
            .context("Java declaration context unavailable; retaining Java rows for retry");
    }
    if java_changed {
        refresh_java_boundaries(root, db)?;
    }

    Ok(stats)
}

fn refresh_java_boundaries(root: &Path, db: &Database) -> Result<()> {
    let java_files: Vec<_> = db
        .all_files_with_id_and_language()?
        .into_iter()
        .filter(|(_, _, language)| *language == Language::Java)
        .collect();
    if let Err(error) = derive_for_files_with_source(root, db, &java_files) {
        mark_java_context_stale(db)?;
        return Err(error).context("refreshing Java declaration dependent boundaries");
    }
    Ok(())
}

fn mark_java_context_stale(db: &Database) -> Result<()> {
    let files = db.all_files_with_id_and_language()?;
    db.execute_batch(|db| {
        for (id, _, language) in &files {
            if *language == Language::Java {
                db.record_file_interpretation(*id, "codesage/structural/java-context-stale")?;
            }
        }
        Ok(())
    })
}

fn is_header_context_path(path: &str) -> bool {
    path.ends_with(".h") || codesage_parser::header::is_cpp_evidence(Path::new(path))
}

fn mark_header_context_stale(db: &Database) -> Result<()> {
    let files = db.all_files_with_id_and_language()?;
    db.execute_batch(|db| {
        for (id, path, _) in &files {
            if path.ends_with(".h") {
                db.record_file_interpretation(*id, "codesage/structural/header-context-stale")?;
            }
        }
        Ok(())
    })
}

pub fn remove_files_with_source(root: &Path, db: &Database, paths: &[String]) -> Result<usize> {
    let java_changed = paths.iter().any(|path| path.ends_with(".java"))
        || db
            .all_files_with_id_and_language()?
            .iter()
            .any(|(_, path, language)| *language == Language::Java && paths.contains(path));
    let removed = remove_indexed_files(Some(root), db, paths)?;
    if java_changed {
        refresh_java_boundaries(root, db)?;
    }
    Ok(removed)
}

pub fn remove_files(db: &Database, paths: &[String]) -> Result<usize> {
    remove_indexed_files(None, db, paths)
}

fn remove_indexed_files(root: Option<&Path>, db: &Database, paths: &[String]) -> Result<usize> {
    if paths.iter().any(|path| is_header_context_path(path)) {
        mark_header_context_stale(db)?;
    }
    // A removed JS/TS file can leave an alias to fall through to a later
    // substitution or stay unresolved, and the last file of any language below
    // a path leaves it free to name the file beside it.
    let mut js_removed = false;
    for path in paths {
        js_removed = js_removed || is_js_path(path) || db.file_id_for_path(path)?.is_some();
    }
    if js_removed {
        db.mark_js_aliases_stale()?;
    }
    let mut removed = 0;
    db.execute_batch(|db| {
        for path in paths {
            db.remove_file(path)?;
            removed += 1;
        }
        Ok(())
    })?;
    if js_removed || db.js_aliases_stale()? {
        refresh_js_import_mappings(root, db)?;
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use codesage_parser::discover::content_hash;
    use codesage_protocol::{Language, ReferenceKind, SymbolKind};

    fn file(root: &Path, path: &str, language: Language, source: &[u8]) -> FileInfo {
        std::fs::write(root.join(path), source).unwrap();
        FileInfo {
            path: path.to_string(),
            language,
            content_hash: content_hash(source),
            is_test: false,
        }
    }

    #[test]
    fn structural_reader_reparses_replacement_and_records_its_actual_hash() {
        let root = tempfile::tempdir().unwrap();
        let info = file(root.path(), "a.rs", Language::Rust, b"fn before() {}\n");
        let source = b"fn after() {}\n";
        let replacement = root.path().join("replacement");
        std::fs::write(&replacement, source).unwrap();
        std::fs::rename(replacement, root.path().join("a.rs")).unwrap();

        let parsed = parse_one(root.path(), &info, &JavaTypeContext::default()).unwrap();

        assert_eq!(parsed.info.content_hash, content_hash(source));
        assert_eq!(parsed.symbols.len(), 1);
        assert_eq!(parsed.symbols[0].name, "after");
    }

    #[test]
    fn call_in_partial_preprocessor_arm_belongs_to_enclosing_function() {
        type Case = (
            &'static str,
            Language,
            &'static [u8],
            &'static [(&'static str, u32)],
        );
        let cases: [Case; 3] = [
            (
                "damaged.c",
                Language::C,
                b"void handle(int id)\n{\n    if (id == 1) {\n        a(id);\n    }\n#if defined(USE_V)\n    else if (id == 2) {\n        b(id);\n    }\n#endif\n    else {\n        c(id);\n    }\n}\n",
                &[("a", 4), ("b", 8), ("c", 12)],
            ),
            (
                "macro.c",
                Language::C,
                b"void handle(int x)\n{\n    if (x) {\n        a(x);\n    }\n#if defined(A)\n    else ZEND_HASH_FOREACH_VAL(ht, v) {\n        b(x);\n    } ZEND_HASH_FOREACH_END();\n#endif\n}\n",
                &[
                    ("a", 4),
                    ("ZEND_HASH_FOREACH_VAL", 7),
                    ("b", 8),
                    ("ZEND_HASH_FOREACH_END", 9),
                ],
            ),
            (
                "catch.cpp",
                Language::Cpp,
                b"void handle(int id)\n{\n    try {\n        a(id);\n    }\n#if defined(E)\n    catch (const std::exception &e) {\n        b(e);\n    }\n#endif\n    catch (...) {\n        c();\n    }\n}\n",
                &[("a", 4), ("b", 8), ("c", 12)],
            ),
        ];
        for (path, language, source, calls) in cases {
            let info = FileInfo {
                path: path.to_string(),
                language,
                content_hash: content_hash(source),
                is_test: false,
            };
            let parsed = parse_source(&info, source, &JavaTypeContext::default()).unwrap();
            let callers: Vec<_> = parsed
                .refs
                .iter()
                .filter(|r| r.kind == ReferenceKind::Call)
                .map(|r| (r.to_name.as_str(), r.line, r.from_symbol.as_deref()))
                .collect();
            let expected: Vec<_> = calls
                .iter()
                .map(|&(name, line)| (name, line, Some("handle")))
                .collect();
            assert_eq!(callers, expected, "{path}");
        }
    }

    #[test]
    fn calls_under_split_loop_and_switch_headers_keep_their_caller() {
        type Case = (
            &'static str,
            Language,
            &'static [u8],
            &'static [(&'static str, u32, &'static str)],
        );
        let split: &[u8] = b"void f1(int n)\n{\n#ifdef X\n    for (int i = 0; i < n; i++) {\n#else\n    for (int i = n; i > 0; i--) {\n#endif\n        b2(n);\n    }\n}\n\nvoid s1(int n)\n{\n#ifdef X\n    switch (n) {\n#else\n    switch (n + 1) {\n#endif\n    case 1:\n        b3(n);\n        break;\n    }\n}\n\nvoid ws(int n)\n{\n#ifdef X\n    while (n > 0) {\n#else\n    while (n > 1) {\n#endif\n        b4(n);\n    }\n}\n";
        let split_calls: &[(&str, u32, &str)] =
            &[("b2", 8, "f1"), ("b3", 20, "s1"), ("b4", 32, "ws")];
        let cases: [Case; 3] = [
            ("split.c", Language::C, split, split_calls),
            ("split.cpp", Language::Cpp, split, split_calls),
            (
                "constexpr.cpp",
                Language::Cpp,
                b"void k1(int x)\n{\n    if (x) {\n        a(x);\n    }\n#if defined(A)\n    else if constexpr (X > 2) {\n        b(x);\n    }\n#endif\n}\n",
                &[("a", 4, "k1"), ("b", 8, "k1")],
            ),
        ];
        for (path, language, source, calls) in cases {
            let info = FileInfo {
                path: path.to_string(),
                language,
                content_hash: content_hash(source),
                is_test: false,
            };
            let parsed = parse_source(&info, source, &JavaTypeContext::default()).unwrap();
            let callers: Vec<_> = parsed
                .refs
                .iter()
                .filter(|r| r.kind == ReferenceKind::Call)
                .map(|r| (r.to_name.as_str(), r.line, r.from_symbol.as_deref()))
                .collect();
            let expected: Vec<_> = calls
                .iter()
                .map(|&(name, line, caller)| (name, line, Some(caller)))
                .collect();
            assert_eq!(callers, expected, "{path}");
        }
    }

    #[test]
    fn structural_reader_rejects_header_context_snapshot_drift() {
        let root = tempfile::tempdir().unwrap();
        for (path, language) in [("api.h", Language::C), ("api.cpp", Language::Cpp)] {
            let info = file(
                root.path(),
                path,
                language,
                b"struct Before { int value; };\n",
            );
            std::fs::write(root.path().join(path), b"struct After { int value; };\n").unwrap();
            let Err(error) = parse_one(root.path(), &info, &JavaTypeContext::default()) else {
                panic!("snapshot drift must fail");
            };
            assert!(
                error.to_string().contains("changed after header routing"),
                "{error:#}"
            );
        }
    }

    #[test]
    fn structural_reader_rejects_growth_beyond_discovery_cap() {
        let root = tempfile::tempdir().unwrap();
        let info = file(root.path(), "a.rs", Language::Rust, b"fn before() {}\n");
        std::fs::File::options()
            .write(true)
            .open(root.path().join("a.rs"))
            .unwrap()
            .set_len(codesage_parser::discover::MAX_INDEXABLE_FILE_BYTES + 1)
            .unwrap();

        let error = parse_one(root.path(), &info, &JavaTypeContext::default()).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("exceeds the indexable file size cap")
        );
    }

    #[test]
    fn interpretation_upgrade_reparses_unchanged_bytes_and_keeps_raw_hashes() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let info = file(
            root.path(),
            "a.py",
            Language::Python,
            b"def actual():\n    open('x')\n",
        );
        seed_symbol(&db, &info, "obsolete");
        let id = db.all_files_with_id_and_language().unwrap()[0].0;
        db.record_file_interpretation(
            id,
            "codesage/structural/v1;parser-queries=2;extraction=3;trust-boundaries=1",
        )
        .unwrap();
        let stats = incremental_index(root.path(), &db, &[], false).unwrap();
        assert_eq!(stats.files_indexed, 1);
        assert_eq!(db.symbols_for_file("a.py").unwrap()[0].name, "actual");
        assert_eq!(db.all_file_hashes().unwrap()["a.py"], info.content_hash);
        assert_eq!(
            db.all_file_interpretations().unwrap()["a.py"].as_deref(),
            Some(STRUCTURAL_INTERPRETATION)
        );
        assert_eq!(
            incremental_index(root.path(), &db, &[], false)
                .unwrap()
                .files_skipped,
            1
        );
        let fresh = Database::open_in_memory().unwrap();
        full_index(root.path(), &fresh, &[], false).unwrap();
        assert_eq!(
            db.symbols_for_file("a.py").unwrap(),
            fresh.symbols_for_file("a.py").unwrap()
        );
        assert_eq!(
            db.trust_boundaries_for_file_path("a.py").unwrap(),
            fresh.trust_boundaries_for_file_path("a.py").unwrap()
        );
    }

    #[test]
    fn multi_batch_pass_writes_every_batch_and_records_failures_in_order() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let count = 2 * STRUCTURAL_INDEX_BATCH_SIZE + 7;
        let failing = [3, STRUCTURAL_INDEX_BATCH_SIZE + 1, count - 1];
        let files: Vec<_> = (0..count)
            .map(|i| {
                let path = format!("m{i:03}.py");
                if failing.contains(&i) {
                    unreadable(&path, Language::Python)
                } else {
                    let source = format!("def f{i}(): pass\n");
                    file(root.path(), &path, Language::Python, source.as_bytes())
                }
            })
            .collect();
        let stats = index_files(root.path(), &db, &files, false).unwrap();
        let expected_failed: Vec<_> = failing.iter().map(|i| format!("m{i:03}.py")).collect();
        assert_eq!(stats.failed_paths, expected_failed);
        assert_eq!(stats.files_indexed, count - failing.len());
        for (i, info) in files.iter().enumerate() {
            let names: Vec<_> = db
                .symbols_for_file(&info.path)
                .unwrap()
                .into_iter()
                .map(|symbol| symbol.name)
                .collect();
            let expected = if failing.contains(&i) {
                Vec::new()
            } else {
                vec![format!("f{i}")]
            };
            assert_eq!(names, expected, "{}", info.path);
        }
    }

    #[test]
    fn targeted_pass_does_not_attest_untouched_or_failed_legacy_files() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let good = file(
            root.path(),
            "a.py",
            Language::Python,
            b"def actual(): pass\n",
        );
        let failed = unreadable("failed.py", Language::Python);
        let untouched = unreadable("untouched.py", Language::Python);
        for info in [&good, &failed, &untouched] {
            seed_symbol(&db, info, "obsolete");
        }
        let stats = index_files(root.path(), &db, &[good, failed], false).unwrap();
        assert_eq!(stats.files_indexed, 1);
        assert_eq!(stats.failed_paths, ["failed.py"]);
        let versions = db.all_file_interpretations().unwrap();
        assert_eq!(versions["a.py"].as_deref(), Some(STRUCTURAL_INTERPRETATION));
        assert_eq!(versions["failed.py"], None);
        assert_eq!(versions["untouched.py"], None);
        assert_eq!(
            db.symbols_for_file("failed.py").unwrap()[0].name,
            "obsolete"
        );
    }

    #[test]
    fn old_writer_cannot_preserve_current_interpretation_for_matching_raw_hashes() {
        for source in [b"def actual(): pass\n".as_slice(), b"def updated(): pass\n"] {
            let root = tempfile::tempdir().unwrap();
            let db = Database::open_in_memory().unwrap();
            file(
                root.path(),
                "a.py",
                Language::Python,
                b"def actual(): pass\n",
            );
            full_index(root.path(), &db, &[], false).unwrap();
            let info = file(root.path(), "a.py", Language::Python, source);
            db.execute_raw_for_tests(&format!(
                "INSERT INTO files (path, language, content_hash, indexed_at)
                 VALUES ('a.py', 'python', '{}', unixepoch())
                 ON CONFLICT(path) DO UPDATE SET
                   language = excluded.language,
                   content_hash = excluded.content_hash,
                   indexed_at = excluded.indexed_at;
                 DELETE FROM symbols WHERE file_id = (SELECT id FROM files WHERE path = 'a.py');",
                info.content_hash,
            ))
            .unwrap();
            db.upsert_semantic_file_hash("a.py", &info.content_hash)
                .unwrap();
            assert_eq!(db.all_file_interpretations().unwrap()["a.py"], None);
            let stats = incremental_index(root.path(), &db, &[], false).unwrap();
            assert_eq!(stats.files_indexed, 1);
            assert_eq!(db.symbols_for_file("a.py").unwrap().len(), 1);
            assert_eq!(db.all_file_hashes().unwrap()["a.py"], info.content_hash);
            assert_eq!(
                db.all_file_interpretations().unwrap()["a.py"].as_deref(),
                Some(STRUCTURAL_INTERPRETATION)
            );
            assert_eq!(db.all_semantic_file_hashes().unwrap().len(), 0);
        }
    }

    #[test]
    fn structural_rewrite_invalidates_semantic_hashes_for_every_model() {
        let root = tempfile::tempdir().unwrap();
        let database_dir = tempfile::tempdir().unwrap();
        let database_path = database_dir.path().join("index.db");
        let first = Database::open_for_model(&database_path, "first", 3).unwrap();
        let second = Database::open_for_model(&database_path, "second", 3).unwrap();
        let info = file(
            root.path(),
            "a.py",
            Language::Python,
            b"def actual(): pass\n",
        );
        seed_symbol(&first, &info, "obsolete");
        for db in [&first, &second] {
            db.upsert_semantic_file_hash("a.py", &info.content_hash)
                .unwrap();
            db.upsert_semantic_file_hash("untouched.py", "untouched")
                .unwrap();
        }
        index_files(root.path(), &first, &[info], false).unwrap();
        for db in [&first, &second] {
            assert_eq!(
                db.all_semantic_file_hashes().unwrap(),
                HashMap::from([("untouched.py".to_string(), "untouched".to_string())])
            );
        }
    }

    #[test]
    fn failed_boundary_write_rolls_back_interpretation_and_semantic_invalidation() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let info = file(
            root.path(),
            "a.py",
            Language::Python,
            b"def actual():\n    open('x')\n",
        );
        seed_symbol(&db, &info, "obsolete");
        let id = db.all_files_with_id_and_language().unwrap()[0].0;
        db.record_file_interpretation(id, "old-parser").unwrap();
        db.upsert_semantic_file_hash("a.py", &info.content_hash)
            .unwrap();
        db.execute_raw_for_tests(
            "CREATE TRIGGER fail_boundaries BEFORE UPDATE OF boundaries_derived_at ON files
             WHEN NEW.boundaries_derived_at > 0
             BEGIN SELECT RAISE(ABORT, 'boundary write rejected'); END;",
        )
        .unwrap();
        let error = index_files(root.path(), &db, std::slice::from_ref(&info), false).unwrap_err();
        assert!(format!("{error:#}").contains("boundary write rejected"));
        assert_eq!(
            db.all_file_interpretations().unwrap()["a.py"].as_deref(),
            Some("old-parser")
        );
        assert_eq!(
            db.all_semantic_file_hashes().unwrap()["a.py"],
            info.content_hash
        );
        assert_eq!(db.symbols_for_file("a.py").unwrap()[0].name, "obsolete");
    }

    #[test]
    fn interrupted_cpp_removal_cannot_reuse_a_rolled_back_header() {
        let root = tempfile::tempdir().unwrap();
        for directory in ["cpp", "include"] {
            std::fs::create_dir(root.path().join(directory)).unwrap();
        }
        let original_header =
            b"struct Api { int value; };\nint read_api(void) { return called(); }\n";
        let old_header = file(root.path(), "include/api.h", Language::Cpp, original_header);
        file(
            root.path(),
            "cpp/main.cpp",
            Language::Cpp,
            b"#include <api.h>\nvoid marker() {}\n",
        );
        let retained_cpp = file(
            root.path(),
            "cpp/keep.cpp",
            Language::Cpp,
            b"void marker() {}\n",
        );
        let db = Database::open_in_memory().unwrap();
        full_index(root.path(), &db, &[], false).unwrap();
        let header_language = |db: &Database| {
            db.overlay_file_infos()
                .unwrap()
                .into_iter()
                .find(|file| file.path == "include/api.h")
                .unwrap()
                .language
        };
        assert_eq!(header_language(&db), Language::Cpp);

        std::fs::remove_file(root.path().join("cpp/main.cpp")).unwrap();
        file(
            root.path(),
            "include/api.h",
            Language::Cpp,
            b"int broken( {\n",
        );
        let discovered =
            codesage_parser::discover::discover_files_with_excludes(root.path(), &[]).unwrap();
        assert_eq!(discovered.len(), 2);
        assert_eq!(discovered.last().unwrap().language, Language::Cpp);
        db.execute_raw_for_tests(
            "CREATE TRIGGER fail_header BEFORE UPDATE OF boundaries_derived_at ON files
             WHEN NEW.path = 'include/api.h' AND NEW.boundaries_derived_at > 0
             BEGIN SELECT RAISE(ABORT, 'header write rejected'); END;",
        )
        .unwrap();

        let error = index_discovered(
            root.path(),
            &db,
            &discovered,
            IndexStrategy::Incremental,
            false,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("header write rejected"));
        let hashes = db.all_file_hashes().unwrap();
        assert!(!hashes.contains_key("cpp/main.cpp"));
        assert_eq!(hashes["cpp/keep.cpp"], retained_cpp.content_hash);
        assert_eq!(hashes["include/api.h"], old_header.content_hash);
        db.execute_raw_for_tests("DROP TRIGGER fail_header;")
            .unwrap();
        std::fs::write(root.path().join("include/api.h"), original_header).unwrap();

        incremental_index(root.path(), &db, &[], false).unwrap();
        let rebuilt = Database::open_in_memory().unwrap();
        full_index(root.path(), &rebuilt, &[], false).unwrap();
        assert_eq!(header_language(&db), Language::C);
        assert_eq!(header_language(&db), header_language(&rebuilt));
        assert_eq!(
            db.symbols_for_file("include/api.h").unwrap(),
            rebuilt.symbols_for_file("include/api.h").unwrap()
        );
        let references = db
            .references_in_file_range("include/api.h", 1, u32::MAX)
            .unwrap();
        assert!(references.iter().any(|reference| {
            reference.to_name == "called" && reference.from_symbol.as_deref() == Some("read_api")
        }));
        assert_eq!(
            references,
            rebuilt
                .references_in_file_range("include/api.h", 1, u32::MAX)
                .unwrap()
        );
    }

    #[test]
    fn interrupted_cpp_include_transfer_cannot_attest_an_unchanged_header() {
        let root = tempfile::tempdir().unwrap();
        for directory in ["cpp", "include"] {
            std::fs::create_dir(root.path().join(directory)).unwrap();
        }
        file(
            root.path(),
            "include/api.h",
            Language::Cpp,
            b"struct Api { int value; };\nint read_api(void) { return called(); }\n",
        );
        file(
            root.path(),
            "cpp/first.cpp",
            Language::Cpp,
            b"#include <api.h>\nvoid first() {}\n",
        );
        let old_second = file(
            root.path(),
            "cpp/second.cpp",
            Language::Cpp,
            b"void second() {}\n",
        );
        let db = Database::open_in_memory().unwrap();
        full_index(root.path(), &db, &[], false).unwrap();
        let old_headers: Vec<_> = db
            .overlay_file_infos()
            .unwrap()
            .into_iter()
            .filter(|file| file.path.ends_with(".h"))
            .collect();
        assert_eq!(old_headers[0].language, Language::Cpp);

        let changed_first = file(
            root.path(),
            "cpp/first.cpp",
            Language::Cpp,
            b"void first() {}\n",
        );
        file(
            root.path(),
            "cpp/second.cpp",
            Language::Cpp,
            b"#include <api.h>\nvoid second() {}\n",
        );
        let discovered =
            codesage_parser::discover::discover_files_with_excludes(root.path(), &[]).unwrap();
        assert_eq!(
            discovered
                .iter()
                .filter(|file| file.path.ends_with(".h"))
                .cloned()
                .collect::<Vec<_>>(),
            old_headers
        );
        db.execute_raw_for_tests(
            "CREATE TRIGGER fail_second BEFORE UPDATE OF boundaries_derived_at ON files
             WHEN NEW.path = 'cpp/second.cpp' AND NEW.boundaries_derived_at > 0
             BEGIN SELECT RAISE(ABORT, 'second source write rejected'); END;",
        )
        .unwrap();
        let error = index_discovered(
            root.path(),
            &db,
            &discovered,
            IndexStrategy::Incremental,
            false,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("second source write rejected"));
        let hashes = db.all_file_hashes().unwrap();
        assert_eq!(hashes["cpp/first.cpp"], changed_first.content_hash);
        assert_eq!(hashes["cpp/second.cpp"], old_second.content_hash);
        db.execute_raw_for_tests("DROP TRIGGER fail_second;")
            .unwrap();
        std::fs::write(root.path().join("cpp/second.cpp"), b"void second() {}\n").unwrap();

        incremental_index(root.path(), &db, &[], false).unwrap();
        let rebuilt = Database::open_in_memory().unwrap();
        full_index(root.path(), &rebuilt, &[], false).unwrap();
        assert_eq!(
            db.overlay_file_infos().unwrap(),
            rebuilt.overlay_file_infos().unwrap()
        );
        assert_eq!(
            db.symbols_for_file("include/api.h").unwrap(),
            rebuilt.symbols_for_file("include/api.h").unwrap()
        );
        assert_eq!(
            db.references_in_file_range("include/api.h", 1, u32::MAX)
                .unwrap(),
            rebuilt
                .references_in_file_range("include/api.h", 1, u32::MAX)
                .unwrap()
        );
    }

    /// Simulate a file disappearing after discovery.
    fn unreadable(path: &str, language: Language) -> FileInfo {
        FileInfo {
            path: path.to_string(),
            language,
            content_hash: "gone".to_string(),
            is_test: false,
        }
    }

    fn seed_symbol(db: &Database, info: &FileInfo, name: &str) {
        let file_id = db.upsert_file(info).unwrap();
        db.insert_symbols(
            file_id,
            &[Symbol {
                name: name.to_string(),
                qualified_name: name.to_string(),
                kind: SymbolKind::Function,
                file_path: info.path.clone(),
                line_start: 1,
                line_end: 1,
                col_start: 0,
                col_end: 1,
                rationale: Vec::new(),
                visibility: None,
                is_test: false,
                signature: None,
                overloaded: false,
                same_line_overload: false,
            }],
        )
        .unwrap();
    }

    const UNKNOWN_MACRO_C: &[u8] = b"ZEND_BEGIN_ARG_INFO_EX(arginfo_add, 0, 0, 2)\n\
        \tZEND_ARG_INFO(0, a)\n\
        ZEND_END_ARG_INFO()\n\
        \n\
        static int broken = ;\n\
        \n\
        int add(int a, int b) {\n\
        \treturn a + b;\n\
        }\n";

    #[test]
    fn parse_one_reports_missing_file() {
        let root = tempfile::tempdir().unwrap();
        let file = FileInfo {
            path: "missing.rs".to_string(),
            language: Language::Rust,
            content_hash: "h".to_string(),
            is_test: false,
        };

        let err = parse_one(root.path(), &file, &JavaTypeContext::default()).unwrap_err();

        assert!(
            err.to_string().contains("reading missing.rs"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn dedupe_refs_collapses_rows_sharing_the_unique_key() {
        let r = |to_name: &str, kind, line, col| Reference {
            macro_mask: 0,
            from_file: "a.c".to_string(),
            from_symbol: None,
            to_name: to_name.to_string(),
            kind,
            line,
            col,
            lazy: false,
            type_checking: false,
            to: None,
            from_line: None,
            is_test: false,
        };
        let mut refs = vec![
            r("foo", ReferenceKind::Call, 3, 4),
            r("foo", ReferenceKind::Call, 3, 4),
            r("foo", ReferenceKind::Call, 3, 9),
            r("foo", ReferenceKind::Import, 3, 4),
        ];

        dedupe_refs(&mut refs);

        assert_eq!(refs.len(), 3, "{refs:?}");
        assert_eq!(refs[0].col, 4);
        assert_eq!(refs[1].col, 9);
        assert_eq!(refs[2].kind, ReferenceKind::Import);
    }

    fn parsed(root: &Path, path: &str, language: Language, source: &[u8]) -> ParsedFile {
        parse_one(
            root,
            &file(root, path, language, source),
            &JavaTypeContext::default(),
        )
        .unwrap()
    }

    #[test]
    fn write_fallback_fails_the_offending_file_and_commits_the_rest() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let clean = parsed(
            root.path(),
            "a.c",
            Language::C,
            b"int a(void) { return 1; }\n",
        );
        // Bypass extraction dedupe: two symbol rows sharing the
        // `uq_symbols_identity` key.
        let mut bad = parsed(
            root.path(),
            "b.c",
            Language::C,
            b"int b(void) { return 2; }\n",
        );
        assert_eq!(bad.symbols.len(), 1);
        let twin = bad.symbols[0].clone();
        bad.symbols.push(twin);
        let batch = vec![clean, bad];
        let mut stats = IndexStats::default();

        write_parsed_batch(&db, &batch, &mut stats).unwrap();

        assert_eq!(stats.files_indexed, 1, "{stats:?}");
        assert_eq!(stats.files_failed, 1, "{stats:?}");
        assert_eq!(stats.failed_paths, vec!["b.c".to_string()], "{stats:?}");
        assert_eq!(stats.symbols_found, 1, "{stats:?}");
        assert_eq!(db.symbols_for_file("a.c").unwrap().len(), 1);
        assert!(
            db.symbols_for_file("b.c").unwrap().is_empty(),
            "the rejected file's transaction must roll back whole"
        );
        assert!(
            !db.all_file_hashes().unwrap().contains_key("b.c"),
            "no `files` row either, so the next pass retries b.c"
        );
    }

    #[test]
    fn write_fallback_covers_duplicate_fingerprint_rows() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let clean = parsed(
            root.path(),
            "a.c",
            Language::C,
            b"int a(void) { return 1; }\n",
        );
        let mut bad = parsed(
            root.path(),
            "b.c",
            Language::C,
            b"int dup(int a,int b){int s=0;for(int i=0;i<a;i++){if(i%2){s+=i*b;}else{s-=1;}}return s;}\n",
        );
        assert_eq!(bad.fingerprints.len(), 1, "{bad:?}");
        let twin = bad.fingerprints[0].clone();
        bad.fingerprints.push(twin);
        let batch = vec![bad, clean];
        let mut stats = IndexStats::default();

        write_parsed_batch(&db, &batch, &mut stats).unwrap();

        assert_eq!(stats.files_indexed, 1, "{stats:?}");
        assert_eq!(stats.failed_paths, vec!["b.c".to_string()], "{stats:?}");
        assert_eq!(db.symbols_for_file("a.c").unwrap().len(), 1);
        assert_eq!(db.all_fingerprints().unwrap().len(), 0);
    }

    fn read_only_pair(dir: &Path) -> (Database, Database) {
        let path = dir.join("index.db");
        let writer = Database::open(&path).unwrap();
        let read_only = Database::open_read_only(&path).unwrap();
        (writer, read_only)
    }

    #[test]
    fn non_constraint_write_error_aborts_the_batch_without_failing_files() {
        let root = tempfile::tempdir().unwrap();
        let (_writer, read_only) = read_only_pair(root.path());
        let batch = vec![
            parsed(
                root.path(),
                "a.c",
                Language::C,
                b"int a(void) { return 1; }\n",
            ),
            parsed(
                root.path(),
                "b.c",
                Language::C,
                b"int b(void) { return 2; }\n",
            ),
        ];
        let mut stats = IndexStats::default();

        let err = write_parsed_batch(&read_only, &batch, &mut stats).unwrap_err();

        assert!(
            !is_unique_violation(&err),
            "the injected fault must not read as a unique violation: {err:#}"
        );
        assert_eq!(stats.files_failed, 0, "{stats:?}");
        assert!(stats.failed_paths.is_empty(), "{stats:?}");
        assert_eq!(stats.files_indexed, 0, "{stats:?}");
    }

    /// The renamed table breaks writes but permits purges. A read-only database
    /// would also block purges, masking accidental deletion after write failure.
    #[test]
    fn full_pass_aborts_on_database_fault_and_keeps_existing_rows() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let stale = file(
            root.path(),
            "b.c",
            Language::C,
            b"int b(void) { return 2; }\n",
        );
        seed_symbol(&db, &stale, "old_b");
        let files = vec![
            file(
                root.path(),
                "a.c",
                Language::C,
                b"int a(void) { return 1; }\n",
            ),
            stale,
        ];
        db.execute_raw_for_tests(
            "ALTER TABLE file_trust_boundaries RENAME TO file_trust_boundaries_off",
        )
        .unwrap();

        let err =
            index_discovered(root.path(), &db, &files, IndexStrategy::Full, false).unwrap_err();

        assert!(!is_unique_violation(&err), "{err:#}");
        assert_eq!(
            db.symbols_for_file("b.c").unwrap().len(),
            1,
            "a database fault must abort the pass before the purge, not delete committed rows"
        );
        assert!(
            db.all_file_hashes().unwrap().contains_key("b.c"),
            "the stored hash survives too"
        );
        assert!(db.symbols_for_file("a.c").unwrap().is_empty());
    }

    /// Batch 2 is parsed while batch 1 is written. When that write fails, a
    /// panic in the read-ahead parse must not replace the database error.
    #[test]
    fn write_error_wins_over_a_panicking_read_ahead_parse() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let files: Vec<_> = (0..STRUCTURAL_INDEX_BATCH_SIZE + 1)
            .map(|i| {
                let source = format!("int f{i}(void) {{ return {i}; }}\n");
                file(
                    root.path(),
                    &format!("m{i:03}.c"),
                    Language::C,
                    source.as_bytes(),
                )
            })
            .collect();
        let refs: Vec<_> = files.iter().collect();
        db.execute_raw_for_tests(
            "ALTER TABLE file_trust_boundaries RENAME TO file_trust_boundaries_off",
        )
        .unwrap();
        let mut stats = IndexStats::default();
        let read_ahead_ran = std::sync::atomic::AtomicBool::new(false);

        let err = write_batches_while_parsing(&db, &refs, &mut stats, false, |batch| {
            if batch.len() != STRUCTURAL_INDEX_BATCH_SIZE {
                read_ahead_ran.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            assert!(
                batch.len() == STRUCTURAL_INDEX_BATCH_SIZE,
                "read-ahead parse panicked"
            );
            parse_batch(root.path(), batch, &JavaTypeContext::default())
        })
        .unwrap_err();

        assert!(
            format!("{err:#}").contains("database error, aborting the pass"),
            "{err:#}"
        );
        assert_eq!(stats.files_indexed, 0, "{stats:?}");
        assert!(read_ahead_ran.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn same_named_definitions_on_one_line_index_as_one_fingerprint() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let files = vec![
            file(
                root.path(),
                "bundle.js",
                Language::JavaScript,
                b"function n(a,b){var s=0;for(var i=0;i<a;i++){if(i%2){s+=i*b}else{s-=1}}return s} function n(a,b){var s=0;for(var i=0;i<a;i++){if(i%2){s+=i*b}else{s-=1}}return s}\n",
            ),
            file(
                root.path(),
                "gen.c",
                Language::C,
                b"int dup(int a,int b){int s=0;for(int i=0;i<a;i++){if(i%2){s+=i*b;}else{s-=1;}}return s;} int dup(int a,int b){int s=0;for(int i=0;i<a;i++){if(i%2){s+=i*b;}else{s-=1;}}return s;}\n",
            ),
        ];

        let stats = index_discovered(root.path(), &db, &files, IndexStrategy::Full, false).unwrap();

        assert_eq!(stats.files_failed, 0, "{stats:?}");
        assert_eq!(stats.files_indexed, 2, "{stats:?}");
        let fps = db.all_fingerprints().unwrap();
        assert_eq!(fps.len(), 2, "one row per file: {fps:?}");
    }

    #[test]
    fn degraded_parse_is_indexed_and_counted_not_failed() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let files = vec![file(root.path(), "ext.c", Language::C, UNKNOWN_MACRO_C)];

        let stats = index_discovered(root.path(), &db, &files, IndexStrategy::Full, false).unwrap();

        assert_eq!(stats.files_failed, 0, "{stats:?}");
        assert!(stats.failed_paths.is_empty(), "{stats:?}");
        assert_eq!(stats.files_indexed, 1, "{stats:?}");
        assert_eq!(stats.files_degraded, 1, "{stats:?}");
        let names: Vec<String> = db
            .symbols_for_file("ext.c")
            .unwrap()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(names, vec!["add".to_string()]);
    }

    #[test]
    fn clean_parse_is_not_counted_as_degraded() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let files = vec![file(
            root.path(),
            "a.c",
            Language::C,
            b"int add(int a, int b) { return a + b; }\n",
        )];

        let stats = index_discovered(root.path(), &db, &files, IndexStrategy::Full, false).unwrap();

        assert_eq!(stats.files_degraded, 0, "{stats:?}");
        assert_eq!(stats.files_indexed, 1, "{stats:?}");
    }

    #[test]
    fn failed_file_is_named_and_the_rest_of_the_batch_is_written() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let files = vec![
            file(
                root.path(),
                "a.c",
                Language::C,
                b"int a(void) { return 1; }\n",
            ),
            unreadable("b.c", Language::C),
            file(
                root.path(),
                "c.c",
                Language::C,
                b"int c(void) { return 3; }\n",
            ),
        ];

        let stats = index_discovered(root.path(), &db, &files, IndexStrategy::Full, false).unwrap();

        assert_eq!(stats.files_failed, 1, "{stats:?}");
        assert_eq!(stats.failed_paths, vec!["b.c".to_string()], "{stats:?}");
        assert_eq!(stats.files_indexed, 2, "{stats:?}");
        assert_eq!(db.symbols_for_file("a.c").unwrap().len(), 1);
        assert_eq!(db.symbols_for_file("c.c").unwrap().len(), 1);
    }

    #[test]
    fn full_pass_purges_structural_rows_of_a_file_it_cannot_read() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let stale = unreadable("b.c", Language::C);
        seed_symbol(&db, &stale, "old_b");
        let files = vec![
            file(
                root.path(),
                "a.c",
                Language::C,
                b"int a(void) { return 1; }\n",
            ),
            stale,
        ];

        let stats = index_discovered(root.path(), &db, &files, IndexStrategy::Full, false).unwrap();

        assert_eq!(stats.failed_paths, vec!["b.c".to_string()], "{stats:?}");
        assert!(
            db.symbols_for_file("b.c").unwrap().is_empty(),
            "rows this pass could not rewrite must not survive a full pass"
        );
        assert!(
            !db.all_file_hashes().unwrap().contains_key("b.c"),
            "the stored hash must go too, so the next incremental pass retries b.c"
        );
        assert_eq!(db.symbols_for_file("a.c").unwrap().len(), 1);
    }

    #[test]
    fn incremental_pass_keeps_structural_rows_of_a_file_it_cannot_read() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let stale = unreadable("b.c", Language::C);
        seed_symbol(&db, &stale, "old_b");
        // A different hash than the seeded row, so the pass selects b.c.
        let files = vec![FileInfo {
            content_hash: "changed".to_string(),
            ..stale
        }];

        let stats =
            index_discovered(root.path(), &db, &files, IndexStrategy::Incremental, false).unwrap();

        assert_eq!(stats.failed_paths, vec!["b.c".to_string()], "{stats:?}");
        assert_eq!(
            db.symbols_for_file("b.c").unwrap().len(),
            1,
            "an incremental pass never saw the whole table and keeps the old rows"
        );
    }

    #[test]
    fn index_files_skips_unsupported_handle_paths_without_inserting_or_failing() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        std::fs::create_dir_all(root.path().join("src")).unwrap();
        std::fs::write(root.path().join("src/good.rs"), "pub fn good() {}\n").unwrap();
        #[cfg(unix)]
        {
            std::fs::write(root.path().join("src/a\\b.rs"), "pub fn bad_bs() {}\n").unwrap();
            std::fs::write(root.path().join("src/a\nb.rs"), "pub fn bad_nl() {}\n").unwrap();
        }
        let files = vec![
            FileInfo {
                path: "./src/good.rs".to_string(),
                language: Language::Rust,
                content_hash: "h1".to_string(),
                is_test: false,
            },
            FileInfo {
                path: "src/a\\b.rs".to_string(),
                language: Language::Rust,
                content_hash: "h2".to_string(),
                is_test: false,
            },
            FileInfo {
                path: "src/a\nb.rs".to_string(),
                language: Language::Rust,
                content_hash: "h3".to_string(),
                is_test: false,
            },
            FileInfo {
                path: "../escape.rs".to_string(),
                language: Language::Rust,
                content_hash: "h4".to_string(),
                is_test: false,
            },
        ];

        let stats = index_files(root.path(), &db, &files, false).unwrap();
        assert_eq!(stats.files_indexed, 1);
        assert_eq!(stats.files_failed, 0);
        assert!(stats.failed_paths.is_empty());
        assert_eq!(
            db.all_file_paths().unwrap(),
            vec!["src/good.rs".to_string()],
            "./src/good.rs must normalize and index as src/good.rs while invalid paths are skipped"
        );
    }
}
