//! `index` / `map` / `cleanup` / `status`: the indexing pipeline and its
//! read-side status reporting.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use codesage_embed::config::EmbeddingConfig;
use codesage_embed::model::Embedder;
use codesage_graph::{
    ArtifactLookup, CachedEmbedder, LazyEmbedder, SemanticFingerprint, SemanticTableState,
    TextEmbedder, full_index, incremental_index, resolve_semantic_fingerprint, semantic_full_index,
    semantic_incremental_index, semantic_table_state,
};
use codesage_parser::discover::build_exclude_set;
use codesage_storage::{Database, EmbeddingCache};

use crate::util::format_bytes;
use crate::{
    DB_FILE, PROJECT_DIR, acquire_index_lock, db_path, find_project_root, get_exclude_patterns,
    load_project_config, open_context_db_for_existing_model, open_db, open_db_for_model,
    open_db_for_model_rebuild,
};

/// Persisted fingerprints must remain stable across processes and binary rebuilds.
fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

const FNV1A_SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// Order-independent fingerprint of the structural file set (path + content
/// hash per file), FNV-1a over the sorted pairs.
fn structural_state_fingerprint(hashes: &std::collections::HashMap<String, String>) -> u64 {
    let mut entries: Vec<(&String, &String)> = hashes.iter().collect();
    entries.sort();
    let mut h = FNV1A_SEED;
    for (path, content_hash) in entries {
        h = fnv1a(h, path.as_bytes());
        h = fnv1a(h, &[0]);
        h = fnv1a(h, content_hash.as_bytes());
        h = fnv1a(h, &[0]);
    }
    h
}

/// Most mapper manifests are not structurally indexed; hash them separately.
const MAPPER_MANIFEST_BASENAMES: &[&str] = &[
    "CMakeLists.txt",
    "Cargo.toml",
    "Makefile.am",
    "composer.json",
    "config.m4",
    "config.w32",
    "configure.ac",
    "go.mod",
    "package.json",
    "pom.xml",
    "pyproject.toml",
    "setup.py",
];

/// Fold manifest path, mtime, and size into the structural fingerprint.
/// Stat-only checks keep no-op passes cheap but miss same-size rewrites with unchanged mtime.
fn manifest_state_fingerprint(seed: u64, root: &Path, exclude_patterns: &[String]) -> u64 {
    let excludes = if exclude_patterns.is_empty() {
        None
    } else {
        build_exclude_set(exclude_patterns).ok()
    };

    let mut entries: Vec<(String, i64, u32, u64)> = Vec::new();
    let mut builder = ignore::WalkBuilder::new(root);
    builder.hidden(true).git_ignore(true);
    if let Some(excludes) = excludes {
        let root_for_filter = root.to_path_buf();
        builder.filter_entry(move |entry| {
            let Ok(rel) = entry.path().strip_prefix(&root_for_filter) else {
                return true;
            };
            if rel.as_os_str().is_empty() {
                return true;
            }
            let rel_path = rel.to_string_lossy();
            if excludes.is_match(rel_path.as_ref()) {
                return false;
            }
            // Probe a child path because `**/node_modules/**` does not match the directory itself.
            if entry.file_type().is_some_and(|ft| ft.is_dir())
                && (excludes.is_match(format!("{rel_path}/"))
                    || excludes.is_match(format!("{rel_path}/_")))
            {
                return false;
            }
            true
        });
    }
    for entry in builder.build().flatten() {
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let name = entry.file_name().to_string_lossy();
        if !MAPPER_MANIFEST_BASENAMES.contains(&name.as_ref()) {
            continue;
        }
        let Ok(rel) = entry.path().strip_prefix(root) else {
            continue;
        };
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let (mtime_secs, mtime_nanos) = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| (d.as_secs() as i64, d.subsec_nanos()))
            .unwrap_or((0, 0));
        entries.push((
            rel.to_string_lossy().into_owned(),
            mtime_secs,
            mtime_nanos,
            meta.len(),
        ));
    }
    entries.sort();

    let mut h = seed;
    for (path, secs, nanos, size) in entries {
        h = fnv1a(h, path.as_bytes());
        h = fnv1a(h, &secs.to_le_bytes());
        h = fnv1a(h, &nanos.to_le_bytes());
        h = fnv1a(h, &size.to_le_bytes());
        h = fnv1a(h, &[0]);
    }
    h
}

/// Combine structural and manifest state; unavailable hashes force mapping.
fn feature_map_fingerprint(db: &Database, root: &Path, exclude_patterns: &[String]) -> Option<u64> {
    let hashes = match db.all_file_hashes() {
        Ok(hashes) => hashes,
        Err(e) => {
            tracing::debug!(error = %e, "file-hash fingerprint unavailable; mapping features");
            return None;
        }
    };
    Some(with_mapper_version(
        manifest_state_fingerprint(
            structural_state_fingerprint(&hashes),
            root,
            exclude_patterns,
        ),
        codesage_features::MAPPER_OUTPUT_VERSION,
    ))
}

fn with_mapper_version(fingerprint: u64, version: u32) -> u64 {
    fnv1a(fingerprint, &version.to_le_bytes())
}

fn feature_map_state_path(root: &Path) -> PathBuf {
    root.join(PROJECT_DIR).join("feature-map.state")
}

fn read_feature_map_state(root: &Path) -> Option<u64> {
    crate::fsguard::read_state_to_string(&feature_map_state_path(root))
        .ok()?
        .trim()
        .parse()
        .ok()
}

fn write_feature_map_state(root: &Path, fingerprint: u64) {
    // Repository-supplied symlinks must not redirect marker writes.
    let write = |path: &Path| -> std::io::Result<()> {
        use std::io::Write as _;
        let mut f = crate::fsguard::create_no_follow(path)?;
        writeln!(f, "{fingerprint}")
    };
    if let Err(e) = write(&feature_map_state_path(root)) {
        tracing::warn!(error = %e, "failed to record feature-map state");
    }
}

/// Reference rows written since the last compaction, as a share of the rows
/// the index held then, at which it is compacted again. Measured on a 900 MB
/// index replaying its real hook history: at 0.37 a cold structural query
/// read scattered pages for about twice as long as on a compacted copy, and
/// the cost kept growing.
const COMPACTION_REWRITE_THRESHOLD: f64 = 0.35;

fn compaction_state_path(root: &Path) -> PathBuf {
    root.join(PROJECT_DIR).join("compaction.state")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompactionState {
    /// No compaction has been recorded for this index.
    Absent,
    /// Reference rows written since the last compaction, and the rows held
    /// when it ran.
    Record { rewritten: u64, rows: u64 },
    /// Something other than a readable state file sits at the path.
    Unusable,
}

fn read_compaction_state(root: &Path) -> CompactionState {
    let path = compaction_state_path(root);
    match std::fs::symlink_metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return CompactionState::Absent,
        Err(_) => return CompactionState::Unusable,
        Ok(_) => {}
    }
    let Ok(state) = crate::fsguard::read_state_to_string(&path) else {
        return CompactionState::Unusable;
    };
    let mut fields = state.split_whitespace().map(str::parse::<u64>);
    match (fields.next(), fields.next()) {
        (Some(Ok(rewritten)), Some(Ok(rows))) if rows > 0 => {
            CompactionState::Record { rewritten, rows }
        }
        // A truncated or foreign record carries no count worth keeping.
        _ => CompactionState::Absent,
    }
}

fn write_compaction_state(root: &Path, rewritten: u64, rows: u64) -> std::io::Result<()> {
    use std::io::Write as _;
    // Repository-supplied symlinks must not redirect marker writes.
    let mut f = crate::fsguard::create_no_follow(&compaction_state_path(root))?;
    writeln!(f, "{rewritten} {rows}")
}

/// Why the index should be compacted now, or `None` when it should not.
/// `record` is `(rows written since the last compaction, rows held then)`.
fn compaction_due(record: Option<(u64, u64)>) -> Option<String> {
    let Some((rewritten, rows)) = record else {
        return Some("no compaction recorded for this index".to_string());
    };
    let share = rewritten as f64 / rows.max(1) as f64;
    (share >= COMPACTION_REWRITE_THRESHOLD).then(|| {
        format!(
            "reference rows written since the last compaction reached {:.0}% of the index",
            share * 100.0
        )
    })
}

/// Compact the index after a complete pass once rewrites have scattered it.
/// `references_written` is the pass's own count; rowids cannot stand in for
/// it, because SQLite reuses the highest ones when their rows are deleted.
/// The index is already written, so a failure here is reported, not returned.
fn compact_if_due(root: &Path, db: &Database, references_written: usize) {
    if std::env::var_os("CODESAGE_INDEX_COMPACT").is_some_and(|value| value == "0") {
        return;
    }
    let previous = read_compaction_state(root);
    let record = match previous {
        CompactionState::Unusable => {
            tracing::warn!(
                path = %compaction_state_path(root).display(),
                "compaction state is not a readable file; index compaction is off until it is removed"
            );
            return;
        }
        CompactionState::Absent => None,
        CompactionState::Record { rewritten, rows } => Some((
            rewritten.saturating_add(u64::try_from(references_written).unwrap_or(u64::MAX)),
            rows,
        )),
    };
    // Put the pass's count back, so a compaction that did not happen is
    // retried by the next pass instead of waiting out a fresh threshold.
    let keep_count = || {
        let kept = match record {
            Some((rewritten, rows)) => write_compaction_state(root, rewritten, rows),
            None => match crate::fsguard::remove_state_file(&compaction_state_path(root)) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            },
        };
        if let Err(e) = kept {
            tracing::warn!(error = %e, "failed to record compaction state");
        }
    };
    let outcome = (|| -> Result<Option<String>> {
        // An index without references has nothing to scatter.
        if db.max_reference_id()? == 0 {
            return Ok(None);
        }
        let Some(reason) = compaction_due(record) else {
            if references_written > 0 {
                keep_count();
            }
            return Ok(None);
        };
        let rows = u64::try_from(db.reference_count()?).unwrap_or(u64::MAX);
        // Recorded first: if the record cannot be written, every later pass
        // would find none and compact again.
        if let Err(e) = write_compaction_state(root, 0, rows) {
            tracing::warn!(error = %e, "compaction state is not writable; index not compacted");
            return Ok(None);
        }
        let started = std::time::Instant::now();
        match db.compact() {
            Ok(codesage_storage::db::Compaction::Done {
                bytes_before,
                bytes_after,
            }) => Ok(Some(format!(
                "Compacted:  {} -> {} in {:.1}s ({reason})",
                format_bytes(bytes_before),
                format_bytes(bytes_after),
                started.elapsed().as_secs_f64()
            ))),
            Ok(codesage_storage::db::Compaction::NoSpace {
                required,
                available,
            }) => {
                keep_count();
                Ok(Some(format!(
                    "Compaction: skipped, needs {} free and {} is available ({reason})",
                    format_bytes(required),
                    format_bytes(available)
                )))
            }
            Err(e) => {
                keep_count();
                Err(e)
            }
        }
    })();
    match outcome {
        Ok(Some(line)) => println!("{line}"),
        Ok(None) => {}
        Err(e) => {
            tracing::warn!(error = %e, "index compaction failed; the index itself is complete")
        }
    }
}

/// A partial map cannot authorize skipping unchanged inputs on the next pass.
fn record_feature_map_state(
    root: &Path,
    db: &Database,
    exclude_patterns: &[String],
    mapper_errors: &[String],
) {
    if mapper_errors.is_empty() {
        if let Some(fp) = feature_map_fingerprint(db, root, exclude_patterns) {
            write_feature_map_state(root, fp);
        }
        return;
    }
    invalidate_feature_map_state(root);
    for err in mapper_errors {
        tracing::warn!(error = %err, "feature mapper failed; skip marker not advanced");
    }
}

/// Force the next `codesage index` to map features. The watcher calls this
/// after it purges files: removing an entry file deletes its feature, and a
/// byte-identical restore leaves the file-hash fingerprint unchanged, so the
/// skip marker alone would never bring the feature back.
pub(crate) fn invalidate_feature_map_state(root: &Path) {
    if let Err(error) = std::fs::remove_file(feature_map_state_path(root))
        && error.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(%error, "failed to invalidate feature-map marker");
    }
}

/// The watcher changes structural state without mapping features, so local no-op
/// stats alone cannot justify a skip. Defer fingerprinting until cheap checks pass.
fn can_skip_feature_mapping(
    full: bool,
    files_indexed: usize,
    files_removed: usize,
    boundaries_backfilled: usize,
    last_mapped_fingerprint: Option<u64>,
    current_fingerprint: impl FnOnce() -> Option<u64>,
) -> bool {
    if full || files_indexed != 0 || files_removed != 0 || boundaries_backfilled != 0 {
        return false;
    }
    let Some(last) = last_mapped_fingerprint else {
        return false;
    };
    current_fingerprint().is_some_and(|cur| cur == last)
}

/// Reuse recorded artifact attestations; resolve/download artifacts on a cache miss.
pub(crate) fn resolved_fingerprint(
    db: &Database,
    emb_config: &EmbeddingConfig,
    dim: usize,
) -> Result<SemanticFingerprint> {
    resolve_semantic_fingerprint(db, emb_config, dim, ArtifactLookup::Resolve)?.ok_or_else(|| {
        anyhow::anyhow!(
            "model files for {:?} could not be resolved",
            emb_config.model
        )
    })
}

/// Reuse the recorded dimension; unavailable records fall back to eager loading.
fn recorded_semantic_dim(root: &Path, model: &str) -> Option<usize> {
    let db = open_context_db_for_existing_model(root, model).ok()?;
    db.recorded_semantic_dim().ok().flatten()
}

type DaemonConnector =
    dyn Fn(&Path, &EmbeddingConfig) -> Option<(Box<dyn TextEmbedder>, usize)> + Send + Sync;

/// Reuse the recorded dimension to defer ONNX/CUDA loading until files need embedding.
/// Full rebuilds and models without a recorded table load eagerly to obtain dimensions.
fn open_index_db_and_embedder_with(
    root: &Path,
    full: bool,
    emb_config: &EmbeddingConfig,
    connect_daemon: std::sync::Arc<DaemonConnector>,
    resolve_fp: fn(&Database, &EmbeddingConfig, usize) -> Result<SemanticFingerprint>,
) -> Result<(Database, Box<dyn TextEmbedder>, SemanticFingerprint)> {
    // Reject invalid explicit CLI overrides (--batch-size / CLI CODESAGE_BATCH_SIZE)
    // upfront, while deferring local TOML default validation until private embedding
    // is selected so a daemon running with its own `CODESAGE_BATCH_SIZE` override can
    // serve unflagged indexing runs.
    crate::daemon_embed::explicit_cli_batch_size(emb_config)?;

    let recorded_dim = if full {
        None
    } else {
        recorded_semantic_dim(root, &emb_config.model)
    };

    let Some(dim) = recorded_dim else {
        let (embedder, dim) = match connect_daemon(root, emb_config) {
            Some(pair) => pair,
            None => {
                emb_config.effective_batch_size()?;
                let embedder = Embedder::new(emb_config)?;
                let dim = embedder.dim();
                (Box::new(embedder) as Box<dyn TextEmbedder>, dim)
            }
        };
        let db = if full {
            open_db_for_model_rebuild(root, &emb_config.model, dim)?
        } else {
            open_db_for_model(root, &emb_config.model, dim)?
        };
        let fingerprint = resolve_fp(&db, emb_config, dim)?;
        return Ok((db, embedder, fingerprint));
    };

    let db = open_db_for_model(root, &emb_config.model, dim)?;
    let fingerprint = resolve_fp(&db, emb_config, dim)?;
    let init_config = emb_config.clone();
    let root = root.to_path_buf();
    let lazy = LazyEmbedder::new(Box::new(move |_files_to_embed| {
        let (embedder, produced) = match connect_daemon(&root, &init_config) {
            Some(pair) => pair,
            None => {
                init_config.effective_batch_size()?;
                let embedder = Embedder::new(&init_config)?;
                let dim = embedder.dim();
                (Box::new(embedder) as Box<dyn TextEmbedder>, dim)
            }
        };
        ensure!(
            produced == dim,
            "the embedder produces {produced}-dimensional vectors but the index records {dim} \
             for this model; run `codesage index --full` to rebuild the table"
        );
        Ok(embedder)
    }));
    Ok((db, Box::new(lazy), fingerprint))
}

/// Reuse this binary's daemon session; `None` falls back to private embedding.
fn daemon_embedder(
    root: &Path,
    emb_config: &EmbeddingConfig,
) -> Option<(Box<dyn TextEmbedder>, usize)> {
    #[cfg(unix)]
    {
        let daemon = crate::daemon_embed::DaemonEmbedder::connect(root, emb_config)?;
        let dim = daemon.dim();
        Some((Box::new(daemon), dim))
    }
    #[cfg(not(unix))]
    {
        let _ = (root, emb_config);
        None
    }
}

pub(crate) fn cmd_index(
    full: bool,
    no_semantic: bool,
    no_features: bool,
    verbose: bool,
    batch_size_override: Option<NonZeroUsize>,
    lock_wait: Duration,
    switch_model: Option<&str>,
) -> Result<()> {
    let root = find_project_root()?;
    cmd_index_at(
        root,
        full,
        no_semantic,
        no_features,
        verbose,
        batch_size_override,
        lock_wait,
        switch_model,
        std::sync::Arc::new(daemon_embedder),
        resolved_fingerprint,
        if no_semantic {
            None
        } else {
            user_embedding_cache()
        },
    )
}

/// Disk space for vectors shared by all projects, from
/// `CODESAGE_EMBEDDING_CACHE_MB`; 0 turns the cache off.
fn embedding_cache_mb(configured: Option<&str>) -> u64 {
    const DEFAULT_MB: u64 = 1024;
    match configured.map(|value| value.trim().parse::<u64>()) {
        None => DEFAULT_MB,
        Some(Ok(mb)) => mb.min(1 << 20),
        Some(Err(_)) => {
            tracing::warn!(
                "invalid CODESAGE_EMBEDDING_CACHE_MB (want whole megabytes); using {DEFAULT_MB}"
            );
            DEFAULT_MB
        }
    }
}

/// The user's embedding cache; `None` when it is off or cannot be opened, which
/// only means that every chunk is embedded.
pub(crate) fn user_embedding_cache() -> Option<EmbeddingCache> {
    let mb = embedding_cache_mb(std::env::var("CODESAGE_EMBEDDING_CACHE_MB").ok().as_deref());
    if mb == 0 {
        return None;
    }
    let path = codesage_storage::embedding_cache::default_path(
        std::env::var_os("XDG_CACHE_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )?;
    EmbeddingCache::open(&path, mb << 20)
        .inspect_err(|error| {
            tracing::warn!(
                error = %format!("{error:#}"),
                "embedding cache unavailable; embedding every chunk"
            );
        })
        .ok()
}

/// Put `cache` in front of `embedder` for the table `db` has open. `full` passes
/// refresh the cache without trusting it.
pub(crate) fn with_embedding_cache(
    embedder: Box<dyn TextEmbedder>,
    cache: Option<EmbeddingCache>,
    db: &Database,
    full: bool,
) -> Box<dyn TextEmbedder> {
    // Without a recorded dimension no cached vector can be checked against the table.
    match (cache, db.recorded_semantic_dim().ok().flatten()) {
        (Some(cache), Some(dim)) => Box::new(CachedEmbedder::new(embedder, cache, dim, !full)),
        _ => embedder,
    }
}

/// Make `new` the project's embedding model, unless the setting changed since
/// the run read it. Everything else in the file stays as it is.
fn write_embedding_model(root: &Path, previous: &EmbeddingConfig, new: &str) -> Result<()> {
    let path = root.join(PROJECT_DIR).join("config.toml");
    let configured = load_project_config(root)?
        .embedding
        .unwrap_or_default()
        .model;
    ensure!(
        configured == previous.model,
        "[embedding] model changed to {configured:?} during the run; not switching to {new:?}"
    );
    let text = match crate::fsguard::read_state_to_string(&path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        text => text.with_context(|| format!("reading {}", path.display()))?,
    };
    let mut document: toml_edit::DocumentMut = text
        .parse()
        .with_context(|| format!("parsing {}", path.display()))?;
    let embedding = &mut document["embedding"];
    if embedding.is_none() {
        *embedding = toml_edit::table();
        embedding["device"] = toml_edit::value(previous.device.as_str());
    }
    let mut value = toml_edit::Value::from(new);
    if let Some(old) = embedding.get("model").and_then(toml_edit::Item::as_value) {
        *value.decor_mut() = old.decor().clone();
    }
    embedding["model"] = toml_edit::Item::Value(value);
    crate::installer::atomic_write(&path, &document.to_string())
}

#[allow(clippy::too_many_arguments)]
fn cmd_index_at(
    root: PathBuf,
    full: bool,
    no_semantic: bool,
    no_features: bool,
    verbose: bool,
    batch_size_override: Option<NonZeroUsize>,
    lock_wait: Duration,
    switch_model: Option<&str>,
    connect_daemon: std::sync::Arc<DaemonConnector>,
    resolve_fp: fn(&Database, &EmbeddingConfig, usize) -> Result<SemanticFingerprint>,
    embedding_cache: Option<EmbeddingCache>,
) -> Result<()> {
    // Lock before loading models or opening the DB. Wait for the watcher because
    // it never maps features; hooks must not stamp a skipped index as successful.
    let _lock = acquire_index_lock(&root, "skipping", lock_wait)?;
    let config = load_project_config(&root)?;
    let excludes = get_exclude_patterns(&config);

    let mut emb_config = config.embedding.unwrap_or_default();
    if let Some(n) = batch_size_override {
        emb_config.set_batch_size_override(n);
    }
    let previous = emb_config.clone();
    if let Some(model) = switch_model {
        ensure!(
            emb_config.pooling.is_none(),
            "[embedding] pooling was set for {:?}; remove it before switching the model",
            emb_config.model
        );
        emb_config.model = model.to_string();
    }

    if verbose {
        let batch_size = emb_config
            .effective_batch_size()
            .ok()
            .map(NonZeroUsize::get);
        tracing::info!(
            project = root.display().to_string(),
            full,
            no_semantic,
            model = %emb_config.model,
            device = %emb_config.device,
            batch_size,
            "starting index"
        );
    }

    let (db, embedder) = if no_semantic {
        (open_db(&root)?, None)
    } else {
        let (db, embedder, fingerprint) =
            open_index_db_and_embedder_with(&root, full, &emb_config, connect_daemon, resolve_fp)?;
        let embedder = with_embedding_cache(embedder, embedding_cache, &db, full);
        (db, Some((embedder, fingerprint)))
    };

    run_index_passes(
        root.clone(),
        db,
        excludes,
        full,
        (!no_features).then_some(codesage_features::map_features_detailed),
        verbose,
        embedder,
    )?;
    if let Some(model) = switch_model {
        write_embedding_model(&root, &previous, model)?;
        println!("Switched:   [embedding] model = {model:?}");
    }
    Ok(())
}

type FeatureMapper =
    fn(&Path, &Database, &[String]) -> Result<codesage_features::FeatureMapOutcome>;

#[cfg(test)]
#[path = "index_completion_tests.rs"]
mod completion_tests;

fn run_index_passes(
    root: PathBuf,
    db: Database,
    excludes: Vec<String>,
    full: bool,
    map_features: Option<FeatureMapper>,
    verbose: bool,
    embedder: Option<(Box<dyn TextEmbedder>, SemanticFingerprint)>,
) -> Result<()> {
    run_index_passes_with(
        root,
        db,
        excludes,
        full,
        map_features,
        verbose,
        embedder,
        codesage_graph::drift::git_head_sha_for_attestation,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_index_passes_with(
    root: PathBuf,
    db: Database,
    excludes: Vec<String>,
    full: bool,
    map_features: Option<FeatureMapper>,
    verbose: bool,
    mut embedder: Option<(Box<dyn TextEmbedder>, SemanticFingerprint)>,
    mut read_head: impl FnMut(&Path) -> Result<Option<String>>,
) -> Result<()> {
    let mut start_head = read_head(&root);
    let mut stats = if full {
        full_index(&root, &db, &excludes, verbose)?
    } else {
        incremental_index(&root, &db, &excludes, verbose)?
    };
    let mut after_structural_head = read_head(&root);
    // An ordinary commit during structural indexing should not fail the pass or
    // leave mixed rows unattested; run one incremental catch-up pass before
    // attesting the structural index.
    if matches!((&start_head, &after_structural_head), (Ok(start), Ok(end)) if start != end) {
        start_head = after_structural_head;
        let retry = incremental_index(&root, &db, &excludes, verbose)?;
        stats.files_indexed += retry.files_indexed;
        stats.files_skipped = retry.files_skipped;
        stats.files_failed = retry.files_failed;
        stats.failed_paths = retry.failed_paths;
        stats.files_degraded += retry.files_degraded;
        for (lang, count) in retry.files_degraded_by_language {
            *stats.files_degraded_by_language.entry(lang).or_insert(0) += count;
        }
        stats.files_removed += retry.files_removed;
        stats.symbols_found += retry.symbols_found;
        stats.references_found += retry.references_found;
        after_structural_head = read_head(&root);
    }

    let mut incomplete = Vec::new();
    if stats.files_failed > 0 {
        incomplete.push(format!("structural: {} failed files", stats.files_failed));
    }

    // Attest the structural pass against the HEAD that stayed stable across it.
    // Partial structural writes are durable but do not attest the whole tree;
    // later commits during mapping or semantic indexing do not invalidate a
    // completed structural pass and are surfaced as normal drift instead.
    match (start_head, after_structural_head) {
        (Ok(start), Ok(end)) if start != end => {
            // A checkout can return to the previously stamped commit while
            // structural writes came from a different tree.
            db.clear_structural_index_state()?;
            incomplete.push("Git HEAD changed during structural indexing".into());
        }
        (Err(e), _) | (_, Err(e)) => {
            tracing::warn!(error = %e, "Git HEAD indeterminate; structural state not attested");
        }
        (_, Ok(Some(sha))) if stats.files_failed == 0 => {
            if let Err(e) = db.set_structural_index_state(&sha) {
                tracing::warn!(error = %e, "failed to stamp structural_index_state");
            }
        }
        _ => {}
    }

    if verbose {
        tracing::info!(
            files_indexed = stats.files_indexed,
            files_skipped = stats.files_skipped,
            files_failed = stats.files_failed,
            failed_paths = %codesage_graph::summarize_paths(&stats.failed_paths, 10),
            files_degraded = stats.files_degraded,
            files_degraded_by_language = ?stats.files_degraded_by_language,
            files_removed = stats.files_removed,
            symbols = stats.symbols_found,
            refs = stats.references_found,
            "structural index complete"
        );
    } else {
        let mut line = format!(
            "Structural: {} files ({} skipped, {} failed, {} removed), {} symbols, {} references",
            stats.files_indexed,
            stats.files_skipped,
            stats.files_failed,
            stats.files_removed,
            stats.symbols_found,
            stats.references_found
        );
        if stats.files_degraded > 0 {
            line.push_str(&format!(
                ", {} parsed with syntax errors",
                stats.files_degraded
            ));
            if !stats.files_degraded_by_language.is_empty() {
                line.push_str(&format!(
                    " ({})",
                    stats
                        .files_degraded_by_language
                        .iter()
                        .map(|(language, count)| format!("{language}: {count}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
        println!("{line}");
        if !stats.failed_paths.is_empty() {
            println!(
                "  failed (retried next pass): {}",
                codesage_graph::summarize_paths(&stats.failed_paths, 10)
            );
        }
    }

    // Unchanged files may lack boundaries from older indexes; backfill only those.
    let mut boundaries_backfilled = 0usize;
    match db.files_pending_boundary_derivation() {
        Ok(pending) if !pending.is_empty() => {
            let n_pending = pending.len();
            if verbose {
                tracing::info!(pending = n_pending, "backfilling trust boundaries");
            }
            match codesage_features::trust_boundary::derive_for_files_with_source(
                &root, &db, &pending,
            ) {
                Ok(n) => {
                    boundaries_backfilled = n;
                    if verbose {
                        tracing::info!(
                            backfilled = n,
                            total = n_pending,
                            "trust boundaries complete"
                        );
                    } else {
                        println!("Trust boundaries: backfilled {n}/{n_pending} pending files");
                    }
                }
                Err(e) => {
                    return Err(e.context("trust-boundary backfill failed during codesage index"));
                }
            }
        }
        Ok(_) => {}
        Err(e) => {
            return Err(e.context("trust-boundary pending-list query failed during codesage index"));
        }
    }

    // Mapping needs structural references and boundaries before semantic indexing.
    if let Some(map_features) = map_features {
        let skip = can_skip_feature_mapping(
            full,
            stats.files_indexed,
            stats.files_removed,
            boundaries_backfilled,
            read_feature_map_state(&root),
            || feature_map_fingerprint(&db, &root, &excludes),
        );
        if skip {
            if verbose {
                tracing::info!("feature mapping skipped (no structural changes since last map)");
            } else {
                println!("Features:   unchanged (no structural changes since last map)");
            }
        } else {
            if verbose {
                tracing::info!("mapping features");
            }
            match map_features(&root, &db, &excludes) {
                Ok(outcome) => {
                    record_feature_map_state(&root, &db, &excludes, &outcome.mapper_errors);
                    if !outcome.mapper_errors.is_empty() {
                        incomplete.push(format!(
                            "feature mapping: {} failed mappers",
                            outcome.mapper_errors.len()
                        ));
                    }
                    let map_stats = outcome.stats;
                    if verbose {
                        tracing::info!(
                            created = map_stats.created,
                            updated = map_stats.updated,
                            removed = map_stats.removed,
                            total = map_stats.total_features,
                            "feature mapping complete"
                        );
                    } else {
                        println!(
                            "Features:   created={} updated={} removed={} total={}",
                            map_stats.created,
                            map_stats.updated,
                            map_stats.removed,
                            map_stats.total_features
                        );
                    }
                }
                Err(e) => return Err(e.context("feature mapping failed during `codesage index`")),
            }
        }
    } else if verbose {
        tracing::info!("feature mapping skipped (--no-features)");
    } else {
        println!("Features:   skipped (--no-features)");
    }

    if let Some((embedder, fingerprint)) = embedder.as_mut() {
        let sem_stats = if full {
            semantic_full_index(
                &root,
                &db,
                embedder.as_mut(),
                &excludes,
                fingerprint,
                verbose,
            )?
        } else {
            semantic_incremental_index(
                &root,
                &db,
                embedder.as_mut(),
                &excludes,
                fingerprint,
                verbose,
            )?
        };
        if sem_stats.files_failed > 0 {
            incomplete.push(format!("semantic: {} failed files", sem_stats.files_failed));
        }
        if verbose {
            tracing::info!(
                files_processed = sem_stats.files_processed,
                files_skipped = sem_stats.files_skipped,
                files_failed = sem_stats.files_failed,
                failed_paths = %codesage_graph::summarize_paths(&sem_stats.failed_paths, 10),
                files_removed = sem_stats.files_removed,
                chunks = sem_stats.chunks_created,
                "semantic index complete"
            );
        } else {
            println!(
                "Semantic: {} files ({} skipped, {} failed, {} removed), {} chunks",
                sem_stats.files_processed,
                sem_stats.files_skipped,
                sem_stats.files_failed,
                sem_stats.files_removed,
                sem_stats.chunks_created
            );
            if !sem_stats.failed_paths.is_empty() {
                println!(
                    "  failed to read (retried next pass): {}",
                    codesage_graph::summarize_paths(&sem_stats.failed_paths, 10)
                );
            }
        }
    }

    ensure!(
        incomplete.is_empty(),
        "index incomplete ({}); successful work retained; retry codesage index",
        incomplete.join("; ")
    );

    compact_if_due(&root, &db, stats.references_found);
    Ok(())
}

pub(crate) fn cmd_map(json: bool) -> Result<()> {
    let root = find_project_root()?;
    // Mapping spans transactions and garbage collection; serialize it with other writers.
    let _lock = acquire_index_lock(&root, "skipping map", Duration::ZERO)?;
    let db = open_db(&root)?;
    let config = load_project_config(&root)?;
    let excludes = get_exclude_patterns(&config);
    let outcome = codesage_features::map_features_detailed(&root, &db, &excludes)?;
    record_feature_map_state(&root, &db, &excludes, &outcome.mapper_errors);
    for err in &outcome.mapper_errors {
        eprintln!("warning: feature mapper failed: {err}");
    }
    for limit in &outcome.reached_limits {
        eprintln!("warning: feature map incomplete: {limit}");
    }
    let stats = outcome.stats;
    if json {
        println!("{}", serde_json::to_string_pretty(&stats)?);
    } else {
        println!(
            "Features mapped: created={} updated={} removed={} total={}",
            stats.created, stats.updated, stats.removed, stats.total_features
        );
    }
    Ok(())
}

#[derive(serde::Serialize)]
struct StatusReport {
    project_root: String,
    database: String,
    files: usize,
    symbols: usize,
    references: usize,
    chunks: usize,
    drift: codesage_graph::drift::DriftReport,
    drift_summary: String,
    semantic: SemanticStatus,
    interpretation: InterpretationStatus,
}

#[derive(serde::Serialize)]
struct InterpretationStatus {
    current: &'static str,
    stored: std::collections::BTreeMap<String, usize>,
    unrecorded_files: usize,
    stale_files: usize,
}

fn interpretation_status(db: &Database) -> Result<InterpretationStatus> {
    let mut status = InterpretationStatus {
        current: codesage_graph::STRUCTURAL_INTERPRETATION,
        stored: std::collections::BTreeMap::new(),
        unrecorded_files: 0,
        stale_files: 0,
    };
    for (version, count) in db.file_interpretation_counts()? {
        if version.as_deref() != Some(status.current) {
            status.stale_files += count;
        }
        if let Some(version) = version {
            status.stored.insert(version, count);
        } else {
            status.unrecorded_files += count;
        }
    }
    Ok(status)
}

#[derive(serde::Serialize)]
struct SemanticStatus {
    model: String,
    /// One of `fresh`, `stale`, `missing` (no chunk table for the configured
    /// model), or `unavailable` (freshness query returned nothing, or the
    /// current fingerprint could not be derived). `fresh` requires every
    /// file's hash to match AND the table's fingerprint to be current.
    state: &'static str,
    /// How the table's recorded fingerprint relates to the configured setup:
    /// `current`, `unrecorded`, `mismatch`, `unknown` (the model files are
    /// not in the local cache; `status` never downloads them), `unresolved`
    /// (the model files could not be digested), or `absent` (no table).
    fingerprint: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    indexed_files: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stale_files: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    missing_files: Option<usize>,
}

// Matching file hashes do not attest which model produced the vectors.
fn semantic_state_label(files_fresh: bool, table: &SemanticTableState) -> &'static str {
    if files_fresh && table.is_current() {
        "fresh"
    } else {
        "stale"
    }
}

fn fingerprint_label(table: &SemanticTableState) -> &'static str {
    match table {
        SemanticTableState::Current => "current",
        SemanticTableState::Unrecorded => "unrecorded",
        SemanticTableState::Mismatch { .. } => "mismatch",
    }
}

fn semantic_status(root: &Path) -> Result<SemanticStatus> {
    let config = load_project_config(root)?;
    let emb_config = config.embedding.unwrap_or_default();
    let model = emb_config.model.clone();
    let db = open_context_db_for_existing_model(root, &model)?;
    if db.chunk_table_name().is_empty() {
        return Ok(SemanticStatus {
            model,
            state: "missing",
            fingerprint: "absent",
            indexed_files: None,
            stale_files: None,
            missing_files: None,
        });
    }
    let unavailable = |model: String, fingerprint: &'static str| SemanticStatus {
        model,
        state: "unavailable",
        fingerprint,
        indexed_files: None,
        stale_files: None,
        missing_files: None,
    };
    let Some(freshness) = db.semantic_freshness()? else {
        return Ok(unavailable(model, "unresolved"));
    };
    // Status never downloads model files; absent artifacts leave freshness unknown.
    let Some(dim) = db.recorded_semantic_dim()? else {
        return Ok(unavailable(model, "unresolved"));
    };
    let current =
        match resolve_semantic_fingerprint(&db, &emb_config, dim, ArtifactLookup::CachedOnly) {
            Ok(Some(fingerprint)) => fingerprint,
            Ok(None) => return Ok(unavailable(model, "unknown")),
            Err(e) => {
                eprintln!("warning: semantic fingerprint could not be derived: {e:#}");
                return Ok(unavailable(model, "unresolved"));
            }
        };
    let table = semantic_table_state(&db, &current)?;
    Ok(SemanticStatus {
        model,
        state: semantic_state_label(freshness.is_fresh(), &table),
        fingerprint: fingerprint_label(&table),
        indexed_files: Some(freshness.indexed_files),
        stale_files: Some(freshness.stale_files),
        missing_files: Some(freshness.missing_files),
    })
}

fn print_semantic_status(s: &SemanticStatus) {
    match s.state {
        "missing" => println!(
            "Semantic:   missing for model {} (run `codesage index`)",
            s.model
        ),
        "unavailable" => println!(
            "Semantic:   unavailable for model {} (fingerprint {})",
            s.model, s.fingerprint
        ),
        "fresh" => println!(
            "Semantic:   fresh for model {} ({} files)",
            s.model,
            s.indexed_files.unwrap_or(0)
        ),
        _ if s.fingerprint != "current" => println!(
            "Semantic:   stale for model {} (fingerprint {}; run `codesage index --full`)",
            s.model, s.fingerprint
        ),
        _ => println!(
            "Semantic:   stale for model {} ({} stale, {} missing; run `codesage index`)",
            s.model,
            s.stale_files.unwrap_or(0),
            s.missing_files.unwrap_or(0)
        ),
    }
}

pub(crate) fn cmd_status(json: bool) -> Result<()> {
    let root = find_project_root()?;
    let db = open_db(&root)?;

    let drift = codesage_graph::drift::check_drift(&root, &db);
    let report = StatusReport {
        project_root: root.display().to_string(),
        database: db_path(&root).display().to_string(),
        files: db.file_count()?,
        symbols: db.symbol_count()?,
        references: db.reference_count()?,
        chunks: db.total_chunk_count()?,
        drift_summary: drift.summary(),
        drift,
        semantic: semantic_status(&root)?,
        interpretation: interpretation_status(&db)?,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("Project root: {}", report.project_root);
    println!("Database: {}", report.database);
    println!("Files:      {}", report.files);
    println!("Symbols:    {}", report.symbols);
    println!("References: {}", report.references);
    println!("Chunks:     {}", report.chunks);
    println!("Drift:      {}", report.drift_summary);
    println!("Interpretation: current {}", report.interpretation.current);
    for (version, count) in &report.interpretation.stored {
        println!("  Stored: {version} ({count} files)");
    }
    if report.interpretation.stale_files != 0 {
        println!(
            "  {} stale files ({} unrecorded); run `codesage index`",
            report.interpretation.stale_files, report.interpretation.unrecorded_files
        );
    }
    print_semantic_status(&report.semantic);
    Ok(())
}

pub(crate) fn cmd_cleanup(dry_run: bool) -> Result<()> {
    let root = find_project_root()?;
    // Table removal must not race index writers.
    let _lock = acquire_index_lock(&root, "skipping cleanup", Duration::ZERO)?;
    let config = load_project_config(&root)?;
    let emb_config = config.embedding.unwrap_or_default();

    let db = open_context_db_for_existing_model(&root, &emb_config.model)?;
    let active_table = db.chunk_table_name().to_string();

    let db_path = root.join(PROJECT_DIR).join(DB_FILE);
    let size_before = std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0);

    let tables = db.list_vec_tables()?;
    if active_table.is_empty() && !tables.is_empty() {
        bail!(
            "no active semantic table for model {}; run `codesage index` for this model before \
             dropping orphan vec tables (found {} table(s) that would all be treated as orphans)",
            emb_config.model,
            tables.len()
        );
    }
    let mut dropped = 0;
    let mut failed = 0;

    println!("Active model:  {}", emb_config.model);
    println!(
        "Active table:  {}",
        if active_table.is_empty() {
            "(none)"
        } else {
            &active_table
        }
    );
    println!("DB size before: {}", format_bytes(size_before));
    println!();

    for table in &tables {
        if table == &active_table {
            println!("  keep: {table}");
            continue;
        }
        if dry_run {
            println!("  DRY-RUN drop: {table}");
        } else {
            match db.drop_vec_table(table) {
                Ok(()) => println!("  drop: {table}"),
                Err(e) => {
                    tracing::error!(%table, error = %e, "failed to drop orphan vec table");
                    eprintln!("  FAILED to drop: {table} ({e})");
                    failed += 1;
                    continue;
                }
            }
        }
        dropped += 1;
    }

    if dry_run {
        println!("\nWould drop {dropped} tables (dry-run, no changes made)");
        return Ok(());
    }

    if dropped > 0 {
        println!("\nVacuuming...");
        db.vacuum()?;
    }

    let size_after = std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0);
    let saved = size_before.saturating_sub(size_after);

    println!("DB size after:  {}", format_bytes(size_after));
    println!("Saved:          {}", format_bytes(saved));
    println!("Dropped:        {dropped} tables");
    if failed > 0 {
        println!("Failed:         {failed} tables");
        bail!("failed to drop {failed} orphan vec table(s); see errors above");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp_of(v: u64) -> impl FnOnce() -> Option<u64> {
        move || Some(v)
    }

    #[test]
    fn compaction_is_due_without_a_record_and_at_the_rewrite_threshold() {
        assert!(compaction_due(None).is_some());
        assert_eq!(compaction_due(Some((0, 1_000))), None);
        assert_eq!(compaction_due(Some((349, 1_000))), None);
        assert_eq!(
            compaction_due(Some((350, 1_000))).as_deref(),
            Some("reference rows written since the last compaction reached 35% of the index")
        );
        // A full rebuild writes every row again.
        assert!(compaction_due(Some((1_000, 1_000))).is_some());
        assert!(compaction_due(Some((u64::MAX, 1))).is_some());
    }

    #[test]
    fn feature_mapping_skips_only_on_true_noop_incremental_pass() {
        let fp = 42u64;
        assert!(can_skip_feature_mapping(
            false,
            0,
            0,
            0,
            Some(fp),
            fp_of(fp)
        ));
        assert!(!can_skip_feature_mapping(
            true,
            0,
            0,
            0,
            Some(fp),
            fp_of(fp)
        ));
        assert!(!can_skip_feature_mapping(
            false,
            1,
            0,
            0,
            Some(fp),
            fp_of(fp)
        ));
        assert!(!can_skip_feature_mapping(
            false,
            0,
            1,
            0,
            Some(fp),
            fp_of(fp)
        ));
        assert!(!can_skip_feature_mapping(
            false,
            0,
            0,
            3,
            Some(fp),
            fp_of(fp)
        ));
        assert!(!can_skip_feature_mapping(false, 0, 0, 0, None, fp_of(fp)));
        assert!(!can_skip_feature_mapping(
            false,
            0,
            0,
            0,
            Some(fp + 1),
            fp_of(fp)
        ));
        assert!(!can_skip_feature_mapping(false, 0, 0, 0, Some(fp), || None));
    }

    #[test]
    fn fingerprint_is_not_computed_when_cheap_conditions_already_fail() {
        let must_not_run = || -> Option<u64> { panic!("fingerprint must not be computed") };
        assert!(!can_skip_feature_mapping(
            true,
            0,
            0,
            0,
            Some(1),
            must_not_run
        ));
        assert!(!can_skip_feature_mapping(
            false,
            2,
            0,
            0,
            Some(1),
            must_not_run
        ));
        assert!(!can_skip_feature_mapping(
            false,
            0,
            0,
            0,
            None,
            must_not_run
        ));
    }

    #[test]
    fn structural_fingerprint_is_order_independent_and_content_sensitive() {
        let mut a = std::collections::HashMap::new();
        a.insert("src/a.rs".to_string(), "h1".to_string());
        a.insert("src/b.rs".to_string(), "h2".to_string());
        let mut b = std::collections::HashMap::new();
        b.insert("src/b.rs".to_string(), "h2".to_string());
        b.insert("src/a.rs".to_string(), "h1".to_string());
        assert_eq!(
            structural_state_fingerprint(&a),
            structural_state_fingerprint(&b)
        );

        let mut changed = a.clone();
        changed.insert("src/a.rs".to_string(), "h1'".to_string());
        assert_ne!(
            structural_state_fingerprint(&a),
            structural_state_fingerprint(&changed)
        );

        // Path/hash boundary must matter: ("ab","c") != ("a","bc").
        let mut x = std::collections::HashMap::new();
        x.insert("ab".to_string(), "c".to_string());
        let mut y = std::collections::HashMap::new();
        y.insert("a".to_string(), "bc".to_string());
        assert_ne!(
            structural_state_fingerprint(&x),
            structural_state_fingerprint(&y)
        );
    }

    #[test]
    fn mapper_output_version_defeats_feature_map_skip() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        std::fs::create_dir_all(dir.path().join(".codesage")).unwrap();
        // The marker a binary without the mapper version fold would record.
        let unversioned = manifest_state_fingerprint(
            structural_state_fingerprint(&db.all_file_hashes().unwrap()),
            dir.path(),
            &[],
        );
        write_feature_map_state(dir.path(), unversioned);
        assert!(!can_skip_feature_mapping(
            false,
            0,
            0,
            0,
            read_feature_map_state(dir.path()),
            || feature_map_fingerprint(&db, dir.path(), &[]),
        ));
        write_feature_map_state(
            dir.path(),
            feature_map_fingerprint(&db, dir.path(), &[]).unwrap(),
        );
        assert!(can_skip_feature_mapping(
            false,
            0,
            0,
            0,
            read_feature_map_state(dir.path()),
            || feature_map_fingerprint(&db, dir.path(), &[]),
        ));
    }

    #[test]
    fn manifest_only_change_defeats_feature_map_skip() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        std::fs::write(dir.path().join("package.json"), "{\"name\":\"a\"}").unwrap();

        let before = feature_map_fingerprint(&db, dir.path(), &[]).unwrap();
        std::fs::write(
            dir.path().join("package.json"),
            "{\"name\":\"a\",\"bin\":{\"x\":\"cli.js\"}}",
        )
        .unwrap();
        let after = feature_map_fingerprint(&db, dir.path(), &[]).unwrap();

        assert_ne!(
            before, after,
            "a manifest-only edit must defeat the feature-map skip"
        );
    }

    #[test]
    fn nested_manifest_change_defeats_feature_map_skip() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let nested = dir.path().join("crates/foo");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("Cargo.toml"), "[package]\nname=\"foo\"\n").unwrap();

        let before = feature_map_fingerprint(&db, dir.path(), &[]).unwrap();
        std::fs::write(
            nested.join("Cargo.toml"),
            "[package]\nname=\"foo\"\n[[bin]]\nname=\"foo-cli\"\n",
        )
        .unwrap();
        let after = feature_map_fingerprint(&db, dir.path(), &[]).unwrap();

        assert_ne!(before, after);
    }

    #[test]
    fn status_never_reports_fresh_over_a_stale_or_unrecorded_fingerprint() {
        assert_eq!(
            semantic_state_label(true, &SemanticTableState::Current),
            "fresh"
        );
        assert_eq!(
            semantic_state_label(false, &SemanticTableState::Current),
            "stale"
        );
        assert_eq!(
            semantic_state_label(true, &SemanticTableState::Unrecorded),
            "stale",
            "matching file hashes over unattested vectors are not fresh"
        );
        assert_eq!(
            semantic_state_label(
                true,
                &SemanticTableState::Mismatch {
                    stored: "v2;other".into()
                }
            ),
            "stale"
        );
        assert_eq!(
            fingerprint_label(&SemanticTableState::Unrecorded),
            "unrecorded"
        );
        assert_eq!(
            fingerprint_label(&SemanticTableState::Mismatch { stored: "x".into() }),
            "mismatch"
        );
    }

    #[test]
    fn excluded_manifest_does_not_affect_fingerprint() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_in_memory().unwrap();
        let vendored = dir.path().join("node_modules/dep");
        std::fs::create_dir_all(&vendored).unwrap();
        let excludes = vec!["**/node_modules/**".to_string()];
        std::fs::write(vendored.join("package.json"), "{}").unwrap();

        let before = feature_map_fingerprint(&db, dir.path(), &excludes).unwrap();
        std::fs::write(vendored.join("package.json"), "{\"name\":\"changed\"}").unwrap();
        let after = feature_map_fingerprint(&db, dir.path(), &excludes).unwrap();

        assert_eq!(
            before, after,
            "excluded manifests are not mapper inputs and must not churn the fingerprint"
        );
    }

    #[cfg(unix)]
    #[test]
    fn write_feature_map_state_refuses_a_symlinked_marker() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join(PROJECT_DIR)).unwrap();
        let victim = root.join("victim.rc");
        std::fs::write(&victim, b"# victim\n").unwrap();
        std::os::unix::fs::symlink(&victim, feature_map_state_path(root)).unwrap();

        write_feature_map_state(root, 0xDEAD_BEEF);

        assert_eq!(std::fs::read(&victim).unwrap(), b"# victim\n");
    }

    #[cfg(unix)]
    #[test]
    fn read_feature_map_state_refuses_a_symlinked_source() {
        // An ordinary file makes a guard regression fail instead of hanging on /dev/zero.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join(PROJECT_DIR)).unwrap();
        let victim = root.join("victim");
        std::fs::write(&victim, b"12345\n").unwrap();
        std::os::unix::fs::symlink(&victim, feature_map_state_path(root)).unwrap();

        assert_eq!(read_feature_map_state(root), None);
    }

    #[test]
    fn feature_map_state_round_trips_through_marker_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(PROJECT_DIR)).unwrap();
        assert_eq!(read_feature_map_state(dir.path()), None);
        write_feature_map_state(dir.path(), 0xDEAD_BEEF);
        assert_eq!(read_feature_map_state(dir.path()), Some(0xDEAD_BEEF));
        std::fs::write(feature_map_state_path(dir.path()), "not a number\n").unwrap();
        assert_eq!(read_feature_map_state(dir.path()), None);
    }

    #[test]
    fn interrupted_feature_marker_forces_recomputation() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join(PROJECT_DIR)).unwrap();
        let fingerprint = 1234567890;
        let marker = format!("{fingerprint}");
        for length in 0..marker.len() {
            std::fs::write(feature_map_state_path(dir.path()), &marker[..length]).unwrap();
            assert!(!can_skip_feature_mapping(
                false,
                0,
                0,
                0,
                read_feature_map_state(dir.path()),
                || Some(fingerprint)
            ));
        }
        std::fs::write(feature_map_state_path(dir.path()), marker).unwrap();
        assert!(can_skip_feature_mapping(
            false,
            0,
            0,
            0,
            read_feature_map_state(dir.path()),
            || Some(fingerprint)
        ));
    }

    #[test]
    fn record_feature_map_state_skips_marker_on_mapper_failure() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(PROJECT_DIR)).unwrap();
        let db = Database::open_in_memory().unwrap();

        record_feature_map_state(dir.path(), &db, &[], &["composer.json: broken".to_string()]);
        assert_eq!(
            read_feature_map_state(dir.path()),
            None,
            "marker must not advance on a partial run"
        );

        record_feature_map_state(dir.path(), &db, &[], &[]);
        assert!(
            read_feature_map_state(dir.path()).is_some(),
            "clean run must advance the marker"
        );
    }

    #[test]
    fn status_semantic_state_serializes_prose_equivalent_fields() {
        let s = SemanticStatus {
            model: "m".to_string(),
            state: "stale",
            fingerprint: "mismatch",
            indexed_files: Some(10),
            stale_files: Some(2),
            missing_files: Some(1),
        };
        let v: serde_json::Value = serde_json::to_value(&s).unwrap();
        assert_eq!(v["state"], "stale");
        assert_eq!(v["stale_files"], 2);
        assert_eq!(v["fingerprint"], "mismatch");

        let missing = SemanticStatus {
            model: "m".to_string(),
            state: "missing",
            fingerprint: "absent",
            indexed_files: None,
            stale_files: None,
            missing_files: None,
        };
        let v: serde_json::Value = serde_json::to_value(&missing).unwrap();
        assert!(
            v.get("indexed_files").is_none(),
            "absent counts must be omitted, not null: {v}"
        );
    }

    #[test]
    fn status_reports_mixed_interpretations_without_attesting_the_index() {
        let db = Database::open_in_memory().unwrap();
        for (path, version) in [
            (
                "current.py",
                Some(codesage_graph::STRUCTURAL_INTERPRETATION),
            ),
            ("old.py", Some("old-parser")),
            ("legacy.py", None),
        ] {
            let id = db
                .upsert_file(&codesage_protocol::FileInfo {
                    path: path.to_string(),
                    language: codesage_protocol::Language::Python,
                    content_hash: "same".to_string(),
                    is_test: false,
                })
                .unwrap();
            if let Some(version) = version {
                db.record_file_interpretation(id, version).unwrap();
            }
        }
        let status = serde_json::to_value(interpretation_status(&db).unwrap()).unwrap();
        assert_eq!(status["current"], codesage_graph::STRUCTURAL_INTERPRETATION);
        assert_eq!(status["stored"]["old-parser"], 1);
        assert_eq!(
            status["stored"][codesage_graph::STRUCTURAL_INTERPRETATION],
            1
        );
        assert_eq!(status["unrecorded_files"], 1);
        assert_eq!(status["stale_files"], 2);
    }

    #[cfg(unix)]
    fn fixed_fp(_: &Database, _: &EmbeddingConfig, _: usize) -> Result<SemanticFingerprint> {
        Ok(crate::daemon_embed::tests::fp_a())
    }

    struct Vectors {
        fail: bool,
    }

    impl TextEmbedder for Vectors {
        fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            ensure!(!self.fail, "no graphics memory");
            Ok(texts.iter().map(|_| vec![0.5; 4]).collect())
        }
    }

    fn switch(root: &Path, model: &str, fail: bool) -> Result<()> {
        cmd_index_at(
            root.to_path_buf(),
            false,
            false,
            true,
            false,
            None,
            Duration::from_secs(1),
            Some(model),
            std::sync::Arc::new(move |_, _| {
                Some((Box::new(Vectors { fail }) as Box<dyn TextEmbedder>, 4))
            }),
            fixed_fp,
            None,
        )
    }

    #[test]
    fn switching_the_model_rewrites_the_config_only_after_a_complete_run() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join(PROJECT_DIR)).unwrap();
        std::fs::write(root.join("lib.rs"), "pub fn answer() {}\n").unwrap();
        let config = root.join(PROJECT_DIR).join("config.toml");
        let old = EmbeddingConfig::default().model;
        let text = format!(
            "[project]\nname = \"p\"\n\n[embedding]\nmodel = {old:?} # keep\ndevice = \"cpu\"\n# batch_size = 64\n"
        );
        std::fs::write(&config, &text).unwrap();

        let new = "jinaai/jina-embeddings-v2-base-code";
        assert!(switch(root, new, true).is_err());
        assert_eq!(std::fs::read_to_string(&config).unwrap(), text);

        switch(root, new, false).unwrap();
        assert_eq!(
            std::fs::read_to_string(&config).unwrap(),
            text.replace(&old, new)
        );
        let db = Database::open_read_only(&crate::db_path(root)).unwrap();
        assert_eq!(db.semantic_file_count_for_model(new).unwrap(), 1);
    }

    #[test]
    fn a_model_changed_during_the_run_is_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join(PROJECT_DIR)).unwrap();
        let config = root.join(PROJECT_DIR).join("config.toml");
        let text = "[embedding]\nmodel = \"someone/else\"\ndevice = \"cpu\"\n";
        std::fs::write(&config, text).unwrap();
        let error = write_embedding_model(root, &EmbeddingConfig::default(), "new/model");
        assert!(error.unwrap_err().to_string().contains("someone/else"));
        assert_eq!(std::fs::read_to_string(&config).unwrap(), text);

        std::fs::remove_file(&config).unwrap();
        write_embedding_model(root, &EmbeddingConfig::default(), "new/model").unwrap();
        let written = load_project_config(root).unwrap().embedding.unwrap();
        assert_eq!(
            (written.model.as_str(), written.device.as_str()),
            ("new/model", "cpu")
        );
    }

    #[test]
    fn cmd_index_defers_toml_batch_size_validation_for_unflagged_daemon_borrowing() {
        use std::sync::Arc;

        const CHILD: &str = "CODESAGE_TEST_INDEX_DEFER_TOML_BATCH_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "commands::index::tests::cmd_index_defers_toml_batch_size_validation_for_unflagged_daemon_borrowing",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env_remove("CODESAGE_BATCH_SIZE")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        fn test_fp(
            _db: &Database,
            _cfg: &EmbeddingConfig,
            _dim: usize,
        ) -> Result<SemanticFingerprint> {
            Ok(crate::daemon_embed::tests::fp_a())
        }

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        std::fs::create_dir_all(root.join(PROJECT_DIR)).unwrap();
        std::fs::write(
            root.join(PROJECT_DIR).join("config.toml"),
            format!(
                "[embedding]\nmodel = {:?}\ndevice = \"cpu\"\nbatch_size = 257\n",
                EmbeddingConfig::default().model
            ),
        )
        .unwrap();
        std::fs::write(root.join("lib.rs"), "pub fn indexed_via_daemon() {}\n").unwrap();

        let daemon =
            crate::daemon_embed::tests::FakeDaemon::new(4, &EmbeddingConfig::default().model);
        let batch_sizes = daemon.batch_sizes.clone();
        let probe_batch_sizes = daemon.probe_batch_sizes.clone();
        let (_sock_dir, socket, handle) = crate::daemon_embed::tests::spawn_fake(daemon);

        let socket_for_connect = socket.clone();
        cmd_index_at(
            root.clone(),
            true,
            false,
            true,
            true,
            None,
            Duration::from_secs(1),
            None,
            Arc::new(move |project_root, cfg| {
                let client = crate::daemon_embed::DaemonEmbedder::connect_on_socket(
                    &socket_for_connect,
                    project_root,
                    cfg,
                    None,
                )?;
                let dim = client.dim();
                Some((Box::new(client) as Box<dyn TextEmbedder>, dim))
            }),
            test_fp,
            None,
        )
        .expect("verbose unflagged index with TOML batch_size=257 must succeed through daemon");
        handle.join().unwrap();

        assert_eq!(*probe_batch_sizes.lock().unwrap(), vec![None]);
        assert_eq!(*batch_sizes.lock().unwrap(), vec![None]);

        // Without a daemon, private embedding is selected and rejects TOML batch_size = 257
        // before attempting to load any ONNX model.
        let err = cmd_index_at(
            root,
            true,
            false,
            true,
            true,
            None,
            Duration::from_secs(1),
            None,
            Arc::new(|_, _| None),
            test_fp,
            None,
        )
        .expect_err("private fallback must still reject invalid TOML batch_size = 257");
        assert!(
            err.to_string().contains("exceeds max supported batch size"),
            "{err:#}"
        );
    }
}
