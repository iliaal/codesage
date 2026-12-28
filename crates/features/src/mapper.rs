//! Mapping orchestration: run every mapper, build [`FeatureRecord`]s from
//! seeds, attach nearby tests and trust boundaries, persist into the
//! `features` / `feature_files` / `feature_trust_boundaries` tables, and
//! garbage-collect features whose seed disappeared.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::Result;
use codesage_parser::discover::build_exclude_set;
use codesage_protocol::{
    FeatureFileRef, FeatureFileRole, FeatureMapStats, FeatureRecord, Language, Reference,
    ReferenceKind, TrustBoundary,
};
use codesage_storage::Database;

use crate::feature_id;
use crate::mappers::{
    c::CCppMapper,
    go::GoMapper,
    java::JavaMapper,
    js::JsMapper,
    php::{PhpMapper, laravel_route_handler_refs},
    python::PythonMapper,
    rust::RustMapper,
    shared::walk_files_bounded,
    types::{FeatureMapper, FeatureSeed, LimitReached, MapperContext},
};
use crate::nearby_tests::{TestFileIndex, nearby_tests_indexed};

/// Mapping stats and one `"<mapper>: <note>"` entry per problem. Either kind
/// makes the run partial, which keeps stored features the run did not emit.
#[derive(Debug, Clone)]
pub struct FeatureMapOutcome {
    pub stats: FeatureMapStats,
    pub mapper_errors: Vec<String>,
    /// File limits that cut a mapper short. They recur on every pass over the
    /// same tree, so callers warn about them but must not fail or retry.
    pub reached_limits: Vec<String>,
}

/// Run every registered mapper, build `FeatureRecord`s from seeds, persist
/// them, and remove stale features. Returns stats for the caller.
///
/// Compatibility wrapper over [`map_features_detailed`]; callers that need
/// to distinguish a partial run (a mapper errored) from a clean one must
/// use the detailed variant.
pub fn map_features(
    root: &Path,
    db: &Database,
    exclude_patterns: &[String],
) -> Result<FeatureMapStats> {
    Ok(map_features_detailed(root, db, exclude_patterns)?.stats)
}

/// Apply the structural indexer's `[index].exclude_patterns` to every mapper.
///
/// Persist collected seeds even if a mapper fails, but skip stale-feature
/// deletion to retain that mapper's existing features until a clean run.
/// Failures appear in [`FeatureMapOutcome::mapper_errors`]. A pass that only
/// reached file limits still deletes features whose entry path is gone.
pub fn map_features_detailed(
    root: &Path,
    db: &Database,
    exclude_patterns: &[String],
) -> Result<FeatureMapOutcome> {
    let excludes = if exclude_patterns.is_empty() {
        None
    } else {
        Some(build_exclude_set(exclude_patterns)?)
    };
    // Only a complete root walk can answer every mapper's filtered walk.
    // A cap on all files can hide a match below a mapper's own limit.
    const MAPPER_WALK_CAP: usize = 50_000;
    let walk = walk_files_bounded(root, root, MAPPER_WALK_CAP, excludes.as_ref());
    let all_files = walk.files;
    let walk_incomplete = walk.truncated || !walk.errors.is_empty();
    let mut ctx = MapperContext::with_excludes(root, excludes.as_ref());
    if !walk_incomplete {
        ctx.root_files = Some(&all_files);
    }
    let collected = collect_seeds(&ctx)?;
    let mut seeds = collected.seeds;
    let mut incomplete_mappers = collected.incomplete_mappers;
    let mut mapper_errors = collected.errors;
    let mut reached_limits = collected.reached_limits;
    let mut keep_ids: Vec<String> = Vec::with_capacity(seeds.len());
    let mut created = 0usize;
    let mut updated = 0usize;
    // Seeds never come from a truncated walk, so truncation does not block
    // stale-feature GC or fail the index: it only limits nearby-test discovery,
    // and `finalize_record_for_persistence` merges each feature's prior tests
    // and trust boundaries.
    // Large trees stay over the cap on every pass, so failing would be permanent.
    if walk.truncated {
        tracing::warn!(
            "repository file walk exceeded {MAPPER_WALK_CAP}-file limit; nearby-test discovery and Java boundary updates skipped"
        );
    }
    for err in walk.errors {
        let note = format!("walk: directory traversal error: {err}");
        tracing::warn!("{note}");
        mapper_errors.push(note);
    }
    let test_index = TestFileIndex::build(&all_files);
    let java_boundaries_skipped = walk_incomplete || incomplete_mappers.contains("java");
    let java_boundary_updates = if java_boundaries_skipped {
        Vec::new()
    } else {
        let paths: BTreeSet<&str> = all_files.iter().map(String::as_str).collect();
        let java_files: Vec<_> = db
            .all_files_with_id_and_language()?
            .into_iter()
            .filter(|(_, path, language)| {
                *language == Language::Java && ctx.allowed(path) && paths.contains(path.as_str())
            })
            .collect();
        let context_paths: Vec<_> = all_files
            .iter()
            .filter(|path| path.ends_with(".java") && ctx.allowed(path))
            .cloned()
            .collect();
        match ctx.java_type_context(&context_paths).and_then(|context| {
            crate::trust_boundary::boundary_updates_with_context(root, db, &java_files, &context)
        }) {
            Ok(updates) => updates,
            Err(error) => {
                let note = format!("java: {error:#}");
                if error.is::<LimitReached>() {
                    reached_limits.push(note);
                } else {
                    mapper_errors.push(note);
                }
                incomplete_mappers.insert("java");
                seeds.retain(|item| item.seed.source != "java-maven-role");
                Vec::new()
            }
        }
    };
    let java_boundaries_skipped = java_boundaries_skipped || incomplete_mappers.contains("java");
    // Framework route edges are derived from the filesystem before opening the
    // write transaction, then persisted atomically with feature rows below.
    ctx.clear_walk_issues();
    let route_refs = laravel_route_handler_refs(&ctx)?;
    let route_ref_issues = ctx.take_walk_issues();
    let route_ref_limits = ctx.take_reached_limits();
    let route_refs_incomplete = !route_ref_issues.is_empty() || !route_ref_limits.is_empty();
    for note in route_ref_issues {
        tracing::warn!(mapper = "php", issue = %note, "Laravel route handler discovery incomplete");
        let prefixed = format!("php: {note}");
        if !mapper_errors.contains(&prefixed) {
            mapper_errors.push(prefixed);
        }
    }
    for note in route_ref_limits {
        let prefixed = format!("php: {note}");
        if !reached_limits.contains(&prefixed) {
            reached_limits.push(prefixed);
        }
    }
    let partial_pass = !mapper_errors.is_empty() || !reached_limits.is_empty();
    let mut removed = 0usize;
    db.execute_batch(|db| {
        for (id, boundaries) in &java_boundary_updates {
            db.replace_file_trust_boundaries(*id, boundaries)?;
        }
        // When `php` is incomplete, reconcile each extension's `php-ext-source-group`
        // partition set as a unit: preserve any extension whose stored partitions
        // still hold allowed owned files (skipping overlapping freshly partitioned
        // seeds), and accept fresh replacements only when exclusions emptied the
        // stored partition set.
        let mut preserve_php_group_exts: BTreeSet<String> = BTreeSet::new();
        if incomplete_mappers.contains("php") {
            for stored in db.list_features(None, Some(Language::Php), None, 0)? {
                if stored.source != "php-ext-source-group"
                    || entry_path_is_excluded(root, &ctx, &stored)
                {
                    continue;
                }
                let has_allowed_owned = stored.files.iter().any(|f| {
                    f.role == FeatureFileRole::Owned
                        && path_allowed_including_resolved(&ctx, &f.path)
                });
                if has_allowed_owned {
                    preserve_php_group_exts.insert(php_source_group_extension(&stored.entry_path));
                }
            }
        }
        let mut stored_by_canonical: BTreeMap<CanonicalRecordIdentity, Vec<FeatureRecord>> =
            BTreeMap::new();
        if partial_pass {
            for stored in db.list_features(None, None, None, 0)? {
                stored_by_canonical
                    .entry(canonical_record_identity(&stored))
                    .or_default()
                    .push(stored);
            }
        }
        let mut emitted_php_group_exts: BTreeSet<String> = BTreeSet::new();
        let mut emitted_canonical_identities = BTreeSet::new();
        for item in &seeds {
            let seed = &item.seed;
            if !path_allowed_including_resolved(&ctx, &seed.entry_path) {
                continue;
            }
            if seed.source == "php-ext-source-group"
                && preserve_php_group_exts
                    .contains(&php_source_group_extension(&seed.entry_path))
            {
                continue;
            }
            let mut record = build_record(seed, &test_index, walk_incomplete);
            let canonical_id = canonical_record_identity(&record);
            let existing = db.load_feature(&record.feature_id)?;
            let exists = existing.is_some();
            let legacy_superseded: Vec<&FeatureRecord> = stored_by_canonical
                .get(&canonical_id)
                .map(|rows| {
                    rows.iter()
                        .filter(|row| row.feature_id != record.feature_id)
                        .collect()
                })
                .unwrap_or_default();
            let seed_incomplete = incomplete_mappers.contains(item.mapper);
            // Enforce exclusions even for paths an individual mapper did not filter,
            // while preserving existing allowed ownership and boundaries on incomplete passes.
            finalize_record_for_persistence(
                db,
                &mut record,
                existing.as_ref(),
                &legacy_superseded,
                seed_incomplete,
                walk_incomplete,
                java_boundaries_skipped,
                |path| path_allowed_including_resolved(&ctx, path),
            )?;
            if record.source == "php-ext-source-group"
                && record
                    .files
                    .iter()
                    .all(|f| f.role != FeatureFileRole::Owned)
            {
                continue;
            }
            if exists {
                // Match the ORDER BY role, path used by load_feature.
                record.files.sort_unstable_by(|a, b| {
                    (a.role.as_str(), &a.path).cmp(&(b.role.as_str(), &b.path))
                });
            }
            if existing.as_ref() != Some(&record) {
                db.upsert_feature(&record)?;
            }
            if record.source == "php-ext-source-group" {
                emitted_php_group_exts.insert(php_source_group_extension(&record.entry_path));
            }
            emitted_canonical_identities.insert(canonical_id);
            keep_ids.push(record.feature_id.clone());
            if exists {
                updated += 1;
            } else {
                created += 1;
            }
        }

        if route_refs_incomplete {
            tracing::warn!(
                "Laravel route discovery was incomplete — skipping RouteHandler reference wipe"
            );
        } else {
            // Replace route edges wholesale so removed routes leave no stale references.
            db.delete_references_of_kind(ReferenceKind::RouteHandler)?;
            let mut by_file: BTreeMap<&str, Vec<Reference>> = BTreeMap::new();
            for r in &route_refs {
                if path_allowed_including_resolved(&ctx, &r.from_file) {
                    by_file
                        .entry(r.from_file.as_str())
                        .or_default()
                        .push(r.clone());
                }
            }
            for (path, refs) in by_file {
                if let Some(file_id) = db.file_id_for_path(path)? {
                    db.insert_references(file_id, &refs)?;
                }
            }
        }

        if partial_pass {
            tracing::warn!(
                "incomplete mapping pass — keeping stored features it did not emit; still applying explicit exclusions"
            );
            let emitted_ids: BTreeSet<&str> = keep_ids.iter().map(String::as_str).collect();
            let mut retain_ids: Vec<String> = keep_ids.clone();
            for mut stored in db.list_features(None, None, None, 0)? {
                if emitted_ids.contains(stored.feature_id.as_str()) {
                    continue;
                }
                // Drop legacy unnormalized rows (e.g. `module/../main.c`) superseded
                // by a freshly emitted canonical feature with the same identity.
                if emitted_canonical_identities.contains(&canonical_record_identity(&stored)) {
                    continue;
                }
                // If fresh partition seeds replaced this extension's source-group set
                // (e.g. `php` ran cleanly while another mapper errored, or exclusions
                // emptied the old set), drop superseded partitions instead of duplicating
                // ownership across old and new partition boundaries.
                if stored.source == "php-ext-source-group"
                    && emitted_php_group_exts
                        .contains(&php_source_group_extension(&stored.entry_path))
                {
                    continue;
                }
                if entry_path_is_excluded(root, &ctx, &stored) {
                    continue;
                }
                // Limits recur, so a skipped GC would keep deleted features for good.
                // After an error, a missing path may only be unreachable.
                if mapper_errors.is_empty() && entry_path_is_gone(root, &stored) {
                    continue;
                }
                let prev_files_len = stored.files.len();
                let prev_entrypoints_len = stored.entrypoints.len();
                let any_owned_excluded = stored
                    .files
                    .iter()
                    .filter(|f| matches!(f.role, FeatureFileRole::Entry | FeatureFileRole::Owned))
                    .any(|f| !path_allowed_including_resolved(&ctx, &f.path));
                stored
                    .files
                    .retain(|f| path_allowed_including_resolved(&ctx, &f.path));
                stored
                    .entrypoints
                    .retain(|ep| path_allowed_including_resolved(&ctx, &ep.path));
                if stored.source == "php-ext-source-group"
                    && stored
                        .files
                        .iter()
                        .all(|f| f.role != FeatureFileRole::Owned)
                {
                    continue;
                }
                if stored.files.len() != prev_files_len
                    || stored.entrypoints.len() != prev_entrypoints_len
                {
                    if any_owned_excluded {
                        refresh_record_trust_boundaries(db, &mut stored)?;
                    }
                    db.upsert_feature(&stored)?;
                }
                retain_ids.push(stored.feature_id);
            }
            removed = db.remove_features_not_in(&retain_ids)?;
        } else {
            removed = db.remove_features_not_in(&keep_ids)?;
        }
        Ok(())
    })?;
    Ok(FeatureMapOutcome {
        stats: FeatureMapStats {
            created,
            updated,
            removed,
            total_features: db.feature_count()?,
        },
        mapper_errors,
        reached_limits,
    })
}

fn entry_path_is_gone(root: &Path, record: &FeatureRecord) -> bool {
    std::fs::symlink_metadata(root.join(&record.entry_path))
        .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
}

struct CollectedSeed {
    mapper: &'static str,
    seed: FeatureSeed,
}

struct CollectedSeeds {
    seeds: Vec<CollectedSeed>,
    /// Mappers whose traversal hit a cap or error during this pass.
    incomplete_mappers: BTreeSet<&'static str>,
    /// Failures, as opposed to file limits, of a partial pass.
    errors: Vec<String>,
    reached_limits: Vec<String>,
}

fn default_mappers() -> Vec<Box<dyn FeatureMapper>> {
    vec![
        Box::new(RustMapper),
        Box::new(PhpMapper),
        Box::new(CCppMapper),
        Box::new(PythonMapper),
        Box::new(JsMapper),
        Box::new(GoMapper),
        Box::new(JavaMapper),
    ]
}

/// Collect seeds from every mapper, deduped by `(kind, source, entry_path,
/// command|route|symbol|target)`.
fn collect_seeds(ctx: &MapperContext) -> Result<CollectedSeeds> {
    collect_seeds_from(default_mappers(), ctx)
}

fn collect_seeds_from(
    mappers: Vec<Box<dyn FeatureMapper>>,
    ctx: &MapperContext,
) -> Result<CollectedSeeds> {
    let mut all: Vec<CollectedSeed> = Vec::new();
    let mut incomplete_mappers: BTreeSet<&'static str> = BTreeSet::new();
    let mut errors: Vec<String> = Vec::new();
    let mut reached_limits: Vec<String> = Vec::new();
    for m in mappers {
        let name = m.name();
        ctx.clear_walk_issues();
        match m.map(ctx) {
            Ok(s) => {
                all.extend(
                    s.into_iter()
                        .map(|seed| CollectedSeed { mapper: name, seed }),
                );
                for note in ctx.take_walk_issues() {
                    tracing::warn!(mapper = name, issue = %note, "mapper pass incomplete");
                    incomplete_mappers.insert(name);
                    errors.push(format!("{name}: {note}"));
                }
                for note in ctx.take_reached_limits() {
                    tracing::warn!(mapper = name, limit = %note, "mapper reached a file limit");
                    incomplete_mappers.insert(name);
                    reached_limits.push(format!("{name}: {note}"));
                }
            }
            Err(e) if e.is::<LimitReached>() => {
                ctx.clear_walk_issues();
                incomplete_mappers.insert(name);
                tracing::warn!(mapper = name, limit = %e, "mapper reached a file limit");
                reached_limits.push(format!("{name}: {e}"));
            }
            Err(e) => {
                ctx.clear_walk_issues();
                incomplete_mappers.insert(name);
                tracing::warn!(mapper = name, error = %e, "mapper failed");
                errors.push(format!("{name}: {e}"));
            }
        }
    }
    let mut seen: BTreeSet<(String, String, String, String)> = BTreeSet::new();
    let mut out = Vec::with_capacity(all.len());
    for item in all {
        let disc = item.seed.discriminator();
        let key = (
            item.seed.kind.as_str().to_string(),
            item.seed.source.to_string(),
            item.seed.entry_path.clone(),
            disc,
        );
        if seen.insert(key) {
            out.push(item);
        }
    }
    Ok(CollectedSeeds {
        seeds: out,
        incomplete_mappers,
        errors,
        reached_limits,
    })
}

// Boundaries are derived after exclusions, from the retained files only.
fn build_record(
    seed: &FeatureSeed,
    test_index: &TestFileIndex,
    walk_truncated: bool,
) -> FeatureRecord {
    let disc = seed.discriminator();
    let feature_id = feature_id::build(seed.kind, seed.source, &seed.entry_path, &disc);

    // Deduplicate by path with Entry > Owned > Context > Test precedence;
    // mappers may also list the entry in owned_files.
    let mut files_by_path: BTreeMap<String, FeatureFileRef> = BTreeMap::new();
    // A source group's directory identifies it, but is not an unbounded ownership edge.
    if seed.source != "php-ext-source-group" {
        files_by_path.insert(
            seed.entry_path.clone(),
            FeatureFileRef {
                path: seed.entry_path.clone(),
                role: FeatureFileRole::Entry,
                reason: Some("entrypoint".to_string()),
            },
        );
    }
    for f in &seed.owned_files {
        files_by_path
            .entry(f.path.clone())
            .or_insert(FeatureFileRef {
                path: f.path.clone(),
                role: FeatureFileRole::Owned,
                reason: Some(f.reason.clone()),
            });
    }
    for f in &seed.context_files {
        files_by_path
            .entry(f.path.clone())
            .or_insert(FeatureFileRef {
                path: f.path.clone(),
                role: FeatureFileRole::Context,
                reason: Some(f.reason.clone()),
            });
    }
    for t in &seed.tests {
        files_by_path
            .entry(t.path.clone())
            .or_insert(FeatureFileRef {
                path: t.path.clone(),
                role: FeatureFileRole::Test,
                reason: Some("seed test".to_string()),
            });
    }
    // Nearby-test discovery from filesystem conventions. Skip when the repo
    // walk hit its cap: partial file lists produce false-negative test matches.
    let nearby = if walk_truncated {
        Vec::new()
    } else {
        nearby_tests_indexed(seed, test_index)
    };
    for path in nearby {
        files_by_path.entry(path.clone()).or_insert(FeatureFileRef {
            path,
            role: FeatureFileRole::Test,
            reason: Some("convention".to_string()),
        });
    }
    let files: Vec<FeatureFileRef> = files_by_path.into_values().collect();
    let mut tags = seed.tags.clone();
    tags.sort();
    tags.dedup();
    FeatureRecord {
        feature_id,
        title: seed.title.clone(),
        summary: seed.summary.clone(),
        kind: seed.kind,
        source: seed.source.to_string(),
        confidence: seed.confidence,
        entry_path: seed.entry_path.clone(),
        entry_symbol: seed.entry_symbol.clone(),
        entrypoints: seed.entrypoints.clone(),
        entry_route: seed.entry_route.clone(),
        entry_command: seed.entry_command.clone(),
        test_command: seed.test_command.clone(),
        language: seed.language,
        tags,
        trust_boundaries: Vec::new(),
        files,
    }
}

fn php_source_group_extension(entry_path: &str) -> String {
    if let Some(rest) = entry_path.strip_prefix("ext/") {
        let name = rest.split('/').next().unwrap_or(rest);
        return format!("ext/{name}");
    }
    entry_path.to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalRecordIdentity {
    kind: codesage_protocol::FeatureKind,
    source: String,
    entry_path: String,
    entry_command: Option<String>,
    entry_route: Option<String>,
    entry_symbol: Option<String>,
    fallback_title: Option<String>,
}

/// Canonical identity used to reconcile legacy unnormalized stored rows
/// (such as `module/../main.c`) against freshly emitted canonical records
/// (`main.c`) whose `feature_id` hashes differ during an incomplete upgrade pass.
fn canonical_record_identity(record: &FeatureRecord) -> CanonicalRecordIdentity {
    let entry_path =
        resolve_stored_rel_path(&record.entry_path).unwrap_or_else(|| record.entry_path.clone());
    let fallback_title = if record.entry_command.is_none()
        && record.entry_route.is_none()
        && record.entry_symbol.is_none()
    {
        Some(record.title.clone())
    } else {
        None
    };
    CanonicalRecordIdentity {
        kind: record.kind,
        source: record.source.clone(),
        entry_path,
        entry_command: record.entry_command.clone(),
        entry_route: record.entry_route.clone(),
        entry_symbol: record.entry_symbol.clone(),
        fallback_title,
    }
}

/// Lexically resolve `.` and `..` segments in a stored relative path without
/// trimming whitespace, returning `None` if the path is empty, absolute, or
/// escapes the repository root.
fn resolve_stored_rel_path(path: &str) -> Option<String> {
    if path.is_empty() || path.starts_with('/') {
        return None;
    }
    let mut stack: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => continue,
            ".." => {
                stack.pop()?;
            }
            part => stack.push(part),
        }
    }
    if stack.is_empty() {
        None
    } else {
        Some(stack.join("/"))
    }
}

/// Check both the stored path spelling and its lossless lexically resolved
/// in-repository form so legacy unnormalized paths (such as `sub/../hidden.c`
/// or `./foo/a.php`) cannot evade explicit exclusions during retention without
/// conflating whitespace-distinct filenames (such as `" main.c"` vs `"main.c"`).
fn path_allowed_including_resolved(ctx: &MapperContext, path: &str) -> bool {
    if path.is_empty() || path == "." {
        return true;
    }
    if !ctx.allowed(path) {
        return false;
    }
    match resolve_stored_rel_path(path) {
        Some(resolved) => ctx.allowed(&resolved),
        None => !path.starts_with('/') && !path.split('/').any(|seg| seg == ".."),
    }
}

fn entry_path_is_excluded(root: &Path, ctx: &MapperContext, record: &FeatureRecord) -> bool {
    if record.entry_path.is_empty() || record.entry_path == "." {
        return false;
    }
    if !path_allowed_including_resolved(ctx, &record.entry_path) {
        return true;
    }
    let resolved = resolve_stored_rel_path(&record.entry_path);
    let dir_anchored = matches!(
        record.source.as_str(),
        "php-ext-source-group"
            | "composer-psr4"
            | "laravel-migration"
            | "laravel-seeder"
            | "laravel-test-suite"
    ) || root.join(&record.entry_path).is_dir()
        || resolved.as_ref().is_some_and(|r| root.join(r).is_dir());
    dir_anchored
        && (ctx.dir_excluded(&record.entry_path)
            || resolved.as_ref().is_some_and(|r| ctx.dir_excluded(r)))
}

fn file_role_rank(role: FeatureFileRole) -> u8 {
    match role {
        FeatureFileRole::Entry => 0,
        FeatureFileRole::Owned => 1,
        FeatureFileRole::Context => 2,
        FeatureFileRole::Test => 3,
    }
}

fn merge_preserved_test_files(
    record: &mut FeatureRecord,
    existing: &FeatureRecord,
    mut allowed: impl FnMut(&str) -> bool,
) {
    let mut by_path: BTreeMap<String, FeatureFileRef> = BTreeMap::new();
    for file in std::mem::take(&mut record.files) {
        by_path
            .entry(file.path.clone())
            .and_modify(|current| {
                if file_role_rank(file.role) < file_role_rank(current.role) {
                    *current = file.clone();
                }
            })
            .or_insert(file);
    }
    for file in &existing.files {
        if file.role != FeatureFileRole::Test || !allowed(&file.path) {
            continue;
        }
        by_path
            .entry(file.path.clone())
            .or_insert_with(|| file.clone());
    }
    record.files = by_path.into_values().collect();
}

#[allow(clippy::too_many_arguments)]
fn finalize_record_for_persistence(
    db: &Database,
    record: &mut FeatureRecord,
    existing: Option<&FeatureRecord>,
    legacy_superseded: &[&FeatureRecord],
    seed_incomplete: bool,
    walk_incomplete: bool,
    java_boundaries_skipped: bool,
    mut allowed: impl FnMut(&str) -> bool,
) -> Result<()> {
    if seed_incomplete && let Some(prev) = existing {
        // Preserve the existing stored membership as a unit so bounded groups
        // (e.g. 40-file PHP source partitions or 50-file migration slices) do
        // not lose members or grow past their partition cap during a partial pass.
        // If exclusions wiped every prior owned member while the fresh pass found
        // allowed replacements, accept the filtered fresh membership instead of
        // publishing an empty record.
        let preserved_files: Vec<FeatureFileRef> = prev
            .files
            .iter()
            .filter(|f| allowed(&f.path))
            .cloned()
            .collect();
        let preserved_has_owned = preserved_files
            .iter()
            .any(|f| f.role == FeatureFileRole::Owned);
        let fresh_has_owned = record
            .files
            .iter()
            .any(|f| f.role == FeatureFileRole::Owned && allowed(&f.path));
        if !preserved_has_owned && fresh_has_owned {
            record.files.retain(|f| allowed(&f.path));
            record.entrypoints.retain(|ep| allowed(&ep.path));
            if walk_incomplete {
                merge_preserved_test_files(record, prev, &mut allowed);
            }
        } else {
            record.files = preserved_files;
            record.entrypoints = prev
                .entrypoints
                .iter()
                .filter(|ep| allowed(&ep.path))
                .cloned()
                .collect();
        }
    } else {
        record.files.retain(|f| allowed(&f.path));
        record.entrypoints.retain(|entry| allowed(&entry.path));
        if walk_incomplete && let Some(prev) = existing {
            merge_preserved_test_files(record, prev, &mut allowed);
        }
    }
    if walk_incomplete || seed_incomplete {
        for legacy in legacy_superseded {
            merge_preserved_test_files(record, legacy, &mut allowed);
        }
    }
    refresh_record_trust_boundaries(db, record)?;
    let mut tb: BTreeSet<TrustBoundary> = record.trust_boundaries.iter().copied().collect();
    if let Some(prev) = existing
        && (walk_incomplete
            || seed_incomplete
            || (java_boundaries_skipped && record.language == Language::Java))
    {
        let any_prev_owned_excluded = !allowed(&prev.entry_path)
            || prev
                .files
                .iter()
                .filter(|f| matches!(f.role, FeatureFileRole::Entry | FeatureFileRole::Owned))
                .any(|f| !allowed(&f.path));
        if !any_prev_owned_excluded {
            tb.extend(prev.trust_boundaries.iter().copied());
        }
    }
    if walk_incomplete
        || seed_incomplete
        || (java_boundaries_skipped && record.language == Language::Java)
    {
        for legacy in legacy_superseded {
            let any_prev_owned_excluded = !allowed(&legacy.entry_path)
                || legacy
                    .files
                    .iter()
                    .filter(|f| matches!(f.role, FeatureFileRole::Entry | FeatureFileRole::Owned))
                    .any(|f| !allowed(&f.path));
            if !any_prev_owned_excluded {
                tb.extend(legacy.trust_boundaries.iter().copied());
            }
        }
    }
    record.trust_boundaries = tb.into_iter().collect();
    Ok(())
}

#[cfg(test)]
fn retain_allowed_files_and_refresh_boundaries(
    db: &Database,
    record: &mut FeatureRecord,
    mut allowed: impl FnMut(&str) -> bool,
) -> Result<()> {
    record.files.retain(|f| allowed(&f.path));
    record.entrypoints.retain(|entry| allowed(&entry.path));
    refresh_record_trust_boundaries(db, record)
}

fn refresh_record_trust_boundaries(db: &Database, record: &mut FeatureRecord) -> Result<()> {
    // Aggregate trust boundaries across owned + entry files (skip context
    // because context tends to be huge generic helpers and would dilute).
    let mut tb: BTreeSet<TrustBoundary> = BTreeSet::new();
    for path in record
        .files
        .iter()
        .filter(|f| matches!(f.role, FeatureFileRole::Entry | FeatureFileRole::Owned))
        .map(|f| f.path.as_str())
    {
        for b in db.trust_boundaries_for_file_path(path)? {
            tb.insert(b);
        }
        if let Some(resolved) = resolve_stored_rel_path(path)
            && resolved != path
        {
            for b in db.trust_boundaries_for_file_path(&resolved)? {
                tb.insert(b);
            }
        }
    }
    record.trust_boundaries = tb.into_iter().collect();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use codesage_protocol::FeatureKind;
    use tempfile::tempdir;

    fn write(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, content).unwrap();
    }

    /// Push `app/Http/Controllers` past its 500-file cap, which makes the php
    /// mapper pass partial: controllers emit one feature per file.
    fn write_controller_overflow(root: &Path) {
        for i in 0..=500 {
            write(
                root,
                &format!("app/Http/Controllers/C{i:04}Controller.php"),
                "<?php\n",
            );
        }
    }

    #[test]
    fn failing_mapper_surfaces_in_collect_errors() {
        use codesage_protocol::Language;

        struct HealthyMapper;
        impl FeatureMapper for HealthyMapper {
            fn name(&self) -> &'static str {
                "healthy"
            }
            fn map(&self, _ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
                Ok(vec![FeatureSeed {
                    source: "healthy-seed",
                    ..FeatureSeed::new(FeatureKind::Library, Language::Rust, "ok", "src/lib.rs")
                }])
            }
        }
        struct BrokenMapper;
        impl FeatureMapper for BrokenMapper {
            fn name(&self) -> &'static str {
                "broken"
            }
            fn map(&self, _ctx: &MapperContext) -> Result<Vec<FeatureSeed>> {
                anyhow::bail!("manifest exploded")
            }
        }

        let dir = tempdir().unwrap();
        let ctx = MapperContext::for_root(dir.path());
        let collected =
            collect_seeds_from(vec![Box::new(HealthyMapper), Box::new(BrokenMapper)], &ctx)
                .unwrap();
        assert_eq!(collected.seeds.len(), 1, "healthy mapper's seeds retained");
        assert_eq!(
            collected.errors,
            vec!["broken: manifest exploded".to_string()],
            "failed mapper must surface as name-prefixed error"
        );
    }

    #[test]
    fn clean_map_run_reports_no_mapper_errors() {
        use codesage_storage::Database;
        let dir = tempdir().unwrap();
        write(
            dir.path(),
            "Cargo.toml",
            "[package]\nname = \"acme\"\nversion = \"0.1.0\"\n",
        );
        write(dir.path(), "src/lib.rs", "pub fn hi() {}\n");
        let db = Database::open_in_memory().unwrap();
        let outcome = map_features_detailed(dir.path(), &db, &[]).unwrap();
        assert!(
            outcome.mapper_errors.is_empty(),
            "clean run must report zero mapper errors: {:?}",
            outcome.mapper_errors
        );
        assert!(outcome.stats.total_features >= 1);
    }

    #[test]
    fn named_cmake_targets_sharing_entries_keep_distinct_features() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "CMakeLists.txt",
            "add_executable(alpha main.c alpha.c)\n\
             add_executable(beta main.c beta.c)\n\
             add_library(core_a STATIC shared.c impl_a.c)\n\
             add_library(core_b STATIC shared.c impl_b.c)\n\
             add_executable(alpha_tests tests/shared.c tests/alpha.c)\n\
             add_executable(beta_tests tests/shared.c tests/beta.c)\n",
        );
        write(root, "main.c", "int main(void) { return 0; }\n");
        for path in [
            "alpha.c",
            "beta.c",
            "shared.c",
            "impl_a.c",
            "impl_b.c",
            "tests/shared.c",
            "tests/alpha.c",
            "tests/beta.c",
        ] {
            write(root, path, "int value;\n");
        }
        let db = Database::open_in_memory().unwrap();
        map_features(root, &db, &[]).unwrap();
        let features = db.list_features(None, None, None, 100).unwrap();
        assert_eq!(features.len(), 6, "generic main must not add a feature");
        for (title, entry, owned, foreign) in [
            ("CMake binary `alpha`", "main.c", "alpha.c", "beta.c"),
            ("CMake binary `beta`", "main.c", "beta.c", "alpha.c"),
            ("CMake library `core_a`", "shared.c", "impl_a.c", "impl_b.c"),
            ("CMake library `core_b`", "shared.c", "impl_b.c", "impl_a.c"),
            (
                "CMake test suite `alpha_tests`",
                "tests/shared.c",
                "tests/alpha.c",
                "tests/beta.c",
            ),
            (
                "CMake test suite `beta_tests`",
                "tests/shared.c",
                "tests/beta.c",
                "tests/alpha.c",
            ),
        ] {
            let feature = features.iter().find(|f| f.title == title).expect(title);
            assert_eq!(feature.entry_path, entry);
            assert!(
                feature
                    .files
                    .iter()
                    .any(|f| f.path == owned && f.role == FeatureFileRole::Owned)
            );
            assert!(
                !feature
                    .files
                    .iter()
                    .any(|f| f.path == foreign && f.role == FeatureFileRole::Owned)
            );
        }
        let ids: BTreeSet<_> = features.iter().map(|f| f.feature_id.clone()).collect();
        assert_eq!(ids.len(), 6);
        map_features(root, &db, &[]).unwrap();
        let repeated_ids: BTreeSet<_> = db
            .list_features(None, None, None, 100)
            .unwrap()
            .into_iter()
            .map(|f| f.feature_id)
            .collect();
        assert_eq!(repeated_ids, ids);
    }

    #[test]
    fn entry_file_repeated_in_owned_is_deduped_to_entry_role() {
        use crate::mappers::types::SeedFile;
        use codesage_protocol::{FeatureConfidence, FeatureFileRole, Language};
        let seed = FeatureSeed {
            source: "cmake-target",
            confidence: FeatureConfidence::High,
            entry_symbol: Some("main".into()),
            entry_command: Some("svc".into()),
            owned_files: vec![
                SeedFile {
                    path: "src/main.c".into(),
                    reason: "target source".into(),
                },
                SeedFile {
                    path: "src/helper.c".into(),
                    reason: "target source".into(),
                },
            ],
            ..FeatureSeed::new(FeatureKind::CliCommand, Language::C, "svc", "src/main.c")
        };
        let record = build_record(&seed, &TestFileIndex::build(&[]), false);

        let main_refs: Vec<_> = record
            .files
            .iter()
            .filter(|f| f.path == "src/main.c")
            .collect();
        assert_eq!(
            main_refs.len(),
            1,
            "entry file must appear exactly once: {:?}",
            record.files
        );
        assert_eq!(main_refs[0].role, FeatureFileRole::Entry);
        assert!(
            record
                .files
                .iter()
                .any(|f| f.path == "src/helper.c" && f.role == FeatureFileRole::Owned),
            "non-entry owned file should remain: {:?}",
            record.files
        );
    }

    #[test]
    fn maps_simple_rust_repo_end_to_end() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "Cargo.toml",
            "[package]\nname = \"acme\"\nversion = \"0.1.0\"\n",
        );
        write(root, "src/main.rs", "fn main() {}");
        let db = Database::open_in_memory().unwrap();
        let stats = map_features(root, &db, &[]).unwrap();
        assert!(stats.created >= 1, "expected ≥1 created, got {stats:?}");
        let features = db
            .list_features(Some(FeatureKind::CliCommand), None, None, 100)
            .unwrap();
        assert!(features.iter().any(|f| f.entry_path == "src/main.rs"));
    }

    #[test]
    fn rerun_is_idempotent_and_ids_are_stable() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "Cargo.toml",
            "[package]\nname = \"acme\"\nversion = \"0.1.0\"\n",
        );
        write(root, "src/main.rs", "fn main() {}");
        let db = Database::open_in_memory().unwrap();
        let first = map_features(root, &db, &[]).unwrap();
        let ids_before: Vec<String> = db
            .list_features(None, None, None, 1000)
            .unwrap()
            .into_iter()
            .map(|f| f.feature_id)
            .collect();
        db.execute_raw_for_tests(
            "CREATE TRIGGER reject_rewrite BEFORE UPDATE ON features
             BEGIN SELECT RAISE(ABORT, 'unchanged feature rewritten'); END;",
        )
        .unwrap();
        let second = map_features(root, &db, &[]).unwrap();
        let ids_after: Vec<String> = db
            .list_features(None, None, None, 1000)
            .unwrap()
            .into_iter()
            .map(|f| f.feature_id)
            .collect();
        assert_eq!(ids_before, ids_after, "feature ids must be stable");
        assert_eq!(first.total_features, second.total_features);
        assert_eq!(second.created, 0);
        assert!(second.updated >= 1);

        db.execute_raw_for_tests(
            "DROP TRIGGER reject_rewrite;
             INSERT INTO feature_files (feature_id, path, role)
             SELECT feature_id, 'obsolete.rs', 'owned' FROM features;",
        )
        .unwrap();
        map_features(root, &db, &[]).unwrap();
        for id in ids_before {
            let feature = db.load_feature(&id).unwrap().unwrap();
            assert!(feature.files.iter().all(|file| file.path != "obsolete.rs"));
        }
    }

    #[test]
    fn laravel_route_handler_edge_emitted_and_idempotent() {
        use codesage_protocol::{FileInfo, Language, ReferenceKind};
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "routes/web.php",
            "<?php\nuse App\\Http\\Controllers\\UserController;\n\
             Route::get('/users', [UserController::class, 'index']);\n",
        );
        write(
            root,
            "app/Http/Controllers/UserController.php",
            "<?php\nnamespace App\\Http\\Controllers;\n\
             class UserController {\n  public function index() {}\n}\n",
        );
        let db = Database::open_in_memory().unwrap();
        // Structural index registers files before mapping in the real
        // pipeline; emulate it so `file_id_for_path` resolves the route file.
        db.upsert_file(&FileInfo {
            path: "routes/web.php".to_string(),
            language: Language::Php,
            content_hash: "h".to_string(),
            is_test: false,
        })
        .unwrap();

        map_features(root, &db, &[]).unwrap();

        let qualified = db
            .find_references("App\\Http\\Controllers\\UserController\\index", None)
            .unwrap();
        assert_eq!(
            qualified.len(),
            1,
            "expected one route edge, got {qualified:?}"
        );
        assert_eq!(qualified[0].kind, ReferenceKind::RouteHandler);
        assert_eq!(qualified[0].from_file, "routes/web.php");

        let by_tail = db.find_references("index", None).unwrap();
        assert!(
            by_tail
                .iter()
                .any(|r| r.kind == ReferenceKind::RouteHandler),
            "tail lookup missed route edge: {by_tail:?}"
        );

        // A matching route spelling can still have a stale derived lookup key.
        db.execute_raw_for_tests(
            "UPDATE refs SET to_name_tail='stale', macro_mask=1 WHERE kind='route_handler'",
        )
        .unwrap();
        assert!(db.find_references("index", None).unwrap().is_empty());
        map_features(root, &db, &[]).unwrap();
        let restored = db.find_references("index", None).unwrap();
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].macro_mask, 0);
        let after = db
            .find_references("App\\Http\\Controllers\\UserController\\index", None)
            .unwrap();
        assert_eq!(after.len(), 1, "remap duplicated the route edge: {after:?}");

        write(root, "routes/web.php", "<?php\n");
        map_features(root, &db, &[]).unwrap();
        assert!(db.find_references("index", None).unwrap().is_empty());
    }
    #[test]
    fn laravel_route_edges_respect_mapper_exclusions() {
        use codesage_protocol::{FileInfo, Language, ReferenceKind};
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "routes/web.php",
            "<?php\nuse App\\Http\\Controllers\\UserController;\n\
             Route::get('/users', [UserController::class, 'index']);\n",
        );
        let db = Database::open_in_memory().unwrap();
        db.upsert_file(&FileInfo {
            path: "routes/web.php".into(),
            language: Language::Php,
            content_hash: "h".into(),
            is_test: false,
        })
        .unwrap();
        map_features(root, &db, &["routes".to_string()]).unwrap();
        assert!(
            db.find_references("App\\Http\\Controllers\\UserController\\index", None)
                .unwrap()
                .iter()
                .all(|reference| reference.kind != ReferenceKind::RouteHandler)
        );
    }

    #[test]
    fn complete_mapping_walk_is_shared_only_within_one_pass() {
        use crate::mappers::shared::ROOT_WALKS;

        let dir = tempdir().unwrap();
        let root = dir.path();
        let main = "if __name__ == '__main__':\n    pass\n";
        write(root, "src/run.py", main);
        write(root, "hidden/run.py", main);
        let db = Database::open_in_memory().unwrap();
        for (excluded, expected) in [("hidden/", "src/run.py"), ("src/", "hidden/run.py")] {
            ROOT_WALKS.set(0);
            let result = map_features_detailed(root, &db, &[excluded.into()]).unwrap();
            assert!(result.mapper_errors.is_empty());
            let features = db.list_features(None, None, None, 0).unwrap();
            assert_eq!(features.len(), 1);
            assert_eq!(features[0].entry_path, expected);
            assert_eq!(ROOT_WALKS.get(), 1);
        }
    }

    #[test]
    fn map_features_respects_index_exclude_patterns() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "scripts/run.py",
            "if __name__ == '__main__':\n    pass\n",
        );
        write(
            root,
            "real_cli.py",
            "if __name__ == '__main__':\n    pass\n",
        );
        let db = Database::open_in_memory().unwrap();
        let stats = map_features(root, &db, &["scripts/**".to_string()]).unwrap();
        assert!(stats.created >= 1, "expected real_cli.py to map");
        let features = db.list_features(None, None, None, 100).unwrap();
        assert!(
            features.iter().any(|f| f.entry_path == "real_cli.py"),
            "expected real_cli.py feature, got {features:?}"
        );
        assert!(
            !features
                .iter()
                .any(|f| f.entry_path.starts_with("scripts/")),
            "scripts/** exclude not applied, got {features:?}"
        );
    }

    #[test]
    fn rust_bin_under_exclude_is_dropped() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "Cargo.toml",
            "[package]\nname = \"acme\"\nversion = \"0.1.0\"\n",
        );
        write(root, "src/main.rs", "fn main() {}");
        write(root, "src/bin/visible.rs", "fn main() {}");
        write(root, "src/bin/hidden.rs", "fn main() {}");
        let db = Database::open_in_memory().unwrap();
        map_features(root, &db, &["**/hidden.rs".to_string()]).unwrap();
        let features = db.list_features(None, None, None, 100).unwrap();
        let entries: Vec<&str> = features.iter().map(|f| f.entry_path.as_str()).collect();
        assert!(
            entries.iter().any(|e| e == &"src/bin/visible.rs"),
            "expected visible bin feature, got {entries:?}"
        );
        assert!(
            !entries.iter().any(|e| e == &"src/bin/hidden.rs"),
            "hidden.rs was emitted as a feature despite **/hidden.rs exclude, got {entries:?}"
        );
    }

    #[test]
    fn rust_integration_test_under_exclude_is_dropped() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "Cargo.toml",
            "[package]\nname = \"acme\"\nversion = \"0.1.0\"\n",
        );
        write(root, "src/main.rs", "fn main() {}");
        write(root, "tests/integration.rs", "#[test] fn t() {}");
        let db = Database::open_in_memory().unwrap();
        map_features(root, &db, &["**/tests/**".to_string()]).unwrap();
        let features = db.list_features(None, None, None, 100).unwrap();
        assert!(
            !features.iter().any(|f| f.entry_path.starts_with("tests/")),
            "tests/** exclude not applied to integration tests, got {features:?}"
        );
    }

    #[test]
    fn cmake_target_under_exclude_is_dropped() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "CMakeLists.txt",
            "add_executable(visible visible.c)\nadd_executable(hidden hidden.c)\n",
        );
        write(root, "visible.c", "int main(){return 0;}\n");
        write(root, "hidden.c", "int main(){return 0;}\n");
        let db = Database::open_in_memory().unwrap();
        map_features(root, &db, &["**/hidden.c".to_string()]).unwrap();
        let features = db.list_features(None, None, None, 100).unwrap();
        let entries: Vec<&str> = features.iter().map(|f| f.entry_path.as_str()).collect();
        assert!(
            entries.iter().any(|e| e == &"visible.c"),
            "expected visible.c feature, got {entries:?}"
        );
        assert!(
            !entries.iter().any(|e| e == &"hidden.c"),
            "hidden.c was emitted despite **/hidden.c exclude, got {entries:?}"
        );
    }

    #[test]
    fn cmake_owned_files_under_exclude_are_dropped() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "CMakeLists.txt",
            "add_executable(svc main.c helper_generated.c)\n",
        );
        write(root, "main.c", "int main(){return 0;}\n");
        write(root, "helper_generated.c", "void h(){}\n");
        let db = Database::open_in_memory().unwrap();
        map_features(root, &db, &["**/*_generated.c".to_string()]).unwrap();
        let features = db.list_features(None, None, None, 100).unwrap();
        let svc = features
            .iter()
            .find(|f| f.entry_path == "main.c")
            .expect("expected main.c feature");
        let owned_paths: Vec<&str> = svc.files.iter().map(|f| f.path.as_str()).collect();
        assert!(
            !owned_paths.iter().any(|p| p == &"helper_generated.c"),
            "generated source leaked as owned file despite exclude, got {owned_paths:?}"
        );
    }

    #[test]
    fn excluded_owned_files_do_not_contribute_feature_trust_boundaries() {
        use crate::mappers::types::SeedFile;
        use codesage_protocol::{FeatureConfidence, FileInfo, Language};

        let db = Database::open_in_memory().unwrap();
        let helper_id = db
            .upsert_file(&FileInfo {
                path: "helper_generated.c".to_string(),
                language: Language::C,
                content_hash: "helper".to_string(),
                is_test: false,
            })
            .unwrap();
        db.replace_file_trust_boundaries(helper_id, &[TrustBoundary::ProcessExec])
            .unwrap();

        let seed = FeatureSeed {
            source: "test-seed",
            confidence: FeatureConfidence::High,
            entry_symbol: Some("main".into()),
            entry_command: Some("svc".into()),
            owned_files: vec![SeedFile {
                path: "helper_generated.c".into(),
                reason: "target source".into(),
            }],
            ..FeatureSeed::new(FeatureKind::CliCommand, Language::C, "svc", "main.c")
        };
        let mut record = build_record(&seed, &TestFileIndex::build(&[]), false);
        // Establish the precondition: the record starts with the helper's
        // boundary attached, so the retain pass below is what removes it.
        refresh_record_trust_boundaries(&db, &mut record).unwrap();
        assert!(
            record
                .trust_boundaries
                .contains(&TrustBoundary::ProcessExec),
            "test setup must start with the helper boundary on the record"
        );

        retain_allowed_files_and_refresh_boundaries(&db, &mut record, |path| {
            path != "helper_generated.c"
        })
        .unwrap();

        assert!(
            !record.files.iter().any(|f| f.path == "helper_generated.c"),
            "excluded helper stayed attached to feature: {:?}",
            record.files
        );
        assert!(
            !record
                .trust_boundaries
                .contains(&TrustBoundary::ProcessExec),
            "excluded helper boundary leaked into feature: {:?}",
            record.trust_boundaries
        );
    }

    #[test]
    fn removed_seed_drops_feature_on_remap() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "Cargo.toml",
            "[package]\nname = \"acme\"\nversion = \"0.1.0\"\n",
        );
        write(root, "src/main.rs", "fn main() {}");
        write(root, "src/bin/extra.rs", "fn main() {}");
        let db = Database::open_in_memory().unwrap();
        map_features(root, &db, &[]).unwrap();
        let before = db.feature_count().unwrap();
        std::fs::remove_file(root.join("src/bin/extra.rs")).unwrap();
        let stats = map_features(root, &db, &[]).unwrap();
        assert!(stats.removed >= 1, "expected ≥1 removal, got {stats:?}");
        let after = db.feature_count().unwrap();
        assert!(after < before);
    }

    #[test]
    fn feature_id_stable_when_test_command_changes() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "package.json",
            r#"{"name":"monorepo","workspaces":["packages/*"]}"#,
        );
        write(
            root,
            "packages/api/package.json",
            r#"{"name":"@acme/api","scripts":{"test":"jest"}}"#,
        );
        write(root, "packages/api/src/index.ts", "export const x = 1;\n");

        let db = Database::open_in_memory().unwrap();
        map_features(root, &db, &[]).unwrap();
        let before = db
            .features_for_file("packages/api/src/index.ts")
            .unwrap()
            .into_iter()
            .find(|f| f.source == "node-package")
            .expect("api package feature before lock swap");

        // A lockfile swap changes the inferred test command, not the feature identity.
        write(root, "pnpm-lock.yaml", "lockfileVersion: '9'\n");
        map_features(root, &db, &[]).unwrap();
        let after = db
            .features_for_file("packages/api/src/index.ts")
            .unwrap()
            .into_iter()
            .find(|f| f.source == "node-package")
            .expect("api package feature after lock swap");

        assert_eq!(
            before.feature_id, after.feature_id,
            "feature_id must be stable when test_command changes"
        );
        assert_ne!(
            before.test_command, after.test_command,
            "sanity: test_command actually changed across the swap"
        );
        assert!(
            after.entry_command.is_none(),
            "library feature must not put the test command in entry_command"
        );
        assert_eq!(
            after.test_command.as_deref(),
            Some("pnpm --dir packages/api test")
        );
    }

    #[test]
    fn express_directory_exclude_preserves_routes_past_walk_cap() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "package.json",
            r#"{"name":"svc","dependencies":{"express":"^4.19.0"}}"#,
        );
        write(
            root,
            "src/server.js",
            "const express = require('express');\nconst app = express();\napp.get('/health', (req, res) => res.send('ok'));\n",
        );
        let excludes = vec!["a_excluded".to_string()];
        let db = Database::open_in_memory().unwrap();
        let before = map_features_detailed(root, &db, &excludes).unwrap();
        assert!(
            before.mapper_errors.is_empty(),
            "{:?}",
            before.mapper_errors
        );
        assert!(
            db.list_features(Some(FeatureKind::Route), None, None, 100)
                .unwrap()
                .iter()
                .any(|f| f.entry_route.as_deref() == Some("GET /health"))
        );

        let excluded_dir = root.join("a_excluded");
        std::fs::create_dir_all(&excluded_dir).unwrap();
        for i in 0..10_005 {
            std::fs::write(excluded_dir.join(format!("f_{i:05}.txt")), "").unwrap();
        }

        let after = map_features_detailed(root, &db, &excludes).unwrap();
        assert!(after.mapper_errors.is_empty(), "{:?}", after.mapper_errors);
        assert_eq!(after.stats.removed, 0);
        let routes = db
            .list_features(Some(FeatureKind::Route), None, None, 100)
            .unwrap();
        assert!(
            routes
                .iter()
                .any(|f| f.entry_route.as_deref() == Some("GET /health")),
            "GET /health lost despite a_excluded exclude pattern: {routes:?}"
        );
    }

    fn java_context_builds() -> usize {
        crate::java_roles::FROM_FILES_CALLS.with(std::cell::Cell::get)
    }

    #[test]
    fn java_type_context_is_reused_only_for_the_same_path_list() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "src/A.java", "package p; public class A {}\n");
        write(root, "src/B.java", "package p; public class B {}\n");
        let ctx = MapperContext::for_root(root);
        let one = vec!["src/A.java".to_string()];
        let two = vec!["src/A.java".to_string(), "src/B.java".to_string()];
        let start = java_context_builds();

        let first = ctx.java_type_context(&one).unwrap();
        let again = ctx.java_type_context(&one).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &again));
        assert_eq!(java_context_builds() - start, 1);

        let wider = ctx.java_type_context(&two).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&first, &wider));
        assert_eq!(java_context_builds() - start, 2);

        assert!(
            ctx.java_type_context(&["src/Missing.java".to_string()])
                .is_err()
        );
        let after_error = ctx.java_type_context(&two).unwrap();
        assert!(std::sync::Arc::ptr_eq(&wider, &after_error));
        assert_eq!(java_context_builds() - start, 3);
    }

    #[test]
    fn maven_mapping_builds_the_java_context_once_for_roles_and_boundaries() {
        use codesage_protocol::{FileInfo, TrustBoundary};
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "pom.xml", "<project/>");
        let path = "src/main/java/example/Orders.java";
        write(
            root,
            path,
            "import org.springframework.web.bind.annotation.RestController;\n\
             import java.net.http.HttpClient;\n@RestController class Orders {}\n",
        );
        // Client's RestController is the same-package class, which only the
        // declaration context reveals; read alone it is Spring's.
        let client = "src/main/java/example/Client.java";
        write(
            root,
            client,
            "package example;\nimport org.springframework.web.bind.annotation.*;\n@RestController class Client {}\n",
        );
        write(
            root,
            "src/main/java/example/RestController.java",
            "package example;\npublic @interface RestController {}\n",
        );
        let db = Database::open_in_memory().unwrap();
        for file in [path, client, "src/main/java/example/RestController.java"] {
            db.upsert_file(&FileInfo {
                path: file.to_string(),
                language: Language::Java,
                content_hash: "h".to_string(),
                is_test: false,
            })
            .unwrap();
        }
        let start = java_context_builds();

        let outcome = map_features_detailed(root, &db, &[]).unwrap();

        assert!(
            outcome.mapper_errors.is_empty(),
            "{:?}",
            outcome.mapper_errors
        );
        assert_eq!(java_context_builds() - start, 1);
        let features = db
            .list_features(None, Some(Language::Java), None, 100)
            .unwrap();
        assert_eq!(features.len(), 1, "{features:?}");
        assert!(features[0].tags.iter().any(|tag| tag == "web-entrypoint"));
        assert!(
            features[0].files.iter().all(|file| file.path != client),
            "{features:?}"
        );
        assert_eq!(
            db.trust_boundaries_for_file_path(path).unwrap(),
            vec![
                TrustBoundary::Network,
                TrustBoundary::UserInput,
                TrustBoundary::ExternalApi,
                TrustBoundary::Serialization,
            ]
        );
        assert_eq!(
            db.trust_boundaries_for_file_path(client).unwrap(),
            Vec::<TrustBoundary>::new()
        );
    }

    #[test]
    fn maven_directory_exclude_prevents_java_mapper_leak_and_errors() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "pom.xml", "<project/>");
        write(
            root,
            "src/main/java/example/Orders.java",
            "@org.springframework.web.bind.annotation.RestController class Orders {}\n",
        );
        // Excluded third_party tree contains both a Maven role and invalid UTF-8
        // that would fail JavaMapper if not pruned before traversal.
        write(root, "third_party/pom.xml", "<project/>");
        write(
            root,
            "third_party/src/main/java/vendor/Leaked.java",
            "@org.springframework.stereotype.Repository class Leaked {}\n",
        );
        std::fs::write(root.join("third_party/Broken.java"), [0xff]).unwrap();

        let excludes = vec!["third_party".to_string()];
        let db = Database::open_in_memory().unwrap();
        let outcome = map_features_detailed(root, &db, &excludes).unwrap();
        assert!(
            outcome.mapper_errors.is_empty(),
            "excluded third_party/ must not fail JavaMapper: {:?}",
            outcome.mapper_errors
        );
        let java_features = db
            .list_features(None, Some(Language::Java), None, 100)
            .unwrap();
        assert_eq!(java_features.len(), 1, "{java_features:?}");
        assert_eq!(
            java_features[0].entry_path,
            "src/main/java/example/Orders.java"
        );
        assert!(
            !java_features
                .iter()
                .any(|f| f.entry_path.starts_with("third_party/"))
        );
    }

    #[test]
    fn php_extension_directory_exclude_avoids_phantom_groups_and_excluded_counts() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "ext/foo/config.m4", "PHP_NEW_EXTENSION(foo, foo.c)\n");
        write(
            root,
            "ext/foo/gen/only_generated.c",
            "PHP_FUNCTION(gen_hidden) {}\n",
        );
        let excludes = vec!["ext/foo/gen".to_string()];
        let db = Database::open_in_memory().unwrap();
        let outcome = map_features_detailed(root, &db, &excludes).unwrap();
        assert!(
            outcome.mapper_errors.is_empty(),
            "{:?}",
            outcome.mapper_errors
        );
        let groups: Vec<_> = db
            .list_features(None, None, Some("source-group"), 100)
            .unwrap();
        assert!(
            groups.is_empty(),
            "excluded-only ext/foo/gen must not create a phantom empty source-group feature: {groups:?}"
        );

        // Add one real source file alongside many excluded files in ext/foo/gen.
        write(root, "ext/foo/foo.c", "PHP_FUNCTION(foo_visible) {}\n");
        for i in 0..2_005 {
            write(
                root,
                &format!("ext/foo/gen/gen_{i:04}.c"),
                "PHP_FUNCTION(gen_hidden) {}\n",
            );
        }
        let outcome = map_features_detailed(root, &db, &excludes).unwrap();
        assert!(
            outcome.mapper_errors.is_empty(),
            "excluded ext/foo/gen files must not trip SOURCE_FILE_CAP: {:?}",
            outcome.mapper_errors
        );
        let groups = db
            .list_features(None, None, Some("source-group"), 100)
            .unwrap();
        assert_eq!(groups.len(), 1, "{groups:?}");
        assert!(
            groups[0].summary.starts_with("1 source files"),
            "excluded files must not be counted in summary: {}",
            groups[0].summary
        );
        assert_eq!(
            groups[0]
                .files
                .iter()
                .filter(|f| f.role == FeatureFileRole::Owned)
                .map(|f| f.path.as_str())
                .collect::<Vec<_>>(),
            vec!["ext/foo/foo.c"]
        );
        assert_eq!(
            groups[0]
                .entrypoints
                .iter()
                .map(|e| e.symbol.as_str())
                .collect::<Vec<_>>(),
            vec!["foo_visible"]
        );
    }

    #[test]
    fn content_limits_and_non_candidate_files_keep_the_pass_complete() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "package.json",
            r#"{"name":"svc","dependencies":{"express":"^4.19.0"}}"#,
        );
        write(
            root,
            "src/server.js",
            "const express = require('express');\nconst app = express();\napp.get('/health', (req, res) => res.send('ok'));\n",
        );
        write(root, "tool/main.c", "int main(void) { return 0; }\n");
        let db = Database::open_in_memory().unwrap();
        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            initial.mapper_errors.is_empty(),
            "{:?}",
            initial.mapper_errors
        );

        // Unrelated files past the Express walk cap and a C source over the 2 MB
        // main scan limit (php-src ships one).
        let noise_dir = root.join("a_noise");
        std::fs::create_dir_all(&noise_dir).unwrap();
        for i in 0..10_005 {
            std::fs::write(noise_dir.join(format!("f_{i:05}.txt")), "").unwrap();
        }
        write(
            root,
            "gen/table.c",
            &format!(
                "int main(void) {{ return 0; }}\n// {}\n",
                "x".repeat(2_000_050)
            ),
        );

        let after = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            after.mapper_errors.is_empty(),
            "content limits and non-candidate files must not make the pass partial: {:?}",
            after.mapper_errors
        );
        assert!(
            db.list_features(Some(FeatureKind::Route), None, None, 100)
                .unwrap()
                .iter()
                .any(|f| f.entry_route.as_deref() == Some("GET /health"))
        );
        assert!(
            !db.list_features(None, None, None, 500)
                .unwrap()
                .iter()
                .any(|f| f.entry_path == "gen/table.c"),
            "C source over the scan limit must be skipped"
        );
    }

    #[test]
    fn a_pass_that_only_reached_a_limit_drops_features_of_deleted_files() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "artisan", "#!/usr/bin/env php\n");
        write(
            root,
            "composer.json",
            r#"{"name":"acme/app","require":{"laravel/framework":"^11.0"}}"#,
        );
        for i in 1..=500 {
            write(
                root,
                &format!("app/Http/Controllers/C{i:04}Controller.php"),
                "<?php\n",
            );
        }
        write(root, "app/Services/Kept.php", "<?php\n");
        write(root, "app/Services/Deleted.php", "<?php\n");
        let db = Database::open_in_memory().unwrap();
        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(initial.reached_limits.is_empty());

        // The new first controller pushes C0500 past the limit.
        write(root, "app/Http/Controllers/C0000Controller.php", "<?php\n");
        std::fs::remove_file(root.join("app/Services/Deleted.php")).unwrap();
        let after = map_features_detailed(root, &db, &[]).unwrap();

        assert!(after.mapper_errors.is_empty(), "{:?}", after.mapper_errors);
        assert_eq!(after.reached_limits.len(), 1, "{:?}", after.reached_limits);
        assert_eq!(after.stats.removed, 1);
        let entries: BTreeSet<String> = db
            .list_features(None, Some(Language::Php), None, 0)
            .unwrap()
            .into_iter()
            .map(|feature| feature.entry_path)
            .collect();
        for kept in [
            "app/Services/Kept.php",
            "app/Http/Controllers/C0000Controller.php",
            "app/Http/Controllers/C0500Controller.php",
        ] {
            assert!(entries.contains(kept), "{kept}");
        }
        assert!(!entries.contains("app/Services/Deleted.php"));
    }

    #[test]
    fn truncated_non_excluded_walk_skips_stale_feature_gc() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "package.json",
            r#"{"name":"svc","dependencies":{"express":"^4.19.0"}}"#,
        );
        write(
            root,
            "src/server.js",
            "const express = require('express');\nconst app = express();\napp.get('/health', (req, res) => res.send('ok'));\n",
        );
        let db = Database::open_in_memory().unwrap();
        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(initial.mapper_errors.is_empty());
        assert!(
            db.list_features(Some(FeatureKind::Route), None, None, 100)
                .unwrap()
                .iter()
                .any(|f| f.entry_route.as_deref() == Some("GET /health"))
        );

        let noise_dir = root.join("a_noise");
        std::fs::create_dir_all(&noise_dir).unwrap();
        for i in 0..10_005 {
            std::fs::write(noise_dir.join(format!("f_{i:05}.js")), "").unwrap();
        }

        let truncated = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            truncated
                .reached_limits
                .iter()
                .any(|err| err.starts_with("js:") && err.contains("10000-file limit")),
            "expected js walk limit, got {:?}",
            truncated.reached_limits
        );
        assert!(
            truncated.mapper_errors.is_empty(),
            "{:?}",
            truncated.mapper_errors
        );
        assert_eq!(
            truncated.stats.removed, 0,
            "truncated walk must skip remove_features_not_in"
        );
        let routes = db
            .list_features(Some(FeatureKind::Route), None, None, 100)
            .unwrap();
        assert!(
            routes
                .iter()
                .any(|f| f.entry_route.as_deref() == Some("GET /health")),
            "previously persisted GET /health feature must survive truncated walk: {routes:?}"
        );
    }

    #[test]
    fn partial_php_pass_preserves_displaced_migration_ownership_and_boundaries() {
        use codesage_protocol::FileInfo;

        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "artisan", "#!/usr/bin/env php\n");
        write(
            root,
            "composer.json",
            r#"{"name":"acme/app","require":{"laravel/framework":"^11.0"}}"#,
        );
        for i in 1..=500 {
            write(
                root,
                &format!("database/migrations/m_{i:04}.php"),
                "<?php return new class {};\n",
            );
        }

        let db = Database::open_in_memory().unwrap();
        let target_path = "database/migrations/m_0050.php";
        let fid = db
            .upsert_file(&FileInfo {
                path: target_path.to_string(),
                language: Language::Php,
                content_hash: "h50".to_string(),
                is_test: false,
            })
            .unwrap();
        db.replace_file_trust_boundaries(fid, &[TrustBoundary::ProcessExec])
            .unwrap();

        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            initial.mapper_errors.is_empty(),
            "{:?}",
            initial.mapper_errors
        );
        let mig_before = db
            .list_features(None, Some(Language::Php), Some("migration"), 20)
            .unwrap()
            .into_iter()
            .find(|f| f.source == "laravel-migration")
            .expect("laravel-migration feature");
        assert!(
            mig_before.files.iter().any(|f| f.path == target_path),
            "precondition: m_0050.php must belong to laravel-migration before the partial pass"
        );
        assert!(
            mig_before
                .trust_boundaries
                .contains(&TrustBoundary::ProcessExec),
            "precondition: ProcessExec trust boundary must attach before the partial pass"
        );

        // Adding an earlier-sorting file displaces m_0050.php out of the fresh 50-file seed
        // slice, while the controller overflow makes the php pass partial.
        write(
            root,
            "database/migrations/0000_early.php",
            "<?php return new class {};\n",
        );
        write_controller_overflow(root);
        let after = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            after
                .reached_limits
                .iter()
                .any(|e| e.starts_with("php:") && e.contains("500-file limit")),
            "expected php controller 500-file limit, got {:?}",
            after.reached_limits
        );
        assert_eq!(after.stats.removed, 0);
        let mig_after = db
            .load_feature(&mig_before.feature_id)
            .unwrap()
            .expect("laravel-migration feature must survive");
        assert!(
            mig_after.files.iter().any(|f| f.path == target_path),
            "still-present m_0050.php ownership must survive the partial pass"
        );
        assert!(
            mig_after
                .files
                .iter()
                .filter(|f| f.role == FeatureFileRole::Owned)
                .count()
                <= 50,
            "preserved migration slice must remain within its 50-file bound"
        );
        assert!(
            mig_after
                .trust_boundaries
                .contains(&TrustBoundary::ProcessExec),
            "existing ProcessExec trust boundary must survive the partial pass"
        );

        // Newly excluded files must still be dropped even when the pass remains truncated.
        write(
            root,
            "database/migrations/0000_early2.php",
            "<?php return new class {};\n",
        );
        let excluded_pass = map_features_detailed(root, &db, &[target_path.to_string()]).unwrap();
        assert!(
            excluded_pass
                .reached_limits
                .iter()
                .any(|e| e.starts_with("php:") && e.contains("500-file limit")),
            "{:?}",
            excluded_pass.reached_limits
        );
        let mig_excluded = db
            .load_feature(&mig_before.feature_id)
            .unwrap()
            .expect("laravel-migration feature must survive");
        assert!(
            !mig_excluded.files.iter().any(|f| f.path == target_path),
            "newly excluded m_0050.php must be removed even on a partial pass"
        );
        assert!(
            !mig_excluded
                .trust_boundaries
                .contains(&TrustBoundary::ProcessExec),
            "trust boundary from newly excluded file must be removed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_subtree_records_walk_error_and_preserves_existing_features() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "package.json",
            r#"{"name":"svc","dependencies":{"express":"^4.19.0"}}"#,
        );
        write(
            root,
            "src/api/routes.js",
            "const express = require('express');\nconst app = express();\napp.get('/health', (req, res) => res.send('ok'));\n",
        );

        let db = Database::open_in_memory().unwrap();
        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            initial.mapper_errors.is_empty(),
            "{:?}",
            initial.mapper_errors
        );
        let before = db
            .list_features(Some(FeatureKind::Route), None, None, 100)
            .unwrap()
            .into_iter()
            .find(|f| f.entry_route.as_deref() == Some("GET /health"))
            .expect("GET /health feature");

        let api_dir = root.join("src/api");
        std::fs::set_permissions(&api_dir, std::fs::Permissions::from_mode(0o000)).unwrap();

        struct Restore(std::path::PathBuf);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
            }
        }
        let _guard = Restore(api_dir.clone());

        if std::fs::read_dir(&api_dir).is_ok() {
            // Root/CAP_DAC_OVERRIDE can read 0o000 directories.
            return;
        }

        let after = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            !after.mapper_errors.is_empty(),
            "unreadable subtree must surface as a mapper/walk error"
        );
        assert_eq!(
            after.stats.removed, 0,
            "walk error must skip stale-feature GC"
        );
        let persisted = db
            .load_feature(&before.feature_id)
            .unwrap()
            .expect("existing route feature must survive unreadable subtree");
        assert!(
            persisted
                .files
                .iter()
                .any(|f| f.path == "src/api/routes.js"),
            "existing file links must survive unreadable subtree: {:?}",
            persisted.files
        );
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_laravel_routes_preserves_route_handler_edges() {
        use codesage_protocol::FileInfo;
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "routes/web.php",
            "<?php\nuse App\\Http\\Controllers\\UserController;\n\
             Route::get('/users', [UserController::class, 'index']);\n",
        );
        let db = Database::open_in_memory().unwrap();
        db.upsert_file(&FileInfo {
            path: "routes/web.php".to_string(),
            language: Language::Php,
            content_hash: "h".to_string(),
            is_test: false,
        })
        .unwrap();

        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            initial.mapper_errors.is_empty(),
            "{:?}",
            initial.mapper_errors
        );
        assert_eq!(
            db.find_references("App\\Http\\Controllers\\UserController\\index", None)
                .unwrap()
                .len(),
            1
        );

        let routes_dir = root.join("routes");
        std::fs::set_permissions(&routes_dir, std::fs::Permissions::from_mode(0o000)).unwrap();

        struct Restore(std::path::PathBuf);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
            }
        }
        let _guard = Restore(routes_dir.clone());

        if std::fs::read_dir(&routes_dir).is_ok() {
            return;
        }

        let after = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            !after.mapper_errors.is_empty(),
            "unreadable routes/ must record a mapper/walk error"
        );
        assert_eq!(after.stats.removed, 0);
        assert_eq!(
            db.find_references("App\\Http\\Controllers\\UserController\\index", None)
                .unwrap()
                .len(),
            1,
            "existing RouteHandler references must survive an unreadable routes/ pass"
        );
    }

    #[test]
    fn partial_mapping_still_removes_newly_excluded_features_and_prunes_retained_files() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "package.json",
            r#"{"name":"svc","dependencies":{"express":"^4.19.0"}}"#,
        );
        write(
            root,
            "src/keep.js",
            "const express = require('express');\nconst app = express();\napp.get('/keep', (req, res) => res.send('ok'));\n",
        );
        write(
            root,
            "src/drop_me.js",
            "const express = require('express');\nconst app = express();\napp.get('/drop', (req, res) => res.send('ok'));\n",
        );

        let db = Database::open_in_memory().unwrap();
        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(initial.mapper_errors.is_empty());

        // Trigger a truncated JS walk while simultaneously excluding src/drop_me.js.
        let noise_dir = root.join("a_noise");
        std::fs::create_dir_all(&noise_dir).unwrap();
        for i in 0..10_005 {
            std::fs::write(noise_dir.join(format!("f_{i:05}.js")), "").unwrap();
        }
        let partial = map_features_detailed(root, &db, &["src/drop_me.js".to_string()]).unwrap();
        assert!(
            !partial.reached_limits.is_empty(),
            "test precondition: pass must be incomplete"
        );
        assert!(
            partial.stats.removed >= 1,
            "newly excluded feature must be removed even on an incomplete pass: {:?}",
            partial.stats
        );
        let routes = db
            .list_features(Some(FeatureKind::Route), None, None, 100)
            .unwrap();
        assert!(
            routes
                .iter()
                .any(|f| f.entry_route.as_deref() == Some("GET /keep")),
            "unrelated valid feature must survive incomplete pass: {routes:?}"
        );
        assert!(
            !routes
                .iter()
                .any(|f| f.entry_route.as_deref() == Some("GET /drop")),
            "newly excluded feature must be removed even on incomplete pass: {routes:?}"
        );
    }

    #[test]
    fn oversized_and_invalid_utf8_laravel_routes_are_skipped_deterministically() {
        use codesage_protocol::FileInfo;

        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "routes/web.php",
            "<?php\nuse App\\Http\\Controllers\\UserController;\n\
             Route::get('/users', [UserController::class, 'index']);\n",
        );
        let db = Database::open_in_memory().unwrap();
        db.upsert_file(&FileInfo {
            path: "routes/web.php".to_string(),
            language: Language::Php,
            content_hash: "h".to_string(),
            is_test: false,
        })
        .unwrap();

        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(initial.mapper_errors.is_empty());
        assert_eq!(
            db.find_references("App\\Http\\Controllers\\UserController\\index", None)
                .unwrap()
                .len(),
            1
        );

        // Size and encoding are content properties: the file is skipped the same
        // way on every pass, so the pass is complete and its edges are dropped.
        let huge = format!("<?php\n// {}\n", "x".repeat(1_000_050));
        write(root, "routes/web.php", &huge);
        let after_huge = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            after_huge.mapper_errors.is_empty(),
            "oversized routes/web.php must not mark the pass partial: {:?}",
            after_huge.mapper_errors
        );
        assert!(
            db.find_references("App\\Http\\Controllers\\UserController\\index", None)
                .unwrap()
                .is_empty(),
            "oversized routes/web.php is skipped, so its RouteHandler edges go"
        );

        // Restoring the file restores the edge, then invalid UTF-8 drops it again.
        write(
            root,
            "routes/web.php",
            "<?php\nuse App\\Http\\Controllers\\UserController;\n\
             Route::get('/users', [UserController::class, 'index']);\n",
        );
        map_features_detailed(root, &db, &[]).unwrap();
        assert_eq!(
            db.find_references("App\\Http\\Controllers\\UserController\\index", None)
                .unwrap()
                .len(),
            1
        );
        std::fs::write(root.join("routes/web.php"), b"<?php \xff\xfe").unwrap();
        let after_bad_utf8 = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            after_bad_utf8.mapper_errors.is_empty(),
            "invalid UTF-8 routes/web.php must not mark the pass partial: {:?}",
            after_bad_utf8.mapper_errors
        );
        assert!(
            db.find_references("App\\Http\\Controllers\\UserController\\index", None)
                .unwrap()
                .is_empty(),
            "invalid UTF-8 routes/web.php is skipped, so its RouteHandler edges go"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_express_source_preserves_existing_route_feature() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "package.json",
            r#"{"name":"svc","dependencies":{"express":"^4.19.0"}}"#,
        );
        write(
            root,
            "src/server.js",
            "const express = require('express');\nconst app = express();\napp.get('/health', (req, res) => res.send('ok'));\n",
        );

        let db = Database::open_in_memory().unwrap();
        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(initial.mapper_errors.is_empty());
        assert!(
            db.list_features(Some(FeatureKind::Route), None, None, 100)
                .unwrap()
                .iter()
                .any(|f| f.entry_route.as_deref() == Some("GET /health"))
        );

        let server_js = root.join("src/server.js");
        std::fs::set_permissions(&server_js, std::fs::Permissions::from_mode(0o000)).unwrap();

        struct Restore(std::path::PathBuf);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o644));
            }
        }
        let _guard = Restore(server_js.clone());

        if std::fs::File::open(&server_js).is_ok() {
            return;
        }

        let after = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            after.mapper_errors.iter().any(|e| e.starts_with("js:")),
            "unreadable Express source must record a js mapper read error: {:?}",
            after.mapper_errors
        );
        assert_eq!(after.stats.removed, 0);
        assert!(
            db.list_features(Some(FeatureKind::Route), None, None, 100)
                .unwrap()
                .iter()
                .any(|f| f.entry_route.as_deref() == Some("GET /health")),
            "existing Express route must survive an unreadable source read"
        );
    }

    #[test]
    fn incomplete_pass_preserves_bounded_php_source_group_without_breaching_cap() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "ext/demo/config.m4", "PHP_NEW_EXTENSION(demo)\n");
        for i in 1..=40 {
            write(
                root,
                &format!("ext/demo/s_{i:02}.c"),
                &format!("PHP_FUNCTION(fn_{i:02}) {{}}\n"),
            );
        }
        // Also make the repo a Laravel app so a controller overflow can trigger
        // an incomplete php pass on remap.
        write(root, "artisan", "#!/usr/bin/env php\n");
        write(
            root,
            "composer.json",
            r#"{"name":"acme/app","require":{"laravel/framework":"^11.0"}}"#,
        );

        let db = Database::open_in_memory().unwrap();
        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            initial.mapper_errors.is_empty(),
            "{:?}",
            initial.mapper_errors
        );
        let group_before = db
            .list_features(None, Some(Language::Php), Some("source-group"), 20)
            .unwrap()
            .into_iter()
            .find(|f| f.entry_path == "ext/demo")
            .expect("initial 40-file source group");
        assert_eq!(
            group_before
                .files
                .iter()
                .filter(|f| f.role == FeatureFileRole::Owned)
                .count(),
            40
        );

        // Add a 41st file in ext/demo AND overflow the controllers to make php incomplete.
        write(root, "ext/demo/s_00.c", "PHP_FUNCTION(fn_00) {}\n");
        write_controller_overflow(root);

        let after = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            after.reached_limits.iter().any(|e| e.starts_with("php:")),
            "expected php limit, got {:?}",
            after.reached_limits
        );
        let groups_after = db
            .list_features(None, Some(Language::Php), Some("source-group"), 50)
            .unwrap();
        assert_eq!(
            groups_after.len(),
            1,
            "incomplete pass must preserve the existing partition set without inserting duplicate overlapping partitions: {groups_after:?}"
        );
        let owned_after: Vec<String> = groups_after[0]
            .files
            .iter()
            .filter(|f| f.role == FeatureFileRole::Owned)
            .map(|f| f.path.clone())
            .collect();
        let owned_before: Vec<String> = group_before
            .files
            .iter()
            .filter(|f| f.role == FeatureFileRole::Owned)
            .map(|f| f.path.clone())
            .collect();
        assert_eq!(
            owned_after, owned_before,
            "preserved partition must keep exact original 40-file membership"
        );
        let mut unique_owned = BTreeSet::new();
        for g in &groups_after {
            let owned_count = g
                .files
                .iter()
                .filter(|f| f.role == FeatureFileRole::Owned)
                .count();
            assert!(
                owned_count <= 40,
                "source group `{}` breached 40-file cap with {owned_count} owned files",
                g.title
            );
            for f in g.files.iter().filter(|f| f.role == FeatureFileRole::Owned) {
                assert!(
                    unique_owned.insert(f.path.clone()),
                    "duplicate ownership of {} across source groups",
                    f.path
                );
            }
        }

        // Also verify the complementary case: when `php` itself succeeds cleanly while
        // an unrelated mapper errors, the fresh 2-group partition set replaces the old
        // 1-group partition cleanly with all 41 files uniquely owned and <= 40 per group.
        std::fs::remove_dir_all(root.join("app/Http/Controllers")).unwrap();
        // A truncated Express route walk makes the unrelated js mapper partial.
        write(
            root,
            "package.json",
            r#"{"name":"svc","dependencies":{"express":"^4.19.0"}}"#,
        );
        let noise_dir = root.join("a_noise");
        std::fs::create_dir_all(&noise_dir).unwrap();
        for i in 0..10_005 {
            std::fs::write(noise_dir.join(format!("f_{i:05}.js")), "").unwrap();
        }
        let after_other_err = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            !after_other_err
                .reached_limits
                .iter()
                .any(|e| e.starts_with("php:")),
            "php should be clean: {:?}",
            after_other_err.reached_limits
        );
        assert!(
            after_other_err
                .reached_limits
                .iter()
                .any(|e| e.starts_with("js:")),
            "js limit should trigger incomplete GC path: {:?}",
            after_other_err.reached_limits
        );
        let repartitioned = db
            .list_features(None, Some(Language::Php), Some("source-group"), 50)
            .unwrap();
        assert_eq!(
            repartitioned.len(),
            2,
            "clean php repartition during unrelated mapper error must drop superseded partition: {repartitioned:?}"
        );
        let mut unique_repart = BTreeSet::new();
        for g in &repartitioned {
            let owned_count = g
                .files
                .iter()
                .filter(|f| f.role == FeatureFileRole::Owned)
                .count();
            assert!(
                owned_count <= 40,
                "partition `{}` breached 40-file cap",
                g.title
            );
            for f in g.files.iter().filter(|f| f.role == FeatureFileRole::Owned) {
                assert!(
                    unique_repart.insert(f.path.clone()),
                    "duplicate ownership of {} across repartitioned source groups",
                    f.path
                );
            }
        }
        assert_eq!(
            unique_repart.len(),
            41,
            "all 41 files must be uniquely owned across the 2 replacement partitions"
        );
    }

    #[test]
    fn excluded_old_php_source_group_members_accept_allowed_replacement_on_incomplete_pass() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "ext/demo/config.m4", "PHP_NEW_EXTENSION(demo)\n");
        write(root, "ext/demo/old.c", "PHP_FUNCTION(old_fn) {}\n");
        write(root, "artisan", "#!/usr/bin/env php\n");
        write(
            root,
            "composer.json",
            r#"{"name":"acme/app","require":{"laravel/framework":"^11.0"}}"#,
        );

        let db = Database::open_in_memory().unwrap();
        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(initial.mapper_errors.is_empty());

        // Exclude every old member while adding an allowed replacement during an incomplete php pass.
        write(root, "ext/demo/new.c", "PHP_FUNCTION(new_fn) {}\n");
        write_controller_overflow(root);
        let after = map_features_detailed(root, &db, &["ext/demo/old.c".to_string()]).unwrap();
        assert!(after.reached_limits.iter().any(|e| e.starts_with("php:")));

        let groups = db
            .list_features(None, Some(Language::Php), Some("source-group"), 20)
            .unwrap();
        assert_eq!(groups.len(), 1, "{groups:?}");
        let owned: Vec<&str> = groups[0]
            .files
            .iter()
            .filter(|f| f.role == FeatureFileRole::Owned)
            .map(|f| f.path.as_str())
            .collect();
        assert_eq!(
            owned,
            vec!["ext/demo/new.c"],
            "replacement source must not be overwritten with empty ownership"
        );
        let api_syms: Vec<&str> = groups[0]
            .entrypoints
            .iter()
            .map(|e| e.symbol.as_str())
            .collect();
        assert_eq!(
            api_syms,
            vec!["new_fn"],
            "replacement entrypoints must not be wiped to empty"
        );
    }

    #[test]
    fn legacy_unnormalized_paths_obey_exclusions_during_partial_retention() {
        use codesage_protocol::{FeatureConfidence, FeatureEntrypoint, FileInfo};

        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "package.json",
            r#"{"name":"svc","dependencies":{"express":"^4.19.0"}}"#,
        );
        write(
            root,
            "src/server.js",
            "const express = require('express');\nconst app = express();\napp.get('/health', (req, res) => res.send('ok'));\n",
        );
        let noise_dir = root.join("a_noise");
        std::fs::create_dir_all(&noise_dir).unwrap();
        for i in 0..10_005 {
            std::fs::write(noise_dir.join(format!("f_{i:05}.js")), "").unwrap();
        }

        write(root, "sub/main.c", "int helper;\n");
        let db = Database::open_in_memory().unwrap();
        // Seed a legacy row whose entry_path uses `sub/../hidden.c`, plus a second
        // retained feature owning `sub/../hidden.c` with a ProcessExec boundary.
        let fid = db
            .upsert_file(&FileInfo {
                path: "sub/../hidden.c".to_string(),
                language: Language::C,
                content_hash: "legacy".to_string(),
                is_test: false,
            })
            .unwrap();
        db.replace_file_trust_boundaries(fid, &[TrustBoundary::ProcessExec])
            .unwrap();

        let legacy_entry_record = FeatureRecord {
            feature_id: "feat_legacyentry00001".to_string(),
            title: "Legacy hidden".to_string(),
            summary: "legacy".to_string(),
            kind: FeatureKind::CliCommand,
            source: "cmake-bin".to_string(),
            confidence: FeatureConfidence::High,
            entry_path: "sub/../hidden.c".to_string(),
            entry_symbol: Some("main".to_string()),
            entrypoints: vec![],
            entry_route: None,
            entry_command: Some("legacy".to_string()),
            test_command: None,
            language: Language::C,
            tags: vec!["c".to_string()],
            trust_boundaries: vec![TrustBoundary::ProcessExec],
            files: vec![FeatureFileRef {
                path: "sub/../hidden.c".to_string(),
                role: FeatureFileRole::Entry,
                reason: Some("entrypoint".to_string()),
            }],
        };
        let legacy_member_record = FeatureRecord {
            feature_id: "feat_legacymember0001".to_string(),
            title: "Retained app".to_string(),
            summary: "retained".to_string(),
            kind: FeatureKind::CliCommand,
            source: "cmake-bin".to_string(),
            confidence: FeatureConfidence::High,
            entry_path: "sub/main.c".to_string(),
            entry_symbol: Some("main".to_string()),
            entrypoints: vec![FeatureEntrypoint {
                path: "sub/../hidden.c".to_string(),
                symbol: "hidden_api".to_string(),
            }],
            entry_route: None,
            entry_command: Some("app".to_string()),
            test_command: None,
            language: Language::C,
            tags: vec!["c".to_string()],
            trust_boundaries: vec![TrustBoundary::ProcessExec],
            files: vec![
                FeatureFileRef {
                    path: "sub/main.c".to_string(),
                    role: FeatureFileRole::Entry,
                    reason: Some("entrypoint".to_string()),
                },
                FeatureFileRef {
                    path: "sub/../hidden.c".to_string(),
                    role: FeatureFileRole::Owned,
                    reason: Some("target source".to_string()),
                },
            ],
        };
        db.upsert_feature(&legacy_entry_record).unwrap();
        db.upsert_feature(&legacy_member_record).unwrap();

        let partial = map_features_detailed(root, &db, &["hidden.c".to_string()]).unwrap();
        assert!(
            !partial.reached_limits.is_empty(),
            "precondition: pass must be partial"
        );
        assert!(
            db.load_feature("feat_legacyentry00001").unwrap().is_none(),
            "legacy feature anchored at sub/../hidden.c must be deleted when hidden.c is excluded"
        );
        let retained = db
            .load_feature("feat_legacymember0001")
            .unwrap()
            .expect("retained feature anchored at sub/main.c must survive");
        assert!(
            retained.files.iter().all(|f| f.path != "sub/../hidden.c"),
            "legacy member sub/../hidden.c must be pruned: {:?}",
            retained.files
        );
        assert!(
            retained.entrypoints.is_empty(),
            "legacy entrypoint at sub/../hidden.c must be pruned: {:?}",
            retained.entrypoints
        );
        assert!(
            !retained
                .trust_boundaries
                .contains(&TrustBoundary::ProcessExec),
            "trust boundary from pruned legacy member must be refreshed away"
        );
    }

    #[test]
    fn oversized_and_invalid_utf8_php_api_and_pyproject_inputs_are_skipped() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "config.m4", "PHP_NEW_EXTENSION(demo, demo.c)\n");
        write(
            root,
            "php_demo.h",
            "extern zend_module_entry demo_module_entry;\n",
        );
        write(root, "demo.c", "PHP_FUNCTION(demo_ping) {}\n");
        write(
            root,
            "pyproject.toml",
            "[project]\nname = \"demo\"\n[project.scripts]\nmycli = \"pkg.cli:main\"\n",
        );
        write(root, "pkg/cli.py", "def main():\n    pass\n");

        let db = Database::open_in_memory().unwrap();
        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            initial.mapper_errors.is_empty(),
            "{:?}",
            initial.mapper_errors
        );
        assert!(
            db.list_features(None, Some(Language::Php), None, 100)
                .unwrap()
                .iter()
                .any(|f| f.entry_symbol.as_deref() == Some("demo_ping"))
        );
        assert!(
            db.list_features(
                Some(FeatureKind::CliCommand),
                Some(Language::Python),
                None,
                100
            )
            .unwrap()
            .iter()
            .any(|f| f.entry_command.as_deref() == Some("mycli"))
        );

        // Corrupt both demo.c (invalid UTF-8) and pyproject.toml (> 1 MB).
        std::fs::write(root.join("demo.c"), b"PHP_FUNCTION(demo_ping) \xff\xfe").unwrap();
        write(
            root,
            "pyproject.toml",
            &format!("[project]\n# {}\n", "x".repeat(1_000_050)),
        );

        let after = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            after.mapper_errors.is_empty(),
            "size and encoding limits must not mark a mapper partial: {:?}",
            after.mapper_errors
        );
        assert!(
            !db.list_features(None, Some(Language::Php), None, 100)
                .unwrap()
                .iter()
                .any(|f| f.entry_symbol.as_deref() == Some("demo_ping")),
            "skipped C source must not keep its PHP API feature"
        );
        assert!(
            !db.list_features(
                Some(FeatureKind::CliCommand),
                Some(Language::Python),
                None,
                100
            )
            .unwrap()
            .iter()
            .any(|f| f.entry_command.as_deref() == Some("mycli")),
            "skipped pyproject.toml must not keep its CLI script feature"
        );
        assert!(after.stats.removed >= 2, "{:?}", after.stats);
    }

    #[test]
    fn invalid_utf8_ignore_file_preserves_prior_hidden_express_route() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, ".ignore", "!.hidden_api/\n");
        write(
            root,
            "package.json",
            r#"{"name":"svc","dependencies":{"express":"^4.19.0"}}"#,
        );
        write(
            root,
            ".hidden_api/server.js",
            "const express = require('express');\nconst app = express();\napp.get('/secret-health', (req, res) => res.send('ok'));\n",
        );

        let db = Database::open_in_memory().unwrap();
        let initial = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            initial.mapper_errors.is_empty(),
            "{:?}",
            initial.mapper_errors
        );
        assert!(
            db.list_features(Some(FeatureKind::Route), None, None, 100)
                .unwrap()
                .iter()
                .any(|f| f.entry_route.as_deref() == Some("GET /secret-health"))
        );

        // Corrupt .ignore with invalid UTF-8 bytes so the hidden route dir disappears.
        std::fs::write(root.join(".ignore"), b"\xff\xfe\n").unwrap();
        let after = map_features_detailed(root, &db, &[]).unwrap();
        assert!(
            !after.mapper_errors.is_empty(),
            "invalid UTF-8 .ignore must surface as a walk error"
        );
        assert_eq!(after.stats.removed, 0);
        assert!(
            db.list_features(Some(FeatureKind::Route), None, None, 100)
                .unwrap()
                .iter()
                .any(|f| f.entry_route.as_deref() == Some("GET /secret-health")),
            "prior Express route admitted by .ignore must survive invalid UTF-8 .ignore"
        );
    }

    #[test]
    fn already_empty_stored_php_source_group_accepts_allowed_replacement_on_incomplete_pass() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "ext/demo/config.m4", "PHP_NEW_EXTENSION(demo)\n");
        write(root, "ext/demo/new.c", "PHP_FUNCTION(new_fn) {}\n");
        write(root, "artisan", "#!/usr/bin/env php\n");
        write(
            root,
            "composer.json",
            r#"{"name":"acme/app","require":{"laravel/framework":"^11.0"}}"#,
        );
        write_controller_overflow(root);

        let db = Database::open_in_memory().unwrap();
        // Seed an already-empty stored php-ext-source-group matching the same feature_id
        // (as an earlier commit could persist after exclusions emptied it).
        let empty_group_id =
            feature_id::build(FeatureKind::Library, "php-ext-source-group", "ext/demo", "");
        db.upsert_feature(&FeatureRecord {
            feature_id: empty_group_id.clone(),
            title: "PHP sources `ext/demo`".to_string(),
            summary: "empty legacy group".to_string(),
            kind: FeatureKind::Library,
            source: "php-ext-source-group".to_string(),
            confidence: codesage_protocol::FeatureConfidence::Low,
            entry_path: "ext/demo".to_string(),
            entry_symbol: None,
            entrypoints: vec![],
            entry_route: None,
            entry_command: None,
            test_command: None,
            language: Language::Php,
            tags: vec![
                "php".to_string(),
                "php-src".to_string(),
                "source-group".to_string(),
            ],
            trust_boundaries: vec![],
            files: vec![FeatureFileRef {
                path: "ext/demo/config.m4".to_string(),
                role: FeatureFileRole::Context,
                reason: Some("extension build config".to_string()),
            }],
        })
        .unwrap();

        let outcome = map_features_detailed(root, &db, &[]).unwrap();
        assert!(outcome.reached_limits.iter().any(|e| e.starts_with("php:")));
        let group = db
            .load_feature(&empty_group_id)
            .unwrap()
            .expect("empty stored PHP source group must accept fresh allowed replacement");
        let owned: Vec<&str> = group
            .files
            .iter()
            .filter(|f| f.role == FeatureFileRole::Owned)
            .map(|f| f.path.as_str())
            .collect();
        assert_eq!(owned, vec!["ext/demo/new.c"]);
        let syms: Vec<&str> = group
            .entrypoints
            .iter()
            .map(|e| e.symbol.as_str())
            .collect();
        assert_eq!(syms, vec!["new_fn"]);
    }

    #[test]
    fn large_laravel_migration_and_test_dirs_keep_the_php_pass_complete() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "artisan", "#!/usr/bin/env php\n");
        write(
            root,
            "composer.json",
            r#"{"name":"acme/app","require":{"laravel/framework":"^11.0"}}"#,
        );
        for i in 0..=600 {
            write(
                root,
                &format!("database/migrations/m_{i:04}.php"),
                "<?php return new class {};\n",
            );
            write(root, &format!("tests/Feature/F{i:04}Test.php"), "<?php\n");
        }

        let db = Database::open_in_memory().unwrap();
        for pass in 0..2 {
            let outcome = map_features_detailed(root, &db, &[]).unwrap();
            assert!(
                outcome.mapper_errors.is_empty(),
                "pass {pass}: grouped Laravel directories past their membership cap must not make the pass partial: {:?}",
                outcome.mapper_errors
            );
        }
        let php = db
            .list_features(None, Some(Language::Php), None, 100)
            .unwrap();
        for (label, group) in [
            (
                "migrations",
                php.iter().find(|f| f.source == "laravel-migration"),
            ),
            (
                "tests/Feature",
                php.iter().find(|f| f.entry_path == "tests/Feature"),
            ),
        ] {
            let group = group.unwrap_or_else(|| panic!("{label} group missing: {php:?}"));
            assert!(
                group.summary.contains("(500 files)"),
                "{label} file count must stop at the 500 cap: {}",
                group.summary
            );
            assert_eq!(
                group
                    .files
                    .iter()
                    .filter(|f| f.role == FeatureFileRole::Owned)
                    .count(),
                50,
                "{label} must own the first 50 files"
            );
        }
    }

    #[test]
    fn lossless_stored_path_resolution_preserves_whitespace_while_normalizing_dotdot() {
        let dir = tempdir().unwrap();
        let excludes = build_exclude_set(&["main.c".to_string()]).unwrap();
        let ctx = MapperContext::with_excludes(dir.path(), Some(&excludes));
        assert_eq!(
            resolve_stored_rel_path(" main.c").as_deref(),
            Some(" main.c")
        );
        assert_eq!(
            resolve_stored_rel_path("sub/../main.c").as_deref(),
            Some("main.c")
        );
        assert!(
            path_allowed_including_resolved(&ctx, " main.c"),
            "excluding `main.c` must not drop distinct leading-space entry ` main.c`"
        );
        assert!(
            !path_allowed_including_resolved(&ctx, "sub/../main.c"),
            "excluding `main.c` must still drop legacy `sub/../main.c`"
        );
    }

    #[test]
    fn legacy_member_boundary_refresh_resolves_canonical_file_key() {
        use codesage_protocol::{FeatureConfidence, FileInfo};

        let db = Database::open_in_memory().unwrap();
        let vis_id = db
            .upsert_file(&FileInfo {
                path: "visible.c".to_string(),
                language: Language::C,
                content_hash: "vis".to_string(),
                is_test: false,
            })
            .unwrap();
        db.replace_file_trust_boundaries(vis_id, &[TrustBoundary::Network])
            .unwrap();
        let hid_id = db
            .upsert_file(&FileInfo {
                path: "hidden.c".to_string(),
                language: Language::C,
                content_hash: "hid".to_string(),
                is_test: false,
            })
            .unwrap();
        db.replace_file_trust_boundaries(hid_id, &[TrustBoundary::ProcessExec])
            .unwrap();

        let dir = tempdir().unwrap();
        let excludes = build_exclude_set(&["hidden.c".to_string()]).unwrap();
        let ctx = MapperContext::with_excludes(dir.path(), Some(&excludes));

        let mut record = FeatureRecord {
            feature_id: "feat_legacyrefresh0001".to_string(),
            title: "Legacy app".to_string(),
            summary: "legacy".to_string(),
            kind: FeatureKind::CliCommand,
            source: "cmake-bin".to_string(),
            confidence: FeatureConfidence::High,
            entry_path: "sub/../visible.c".to_string(),
            entry_symbol: Some("main".to_string()),
            entrypoints: vec![],
            entry_route: None,
            entry_command: Some("app".to_string()),
            test_command: None,
            language: Language::C,
            tags: vec!["c".to_string()],
            trust_boundaries: vec![TrustBoundary::Network, TrustBoundary::ProcessExec],
            files: vec![
                FeatureFileRef {
                    path: "sub/../visible.c".to_string(),
                    role: FeatureFileRole::Entry,
                    reason: Some("entrypoint".to_string()),
                },
                FeatureFileRef {
                    path: "sub/../hidden.c".to_string(),
                    role: FeatureFileRole::Owned,
                    reason: Some("target source".to_string()),
                },
            ],
        };

        retain_allowed_files_and_refresh_boundaries(&db, &mut record, |p| {
            path_allowed_including_resolved(&ctx, p)
        })
        .unwrap();

        let remaining_paths: Vec<&str> = record.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(remaining_paths, vec!["sub/../visible.c"]);
        assert_eq!(
            record.trust_boundaries,
            vec![TrustBoundary::Network],
            "refresh must resolve `sub/../visible.c` to `visible.c` so surviving boundaries are not dropped"
        );
    }

    #[test]
    fn incomplete_upgrade_pass_replaces_legacy_unnormalized_feature_instead_of_duplicating() {
        use codesage_protocol::FeatureConfidence;

        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "module/CMakeLists.txt",
            "add_executable(app ../main.c)\n",
        );
        write(root, "main.c", "int main(void) { return 0; }\n");
        // Trigger an incomplete top-level walk so nearby-test discovery is skipped
        // and partial retention runs.
        std::fs::create_dir_all(root.join("broken")).unwrap();
        std::fs::write(root.join("broken/.ignore"), b"\xff\xfe\n").unwrap();

        let db = Database::open_in_memory().unwrap();
        let legacy_a =
            feature_id::build(FeatureKind::CliCommand, "cmake-bin", "a/../main.c", "app");
        let legacy_b =
            feature_id::build(FeatureKind::CliCommand, "cmake-bin", "b/../main.c", "app");
        for (fid, legacy_entry, test_path, boundary) in [
            (
                &legacy_a,
                "a/../main.c",
                "tests/test_a.c",
                TrustBoundary::ProcessExec,
            ),
            (
                &legacy_b,
                "b/../main.c",
                "tests/test_b.c",
                TrustBoundary::Network,
            ),
        ] {
            db.upsert_feature(&FeatureRecord {
                feature_id: fid.clone(),
                title: "C binary `app`".to_string(),
                summary: "legacy".to_string(),
                kind: FeatureKind::CliCommand,
                source: "cmake-bin".to_string(),
                confidence: FeatureConfidence::High,
                entry_path: legacy_entry.to_string(),
                entry_symbol: Some("main".to_string()),
                entrypoints: vec![],
                entry_route: None,
                entry_command: Some("app".to_string()),
                test_command: None,
                language: Language::C,
                tags: vec!["c".to_string(), "cli".to_string()],
                trust_boundaries: vec![boundary],
                files: vec![
                    FeatureFileRef {
                        path: legacy_entry.to_string(),
                        role: FeatureFileRole::Entry,
                        reason: Some("entrypoint".to_string()),
                    },
                    FeatureFileRef {
                        path: test_path.to_string(),
                        role: FeatureFileRole::Test,
                        reason: Some("convention".to_string()),
                    },
                    FeatureFileRef {
                        path: "tests/excluded_test.c".to_string(),
                        role: FeatureFileRole::Test,
                        reason: Some("convention".to_string()),
                    },
                ],
            })
            .unwrap();
        }

        let outcome =
            map_features_detailed(root, &db, &["tests/excluded_test.c".to_string()]).unwrap();
        assert!(
            outcome.mapper_errors.iter().any(|e| e.starts_with("walk:")),
            "invalid UTF-8 .ignore must trigger incomplete walk path: {:?}",
            outcome.mapper_errors
        );

        let cmake_bins: Vec<FeatureRecord> = db
            .list_features(Some(FeatureKind::CliCommand), Some(Language::C), None, 20)
            .unwrap()
            .into_iter()
            .filter(|f| f.source == "cmake-bin")
            .collect();
        assert_eq!(
            cmake_bins.len(),
            1,
            "canonical `main.c` must supersede both legacy rows without duplicating: {cmake_bins:?}"
        );
        assert_eq!(cmake_bins[0].entry_path, "main.c");
        assert_ne!(cmake_bins[0].feature_id, legacy_a);
        assert_ne!(cmake_bins[0].feature_id, legacy_b);
        assert!(db.load_feature(&legacy_a).unwrap().is_none());
        assert!(db.load_feature(&legacy_b).unwrap().is_none());
        let test_paths: Vec<&str> = cmake_bins[0]
            .files
            .iter()
            .filter(|f| f.role == FeatureFileRole::Test)
            .map(|f| f.path.as_str())
            .collect();
        assert_eq!(
            test_paths,
            vec!["tests/test_a.c", "tests/test_b.c"],
            "upgraded canonical feature must merge allowed tests from ALL superseded legacy rows and drop excluded tests"
        );
        let merged_boundaries: BTreeSet<TrustBoundary> =
            cmake_bins[0].trust_boundaries.iter().copied().collect();
        assert_eq!(
            merged_boundaries,
            BTreeSet::from([TrustBoundary::Network, TrustBoundary::ProcessExec]),
            "upgraded canonical feature must carry the union of distinct boundaries from all superseded legacy rows"
        );
        assert!(
            !cmake_bins[0].files.iter().any(|f| f.path.contains("/../")),
            "upgraded canonical feature must not re-inject unnormalized legacy entry paths"
        );
    }

    #[test]
    fn canonical_upgrade_under_walk_incomplete_preserves_or_drops_legacy_boundaries_by_exclusion() {
        use codesage_protocol::FeatureConfidence;

        let dir = tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "composer.json",
            r#"{"name":"acme/cli","bin":["bin/./tool.php"]}"#,
        );
        write(root, "bin/tool.php", "<?php echo 'ok';\n");
        // Trigger walk_incomplete without touching PhpMapper (which does not walk broken/).
        std::fs::create_dir_all(root.join("broken")).unwrap();
        std::fs::write(root.join("broken/.ignore"), b"\xff\xfe\n").unwrap();

        let legacy_id = feature_id::build(
            FeatureKind::CliCommand,
            "composer-bin",
            "bin/./tool.php",
            "tool",
        );

        // Outcome 1: no prior entry/owned file excluded -> legacy trust boundaries survive.
        let db_keep = Database::open_in_memory().unwrap();
        db_keep
            .upsert_feature(&FeatureRecord {
                feature_id: legacy_id.clone(),
                title: "Composer bin `tool`".to_string(),
                summary: "legacy".to_string(),
                kind: FeatureKind::CliCommand,
                source: "composer-bin".to_string(),
                confidence: FeatureConfidence::High,
                entry_path: "bin/./tool.php".to_string(),
                entry_symbol: None,
                entrypoints: vec![],
                entry_route: None,
                entry_command: Some("tool".to_string()),
                test_command: None,
                language: Language::Php,
                tags: vec!["php".to_string(), "cli".to_string()],
                trust_boundaries: vec![TrustBoundary::ProcessExec],
                files: vec![FeatureFileRef {
                    path: "bin/./tool.php".to_string(),
                    role: FeatureFileRole::Entry,
                    reason: Some("entrypoint".to_string()),
                }],
            })
            .unwrap();
        let out_keep = map_features_detailed(root, &db_keep, &[]).unwrap();
        assert!(
            out_keep
                .mapper_errors
                .iter()
                .any(|e| e.starts_with("walk:"))
        );
        assert!(
            !out_keep.mapper_errors.iter().any(|e| e.starts_with("php:")),
            "php mapper itself should complete cleanly: {:?}",
            out_keep.mapper_errors
        );
        let bins_keep: Vec<FeatureRecord> = db_keep
            .list_features(Some(FeatureKind::CliCommand), Some(Language::Php), None, 20)
            .unwrap();
        assert_eq!(bins_keep.len(), 1);
        assert_eq!(bins_keep[0].entry_path, "bin/tool.php");
        assert_eq!(
            bins_keep[0].trust_boundaries,
            vec![TrustBoundary::ProcessExec],
            "canonical upgrade under walk_incomplete must carry forward legacy boundaries when no prior owned file was excluded"
        );

        // Repeat the identical incomplete pass: same-ID refresh must still keep ProcessExec.
        let out_keep_second = map_features_detailed(root, &db_keep, &[]).unwrap();
        assert!(
            out_keep_second
                .mapper_errors
                .iter()
                .any(|e| e.starts_with("walk:"))
        );
        let bins_keep_second: Vec<FeatureRecord> = db_keep
            .list_features(Some(FeatureKind::CliCommand), Some(Language::Php), None, 20)
            .unwrap();
        assert_eq!(bins_keep_second.len(), 1);
        assert_eq!(
            bins_keep_second[0].trust_boundaries,
            vec![TrustBoundary::ProcessExec],
            "repeated incomplete walks must continue preserving eligible boundaries on the canonical row"
        );

        // Outcome 2: a prior owned file was excluded -> legacy boundaries must NOT be carried forward.
        let db_drop = Database::open_in_memory().unwrap();
        db_drop
            .upsert_feature(&FeatureRecord {
                feature_id: legacy_id,
                title: "Composer bin `tool`".to_string(),
                summary: "legacy".to_string(),
                kind: FeatureKind::CliCommand,
                source: "composer-bin".to_string(),
                confidence: FeatureConfidence::High,
                entry_path: "bin/./tool.php".to_string(),
                entry_symbol: None,
                entrypoints: vec![],
                entry_route: None,
                entry_command: Some("tool".to_string()),
                test_command: None,
                language: Language::Php,
                tags: vec!["php".to_string(), "cli".to_string()],
                trust_boundaries: vec![TrustBoundary::ProcessExec],
                files: vec![
                    FeatureFileRef {
                        path: "bin/./tool.php".to_string(),
                        role: FeatureFileRole::Entry,
                        reason: Some("entrypoint".to_string()),
                    },
                    FeatureFileRef {
                        path: "bin/./secret.php".to_string(),
                        role: FeatureFileRole::Owned,
                        reason: Some("helper".to_string()),
                    },
                ],
            })
            .unwrap();
        let out_drop =
            map_features_detailed(root, &db_drop, &["bin/secret.php".to_string()]).unwrap();
        assert!(
            out_drop
                .mapper_errors
                .iter()
                .any(|e| e.starts_with("walk:"))
        );
        let bins_drop: Vec<FeatureRecord> = db_drop
            .list_features(Some(FeatureKind::CliCommand), Some(Language::Php), None, 20)
            .unwrap();
        assert_eq!(bins_drop.len(), 1);
        assert_eq!(bins_drop[0].entry_path, "bin/tool.php");
        assert!(
            bins_drop[0].trust_boundaries.is_empty(),
            "canonical upgrade must not carry forward legacy boundaries when a prior owned file was excluded: {:?}",
            bins_drop[0].trust_boundaries
        );
    }

    #[test]
    fn excluded_invalid_composer_json_completes_cleanly_and_allows_stale_gc() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        write(root, "src/main.rs", "fn main() {}\n");
        write(
            root,
            "Cargo.toml",
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\n",
        );
        std::fs::write(root.join("composer.json"), b"\xff\xfe invalid utf8").unwrap();

        let db = Database::open_in_memory().unwrap();
        // Seed a stale feature that should be garbage-collected on a clean pass.
        db.upsert_feature(&FeatureRecord {
            feature_id: "feat_stalerow00000001".to_string(),
            title: "Stale".to_string(),
            summary: "stale".to_string(),
            kind: FeatureKind::Library,
            source: "php-ext".to_string(),
            confidence: codesage_protocol::FeatureConfidence::High,
            entry_path: "ext/removed/config.m4".to_string(),
            entry_symbol: None,
            entrypoints: vec![],
            entry_route: None,
            entry_command: None,
            test_command: None,
            language: Language::Php,
            tags: vec![],
            trust_boundaries: vec![],
            files: vec![],
        })
        .unwrap();

        let outcome = map_features_detailed(root, &db, &["composer.json".to_string()]).unwrap();
        assert!(
            outcome.mapper_errors.is_empty(),
            "excluded invalid composer.json must not mark php incomplete: {:?}",
            outcome.mapper_errors
        );
        assert!(
            db.load_feature("feat_stalerow00000001").unwrap().is_none(),
            "clean pass with excluded invalid composer.json must still run stale-feature GC"
        );
    }

    #[test]
    fn unseeded_retained_row_preserves_boundaries_when_only_test_or_context_is_excluded() {
        use codesage_protocol::{FeatureConfidence, FileInfo};

        let dir = tempdir().unwrap();
        let root = dir.path();
        // Trigger an incomplete walk so unseeded stored rows enter retention.
        std::fs::create_dir_all(root.join("broken")).unwrap();
        std::fs::write(root.join("broken/.ignore"), b"\xff\xfe\n").unwrap();

        let db = Database::open_in_memory().unwrap();
        // Index `owned_keep.c` with Network; omit `entry.c` from file_trust_boundaries
        // so preserving stored `ProcessExec` can be distinguished from a fresh DB refresh.
        let keep_fid = db
            .upsert_file(&FileInfo {
                path: "owned_keep.c".to_string(),
                language: Language::C,
                content_hash: "keep".to_string(),
                is_test: false,
            })
            .unwrap();
        db.replace_file_trust_boundaries(keep_fid, &[TrustBoundary::Network])
            .unwrap();

        let row_test_only = FeatureRecord {
            feature_id: "feat_unseededtest0001".to_string(),
            title: "Unseeded Test Only".to_string(),
            summary: "retained".to_string(),
            kind: FeatureKind::CliCommand,
            source: "cmake-bin".to_string(),
            confidence: FeatureConfidence::High,
            entry_path: "entry.c".to_string(),
            entry_symbol: Some("main".to_string()),
            entrypoints: vec![],
            entry_route: None,
            entry_command: Some("tool_a".to_string()),
            test_command: None,
            language: Language::C,
            tags: vec!["c".to_string()],
            trust_boundaries: vec![TrustBoundary::ProcessExec],
            files: vec![
                FeatureFileRef {
                    path: "entry.c".to_string(),
                    role: FeatureFileRole::Entry,
                    reason: Some("entrypoint".to_string()),
                },
                FeatureFileRef {
                    path: "tests/drop_me.c".to_string(),
                    role: FeatureFileRole::Test,
                    reason: Some("convention".to_string()),
                },
                FeatureFileRef {
                    path: "docs/drop_ctx.md".to_string(),
                    role: FeatureFileRole::Context,
                    reason: Some("context".to_string()),
                },
            ],
        };
        let row_owned_drop = FeatureRecord {
            feature_id: "feat_unseededown00001".to_string(),
            title: "Unseeded Owned Drop".to_string(),
            summary: "retained".to_string(),
            kind: FeatureKind::CliCommand,
            source: "cmake-bin".to_string(),
            confidence: FeatureConfidence::High,
            entry_path: "entry_b.c".to_string(),
            entry_symbol: Some("main".to_string()),
            entrypoints: vec![],
            entry_route: None,
            entry_command: Some("tool_b".to_string()),
            test_command: None,
            language: Language::C,
            tags: vec!["c".to_string()],
            trust_boundaries: vec![TrustBoundary::Network, TrustBoundary::ProcessExec],
            files: vec![
                FeatureFileRef {
                    path: "entry_b.c".to_string(),
                    role: FeatureFileRole::Entry,
                    reason: Some("entrypoint".to_string()),
                },
                FeatureFileRef {
                    path: "owned_keep.c".to_string(),
                    role: FeatureFileRole::Owned,
                    reason: Some("source".to_string()),
                },
                FeatureFileRef {
                    path: "owned_drop.c".to_string(),
                    role: FeatureFileRole::Owned,
                    reason: Some("source".to_string()),
                },
            ],
        };
        db.upsert_feature(&row_test_only).unwrap();
        db.upsert_feature(&row_owned_drop).unwrap();

        let outcome = map_features_detailed(
            root,
            &db,
            &[
                "tests/drop_me.c".to_string(),
                "docs/drop_ctx.md".to_string(),
                "owned_drop.c".to_string(),
            ],
        )
        .unwrap();
        assert!(outcome.mapper_errors.iter().any(|e| e.starts_with("walk:")));

        let retained_test_only = db
            .load_feature("feat_unseededtest0001")
            .unwrap()
            .expect("retained row must survive");
        let remaining_a: Vec<&str> = retained_test_only
            .files
            .iter()
            .map(|f| f.path.as_str())
            .collect();
        assert_eq!(remaining_a, vec!["entry.c"]);
        assert_eq!(
            retained_test_only.trust_boundaries,
            vec![TrustBoundary::ProcessExec],
            "excluding only Test/Context files must preserve stored boundaries on an unseeded retained row"
        );

        let retained_owned_drop = db
            .load_feature("feat_unseededown00001")
            .unwrap()
            .expect("retained row must survive");
        let remaining_b: Vec<&str> = retained_owned_drop
            .files
            .iter()
            .map(|f| f.path.as_str())
            .collect();
        assert_eq!(remaining_b, vec!["entry_b.c", "owned_keep.c"]);
        assert_eq!(
            retained_owned_drop.trust_boundaries,
            vec![TrustBoundary::Network],
            "excluding an Owned file must refresh boundaries from surviving allowed files"
        );
    }
}
