//! Shared helpers for per-language mappers: safe directory walks (realpath
//! + escape detection), normalized path strings, and glob-style listing.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use codesage_parser::discover::git_info_exclude_path;
use codesage_protocol::Handle;
use globset::GlobSet;
use ignore::gitignore::GitignoreBuilder;

use crate::mappers::types::MapperContext;

/// Returns true if `candidate` is inside `root` after symlink resolution.
pub fn is_inside_root(root: &Path, candidate: &Path) -> bool {
    let real_root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let real_candidate = fs::canonicalize(candidate).unwrap_or_else(|_| candidate.to_path_buf());
    real_candidate.starts_with(&real_root)
}

fn has_no_symlink_ancestors(root: &Path, candidate: &Path) -> bool {
    let Ok(rel) = candidate.strip_prefix(root) else {
        return false;
    };
    let mut stack: Vec<&std::ffi::OsStr> = Vec::new();
    let mut components = rel.components().peekable();
    while let Some(component) = components.next() {
        match component {
            Component::CurDir => continue,
            Component::ParentDir => {
                if stack.pop().is_none() {
                    return false;
                }
            }
            Component::Normal(seg) => {
                stack.push(seg);
                let mut cur = root.to_path_buf();
                for s in &stack {
                    cur.push(s);
                }
                let Ok(meta) = fs::symlink_metadata(&cur) else {
                    return false;
                };
                if meta.file_type().is_symlink() {
                    return false;
                }
                if components.peek().is_some() && !meta.is_dir() {
                    return false;
                }
            }
            Component::Prefix(_) | Component::RootDir => return false,
        }
    }
    true
}

/// File exists, is a regular file, is inside `root` after symlink check, and
/// neither it nor any ancestor below `root` is a symlink. Returns false on any I/O error.
pub fn is_safe_file(root: &Path, candidate: &Path) -> bool {
    if !has_no_symlink_ancestors(root, candidate) {
        return false;
    }
    let Ok(meta) = fs::symlink_metadata(candidate) else {
        return false;
    };
    if !meta.is_file() || meta.file_type().is_symlink() {
        return false;
    }
    is_inside_root(root, candidate)
}

/// Directory exists, is a real directory (not a symlink), has no symlink
/// ancestors below `root`, and is inside `root` after canonicalization.
pub fn is_safe_dir(root: &Path, candidate: &Path) -> bool {
    if !has_no_symlink_ancestors(root, candidate) {
        return false;
    }
    let Ok(meta) = fs::symlink_metadata(candidate) else {
        return false;
    };
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return false;
    }
    is_inside_root(root, candidate)
}

/// Convert an absolute path inside `root` to a repo-relative POSIX string.
/// Falls back to the un-aliased relative or absolute string when the path is
/// `root` itself, outside `root`, or rejected by [`Handle::relative_path`].
pub fn rel_path(root: &Path, abs: &Path) -> String {
    if let Some(rel) = Handle::relative_path(root, abs) {
        return rel;
    }
    let stripped = abs.strip_prefix(root).unwrap_or(abs);
    let s = stripped.to_string_lossy().into_owned();
    #[cfg(windows)]
    let s = s.replace('\\', "/");
    s
}

/// Normalize a repository-relative path read from a manifest or build config
/// (such as `composer.json`, `package.json`, `Cargo.toml`, or `CMakeLists.txt`)
/// into canonical POSIX form before exclusion matching and persistence,
/// preserving literal whitespace in path components.
pub(crate) fn normalize_config_rel_path(raw: &str) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    let slash_norm = raw.replace('\\', "/");
    if slash_norm.starts_with('/') {
        return None;
    }
    let mut parts = Vec::new();
    for seg in slash_norm.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return None;
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return None;
    }
    let joined = parts.join("/");
    Handle::is_valid_path(&joined).then_some(joined)
}

/// Lexically normalize a config-sourced relative path, resolving in-repository
/// `..` segments (such as `module/../hidden.c` -> `hidden.c`) while preserving
/// literal whitespace in path components and rejecting paths that escape the
/// repository root, are absolute, are empty, or fail [`Handle::is_valid_path`].
pub(crate) fn resolve_config_rel_path(raw: &str) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    let slash_norm = raw.replace('\\', "/");
    if slash_norm.starts_with('/') {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in slash_norm.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            parts.pop()?;
            continue;
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return None;
    }
    let joined = parts.join("/");
    Handle::is_valid_path(&joined).then_some(joined)
}

/// Result of a bounded directory walk or listing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalkOutcome {
    pub files: Vec<String>,
    pub truncated: bool,
    pub errors: Vec<String>,
}

pub(crate) enum SubtreeStart {
    Eligible(String),
    Ineligible,
    Error(String),
}

/// Cached root-anchored traversal snapshot of one parent directory's direct
/// eligible child directories, shared by [`Arc`] on [`MapperContext`] to answer
/// repeated `list_dir_subdirs` and O(1) `is_eligible_dir` queries without
/// cloning sibling collections.
#[derive(Debug, Clone, Default)]
pub(crate) struct ParentDirSnapshot {
    pub subdirs_sorted: Vec<String>,
    pub subdirs_set: HashSet<String>,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone)]
pub(crate) enum DirSelfCheck {
    Eligible,
    Ineligible,
    Errors(Vec<String>),
}

pub(crate) enum BoundedRead {
    Content(String),
    Missing,
    TooLarge { bytes: u64, cap: u64 },
    NotUtf8,
    Error(String),
}

pub(crate) const MAPPER_READ_CAP_BYTES: u64 = 1_000_000;

pub(crate) fn read_file_bounded_checked(path: &Path) -> BoundedRead {
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(err) if is_missing_path_error(&err) => return BoundedRead::Missing,
        Err(err) => return BoundedRead::Error(err.to_string()),
    };
    if meta.len() > MAPPER_READ_CAP_BYTES {
        return BoundedRead::TooLarge {
            bytes: meta.len(),
            cap: MAPPER_READ_CAP_BYTES,
        };
    }
    match fs::read_to_string(path) {
        Ok(raw) => BoundedRead::Content(raw),
        Err(err) if is_missing_path_error(&err) => BoundedRead::Missing,
        Err(err) if err.kind() == ErrorKind::InvalidData => BoundedRead::NotUtf8,
        Err(err) => BoundedRead::Error(err.to_string()),
    }
}

fn is_missing_path_error(err: &std::io::Error) -> bool {
    matches!(err.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory)
}

/// Return the file's bytes when it is a readable UTF-8 regular file, `None`
/// when it is absent or not a file.
fn read_ignore_file_utf8(file: &Path) -> std::result::Result<Option<Vec<u8>>, String> {
    // Follow symlinks with `fs::metadata` to match `ignore 0.4.35`'s `gipath.exists()`.
    match fs::metadata(file) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => return Ok(None),
        Err(err) if is_missing_path_error(&err) => return Ok(None),
        Err(err) => return Err(format!("cannot inspect `{}`: {err}", file.display())),
    }
    let bytes = match fs::read(file) {
        Ok(b) => b,
        Err(err) if is_missing_path_error(&err) => return Ok(None),
        Err(err) => return Err(format!("cannot read `{}`: {err}", file.display())),
    };
    if let Err(err) = std::str::from_utf8(&bytes) {
        return Err(format!("invalid UTF-8 in `{}`: {err}", file.display()));
    }
    Ok(Some(bytes))
}

type IgnoreValidationKey = (PathBuf, PathBuf);
type IgnoreValidation = (Vec<u8>, std::result::Result<(), String>);

/// Validation results for ignore files, keyed by matcher root and file path
/// and reused only while the file's bytes are equal. Walks and listings
/// revalidate the same ignore files many times per mapping run, and compiling
/// a large `.gitignore` is most of that cost.
static IGNORE_VALIDATIONS: Mutex<Option<HashMap<IgnoreValidationKey, IgnoreValidation>>> =
    Mutex::new(None);
const IGNORE_VALIDATIONS_CAP: usize = 1024;

fn validate_ignore_file_readable_and_valid(
    dir: &Path,
    file: &Path,
) -> std::result::Result<(), String> {
    let Some(bytes) = read_ignore_file_utf8(file)? else {
        return Ok(());
    };
    validate_ignore_bytes(dir, file, bytes)
}

/// Compile `bytes`, the contents of `file`, line by line as
/// `GitignoreBuilder::add` (ignore 0.4.35) does, without reading `file` again.
/// The cached result must describe the bytes it is stored with, so a file
/// replaced or removed after the read can't attach its error to them.
fn compile_ignore_bytes(dir: &Path, file: &Path, bytes: &[u8]) -> std::result::Result<(), String> {
    // `read_ignore_file_utf8` has already rejected invalid UTF-8.
    let text = std::str::from_utf8(bytes).map_err(|err| err.to_string())?;
    let mut builder = GitignoreBuilder::new(dir);
    let mut errs = Vec::new();
    // `BufRead::lines` splits on `\n` and drops one `\r` before it.
    for (i, raw) in text.split_inclusive('\n').enumerate() {
        let line = raw
            .strip_suffix('\n')
            .map_or(raw, |l| l.strip_suffix('\r').unwrap_or(l));
        // Match Git's handling of .gitignore files that begin with the Unicode BOM.
        let line = if i == 0 {
            line.trim_start_matches('\u{feff}')
        } else {
            line
        };
        if let Err(err) = builder.add_line(Some(file.to_path_buf()), line) {
            errs.push(ignore::Error::WithPath {
                path: file.to_path_buf(),
                err: Box::new(ignore::Error::WithLineNumber {
                    line: (i + 1) as u64,
                    err: Box::new(err),
                }),
            });
        }
    }
    match errs.len() {
        0 => builder.build().map(|_| ()).map_err(|err| err.to_string()),
        1 => Err(errs.pop().unwrap().to_string()),
        _ => Err(ignore::Error::Partial(errs).to_string()),
    }
}

fn validate_ignore_bytes(
    dir: &Path,
    file: &Path,
    bytes: Vec<u8>,
) -> std::result::Result<(), String> {
    let key = (dir.to_path_buf(), file.to_path_buf());
    let cached = IGNORE_VALIDATIONS
        .lock()
        .ok()
        .and_then(|guard| guard.as_ref()?.get(&key).cloned());
    if let Some((cached_bytes, result)) = cached
        && cached_bytes == bytes
    {
        return result;
    }
    let result = compile_ignore_bytes(dir, file, &bytes);
    if let Ok(mut guard) = IGNORE_VALIDATIONS.lock() {
        let cache = guard.get_or_insert_with(HashMap::new);
        if cache.len() >= IGNORE_VALIDATIONS_CAP && !cache.contains_key(&key) {
            cache.clear();
        }
        cache.insert(key, (bytes, result.clone()));
    }
    result
}

fn check_ignore_files_readable(dir: &Path, errors: &mut Vec<String>) {
    for name in [".ignore", ".gitignore"] {
        if let Err(err) = validate_ignore_file_readable_and_valid(dir, &dir.join(name)) {
            errors.push(err);
        }
    }
    match git_info_exclude_path(dir) {
        Ok(Some(exclude_file)) => {
            if let Err(err) = validate_ignore_file_readable_and_valid(dir, &exclude_file) {
                errors.push(err);
            }
        }
        Ok(None) => {}
        Err(err) => errors.push(err),
    }
}

/// Validate inherited ignore files in ancestor directories above `start`,
/// matching `ignore::dir::Ignore::add_parents` (0.4.35) so an undecodable or
/// unreadable parent rule cannot silently vanish from a clean scan.
fn check_ancestor_ignore_files_readable(start: &Path, errors: &mut Vec<String>) {
    let base = start.canonicalize().unwrap_or_else(|_| start.to_path_buf());
    for ancestor in base.parent().into_iter().flat_map(Path::ancestors) {
        check_ignore_files_readable(ancestor, errors);
    }
}

/// Perform pure lexical + root-directory + exclude/skip validation for `start`
/// WITHOUT probing descendant paths on disk. VCS ignore rules and descendant
/// filesystem checks are applied by `WalkBuilder::new(root)` so gitignored
/// unreadable ancestors (e.g. `.gitignore` `/private/` with mode `000`) are
/// pruned cleanly without producing spurious `PermissionDenied` errors.
pub(crate) fn resolve_subtree_start(
    root: &Path,
    start: &Path,
    excludes: Option<&GlobSet>,
) -> SubtreeStart {
    let Ok(rel_raw) = start.strip_prefix(root) else {
        return SubtreeStart::Ineligible;
    };
    let root_meta = match fs::symlink_metadata(root) {
        Ok(m) => m,
        Err(err) if is_missing_path_error(&err) => return SubtreeStart::Ineligible,
        Err(err) => return SubtreeStart::Error(format!("cannot inspect `.`: {err}")),
    };
    if !root_meta.is_dir() || root_meta.file_type().is_symlink() {
        return SubtreeStart::Ineligible;
    }

    if rel_raw.as_os_str().is_empty()
        || rel_raw.components().all(|c| matches!(c, Component::CurDir))
    {
        return SubtreeStart::Eligible(String::new());
    }

    let Some(rel_str) = Handle::normalize_relative_path(rel_raw) else {
        return SubtreeStart::Ineligible;
    };

    let mut rel_acc = String::new();
    for seg in rel_str.split('/') {
        if !rel_acc.is_empty() {
            rel_acc.push('/');
        }
        rel_acc.push_str(seg);

        if should_skip(&rel_acc) || excludes.is_some_and(|g| path_excluded(g, &rel_acc, true)) {
            return SubtreeStart::Ineligible;
        }
    }

    SubtreeStart::Eligible(rel_str)
}

/// Enumerate all eligible non-symlink direct subdirectories of `parent_rel`
/// via a single root-anchored `WalkBuilder::new(root)` traversal so callers
/// can cache sibling eligibility in O(1) while preserving exact repository-root
/// ignore semantics.
pub(crate) fn list_dir_subdirs_snapshot(
    root: &Path,
    parent_rel: &str,
    excludes: Option<&GlobSet>,
) -> ParentDirSnapshot {
    let parent_depth = if parent_rel.is_empty() {
        0
    } else {
        parent_rel.split('/').count()
    };
    let target_depth = parent_depth + 1;
    let parent_prefix = if parent_rel.is_empty() {
        String::new()
    } else {
        format!("{parent_rel}/")
    };
    let walker =
        filtered_walk_builder_from_root(root, parent_rel, excludes, Some(target_depth)).build();
    let mut eligible_subdirs: BTreeSet<String> = BTreeSet::new();
    let mut errors: Vec<String> = Vec::new();
    check_ancestor_ignore_files_readable(root, &mut errors);
    for result in walker {
        let entry = match result {
            Ok(e) => e,
            Err(err) => {
                errors.push(err.to_string());
                continue;
            }
        };
        if let Some(err) = entry.error() {
            errors.push(err.to_string());
        }
        let Some(ft) = entry.file_type() else {
            continue;
        };
        if entry.depth() <= parent_depth {
            if ft.is_dir() && !ft.is_symlink() {
                check_ignore_files_readable(entry.path(), &mut errors);
            }
            continue;
        }
        if !ft.is_dir() || ft.is_symlink() {
            continue;
        }
        let Some(rel) = Handle::relative_path(root, entry.path()) else {
            continue;
        };
        if !parent_prefix.is_empty() && !rel.starts_with(&parent_prefix) {
            continue;
        }
        eligible_subdirs.insert(rel);
    }
    let subdirs_sorted: Vec<String> = eligible_subdirs.into_iter().collect();
    let subdirs_set: HashSet<String> = subdirs_sorted.iter().cloned().collect();
    ParentDirSnapshot {
        subdirs_sorted,
        subdirs_set,
        errors,
    }
}

/// Verify that `root` and every component of `dir_rel` beneath it exist as
/// real non-symlink directories and remain inside `root` after canonicalization.
/// Returns `Ok(Some(abs))` when valid, `Ok(None)` when missing, non-directory,
/// symlinked, or outside `root`, and `Err(msg)` on non-missing metadata errors.
pub(crate) fn verify_dir_path_within_root(
    root: &Path,
    dir_rel: &str,
) -> std::result::Result<Option<PathBuf>, String> {
    let mut cur = root.to_path_buf();
    match fs::symlink_metadata(&cur) {
        Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
        Ok(_) => return Ok(None),
        Err(err) if is_missing_path_error(&err) => return Ok(None),
        Err(err) => return Err(format!("cannot inspect `.`: {err}")),
    }
    if !dir_rel.is_empty() {
        let mut rel_acc = String::new();
        for seg in dir_rel.split('/') {
            if !rel_acc.is_empty() {
                rel_acc.push('/');
            }
            rel_acc.push_str(seg);
            cur.push(seg);
            match fs::symlink_metadata(&cur) {
                Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => {}
                Ok(_) => return Ok(None),
                Err(err) if is_missing_path_error(&err) => return Ok(None),
                Err(err) => return Err(format!("cannot inspect `{rel_acc}`: {err}")),
            }
        }
        if !is_inside_root(root, &cur) {
            return Ok(None);
        }
    }
    Ok(Some(cur))
}

/// Validate that `dir_rel` (already admitted by its parent snapshot's ignore
/// rules) has no symlink components beneath `root`, is readable, and has valid
/// ignore files. Rejects post-snapshot directory symlink replacement without
/// following the symlink, and isolates errors strictly to `dir_rel`.
pub(crate) fn validate_eligible_dir_self(root: &Path, dir_rel: &str) -> DirSelfCheck {
    let cur = match verify_dir_path_within_root(root, dir_rel) {
        Ok(Some(path)) => path,
        Ok(None) => return DirSelfCheck::Ineligible,
        Err(msg) => return DirSelfCheck::Errors(vec![msg]),
    };
    let label = if dir_rel.is_empty() { "." } else { dir_rel };
    let mut errors = Vec::new();
    if let Err(err) = fs::read_dir(&cur) {
        errors.push(format!("cannot read `{label}`: {err}"));
    }
    check_ignore_files_readable(&cur, &mut errors);
    if errors.is_empty() {
        DirSelfCheck::Eligible
    } else {
        DirSelfCheck::Errors(errors)
    }
}

/// Test whether `rel` (a repo-relative POSIX path) or any of its ancestor
/// directories matches `globs`. When `is_dir` is true, directory-shaped globs
/// (`dir/`, `dir/**`) also match `rel` itself.
pub(crate) fn path_excluded(globs: &GlobSet, rel: &str, is_dir: bool) -> bool {
    if rel.is_empty() || rel == "." {
        return false;
    }
    if matches_exclude_entry(globs, rel, is_dir) {
        return true;
    }
    let mut prefix = String::new();
    let mut parts = rel.split('/').peekable();
    while let Some(segment) = parts.next() {
        if parts.peek().is_none() {
            break;
        }
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(segment);
        if matches_exclude_entry(globs, &prefix, true) {
            return true;
        }
    }
    false
}

fn matches_exclude_entry(globs: &GlobSet, rel: &str, is_dir: bool) -> bool {
    if globs.is_match(rel) {
        return true;
    }
    if !is_dir {
        return false;
    }
    globs.is_match(format!("{rel}/")) || globs.is_match(format!("{rel}/_"))
}

/// Build an `ignore::WalkBuilder` always rooted at `root` so subtree walks and
/// listings share the exact repository-root ignore context (lexical matcher
/// roots, inherited parent rules, worktree excludes, and global gitignore).
/// When `start_rel` is non-empty, `filter_entry` prunes every sibling outside
/// the ancestor chain leading to `start_rel` and `start_rel`'s own subtree.
fn filtered_walk_builder_from_root(
    root: &Path,
    start_rel: &str,
    excludes: Option<&GlobSet>,
    max_depth: Option<usize>,
) -> ignore::WalkBuilder {
    let mut builder = ignore::WalkBuilder::new(root);
    builder.hidden(true).git_ignore(true).require_git(false);
    if let Some(depth) = max_depth {
        builder.max_depth(Some(depth));
    }
    let root_owned = root.to_path_buf();
    let start_owned = start_rel.to_string();
    let start_prefix = if start_rel.is_empty() {
        String::new()
    } else {
        format!("{start_rel}/")
    };
    let excludes_owned = excludes.cloned();
    builder.filter_entry(move |entry| {
        if entry.depth() == 0 {
            return true;
        }
        if entry.file_type().is_some_and(|ft| ft.is_symlink()) {
            return false;
        }
        let Some(rel) = Handle::relative_path(&root_owned, entry.path()) else {
            return false;
        };
        let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
        if !start_owned.is_empty() {
            let on_prefix_path = is_dir
                && (rel == start_owned
                    || (start_owned.len() > rel.len()
                        && start_owned.starts_with(rel.as_str())
                        && start_owned.as_bytes()[rel.len()] == b'/'));
            let inside_start = rel.starts_with(&start_prefix);
            if !on_prefix_path && !inside_start {
                return false;
            }
        }
        if should_skip(&rel) {
            return false;
        }
        // This walk starts at the project root and prunes excluded directories
        // before descent, so every ancestor has already passed the filter.
        if let Some(ref globs) = excludes_owned
            && matches_exclude_entry(globs, &rel, is_dir)
        {
            return false;
        }
        true
    });
    builder
}

/// Walk a directory subtree under `start`, yielding repo-relative file
/// paths, whether traversal exceeded `max_files`, and any traversal errors.
/// Honors `.gitignore`, the project's `[index].exclude_patterns` (including
/// directory-shaped excludes pruned before descent), and the built-in
/// hard-exclude list. Symlinks and paths unsupported by [`Handle`] are skipped.
pub fn walk_files_bounded(
    root: &Path,
    start: &Path,
    max_files: usize,
    excludes: Option<&GlobSet>,
) -> WalkOutcome {
    walk_files_bounded_matching(root, start, max_files, excludes, |_| true)
}

#[cfg(test)]
thread_local! {
    pub(crate) static ROOT_WALKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Bounded walk that applies `max_files` only to repo-relative files matching
/// `pred`, while still validating ignore files and recording all traversal errors.
pub fn walk_files_bounded_matching(
    root: &Path,
    start: &Path,
    max_files: usize,
    excludes: Option<&GlobSet>,
    pred: impl Fn(&str) -> bool,
) -> WalkOutcome {
    #[cfg(test)]
    if start == root {
        ROOT_WALKS.set(ROOT_WALKS.get() + 1);
    }
    let start_rel = match resolve_subtree_start(root, start, excludes) {
        SubtreeStart::Eligible(rel) => rel,
        SubtreeStart::Ineligible => return WalkOutcome::default(),
        SubtreeStart::Error(msg) => {
            return WalkOutcome {
                errors: vec![msg],
                ..WalkOutcome::default()
            };
        }
    };
    let start_prefix = if start_rel.is_empty() {
        String::new()
    } else {
        format!("{start_rel}/")
    };
    let walker = filtered_walk_builder_from_root(root, &start_rel, excludes, None).build();

    // Traverse fully before sorting/truncation so the cap is independent of readdir order.
    let mut out: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    check_ancestor_ignore_files_readable(root, &mut errors);
    for result in walker {
        let entry = match result {
            Ok(e) => e,
            Err(err) => {
                errors.push(err.to_string());
                continue;
            }
        };
        if let Some(err) = entry.error() {
            errors.push(err.to_string());
        }
        let path = entry.path();
        let Some(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() && !ft.is_symlink() {
            check_ignore_files_readable(path, &mut errors);
            continue;
        }
        if !ft.is_file() || ft.is_symlink() {
            continue;
        }
        let Some(rel) = Handle::relative_path(root, path) else {
            continue;
        };
        if !start_prefix.is_empty() && !rel.starts_with(&start_prefix) {
            continue;
        }
        if !pred(&rel) {
            continue;
        }
        out.push(rel);
    }
    out.sort();
    out.dedup();
    let truncated = out.len() > max_files;
    out.truncate(max_files);
    WalkOutcome {
        files: out,
        truncated,
        errors,
    }
}

/// Walk a directory subtree under `start`, yielding repo-relative file
/// paths. Compatibility wrapper over [`walk_files_bounded`] when callers do
/// not need truncation detection.
pub fn walk_files(
    root: &Path,
    start: &Path,
    max_files: usize,
    excludes: Option<&GlobSet>,
) -> Vec<String> {
    walk_files_bounded(root, start, max_files, excludes).files
}

/// Exclude dependency, build, cache, and worktree directories even without
/// matching gitignore entries. Worktrees would duplicate the repository's features.
pub fn should_skip(rel: &str) -> bool {
    if rel.is_empty() || rel == "." {
        return false;
    }
    let parts = rel.split('/');
    for part in parts {
        match part {
            "node_modules" | "dist" | "build" | "coverage" | ".git" | ".codesage" | "vendor"
            | "target" | ".build" | ".next" | "__pycache__" | ".venv" | "venv" | ".worktrees"
            | "worktrees" => return true,
            _ => {}
        }
    }
    false
}

pub(crate) fn list_dir_children_outcome(
    root: &Path,
    dir: &Path,
    excludes: Option<&GlobSet>,
    want_dirs: bool,
    pred: &dyn Fn(&str) -> bool,
) -> WalkOutcome {
    let start_rel = match resolve_subtree_start(root, dir, excludes) {
        SubtreeStart::Eligible(rel) => rel,
        SubtreeStart::Ineligible => return WalkOutcome::default(),
        SubtreeStart::Error(msg) => {
            return WalkOutcome {
                errors: vec![msg],
                ..WalkOutcome::default()
            };
        }
    };
    let start_depth = if start_rel.is_empty() {
        0
    } else {
        start_rel.split('/').count()
    };
    let target_depth = start_depth + 1;
    let start_prefix = if start_rel.is_empty() {
        String::new()
    } else {
        format!("{start_rel}/")
    };
    let walker =
        filtered_walk_builder_from_root(root, &start_rel, excludes, Some(target_depth)).build();
    let mut out: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    check_ancestor_ignore_files_readable(root, &mut errors);
    for result in walker {
        let entry = match result {
            Ok(e) => e,
            Err(err) => {
                errors.push(err.to_string());
                continue;
            }
        };
        if let Some(err) = entry.error() {
            errors.push(err.to_string());
        }
        let Some(ft) = entry.file_type() else {
            continue;
        };
        if entry.depth() <= start_depth {
            if ft.is_dir() && !ft.is_symlink() {
                check_ignore_files_readable(entry.path(), &mut errors);
            }
            continue;
        }
        if ft.is_symlink() {
            continue;
        }
        if want_dirs != ft.is_dir() {
            continue;
        }
        let Some(rel) = Handle::relative_path(root, entry.path()) else {
            continue;
        };
        if !start_prefix.is_empty() && !rel.starts_with(&start_prefix) {
            continue;
        }
        if !pred(&rel) {
            continue;
        }
        out.push(rel);
    }
    out.sort();
    WalkOutcome {
        files: out,
        truncated: false,
        errors,
    }
}

fn list_dir_children(
    root: &Path,
    dir: &Path,
    excludes: Option<&GlobSet>,
    want_dirs: bool,
    pred: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    list_dir_children_outcome(root, dir, excludes, want_dirs, pred).files
}

/// Cap on per-feature source-file enumeration. Keeps the routing-only
/// `feature_files` rows bounded on monolithic monorepos.
pub const SOURCE_FILE_CAP: usize = 2_000;

/// Shared source-enumeration pipeline: walk each scan dir under the
/// project's exclusion contract (`walk_cap` bounds each raw walk), keep
/// files matching `ext_pred`, drop files matching `exclude_pred` (tests,
/// generated artifacts), dedup across dirs, sort, truncate at `cap`.
pub fn collect_source_files(
    ctx: &MapperContext,
    scan_dirs: &[PathBuf],
    walk_cap: usize,
    ext_pred: impl Fn(&str) -> bool,
    exclude_pred: impl Fn(&str) -> bool,
    cap: usize,
) -> Vec<String> {
    // Truncate after the global sort so directory order cannot bias survivors.
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for dir in scan_dirs {
        for rel in ctx.walk_files_matching(dir, walk_cap, |rel| ext_pred(rel) && !exclude_pred(rel))
        {
            seen.insert(rel);
        }
    }
    seen.into_iter().take(cap).collect()
}

/// Depth-1 file listing of `dir` under the same skip contract as
/// [`walk_files`] (gitignore, hard-excludes, optional project excludes,
/// symlink rejection). Yields sorted repo-relative paths for which `pred`
/// holds.
pub fn list_dir_files(
    root: &Path,
    dir: &Path,
    excludes: Option<&GlobSet>,
    pred: impl Fn(&str) -> bool,
) -> Vec<String> {
    list_dir_children(root, dir, excludes, false, &pred)
}

/// Depth-1 listing of `dir`'s immediate child directories, same skip
/// contract as [`list_dir_files`]. Sorted repo-relative paths.
pub fn list_dir_subdirs(root: &Path, dir: &Path, excludes: Option<&GlobSet>) -> Vec<String> {
    list_dir_children(root, dir, excludes, true, &|_| true)
}

/// Strip line comments beginning with `marker`, preserving double-quoted strings.
pub fn strip_line_comments(source: &str, marker: char) -> String {
    let mut out = String::with_capacity(source.len());
    for line in source.lines() {
        out.push_str(&strip_line_comment(line, marker));
        out.push('\n');
    }
    out
}

fn strip_line_comment(line: &str, marker: char) -> String {
    let mut in_string = false;
    let mut escaped = false;
    let bytes = line.as_bytes();
    let mut cut: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        let c = b as char;
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        if c == '"' {
            in_string = true;
        } else if c == marker {
            cut = Some(i);
            break;
        }
    }
    match cut {
        Some(i) => line[..i].to_string(),
        None => line.to_string(),
    }
}

/// How [`strip_comments`] emits `"…"` / `'…'` string literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringMode {
    /// Copy the literal through verbatim, delimiters included.
    Preserve,
    /// Blank the whole literal, delimiters included.
    Blank,
    /// Keep the quote delimiters, blank the contents.
    BlankContents,
}

/// Per-language knobs for [`strip_comments`]. All variants blank `//` and
/// `/* */` comments; string handling and extra comment/literal syntax vary.
#[derive(Debug, Clone, Copy)]
pub struct CommentSyntax {
    /// Treat `#` as a line comment. `#[` is exempt: that's PHP attribute
    /// syntax, not a comment, and attributes on route definitions must
    /// survive the strip.
    pub hash_line_comments: bool,
    pub strings: StringMode,
    /// Recognize `` ` `` template literals (JS). Delimiters are preserved
    /// and contents always blanked regardless of [`Self::strings`]:
    /// embedded `${…}` interpolation would need balanced-brace tracking,
    /// and losing identifiers inside `${}` is an acceptable false negative.
    pub template_literals: bool,
}

/// Whether a `/` following `before` starts a JS regex literal instead of
/// dividing. Undecided cases such as `)` count as division, and `<` does too
/// so that JSX closing tags stay code.
fn js_regex_may_start(before: &str) -> bool {
    let before = before.trim_end();
    let Some(last) = before.chars().next_back() else {
        return true;
    };
    // A shebang line starts with a path.
    if before.ends_with("#!") {
        return false;
    }
    if "(,=:[!&|?{;".contains(last) {
        return true;
    }
    if last == '>' {
        return before.ends_with("=>");
    }
    let head = before.trim_end_matches(|c: char| c.is_alphanumeric() || c == '_' || c == '$');
    !head.ends_with('.')
        && matches!(
            &before[head.len()..],
            "return"
                | "typeof"
                | "case"
                | "throw"
                | "yield"
                | "await"
                | "delete"
                | "void"
                | "in"
                | "of"
                | "new"
                | "instanceof"
                | "else"
                | "do"
        )
}

/// Characters between the opening `/` of a regex literal and its closing one,
/// or `None` when the line ends first.
fn js_regex_body_len(rest: impl Iterator<Item = char>) -> Option<usize> {
    let (mut class, mut escaped) = (false, false);
    for (len, c) in rest.enumerate() {
        match c {
            '\n' => return None,
            // JSX text such as `path: /{slug}`, not a pattern.
            '{' if len == 0 => return None,
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '[' => class = true,
            ']' => class = false,
            '/' if !class => return Some(len),
            _ => {}
        }
    }
    None
}

/// Replace stripped characters with spaces and preserve newlines for regex
/// scans. A multibyte character becomes one space, so byte offsets can change.
pub fn strip_comments(input: &str, syntax: CommentSyntax) -> String {
    enum State {
        Code,
        LineComment,
        BlockComment,
        Str {
            quote: char,
            template: bool,
            multiline: bool,
        },
    }

    let mut out = String::with_capacity(input.len());
    let mut state = State::Code;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match state {
            State::Code => match ch {
                '/' if chars.peek() == Some(&'/') => {
                    chars.next();
                    out.push_str("  ");
                    state = State::LineComment;
                }
                '/' if chars.peek() == Some(&'*') => {
                    chars.next();
                    out.push_str("  ");
                    state = State::BlockComment;
                }
                '#' if syntax.hash_line_comments && chars.peek() != Some(&'[') => {
                    out.push(' ');
                    state = State::LineComment;
                }
                // `template_literals` marks JS, the one syntax with regex literals.
                '/' if syntax.template_literals && js_regex_may_start(&out) => {
                    out.push('/');
                    if let Some(len) = js_regex_body_len(chars.clone()) {
                        let keep = syntax.strings == StringMode::Preserve;
                        out.extend(chars.by_ref().take(len).map(|c| if keep { c } else { ' ' }));
                        out.extend(chars.next());
                    }
                }
                '`' if syntax.template_literals => {
                    out.push('`');
                    state = State::Str {
                        quote: '`',
                        template: true,
                        multiline: true,
                    };
                }
                '"' | '\'' => {
                    // Only a JSX attribute string, which follows `=`, may span
                    // lines in JS.
                    let multiline = !syntax.template_literals || out.trim_end().ends_with('=');
                    out.push(if syntax.strings == StringMode::Blank {
                        ' '
                    } else {
                        ch
                    });
                    state = State::Str {
                        quote: ch,
                        template: false,
                        multiline,
                    };
                }
                _ => out.push(ch),
            },
            State::LineComment => {
                if ch == '\n' {
                    out.push('\n');
                    state = State::Code;
                } else {
                    out.push(' ');
                }
            }
            State::BlockComment => {
                if ch == '*' && chars.peek() == Some(&'/') {
                    chars.next();
                    out.push_str("  ");
                    state = State::Code;
                } else {
                    out.push(if ch == '\n' { '\n' } else { ' ' });
                }
            }
            State::Str {
                quote,
                template,
                multiline,
            } => {
                let blank = template || syntax.strings != StringMode::Preserve;
                if ch == '\\' {
                    out.push(if blank { ' ' } else { '\\' });
                    if let Some(next) = chars.next() {
                        out.push(if !blank {
                            next
                        } else if next == '\n' {
                            '\n'
                        } else {
                            ' '
                        });
                    }
                } else if ch == quote {
                    out.push(if !template && syntax.strings == StringMode::Blank {
                        ' '
                    } else {
                        ch
                    });
                    state = State::Code;
                } else if ch == '\n' && !multiline {
                    // The quote was text, such as an apostrophe in JSX.
                    out.push('\n');
                    state = State::Code;
                } else {
                    out.push(if !blank {
                        ch
                    } else if ch == '\n' {
                        '\n'
                    } else {
                        ' '
                    });
                }
            }
        }
    }
    out
}

/// Route-shape heuristic kept separate from trust boundaries, which derive
/// only from parsed imports and references. See [`route_is_auth_sensitive`].
pub const AUTH_SENSITIVE_TAG: &str = "auth-sensitive";

/// Heuristic: does a route's shape suggest it needs a closer security look?
/// True when the method is anything other than `GET`/`HEAD` (i.e. it can
/// mutate state) or when a path segment is one of `admin` / `auth` /
/// `login` / `token`. `method` may be empty for frameworks that don't bind
/// a verb at the URL layer (e.g. Django), in which case only the path is
/// considered. Matching is segment-exact and case-insensitive, so
/// `/authors` does NOT match `auth` but `/Auth/login` does.
pub fn route_is_auth_sensitive(method: &str, path: &str) -> bool {
    let m = method.trim().to_ascii_uppercase();
    if !m.is_empty() && m != "GET" && m != "HEAD" {
        return true;
    }
    path.split('/').any(|seg| {
        let seg = seg.trim().to_ascii_lowercase();
        matches!(seg.as_str(), "admin" | "auth" | "login" | "token")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;
    use tempfile::tempdir;

    #[test]
    fn should_skip_catches_known_dirs() {
        assert!(should_skip("node_modules/foo.js"));
        assert!(should_skip("crates/foo/target/debug/x"));
        assert!(should_skip(".git/HEAD"));
        assert!(should_skip("vendor/lib/file.php"));
        assert!(!should_skip("src/main.rs"));
        assert!(!should_skip("crates/foo/src/main.rs"));
    }

    #[test]
    fn should_skip_hard_excludes_worktrees() {
        assert!(should_skip(".worktrees/feature-x/src/main.rs"));
        assert!(should_skip("worktrees/feature-x/src/main.rs"));
        assert!(should_skip("some/nested/.worktrees/feature/file.rs"));
    }

    #[test]
    fn walk_honors_gitignore_entries() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        fs::write(root.join(".gitignore"), b".worktrees/\nignored_lib/\n").unwrap();
        fs::write(root.join("src.rs"), b"fn main() {}").unwrap();
        fs::create_dir_all(root.join(".worktrees/feature/src")).unwrap();
        fs::write(root.join(".worktrees/feature/src/leak.rs"), b"// leak").unwrap();
        fs::create_dir_all(root.join("ignored_lib")).unwrap();
        fs::write(root.join("ignored_lib/leak.rs"), b"// leak").unwrap();
        let walked = walk_files(root, root, 100, None);
        assert!(walked.iter().any(|p| p == "src.rs"));
        assert!(
            !walked.iter().any(|p| p.starts_with(".worktrees/")),
            ".worktrees/ leaked into walk despite gitignore: {:?}",
            walked
        );
        assert!(
            !walked.iter().any(|p| p.starts_with("ignored_lib/")),
            "ignored_lib/ leaked into walk despite gitignore: {:?}",
            walked
        );
    }

    #[test]
    fn walk_in_linked_worktree_honors_common_info_exclude() {
        let dir = tempdir().unwrap();
        let main = dir.path().join("main");
        let linked = dir.path().join("linked");
        fs::create_dir_all(main.join("src")).unwrap();
        fs::write(main.join("src/kept.rs"), b"fn kept() {}").unwrap();
        let git = |cwd: &Path, args: &[&str]| {
            let out = std::process::Command::new("git")
                .current_dir(cwd)
                .args([
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.com",
                    "-c",
                    "commit.gpgsign=false",
                    "-c",
                    "core.hooksPath=/dev/null",
                ])
                .args(args)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_INDEX_FILE")
                .output()
                .expect("git runs");
            assert!(
                out.status.success(),
                "git {args:?} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        };
        git(&main, &["init", "-q"]);
        git(&main, &["add", "src/kept.rs"]);
        git(&main, &["commit", "-qm", "init"]);
        git(&main, &["worktree", "add", "-q", linked.to_str().unwrap()]);
        fs::write(main.join(".git/info/exclude"), b"src/excluded.rs\n").unwrap();
        fs::write(linked.join("src/excluded.rs"), b"fn excluded() {}").unwrap();
        assert!(linked.join(".git").is_file());

        let walked = walk_files(&linked, &linked, 100, None);
        assert_eq!(walked, vec!["src/kept.rs".to_string()]);
        let listed = list_dir_files(&linked, &linked.join("src"), None, |_| true);
        assert_eq!(listed, vec!["src/kept.rs".to_string()]);
    }

    #[test]
    fn walk_skips_symlinks_and_escape_paths() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let outside = tempdir().unwrap();
        fs::write(root.join("real.rs"), b"fn main() {}").unwrap();
        let _ = symlink(outside.path(), root.join("escape"));
        let walked = walk_files(root, root, 100, None);
        assert!(walked.iter().any(|p| p == "real.rs"));
        assert!(
            walked.iter().all(|p| !p.starts_with("escape")),
            "got {:?}",
            walked
        );
    }

    #[test]
    fn walk_filters_against_exclude_globset() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        fs::write(root.join("keep.rs"), b"// keep").unwrap();
        fs::create_dir_all(root.join("migrations")).unwrap();
        fs::write(root.join("migrations/0001.rs"), b"// drop").unwrap();
        let mut builder = globset::GlobSetBuilder::new();
        builder.add(globset::Glob::new("**/migrations/**").unwrap());
        let excludes = builder.build().unwrap();
        let walked = walk_files(root, root, 100, Some(&excludes));
        assert!(walked.iter().any(|p| p == "keep.rs"));
        assert!(
            !walked.iter().any(|p| p.starts_with("migrations/")),
            "exclude pattern not applied: {:?}",
            walked
        );
    }

    #[test]
    fn walk_truncates_sorted_survivors() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        for name in ["z.rs", "a.rs", "m.rs", "b.rs"] {
            fs::write(root.join(name), b"// src").unwrap();
        }
        let walked = walk_files(root, root, 2, None);
        assert_eq!(walked, vec!["a.rs".to_string(), "b.rs".to_string()]);
        assert_eq!(walked, walk_files(root, root, 2, None));

        let bounded = walk_files_bounded(root, root, 2, None);
        assert!(bounded.truncated);
        assert_eq!(bounded.files, vec!["a.rs".to_string(), "b.rs".to_string()]);

        let exact = walk_files_bounded(root, root, 4, None);
        assert!(!exact.truncated, "exact fit must not mark truncated");
        assert_eq!(exact.files.len(), 4);
    }

    #[test]
    fn walk_and_list_dir_prune_directory_shaped_excludes() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("a_excluded/nested")).unwrap();
        fs::write(root.join("a_excluded/nested/drop.js"), b"// drop").unwrap();
        fs::create_dir_all(root.join("slash_excluded")).unwrap();
        fs::write(root.join("slash_excluded/drop.js"), b"// drop").unwrap();
        fs::create_dir_all(root.join("glob_excluded")).unwrap();
        fs::write(root.join("glob_excluded/drop.js"), b"// drop").unwrap();
        fs::create_dir_all(root.join("a_excluded_keep")).unwrap();
        fs::write(root.join("a_excluded_keep/keep.js"), b"// keep").unwrap();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/server.js"), b"// keep").unwrap();

        let mut builder = globset::GlobSetBuilder::new();
        for pat in ["a_excluded", "slash_excluded/", "glob_excluded/**"] {
            builder.add(globset::Glob::new(pat).unwrap());
        }
        let excludes = builder.build().unwrap();

        let outcome = walk_files_bounded(root, root, 10, Some(&excludes));
        assert!(!outcome.truncated);
        assert_eq!(
            outcome.files,
            vec![
                "a_excluded_keep/keep.js".to_string(),
                "src/server.js".to_string()
            ]
        );
        assert!(
            walk_files_bounded(root, &root.join("a_excluded/nested"), 10, Some(&excludes))
                .files
                .is_empty()
        );
        assert_eq!(
            list_dir_subdirs(root, root, Some(&excludes)),
            vec!["a_excluded_keep".to_string(), "src".to_string()]
        );
        assert!(
            list_dir_files(
                root,
                &root.join("a_excluded/nested"),
                Some(&excludes),
                |_| { true }
            )
            .is_empty()
        );
    }

    #[test]
    fn rel_path_is_posix() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let sub = root.join("a").join("b.txt");
        assert_eq!(rel_path(root, &sub), "a/b.txt");
    }

    #[test]
    fn strip_line_comment_preserves_strings() {
        let src = "name = \"foo # not a comment\" # real comment\n";
        let out = strip_line_comments(src, '#');
        assert_eq!(out, "name = \"foo # not a comment\" \n");
    }

    #[test]
    fn auth_sensitive_by_non_get_method() {
        assert!(route_is_auth_sensitive("POST", "/users"));
        assert!(route_is_auth_sensitive("delete", "/users/1"));
        assert!(!route_is_auth_sensitive("GET", "/users"));
        assert!(!route_is_auth_sensitive("HEAD", "/users"));
    }

    #[test]
    fn auth_sensitive_by_path_segment() {
        assert!(route_is_auth_sensitive("GET", "/admin"));
        assert!(route_is_auth_sensitive("GET", "/api/auth/refresh"));
        assert!(route_is_auth_sensitive("GET", "/Auth/login"));
        assert!(route_is_auth_sensitive("", "/token"));
        // Substring-only matches must NOT trigger (segment-exact).
        assert!(!route_is_auth_sensitive("GET", "/authors"));
        assert!(!route_is_auth_sensitive("GET", "/tokenizer"));
    }

    const C_STRIP: CommentSyntax = CommentSyntax {
        hash_line_comments: false,
        strings: StringMode::Blank,
        template_literals: false,
    };
    const PHP_STRIP: CommentSyntax = CommentSyntax {
        hash_line_comments: true,
        strings: StringMode::Preserve,
        template_literals: false,
    };
    const JS_STRIP: CommentSyntax = CommentSyntax {
        hash_line_comments: false,
        strings: StringMode::Preserve,
        template_literals: true,
    };
    const JS_STRIP_STRINGS: CommentSyntax = CommentSyntax {
        hash_line_comments: false,
        strings: StringMode::BlankContents,
        template_literals: true,
    };

    #[test]
    fn strip_comments_blank_mode_blanks_strings_and_comments() {
        let src = "int x; // trailing\nchar *s = \"PHP_FUNCTION(fake)\";\n/* block\n */ int y;\n";
        let out = strip_comments(src, C_STRIP);
        assert_eq!(out.len(), src.len(), "offsets must be preserved");
        assert!(out.contains("int x;"));
        assert!(out.contains("int y;"));
        assert!(!out.contains("trailing"));
        assert!(!out.contains("block"));
        assert!(!out.contains("PHP_FUNCTION"));
        assert!(!out.contains('"'), "Blank mode blanks delimiters too");
        // `#` is NOT a comment in this mode.
        assert!(strip_comments("#define X 1\n", C_STRIP).contains("#define X 1"));
    }

    #[test]
    fn strip_comments_preserve_mode_keeps_strings() {
        let src = "$r = '/path'; // note\n# hash comment\n$s = \"a // not comment\";\n";
        let out = strip_comments(src, PHP_STRIP);
        assert_eq!(out.len(), src.len());
        assert!(out.contains("'/path'"), "string kept verbatim");
        assert!(out.contains("\"a // not comment\""));
        assert!(!out.contains("note"));
        assert!(!out.contains("hash comment"));
        // `#[` is PHP attribute syntax, not a comment.
        let attr = strip_comments("#[Attribute]\n", PHP_STRIP);
        assert!(attr.contains("#[Attribute]"));
        // Escaped quote doesn't terminate the string early.
        let esc = strip_comments("$q = 'it\\'s'; // c\n", PHP_STRIP);
        assert!(esc.contains("'it\\'s'"));
        assert!(!esc.contains("// c"));
    }

    #[test]
    fn strip_comments_template_literals_always_blank() {
        let src = "const t = `app.get(\"/x\")`; app.get('/y', h); // c\n";
        let out = strip_comments(src, JS_STRIP);
        assert_eq!(out.len(), src.len());
        assert!(out.contains("'/y'"), "regular string preserved");
        assert!(!out.contains("/x"), "template contents blanked: {out:?}");
        assert!(out.contains('`'), "template delimiters preserved");
        assert!(!out.contains("// c"));
    }

    #[test]
    fn strip_comments_blank_contents_keeps_delimiters() {
        let src = "const app = express(); const s = \"const app = express()\";\n";
        let out = strip_comments(src, JS_STRIP_STRINGS);
        assert_eq!(out.len(), src.len());
        assert_eq!(
            out.matches("const app = express()").count(),
            1,
            "string body must be blanked so the ctor scan can't false-match"
        );
        assert_eq!(out.matches('"').count(), 2, "delimiters preserved");
    }

    #[test]
    fn strip_comments_keeps_the_code_after_a_js_quote_that_opens_no_string() {
        for first in ["s.replace(/'/g, \"\");", "const note = <p>Don't</p>;"] {
            let src = format!("{first}\nconst app = express();\n");
            let out = strip_comments(&src, JS_STRIP_STRINGS);
            assert!(out.contains("const app = express();"), "{out:?}");
        }
    }

    #[test]
    fn strip_comments_preserves_newlines_in_all_regions() {
        let src = "a\n/* x\ny */\n\"s1\ns2\"\n`t1\nt2`\n// c\nb\n";
        for syntax in [C_STRIP, PHP_STRIP, JS_STRIP, JS_STRIP_STRINGS] {
            let out = strip_comments(src, syntax);
            assert_eq!(
                out.matches('\n').count(),
                src.matches('\n').count(),
                "newline count must survive for line-offset consumers"
            );
        }
    }

    #[test]
    fn auth_sensitive_empty_method_path_only() {
        // Django-style: no verb at the URL layer, GET-equivalent default.
        assert!(!route_is_auth_sensitive("", "/articles"));
        assert!(route_is_auth_sensitive("", "/admin/users"));
    }

    #[cfg(unix)]
    #[test]
    fn explicit_subtree_start_rejects_symlinked_ancestor_and_gitignore_dir() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("excluded_tree/Http/Controllers")).unwrap();
        fs::write(
            root.join("excluded_tree/Http/Controllers/UserController.php"),
            "<?php class UserController {}",
        )
        .unwrap();
        symlink(root.join("excluded_tree"), root.join("app")).unwrap();

        let mut builder = globset::GlobSetBuilder::new();
        builder.add(globset::Glob::new("excluded_tree").unwrap());
        let excludes = builder.build().unwrap();

        let nested = root.join("app/Http/Controllers");
        assert!(
            !is_safe_dir(root, &nested),
            "symlinked ancestor must fail is_safe_dir"
        );
        assert!(
            walk_files_bounded(root, &nested, 100, Some(&excludes))
                .files
                .is_empty(),
            "walk starting below symlinked ancestor must not map aliased excluded tree"
        );
        assert!(
            list_dir_files(root, &nested, Some(&excludes), |_| true).is_empty(),
            "list_dir_files starting below symlinked ancestor must not list aliased tree"
        );

        // Directory-only .gitignore on an ancestor must block explicit subtree starts.
        fs::write(root.join(".gitignore"), "ignored_app/\n").unwrap();
        fs::create_dir_all(root.join("ignored_app/Http/Controllers")).unwrap();
        fs::write(
            root.join("ignored_app/Http/Controllers/SecretController.php"),
            "<?php class SecretController {}",
        )
        .unwrap();
        let ignored_nested = root.join("ignored_app/Http/Controllers");
        assert!(
            walk_files_bounded(root, &ignored_nested, 100, None)
                .files
                .is_empty(),
            "directory-only .gitignore on ancestor must block explicit walk start"
        );
        assert!(
            list_dir_files(root, &ignored_nested, None, |_| true).is_empty(),
            "directory-only .gitignore on ancestor must block explicit list_dir_files start"
        );
    }

    #[cfg(unix)]
    #[test]
    fn walk_and_list_dir_reject_unix_literal_backslash_filenames() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/ok.rs"), "fn ok() {}").unwrap();
        fs::write(root.join("src/a\\b.rs"), "fn bad() {}").unwrap();

        let walked = walk_files_bounded(root, root, 100, None);
        assert_eq!(walked.files, vec!["src/ok.rs".to_string()]);
        assert!(walked.errors.is_empty());

        let listed = list_dir_files(root, &root.join("src"), None, |_| true);
        assert_eq!(listed, vec!["src/ok.rs".to_string()]);

        assert_eq!(
            rel_path(root, &root.join("src/a\\b.rs")),
            "src/a\\b.rs",
            "rel_path on Unix must not alias literal backslash to slash"
        );
    }

    #[cfg(unix)]
    #[test]
    fn walk_and_list_dir_report_unreadable_subtree_errors() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let root = dir.path();
        let locked = root.join("locked");
        fs::create_dir_all(&locked).unwrap();
        fs::write(locked.join("hidden.rs"), "fn hidden() {}").unwrap();
        fs::write(root.join("ok.rs"), "fn ok() {}").unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();

        struct Restore(PathBuf);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
            }
        }
        let _guard = Restore(locked.clone());

        if fs::read_dir(&locked).is_ok() {
            // Running with root/CAP_DAC_OVERRIDE bypasses 0o000 permissions.
            return;
        }

        let walked = walk_files_bounded(root, root, 100, None);
        assert!(
            !walked.errors.is_empty(),
            "unreadable subtree must report a walk error"
        );
        assert_eq!(walked.files, vec!["ok.rs".to_string()]);

        let listed = list_dir_children_outcome(root, &locked, None, false, &|_| true);
        assert!(
            !listed.errors.is_empty(),
            "unreadable explicit directory must report a listing error"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_and_malformed_gitignore_surface_walk_errors() {
        use std::os::unix::fs::PermissionsExt;

        // Malformed glob in .gitignore attaches an error to DirEntry::error().
        let bad_dir = tempdir().unwrap();
        let bad_root = bad_dir.path();
        fs::write(bad_root.join(".gitignore"), "[z-a]\n").unwrap();
        fs::write(bad_root.join("ok.rs"), "fn ok() {}").unwrap();
        let bad_walk = walk_files_bounded(bad_root, bad_root, 100, None);
        assert!(
            !bad_walk.errors.is_empty(),
            "malformed .gitignore must surface via DirEntry::error()"
        );
        let bad_list = list_dir_children_outcome(bad_root, bad_root, None, false, &|_| true);
        assert!(
            !bad_list.errors.is_empty(),
            "list_dir_children must surface malformed .gitignore error"
        );

        // Unreadable .gitignore (chmod 000) must also surface as a walk error.
        let perm_dir = tempdir().unwrap();
        let perm_root = perm_dir.path();
        let gi = perm_root.join(".gitignore");
        fs::write(&gi, "secret/\n").unwrap();
        fs::write(perm_root.join("ok.rs"), "fn ok() {}").unwrap();
        fs::set_permissions(&gi, fs::Permissions::from_mode(0o000)).unwrap();

        struct Restore(PathBuf);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o644));
            }
        }
        let _guard = Restore(gi.clone());

        if fs::File::open(&gi).is_ok() {
            return;
        }
        let perm_walk = walk_files_bounded(perm_root, perm_root, 100, None);
        assert!(
            !perm_walk.errors.is_empty(),
            "unreadable .gitignore must surface as a walk error"
        );
    }

    #[test]
    fn ignore_file_validation_reuses_a_result_only_while_the_bytes_match() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let gi = root.join(".gitignore");

        fs::write(&gi, "[z-a]\n").unwrap();
        let malformed = validate_ignore_file_readable_and_valid(root, &gi);
        assert!(malformed.is_err(), "malformed glob must fail validation");

        fs::write(&gi, "target/\n").unwrap();
        assert_eq!(
            validate_ignore_file_readable_and_valid(root, &gi),
            Ok(()),
            "a fixed file must not reuse the malformed result"
        );
        assert_eq!(validate_ignore_file_readable_and_valid(root, &gi), Ok(()));

        fs::write(&gi, b"target/\n\xff\n").unwrap();
        let not_utf8 = validate_ignore_file_readable_and_valid(root, &gi).unwrap_err();
        assert!(
            not_utf8.contains("invalid UTF-8"),
            "bytes are read before any cached result is reused: {not_utf8}"
        );

        fs::write(&gi, "[z-a]\n").unwrap();
        assert_eq!(
            validate_ignore_file_readable_and_valid(root, &gi),
            malformed,
            "returning to the malformed bytes must report the same error"
        );

        fs::remove_file(&gi).unwrap();
        assert_eq!(validate_ignore_file_readable_and_valid(root, &gi), Ok(()));
    }

    #[test]
    fn ignore_file_validation_parses_the_bytes_it_caches() {
        let fresh_dir = tempdir().unwrap();
        let fresh_gi = fresh_dir.path().join(".gitignore");
        fs::write(&fresh_gi, "target/\n").unwrap();
        let fresh = validate_ignore_file_readable_and_valid(fresh_dir.path(), &fresh_gi);
        assert_eq!(fresh, Ok(()));

        // A root with no cached entry: the file goes away after its bytes were
        // read but before they are parsed.
        let dir = tempdir().unwrap();
        let root = dir.path();
        let gi = root.join(".gitignore");
        fs::write(&gi, "target/\n").unwrap();
        let bytes = read_ignore_file_utf8(&gi).unwrap().unwrap();
        fs::remove_file(&gi).unwrap();
        assert_eq!(
            validate_ignore_bytes(root, &gi, bytes),
            fresh,
            "the result stored with these bytes must come from these bytes"
        );

        fs::write(&gi, "target/\n").unwrap();
        assert_eq!(
            validate_ignore_file_readable_and_valid(root, &gi),
            fresh,
            "restoring identical bytes must match a fresh validation"
        );
    }

    #[test]
    fn compiling_ignore_bytes_matches_gitignore_builder_add() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let gi = root.join(".gitignore");
        let cases: [&[u8]; 9] = [
            b"",
            b"target/\n*.o\n",
            b"\xef\xbb\xbf[z-a]\n",
            b"ok\r\n[z-a]\r\nalso\r",
            b"# [z-a]\n\n  \n[z-a]\nx\n{a,b\n",
            b"[z-a]",
            b"a\rb\n[\n",
            b"!keep\n/abs\\ \n",
            b"\n\xef\xbb\xbf[z-a]\n",
        ];
        for case in cases {
            fs::write(&gi, case).unwrap();
            let mut builder = GitignoreBuilder::new(root);
            let expected = match builder.add(&gi) {
                Some(err) => Err(err.to_string()),
                None => builder.build().map(|_| ()).map_err(|err| err.to_string()),
            };
            assert_eq!(
                compile_ignore_bytes(root, &gi, case),
                expected,
                "{:?}",
                String::from_utf8_lossy(case)
            );
        }
    }

    #[test]
    fn explicit_subtree_start_matches_root_walk_ignore_parity() {
        // 1. Nested .git marker must NOT stop outer .gitignore under require_git(false).
        let dir = tempdir().unwrap();
        let root = dir.path();
        fs::write(root.join(".gitignore"), "sub/blocked/\n").unwrap();
        fs::create_dir_all(root.join("sub/.git")).unwrap();
        fs::create_dir_all(root.join("sub/blocked")).unwrap();
        fs::write(root.join("sub/blocked/a.rs"), "fn a() {}").unwrap();
        fs::create_dir_all(root.join("sub/kept")).unwrap();
        fs::write(root.join("sub/kept/b.rs"), "fn b() {}").unwrap();

        let root_walk = walk_files_bounded(root, root, 100, None);
        let explicit_blocked = walk_files_bounded(root, &root.join("sub/blocked"), 100, None);
        let explicit_kept = walk_files_bounded(root, &root.join("sub/kept"), 100, None);
        assert_eq!(root_walk.files, vec!["sub/kept/b.rs".to_string()]);
        assert_eq!(
            explicit_blocked.files,
            Vec::<String>::new(),
            "explicit start under nested .git must match root walk"
        );
        assert_eq!(explicit_kept.files, vec!["sub/kept/b.rs".to_string()]);

        // 2. Non-git repo honors .gitignore identically for root and explicit start.
        let nongit = tempdir().unwrap();
        let ng_root = nongit.path();
        fs::write(ng_root.join(".gitignore"), "gen/\n").unwrap();
        fs::create_dir_all(ng_root.join("gen/deep")).unwrap();
        fs::write(ng_root.join("gen/deep/x.rs"), "fn x() {}").unwrap();
        assert_eq!(
            walk_files_bounded(ng_root, ng_root, 100, None).files,
            walk_files_bounded(ng_root, &ng_root.join("gen/deep"), 100, None).files
        );

        // 3. Linked worktree consults ONLY shared commondir info/exclude, matching WalkBuilder.
        let wt = tempdir().unwrap();
        let main = wt.path().join("main");
        let linked = wt.path().join("linked");
        fs::create_dir_all(main.join("private_dir")).unwrap();
        fs::create_dir_all(main.join("shared_dir")).unwrap();
        fs::write(main.join("private_dir/a.rs"), "fn a() {}").unwrap();
        fs::write(main.join("shared_dir/b.rs"), "fn b() {}").unwrap();
        let git = |cwd: &Path, args: &[&str]| {
            let out = std::process::Command::new("git")
                .current_dir(cwd)
                .args([
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.com",
                    "-c",
                    "commit.gpgsign=false",
                    "-c",
                    "core.hooksPath=/dev/null",
                ])
                .args(args)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_INDEX_FILE")
                .output()
                .expect("git runs");
            assert!(
                out.status.success(),
                "git {args:?} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        };
        git(&main, &["init", "-q"]);
        git(&main, &["add", "."]);
        git(&main, &["commit", "-qm", "init"]);
        git(&main, &["worktree", "add", "-q", linked.to_str().unwrap()]);
        // Write a private worktree-only info/exclude AND a shared commondir info/exclude.
        let dot_git_raw = fs::read_to_string(linked.join(".git")).unwrap();
        let private_gitdir = PathBuf::from(
            dot_git_raw
                .lines()
                .next()
                .unwrap()
                .strip_prefix("gitdir: ")
                .unwrap(),
        );
        fs::create_dir_all(private_gitdir.join("info")).unwrap();
        fs::write(private_gitdir.join("info/exclude"), "private_dir/\n").unwrap();
        fs::write(main.join(".git/info/exclude"), "shared_dir/\n").unwrap();

        let root_wt = walk_files_bounded(&linked, &linked, 100, None);
        let explicit_private = walk_files_bounded(&linked, &linked.join("private_dir"), 100, None);
        let explicit_shared = walk_files_bounded(&linked, &linked.join("shared_dir"), 100, None);
        assert_eq!(root_wt.files, vec!["private_dir/a.rs".to_string()]);
        assert_eq!(
            explicit_private.files,
            vec!["private_dir/a.rs".to_string()],
            "explicit start must match WalkBuilder and ignore private worktree exclude"
        );
        assert!(
            explicit_shared.files.is_empty(),
            "explicit start must match WalkBuilder and honor shared commondir exclude"
        );
    }

    #[cfg(unix)]
    #[test]
    fn invalid_utf8_ignore_file_and_symlinked_or_relative_gitdir_match_walker() {
        // 1. Invalid UTF-8 in .ignore must surface as a walk error on both root and explicit starts.
        let utf8_dir = tempdir().unwrap();
        let utf8_root = utf8_dir.path();
        fs::create_dir_all(utf8_root.join(".hidden_routes")).unwrap();
        fs::write(utf8_root.join(".hidden_routes/server.js"), "// route").unwrap();
        fs::write(utf8_root.join(".ignore"), b"\xff\xfe\n").unwrap();

        let root_utf8 = walk_files_bounded(utf8_root, utf8_root, 100, None);
        assert!(
            !root_utf8.errors.is_empty(),
            "invalid UTF-8 .ignore must record a walk error"
        );
        let explicit_utf8 =
            walk_files_bounded(utf8_root, &utf8_root.join(".hidden_routes"), 100, None);
        assert!(
            !explicit_utf8.errors.is_empty(),
            "explicit start under invalid UTF-8 .ignore must record an error"
        );

        // 2. Symlinked .gitignore and .ignore files must apply identically on root & explicit starts.
        let sym_dir = tempdir().unwrap();
        let sym_root = sym_dir.path();
        let rules = tempdir().unwrap();
        fs::write(rules.path().join("gi_rules"), "blocked_gi/\n").unwrap();
        fs::write(rules.path().join("ig_rules"), "blocked_ig/\n").unwrap();
        symlink(rules.path().join("gi_rules"), sym_root.join(".gitignore")).unwrap();
        symlink(rules.path().join("ig_rules"), sym_root.join(".ignore")).unwrap();
        fs::create_dir_all(sym_root.join("blocked_gi/sub")).unwrap();
        fs::write(sym_root.join("blocked_gi/sub/a.rs"), "fn a() {}").unwrap();
        fs::create_dir_all(sym_root.join("blocked_ig/sub")).unwrap();
        fs::write(sym_root.join("blocked_ig/sub/b.rs"), "fn b() {}").unwrap();
        fs::create_dir_all(sym_root.join("kept")).unwrap();
        fs::write(sym_root.join("kept/c.rs"), "fn c() {}").unwrap();

        let root_sym = walk_files_bounded(sym_root, sym_root, 100, None);
        assert_eq!(root_sym.files, vec!["kept/c.rs".to_string()]);
        assert!(
            walk_files_bounded(sym_root, &sym_root.join("blocked_gi/sub"), 100, None)
                .files
                .is_empty(),
            "explicit start must honor symlinked .gitignore identically to WalkBuilder"
        );
        assert!(
            walk_files_bounded(sym_root, &sym_root.join("blocked_ig/sub"), 100, None)
                .files
                .is_empty(),
            "explicit start must honor symlinked .ignore identically to WalkBuilder"
        );

        // 3. Linked worktree with relative `gitdir:` must match WalkBuilder identically.
        let rel_dir = tempdir().unwrap();
        let main = rel_dir.path().join("main");
        let linked = rel_dir.path().join("linked");
        fs::create_dir_all(main.join(".git/info")).unwrap();
        fs::create_dir_all(main.join(".git/worktrees/linked")).unwrap();
        fs::write(main.join(".git/worktrees/linked/commondir"), "../..\n").unwrap();
        fs::write(main.join(".git/info/exclude"), "sub/\n").unwrap();
        fs::create_dir_all(linked.join("sub")).unwrap();
        fs::write(
            linked.join(".git"),
            "gitdir: ../main/.git/worktrees/linked\n",
        )
        .unwrap();
        fs::write(linked.join("sub/a.rs"), "fn a() {}").unwrap();

        let root_rel = walk_files_bounded(&linked, &linked, 100, None);
        let explicit_rel = walk_files_bounded(&linked, &linked.join("sub"), 100, None);
        assert_eq!(
            explicit_rel.files, root_rel.files,
            "relative worktree gitdir must agree between root walk and explicit subtree start"
        );
    }

    #[test]
    fn root_walk_validates_inherited_ancestor_ignore_files() {
        let outer = tempdir().unwrap();
        let root = outer.path().join("repo");
        fs::create_dir_all(root.join(".hidden")).unwrap();
        fs::write(root.join(".hidden/a.rs"), "fn a() {}").unwrap();
        fs::write(outer.path().join(".ignore"), b"\xff\xfe\n").unwrap();

        let walked = walk_files_bounded(&root, &root, 100, None);
        assert!(
            !walked.errors.is_empty(),
            "root walk must surface invalid UTF-8 in inherited parent .ignore"
        );
        let listed = list_dir_children_outcome(&root, &root, None, false, &|_| true);
        assert!(
            !listed.errors.is_empty(),
            "root dir listing must surface invalid UTF-8 in inherited parent .ignore"
        );
    }

    #[test]
    fn commondir_preserves_trailing_space_matching_walker() {
        let dir = tempdir().unwrap();
        let shared_common = dir.path().join("common ");
        let worktree_git = dir.path().join("wt_git");
        let linked = dir.path().join("linked");
        fs::create_dir_all(shared_common.join("info")).unwrap();
        fs::write(shared_common.join("info/exclude"), "blocked/\n").unwrap();
        fs::create_dir_all(&worktree_git).unwrap();
        fs::write(
            worktree_git.join("commondir"),
            format!("{}\n", shared_common.display()),
        )
        .unwrap();
        fs::create_dir_all(linked.join("blocked")).unwrap();
        fs::write(linked.join("blocked/secret.rs"), "fn s() {}").unwrap();
        fs::create_dir_all(linked.join("kept")).unwrap();
        fs::write(linked.join("kept/ok.rs"), "fn ok() {}").unwrap();
        fs::write(
            linked.join(".git"),
            format!("gitdir: {}\n", worktree_git.display()),
        )
        .unwrap();

        let root_walk = walk_files_bounded(&linked, &linked, 100, None);
        assert!(root_walk.errors.is_empty(), "{:?}", root_walk.errors);
        assert_eq!(root_walk.files, vec!["kept/ok.rs".to_string()]);

        let explicit_blocked = walk_files_bounded(&linked, &linked.join("blocked"), 100, None);
        assert!(
            explicit_blocked.errors.is_empty(),
            "{:?}",
            explicit_blocked.errors
        );
        assert!(
            explicit_blocked.files.is_empty(),
            "explicit subtree start must preserve trailing space in commondir to match root walk: {:?}",
            explicit_blocked.files
        );
    }

    #[test]
    fn walk_files_bounded_matching_caps_only_matching_candidates_and_keeps_errors() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        for i in 0..20 {
            fs::write(root.join(format!("note_{i:02}.txt")), "text").unwrap();
        }
        fs::write(root.join("app.py"), "print('hi')\n").unwrap();

        let py_only = walk_files_bounded_matching(root, root, 5, None, |r| r.ends_with(".py"));
        assert!(!py_only.truncated, "non-.py files must not trigger .py cap");
        assert!(py_only.errors.is_empty(), "{:?}", py_only.errors);
        assert_eq!(py_only.files, vec!["app.py".to_string()]);

        let txt_capped = walk_files_bounded_matching(root, root, 5, None, |r| r.ends_with(".txt"));
        assert!(
            txt_capped.truncated,
            "matching candidates exceeding cap must still report truncated"
        );
        assert_eq!(txt_capped.files.len(), 5);

        // Traversal/ignore errors still surface even when no files exceed the cap.
        fs::create_dir_all(root.join("bad")).unwrap();
        fs::write(root.join("bad/.ignore"), b"\xff\xfe\n").unwrap();
        let with_err = walk_files_bounded_matching(root, root, 5, None, |r| r.ends_with(".py"));
        assert!(!with_err.truncated);
        assert!(
            !with_err.errors.is_empty(),
            "filtered bounded walk must still surface ignore/traversal errors"
        );
    }

    #[cfg(unix)]
    #[test]
    fn ignored_unreadable_ancestor_prunes_cleanly_while_eligible_unreadable_surfaces_error() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let root = dir.path();
        fs::write(root.join(".gitignore"), "/private/\n").unwrap();
        let private_dir = root.join("private");
        let open_dir = root.join("open_dir");
        let searchable_unreadable = root.join("searchable_unreadable");
        fs::create_dir_all(private_dir.join("nested")).unwrap();
        fs::write(private_dir.join("nested/secret.rs"), "fn s() {}").unwrap();
        fs::create_dir_all(open_dir.join("nested")).unwrap();
        fs::write(open_dir.join("nested/visible.rs"), "fn v() {}").unwrap();
        fs::create_dir_all(&searchable_unreadable).unwrap();

        fs::set_permissions(&private_dir, fs::Permissions::from_mode(0o000)).unwrap();
        fs::set_permissions(&open_dir, fs::Permissions::from_mode(0o000)).unwrap();
        // Mode 0o111 allows stat/lookup of `.ignore`/`.gitignore` (yielding NotFound)
        // while denying `read_dir`, isolating the directory-read PermissionDenied check.
        fs::set_permissions(&searchable_unreadable, fs::Permissions::from_mode(0o111)).unwrap();

        struct Restore(Vec<PathBuf>);
        impl Drop for Restore {
            fn drop(&mut self) {
                for p in &self.0 {
                    let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o755));
                }
            }
        }
        let _guard = Restore(vec![
            private_dir.clone(),
            open_dir.clone(),
            searchable_unreadable.clone(),
        ]);

        if fs::read_dir(&private_dir).is_ok() {
            // Running with root/CAP_DAC_OVERRIDE bypasses restrictive directory permissions.
            return;
        }

        let ignored_walk = walk_files_bounded(root, &private_dir.join("nested"), 100, None);
        assert!(
            ignored_walk.errors.is_empty(),
            "gitignored unreadable ancestor must be pruned without error: {:?}",
            ignored_walk.errors
        );
        assert!(ignored_walk.files.is_empty());

        let ignored_list =
            list_dir_children_outcome(root, &private_dir.join("nested"), None, false, &|_| true);
        assert!(
            ignored_list.errors.is_empty(),
            "listing under gitignored unreadable ancestor must prune cleanly: {:?}",
            ignored_list.errors
        );
        assert!(ignored_list.files.is_empty());

        let ctx = MapperContext::for_root(root);
        fs::create_dir_all(root.join("ok_dir")).unwrap();
        assert!(ctx.is_eligible_dir(&root.join("ok_dir")));
        assert!(
            ctx.take_walk_issues().is_empty(),
            "unrelated eligible sibling must not inherit unreadable sibling errors"
        );

        assert!(!ctx.is_eligible_dir(&private_dir));
        assert!(!ctx.is_eligible_dir(&private_dir.join("nested")));
        assert!(
            ctx.take_walk_issues().is_empty(),
            "direct and nested eligibility checks on gitignored unreadable dir must not record errors"
        );

        let eligible_walk = walk_files_bounded(root, &open_dir.join("nested"), 100, None);
        assert!(
            !eligible_walk.errors.is_empty(),
            "eligible unreadable ancestor must surface PermissionDenied on subtree walk"
        );

        let eligible_list =
            list_dir_children_outcome(root, &open_dir.join("nested"), None, false, &|_| true);
        assert!(
            !eligible_list.errors.is_empty(),
            "eligible unreadable ancestor must surface PermissionDenied on subtree listing"
        );

        assert!(!ctx.is_eligible_dir(&searchable_unreadable));
        let direct_issues = ctx.take_walk_issues();
        assert!(
            direct_issues
                .iter()
                .any(|e| e.contains("cannot read `searchable_unreadable`")),
            "direct eligibility check on 0o111 searchable-unreadable dir must report read_dir PermissionDenied: {direct_issues:?}"
        );

        assert!(ctx.is_eligible_dir(&root.join("ok_dir")));
        assert!(
            ctx.take_walk_issues().is_empty(),
            "re-checking ok_dir must not replay searchable_unreadable errors"
        );

        assert!(!ctx.is_eligible_dir(&open_dir.join("nested")));
        assert!(
            !ctx.take_walk_issues().is_empty(),
            "eligibility check under eligible unreadable ancestor must record PermissionDenied"
        );
    }

    #[test]
    fn admitted_child_malformed_gitignore_surfaces_parse_error_on_direct_eligibility() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("routes")).unwrap();
        fs::write(root.join("routes/.gitignore"), "[z-a]\n").unwrap();
        fs::write(root.join("routes/web.php"), "<?php\n").unwrap();
        fs::create_dir_all(root.join("app")).unwrap();

        let ctx = MapperContext::for_root(root);
        assert!(
            ctx.is_eligible_dir(&root.join("app")),
            "healthy sibling must remain eligible"
        );
        assert!(
            ctx.take_walk_issues().is_empty(),
            "healthy sibling must not inherit routes/.gitignore parse error"
        );

        assert!(
            !ctx.is_eligible_dir(&root.join("routes")),
            "malformed routes/.gitignore must reject direct eligibility"
        );
        let issues = ctx.take_walk_issues();
        assert!(
            !issues.is_empty(),
            "malformed routes/.gitignore must record a parse error"
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_replacement_after_parent_snapshot_is_rejected_without_reading_target() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let outside = tempdir().unwrap();
        // Put invalid UTF-8 .ignore in external dir so following the symlink would leak an error.
        fs::write(outside.path().join(".ignore"), b"\xff\xfe\n").unwrap();
        fs::create_dir_all(outside.path().join("leaf")).unwrap();
        fs::write(outside.path().join("leaf/.ignore"), b"\xff\xfe\n").unwrap();

        fs::create_dir_all(root.join("packages/pkg")).unwrap();
        fs::create_dir_all(root.join("packages/warm_pkg")).unwrap();
        fs::create_dir_all(root.join("packages/nested/leaf")).unwrap();
        let ctx = MapperContext::for_root(root);
        let listed = ctx.list_dir_subdirs(&root.join("packages"));
        assert_eq!(
            listed,
            vec![
                "packages/nested".to_string(),
                "packages/pkg".to_string(),
                "packages/warm_pkg".to_string(),
            ]
        );

        // Case 1: parent snapshot warm, child self-check cold.
        fs::remove_dir(root.join("packages/pkg")).unwrap();
        symlink(outside.path(), root.join("packages/pkg")).unwrap();
        assert!(
            !ctx.is_eligible_dir(&root.join("packages/pkg")),
            "post-snapshot symlink replacement must be rejected"
        );
        assert!(
            ctx.take_walk_issues().is_empty(),
            "rejected symlink replacement must not read external target or record errors"
        );

        // Case 2: child eligibility cache warm before child is replaced by a symlink.
        assert!(
            ctx.is_eligible_dir(&root.join("packages/warm_pkg")),
            "real directory must initially pass eligibility"
        );
        assert!(ctx.take_walk_issues().is_empty());
        fs::remove_dir(root.join("packages/warm_pkg")).unwrap();
        symlink(outside.path(), root.join("packages/warm_pkg")).unwrap();
        assert!(
            !ctx.is_eligible_dir(&root.join("packages/warm_pkg")),
            "cached eligible child replaced by symlink must be rejected on recheck"
        );
        assert!(
            ctx.take_walk_issues().is_empty(),
            "rechecking symlink-replaced child must not record errors"
        );

        // Case 3: child eligibility cache warm before an ancestor component is replaced by a symlink.
        assert!(
            ctx.is_eligible_dir(&root.join("packages/nested/leaf")),
            "real nested directory must initially pass eligibility"
        );
        assert!(ctx.take_walk_issues().is_empty());
        fs::remove_dir_all(root.join("packages/nested")).unwrap();
        symlink(outside.path(), root.join("packages/nested")).unwrap();
        assert!(
            !ctx.is_eligible_dir(&root.join("packages/nested/leaf")),
            "cached eligible child under symlink-replaced ancestor must be rejected on recheck"
        );
        assert!(
            ctx.take_walk_issues().is_empty(),
            "rechecking child under symlink-replaced ancestor must not record errors"
        );
    }

    #[test]
    fn sibling_dir_eligibility_checks_share_one_parent_traversal() {
        let dir = tempdir().unwrap();
        let root = dir.path();
        fs::write(root.join(".gitignore"), "packages/ignored_pkg/\n").unwrap();
        for i in 0..200 {
            fs::create_dir_all(root.join(format!("packages/pkg_{i:03}"))).unwrap();
        }
        fs::create_dir_all(root.join("packages/ignored_pkg")).unwrap();

        let ctx = MapperContext::for_root(root);
        let listed = ctx.list_dir_subdirs(&root.join("packages"));
        assert_eq!(listed.len(), 200);
        assert_eq!(
            ctx.dir_snapshot_loads(),
            1,
            "listing packages/ must perform exactly 1 parent traversal"
        );
        for i in 0..200 {
            assert!(ctx.is_eligible_dir(&root.join(format!("packages/pkg_{i:03}"))));
        }
        assert!(!ctx.is_eligible_dir(&root.join("packages/ignored_pkg")));
        assert!(!ctx.is_eligible_dir(&root.join("packages/missing_pkg")));
        assert_eq!(
            ctx.dir_snapshot_loads(),
            1,
            "all 202 sibling eligibility checks under packages/ must hit the single cached parent snapshot"
        );
    }
}
