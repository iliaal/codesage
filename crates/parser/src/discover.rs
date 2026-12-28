use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::mpsc;
use std::time::Instant;

use anyhow::Result;
use codesage_protocol::stat_cache::{CachedFileHash, FileStat};
use codesage_protocol::{CoverageSurvey, FileInfo, Language};
use globset::{Glob, GlobSet, GlobSetBuilder};
use sha2::{Digest, Sha256};

use crate::detect::{
    SHEBANG_PREFIX_BYTES, detect_language_from_shebang, detect_language_with_dialect,
    is_extensionless,
};
use crate::source::{IndexableFile, read_indexable_file_prefix};

/// Bound per-file allocation even when generated files evade exclusion patterns.
pub const MAX_INDEXABLE_FILE_BYTES: u64 = 10 * 1024 * 1024;

/// Canonical `files.content_hash`; drift checks must use the same hash.
pub fn content_hash(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub fn build_exclude_set(patterns: &[String]) -> Result<GlobSet> {
    let mut builder = GlobSetBuilder::new();
    for pattern in patterns {
        builder.add(Glob::new(pattern)?);
    }
    Ok(builder.build()?)
}

pub fn discover_files_with_excludes(
    root: &Path,
    exclude_patterns: &[String],
) -> Result<Vec<FileInfo>> {
    Ok(discover_files_report_with_excludes(root, exclude_patterns)?.files)
}

pub struct DiscoveryReport {
    pub files: Vec<FileInfo>,
    pub failed_paths: Vec<String>,
    pub hash_cache: HashMap<String, CachedFileHash>,
    pub hashes_reused: usize,
    pub bytes_hashed: u64,
}

pub fn discover_files_report_with_excludes(
    root: &Path,
    exclude_patterns: &[String],
) -> Result<DiscoveryReport> {
    discover_files_report_with_cache(root, exclude_patterns, &HashMap::new())
}

pub fn discover_files_report_with_cache(
    root: &Path,
    exclude_patterns: &[String],
    cache: &HashMap<String, CachedFileHash>,
) -> Result<DiscoveryReport> {
    discover_files_report_with_context(root, exclude_patterns, cache, &[])
}

pub fn discover_files_report_with_context(
    root: &Path,
    exclude_patterns: &[String],
    cache: &HashMap<String, CachedFileHash>,
    previous: &[FileInfo],
) -> Result<DiscoveryReport> {
    let excludes = if exclude_patterns.is_empty() {
        None
    } else {
        Some(build_exclude_set(exclude_patterns)?)
    };

    let walker = discover_walker(root, excludes.clone()).build_parallel();
    let previous_python: HashSet<&str> = previous
        .iter()
        .filter(|file| file.language == Language::Python && is_extensionless(Path::new(&file.path)))
        .map(|file| file.path.as_str())
        .collect();

    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let (tx, rx) = mpsc::channel::<FileInfo>();
    let (failed_tx, failed_rx) = mpsc::channel::<String>();
    let (cache_tx, cache_rx) = mpsc::channel();
    let root = root.to_path_buf();

    walker.run(|| {
        let tx = tx.clone();
        let failed_tx = failed_tx.clone();
        let cache_tx = cache_tx.clone();
        let excludes = excludes.clone();
        let first_err = &first_err;
        let previous_python = &previous_python;
        let root = root.clone();
        Box::new(move |entry| {
            use ignore::WalkState;
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    let mut slot = first_err.lock().unwrap();
                    if slot.is_none() {
                        *slot = Some(anyhow::Error::new(e));
                    }
                    return WalkState::Quit;
                }
            };
            if !entry.file_type().is_some_and(|ft| ft.is_file()) {
                return WalkState::Continue;
            }
            let path = entry.path();
            let ext_lang = detect_language_with_dialect(path, false);
            if ext_lang.is_none() && !is_extensionless(path) {
                return WalkState::Continue;
            }
            let Some(rel_path) = project_relative_path(&root, path) else {
                if ext_lang.is_some() {
                    let reason = if path.strip_prefix(&root).is_ok() {
                        "skipping discovered path unsupported by handles"
                    } else {
                        "skipping discovered path outside project root"
                    };
                    tracing::warn!(
                        root = %format_path_for_log(&root),
                        path = %format_path_for_log(path),
                        "{reason}"
                    );
                }
                return WalkState::Continue;
            };
            if let Some(ref exc) = excludes
                && exclude_matches_path(exc, &rel_path, false)
            {
                return WalkState::Continue;
            }
            let meta_len = entry.metadata().ok().map(|meta| meta.len());
            if let Some(len) = meta_len
                && len > MAX_INDEXABLE_FILE_BYTES
            {
                if ext_lang.is_some() {
                    tracing::warn!(
                        path = %rel_path,
                        bytes = len,
                        cap = MAX_INDEXABLE_FILE_BYTES,
                        "skipping oversized file"
                    );
                }
                return WalkState::Continue;
            }
            let (language, (hash, observation, reused, bytes_hashed)) = match ext_lang {
                Some(language) => {
                    let obs = match hash_indexable_file(
                        &root,
                        Path::new(&rel_path),
                        cache.get(&rel_path),
                    ) {
                        Ok(Some(c)) => c,
                        Ok(None) => {
                            tracing::warn!(
                                path = %rel_path,
                                cap = MAX_INDEXABLE_FILE_BYTES,
                                "skipping oversized file (post-read or TOCTOU growth)"
                            );
                            return WalkState::Continue;
                        }
                        Err(e) => {
                            tracing::warn!(
                                path = %rel_path,
                                error = %e,
                                "skipping unreadable file"
                            );
                            let _ = failed_tx.send(rel_path);
                            return WalkState::Continue;
                        }
                    };
                    (language, obs)
                }
                None => {
                    let was_indexed = previous_python.contains(rel_path.as_str());
                    if !was_indexed && meta_len.is_some_and(|len| len < 2) {
                        return WalkState::Continue;
                    }
                    match discover_extensionless_python(
                        was_indexed,
                        || {
                            read_indexable_file_prefix(
                                &root,
                                Path::new(&rel_path),
                                SHEBANG_PREFIX_BYTES,
                            )
                        },
                        || {
                            hash_indexable_file(
                                &root,
                                Path::new(&rel_path),
                                was_indexed.then(|| cache.get(&rel_path)).flatten(),
                            )
                        },
                    ) {
                        ExtensionlessHash::Python(obs) => (Language::Python, obs),
                        ExtensionlessHash::Skip => return WalkState::Continue,
                        ExtensionlessHash::Failed(e) => {
                            tracing::warn!(
                                path = %rel_path,
                                error = %e,
                                "skipping unreadable file"
                            );
                            let _ = failed_tx.send(rel_path);
                            return WalkState::Continue;
                        }
                    }
                }
            };
            let _ = cache_tx.send((rel_path.clone(), observation, reused, bytes_hashed));
            let is_test = is_test_like_path(&rel_path);
            if tx
                .send(FileInfo {
                    path: rel_path,
                    language,
                    content_hash: hash,
                    is_test,
                })
                .is_err()
            {
                return WalkState::Quit;
            }
            WalkState::Continue
        })
    });
    drop(tx);
    drop(failed_tx);
    drop(cache_tx);

    if let Some(err) = first_err.lock().unwrap().take() {
        return Err(err);
    }

    let mut files: Vec<FileInfo> = rx.iter().collect();
    let cpp_headers = match crate::header::unchanged_context(&files, previous) {
        Some(headers) => headers,
        None => crate::header::cpp_headers_with_context(&root, &files, previous)?,
    };
    for file in &mut files {
        if cpp_headers.contains(&file.path) {
            file.language = Language::Cpp;
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    let mut failed_paths: Vec<String> = failed_rx.iter().collect();
    failed_paths.sort();
    let mut hash_cache = HashMap::new();
    let mut hashes_reused = 0;
    let mut bytes_hashed = 0;
    for (path, entry, reused, bytes) in cache_rx {
        if let Some(entry) = entry {
            hash_cache.insert(path, entry);
        }
        hashes_reused += usize::from(reused);
        bytes_hashed += bytes;
    }
    Ok(DiscoveryReport {
        files,
        failed_paths,
        hash_cache,
        hashes_reused,
        bytes_hashed,
    })
}

fn discover_walker(root: &Path, excludes: Option<GlobSet>) -> ignore::WalkBuilder {
    let mut builder = ignore::WalkBuilder::new(root);
    builder.hidden(true).git_ignore(true);
    if let Some(excludes) = excludes {
        let root = root.to_path_buf();
        builder.filter_entry(move |entry| {
            let Ok(rel) = entry.path().strip_prefix(&root) else {
                return true;
            };
            let is_dir = entry.file_type().is_some_and(|ft| ft.is_dir());
            rel.as_os_str().is_empty() || !exclude_matches_raw_path(&excludes, rel, is_dir)
        });
    }
    builder
}

/// Find shallow Go manifests through discovery's ignore rules without parsing or
/// hashing other files. An incomplete walk cannot establish the closest root.
pub fn discover_go_manifests(
    root: &Path,
    excludes: &GlobSet,
    max_parent_depth: usize,
    deadline: Option<Instant>,
) -> Result<Option<Vec<String>>> {
    const MAX_ENTRIES: usize = 16_384;
    const MAX_MANIFESTS: usize = 128;
    let mut builder = discover_walker(root, Some(excludes.clone()));
    builder.max_depth(Some(max_parent_depth.saturating_add(1)));
    let mut paths = Vec::new();
    for (i, entry) in builder.build().enumerate() {
        codesage_protocol::work::checkpoint()?;
        if i == MAX_ENTRIES || deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Ok(None);
        }
        let Ok(entry) = entry else {
            return Ok(None);
        };
        if entry.file_name() == "go.mod"
            && entry.file_type().is_some_and(|kind| kind.is_file())
            && let Some(path) = project_relative_path(root, entry.path())
        {
            if paths.len() == MAX_MANIFESTS {
                return Ok(None);
            }
            paths.push(path);
        }
    }
    Ok(Some(paths))
}

fn now_ns() -> Option<i64> {
    i64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos(),
    )
    .ok()
}

#[cfg(unix)]
fn file_stat(meta: &std::fs::Metadata) -> Option<FileStat> {
    use std::os::unix::fs::MetadataExt;
    Some(FileStat {
        size: i64::try_from(meta.len()).ok()?,
        mtime_ns: meta
            .mtime()
            .checked_mul(1_000_000_000)?
            .checked_add(meta.mtime_nsec())?,
        ctime_ns: meta
            .ctime()
            .checked_mul(1_000_000_000)?
            .checked_add(meta.ctime_nsec())?,
    })
}

#[cfg(not(unix))]
fn file_stat(_: &std::fs::Metadata) -> Option<FileStat> {
    None
}

pub type HashObservation = (String, Option<CachedFileHash>, bool, u64);

pub fn hash_indexable_file(
    root: &Path,
    relative: &Path,
    cached: Option<&CachedFileHash>,
) -> Result<Option<HashObservation>> {
    let Some(file) = IndexableFile::open(root, relative)? else {
        return Ok(None);
    };
    let started = now_ns();
    let stat = file_stat(file.metadata());
    if let (Some(cached), Some(stat), Some(now)) = (cached, stat.as_ref(), started)
        && cached.reusable(stat, now)
    {
        file.verify()?;
        return Ok(Some((
            cached.content_hash.clone(),
            Some(cached.clone()),
            true,
            0,
        )));
    }
    let Some(source) = file.read()? else {
        return Ok(None);
    };
    let hash = source.content_hash;
    let observation = match (stat, started) {
        (Some(stat), Some(hashed_at_ns)) => Some(CachedFileHash {
            stat,
            content_hash: hash.clone(),
            hashed_at_ns,
        }),
        _ => None,
    };
    Ok(Some((hash, observation, false, source.bytes.len() as u64)))
}

enum ExtensionlessHash {
    Python(HashObservation),
    Skip,
    Failed(anyhow::Error),
}

fn is_not_found(err: &anyhow::Error) -> bool {
    err.downcast_ref::<io::Error>()
        .is_some_and(|e| e.kind() == io::ErrorKind::NotFound)
}

fn discover_extensionless_python(
    was_indexed: bool,
    probe: impl FnOnce() -> Result<Option<Vec<u8>>>,
    hash: impl FnOnce() -> Result<Option<HashObservation>>,
) -> ExtensionlessHash {
    match probe() {
        Ok(Some(prefix)) if detect_language_from_shebang(&prefix) == Some(Language::Python) => {}
        Ok(Some(_) | None) => return ExtensionlessHash::Skip,
        Err(e) => {
            return if was_indexed && !is_not_found(&e) {
                ExtensionlessHash::Failed(e)
            } else {
                ExtensionlessHash::Skip
            };
        }
    }
    match hash() {
        Ok(Some(obs)) => ExtensionlessHash::Python(obs),
        Ok(None) => ExtensionlessHash::Skip,
        Err(e) => {
            if was_indexed && !is_not_found(&e) {
                ExtensionlessHash::Failed(e)
            } else {
                ExtensionlessHash::Skip
            }
        }
    }
}

fn project_relative_path(root: &Path, path: &Path) -> Option<String> {
    codesage_protocol::Handle::relative_path(root, path)
}

fn format_path_for_log(path: &Path) -> String {
    path.to_string_lossy().escape_debug().collect()
}

pub(crate) fn exclude_matches_path(excludes: &GlobSet, rel_path: &str, is_dir: bool) -> bool {
    if excludes.is_match(rel_path) {
        return true;
    }
    if !is_dir {
        return false;
    }
    let slash = format!("{rel_path}/");
    if excludes.is_match(&slash) {
        return true;
    }
    excludes.is_match(format!("{rel_path}/_"))
}

fn read_first_line(path: &Path) -> io::Result<Option<String>> {
    io::BufReader::new(fs::File::open(path)?)
        .lines()
        .next()
        .transpose()
}

/// Match `ignore 0.4.35` discovery's path and first-line semantics for Git excludes.
pub fn git_info_exclude_path(dir: &Path) -> Result<Option<PathBuf>, String> {
    let is_missing = |err: &io::Error| {
        matches!(
            err.kind(),
            io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
        )
    };
    let dot_git = dir.join(".git");
    let meta = match fs::metadata(&dot_git) {
        Ok(meta) => meta,
        Err(err) if is_missing(&err) => return Ok(None),
        Err(err) => return Err(format!("cannot inspect `{}`: {err}", dot_git.display())),
    };
    if meta.is_dir() {
        return Ok(Some(dot_git.join("info/exclude")));
    }
    if !meta.is_file() {
        return Ok(None);
    }
    let first_line = read_first_line(&dot_git)
        .map_err(|err| format!("cannot read `{}`: {err}", dot_git.display()))?;
    let Some(gitdir_raw) = first_line
        .as_deref()
        .and_then(|line| line.strip_prefix("gitdir: "))
    else {
        return Ok(None);
    };
    // The discovery walk resolves a relative gitdir from the process working directory.
    let gitdir = PathBuf::from(gitdir_raw);
    let commondir_path = gitdir.join("commondir");
    let commondir_line = match read_first_line(&commondir_path) {
        Ok(Some(line)) => line,
        Ok(None) => return Ok(None),
        Err(err) if is_missing(&err) => return Ok(None),
        Err(err) => {
            return Err(format!("cannot read `{}`: {err}", commondir_path.display()));
        }
    };
    let commondir = if commondir_line.starts_with('.') {
        gitdir.join(commondir_line)
    } else {
        PathBuf::from(commondir_line)
    };
    Ok(Some(commondir.join("info/exclude")))
}

/// Discovery's hidden, gitignore, and configured exclusions as a path predicate
/// for watcher registration and events.
pub struct WatchFilter {
    root: PathBuf,
    excludes: Option<GlobSet>,
    directories: HashMap<PathBuf, WatchIgnoreDirectory>,
    global: ignore::gitignore::Gitignore,
}

struct WatchIgnoreDirectory {
    ignore: ignore::gitignore::Gitignore,
    gitignore: ignore::gitignore::Gitignore,
    exclude: ignore::gitignore::Gitignore,
    repository: bool,
}

impl WatchIgnoreDirectory {
    fn load(dir: &Path) -> Result<Self> {
        let load = |file: PathBuf| -> Result<ignore::gitignore::Gitignore> {
            let mut builder = ignore::gitignore::GitignoreBuilder::new(dir);
            let _ = builder.add(file);
            Ok(builder.build()?)
        };
        Ok(Self {
            ignore: load(dir.join(".ignore"))?,
            gitignore: load(dir.join(".gitignore"))?,
            exclude: git_info_exclude_path(dir)
                .ok()
                .flatten()
                .map(load)
                .transpose()?
                .unwrap_or_else(ignore::gitignore::Gitignore::empty),
            repository: dir.join(".git").exists() || dir.join(".jj").exists(),
        })
    }
}

impl WatchFilter {
    pub fn new(root: &Path, exclude_patterns: &[String]) -> Result<Self> {
        let excludes = if exclude_patterns.is_empty() {
            None
        } else {
            Some(build_exclude_set(exclude_patterns)?)
        };
        let mut filter = Self {
            root: root.to_path_buf(),
            excludes,
            directories: HashMap::new(),
            global: ignore::gitignore::Gitignore::global().0,
        };
        for parent in root.ancestors().skip(1) {
            filter
                .directories
                .insert(parent.to_path_buf(), WatchIgnoreDirectory::load(parent)?);
        }
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            filter
                .directories
                .insert(dir.clone(), WatchIgnoreDirectory::load(&dir)?);
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let Ok(file_type) = entry.file_type() else {
                    continue;
                };
                if file_type.is_dir() && !filter.is_ignored(&entry.path(), true) {
                    stack.push(entry.path());
                }
            }
        }
        Ok(filter)
    }

    /// True if `abs_path` (a descendant of the project root) should be skipped.
    /// `is_dir` distinguishes directory globs from file globs.
    pub fn is_ignored(&self, abs_path: &Path, is_dir: bool) -> bool {
        let Ok(rel) = abs_path.strip_prefix(&self.root) else {
            return false;
        };
        if rel.as_os_str().is_empty() {
            return false;
        }
        let mut path = self.root.clone();
        let mut components = rel.components().peekable();
        while let Some(component) = components.next() {
            path.push(component);
            let directory = components.peek().is_some() || is_dir;
            let relative = path.strip_prefix(&self.root).unwrap_or(&path);
            if let Some(exc) = &self.excludes
                && exclude_matches_raw_path(exc, relative, directory)
            {
                return true;
            }
            let matched = self.matched(&path, directory);
            if matched.is_ignore()
                || (matched.is_none() && component.as_os_str().to_string_lossy().starts_with('.'))
            {
                return true;
            }
        }
        false
    }

    fn matched(&self, path: &Path, is_dir: bool) -> ignore::Match<&ignore::gitignore::Glob> {
        let (mut ordinary, mut git, mut exclude) = (
            ignore::Match::None,
            ignore::Match::None,
            ignore::Match::None,
        );
        let mut repository = false;
        for parent in path.parent().into_iter().flat_map(Path::ancestors) {
            if let Some(rules) = self.directories.get(parent) {
                if ordinary.is_none() {
                    ordinary = rules.ignore.matched(path, is_dir);
                }
                if !repository {
                    if git.is_none() {
                        git = rules.gitignore.matched(path, is_dir);
                    }
                    if exclude.is_none() {
                        exclude = rules.exclude.matched(path, is_dir);
                    }
                }
                repository |= rules.repository;
            }
        }
        if !ordinary.is_none() {
            return ordinary;
        }
        let git = git.or(exclude);
        if git.is_none() && repository {
            self.global.matched(path, is_dir)
        } else {
            git
        }
    }
}

/// Tests remain indexed for callsites and fixtures, but are demoted in search
/// and excluded from co-change pairs to avoid skewing coupling rankings.
pub const TEST_LIKE_EXCLUDE_PATTERNS: &[&str] = &[
    "**/tests/**",
    "**/test/**",
    "**/__tests__/**",
    "**/Tests/**",
    "**/*Test.php",
    "**/*_test.php",
    "**/*.test.ts",
    "**/*.test.tsx",
    "**/*.test.js",
    "**/*.test.jsx",
    "**/*.test.mjs",
    "**/*.test.cjs",
    "**/*.spec.ts",
    "**/*.spec.tsx",
    "**/*.spec.js",
    "**/*.spec.jsx",
    "**/*.spec.mjs",
    "**/*.spec.cjs",
    "**/test_*.py",
    "**/*_test.py",
    "**/*_test.rs",
    "**/*_test.go",
    "**/*_tests.blood",
    // C/C++ tests often live beside production source.
    "**/*_test.cc",
    "**/*_test.cpp",
    "**/*_test.cxx",
    "**/*_test.h",
    "**/*_test.hpp",
    "**/*_benchmark.cc",
    "**/*_benchmark.cpp",
    "**/*_bench.cc",
    "**/*.phpt",
    "**/benches/**",
    "**/benchmarks/**",
];

static TEST_LIKE_GLOBSET: std::sync::OnceLock<GlobSet> = std::sync::OnceLock::new();

/// The discovery-time test heuristic: does `rel_path` match
/// [`TEST_LIKE_EXCLUDE_PATTERNS`]? Backslash separators are normalized first.
/// This is the file-level `is_test` stored on `files` and inherited by every
/// symbol in the file; the parser adds symbol-level marks on top.
pub fn is_test_like_path(rel_path: &str) -> bool {
    let set = TEST_LIKE_GLOBSET.get_or_init(|| {
        let patterns: Vec<String> = TEST_LIKE_EXCLUDE_PATTERNS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        build_exclude_set(&patterns).expect("TEST_LIKE_EXCLUDE_PATTERNS compile")
    });
    if rel_path.contains('\\') {
        set.is_match(rel_path.replace('\\', "/"))
    } else {
        set.is_match(rel_path)
    }
}

/// Discovery exclusions that also apply when the checkout has no gitignore rules.
pub const HARD_EXCLUDE_PATTERNS: &[&str] = &[
    // Third-party code
    "**/vendor/**",
    "**/node_modules/**",
    "**/bower_components/**",
    "**/jspm_packages/**",
    "**/.bundle/**",
    // Build output
    "**/dist/**",
    "**/build/**",
    "**/out/**",
    "**/target/**", // Rust, Java/Maven
    "**/_build/**", // Erlang, Elixir, OCaml
    "**/.next/**",
    "**/.nuxt/**",
    "**/.svelte-kit/**",
    "**/.turbo/**",
    "**/.vercel/**",
    "**/.parcel-cache/**",
    "**/.angular/**",
    "**/.gradle/**",
    "**/cmake-build-*/**",
    "**/CMakeFiles/**",
    "**/public/js/**",
    "**/public/build/**",
    "**/storage/framework/views/**",
    // Compiled artifacts
    "**/__pycache__/**",
    "**/*.pyc",
    "**/*.pyo",
    "**/*.class",
    "**/*.o",
    "**/*.obj",
    "**/*.a",
    "**/*.lib",
    "**/*.so",
    "**/*.dylib",
    "**/*.dll",
    "**/*.exe",
    "**/*.egg-info/**",
    // Coverage output
    "**/coverage/**",
    "**/.coverage",
    "**/htmlcov/**",
    "**/.nyc_output/**",
    "**/*.lcov",
    // Tool caches
    "**/.cache/**",
    "**/.pytest_cache/**",
    "**/.ruff_cache/**",
    "**/.mypy_cache/**",
    "**/.tox/**",
    "**/.eslintcache",
    // Bundled and generated files
    "**/*.min.js",
    "**/*.min.css",
    "**/*.min.mjs",
    "**/*.bundle.js",
    "**/*.chunk.js",
    "**/*.generated.*",
    "**/*.gen.ts",
    "**/*.gen.tsx",
    "**/*.gen.js",
    "**/*.gen.go",
    "**/*embeddings*.json",
    // Lockfiles
    "**/package-lock.json",
    "**/yarn.lock",
    "**/pnpm-lock.yaml",
    "**/bun.lockb",
    "**/composer.lock",
    "**/Cargo.lock",
    "**/poetry.lock",
    "**/Pipfile.lock",
    "**/uv.lock",
    "**/Gemfile.lock",
    "**/go.sum",
    "**/mix.lock",
    // Documentation and release notes co-change too broadly for coupling evidence.
    "**/docs/**",
    "**/doc/**",
    "**/site/**",  // mkdocs default output
    "**/_site/**", // jekyll
    "**/NEWS",
    "**/NEWS.md",
    "**/UPGRADING",
    "**/UPGRADING.md",
    "**/UPGRADING.INTERNALS",
    "**/CHANGELOG",
    "**/CHANGELOG.md",
    "**/CHANGELOG.txt",
    "**/CHANGES",
    "**/CHANGES.md",
    "**/HISTORY",
    "**/HISTORY.md",
    "**/RELEASE_NOTES",
    "**/RELEASE_NOTES.md",
    // Editor state
    "**/.idea/**",
    "**/.vscode/**",
    "**/.vs/**",
    "**/*.swp",
    "**/*.swo",
    "**/.DS_Store",
];

/// `[index].exclude_patterns` extends these defaults. Tests remain indexed.
pub const DEFAULT_EXCLUDE_PATTERNS: &[&str] = HARD_EXCLUDE_PATTERNS;

#[cfg(test)]
mod watch_filter_tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn touch(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, "").unwrap();
    }

    #[test]
    fn watch_filter_respects_gitignore_excludes_and_hidden() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::write(root.join(".gitignore"), "generated/\n*.gen.rs\n").unwrap();
        touch(&root.join("src/main.rs"));
        touch(&root.join("generated/out.rs"));
        touch(&root.join("api.gen.rs"));
        touch(&root.join("target/debug/x.rs"));
        touch(&root.join(".hidden/x.rs"));

        let filter = WatchFilter::new(root, &["**/target/**".to_string()]).unwrap();

        assert!(!filter.is_ignored(&root.join("src/main.rs"), false));
        assert!(filter.is_ignored(&root.join("generated"), true));
        assert!(filter.is_ignored(&root.join("generated/out.rs"), false));
        assert!(filter.is_ignored(&root.join("api.gen.rs"), false));
        assert!(filter.is_ignored(&root.join("target/debug/x.rs"), false));
        assert!(filter.is_ignored(&root.join(".hidden/x.rs"), false));
    }

    #[test]
    fn watch_filter_empty_excludes_still_applies_gitignore() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::write(root.join(".gitignore"), "build/\n").unwrap();
        let filter = WatchFilter::new(root, &[]).unwrap();
        assert!(filter.is_ignored(&root.join("build/artifact.rs"), false));
        assert!(!filter.is_ignored(&root.join("lib.rs"), false));
    }

    #[test]
    fn project_relative_path_fails_closed_outside_root() {
        let dir = TempDir::new().unwrap();
        let root = dir.path().join("root");
        let outside = dir.path().join("outside.rs");

        assert!(project_relative_path(&root, &outside).is_none());
        assert_eq!(
            project_relative_path(&root, &root.join("src/lib.rs")).as_deref(),
            Some("src/lib.rs")
        );
    }

    #[cfg(unix)]
    #[test]
    fn discover_rejects_posix_filenames_that_cannot_form_valid_handles() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        touch(&root.join("src/ok.rs"));
        touch(&root.join("src/a\\b.rs"));
        touch(&root.join("src/bad\nname.rs"));

        assert!(project_relative_path(root, &root.join("src/a\\b.rs")).is_none());
        assert!(project_relative_path(root, &root.join("src/bad\nname.rs")).is_none());

        let report = discover_files_report_with_excludes(root, &[]).unwrap();
        let paths: Vec<&str> = report.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(paths, vec!["src/ok.rs"]);
        assert!(
            report.failed_paths.is_empty(),
            "intentionally skipped unsupported filenames must stay out of failed_paths: {:?}",
            report.failed_paths
        );
        assert!(
            report
                .files
                .iter()
                .all(|f| codesage_protocol::Handle::is_valid_path(&f.path))
        );

        let survey = survey_coverage(root, &[]).unwrap();
        assert_eq!(survey.covered_total, 1);
        assert_eq!(
            survey.unsupported_paths, 2,
            "coverage survey must disclose skipped unsupported filenames"
        );
    }

    #[test]
    fn format_path_for_log_escapes_newlines_and_control_chars() {
        let formatted = format_path_for_log(Path::new("src/bad\nname\r\x1b[31m.rs"));
        assert!(
            !formatted.chars().any(char::is_control),
            "log representation must not contain raw control chars: {formatted:?}"
        );
        assert!(formatted.contains("\\n"), "{formatted}");
        assert!(formatted.contains("\\r"), "{formatted}");
    }

    #[test]
    fn extensionless_transient_read_and_interrupted_errors_preserve_indexed_rows() {
        fn interrupted<T>() -> Result<T> {
            Err(io::Error::new(io::ErrorKind::Interrupted, "changed").into())
        }
        fn transient<T>() -> Result<T> {
            Err(io::Error::other("transient io").into())
        }
        fn missing<T>() -> Result<T> {
            Err(io::Error::new(io::ErrorKind::NotFound, "gone").into())
        }

        assert!(matches!(
            discover_extensionless_python(true, interrupted, || unreachable!()),
            ExtensionlessHash::Failed(_)
        ));
        assert!(matches!(
            discover_extensionless_python(true, transient, || unreachable!()),
            ExtensionlessHash::Failed(_)
        ));
        assert!(matches!(
            discover_extensionless_python(
                true,
                || Ok(Some(b"#!/usr/bin/env python3\n".to_vec())),
                interrupted,
            ),
            ExtensionlessHash::Failed(_)
        ));
        assert!(matches!(
            discover_extensionless_python(true, missing, || unreachable!()),
            ExtensionlessHash::Skip
        ));
        assert!(matches!(
            discover_extensionless_python(
                true,
                || Ok(Some(b"#!/usr/bin/env bash\n".to_vec())),
                || unreachable!(),
            ),
            ExtensionlessHash::Skip
        ));
        assert!(matches!(
            discover_extensionless_python(false, interrupted, || unreachable!()),
            ExtensionlessHash::Skip
        ));
        assert!(matches!(
            discover_extensionless_python(false, transient, || unreachable!()),
            ExtensionlessHash::Skip
        ));
    }
}

/// True when a path, or any directory above it, matches an exclude glob.
///
/// Mirrors the outcome of the indexer's `filter_entry` pruning without
/// pruning: a glob naming a directory removes everything beneath it.
fn path_or_ancestor_excluded(excludes: &GlobSet, rel_path: &str) -> bool {
    if exclude_matches_path(excludes, rel_path, false) {
        return true;
    }
    let mut prefix = String::new();
    for segment in rel_path
        .split('/')
        .rev()
        .skip(1)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
    {
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(segment);
        if exclude_matches_path(excludes, &prefix, true) {
            return true;
        }
    }
    false
}

/// Native-path counterpart to [`path_or_ancestor_excluded`] for paths rejected
/// by [`project_relative_path`]: walks native `Path::components()` so Windows
/// separators match directory globs without splitting Unix filenames on `\`.
fn raw_path_or_ancestor_excluded(excludes: &GlobSet, raw_rel: &Path) -> bool {
    let mut prefix = PathBuf::new();
    let mut components = raw_rel.components().peekable();
    while let Some(component) = components.next() {
        let std::path::Component::Normal(seg) = component else {
            continue;
        };
        prefix.push(seg);
        let is_dir = components.peek().is_some();
        if exclude_matches_raw_path(excludes, &prefix, is_dir) {
            return true;
        }
    }
    false
}

fn exclude_matches_raw_path(excludes: &GlobSet, rel: &Path, is_dir: bool) -> bool {
    if excludes.is_match(rel) {
        return true;
    }
    if !is_dir {
        return false;
    }
    if excludes.is_match(rel.join("_")) {
        return true;
    }
    let mut slash = rel.as_os_str().to_os_string();
    slash.push("/");
    excludes.is_match(Path::new(&slash))
}

/// Walk `root` and report coverage without hashing file contents.
/// C++ include evidence is read when ambiguous headers are present.
///
/// Keep diagnostic-only counting off the incremental indexing path.
pub fn survey_coverage(root: &Path, exclude_patterns: &[String]) -> Result<CoverageSurvey> {
    let excludes = if exclude_patterns.is_empty() {
        None
    } else {
        Some(build_exclude_set(exclude_patterns)?)
    };
    let probe_extensionless =
        |path: &Path, rel_path: &str, meta_len: Option<u64>| -> Option<Language> {
            if !is_extensionless(path)
                || meta_len.is_some_and(|len| !(2..=MAX_INDEXABLE_FILE_BYTES).contains(&len))
            {
                return None;
            }
            let prefix =
                read_indexable_file_prefix(root, Path::new(rel_path), SHEBANG_PREFIX_BYTES)
                    .ok()??;
            detect_language_from_shebang(&prefix)
        };

    // Descend excluded directories to count files, then apply ancestor exclusions
    // to match indexing's pruned walk (e.g. bare `vendor` excludes `vendor/dep.rs`).
    let make_walker = |honor_gitignore: bool| {
        let mut builder = ignore::WalkBuilder::new(root);
        builder.hidden(true).git_ignore(honor_gitignore);
        builder.build()
    };

    let mut survey = CoverageSurvey::default();
    // Every path the indexing-equivalent pass accounted for, in any bucket.
    // The gitignore pass reports only what is missing from this set.
    let mut accounted: HashSet<PathBuf> = HashSet::new();
    let mut covered_files = Vec::new();

    for entry in make_walker(true) {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => {
                // Preserve partial diagnostics while disclosing traversal failures.
                survey.walk_errors += 1;
                continue;
            }
        };
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let path = entry.path();
        accounted.insert(path.to_path_buf());
        let Some(rel_path) = project_relative_path(root, path) else {
            if let Ok(raw_rel) = path.strip_prefix(root) {
                if let Some(ref exc) = excludes
                    && raw_path_or_ancestor_excluded(exc, raw_rel)
                {
                    survey.excluded += 1;
                } else {
                    survey.unsupported_paths += 1;
                }
            }
            continue;
        };

        if let Some(ref exc) = excludes
            && path_or_ancestor_excluded(exc, &rel_path)
        {
            survey.excluded += 1;
            continue;
        }

        let meta_len = entry.metadata().ok().map(|meta| meta.len());
        let Some(language) = detect_language_with_dialect(path, false)
            .or_else(|| probe_extensionless(path, &rel_path, meta_len))
        else {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| format!(".{e}"))
                .unwrap_or_else(|| "<none>".to_string());
            *survey.uncovered_by_extension.entry(ext).or_default() += 1;
            survey.uncovered_total += 1;
            continue;
        };

        // Recognized extensions still fail indexing's size and access checks.
        if let Some(len) = meta_len
            && len > MAX_INDEXABLE_FILE_BYTES
        {
            survey.oversized += 1;
            continue;
        }
        if std::fs::File::open(path).is_err() {
            survey.unreadable += 1;
            continue;
        }

        covered_files.push(FileInfo {
            path: rel_path,
            language,
            content_hash: String::new(),
            is_test: false,
        });
        *survey
            .covered_by_language
            .entry(language.to_string())
            .or_default() += 1;
        survey.covered_total += 1;
    }

    // A second walk reveals gitignored source absent from every first-pass bucket.
    for entry in make_walker(false).flatten() {
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        if accounted.contains(entry.path()) {
            continue;
        }
        let Some(rel_path) = project_relative_path(root, entry.path()) else {
            continue;
        };
        // Exclude build output from the unexpectedly gitignored source count.
        if let Some(ref exc) = excludes
            && path_or_ancestor_excluded(exc, &rel_path)
        {
            continue;
        }
        // Only report ignored files indexing could otherwise have handled;
        // an ignored .png is noise.
        let meta_len = entry.metadata().ok().map(|meta| meta.len());
        if detect_language_with_dialect(entry.path(), false).is_some()
            || probe_extensionless(entry.path(), &rel_path, meta_len).is_some()
        {
            survey.gitignored_source += 1;
        }
    }

    let c_headers = crate::header::cpp_headers(root, &covered_files)?.len();
    let cpp_key = Language::Cpp.to_string();
    let c_key = Language::C.to_string();
    if c_headers > 0 {
        if let Some(c_total) = survey.covered_by_language.get_mut(&c_key) {
            *c_total = c_total.saturating_sub(c_headers);
            if *c_total == 0 {
                survey.covered_by_language.remove(&c_key);
            }
        }
        *survey.covered_by_language.entry(cpp_key).or_default() += c_headers;
    }

    Ok(survey)
}

#[cfg(test)]
mod coverage_survey_tests {
    use super::survey_coverage;
    use std::fs;

    fn write(dir: &std::path::Path, rel: &str, body: &str) {
        let p = dir.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, body).unwrap();
    }

    #[test]
    fn counts_what_indexing_would_and_would_not_see() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "src/main.rs", "fn main() {}");
        write(r, "src/lib.rs", "pub fn a() {}");
        write(r, "app/User.php", "<?php class User {}");
        write(r, "lib/thing.rb", "class Thing; end");
        write(r, "lib/other.rb", "class Other; end");
        write(r, "App.swift", "struct App {}");
        // A shebang does not override extension-based detection.
        write(r, "bin/deploy", "#!/usr/bin/env bash\necho hi");

        let s = survey_coverage(r, &[]).unwrap();

        assert_eq!(s.covered_total, 3, "rust x2 + php x1");
        assert_eq!(s.covered_by_language.get("rust"), Some(&2));
        assert_eq!(s.covered_by_language.get("php"), Some(&1));

        assert_eq!(s.uncovered_total, 4, "2 ruby + 1 swift + 1 extensionless");
        assert_eq!(s.uncovered_by_extension.get(".rb"), Some(&2));
        assert_eq!(s.uncovered_by_extension.get(".swift"), Some(&1));
        assert_eq!(
            s.uncovered_by_extension.get("<none>"),
            Some(&1),
            "extensionless files must be reported, not silently dropped"
        );
    }

    #[test]
    fn a_recognized_file_over_the_size_cap_is_not_counted_as_covered() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "small.rs", "fn a() {}");
        let big = "x".repeat((super::MAX_INDEXABLE_FILE_BYTES + 1) as usize);
        write(r, "huge.py", &big);

        let s = survey_coverage(r, &[]).unwrap();
        assert_eq!(s.covered_total, 1, "only small.rs is indexable");
        assert_eq!(
            s.oversized, 1,
            "huge.py must be reported, not counted covered"
        );
        assert_eq!(s.covered_by_language.get("python"), None);
    }

    #[test]
    fn a_directory_shaped_exclude_prunes_its_files() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "src/main.rs", "fn main() {}");
        write(r, "vendor/dep.rs", "fn dep() {}");
        write(r, "vendor/nested/deep.rs", "fn deep() {}");

        let s = survey_coverage(r, &["vendor".to_string()]).unwrap();
        assert_eq!(
            s.covered_total, 1,
            "a directory-shaped exclude must prune its whole subtree"
        );
    }

    #[test]
    fn gitignored_source_is_reported_rather_than_vanishing() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        // The ignore crate only applies .gitignore inside a git repository.
        fs::create_dir_all(r.join(".git")).unwrap();
        write(r, ".gitignore", "generated/\n*.png\n");
        write(r, "src/main.rs", "fn main() {}");
        write(r, "generated/api.rs", "pub fn generated() {}");
        write(r, "logo.png", "not really a png");

        let s = survey_coverage(r, &[]).unwrap();
        assert_eq!(s.covered_total, 1, "only src/main.rs reaches indexing");
        assert_eq!(
            s.gitignored_source, 1,
            "the gitignored .rs must be reported; the .png must not"
        );
    }

    #[test]
    fn gitignored_and_excluded_is_not_reported_as_a_surprise() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        fs::create_dir_all(r.join(".git")).unwrap();
        write(r, ".gitignore", "target/\nscratch/\n");
        write(r, "src/main.rs", "fn main() {}");
        write(r, "target/debug/build/generated.rs", "pub fn gen() {}");
        write(r, "scratch/idea.rs", "fn idea() {}");

        let s = survey_coverage(r, &["**/target/**".to_string()]).unwrap();
        assert_eq!(
            s.gitignored_source, 1,
            "scratch/idea.rs is a real surprise; target/ build output is not"
        );
    }

    #[test]
    fn headers_follow_local_cpp_evidence() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "src/app.cc", "int main() {}");
        write(r, "src/app.h", "#pragma once");
        write(r, "c/api.h", "#pragma once\nstruct Api { int value; };\n");

        let s = survey_coverage(r, &[]).unwrap();
        assert_eq!(
            s.covered_by_language.get("cpp"),
            Some(&2),
            "{:?}",
            s.covered_by_language
        );
        assert_eq!(s.covered_by_language.get("c"), Some(&1));
    }

    #[test]
    fn excluded_files_are_counted_separately_from_uncovered() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "src/main.rs", "fn main() {}");
        write(r, "vendor/dep.rs", "fn dep() {}");
        write(r, "notes.rb", "puts 1");

        let s = survey_coverage(r, &["**/vendor/**".to_string()]).unwrap();

        assert_eq!(s.excluded, 1);
        assert_eq!(s.covered_total, 1, "vendor/dep.rs excluded, not covered");
        assert_eq!(s.uncovered_total, 1, "notes.rb");
    }

    #[test]
    fn covered_fraction_reports_the_gap_and_survives_an_empty_repo() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "a.rs", "fn a() {}");
        write(r, "b.rb", "puts 1");
        let s = survey_coverage(r, &[]).unwrap();
        assert!((s.covered_fraction() - 0.5).abs() < 1e-9);

        let empty = tempfile::tempdir().unwrap();
        let s = survey_coverage(empty.path(), &[]).unwrap();
        assert_eq!(
            s.covered_fraction(),
            1.0,
            "empty repo must not divide by zero"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unsupported_filenames_are_counted_and_excluded_ones_stay_in_excluded() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "src/ok.rs", "fn ok() {}");
        write(r, "src/a\\b.rs", "fn backslash() {}");
        write(r, "src/bad\nname.rs", "fn newline() {}");
        write(r, "vendor/a\\b.rs", "fn excluded_bad() {}");

        let s = survey_coverage(r, &["vendor".to_string()]).unwrap();
        assert_eq!(s.covered_total, 1);
        assert_eq!(s.unsupported_paths, 2);
        assert_eq!(s.excluded, 1);
        assert!(
            (s.covered_fraction() - (1.0 / 3.0)).abs() < 1e-9,
            "unsupported paths must reduce covered_fraction (expected 1/3, got {})",
            s.covered_fraction()
        );
    }

    #[cfg(unix)]
    #[test]
    fn literal_replacement_char_exclude_stays_distinct_from_raw_non_utf8_filename() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "ok.rs", "fn ok() {}");
        // Real UTF-8 U+FFFD filename vs raw 0xFF byte filename.
        write(r, "\u{FFFD}.rs", "fn replacement_char() {}");
        let raw_bad = r.join(OsStr::from_bytes(b"\xff.rs"));
        fs::write(&raw_bad, "fn raw_ff() {}").unwrap();

        let excludes = vec!["\u{FFFD}.rs".to_string()];
        let report = super::discover_files_report_with_excludes(r, &excludes).unwrap();
        let paths: Vec<&str> = report.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(paths, vec!["ok.rs"]);
        assert!(report.failed_paths.is_empty());

        let survey = survey_coverage(r, &excludes).unwrap();
        assert_eq!(survey.covered_total, 1, "only ok.rs is covered");
        assert_eq!(
            survey.excluded, 1,
            "only real UTF-8 U+FFFD.rs should match exclude pattern"
        );
        assert_eq!(
            survey.unsupported_paths, 1,
            "raw 0xFF.rs must remain distinct from U+FFFD.rs and count as unsupported"
        );
        assert!((survey.covered_fraction() - 0.5).abs() < 1e-9);
    }
}
