use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use codesage_features::trust_boundary::JavaTypeContext;
use codesage_parser::detect::detect_language_with_dialect;
use codesage_parser::discover::{hash_indexable_file, is_test_like_path};
use codesage_parser::source::read_indexable_file;
use codesage_protocol::Language;
use codesage_protocol::stat_cache::CachedFileHash;
use codesage_protocol::work::{StopReason, WorkControl, answer_budget};
use codesage_storage::Database;
use codesage_storage::db::StructuralOverlayFile;
use serde::Serialize;

use crate::index::{ParsedFile, STRUCTURAL_INTERPRETATION, fingerprint_inputs, parse_source};

const MAX_DIRTY_FILES: usize = 50;
const MAX_SOURCE_BYTES: usize = 2 * 1024 * 1024;
const PREPARATION_BUDGET: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayState {
    Clean,
    Overlay,
    Dirty,
}

#[derive(Debug, Clone, Serialize)]
pub struct OverlayReport {
    pub state: OverlayState,
    pub dirty_paths: Vec<String>,
    pub reason: Option<String>,
    pub checked_all: bool,
    pub elapsed_ms: u64,
    /// The preparation limit stopped the overlay, so the same call can succeed.
    #[serde(skip)]
    pub timed_out: bool,
}

struct CachedParse {
    parsed: ParsedFile,
    source: String,
    source_bytes: usize,
    observation: Option<CachedFileHash>,
}

#[derive(Default)]
pub struct WorkingTreeOverlayCache {
    root: PathBuf,
    generation: Option<u64>,
    entries: HashMap<String, Arc<CachedParse>>,
    /// Stops the preparation as its deadline would after this many parses.
    #[cfg(test)]
    stop_after_parses: Option<usize>,
}

impl WorkingTreeOverlayCache {
    /// Install request-local structural rows for edits to already indexed files.
    /// Unknown generations deliberately disable reuse between requests.
    pub fn apply(&mut self, root: &Path, db: &Database, generation: Option<u64>) -> OverlayReport {
        self.apply_with_excludes(root, db, generation, &[])
    }

    pub fn apply_with_excludes(
        &mut self,
        root: &Path,
        db: &Database,
        generation: Option<u64>,
        excludes: &[String],
    ) -> OverlayReport {
        let budget = answer_budget(PREPARATION_BUDGET);
        self.apply_with_options(root, db, generation, budget, excludes)
    }

    #[cfg(test)]
    fn apply_with_budget(
        &mut self,
        root: &Path,
        db: &Database,
        generation: Option<u64>,
        budget: Duration,
    ) -> OverlayReport {
        self.apply_with_options(root, db, generation, budget, &[])
    }

    fn apply_with_options(
        &mut self,
        root: &Path,
        db: &Database,
        generation: Option<u64>,
        budget: Duration,
        excludes: &[String],
    ) -> OverlayReport {
        let started = Instant::now();
        let parent = codesage_protocol::work::current();
        let deadline = parent
            .as_ref()
            .and_then(WorkControl::deadline)
            .map_or(started + budget, |outer| outer.min(started + budget));
        let control = WorkControl::new(Some(deadline));
        let _propagation = parent.as_ref().map(|outer| {
            let child = control.clone();
            let outer_copy = outer.clone();
            outer.on_cancel(Arc::new(move || {
                child.cancel(outer_copy.reason().unwrap_or(StopReason::ClientCancelled));
            }))
        });
        if self.root != root || self.generation != generation || generation.is_none() {
            self.entries.clear();
            self.root = root.to_path_buf();
            self.generation = generation;
        }
        let mut report = OverlayReport {
            state: OverlayState::Dirty,
            dirty_paths: Vec::new(),
            reason: None,
            checked_all: false,
            elapsed_ms: 0,
            timed_out: false,
        };
        let result = {
            let _scope = control.enter();
            self.prepare(root, db, &mut report, excludes)
        };
        if let Err(error) = result {
            report.timed_out = control.reason() == Some(StopReason::DeadlineExceeded);
            report.reason = Some(format!("{error:#}"));
        }
        report.elapsed_ms = started.elapsed().as_millis().try_into().unwrap_or(u64::MAX);
        report
    }

    fn prepare(
        &mut self,
        root: &Path,
        db: &Database,
        report: &mut OverlayReport,
        excludes: &[String],
    ) -> Result<()> {
        codesage_protocol::work::checkpoint()?;
        let files = db.overlay_file_infos()?;
        let interpretations = db.all_file_interpretations()?;
        let stale = files
            .iter()
            .filter(|file| {
                interpretations.get(&file.path).and_then(Option::as_deref)
                    != Some(STRUCTURAL_INTERPRETATION)
            })
            .count();
        ensure!(
            stale == 0,
            "structural interpretation is stale for {stale} indexed files; run codesage index"
        );
        let indexed_cache = db.file_hash_cache()?;
        let mut changed = Vec::new();
        let mut observations = HashMap::new();
        let mut unavailable = None;
        let mut java_changed = false;
        let mut deleted = HashSet::new();
        for file in &files {
            codesage_protocol::work::checkpoint()?;
            let cached = self
                .entries
                .get(&file.path)
                .and_then(|entry| entry.observation.as_ref())
                .or_else(|| indexed_cache.get(&file.path));
            match hash_indexable_file(root, Path::new(&file.path), cached) {
                Ok(Some((hash, observation, _, _))) => {
                    if hash == file.content_hash {
                        continue;
                    }
                    let mut current = file.clone();
                    current.content_hash = hash;
                    observations.insert(file.path.clone(), observation);
                    changed.push(current);
                }
                Err(error)
                    if error
                        .downcast_ref::<std::io::Error>()
                        .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
                {
                    deleted.insert(file.path.clone());
                }
                error => {
                    unavailable.get_or_insert_with(|| match error {
                        Err(error) => format!("cannot read {}: {error:#}", file.path),
                        _ => format!("{} exceeds the indexable source size limit", file.path),
                    });
                }
            }
            java_changed |= file.language == Language::Java;
            report.dirty_paths.push(file.path.clone());
            ensure!(
                report.dirty_paths.len() <= MAX_DIRTY_FILES,
                "overlay exceeds {MAX_DIRTY_FILES} changed files"
            );
        }
        codesage_protocol::work::checkpoint()?;
        report.checked_all = true;
        if let Some(reason) = unavailable {
            bail!(reason);
        }
        let mut affected_paths = report.dirty_paths.clone();
        let surviving: Vec<_> = files
            .iter()
            .filter(|file| !deleted.contains(&file.path))
            .map(|file| {
                changed
                    .iter()
                    .find(|current| current.path == file.path)
                    .unwrap_or(file)
            })
            .cloned()
            .collect();
        let cpp_headers = if surviving.iter().any(|file| file.path.ends_with(".h")) {
            codesage_parser::header::verify_membership(root, &files, excludes)?;
            if report.dirty_paths.iter().any(|path| {
                path.ends_with(".h") || codesage_parser::header::is_cpp_evidence(Path::new(path))
            }) {
                codesage_parser::header::cpp_headers_with_context(root, &surviving, &files)?
            } else {
                surviving
                    .iter()
                    .filter(|file| file.path.ends_with(".h") && file.language == Language::Cpp)
                    .map(|file| file.path.clone())
                    .collect()
            }
        } else {
            HashSet::new()
        };
        for file in surviving.iter().filter(|file| file.path.ends_with(".h")) {
            let Some(language) = detect_language_with_dialect(
                Path::new(&file.path),
                cpp_headers.contains(&file.path),
            ) else {
                continue;
            };
            if file.language == language {
                continue;
            }
            if let Some(current) = changed.iter_mut().find(|current| current.path == file.path) {
                current.language = language;
            } else {
                let mut current = file.clone();
                current.language = language;
                changed.push(current);
                affected_paths.push(file.path.clone());
                ensure!(
                    affected_paths.len() <= MAX_DIRTY_FILES,
                    "overlay header dialect changes exceed {MAX_DIRTY_FILES} affected files"
                );
            }
        }
        if affected_paths.is_empty() {
            self.entries.clear();
            report.state = OverlayState::Clean;
            return Ok(());
        }
        // Java annotation roles depend on declarations in otherwise unchanged files.
        if java_changed {
            for file in files.iter().filter(|file| file.language == Language::Java) {
                if !affected_paths.contains(&file.path) {
                    affected_paths.push(file.path.clone());
                    ensure!(
                        affected_paths.len() <= MAX_DIRTY_FILES,
                        "overlay Java declaration context exceeds {MAX_DIRTY_FILES} files"
                    );
                    changed.push(file.clone());
                }
            }
        }
        let mut sources = Vec::new();
        let mut total_bytes = 0;
        for mut file in changed {
            codesage_protocol::work::checkpoint()?;
            if file.language != Language::Java
                && let Some(entry) = self.entries.get(&file.path)
                && entry.parsed.info.content_hash == file.content_hash
                && entry.parsed.info.language == file.language
            {
                total_bytes += entry.source_bytes;
                ensure!(
                    total_bytes <= MAX_SOURCE_BYTES,
                    "overlay exceeds {MAX_SOURCE_BYTES} source bytes"
                );
                sources.push((file, None, Some(entry.clone())));
                continue;
            }
            let snapshot =
                read_indexable_file(root, Path::new(&file.path))?.with_context(|| {
                    format!("{} exceeds the indexable source size limit", file.path)
                })?;
            ensure!(
                snapshot.content_hash == file.content_hash,
                "{} changed during overlay preparation",
                file.path
            );
            if codesage_parser::detect::is_extensionless(Path::new(&file.path))
                && codesage_parser::detect::detect_language_for_bytes(
                    Path::new(&file.path),
                    false,
                    &snapshot.bytes,
                ) != Some(file.language)
            {
                // Removing a Python shebang drops an extensionless script from
                // the index; leaving its path in `affected_paths` without a
                // replacement shadows it as deleted.
                continue;
            }
            total_bytes += snapshot.bytes.len();
            ensure!(
                total_bytes <= MAX_SOURCE_BYTES,
                "overlay exceeds {MAX_SOURCE_BYTES} source bytes"
            );
            file.is_test = is_test_like_path(&file.path);
            sources.push((file, Some(snapshot.bytes), None));
        }
        let java_sources: Vec<_> = sources
            .iter()
            .filter(|(file, _, _)| file.language == Language::Java)
            .map(|(file, source, _)| {
                Ok((
                    file.path.as_str(),
                    source
                        .as_deref()
                        .context("Java overlay source is missing")?,
                ))
            })
            .collect::<Result<_>>()?;
        let java_context = JavaTypeContext::from_sources(&java_sources)?;
        // Keep each parse at once: a preparation that runs out of time then
        // continues in the next request instead of starting over.
        let current: HashSet<_> = sources
            .iter()
            .map(|(file, _, _)| file.path.clone())
            .collect();
        self.entries.retain(|path, _| current.contains(path));
        let mut entries = HashMap::new();
        #[cfg(test)]
        let mut parses = 0;
        for (file, source, cached) in sources {
            codesage_protocol::work::checkpoint()?;
            let entry = match cached {
                Some(entry) => entry,
                None => {
                    #[cfg(test)]
                    {
                        if self.stop_after_parses == Some(parses) {
                            codesage_protocol::work::current()
                                .context("preparation has no work control")?
                                .cancel(StopReason::DeadlineExceeded);
                            codesage_protocol::work::checkpoint()?;
                        }
                        parses += 1;
                    }
                    let source = source.context("overlay source snapshot is missing")?;
                    Arc::new(CachedParse {
                        parsed: parse_source(&file, &source, &java_context)?,
                        source_bytes: source.len(),
                        source: String::from_utf8_lossy(&source).into_owned(),
                        observation: observations.remove(&file.path).flatten(),
                    })
                }
            };
            self.entries.insert(file.path.clone(), entry.clone());
            entries.insert(file.path.clone(), entry);
        }
        codesage_protocol::work::checkpoint()?;
        let parsed: Vec<_> = entries
            .values()
            .map(|entry| (&entry.parsed, entry.source.as_str()))
            .collect();
        install_parsed_overlay(db, &affected_paths, &parsed)?;
        self.entries = entries;
        report.state = OverlayState::Overlay;
        Ok(())
    }
}

/// Shadow `affected_paths` on a read-only connection with `parsed` files and
/// their sources; an affected path without a parsed file reads as deleted.
pub(crate) fn install_parsed_overlay(
    db: &Database,
    affected_paths: &[String],
    parsed: &[(&ParsedFile, &str)],
) -> Result<()> {
    let mut sorted = parsed.to_vec();
    sorted.sort_by(|left, right| left.0.info.path.cmp(&right.0.info.path));
    let fingerprints: Vec<_> = sorted
        .iter()
        .map(|(parsed, _)| fingerprint_inputs(parsed))
        .collect();
    let replacements: Vec<_> = sorted
        .iter()
        .zip(&fingerprints)
        .map(|((parsed, source), fingerprints)| StructuralOverlayFile {
            file: &parsed.info,
            symbols: &parsed.symbols,
            references: &parsed.refs,
            python_bindings: &parsed.python_bindings,
            php_names: &parsed.php_names,
            fingerprints,
            trust_boundaries: &parsed.boundaries,
            interpretation: STRUCTURAL_INTERPRETATION,
            source,
        })
        .collect();
    db.install_structural_overlay(affected_paths, &replacements)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn indexed(files: &[(&str, &str)]) -> (tempfile::TempDir, PathBuf) {
        let root = tempfile::tempdir().unwrap();
        for (path, source) in files {
            let path = root.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, source).unwrap();
        }
        let path = root.path().join("index.sqlite");
        let db = Database::open(&path).unwrap();
        let stats = crate::full_index(root.path(), &db, &[], false).unwrap();
        assert_eq!(stats.files_failed, 0);
        assert_eq!(stats.files_indexed, files.len());
        drop(db);
        (root, path)
    }

    #[test]
    fn a_preparation_cut_short_continues_in_the_next_request() {
        let files = ["a.py", "b.py", "c.py"];
        let (root, path) = indexed(&files.map(|file| (file, "def old():\n    pass\n")));
        for file in files {
            std::fs::write(root.path().join(file), "def new():\n    pass\n").unwrap();
        }
        let mut cache = WorkingTreeOverlayCache {
            stop_after_parses: Some(2),
            ..Default::default()
        };
        let request = |cache: &mut WorkingTreeOverlayCache| {
            let db = Database::open_read_only(&path).unwrap();
            cache.apply_with_budget(root.path(), &db, Some(1), Duration::from_secs(60))
        };
        let first = request(&mut cache);
        assert_eq!(first.state, OverlayState::Dirty, "{first:?}");
        assert!(first.timed_out, "{first:?}");
        let kept: Vec<_> = cache.entries.values().cloned().collect();
        assert_eq!(kept.len(), 2);

        // One parse is left, so the same allowance now finishes.
        let second = request(&mut cache);
        assert_eq!(second.state, OverlayState::Overlay, "{second:?}");
        assert_eq!(cache.entries.len(), 3);
        for entry in kept {
            assert!(cache.entries.values().any(|now| Arc::ptr_eq(now, &entry)));
        }
    }

    #[test]
    fn an_alias_import_added_by_an_edit_resolves_through_the_overlay() {
        let root = tempfile::tempdir().unwrap();
        for (path, source) in [
            (
                "tsconfig.json",
                r#"{ "compilerOptions": { "paths": { "@/*": ["src/*"] } } }"#,
            ),
            ("main.ts", "export const m = 1;\n"),
            ("src/b.ts", "export const b = 1;\n"),
            ("src/c.ts", "export const c = 1;\n"),
        ] {
            let path = root.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, source).unwrap();
        }
        let path = root.path().join("index.sqlite");
        let db = Database::open(&path).unwrap();
        crate::full_index(root.path(), &db, &[], false).unwrap();
        drop(db);
        std::fs::write(
            root.path().join("main.ts"),
            "import { b } from '@/b';\nimport { c } from './src/c';\nexport const m = b + c;\n",
        )
        .unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let _snapshot = db.read_snapshot().unwrap();
        let report = WorkingTreeOverlayCache::default().apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        let deps = crate::list_dependencies(&db, "main.ts").unwrap();
        assert_eq!(deps.imports, ["file:src/b.ts", "file:src/c.ts"], "{deps:?}");
        assert_eq!(
            crate::list_dependencies(&db, "src/b.ts")
                .unwrap()
                .imported_by,
            ["main.ts"]
        );
    }

    /// Which directories without indexed files there are comes from the pass.
    #[test]
    fn an_edited_file_keeps_to_the_directories_the_last_pass_saw() {
        let imports = "require('a');\nrequire('a/proxy');\n";
        let (root, path) = indexed(&[
            ("main.js", imports),
            ("p/a/dot.ts", "export const v = 1;\n"),
            ("p/a/run.js", "exports.v = 1;\n"),
        ]);
        for (path, source) in [
            ("package.json", r#"{ "workspaces": ["p/*"] }"#),
            ("p/a/package.json", r#"{ "name": "a", "main": "./dot.js" }"#),
            ("p/a/dot.js/readme.md", "x"),
            ("p/a/proxy/package.json", r#"{ "main": "../run.js" }"#),
        ] {
            let path = root.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, source).unwrap();
        }
        let db = Database::open(&path).unwrap();
        crate::incremental_index(root.path(), &db, &[], false).unwrap();
        let before = crate::list_dependencies(&db, "main.js").unwrap().imports;
        assert_eq!(before, ["file:p/a/run.js"]);
        drop(db);

        std::fs::write(root.path().join("main.js"), format!("{imports}f();\n")).unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let _snapshot = db.read_snapshot().unwrap();
        let report = WorkingTreeOverlayCache::default().apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        let after = crate::list_dependencies(&db, "main.js").unwrap().imports;
        assert_eq!(after, before);
    }

    #[test]
    fn an_edited_file_takes_the_package_target_of_each_load_it_writes() {
        let root = tempfile::tempdir().unwrap();
        for (path, source) in [
            (
                "package.json",
                r##"{ "name": "app", "imports": { "#lib": { "types": "./lib.d.ts", "require": "./lib.cjs", "import": "./lib.mjs" }, "#dir": ["./sub", "./lib.mjs"], "#near": ["./su", "./lib.cjs"] } }"##,
            ),
            ("main.js", "module.exports = 1;\n"),
            ("lib.d.ts", "export declare const lib: number;\n"),
            ("lib.cjs", "exports.lib = 1;\n"),
            ("lib.mjs", "export const lib = 1;\n"),
            ("lib.cts", "export const lib = 2;\n"),
            ("lib.mts", "export const lib = 2;\n"),
            ("sub/x.js", "export const x = 1;\n"),
        ] {
            std::fs::create_dir_all(root.path().join(path).parent().unwrap()).unwrap();
            std::fs::write(root.path().join(path), source).unwrap();
        }
        let path = root.path().join("index.sqlite");
        let db = Database::open(&path).unwrap();
        crate::full_index(root.path(), &db, &[], false).unwrap();
        drop(db);
        let mut cache = WorkingTreeOverlayCache::default();
        for (source, runtime) in [
            ("const { lib } = require('#lib');\n", "file:lib.cjs"),
            ("import { lib } from '#lib';\n", "file:lib.mjs"),
        ] {
            std::fs::write(root.path().join("main.js"), source).unwrap();
            let db = Database::open_read_only(&path).unwrap();
            let _snapshot = db.read_snapshot().unwrap();
            let report = cache.apply(root.path(), &db, Some(1));
            assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
            let imports = crate::list_dependencies(&db, "main.js").unwrap().imports;
            assert_eq!(imports.len(), 2, "{source}: {imports:?}");
            assert!(
                imports.iter().any(|to| to == "file:lib.d.ts"),
                "{imports:?}"
            );
            assert!(
                imports.iter().any(|to| to == runtime),
                "{source}: {imports:?}"
            );
        }

        // Both ways in one file, each edge with its own laziness.
        let source =
            "import { lib } from '#lib';\nexport const f = () => require('#lib').lib + lib;\n";
        std::fs::write(root.path().join("main.js"), source).unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let _snapshot = db.read_snapshot().unwrap();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        let pairs = crate::file_import_pairs(&db).unwrap();
        let pair = |to: &str| [("main.js".to_string(), to.to_string())];
        assert_eq!(pairs.eager, pair("lib.mjs"));
        assert_eq!(pairs.lazy_only, pair("lib.cjs"));

        // A directory ends the search, and `su` isn't one.
        let source = "import '#dir';\nimport '#near';\n";
        std::fs::write(root.path().join("main.js"), source).unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let _snapshot = db.read_snapshot().unwrap();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        let pairs = crate::file_import_pairs(&db).unwrap();
        assert_eq!(pairs.eager, pair("lib.cjs"));
    }

    #[test]
    fn edits_replace_definitions_references_and_hash_without_writing_main() {
        let (root, path) = indexed(&[(
            "src/lib.rs",
            "pub fn before() {}\npub fn caller() { before(); }\n",
        )]);
        let durable = Database::open_read_only(&path).unwrap();
        let baseline_hash = durable.get_file_hash("src/lib.rs").unwrap();
        let source = "pub fn after() {}\npub fn caller() { after(); }\n";
        std::fs::write(root.path().join("src/lib.rs"), source).unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let _snapshot = db.read_snapshot().unwrap();
        let report = WorkingTreeOverlayCache::default().apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        assert!(report.checked_all);
        assert_eq!(db.find_symbols("after", None).unwrap().len(), 1);
        assert!(db.find_symbols("before", None).unwrap().is_empty());
        assert!(db.find_references("before", None).unwrap().is_empty());
        assert_eq!(db.find_references("after", None).unwrap().len(), 1);
        assert_eq!(
            db.get_file_hash("src/lib.rs").unwrap(),
            Some(codesage_parser::discover::content_hash(source.as_bytes()))
        );
        assert_eq!(durable.find_symbols("before", None).unwrap().len(), 1);
        assert!(durable.find_symbols("after", None).unwrap().is_empty());
        assert_eq!(durable.get_file_hash("src/lib.rs").unwrap(), baseline_hash);
    }

    #[test]
    fn deletions_remove_files_and_restore_on_next_request() {
        let (root, path) = indexed(&[("gone.rs", "pub fn before() {}")]);
        std::fs::remove_file(root.path().join("gone.rs")).unwrap();
        let mut cache = WorkingTreeOverlayCache::default();
        let db = Database::open_read_only(&path).unwrap();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        assert!(db.find_symbols("before", None).unwrap().is_empty());
        assert_eq!(db.get_file_hash("gone.rs").unwrap(), None);
        std::fs::write(root.path().join("gone.rs"), "pub fn before() {}").unwrap();
        let restored = Database::open_read_only(&path).unwrap();
        assert_eq!(
            cache.apply(root.path(), &restored, Some(1)).state,
            OverlayState::Clean
        );
        assert_eq!(restored.find_symbols("before", None).unwrap().len(), 1);
    }

    #[test]
    fn cache_rechecks_source_and_invalidates_on_real_index_generation() {
        let (root, path) = indexed(&[("subject.rs", "pub fn before() {}")]);
        let mut cache = WorkingTreeOverlayCache::default();
        for name in ["first", "later"] {
            std::fs::write(
                root.path().join("subject.rs"),
                format!("pub fn {name}() {{}}"),
            )
            .unwrap();
            let db = Database::open_read_only(&path).unwrap();
            let report = cache.apply(root.path(), &db, Some(1));
            assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
            assert_eq!(db.find_symbols(name, None).unwrap().len(), 1);
            assert!(db.find_symbols("before", None).unwrap().is_empty());
            if name == "later" {
                assert!(db.find_symbols("first", None).unwrap().is_empty());
            }
        }
        let writer = Database::open(&path).unwrap();
        crate::incremental_index(root.path(), &writer, &[], false).unwrap();
        drop(writer);
        let db = Database::open_read_only(&path).unwrap();
        assert_eq!(
            cache.apply(root.path(), &db, Some(2)).state,
            OverlayState::Clean
        );
        assert!(cache.entries.is_empty());
        assert_eq!(db.find_symbols("later", None).unwrap().len(), 1);
    }

    #[test]
    fn more_than_fifty_changes_falls_back_without_any_partial_overlay() {
        let names: Vec<_> = (0..51).map(|n| format!("file{n}.rs")).collect();
        let files: Vec<_> = names
            .iter()
            .map(|name| (name.as_str(), "pub fn before() {}"))
            .collect();
        let (root, path) = indexed(&files);
        for name in names {
            std::fs::write(root.path().join(name), "pub fn after() {}").unwrap();
        }
        let db = Database::open_read_only(&path).unwrap();
        let report = WorkingTreeOverlayCache::default().apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Dirty);
        assert_eq!(report.dirty_paths.len(), 51);
        assert!(!report.checked_all);
        assert!(report.reason.unwrap().contains("50 changed files"));
        assert!(db.find_symbols("after", None).unwrap().is_empty());
        assert_eq!(db.find_symbols("before", None).unwrap().len(), 51);
    }

    #[test]
    fn byte_budget_and_expired_deadline_keep_durable_rows() {
        let (root, path) = indexed(&[("subject.rs", "pub fn before() {}")]);
        std::fs::write(
            root.path().join("subject.rs"),
            format!("// {}", "x".repeat(MAX_SOURCE_BYTES)),
        )
        .unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let mut cache = WorkingTreeOverlayCache::default();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Dirty, "{report:?}");
        assert!(report.checked_all);
        assert!(report.reason.unwrap().contains("source bytes"));
        assert_eq!(db.find_symbols("before", None).unwrap().len(), 1);
        let report = cache.apply_with_budget(root.path(), &db, Some(1), Duration::ZERO);
        assert_eq!(report.state, OverlayState::Dirty);
        assert!(!report.checked_all);
        assert!(report.reason.unwrap().contains("DeadlineExceeded"));
        assert!(cache.entries.is_empty());
    }

    #[test]
    fn parent_cancellation_is_preserved() {
        let (root, path) = indexed(&[("subject.rs", "pub fn before() {}")]);
        let db = Database::open_read_only(&path).unwrap();
        let control = WorkControl::new(None);
        control.cancel(StopReason::ClientCancelled);
        let _scope = control.enter();
        let report = WorkingTreeOverlayCache::default().apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Dirty);
        assert!(report.reason.unwrap().contains("ClientCancelled"));
        assert_eq!(
            codesage_protocol::work::checkpoint().unwrap_err().reason,
            StopReason::ClientCancelled
        );
    }

    #[test]
    fn java_declaration_edit_updates_unchanged_dependents() {
        let (root, path) = indexed(&[
            (
                "Web.java",
                "package app; import org.springframework.web.bind.annotation.*; @RestController class Web {}",
            ),
            ("Shadow.java", "package app; class Other {}"),
        ]);
        let durable = Database::open_read_only(&path).unwrap();
        assert!(
            durable
                .trust_boundaries_for_file_path("Web.java")
                .unwrap()
                .contains(&codesage_protocol::TrustBoundary::Network)
        );
        std::fs::write(
            root.path().join("Shadow.java"),
            "package app; @interface RestController {}",
        )
        .unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let report = WorkingTreeOverlayCache::default().apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        assert_eq!(report.dirty_paths, ["Shadow.java"]);
        assert_eq!(db.structural_overlay_paths().unwrap().len(), 2);
        assert!(
            db.trust_boundaries_for_file_path("Web.java")
                .unwrap()
                .is_empty()
        );
        assert!(
            durable
                .trust_boundaries_for_file_path("Web.java")
                .unwrap()
                .contains(&codesage_protocol::TrustBoundary::Network)
        );
    }

    #[test]
    fn deleting_last_cpp_source_reinterprets_headers_and_invalidates_cached_dialect() {
        let cpp = "int marker() { return 0; }";
        let (root, path) = indexed(&[
            ("marker.cpp", cpp),
            (
                "subject.h",
                "class original { public: int answer() { return 1; } };",
            ),
        ]);
        let durable = Database::open_read_only(&path).unwrap();
        assert_eq!(
            durable
                .find_symbols("original", Some(codesage_protocol::SymbolKind::Class))
                .unwrap()
                .len(),
            1
        );
        let mut cache = WorkingTreeOverlayCache::default();
        std::fs::remove_file(root.path().join("marker.cpp")).unwrap();
        std::fs::write(root.path().join(".hidden.cpp"), "void hidden() {}").unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("outside.cpp"), "void outside() {}").unwrap();
        std::os::unix::fs::symlink(outside.path(), root.path().join("linked")).unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        assert_eq!(report.dirty_paths, ["marker.cpp"]);
        assert_eq!(
            db.structural_overlay_paths().unwrap(),
            ["marker.cpp", "subject.h"]
        );
        assert_eq!(
            db.all_files_with_id_and_language().unwrap()[0].2,
            Language::C
        );
        assert!(
            db.find_symbols("original", Some(codesage_protocol::SymbolKind::Class))
                .unwrap()
                .is_empty()
        );

        std::fs::write(
            root.path().join("subject.h"),
            "class current { public: int answer() { return 2; } };",
        )
        .unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        assert!(
            db.find_symbols("current", Some(codesage_protocol::SymbolKind::Class))
                .unwrap()
                .is_empty()
        );

        std::fs::write(root.path().join("marker.cpp"), cpp).unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        assert_eq!(report.dirty_paths, ["subject.h"]);
        assert_eq!(
            db.find_symbols("current", Some(codesage_protocol::SymbolKind::Class))
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            db.all_files_with_id_and_language().unwrap()[1].2,
            Language::Cpp
        );
        assert_eq!(
            durable
                .find_symbols("original", Some(codesage_protocol::SymbolKind::Class))
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn stale_interpretations_fall_back_for_clean_and_edited_requests() {
        let (root, path) = indexed(&[
            ("a.rs", "pub fn old_interpretation() {}"),
            ("b.rs", "pub fn before() {}"),
        ]);
        let writer = Database::open(&path).unwrap();
        let id = writer.all_files_with_id_and_language().unwrap()[0].0;
        writer.record_file_interpretation(id, "obsolete").unwrap();
        drop(writer);
        let mut cache = WorkingTreeOverlayCache::default();
        let db = Database::open_read_only(&path).unwrap();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Dirty, "{report:?}");
        assert!(!report.checked_all);
        assert!(report.dirty_paths.is_empty());
        assert!(report.reason.unwrap().contains("stale for 1 indexed files"));
        assert!(!db.has_structural_overlay().unwrap());

        std::fs::write(root.path().join("b.rs"), "pub fn after() {}").unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Dirty, "{report:?}");
        assert!(!report.checked_all);
        assert!(report.dirty_paths.is_empty());
        assert!(
            report
                .reason
                .unwrap()
                .contains("structural interpretation is stale")
        );
        assert!(!db.has_structural_overlay().unwrap());
        assert!(db.find_symbols("after", None).unwrap().is_empty());
        assert_eq!(db.find_symbols("before", None).unwrap().len(), 1);
    }

    #[test]
    fn oversized_cpp_sources_do_not_supply_header_evidence() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("subject.h"), "class original {};").unwrap();
        std::fs::File::create(root.path().join("oversized.cpp"))
            .unwrap()
            .set_len(codesage_parser::discover::MAX_INDEXABLE_FILE_BYTES + 1)
            .unwrap();
        let path = root.path().join("index.sqlite");
        let writer = Database::open(&path).unwrap();
        let stats = crate::full_index(root.path(), &writer, &[], false).unwrap();
        assert_eq!(stats.files_indexed, 1);
        assert_eq!(stats.files_failed, 0);
        drop(writer);

        let mut cache = WorkingTreeOverlayCache::default();
        let db = Database::open_read_only(&path).unwrap();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Clean, "{report:?}");
        assert_eq!(
            db.all_files_with_id_and_language().unwrap()[0].2,
            Language::C
        );
        assert_eq!(
            db.find_symbols("original", Some(codesage_protocol::SymbolKind::Class))
                .unwrap()
                .len(),
            0
        );

        std::fs::write(root.path().join("subject.h"), "class current {};").unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        assert_eq!(
            db.find_symbols("current", Some(codesage_protocol::SymbolKind::Class))
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            db.all_files_with_id_and_language().unwrap()[0].2,
            Language::C
        );
    }

    #[test]
    fn deleting_cpp_evidence_ignores_oversized_candidates_and_matches_rebuild() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("subject.h"), "class Widget {};").unwrap();
        std::fs::write(root.path().join("marker.cpp"), "void marker() {}").unwrap();
        std::fs::File::create(root.path().join("oversized.cpp"))
            .unwrap()
            .set_len(16 * 1024 * 1024)
            .unwrap();
        let path = root.path().join("index.sqlite");
        let writer = Database::open(&path).unwrap();
        let stats = crate::full_index(root.path(), &writer, &[], false).unwrap();
        assert_eq!(stats.files_indexed, 2);
        assert_eq!(stats.files_failed, 0);
        drop(writer);
        std::fs::remove_file(root.path().join("marker.cpp")).unwrap();

        let db = Database::open_read_only(&path).unwrap();
        let report = WorkingTreeOverlayCache::default().apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        assert_eq!(report.dirty_paths, ["marker.cpp"]);
        assert!(report.checked_all);
        assert!(report.reason.is_none());
        assert!(db.has_structural_overlay().unwrap());
        assert_eq!(
            db.find_symbols("Widget", Some(codesage_protocol::SymbolKind::Class))
                .unwrap()
                .len(),
            0
        );

        let writer = Database::open(&path).unwrap();
        crate::full_index(root.path(), &writer, &[], false).unwrap();
        assert_eq!(
            writer
                .find_symbols("Widget", Some(codesage_protocol::SymbolKind::Class))
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn include_edits_change_only_resolved_headers_and_match_rebuild() {
        let (root, path) = indexed(&[
            ("cpp/main.cpp", "void marker() {}\n"),
            (
                "include/api.h",
                "struct Api { int value; };\nvoid api_call(void) { helper(); }\n",
            ),
            ("c/unrelated.h", "struct Core { int value; };\n"),
        ]);
        std::fs::write(
            root.path().join("cpp/main.cpp"),
            "#include <api.h>\nvoid marker() {}\n",
        )
        .unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let report = WorkingTreeOverlayCache::default().apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
        assert_eq!(
            db.all_files_with_id_and_language()
                .unwrap()
                .into_iter()
                .find(|(_, file, _)| file == "include/api.h")
                .unwrap()
                .2,
            Language::Cpp
        );
        let fresh = Database::open_in_memory().unwrap();
        crate::full_index(root.path(), &fresh, &[], false).unwrap();
        for file in ["include/api.h", "c/unrelated.h", "cpp/main.cpp"] {
            assert_eq!(
                db.symbols_for_file(file).unwrap(),
                fresh.symbols_for_file(file).unwrap()
            );
            assert_eq!(
                db.references_in_file_range(file, 1, u32::MAX).unwrap(),
                fresh.references_in_file_range(file, 1, u32::MAX).unwrap()
            );
        }
    }

    #[test]
    fn new_header_evidence_requires_index_but_excluded_evidence_does_not() {
        let (root, path) = indexed(&[("api.h", "class Api {};\n")]);
        std::fs::write(root.path().join("main.cpp"), "void marker() {}\n").unwrap();
        let db = Database::open_read_only(&path).unwrap();
        let mut cache = WorkingTreeOverlayCache::default();
        let report = cache.apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Dirty, "{report:?}");
        assert!(report.reason.unwrap().contains("new candidate main.cpp"));
        assert!(!db.has_structural_overlay().unwrap());
        let report = cache.apply_with_excludes(root.path(), &db, Some(1), &["main.cpp".into()]);
        assert_eq!(report.state, OverlayState::Clean, "{report:?}");
    }

    #[test]
    fn excluding_indexed_cpp_evidence_requires_index() {
        let (root, path) = indexed(&[
            ("api.h", "class Api {};\n"),
            ("main.cpp", "void marker() {}\n"),
        ]);
        let db = Database::open_read_only(&path).unwrap();
        let report = WorkingTreeOverlayCache::default().apply_with_excludes(
            root.path(),
            &db,
            Some(1),
            &["main.cpp".into()],
        );
        assert_eq!(report.state, OverlayState::Dirty, "{report:?}");
        assert!(
            report
                .reason
                .unwrap()
                .contains("main.cpp is no longer admitted")
        );
        assert!(!db.has_structural_overlay().unwrap());
    }

    #[test]
    fn unsupported_files_do_not_exhaust_header_evidence_membership() {
        let (root, path) = indexed(&[("api.h", "struct Api { int value; };\n")]);
        let data = root.path().join("data");
        std::fs::create_dir(&data).unwrap();
        for number in 0..17_000 {
            std::fs::write(data.join(format!("case{number}.txt")), "").unwrap();
        }
        let db = Database::open_read_only(&path).unwrap();
        let report = WorkingTreeOverlayCache::default().apply(root.path(), &db, Some(1));
        assert_eq!(report.state, OverlayState::Clean, "{report:?}");
        assert!(report.checked_all);
        assert!(report.reason.is_none());
    }

    #[test]
    fn deeply_nested_java_falls_back_on_a_small_stack_and_normal_edits_still_overlay() {
        std::thread::Builder::new()
            .stack_size(512 * 1024)
            .spawn(|| {
                let (root, path) = indexed(&[("Subject.java", "class Subject {}")]);
                let depth = 1000;
                std::fs::write(
                    root.path().join("Subject.java"),
                    format!("{}{}", "class A { ".repeat(depth), "}".repeat(depth)),
                )
                .unwrap();
                let mut cache = WorkingTreeOverlayCache::default();
                let db = Database::open_read_only(&path).unwrap();
                let report = cache.apply(root.path(), &db, Some(1));
                assert_eq!(report.state, OverlayState::Dirty, "{report:?}");
                assert!(
                    report
                        .reason
                        .unwrap()
                        .contains("Java syntax nesting exceeds 128 levels")
                );
                assert!(!db.has_structural_overlay().unwrap());
                assert_eq!(db.find_symbols("Subject", None).unwrap().len(), 1);

                std::fs::write(
                    root.path().join("Subject.java"),
                    "class Subject { class Inner {} }",
                )
                .unwrap();
                let db = Database::open_read_only(&path).unwrap();
                let report = cache.apply(root.path(), &db, Some(1));
                assert_eq!(report.state, OverlayState::Overlay, "{report:?}");
                assert_eq!(
                    db.find_symbols("Inner", Some(codesage_protocol::SymbolKind::Class))
                        .unwrap()
                        .len(),
                    1
                );
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
