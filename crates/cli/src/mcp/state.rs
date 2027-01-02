use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use codesage_embed::config::EmbeddingConfig;
use codesage_embed::model::Embedder;
use codesage_embed::reranker::Reranker;
use codesage_storage::Database;
use parking_lot::Mutex;

use super::CodeSageServer;
use super::error::{DOCTOR_COMMAND, ErrorCode, McpError, ONBOARD_COMMAND};
use super::params::{EmbedTextsParams, EmbedTextsResult, RerankPairsParams, RerankPairsResult};

const MCP_TEST_QUERY_EMBEDDING_ENV: &str = "CODESAGE_MCP_TEST_QUERY_EMBEDDING";

/// Bound debug-override dimensions before selecting a chunk table.
const MAX_TEST_QUERY_EMBEDDING_DIM: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfigStamp {
    Missing,
    Regular(Option<std::time::SystemTime>),
    Rejected,
}

#[derive(Debug, Clone)]
pub(super) struct ProjectState {
    pub(super) db_path: PathBuf,
    pub(super) embedding_config: EmbeddingConfig,
    pub(super) embedding_config_error: Option<String>,
    /// `[index] watch` from the project config: `Some(true)` asks for a live
    /// watcher on the first call of any kind, `Some(false)` refuses one, and
    /// `None` (the default) starts it on the first semantic query only.
    watch: Option<bool>,
    exclude_patterns: Vec<String>,
    /// Revalidate each resolution so config edits, creation, deletion, and
    /// symlink replacements (including dangling symlinks) invalidate cached state.
    config_stamp: ConfigStamp,
}

impl ProjectState {
    fn model_authorization(&self) -> codesage_embed::model::ModelAuthorization {
        let root = self
            .db_path
            .parent()
            .and_then(Path::parent)
            .unwrap_or(Path::new(""));
        codesage_embed::model::ModelAuthorization::for_project(root)
    }

    fn config_path(&self) -> Option<PathBuf> {
        self.db_path.parent().map(|dir| dir.join("config.toml"))
    }

    fn config_changed(&self) -> bool {
        match self.config_path() {
            Some(path) => config_toml_stamp(&path) != self.config_stamp,
            None => true,
        }
    }

    /// A reset deletes index.db; cached state must not recreate an empty index.
    fn still_valid(&self) -> bool {
        !self.config_changed() && self.db_path.exists()
    }
}

fn config_toml_stamp(path: &Path) -> ConfigStamp {
    if crate::fsguard::reject_symlinked_project_dir(path).is_err() {
        return ConfigStamp::Rejected;
    }
    match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => ConfigStamp::Missing,
        Ok(meta) if meta.file_type().is_symlink() || !meta.is_file() => ConfigStamp::Rejected,
        Ok(meta) => ConfigStamp::Regular(meta.modified().ok()),
        Err(_) => ConfigStamp::Rejected,
    }
}

#[derive(Debug)]
pub(super) struct LoadedEmbeddingConfig {
    pub(super) config: EmbeddingConfig,
    semantic_error: Option<String>,
    watch: Option<bool>,
    exclude_patterns: Vec<String>,
}

/// Start on semantic queries unless explicitly configured; structural calls still
/// reconcile existing watchers and honor opt-out.
fn watcher_start_wanted(config_watch: Option<bool>, semantic_query: bool) -> bool {
    match config_watch {
        Some(true) => true,
        Some(false) => false,
        None => semantic_query,
    }
}

/// A pooled model paired with the artifact digest and verified-read metadata
/// baseline captured at load time so on-disk replacements, `chmod 000`, or
/// adjacent sidecars invalidate warm sessions.
struct LoadedModel<T> {
    model: Arc<FairMutex<T>>,
    artifact_digest: Option<String>,
    reuse_baseline: Option<codesage_embed::model::SessionReuseBaseline>,
}

impl<T> Clone for LoadedModel<T> {
    fn clone(&self) -> Self {
        Self {
            model: Arc::clone(&self.model),
            artifact_digest: self.artifact_digest.clone(),
            reuse_baseline: self.reuse_baseline.clone(),
        }
    }
}

/// Per-key locks serialize cold loads without blocking unrelated model keys.
type ModelSlot<T> = Arc<FairMutex<Option<LoadedModel<T>>>>;

/// The enclosing map mutex protects `last_used`.
struct ModelEntry<T> {
    slot: ModelSlot<T>,
    last_used: Instant,
}

type ModelMap<T> = Mutex<HashMap<String, ModelEntry<T>>>;

use crate::shared_model::{FairMutex, model_lock, run_encoded_plan_fairly};

/// Hold the map lock only for lookup; load under the per-key lock to prevent duplicate sessions.
/// When a resident session carries a `reuse_baseline` that no longer matches
/// disk (damaged, replaced, deleted, `chmod 000`, or adjacent `model.onnx_data`
/// added — including mid-load damage after the verified read), drops the
/// resident session first and reloads.
fn get_or_load_slot_with_baseline<T, F>(
    map: &ModelMap<T>,
    key: String,
    load: F,
) -> Result<(Arc<FairMutex<T>>, Option<String>)>
where
    F: FnOnce() -> Result<(
        T,
        Option<String>,
        Option<codesage_embed::model::SessionReuseBaseline>,
    )>,
{
    let slot = {
        let mut guard = map.lock();
        let entry = guard.entry(key).or_insert_with(|| ModelEntry {
            slot: Arc::new(FairMutex::new(None)),
            last_used: Instant::now(),
        });
        entry.last_used = Instant::now();
        entry.slot.clone()
    };
    let mut slot_guard = model_lock(&slot)?;
    if let Some(loaded) = slot_guard.as_ref()
        && loaded
            .reuse_baseline
            .as_ref()
            .is_none_or(codesage_embed::model::SessionReuseBaseline::still_matches)
    {
        return Ok((Arc::clone(&loaded.model), loaded.artifact_digest.clone()));
    }
    // Drop any obsolete resident session before loading its replacement so
    // GPU/RAM memory is released first.
    *slot_guard = None;
    let (value, artifact_digest, reuse_baseline) = load()?;
    let model = Arc::new(FairMutex::new(value));
    *slot_guard = Some(LoadedModel {
        model: Arc::clone(&model),
        artifact_digest: artifact_digest.clone(),
        reuse_baseline,
    });
    Ok((model, artifact_digest))
}

#[cfg(test)]
fn get_or_load_slot_with_digest<T, F>(
    map: &ModelMap<T>,
    key: String,
    load: F,
) -> Result<(Arc<FairMutex<T>>, Option<String>)>
where
    F: FnOnce() -> Result<(T, Option<String>)>,
{
    get_or_load_slot_with_baseline(map, key, || {
        let (value, digest) = load()?;
        Ok((value, digest, None))
    })
}

#[cfg(test)]
fn get_or_load_slot<T, F>(map: &ModelMap<T>, key: String, load: F) -> Result<Arc<FairMutex<T>>>
where
    F: FnOnce() -> Result<T>,
{
    get_or_load_slot_with_digest(map, key, || Ok((load()?, None))).map(|(model, _)| model)
}

/// Authorization and resident-runtime health run before the slot lookup, not
/// merely inside the cold loader, so a poisoned ONNX Runtime refuses warm
/// pooled embedders and rerankers until process restart.
fn get_or_load_authorized_slot_with_baseline_checked<T, I>(
    map: &ModelMap<T>,
    model: &str,
    check_runtime: impl FnOnce() -> Result<()>,
    identity: impl FnOnce() -> Result<(String, I)>,
    load: impl FnOnce(
        I,
    ) -> Result<(
        T,
        Option<String>,
        Option<codesage_embed::model::SessionReuseBaseline>,
    )>,
) -> Result<(Arc<FairMutex<T>>, Option<String>)> {
    check_runtime()?;
    let policy = codesage_embed::model::ModelAuthorization::current().pool_key(model)?;
    let (id, context) = identity()?;
    get_or_load_slot_with_baseline(map, format!("{policy}|{id}"), || load(context))
}

fn get_or_load_authorized_slot_with_baseline<T, I>(
    map: &ModelMap<T>,
    model: &str,
    identity: impl FnOnce() -> Result<(String, I)>,
    load: impl FnOnce(
        I,
    ) -> Result<(
        T,
        Option<String>,
        Option<codesage_embed::model::SessionReuseBaseline>,
    )>,
) -> Result<(Arc<FairMutex<T>>, Option<String>)> {
    get_or_load_authorized_slot_with_baseline_checked(
        map,
        model,
        codesage_embed::model::ensure_ort_runtime_unpoisoned,
        identity,
        load,
    )
}

/// Authorization runs before the slot lookup, not merely inside the cold loader.
fn get_or_load_authorized_slot<T>(
    map: &ModelMap<T>,
    model: &str,
    identity: impl FnOnce() -> Result<String>,
    load: impl FnOnce() -> Result<T>,
) -> Result<Arc<FairMutex<T>>> {
    get_or_load_authorized_slot_with_baseline(
        map,
        model,
        || Ok((identity()?, ())),
        |()| Ok((load()?, None, None)),
    )
    .map(|(model, _)| model)
}

/// Shrink arenas only for idle entries whose pool slot holds the sole
/// reference, so an active watcher or request never loses its CUDA arena
/// mid-pass. Drops the map lock before calling `shrink` because GPU calls can
/// block.
#[cfg(test)]
fn shrink_idle_from_map<T>(
    map: &ModelMap<T>,
    idle_after: Duration,
    shrink: impl FnMut(&mut T) -> Result<bool>,
) -> usize {
    shrink_idle_from_map_with(map, idle_after, |_| None, shrink)
}

fn shrink_idle_from_map_with<T>(
    map: &ModelMap<T>,
    idle_after: Duration,
    last_activity: impl FnMut(&T) -> Option<Instant>,
    shrink: impl FnMut(&mut T) -> Result<bool>,
) -> usize {
    shrink_idle_from_map_with_hook(map, idle_after, last_activity, shrink, || {})
}

fn shrink_idle_from_map_with_hook<T>(
    map: &ModelMap<T>,
    idle_after: Duration,
    mut last_activity: impl FnMut(&T) -> Option<Instant>,
    mut shrink: impl FnMut(&mut T) -> Result<bool>,
    between_scan_and_shrink: impl FnOnce(),
) -> usize {
    let candidates: Vec<(Arc<FairMutex<T>>, Instant)> = {
        let guard = map.lock();
        guard
            .values()
            .filter_map(|entry| {
                let slot = entry.slot.try_lock()?;
                match slot.as_ref() {
                    Some(loaded) if Arc::strong_count(&loaded.model) == 1 => {
                        Some((Arc::clone(&loaded.model), entry.last_used))
                    }
                    _ => None,
                }
            })
            .collect()
    };
    between_scan_and_shrink();
    let mut shrunk = 0usize;
    for (arc, last_used) in candidates {
        let Some(mut model) = arc.try_lock() else {
            continue;
        };
        // Re-check after dropping the map lock: 1 in the pool slot + 1 here.
        if Arc::strong_count(&arc) > 2 {
            continue;
        }
        let idle_since = last_activity(&model).unwrap_or(last_used);
        if idle_since.elapsed() < idle_after {
            continue;
        }
        match shrink(&mut model) {
            Ok(true) => shrunk += 1,
            Ok(false) => {}
            Err(error) => {
                tracing::warn!(
                    %error,
                    "shrinking idle embedder memory arena failed; automatic shrinking is now disabled for this session"
                );
            }
        }
    }
    shrunk
}

/// Run one idle-shrink attempt: return `Ok(true)` on shrink, `Ok(false)` when
/// clean or transiently failing (logged at debug), and `Err` once repeated
/// failures disable shrinking so the caller emits a single warning.
fn run_arena_shrink_step<T>(
    model: &mut T,
    needs_shrink: impl FnOnce(&T) -> bool,
    attempt: impl FnOnce(&mut T) -> Result<()>,
    is_disabled: impl FnOnce(&T) -> bool,
) -> Result<bool> {
    if !needs_shrink(model) {
        return Ok(false);
    }
    match attempt(model) {
        Ok(()) => Ok(true),
        Err(error) if is_disabled(model) => Err(error),
        Err(error) => {
            tracing::debug!(
                %error,
                "shrinking idle embedder memory arena failed; will retry"
            );
            Ok(false)
        }
    }
}

/// Evict idle models only when the pool owns the last reference. Skip busy load
/// slots and drop models outside the map lock because CUDA teardown can block.
fn evict_idle_from_map<T>(map: &ModelMap<T>, timeout: Duration) -> usize {
    evict_idle_from_map_with(map, timeout, |_| None)
}

fn evict_idle_from_map_with<T>(
    map: &ModelMap<T>,
    timeout: Duration,
    mut last_activity: impl FnMut(&T) -> Option<Instant>,
) -> usize {
    let mut taken: Vec<LoadedModel<T>> = Vec::new();
    {
        let mut guard = map.lock();
        guard.retain(|_key, entry| {
            if entry.last_used.elapsed() < timeout {
                return true;
            }
            let Some(mut slot_guard) = entry.slot.try_lock() else {
                return true; // busy (loading or cloning); leave it
            };
            match slot_guard.as_ref() {
                Some(loaded) if Arc::strong_count(&loaded.model) == 1 => {
                    let Some(model) = loaded.model.try_lock() else {
                        return true;
                    };
                    if let Some(at) = last_activity(&model)
                        && at.elapsed() < timeout
                    {
                        entry.last_used = entry.last_used.max(at);
                        return true;
                    }
                    drop(model);
                    taken.push(slot_guard.take().expect("just matched Some"));
                    false // drop the now-empty entry from the map
                }
                _ => true, // unloaded already, or a call holds a clone
            }
        });
    }
    let count = taken.len();
    drop(taken); // ORT Session teardown happens here, outside the map lock
    count
}

const PROJECT_CACHE_CAPACITY: usize = 64;
const RAW_PROJECT_CACHE_CAPACITY: usize = 256;

#[derive(Default)]
struct ProjectCache {
    projects: VecDeque<(PathBuf, ProjectState)>,
    resolved: VecDeque<(String, PathBuf)>,
}

impl ProjectCache {
    fn canonical(&mut self, root: &Path) -> Option<ProjectState> {
        let position = self
            .projects
            .iter()
            .position(|(key, state)| key == root && state.still_valid())?;
        let entry = self.projects.remove(position)?;
        let state = entry.1.clone();
        self.projects.push_back(entry);
        Some(state)
    }

    fn raw(&mut self, project: &str) -> Option<ProjectState> {
        let position = self.resolved.iter().position(|(key, _)| key == project)?;
        let root = self.resolved.get(position)?.1.clone();
        let state = self.canonical(&root)?;
        let entry = self.resolved.remove(position)?;
        self.resolved.push_back(entry);
        Some(state)
    }

    fn insert(
        &mut self,
        project: &str,
        root: &Path,
        state: &ProjectState,
        watchers: &HashMap<PathBuf, WatcherEntry>,
    ) -> bool {
        let existing = self.projects.iter().position(|(key, _)| key == root);
        if let Some(position) = existing {
            self.projects.remove(position);
        } else if self.projects.len() == PROJECT_CACHE_CAPACITY {
            let Some(position) = self
                .projects
                .iter()
                .position(|(key, _)| !watcher_is_alive(watchers, key))
            else {
                // Cache admission must not terminate a live watcher or reject a tool call.
                return false;
            };
            if let Some((evicted, _)) = self.projects.remove(position) {
                self.resolved.retain(|(_, root)| root != &evicted);
            }
        }
        self.projects.push_back((root.to_path_buf(), state.clone()));
        if let Some(position) = self.resolved.iter().position(|(key, _)| key == project) {
            self.resolved.remove(position);
        } else if self.resolved.len() == RAW_PROJECT_CACHE_CAPACITY {
            let Some(position) = self
                .resolved
                .iter()
                .position(|(_, key)| !watcher_is_alive(watchers, key))
            else {
                return existing.is_none();
            };
            self.resolved.remove(position);
        }
        self.resolved
            .push_back((project.to_string(), root.to_path_buf()));
        existing.is_none()
    }
}

fn watcher_is_alive(watchers: &HashMap<PathBuf, WatcherEntry>, root: &Path) -> bool {
    watchers
        .get(root)
        .is_some_and(|entry| entry.alive.load(Ordering::SeqCst))
}

struct WatcherLifecycleLease<'a> {
    registry: &'a Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>,
    root: PathBuf,
    slot: Option<Arc<Mutex<()>>>,
}

impl<'a> WatcherLifecycleLease<'a> {
    fn acquire(registry: &'a Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>, root: &Path) -> Self {
        let slot = registry
            .lock()
            .entry(root.to_path_buf())
            .or_default()
            .clone();
        Self {
            registry,
            root: root.to_path_buf(),
            slot: Some(slot),
        }
    }

    fn lock(&self) -> parking_lot::MutexGuard<'_, ()> {
        self.slot
            .as_ref()
            .expect("a live lifecycle lease owns its slot until drop")
            .lock()
    }
}

impl Drop for WatcherLifecycleLease<'_> {
    fn drop(&mut self) {
        let mut registry = self.registry.lock();
        if let Some(slot) = self.slot.take() {
            if Arc::strong_count(&slot) == 2 {
                registry.remove(&self.root);
            }
            // Release our reference under the registry lock so concurrent last drops see it.
            drop(slot);
        }
    }
}

pub(crate) struct CodeSageServerState {
    pub(super) diagnostics: super::diagnostics::Diagnostics,
    pub(super) work: super::work::WorkCoordinator,
    pub(super) overview_cache: super::overview_cache::OverviewCache,
    pub(super) overlay_cache: super::overlay::OverlayCache,
    pub(super) overview_cache_enabled: bool,
    /// Per-project drift and semantic coverage behind the response envelope's
    /// `index` block, recomputed at most once per generation or TTL.
    pub(super) index_facts: super::envelope::IndexFactsCache,
    /// Working-tree content hashes behind `_meta.stale_files`.
    pub(super) file_digests: super::file_digests::FileDigests,
    /// `CODESAGE_ENVELOPE=legacy` in the daemon's environment suppresses every
    /// envelope key for the daemon's whole lifetime, like `RUST_LOG`.
    pub(super) envelope_enabled: bool,
    project_cache: Mutex<ProjectCache>,
    /// Path-sidecar verdicts shared by the per-request chunk-table handles.
    sidecar_verdicts: codesage_storage::PathSidecarVerdicts,
    /// Stands in for the embedder's dimension and the resolved model
    /// fingerprint in [`CodeSageServer::open_db_for`], which otherwise need
    /// real model files.
    #[cfg(test)]
    semantic_identity_for_tests: std::sync::OnceLock<(usize, codesage_graph::SemanticFingerprint)>,
    embedders: ModelMap<Embedder>,
    rerankers: ModelMap<Reranker>,
    /// One watcher per canonical project root, started lazily and reaped on shutdown.
    watchers: Mutex<HashMap<PathBuf, WatcherEntry>>,
    watcher_lifecycle: Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>,
}

/// A signalled but alive watcher retains its slot while draining. A restart waits
/// for exit to avoid overlapping indexing and status-file writes.
struct WatcherEntry {
    shutdown: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    config_key: String,
    thread: Option<std::thread::JoinHandle<()>>,
    /// First observed stop; bounds how long a wedged thread reserves its slot.
    stopping_since: Option<Instant>,
}

/// Bound restart waits inside tool calls; later calls retry.
const WATCHER_RESTART_WAIT: Duration = Duration::from_secs(5);

/// Detach long-wedged watchers so one stuck drain cannot permanently disable reindexing.
/// The detached thread retains its own AliveGuard.
const WATCHER_STUCK_FORCE_DETACH: Duration = Duration::from_secs(15 * 60);

/// How long the last-client stop waits for each watcher to finish its drain
/// before leaving its slot in place as still-stopping.
pub(crate) const WATCHER_STOP_WAIT: Duration = Duration::from_secs(60);

const WATCHER_EXIT_POLL: Duration = Duration::from_millis(20);

fn wait_for_watcher_exit(alive: &AtomicBool, deadline: Instant) -> bool {
    loop {
        if !alive.load(Ordering::SeqCst) {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        std::thread::sleep(WATCHER_EXIT_POLL.min(deadline - now));
    }
}

/// Signal all watchers and share one wait deadline. Timed-out slots retain their
/// join handles and remain unavailable for replacement.
fn stop_all_watchers(watchers: &Mutex<HashMap<PathBuf, WatcherEntry>>, wait: Duration) -> usize {
    stop_all_watchers_if(watchers, wait, || true).expect("an unconditional stop never aborts")
}

/// Check `still_wanted` under the registry lock before signalling. This closes the
/// race between last-client disconnect and a new client finding the old watcher.
fn stop_all_watchers_if(
    watchers: &Mutex<HashMap<PathBuf, WatcherEntry>>,
    wait: Duration,
    still_wanted: impl FnOnce() -> bool,
) -> Option<usize> {
    let deadline = Instant::now() + wait;
    let mut stopping = Vec::new();
    {
        let mut guard = watchers.lock();
        if !still_wanted() {
            tracing::info!("watcher stop aborted: a client connected before it landed");
            return None;
        }
        for (root, entry) in guard.iter_mut() {
            entry.shutdown.store(true, Ordering::SeqCst);
            tracing::info!(root = %root.display(), "signalling watcher shutdown");
            stopping.push((root.clone(), entry.alive.clone(), entry.thread.take()));
        }
    }
    let mut still_stopping = 0;
    for (root, alive, thread) in stopping {
        if wait_for_watcher_exit(&alive, deadline) {
            if let Some(handle) = thread
                && handle.join().is_err()
            {
                tracing::warn!(root = %root.display(), "watcher thread panicked during shutdown");
            }
            let mut guard = watchers.lock();
            // Only the slot this stop owns: a start request may already have
            // replaced a dead entry with a fresh watcher.
            if guard
                .get(&root)
                .is_some_and(|entry| Arc::ptr_eq(&entry.alive, &alive))
            {
                guard.remove(&root);
            }
            tracing::info!(root = %root.display(), "watcher stopped");
        } else {
            still_stopping += 1;
            tracing::warn!(
                root = %root.display(),
                waited_secs = wait.as_secs(),
                "watcher still draining after the stop wait; its slot stays reserved until it exits"
            );
            let mut guard = watchers.lock();
            if let Some(entry) = guard
                .get_mut(&root)
                .filter(|entry| Arc::ptr_eq(&entry.alive, &alive))
            {
                entry.thread = thread;
            }
        }
    }
    Some(still_stopping)
}

#[derive(Debug, PartialEq, Eq)]
enum WatcherSlot {
    /// A live watcher with this config already owns the slot.
    Running,
    /// The slot is reserved for the caller, who must spawn into it (or let
    /// its [`WatcherReservation`] release it).
    Reserved,
    /// A watcher on this root is still stopping past the wait. Nothing was
    /// reserved; the caller must not spawn. A later call retries.
    StillStopping,
}

/// Retire stale configurations and wait for draining watchers before reserving.
/// Overlapping watchers duplicate indexing and race on the status file.
fn reserve_watcher_slot(
    watchers: &Mutex<HashMap<PathBuf, WatcherEntry>>,
    root: &Path,
    config_key: &str,
    shutdown: &Arc<AtomicBool>,
    alive: &Arc<AtomicBool>,
    wait: Duration,
) -> WatcherSlot {
    let deadline = Instant::now() + wait;
    loop {
        let mut guard = watchers.lock();
        if let Some(entry) = guard.get_mut(root)
            && entry.alive.load(Ordering::SeqCst)
        {
            if !entry.shutdown.load(Ordering::SeqCst) {
                if entry.config_key == config_key {
                    return WatcherSlot::Running;
                }
                entry.shutdown.store(true, Ordering::SeqCst);
            }
            let old_alive = entry.alive.clone();
            let thread = entry.thread.take();
            drop(guard);
            if !wait_for_watcher_exit(&old_alive, deadline) {
                let mut guard = watchers.lock();
                // Restore the handle only if this is still our slot; detach only past the wedge timeout.
                let wedged = match guard
                    .get_mut(root)
                    .filter(|entry| Arc::ptr_eq(&entry.alive, &old_alive))
                {
                    Some(entry) => {
                        entry.thread = thread;
                        let since = *entry.stopping_since.get_or_insert_with(Instant::now);
                        if since.elapsed() >= WATCHER_STUCK_FORCE_DETACH {
                            guard.remove(root);
                            tracing::error!(
                                root = %root.display(),
                                stuck_secs = since.elapsed().as_secs(),
                                "watcher wedged in shutdown; detaching its slot so a fresh watcher can spawn"
                            );
                            true
                        } else {
                            false
                        }
                    }
                    // Another stop path already reaped the slot; nothing to
                    // spawn into from this call.
                    None => return WatcherSlot::StillStopping,
                };
                drop(guard);
                if wedged {
                    continue;
                }
                return WatcherSlot::StillStopping;
            }
            if let Some(handle) = thread
                && handle.join().is_err()
            {
                tracing::warn!(root = %root.display(), "watcher thread panicked before restart");
            }
            // Re-check under the lock: another start request may have
            // replaced the dead entry while this one waited.
            continue;
        }
        guard.insert(
            root.to_path_buf(),
            WatcherEntry {
                shutdown: shutdown.clone(),
                alive: alive.clone(),
                config_key: config_key.to_string(),
                thread: None,
                stopping_since: None,
            },
        );
        return WatcherSlot::Reserved;
    }
}

/// Clear liveness even when the watcher unwinds, allowing later calls to respawn it.
struct AliveGuard(Arc<AtomicBool>);

impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Release failed spawns' reservations; token identity prevents removing a replacement.
struct WatcherReservation<'a> {
    watchers: &'a Mutex<HashMap<PathBuf, WatcherEntry>>,
    root: PathBuf,
    token: Arc<AtomicBool>,
    armed: bool,
}

impl WatcherReservation<'_> {
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for WatcherReservation<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut watchers = self.watchers.lock();
        if watchers
            .get(&self.root)
            .is_some_and(|e| Arc::ptr_eq(&e.shutdown, &self.token))
        {
            watchers.remove(&self.root);
        }
    }
}

/// Retire watchers when embedding identity or exclusions change. Use cached artifact
/// stat metadata, not hashing or downloads, on this per-call path. First load replaces
/// `uncached` and causes one restart.
fn watcher_config_key(state: &ProjectState) -> String {
    state.model_authorization().scope(|| {
        let embedding =
            if state.embedding_config.model.is_empty() || state.embedding_config_error.is_some() {
                "structural-only".to_string()
            } else {
                let identity = cached_artifact_identity(&state.embedding_config);
                watcher_key(&state.embedding_config, &identity)
            };
        let policy = codesage_embed::model::ModelAuthorization::current()
            .pool_key(&state.embedding_config.model)
            .unwrap_or_else(|_| "denied".to_string());
        format!(
            "{embedding}|policy:{policy}|excludes:{:?}",
            state.exclude_patterns
        )
    })
}

fn watcher_key(config: &EmbeddingConfig, artifact_identity: &str) -> String {
    match (
        embedder_pool_key(config, artifact_identity),
        config.effective_batch_size(),
    ) {
        (Ok(key), Ok(batch_size)) => format!("{key}|batch:{batch_size}"),
        (Err(e), _) | (_, Err(e)) => format!("invalid-config|{e}"),
    }
}

/// Path/size/mtime of the model files already in the local cache; a label
/// when they are not there or cannot be stat'ed. Never downloads or reads.
fn cached_artifact_identity(config: &EmbeddingConfig) -> String {
    match codesage_embed::model::cached_model_artifacts(&config.model, &config.device) {
        Some(artifacts) => artifacts
            .stat_key()
            .unwrap_or_else(|| "unreadable".to_string()),
        None => "uncached".to_string(),
    }
}

/// Include pooling and artifact digest: the same model name may produce incompatible vectors.
/// Normalize device spelling and omit `batch_size` so projects sharing one model and
/// execution provider reuse one resident ONNX session while honoring per-project batch caps.
fn embedder_pool_key(config: &EmbeddingConfig, artifact_digest: &str) -> Result<String> {
    config.effective_batch_size()?;
    codesage_embed::config::validate_device(&config.device)?;
    let provider = codesage_embed::fingerprint::configured_execution_provider(&config.device);
    Ok(format!(
        "{}|{provider}|{:?}|{artifact_digest}",
        config.model,
        config.pooling_strategy()
    ))
}

/// Memory for index vectors over all projects, from `CODESAGE_VECTOR_CACHE_MB`; 0 keeps none.
fn vector_cache_mb(configured: Option<&str>) -> usize {
    const DEFAULT_MB: usize = 400;
    match configured.map(|value| value.trim().parse::<usize>()) {
        None => DEFAULT_MB,
        Some(Ok(mb)) => mb.min(1 << 20),
        Some(Err(_)) => {
            tracing::warn!(
                "invalid CODESAGE_VECTOR_CACHE_MB (want whole megabytes); using {DEFAULT_MB}"
            );
            DEFAULT_MB
        }
    }
}

fn reranker_pool_key(reranker_model: &str, device: &str) -> Result<String> {
    codesage_embed::config::validate_device(device)?;
    let provider = codesage_embed::fingerprint::configured_execution_provider(device);
    Ok(format!("{reranker_model}|{provider}"))
}

/// Model resolution, download, and session creation failures share one code
/// and remedy; the cause chain stays attached for the readable message.
fn model_error(context: &str, error: anyhow::Error) -> anyhow::Error {
    McpError::new(ErrorCode::Model, context)
        .command(DOCTOR_COMMAND)
        .source(error)
        .into()
}

/// Resolve the pool key and expected artifact digest for `config`.
/// Pinned allowlisted models derive their expected digest from canonical
/// `ModelPin` hashes plus the ONNX Runtime library without touching cached
/// weight files on disk, while warm reuse is validated against the
/// `SessionReuseBaseline` captured during the verified read in `Embedder::new`.
fn resolved_embedder_identity(config: &EmbeddingConfig) -> Result<(String, String)> {
    config.effective_batch_size()?;
    codesage_embed::config::validate_device(&config.device)?;
    let digest = if let Some(pinned_digest) =
        codesage_embed::model::pinned_model_artifact_digest(&config.model, &config.device)?
    {
        pinned_digest
    } else {
        let artifacts =
            codesage_embed::model::resolve_model_artifacts(&config.model, &config.device)
                .with_context(|| format!("resolving model files for {:?}", config.model))?;
        codesage_embed::fingerprint::model_artifact_digest(&artifacts)?
    };
    let key = embedder_pool_key(config, &digest)?;
    Ok((key, digest))
}

#[cfg(test)]
fn resolved_embedder_pool_key(config: &EmbeddingConfig) -> Result<String> {
    resolved_embedder_identity(config).map(|(key, _)| key)
}

/// Derive the fingerprint from the session's load-time verified artifact digest
/// and actual execution provider so post-lookup file replacements cannot relabel
/// a resident session and CUDA-to-CPU fallbacks attest the portable graph they run.
fn session_fingerprint(
    config: &EmbeddingConfig,
    embedder: &Embedder,
    artifact_digest: &str,
) -> codesage_graph::SemanticFingerprint {
    codesage_graph::SemanticFingerprint::with_artifact_digest(
        config,
        embedder.dim(),
        artifact_digest,
    )
    .with_execution_provider(embedder.execution_provider())
}

/// Keep the final compatibility check, inference, and every retrieval read on one generation.
fn with_query_snapshot<R>(
    db: &Database,
    produces: &codesage_graph::SemanticFingerprint,
    embed: impl FnOnce() -> Result<Vec<f32>>,
    retrieve: impl FnOnce(&Database, &[f32]) -> Result<R>,
) -> Result<R> {
    let _snapshot = db.read_snapshot()?;
    codesage_graph::require_current_semantic_table(db, produces)?;
    let embedding = embed()?;
    retrieve(db, &embedding)
}

/// Non-empty batches must attest this session's fingerprint. Empty probes may omit it.
/// The mismatch marker tells clients to abort rather than fall back privately.
fn check_expected_fingerprint(expected: Option<&str>, produces: &str, probe: bool) -> Result<()> {
    match expected {
        Some(expected) if expected != produces => bail!(
            "{} daemon session produces {produces:?}, caller attests {expected:?}",
            super::EMBED_TEXTS_FINGERPRINT_MISMATCH
        ),
        None if !probe => bail!(
            "{} caller sent no fingerprint with a non-empty request; daemon session produces \
             {produces:?}",
            super::EMBED_TEXTS_FINGERPRINT_MISMATCH
        ),
        _ => Ok(()),
    }
}

impl CodeSageServerState {
    pub(crate) fn new() -> Self {
        Self {
            diagnostics: super::diagnostics::Diagnostics::new(
                std::env::var("CODESAGE_DIAGNOSTICS").as_deref() != Ok("0"),
            ),
            work: super::work::WorkCoordinator::new(super::work::WorkLimits::default())
                .expect("built-in work limits are valid"),
            overview_cache: super::overview_cache::OverviewCache::default(),
            overlay_cache: super::overlay::OverlayCache::default(),
            overview_cache_enabled: std::env::var("CODESAGE_OVERVIEW_CACHE").as_deref() != Ok("0"),
            index_facts: super::envelope::IndexFactsCache::default(),
            file_digests: super::file_digests::FileDigests::default(),
            envelope_enabled: super::envelope::enabled_from(
                std::env::var("CODESAGE_ENVELOPE").ok().as_deref(),
            ),
            project_cache: Mutex::new(ProjectCache::default()),
            sidecar_verdicts: codesage_storage::PathSidecarVerdicts::with_vector_budget(
                vector_cache_mb(std::env::var("CODESAGE_VECTOR_CACHE_MB").ok().as_deref()) << 20,
            ),
            #[cfg(test)]
            semantic_identity_for_tests: std::sync::OnceLock::new(),
            embedders: Mutex::new(HashMap::new()),
            rerankers: Mutex::new(HashMap::new()),
            watchers: Mutex::new(HashMap::new()),
            watcher_lifecycle: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn shutdown_work(&self) {
        self.work.shutdown();
    }

    pub(crate) fn active_work(&self) -> usize {
        let snapshot = self.work.snapshot();
        snapshot.running.iter().sum::<usize>() + snapshot.queued.iter().sum::<usize>()
    }

    fn cache_project(&self, project: &str, root: &Path, state: &ProjectState) -> bool {
        let mut watchers = self.watchers.lock();
        watchers.retain(|_, entry| entry.alive.load(Ordering::SeqCst));
        self.project_cache
            .lock()
            .insert(project, root, state, &watchers)
    }

    pub(super) fn project_cache_stats(&self) -> serde_json::Value {
        let watchers = self.watchers.lock();
        let cache = self.project_cache.lock();
        serde_json::json!({
            "canonical_roots": cache.projects.len(),
            "raw_paths": cache.resolved.len(),
            "canonical_capacity": PROJECT_CACHE_CAPACITY,
            "raw_capacity": RAW_PROJECT_CACHE_CAPACITY,
            "live_watchers": watchers.values().filter(|entry| entry.alive.load(Ordering::SeqCst)).count(),
            "watcher_entries": watchers.len(),
            "lifecycle_locks": self.watcher_lifecycle.lock().len(),
        })
    }

    /// Close path-sidecar observers whose index file was deleted or replaced;
    /// see [`codesage_storage::PathSidecarVerdicts::prune`].
    pub(crate) fn release_stale_index_observers(&self) -> usize {
        self.sidecar_verdicts.prune()
    }

    /// Free index vectors no search has used for `idle`; returns the bytes.
    pub(crate) fn release_idle_vectors(&self, idle: Duration) -> usize {
        self.sidecar_verdicts.release_idle_vectors(idle)
    }

    #[cfg(test)]
    pub(crate) fn sidecar_verdicts_for_tests(&self) -> &codesage_storage::PathSidecarVerdicts {
        &self.sidecar_verdicts
    }

    /// Evict unused models without touching in-flight references. Call malloc_trim once
    /// after the sweep, not per model.
    pub(crate) fn evict_idle_models(&self, timeout: Duration) -> usize {
        evict_idle_from_map_with(&self.embedders, timeout, |emb| {
            emb.last_inference_completed()
        }) + evict_idle_from_map(&self.rerankers, timeout)
    }

    /// Shrink CUDA/CPU BFC arenas on embedders that finished bulk batches and
    /// have been idle at least `idle_after` since inference completed, returning
    /// transient indexing workspace without unloading the resident session.
    pub(crate) fn shrink_idle_arenas(&self, idle_after: Duration) -> usize {
        if codesage_embed::model::ensure_ort_runtime_unpoisoned().is_err() {
            return 0;
        }
        shrink_idle_from_map_with(
            &self.embedders,
            idle_after,
            |emb| emb.last_inference_completed(),
            |emb| {
                run_arena_shrink_step(
                    emb,
                    Embedder::needs_arena_shrink,
                    Embedder::shrink_arena,
                    Embedder::arena_shrink_disabled,
                )
            },
        )
    }

    /// Stop and join watchers within `wait`; timed-out slots stay reserved.
    /// Blocks: call outside async workers.
    pub(crate) fn shutdown_all_watchers(&self, wait: Duration) -> usize {
        stop_all_watchers(&self.watchers, wait)
    }

    /// Abort without signalling if a new client arrived before the registry lock was acquired.
    pub(crate) fn shutdown_watchers_if_no_client(
        &self,
        wait: Duration,
        active_clients: &std::sync::atomic::AtomicUsize,
    ) -> Option<usize> {
        stop_all_watchers_if(&self.watchers, wait, || {
            active_clients.load(Ordering::SeqCst) == 0
        })
    }
}

impl CodeSageServer {
    pub(super) fn resolve_project(&self, project: &str) -> Result<ProjectState> {
        let state = self.resolve_project_inner(project)?;
        self.maybe_start_watcher(&state, false);
        Ok(state)
    }

    fn maybe_start_watcher(&self, state: &ProjectState, semantic_query: bool) {
        let Some(root) = state.db_path.parent().and_then(|p| p.parent()) else {
            return;
        };
        let lifecycle = WatcherLifecycleLease::acquire(&self.state.watcher_lifecycle, root);
        let _lifecycle = lifecycle.lock();
        if !state.db_path.exists() {
            self.stop_project_watcher(root);
            return;
        }
        // A query may have resolved the old config before another query
        // stopped its watcher. Never let that delayed query restore it.
        let refreshed;
        let state = if state.still_valid() {
            state
        } else {
            match self.resolve_project_inner(&root.to_string_lossy()) {
                Ok(current) => {
                    refreshed = current;
                    &refreshed
                }
                Err(error) => {
                    tracing::warn!(%error, root = %root.display(), "could not refresh watcher config");
                    self.stop_project_watcher(root);
                    return;
                }
            }
        };
        if !crate::statewatcher::watch_enabled(root, state.watch)
            || state.embedding_config_error.is_some()
        {
            self.stop_project_watcher(root);
            return;
        }
        let already_started = self
            .state
            .watchers
            .lock()
            .get(root)
            .is_some_and(|entry| entry.alive.load(Ordering::SeqCst));
        if watcher_start_wanted(state.watch, semantic_query) || already_started {
            self.ensure_watcher(root, state);
        }
    }

    fn stop_project_watcher(&self, root: &Path) {
        let (alive, thread) = {
            let mut watchers = self.state.watchers.lock();
            let Some(entry) = watchers.get_mut(root) else {
                return;
            };
            entry.shutdown.store(true, Ordering::SeqCst);
            (entry.alive.clone(), entry.thread.take())
        };
        if wait_for_watcher_exit(&alive, Instant::now() + WATCHER_RESTART_WAIT) {
            if let Some(thread) = thread
                && thread.join().is_err()
            {
                tracing::warn!(root = %root.display(), "watcher thread panicked during config reload");
            }
            let mut watchers = self.state.watchers.lock();
            if watchers
                .get(root)
                .is_some_and(|entry| Arc::ptr_eq(&entry.alive, &alive))
            {
                watchers.remove(root);
            }
        } else {
            let mut watchers = self.state.watchers.lock();
            if let Some(entry) = watchers
                .get_mut(root)
                .filter(|entry| Arc::ptr_eq(&entry.alive, &alive))
            {
                entry.thread = thread;
            }
            tracing::warn!(root = %root.display(), "disabled watcher still draining; replacement remains blocked");
        }
    }

    pub(super) fn resolve_project_inner(&self, project: &str) -> Result<ProjectState> {
        self.resolve_project_inner_mode(project, false)
    }

    pub(super) fn resolve_project_read_only(&self, project: &str) -> Result<ProjectState> {
        self.resolve_project_inner_mode(project, true)
    }

    fn resolve_project_inner_mode(&self, project: &str, read_only: bool) -> Result<ProjectState> {
        // Cached roots still need config-mtime and index-existence checks after edits or resets.
        if let Some(state) = self.state.project_cache.lock().raw(project) {
            return Ok(state);
        }
        let path = PathBuf::from(project);
        if !path.is_absolute() {
            return Err(McpError::new(
                ErrorCode::ProjectPath,
                format!(
                    "`project` must be an absolute path, got `{project}`. Pass the absolute project root."
                ),
            )
            .into());
        }
        let canonical = path.canonicalize().map_err(|e| {
            McpError::new(
                ErrorCode::ProjectPath,
                format!("project path `{project}` does not exist: {e}"),
            )
        })?;
        {
            let state = self.state.project_cache.lock().canonical(&canonical);
            if let Some(state) = state {
                self.state.cache_project(project, &canonical, &state);
                return Ok(state);
            }
        }
        // Match CLI root discovery: the nearest onboarded ancestor owns nested paths.
        let mut enclosing = canonical.clone();
        loop {
            if enclosing.join(".codesage").join("index.db").exists() {
                break;
            }
            if !enclosing.pop() {
                return Err(McpError::new(
                    ErrorCode::NotOnboarded,
                    format!(
                        "project `{}` is not onboarded (no .codesage/index.db). \
                         Run `/codesage-onboard {}` to initialize.",
                        canonical.display(),
                        canonical.display()
                    ),
                )
                .remedy(super::error::Remedy::command_in(
                    ONBOARD_COMMAND,
                    canonical.to_string_lossy(),
                ))
                .into());
            }
        }
        let canonical = enclosing;
        let codesage_dir = canonical.join(".codesage");
        let db_path = codesage_dir.join("index.db");
        let config_path = codesage_dir.join("config.toml");
        // Stat before reading so a racing replacement leaves an old stamp and forces a reload.
        let config_stamp = config_toml_stamp(&config_path);
        let embedding_config = load_embedding_config(&config_path);
        let state = ProjectState {
            db_path: db_path.clone(),
            embedding_config: embedding_config.config,
            embedding_config_error: embedding_config.semantic_error,
            watch: embedding_config.watch,
            exclude_patterns: embedding_config.exclude_patterns,
            config_stamp,
        };
        // Keep structural calls available, but never cache errors that a config repair can fix.
        if read_only || state.embedding_config_error.is_some() {
            return Ok(state);
        }
        // Reloads replace stale state; admission after an eviction registers it again.
        let newly_registered = self.state.cache_project(project, &canonical, &state);
        if newly_registered && let Err(e) = write_drift_log_for_project(&canonical, &db_path) {
            tracing::debug!(error = %e, "drift log append failed");
        }
        Ok(state)
    }

    /// Ensure a pooled-model watcher exists. Spawn errors are logged without failing the tool call.
    fn ensure_watcher(&self, root: &Path, state: &ProjectState) {
        let config_key = watcher_config_key(state);
        let shutdown = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));

        // Reserve under the registry lock to prevent concurrent first calls from double-spawning.
        match reserve_watcher_slot(
            &self.state.watchers,
            root,
            &config_key,
            &shutdown,
            &alive,
            WATCHER_RESTART_WAIT,
        ) {
            WatcherSlot::Running => return,
            WatcherSlot::StillStopping => {
                tracing::info!(
                    root = %root.display(),
                    "previous watcher still draining; not spawning a replacement on this call"
                );
                return;
            }
            WatcherSlot::Reserved => {}
        }
        // Early returns must release the reservation or a never-spawned watcher looks alive forever.
        let reservation = WatcherReservation {
            watchers: &self.state.watchers,
            root: root.to_path_buf(),
            token: shutdown.clone(),
            armed: true,
        };

        // Invalid config must not silently substitute default exclusions; retry after repair.
        let project_config = match crate::load_project_config(root) {
            Ok(config) => config,
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    root = %root.display(),
                    "could not load project config; not spawning watcher"
                );
                return;
            }
        };
        let config_watch = project_config.index.as_ref().and_then(|i| i.watch);
        if !crate::statewatcher::watch_enabled(root, config_watch) {
            return;
        }

        let exclude_patterns = crate::get_exclude_patterns(&project_config);

        // Resolve the pooled model lazily so idle watchers do not force a load.
        let embedder: Option<crate::statewatcher::EmbedderProvider> =
            if state.embedding_config.model.is_empty() || state.embedding_config_error.is_some() {
                None
            } else {
                let server = self.clone();
                let cfg = state.embedding_config.clone();
                let root = root.to_path_buf();
                Some(Arc::new(move || {
                    codesage_embed::model::ModelAuthorization::for_project(&root).scope(|| {
                        let (model, artifact_digest) =
                            server.get_or_load_embedder_with_digest(&cfg)?;
                        Ok(crate::statewatcher::ProvidedEmbedder {
                            model,
                            artifact_digest,
                        })
                    })
                }))
            };

        let watcher_config = crate::statewatcher::StateWatcherConfig {
            project_root: root.to_path_buf(),
            db_path: state.db_path.clone(),
            embed_config: state.embedding_config.clone(),
            exclude_patterns,
            debounce_ms: crate::statewatcher::resolve_debounce_ms(),
            idle_timeout: crate::statewatcher::resolve_idle_timeout(),
            mode: crate::statewatcher::WatcherMode::Daemon,
            embedder,
            shutdown: shutdown.clone(),
            backpressure: true,
        };

        let alive_clone = alive.clone();
        let root_disp = root.to_path_buf();
        let spawned = std::thread::Builder::new()
            .name("cs-watch".to_string())
            .spawn(move || {
                let _alive_guard = AliveGuard(alive_clone);
                if let Err(e) = crate::statewatcher::run_statewatcher(watcher_config) {
                    tracing::error!(error = %e, root = %root_disp.display(), "watcher exited with error");
                }
            });

        match spawned {
            Ok(join) => {
                {
                    let mut watchers = self.state.watchers.lock();
                    if let Some(entry) = watchers
                        .get_mut(root)
                        .filter(|entry| Arc::ptr_eq(&entry.shutdown, &shutdown))
                    {
                        entry.thread = Some(join);
                    }
                }
                reservation.disarm();
                tracing::info!(root = %root.display(), "live watcher started");
            }
            Err(e) => {
                tracing::warn!(error = %e, root = %root.display(), "failed to spawn watcher thread");
            }
        }
    }

    fn get_or_load_embedder_with_digest(
        &self,
        config: &EmbeddingConfig,
    ) -> Result<(Arc<FairMutex<Embedder>>, String)> {
        let load = || -> Result<(Arc<FairMutex<Embedder>>, String)> {
            let (model, digest) = get_or_load_authorized_slot_with_baseline(
                &self.state.embedders,
                &config.model,
                || resolved_embedder_identity(config),
                |expected_digest| {
                    let embedder = Embedder::new(config).with_context(|| {
                        format!(
                            "loading embedding model '{}' on device '{}'",
                            config.model, config.device
                        )
                    })?;
                    let loaded_digest = embedder.loaded_artifact_digest().to_string();
                    if embedder.execution_provider()
                        == codesage_embed::fingerprint::configured_execution_provider(
                            &config.device,
                        )
                    {
                        anyhow::ensure!(
                            loaded_digest == expected_digest,
                            "model artifacts changed while loading pooled embedder '{}' \
                             (expected {expected_digest}, loaded {loaded_digest})",
                            config.model
                        );
                    }
                    let baseline = embedder.reuse_baseline();
                    Ok((embedder, Some(loaded_digest), Some(baseline)))
                },
            )?;
            let artifact_digest = digest.ok_or_else(|| {
                anyhow::anyhow!(
                    "pooled embedding session for '{}' is missing its load-time artifact digest",
                    config.model
                )
            })?;
            Ok((model, artifact_digest))
        };
        load().map_err(|error| model_error("embedding model unavailable", error))
    }

    fn get_or_load_embedder(&self, config: &EmbeddingConfig) -> Result<Arc<FairMutex<Embedder>>> {
        self.get_or_load_embedder_with_digest(config)
            .map(|(model, _)| model)
    }

    fn get_or_load_reranker(
        &self,
        reranker_model: &str,
        device: &str,
    ) -> Result<Arc<FairMutex<Reranker>>> {
        get_or_load_authorized_slot(
            &self.state.rerankers,
            reranker_model,
            || reranker_pool_key(reranker_model, device),
            || {
                Reranker::new(reranker_model, device).with_context(|| {
                    format!("loading reranker model '{reranker_model}' on device '{device}'")
                })
            },
        )
        .map_err(|error| model_error("reranker model unavailable", error))
    }

    fn semantic_embedding_config<'a>(
        &self,
        state: &'a ProjectState,
    ) -> Result<&'a EmbeddingConfig> {
        if let Some(error) = &state.embedding_config_error {
            return Err(McpError::new(ErrorCode::Model, error.clone())
                .command(DOCTOR_COMMAND)
                .into());
        }
        Ok(&state.embedding_config)
    }

    /// Require an attested chunk table matching the configured vector identity.
    fn open_db_for(&self, state: &ProjectState) -> Result<Database> {
        let config = self.semantic_embedding_config(state)?;
        let dim = self.semantic_dim(config)?;
        let db = Database::open_for_model_existing(&state.db_path, &config.model, dim)?;
        self.state.sidecar_verdicts.attach(&db, &state.db_path);
        let fingerprint = self.semantic_table_fingerprint(&db, config, dim)?;
        codesage_graph::require_current_semantic_table(&db, &fingerprint)?;
        Ok(db)
    }

    fn semantic_dim(&self, config: &EmbeddingConfig) -> Result<usize> {
        #[cfg(test)]
        if let Some((dim, _)) = self.state.semantic_identity_for_tests.get() {
            return Ok(*dim);
        }
        let embedder_arc = self.get_or_load_embedder(config)?;
        Ok(model_lock(&embedder_arc)?.dim())
    }

    fn semantic_table_fingerprint(
        &self,
        db: &Database,
        config: &EmbeddingConfig,
        dim: usize,
    ) -> Result<codesage_graph::SemanticFingerprint> {
        #[cfg(test)]
        if let Some((_, fingerprint)) = self.state.semantic_identity_for_tests.get() {
            return Ok(fingerprint.clone());
        }
        crate::commands::index::resolved_fingerprint(db, config, dim)
    }

    pub(super) fn open_structural_db_for(&self, state: &ProjectState) -> Result<Database> {
        Database::open_read_only(&state.db_path)
    }

    fn open_context_db_for(&self, state: &ProjectState) -> Result<Database> {
        let config = self.semantic_embedding_config(state)?;
        let db = Database::open_read_only_for_existing_model(&state.db_path, &config.model)?;
        self.state.sidecar_verdicts.attach(&db, &state.db_path);
        Ok(db)
    }

    // Real-binary integration tests cannot use cfg(test) fakes. Honor seeded vectors only
    // in debug builds; retain dimension/freshness checks and mark override responses.
    fn test_query_embedding_override(&self) -> Result<Option<Vec<f32>>> {
        Self::parse_test_query_embedding_override(
            std::env::var(MCP_TEST_QUERY_EMBEDDING_ENV).ok().as_deref(),
            cfg!(debug_assertions),
        )
    }

    /// Parameterize the build guard to test release-path logic in a debug test binary.
    fn parse_test_query_embedding_override(
        raw: Option<&str>,
        honored: bool,
    ) -> Result<Option<Vec<f32>>> {
        if !honored {
            return Ok(None);
        }
        let Some(raw) = raw else {
            return Ok(None);
        };

        let mut embedding = Vec::new();
        for (i, part) in raw.split(',').enumerate() {
            let value = part.trim();
            if value.is_empty() {
                bail!(
                    "{MCP_TEST_QUERY_EMBEDDING_ENV} component {} is empty",
                    i + 1
                );
            }
            let parsed: f32 = value.parse().with_context(|| {
                format!(
                    "{MCP_TEST_QUERY_EMBEDDING_ENV} component {} must be an f32",
                    i + 1
                )
            })?;
            if !parsed.is_finite() {
                bail!(
                    "{MCP_TEST_QUERY_EMBEDDING_ENV} component {} must be finite",
                    i + 1
                );
            }
            embedding.push(parsed);
        }
        if embedding.is_empty() {
            bail!("{MCP_TEST_QUERY_EMBEDDING_ENV} must contain at least one f32");
        }
        if embedding.len() > MAX_TEST_QUERY_EMBEDDING_DIM {
            bail!(
                "{MCP_TEST_QUERY_EMBEDDING_ENV} has {} components, over the {MAX_TEST_QUERY_EMBEDDING_DIM} cap",
                embedding.len()
            );
        }
        Ok(Some(embedding))
    }

    /// Render-layer probe for `_meta.test_override`; malformed overrides fail on the query path.
    pub(super) fn test_override_active() -> bool {
        Self::parse_test_query_embedding_override(
            std::env::var(MCP_TEST_QUERY_EMBEDDING_ENV).ok().as_deref(),
            cfg!(debug_assertions),
        )
        .is_ok_and(|opt| opt.is_some())
    }

    /// Open an existing debug-fixture table without downloading a model. Require the
    /// recorded dimension; compare fingerprints only when both attestation and local
    /// artifacts exist. Never create a table for an override.
    fn with_test_override_db<R>(
        &self,
        state: &ProjectState,
        config: &EmbeddingConfig,
        dim: usize,
        f: impl FnOnce(&Database) -> Result<R>,
    ) -> Result<R> {
        let db = Database::open_for_existing_model(&state.db_path, &config.model)?;
        self.state.sidecar_verdicts.attach(&db, &state.db_path);
        let _snapshot = db.read_snapshot()?;
        let recorded = db.recorded_semantic_dim()?.ok_or_else(|| {
            anyhow::anyhow!(
                "test query-embedding override is set but model {:?} has no recorded chunk table; run `codesage index`",
                config.model
            )
        })?;
        if recorded != dim {
            bail!(
                "test query-embedding override has dim {dim} but model {:?} recorded dim {recorded}",
                config.model
            );
        }
        // Unattested fixtures have nothing to compare; avoid expensive artifact resolution.
        // Attested tables resolve locally and still reject mismatches.
        if db.semantic_fingerprint()?.is_some() {
            let expected = codesage_graph::resolve_semantic_fingerprint(
                &db,
                config,
                recorded,
                codesage_graph::ArtifactLookup::CachedOnly,
            )?;
            Self::enforce_test_override_freshness(&db, expected.as_ref())?;
        } else {
            tracing::debug!(
                "test query-embedding override proceeds without a fingerprint check: chunk table records no fingerprint"
            );
        }
        f(&db)
    }

    /// Debug fixtures may lack attestation or cached artifacts; enforce dimension alone
    /// in those cases. A comparable recorded mismatch is still an error.
    fn enforce_test_override_freshness(
        db: &Database,
        expected: Option<&codesage_graph::SemanticFingerprint>,
    ) -> Result<()> {
        let Some(expected) = expected else {
            tracing::debug!(
                "test query-embedding override proceeds without a fingerprint check: model artifacts not in the local cache"
            );
            return Ok(());
        };
        match codesage_graph::semantic_table_state(db, expected)? {
            codesage_graph::SemanticTableState::Current => Ok(()),
            codesage_graph::SemanticTableState::Unrecorded => {
                tracing::debug!(
                    "test query-embedding override proceeds without a fingerprint check: chunk table records no fingerprint"
                );
                Ok(())
            }
            codesage_graph::SemanticTableState::Mismatch { stored } => {
                bail!(
                    "test query-embedding override refused: semantic index was embedded under a different setup (stored {stored}, current {}); run `codesage index --full`",
                    expected.as_str()
                )
            }
        }
    }

    pub(super) fn with_project_db<F, R>(&self, project: &str, f: F) -> Result<R>
    where
        F: FnOnce(&Database) -> Result<R>,
    {
        let state = self.resolve_project(project)?;
        let db = self.open_structural_db_for(&state)?;
        let _snapshot = db.read_snapshot()?;
        let root = state
            .db_path
            .parent()
            .and_then(Path::parent)
            .ok_or_else(|| anyhow::anyhow!("could not derive project root from db path"))?;
        self.prepare_overlay(root, &db)?;
        f(&db)
    }

    pub(super) fn with_indexed_project_db<F, R>(&self, project: &str, f: F) -> Result<R>
    where
        F: FnOnce(&Database) -> Result<R>,
    {
        let state = self.resolve_project_read_only(project)?;
        let db = self.open_structural_db_for(&state)?;
        f(&db)
    }

    /// Also expose the canonical root for tools that persist project state.
    pub(super) fn with_project_root_db<F, R>(&self, project: &str, f: F) -> Result<R>
    where
        F: FnOnce(&Path, &Database) -> Result<R>,
    {
        let state = self.resolve_project(project)?;
        let db = self.open_structural_db_for(&state)?;
        let root = state
            .db_path
            .parent()
            .and_then(|p| p.parent())
            .ok_or_else(|| anyhow::anyhow!("could not derive project root from db path"))?;
        let _snapshot = db.read_snapshot()?;
        self.prepare_overlay(root, &db)?;
        f(root, &db)
    }

    pub(super) fn with_project_context_db<F, R>(&self, project: &str, f: F) -> Result<R>
    where
        F: FnOnce(&Database) -> Result<R>,
    {
        let state = self.resolve_project(project)?;
        let db = self.open_context_db_for(&state)?;
        let _snapshot = db.read_snapshot()?;
        let root = state
            .db_path
            .parent()
            .and_then(Path::parent)
            .ok_or_else(|| anyhow::anyhow!("could not derive project root from db path"))?;
        self.prepare_overlay(root, &db)?;
        f(&db)
    }

    /// Embed with the configured resident model; empty texts probe its identity.
    /// Non-empty requests must supply the full fingerprint, since model name and
    /// dimension alone cannot detect pooling, device, or artifact changes.
    pub(super) fn embed_texts_for(&self, params: &EmbedTextsParams) -> Result<EmbedTextsResult> {
        let started = Instant::now();
        let mut stats = codesage_embed::model::EmbedStats::default();
        let mut timing = EmbedTiming::default();
        let result = self.embed_texts_inner(params, &mut stats, &mut timing);
        log_embed_execution(
            &params.project,
            &params.model,
            &params.texts,
            &stats,
            &timing,
            started,
            &result,
        );
        result
    }

    fn embed_texts_inner(
        &self,
        params: &EmbedTextsParams,
        stats: &mut codesage_embed::model::EmbedStats,
        timing: &mut EmbedTiming,
    ) -> Result<EmbedTextsResult> {
        let state = self.resolve_project(&params.project)?;
        state.model_authorization().scope(|| {
            let config = self.semantic_embedding_config(&state)?;
            if config.model != params.model {
                bail!(
                    "daemon serves model {:?} for this project, caller asked for {:?}; \
                 re-run after the config change settles or embed privately",
                    config.model,
                    params.model
                );
            }
            let batch_size = resolve_embed_texts_batch_size(config, params.batch_size)?;
            let mut request_config = config.clone();
            request_config.set_batch_size_override(batch_size);
            let (embedder_arc, artifact_digest) =
                self.get_or_load_embedder_with_digest(&request_config)?;
            let refs: Vec<&str> = params.texts.iter().map(String::as_str).collect();
            let embedder = model_lock(&embedder_arc)?;
            timing.ready = Some(Instant::now());
            let dim = embedder.dim();
            let fingerprint = session_fingerprint(&request_config, &embedder, &artifact_digest);
            let planner = embedder.planner_with_limit(batch_size);
            drop(embedder);
            check_expected_fingerprint(
                params.fingerprint.as_deref(),
                fingerprint.as_str(),
                params.texts.is_empty(),
            )?;
            let plan = planner.plan(&refs)?;
            // Every batch locks this same `Arc`. Eviction only removes a pool
            // entry, nothing writes a new `Embedder` into an existing slot, and
            // an `Embedder`'s dimension and execution provider never change, so
            // this fingerprint covers every batch.
            let embeddings =
                run_encoded_plan_fairly(&embedder_arc, &plan, stats, &mut timing.batch_lock_wait)?;
            Ok(EmbedTextsResult {
                model: request_config.model.clone(),
                dim,
                fingerprint: fingerprint.as_str().to_string(),
                embeddings,
            })
        })
    }

    pub(super) fn rerank_pairs_for(
        &self,
        params: &RerankPairsParams,
        cancelled: impl Fn() -> bool,
    ) -> Result<RerankPairsResult> {
        let documents: Vec<&str> = params.documents.iter().map(String::as_str).collect();
        crate::query_reranker::check_caps(&params.query, &documents)?;
        anyhow::ensure!(!cancelled(), "rerank_pairs request cancelled");
        let state = self.resolve_project(&params.project)?;
        state.model_authorization().scope(|| {
        let config = self.semantic_embedding_config(&state)?;
        anyhow::ensure!(
            config.reranker.as_deref() == Some(params.model.as_str())
                && config.device == params.device,
            "daemon reranker model/device differs from requested configuration; re-run after the config change settles"
        );
        codesage_embed::model::ModelAuthorization::current().pool_key(&params.model)
            .map_err(|error| model_error("reranker model unavailable", error))?;
        let scores = if documents.is_empty() {
            Vec::new()
        } else {
            let reranker = self.get_or_load_reranker(&params.model, &params.device)?;
            let deadline = std::time::Instant::now() + Duration::from_secs(120);
            let mut guard = reranker.lock_while(|| {
                anyhow::ensure!(!cancelled(), "rerank_pairs request cancelled");
                anyhow::ensure!(
                    std::time::Instant::now() < deadline,
                    "rerank_pairs timed out waiting for the pooled reranker"
                );
                Ok(())
            })?;
            guard.score_pairs(&params.query, &documents)?
        };
        crate::query_reranker::check_scores(&scores, documents.len())?;
        Ok(RerankPairsResult {
            model: params.model.clone(),
            device: params.device.clone(),
            scores,
        })
        })
    }

    pub(super) fn with_project_query<F, R>(&self, project: &str, query: &str, f: F) -> Result<R>
    where
        F: FnOnce(
            &Database,
            &[f32],
            Option<codesage_graph::RerankFn<'_>>,
            codesage_graph::RerankDefaults,
        ) -> Result<R>,
    {
        super::overlay::clear();
        let state = self.resolve_project(project)?;
        state.model_authorization().scope(|| {
            self.maybe_start_watcher(&state, true);
            let config = self.semantic_embedding_config(&state)?;
            if let Some(query_embedding) = self.test_query_embedding_override()? {
                // The override skips model loads; table compatibility remains checked and the render layer marks it.
                let dim = query_embedding.len();
                return self.with_test_override_db(&state, config, dim, |db| {
                    f(
                        db,
                        &query_embedding,
                        None,
                        codesage_graph::RerankDefaults::default(),
                    )
                });
            }
            let db = self.open_db_for(&state)?;
            let (embedder_arc, artifact_digest) = self.get_or_load_embedder_with_digest(config)?;
            let rerank_defaults = codesage_graph::RerankDefaults::for_model(
                config.reranker.as_deref(),
                &config.device,
            );
            let reranker_arc = config
                .reranker
                .as_deref()
                .map(|m| self.get_or_load_reranker(m, &config.device))
                .transpose()?;

            let rerank_fn: Option<codesage_graph::RerankFn<'_>> = reranker_arc.map(|rr| {
                // Hold the model lock only during inference, not SQL retrieval or post-processing.
                Box::new(move |q: &str, docs: &[&str]| model_lock(&rr)?.score_pairs(q, docs))
                    as Box<dyn FnMut(&str, &[&str]) -> Result<Vec<f32>>>
            });

            let mut guard = model_lock(&embedder_arc)?;
            // Config compatibility is insufficient: verify the resident execution provider
            // and load-time artifact digest rather than re-hashing live paths.
            let produces = session_fingerprint(config, &guard, &artifact_digest);
            with_query_snapshot(
                &db,
                &produces,
                move || guard.embed_one(query),
                |db, embedding| f(db, embedding, rerank_fn, rerank_defaults),
            )
        })
    }
}

fn resolve_embed_texts_batch_size(
    config: &EmbeddingConfig,
    requested: Option<usize>,
) -> Result<std::num::NonZeroUsize> {
    match requested {
        Some(n) => {
            let max = codesage_embed::config::MAX_BATCH_SIZE;
            let nz = std::num::NonZeroUsize::new(n).ok_or_else(|| {
                anyhow::anyhow!(
                    "invalid embed_texts batch_size {n}: expected a positive integer (1..={max})"
                )
            })?;
            anyhow::ensure!(
                nz.get() <= max,
                "embed_texts batch_size {} exceeds max supported batch size {max}",
                nz.get()
            );
            Ok(nz)
        }
        None => config.effective_batch_size(),
    }
}

#[derive(Default)]
struct EmbedTiming {
    /// When the pooled embedder was first locked for planning.
    ready: Option<Instant>,
    /// Time spent re-taking the pooled embedder for each internal batch.
    batch_lock_wait: Duration,
}

/// One line per `embed_texts` execution so a slow or abandoned run can be
/// attributed. `ready_ms` covers project resolution, any cold model load, and
/// the first wait for the pooled embedder; it is absent when the call failed
/// first. `lock_wait_ms` adds the waits to re-take it for each batch.
fn log_embed_execution(
    project: &str,
    model: &str,
    texts: &[String],
    stats: &codesage_embed::model::EmbedStats,
    timing: &EmbedTiming,
    started: Instant,
    result: &Result<EmbedTextsResult>,
) {
    let bytes: usize = texts.iter().map(String::len).sum();
    let ready_ms = timing
        .ready
        .map(|at| at.saturating_duration_since(started).as_millis());
    let lock_wait_ms = timing.batch_lock_wait.as_millis();
    let elapsed_ms = started.elapsed().as_millis();
    let error = match result {
        Ok(_) if texts.is_empty() => {
            tracing::debug!(project, model, elapsed_ms, "embed_texts probe answered");
            return;
        }
        Ok(_) => {
            tracing::info!(
                project,
                model,
                texts = texts.len(),
                bytes,
                batches = stats.completed_batches,
                tokens = stats.tokens,
                padded_tokens = stats.padded_tokens,
                ready_ms,
                lock_wait_ms,
                elapsed_ms,
                outcome = "success",
                "embed_texts execution finished"
            );
            return;
        }
        Err(error) => error,
    };
    let stopped = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<codesage_protocol::work::WorkStopped>());
    let (outcome, stop_reason) = match stopped {
        Some(stopped) => ("stopped", Some(format!("{:?}", stopped.reason))),
        None => ("error", None),
    };
    tracing::warn!(
        project,
        model,
        texts = texts.len(),
        bytes,
        batches = stats.completed_batches,
        planned_batches = stats.planned_batches,
        tokens = stats.tokens,
        padded_tokens = stats.padded_tokens,
        ready_ms,
        lock_wait_ms,
        elapsed_ms,
        outcome,
        stop_reason,
        error = %format!("{error:#}"),
        "embed_texts execution finished"
    );
}

/// Config failures disable semantic tools but preserve structural queries.
/// CLI indexing still rejects the malformed config.
pub(super) fn parse_embedding_config(
    content: &str,
) -> std::result::Result<LoadedEmbeddingConfig, toml::de::Error> {
    #[derive(serde::Deserialize)]
    struct IndexSection {
        watch: Option<bool>,
        #[serde(default)]
        exclude_patterns: Vec<String>,
    }
    #[derive(serde::Deserialize)]
    struct Config {
        embedding: Option<EmbeddingConfig>,
        index: Option<IndexSection>,
    }
    toml::from_str::<Config>(content).map(|parsed| LoadedEmbeddingConfig {
        config: parsed.embedding.unwrap_or_default(),
        semantic_error: None,
        watch: parsed.index.as_ref().and_then(|i| i.watch),
        exclude_patterns: parsed.index.map(|i| i.exclude_patterns).unwrap_or_default(),
    })
}

fn load_embedding_config(path: &Path) -> LoadedEmbeddingConfig {
    let content = match crate::fsguard::read_state_to_string(path) {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return LoadedEmbeddingConfig {
                config: EmbeddingConfig::default(),
                semantic_error: None,
                watch: None,
                exclude_patterns: Vec::new(),
            };
        }
        Err(e) => {
            tracing::warn!(
                path = %path.display(),
                error = %e,
                "could not read project config; falling back to embedding defaults",
            );
            return LoadedEmbeddingConfig {
                config: EmbeddingConfig::default(),
                semantic_error: Some(format!(
                    "could not read project config `{}`: {e}",
                    path.display()
                )),
                watch: None,
                exclude_patterns: Vec::new(),
            };
        }
    };
    match parse_embedding_config(&content) {
        Ok(loaded) => loaded,
        Err(e) => {
            tracing::warn!(
                path = %path.display(),
                error = %e,
                "could not parse project config; falling back to embedding defaults",
            );
            LoadedEmbeddingConfig {
                config: EmbeddingConfig::default(),
                semantic_error: Some(format!(
                    "could not parse project config `{}`: {e}",
                    path.display()
                )),
                watch: None,
                exclude_patterns: Vec::new(),
            }
        }
    }
}

/// Record drift on registration; the caller logs failures without failing tool calls.
fn write_drift_log_for_project(project_root: &Path, db_path: &Path) -> Result<()> {
    let db = Database::open_existing(db_path)?;
    let report = codesage_graph::drift::check_drift(project_root, &db);
    codesage_graph::drift::append_drift_log(project_root, ".codesage", &report)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn describe_does_not_start_an_explicitly_enabled_watcher() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join(".codesage")).unwrap();
        std::fs::write(
            root.path().join(".codesage/config.toml"),
            "[project]\nname='describe_fixture'\n[index]\nwatch=true\n",
        )
        .unwrap();
        std::fs::write(root.path().join("source.rs"), "pub fn subject() {}\n").unwrap();
        let db = Database::open(&root.path().join(".codesage/index.db")).unwrap();
        codesage_graph::full_index(root.path(), &db, &[], false).unwrap();
        drop(db);
        let server = CodeSageServer::new();
        let result = server
            .describe_tool(super::super::Parameters(super::super::DescribeParams {
                project: root.path().to_string_lossy().into_owned(),
                target: "file:source.rs".into(),
                detail: Default::default(),
                sections: Some(vec!["identity".into()]),
            }))
            .await;
        assert_ne!(result.is_error, Some(true), "{result:?}");
        assert_eq!(
            result.structured_content.unwrap()["card"]["sections"]["identity"]["data"]["language"],
            "rust"
        );
        assert!(server.state.watchers.lock().is_empty());
    }

    use super::*;

    #[test]
    fn requested_project_authorization_guards_cold_and_warm_pool() {
        use codesage_embed::model::ModelAuthorization;
        const CHILD: &str = "CODESAGE_POOL_AUTH_CHILD";
        const MODEL: &str = "authorization-test/unvalidated";
        if std::env::var_os(CHILD).is_some() {
            let listed = PathBuf::from(std::env::var_os("AUTH_LISTED").unwrap());
            let unlisted = PathBuf::from(std::env::var_os("AUTH_UNLISTED").unwrap());
            let allowlist = PathBuf::from(std::env::var_os("AUTH_ALLOWLIST").unwrap());
            let map: ModelMap<u32> = Mutex::new(HashMap::new());
            let lookup = |root: &Path, model: &str, value| {
                ModelAuthorization::for_project(root).scope(|| {
                    get_or_load_authorized_slot(
                        &map,
                        model,
                        || Ok("same-artifacts".into()),
                        || Ok(value),
                    )
                })
            };
            assert!(
                lookup(&unlisted, MODEL, 99).is_err(),
                "cold unlisted project"
            );
            let first = lookup(&listed, MODEL, 7).unwrap();
            let warm = lookup(&listed, MODEL, 99).unwrap();
            assert!(Arc::ptr_eq(&first, &warm), "same-policy pool reuse");
            assert!(
                lookup(&unlisted, MODEL, 99).is_err(),
                "warm unlisted project"
            );
            let pinned = "sentence-transformers/all-MiniLM-L6-v2";
            let unpinned = lookup(&listed, pinned, 11).unwrap();
            let unlisted_pinned = lookup(&unlisted, pinned, 33).unwrap();
            assert!(
                !Arc::ptr_eq(&unpinned, &unlisted_pinned),
                "unpinned bypass must not share a pinned session"
            );
            std::fs::write(&allowlist, "").unwrap();
            assert!(lookup(&listed, MODEL, 99).is_err(), "revoked warm project");
            let verified = lookup(&listed, pinned, 22).unwrap();
            assert!(
                !Arc::ptr_eq(&unpinned, &verified),
                "pin policy changed despite identical artifact identity"
            );
            assert!(
                Arc::ptr_eq(&verified, &unlisted_pinned),
                "pinned allowlisted models share one resident session across distinct projects"
            );
            assert_eq!(*verified.lock(), 33);
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let listed = temp.path().join("listed");
        let unlisted = temp.path().join("unlisted");
        let config = temp.path().join("config");
        for root in [&listed, &unlisted] {
            std::fs::create_dir_all(root.join(".codesage")).unwrap();
        }
        std::fs::create_dir_all(config.join("codesage")).unwrap();
        let allowlist = config.join("codesage/allowed-models");
        for cwd in [&listed, &unlisted] {
            std::fs::write(
                &allowlist,
                format!("{}\n", listed.canonicalize().unwrap().display()),
            )
            .unwrap();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "mcp::state::tests::requested_project_authorization_guards_cold_and_warm_pool",
                    "--nocapture",
                ])
                .current_dir(cwd)
                .env(CHILD, "1")
                .env("CODESAGE_ALLOW_ANY_MODEL", "1")
                .env("XDG_CONFIG_HOME", &config)
                .env("AUTH_LISTED", &listed)
                .env("AUTH_UNLISTED", &unlisted)
                .env("AUTH_ALLOWLIST", &allowlist)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    fn loaded_slot<T>(value: T) -> ModelSlot<T> {
        Arc::new(FairMutex::new(Some(LoadedModel {
            model: Arc::new(FairMutex::new(value)),
            artifact_digest: None,
            reuse_baseline: None,
        })))
    }

    fn loaded_entry(value: i32, age: Duration) -> ModelEntry<i32> {
        ModelEntry {
            slot: loaded_slot(value),
            last_used: Instant::now().checked_sub(age).expect("test clock"),
        }
    }

    #[test]
    fn evict_idle_drops_only_idle_and_unreferenced_models() {
        let timeout = Duration::from_secs(900);
        let map: ModelMap<i32> = Mutex::new(HashMap::new());

        map.lock()
            .insert("fresh".into(), loaded_entry(1, Duration::from_secs(0)));
        map.lock()
            .insert("idle".into(), loaded_entry(2, Duration::from_secs(1200)));
        let idle_busy = loaded_entry(3, Duration::from_secs(1200));
        let in_flight = idle_busy
            .slot
            .lock()
            .as_ref()
            .expect("loaded")
            .model
            .clone();
        map.lock().insert("idle_busy".into(), idle_busy);

        let evicted = evict_idle_from_map(&map, timeout);

        assert_eq!(evicted, 1, "only the idle, unreferenced model is evicted");
        let guard = map.lock();
        assert!(guard.contains_key("fresh"), "recently used model retained");
        assert!(!guard.contains_key("idle"), "idle model removed from pool");
        assert!(
            guard.contains_key("idle_busy"),
            "in-flight model retained despite being idle"
        );
        drop(in_flight);
    }

    #[test]
    fn evict_idle_is_noop_when_nothing_is_stale() {
        let map: ModelMap<i32> = Mutex::new(HashMap::new());
        map.lock()
            .insert("a".into(), loaded_entry(1, Duration::from_secs(10)));
        assert_eq!(evict_idle_from_map(&map, Duration::from_secs(900)), 0);
        assert_eq!(map.lock().len(), 1);
    }

    #[test]
    fn warm_pooled_session_refuses_reuse_when_runtime_is_poisoned() {
        let map: ModelMap<i32> = Mutex::new(HashMap::new());
        let cfg = EmbeddingConfig::default();
        let model = cfg.reranker.as_deref().unwrap_or(cfg.model.as_str());
        let mut loads = 0usize;
        let (first, _) = get_or_load_authorized_slot_with_baseline_checked(
            &map,
            model,
            || Ok(()),
            || Ok(("rr-key".to_string(), ())),
            |()| {
                loads += 1;
                Ok((42, None, None))
            },
        )
        .unwrap();
        assert_eq!(*first.lock(), 42);
        assert_eq!(loads, 1);

        // Healthy runtime reuses the warm pooled session without reloading.
        let (reused, _) = get_or_load_authorized_slot_with_baseline_checked(
            &map,
            model,
            || Ok(()),
            || Ok(("rr-key".to_string(), ())),
            |()| {
                loads += 1;
                Ok((99, None, None))
            },
        )
        .unwrap();
        assert!(Arc::ptr_eq(&first, &reused));
        assert_eq!(loads, 1);

        // Once the resident ONNX Runtime tracker is poisoned, even a warm
        // cached slot must be refused until daemon restart.
        let err = get_or_load_authorized_slot_with_baseline_checked(
            &map,
            model,
            || anyhow::bail!("ONNX Runtime shared library failed resident verification; restart"),
            || Ok(("rr-key".to_string(), ())),
            |()| {
                loads += 1;
                Ok((100, None, None))
            },
        )
        .err()
        .expect("poisoned runtime must refuse warm pooled reranker/embedder reuse");
        assert!(err.to_string().contains("restart"), "{err:#}");
        assert_eq!(loads, 1);
    }

    #[test]
    fn shrink_idle_skips_fresh_in_flight_and_locked_entries() {
        let timeout = Duration::from_secs(30);
        let map: ModelMap<(bool, usize)> = Mutex::new(HashMap::new());

        let make = |dirty: bool, age: Duration| ModelEntry {
            slot: loaded_slot((dirty, 0usize)),
            last_used: Instant::now().checked_sub(age).expect("test clock"),
        };

        map.lock()
            .insert("fresh".into(), make(true, Duration::from_secs(5)));
        map.lock()
            .insert("idle_clean".into(), make(false, Duration::from_secs(60)));
        map.lock()
            .insert("idle_dirty".into(), make(true, Duration::from_secs(60)));
        // Active watcher / caller clone (strong_count == 2): must not shrink mid-pass!
        let active = make(true, Duration::from_secs(60));
        let active_clone = active.slot.lock().as_ref().unwrap().model.clone();
        map.lock().insert("active_watcher".into(), active);
        // Locked model mutex: must be skipped without blocking.
        let locked_entry = make(true, Duration::from_secs(60));
        let locked_slot = locked_entry.slot.clone();
        map.lock().insert("locked_slot".into(), locked_entry);
        let _held_slot = locked_slot.lock();

        let shrunk = shrink_idle_from_map(&map, timeout, |(dirty, count)| {
            if !*dirty {
                return Ok(false);
            }
            *dirty = false;
            *count += 1;
            Ok(true)
        });

        assert_eq!(shrunk, 1, "only idle_dirty with strong_count == 1 shrinks");
        assert_eq!(
            *map.lock()["idle_dirty"]
                .slot
                .lock()
                .as_ref()
                .unwrap()
                .model
                .lock(),
            (false, 1)
        );
        assert_eq!(
            *active_clone.lock(),
            (true, 0),
            "active watcher holder must not have its arena shrunk mid-pass"
        );
        assert_eq!(
            *map.lock()["fresh"]
                .slot
                .lock()
                .as_ref()
                .unwrap()
                .model
                .lock(),
            (true, 0)
        );
        drop(_held_slot);
        drop(active_clone);
    }

    #[test]
    fn shrink_idle_skips_busy_model_mutex_without_blocking() {
        use std::sync::mpsc;

        let timeout = Duration::from_secs(30);
        let map: Arc<ModelMap<(bool, usize)>> = Arc::new(Mutex::new(HashMap::new()));
        let slot: ModelSlot<(bool, usize)> = loaded_slot((true, 0usize));
        map.lock().insert(
            "busy_model".into(),
            ModelEntry {
                slot: Arc::clone(&slot),
                last_used: Instant::now()
                    .checked_sub(Duration::from_secs(60))
                    .expect("test clock"),
            },
        );

        let (locked_tx, locked_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let locker_slot = Arc::clone(&slot);
        let mut locker_handle: Option<std::thread::JoinHandle<()>> = None;

        let map_for_shrink = Arc::clone(&map);
        let shrink_thread = std::thread::spawn(move || {
            let shrunk = shrink_idle_from_map_with_hook(
                &map_for_shrink,
                timeout,
                |_| None,
                |(dirty, count)| {
                    *dirty = false;
                    *count += 1;
                    Ok(true)
                },
                || {
                    // After scan has cloned `arc` (strong_count == 2) and dropped
                    // the map lock, lock the model mutex without cloning `arc` so
                    // strong_count stays 2 and only `arc.try_lock()` guards it.
                    let slot = Arc::clone(&locker_slot);
                    let tx = locked_tx.clone();
                    locker_handle = Some(std::thread::spawn(move || {
                        let slot_guard = slot.lock();
                        let _model_guard = slot_guard.as_ref().unwrap().model.lock();
                        tx.send(()).unwrap();
                        let _ = release_rx.recv();
                    }));
                    locked_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                },
            );
            let _ = done_tx.send(shrunk);
            locker_handle
        });

        let shrunk = done_rx
            .recv_timeout(Duration::from_millis(500))
            .expect("shrink_idle must skip a locked model mutex via try_lock without blocking");
        let _ = release_tx.send(());
        if let Some(handle) = shrink_thread.join().unwrap() {
            handle.join().unwrap();
        }

        assert_eq!(shrunk, 0, "busy model mutex must be skipped");
        assert_eq!(
            *slot.lock().as_ref().unwrap().model.lock(),
            (true, 0),
            "shrink closure must not run on a busy model"
        );
    }

    #[test]
    fn shrink_idle_rechecks_in_use_strong_count_after_dropping_map_lock() {
        let timeout = Duration::from_secs(30);
        let map: ModelMap<(bool, usize)> = Mutex::new(HashMap::new());
        let slot: ModelSlot<(bool, usize)> = loaded_slot((true, 0usize));
        map.lock().insert(
            "claimed_after_scan".into(),
            ModelEntry {
                slot: Arc::clone(&slot),
                last_used: Instant::now()
                    .checked_sub(Duration::from_secs(60))
                    .expect("test clock"),
            },
        );

        let mut late_claim: Option<Arc<FairMutex<(bool, usize)>>> = None;
        let shrunk = shrink_idle_from_map_with_hook(
            &map,
            timeout,
            |_| None,
            |(dirty, count)| {
                *dirty = false;
                *count += 1;
                Ok(true)
            },
            || {
                // Simulate a watcher/caller cloning the Arc after the scan
                // dropped the map lock, leaving the model mutex unlocked so
                // `arc.try_lock()` succeeds and only the strong_count > 2
                // recheck prevents shrinking mid-pass.
                late_claim = Some(slot.lock().as_ref().unwrap().model.clone());
            },
        );

        assert_eq!(
            shrunk, 0,
            "entry claimed after map lock drop must not shrink"
        );
        assert_eq!(
            *late_claim.as_ref().unwrap().lock(),
            (true, 0),
            "shrink closure must not run when Arc::strong_count > 2"
        );
        drop(late_claim);
    }

    #[test]
    fn shrink_idle_measures_from_inference_completion_not_lookup() {
        let timeout = Duration::from_secs(30);
        struct TimedModel {
            dirty: bool,
            shrinks: usize,
            last_inference: Option<Instant>,
        }
        let map: ModelMap<TimedModel> = Mutex::new(HashMap::new());
        let now = Instant::now();

        // Lookup was 60s ago (start of a long bulk pass), but inference finished 5s ago:
        // must NOT shrink yet.
        map.lock().insert(
            "long_pass_just_finished".into(),
            ModelEntry {
                slot: loaded_slot(TimedModel {
                    dirty: true,
                    shrinks: 0,
                    last_inference: Some(now.checked_sub(Duration::from_secs(5)).unwrap()),
                }),
                last_used: now.checked_sub(Duration::from_secs(60)).unwrap(),
            },
        );

        // Lookup was 5s ago (e.g., an empty probe), but last inference finished 60s ago:
        // MUST shrink.
        map.lock().insert(
            "probed_recently_idle_since_inference".into(),
            ModelEntry {
                slot: loaded_slot(TimedModel {
                    dirty: true,
                    shrinks: 0,
                    last_inference: Some(now.checked_sub(Duration::from_secs(60)).unwrap()),
                }),
                last_used: now.checked_sub(Duration::from_secs(5)).unwrap(),
            },
        );

        let shrunk = shrink_idle_from_map_with(
            &map,
            timeout,
            |m| m.last_inference,
            |m| {
                if !m.dirty {
                    return Ok(false);
                }
                m.dirty = false;
                m.shrinks += 1;
                Ok(true)
            },
        );

        assert_eq!(shrunk, 1);
        {
            let guard = map.lock();
            let just_finished_slot = guard["long_pass_just_finished"].slot.lock();
            let just_finished = just_finished_slot.as_ref().unwrap().model.lock();
            assert!(
                just_finished.dirty && just_finished.shrinks == 0,
                "model whose inference finished 5s ago must not shrink on a 30s idle window"
            );
            drop(just_finished);
            drop(just_finished_slot);
            let probed_slot = guard["probed_recently_idle_since_inference"].slot.lock();
            let probed = probed_slot.as_ref().unwrap().model.lock();
            assert!(
                !probed.dirty && probed.shrinks == 1,
                "model idle for 60s since inference must shrink even after a recent lookup"
            );
        }

        // Eviction also respects recent inference completion after a long pass.
        let evict_map: ModelMap<TimedModel> = Mutex::new(HashMap::new());
        evict_map.lock().insert(
            "long_watcher_pass".into(),
            ModelEntry {
                slot: loaded_slot(TimedModel {
                    dirty: false,
                    shrinks: 0,
                    last_inference: Some(now.checked_sub(Duration::from_secs(5)).unwrap()),
                }),
                last_used: now.checked_sub(Duration::from_secs(1000)).unwrap(),
            },
        );
        assert_eq!(
            evict_idle_from_map_with(&evict_map, Duration::from_secs(900), |m| m.last_inference),
            0,
            "model whose inference finished 5s ago must not be evicted"
        );
        assert!(evict_map.lock().contains_key("long_watcher_pass"));
    }

    #[test]
    fn shrink_idle_stops_retrying_after_failure_limit_with_one_error() {
        const LIMIT: u32 = 3;
        struct FailingModel {
            dirty: bool,
            failures: u32,
            attempts: u32,
        }
        impl FailingModel {
            fn disabled(&self) -> bool {
                self.failures >= LIMIT
            }
            fn needs_shrink(&self) -> bool {
                self.dirty && !self.disabled()
            }
            fn shrink(&mut self) -> Result<()> {
                self.attempts += 1;
                self.failures += 1;
                if self.disabled() {
                    self.dirty = false;
                }
                bail!("simulated ORT shrink failure")
            }
        }

        let mut model = FailingModel {
            dirty: true,
            failures: 0,
            attempts: 0,
        };
        let mut hard_errors = 0u32;
        for _ in 0..6 {
            let step = run_arena_shrink_step(
                &mut model,
                FailingModel::needs_shrink,
                FailingModel::shrink,
                FailingModel::disabled,
            );
            match step {
                Ok(false) => {}
                Ok(true) => panic!("failing shrink must not report success"),
                Err(_) => hard_errors += 1,
            }
        }
        assert_eq!(
            model.attempts, LIMIT,
            "shrink must stop retrying after {LIMIT} failures"
        );
        assert_eq!(
            hard_errors, 1,
            "only the final give-up failure should surface to emit one warning"
        );
        assert!(!model.needs_shrink());
    }

    #[test]
    fn session_fingerprint_on_cpu_fallback_digests_portable_graph() {
        const CHILD: &str = "CODESAGE_SESSION_FP_FALLBACK_CHILD";
        if std::env::var_os(CHILD).is_some() {
            use codesage_embed::model::{ModelArtifacts, ort_runtime_dylib, test_support};

            let hf_home = PathBuf::from(std::env::var_os("HF_HOME").unwrap());
            let ort_runtime = ort_runtime_dylib().unwrap();
            let fixtures = [
                (
                    "sentence-transformers/all-MiniLM-L6-v2",
                    "models--IA0x00--all-MiniLM-L6-v2-codesage",
                    test_support::MINILM_DERIVED_REVISION,
                ),
                (
                    "jinaai/jina-embeddings-v2-base-code",
                    "models--IA0x00--jina-embeddings-v2-base-code-codesage",
                    test_support::JINA_CODE_DERIVED_REVISION,
                ),
            ];

            for (model, repo_dir, rev) in fixtures {
                let snap = hf_home
                    .join("hub")
                    .join(repo_dir)
                    .join("snapshots")
                    .join(rev);
                std::fs::create_dir_all(snap.join("onnx")).unwrap();
                let refs = hf_home.join("hub").join(repo_dir).join("refs");
                std::fs::create_dir_all(&refs).unwrap();
                std::fs::write(refs.join(rev), rev).unwrap();
                let tokenizer = snap.join("tokenizer.json");
                let portable_onnx = snap.join("onnx/model.onnx");
                let cuda_onnx = snap.join("onnx/model_cuda_fp16.onnx");
                std::fs::write(&tokenizer, test_support::TEST_WORD_TOKENIZER_JSON).unwrap();
                std::fs::write(
                    &portable_onnx,
                    test_support::tiny_onnx_bytes(4, false, None),
                )
                .unwrap();
                std::fs::write(&cuda_onnx, test_support::tiny_onnx_bytes(2, false, None)).unwrap();

                let embedder = test_support::tiny_embedder(
                    ModelArtifacts {
                        tokenizer,
                        onnx: portable_onnx,
                        onnx_data: None,
                        ort_runtime: ort_runtime.clone(),
                    },
                    "cpu",
                    "gpu:0;cpu:0",
                    8,
                );
                let gpu_config = EmbeddingConfig {
                    model: model.to_string(),
                    device: "gpu".to_string(),
                    ..EmbeddingConfig::default()
                };
                let cpu_config = EmbeddingConfig {
                    device: "cpu".to_string(),
                    ..gpu_config.clone()
                };

                let loaded_digest =
                    codesage_embed::fingerprint::model_artifact_digest(embedder.artifacts())
                        .unwrap();
                let actual = session_fingerprint(&gpu_config, &embedder, &loaded_digest);
                let native_cpu =
                    codesage_graph::SemanticFingerprint::compute(&cpu_config, embedder.dim())
                        .unwrap();
                let cuda_graph_rebound =
                    codesage_graph::SemanticFingerprint::compute(&gpu_config, embedder.dim())
                        .unwrap()
                        .with_execution_provider("cpu");

                assert_eq!(
                    actual, native_cpu,
                    "{model}: MCP session_fingerprint under CPU fallback must digest onnx/model.onnx"
                );
                assert_eq!(actual.artifact_digest(), native_cpu.artifact_digest());
                assert_ne!(
                    actual, cuda_graph_rebound,
                    "{model}: MCP session_fingerprint must not digest onnx/model_cuda_fp16.onnx"
                );
            }
            return;
        }

        let hf_home = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mcp::state::tests::session_fingerprint_on_cpu_fallback_digests_portable_graph",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("HF_HOME", hf_home.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn shrink_idle_arenas_measures_idle_from_inference_completion() {
        use codesage_embed::model::{EmbedStats, ModelArtifacts, test_support};

        let dir = tempfile::tempdir().unwrap();
        let tokenizer_path = dir.path().join("tokenizer.json");
        let onnx_path = dir.path().join("model.onnx");
        std::fs::write(&tokenizer_path, test_support::TEST_WORD_TOKENIZER_JSON).unwrap();
        std::fs::write(&onnx_path, test_support::tiny_onnx_bytes(4, false, None)).unwrap();
        let artifacts = ModelArtifacts {
            tokenizer: tokenizer_path,
            onnx: onnx_path,
            onnx_data: None,
            ort_runtime: None,
        };

        let tok = test_support::test_word_tokenizer();
        let big = tok.encode(vec!["a"; 1024].join(" "), false).unwrap();

        let mut just_inferred = test_support::tiny_embedder(artifacts.clone(), "cuda", "cpu:0", 8);
        just_inferred
            .embed_encoded_batch(&[&big], &mut EmbedStats::default())
            .unwrap();
        assert!(just_inferred.needs_arena_shrink());

        let mut idle_since_inference = test_support::tiny_embedder(artifacts, "cuda", "cpu:0", 8);
        idle_since_inference
            .embed_encoded_batch(&[&big], &mut EmbedStats::default())
            .unwrap();
        assert!(idle_since_inference.needs_arena_shrink());

        let now = Instant::now();
        test_support::set_last_inference_completed(
            &mut idle_since_inference,
            Some(now.checked_sub(Duration::from_secs(60)).unwrap()),
        );

        let state = CodeSageServerState::new();
        {
            let mut embedders = state.embedders.lock();
            // Old lookup (60s ago) + fresh inference completion (~0s ago): must NOT shrink.
            embedders.insert(
                "just_inferred".into(),
                ModelEntry {
                    slot: loaded_slot(just_inferred),
                    last_used: now.checked_sub(Duration::from_secs(60)).unwrap(),
                },
            );
            // Recent lookup (5s ago) + old inference completion (60s ago): MUST shrink.
            embedders.insert(
                "idle_since_inference".into(),
                ModelEntry {
                    slot: loaded_slot(idle_since_inference),
                    last_used: now.checked_sub(Duration::from_secs(5)).unwrap(),
                },
            );
        }

        let shrunk = state.shrink_idle_arenas(Duration::from_secs(30));
        assert_eq!(shrunk, 1);

        let embedders = state.embedders.lock();
        let still_dirty = embedders["just_inferred"].slot.lock();
        assert!(
            still_dirty
                .as_ref()
                .unwrap()
                .model
                .lock()
                .needs_arena_shrink(),
            "shrink_idle_arenas must not shrink a model whose inference just finished"
        );
        let cleared = embedders["idle_since_inference"].slot.lock();
        assert!(
            !cleared.as_ref().unwrap().model.lock().needs_arena_shrink(),
            "shrink_idle_arenas must shrink a model idle for 60s since inference completion"
        );
    }

    fn write_config(content: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, content).unwrap();
        (dir, path)
    }

    #[test]
    fn malformed_config_keeps_structural_defaults_and_reports_semantic_error() {
        let (_dir, path) = write_config("embedding = { this is not valid toml ===");
        let loaded = load_embedding_config(&path);
        assert_eq!(loaded.config.model, EmbeddingConfig::default().model);
        assert!(
            loaded
                .semantic_error
                .as_deref()
                .is_some_and(|e| e.contains("could not parse project config")),
            "semantic paths should fail loudly on malformed config: {loaded:?}"
        );
    }

    #[test]
    fn missing_config_returns_defaults() {
        let path = std::env::temp_dir().join(format!(
            "codesage-mcp-test-missing-{}.toml",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let loaded = load_embedding_config(&path);
        assert_eq!(loaded.config.model, EmbeddingConfig::default().model);
        assert!(loaded.semantic_error.is_none());
    }

    #[test]
    fn well_formed_config_parses() {
        let (_dir, path) = write_config(
            "[embedding]\nmodel = \"sentence-transformers/all-MiniLM-L6-v2\"\ndevice = \"cpu\"\n",
        );
        let loaded = load_embedding_config(&path);
        assert_eq!(
            loaded.config.model,
            "sentence-transformers/all-MiniLM-L6-v2"
        );
        assert_eq!(loaded.config.device, "cpu");
        assert!(loaded.semantic_error.is_none());
    }

    #[test]
    fn config_without_embedding_section_returns_defaults() {
        let (_dir, path) = write_config("[project]\nname = \"foo\"\n");
        let loaded = load_embedding_config(&path);
        assert_eq!(loaded.config.model, EmbeddingConfig::default().model);
        assert!(loaded.semantic_error.is_none());
    }

    #[test]
    fn server_instances_can_share_cache_state() {
        let state = Arc::new(CodeSageServerState::new());
        let first = CodeSageServer::with_state(state.clone());
        let second = CodeSageServer::with_state(state.clone());

        assert!(Arc::ptr_eq(&first.state, &second.state));
    }

    #[test]
    fn alive_guard_flips_flag_on_drop() {
        let alive = Arc::new(AtomicBool::new(true));
        {
            let _guard = AliveGuard(alive.clone());
            assert!(alive.load(Ordering::SeqCst), "guard alone must not flip");
        }
        assert!(
            !alive.load(Ordering::SeqCst),
            "drop must flip alive to false"
        );
    }

    #[test]
    fn alive_guard_flips_flag_when_thread_panics() {
        let alive = Arc::new(AtomicBool::new(true));
        let alive_thread = alive.clone();
        let joined = std::thread::spawn(move || {
            let _guard = AliveGuard(alive_thread);
            panic!("simulated watcher panic");
        })
        .join();
        assert!(joined.is_err(), "thread must have panicked");
        assert!(
            !alive.load(Ordering::SeqCst),
            "alive must flip to false even when the thread panics"
        );
    }

    #[test]
    fn embedder_pool_key_separates_pooling_strategies_and_model_bytes() {
        use std::num::NonZeroUsize;

        let mut config = EmbeddingConfig::default();
        let mean = embedder_pool_key(&config, "digest-a").unwrap();
        config.pooling = Some(codesage_embed::config::PoolingStrategy::Cls);
        let cls = embedder_pool_key(&config, "digest-a").unwrap();
        assert_ne!(
            mean, cls,
            "a pooling switch under one model name must not share a session"
        );
        config.pooling = Some(codesage_embed::config::PoolingStrategy::Mean);
        assert_eq!(embedder_pool_key(&config, "digest-a").unwrap(), mean);
        assert_ne!(
            embedder_pool_key(&config, "digest-b").unwrap(),
            mean,
            "a same-name model whose files changed must not share a session"
        );

        let gpu = EmbeddingConfig {
            device: "gpu".into(),
            batch_size: NonZeroUsize::new(32),
            ..EmbeddingConfig::default()
        };
        let cuda = EmbeddingConfig {
            device: "CUDA".into(),
            batch_size: NonZeroUsize::new(64),
            ..EmbeddingConfig::default()
        };
        assert_eq!(
            embedder_pool_key(&gpu, "digest-a").unwrap(),
            embedder_pool_key(&cuda, "digest-a").unwrap(),
            "equivalent device spellings and different batch sizes must share one session"
        );
        assert_ne!(
            watcher_key(&gpu, "digest-a"),
            watcher_key(&cuda, "digest-a"),
            "changing batch_size must retire the running watcher even though the pool session is shared"
        );
        assert_eq!(
            reranker_pool_key("cross-encoder/ms-marco-MiniLM-L6-v2", "gpu").unwrap(),
            reranker_pool_key("cross-encoder/ms-marco-MiniLM-L6-v2", "CUDA").unwrap(),
            "equivalent reranker device spellings must share one session"
        );
        let bad_reranker =
            reranker_pool_key("cross-encoder/ms-marco-MiniLM-L6-v2", "tpu").unwrap_err();
        assert_eq!(
            bad_reranker.to_string(),
            "unknown device \"tpu\" in .codesage/config.toml: expected one of \"cpu\", \"gpu\", \"cuda\", \"coreml\""
        );
    }

    #[test]
    fn resolved_pool_key_rejects_batch_before_model_resolution() {
        use std::num::NonZeroUsize;

        let mut config = EmbeddingConfig {
            model: "not-a-real-model".into(),
            ..EmbeddingConfig::default()
        };
        config.batch_size_override = NonZeroUsize::new(257);
        let error = resolved_embedder_pool_key(&config).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("exceeds max supported batch size")
        );

        let bad_device = EmbeddingConfig {
            model: "not-a-real-model".into(),
            device: "tpu".into(),
            ..EmbeddingConfig::default()
        };
        let error = resolved_embedder_pool_key(&bad_device).unwrap_err();
        assert_eq!(
            error.to_string(),
            "unknown device \"tpu\" in .codesage/config.toml: expected one of \"cpu\", \"gpu\", \"cuda\", \"coreml\"",
            "invalid device must fail with the exact validate_device message before artifact resolution"
        );
    }

    #[cfg(unix)]
    #[test]
    fn resolved_embedder_identity_skips_unreadable_pinned_cache_so_loader_can_repair() {
        const CHILD: &str = "CODESAGE_TEST_PINNED_POOL_IDENTITY_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let scratch = tempfile::tempdir().unwrap();
            let hf_home = scratch.path().join("hf");
            let fake_ort = scratch.path().join("libonnxruntime.so");
            std::fs::write(&fake_ort, b"fake-ort-dylib").unwrap();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "mcp::state::tests::resolved_embedder_identity_skips_unreadable_pinned_cache_so_loader_can_repair",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("HF_HOME", &hf_home)
                .env("ORT_DYLIB_PATH", &fake_ort)
                .env_remove("CODESAGE_ALLOW_ANY_MODEL")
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

        use std::os::unix::fs::PermissionsExt;

        let hf_home = PathBuf::from(std::env::var_os("HF_HOME").unwrap());
        let snap = hf_home.join(
            "hub/models--IA0x00--all-MiniLM-L6-v2-codesage/snapshots/292b973de823b96bb970cd40b233c8075427110d",
        );
        std::fs::create_dir_all(snap.join("onnx")).unwrap();
        let bad_onnx = snap.join("onnx/model.onnx");
        std::fs::write(snap.join("tokenizer.json"), b"bad-tok").unwrap();
        std::fs::write(&bad_onnx, b"unreadable-onnx").unwrap();
        std::fs::set_permissions(&bad_onnx, std::fs::Permissions::from_mode(0o000)).unwrap();

        let cfg = EmbeddingConfig {
            model: "sentence-transformers/all-MiniLM-L6-v2".into(),
            device: "cpu".into(),
            ..EmbeddingConfig::default()
        };
        let (key, digest) = resolved_embedder_identity(&cfg)
            .expect("pinned pool identity must not fail on unreadable cached weights");
        let expected = codesage_embed::model::pinned_model_artifact_digest(&cfg.model, &cfg.device)
            .unwrap()
            .expect("pinned allowlisted model must yield canonical pinned digest");
        assert_eq!(digest, expected);
        assert!(
            key.contains(&expected),
            "pool key should embed pinned digest: {key}"
        );

        let snap_artifacts = || {
            codesage_embed::model::cached_model_artifacts(&cfg.model, &cfg.device)
                .expect("cached pinned artifacts must resolve")
        };

        // Exercise warm slot reuse + post-load invalidation when cached weights are
        // replaced, made unreadable, or joined by an adjacent `onnx/model.onnx_data`
        // (and when damage occurs mid-load after the verified-read baseline is captured).
        let map: ModelMap<usize> = Mutex::new(HashMap::new());
        let mut loads = 0usize;
        let (m1, d1) = get_or_load_authorized_slot_with_baseline(
            &map,
            &cfg.model,
            || resolved_embedder_identity(&cfg),
            |expected_digest| {
                loads += 1;
                std::fs::set_permissions(&bad_onnx, std::fs::Permissions::from_mode(0o644))
                    .unwrap();
                std::fs::write(&bad_onnx, b"repaired-pinned-onnx").unwrap();
                let baseline =
                    codesage_embed::model::SessionReuseBaseline::from_artifacts(snap_artifacts());
                Ok((loads, Some(expected_digest), Some(baseline)))
            },
        )
        .unwrap();
        assert_eq!(loads, 1);
        assert_eq!(d1.as_deref(), Some(expected.as_str()));

        // Untouched repaired cache hits the warm slot without reloading.
        let (m2, _) = get_or_load_authorized_slot_with_baseline(
            &map,
            &cfg.model,
            || resolved_embedder_identity(&cfg),
            |_| panic!("untouched repaired cache must hit the warm slot"),
        )
        .unwrap();
        assert!(Arc::ptr_eq(&m1, &m2));
        assert_eq!(loads, 1);

        // Adding adjacent `onnx/model.onnx_data` invalidates the warm slot.
        let stray_sidecar = snap.join("onnx/model.onnx_data");
        std::fs::write(&stray_sidecar, b"stray-sidecar").unwrap();
        let (m_sidecar, _) = get_or_load_authorized_slot_with_baseline(
            &map,
            &cfg.model,
            || resolved_embedder_identity(&cfg),
            |expected_digest| {
                loads += 1;
                std::fs::remove_file(&stray_sidecar).unwrap();
                let baseline =
                    codesage_embed::model::SessionReuseBaseline::from_artifacts(snap_artifacts());
                Ok((loads, Some(expected_digest), Some(baseline)))
            },
        )
        .unwrap();
        assert_eq!(loads, 2);
        assert!(!Arc::ptr_eq(&m1, &m_sidecar));

        // Mid-load damage after baseline capture but before loader return must NOT
        // become the warm baseline: the next call must invalidate and reload.
        let (m_mid, _) = get_or_load_authorized_slot_with_baseline(
            &map,
            &cfg.model,
            || resolved_embedder_identity(&cfg),
            |_| panic!("untouched post-sidecar cache must warm-hit"),
        )
        .unwrap();
        assert!(Arc::ptr_eq(&m_sidecar, &m_mid));
        std::fs::write(&bad_onnx, b"damaged-post-load-weights-longer").unwrap();
        let (m3, _) = get_or_load_authorized_slot_with_baseline(
            &map,
            &cfg.model,
            || resolved_embedder_identity(&cfg),
            |expected_digest| {
                loads += 1;
                std::fs::write(&bad_onnx, b"verified-clean-bytes").unwrap();
                let baseline =
                    codesage_embed::model::SessionReuseBaseline::from_artifacts(snap_artifacts());
                // Simulate cache damage occurring AFTER verified read, BEFORE loader returns.
                std::fs::write(&bad_onnx, b"corrupted-during-commit-longer").unwrap();
                Ok((loads, Some(expected_digest), Some(baseline)))
            },
        )
        .unwrap();
        assert_eq!(loads, 3);
        assert!(!Arc::ptr_eq(&m_sidecar, &m3));

        // Next call MUST see that the mid-load corruption differs from `baseline` and reload.
        let (m4, _) = get_or_load_authorized_slot_with_baseline(
            &map,
            &cfg.model,
            || resolved_embedder_identity(&cfg),
            |expected_digest| {
                loads += 1;
                std::fs::write(&bad_onnx, b"repaired-after-midload-damage").unwrap();
                let baseline =
                    codesage_embed::model::SessionReuseBaseline::from_artifacts(snap_artifacts());
                Ok((loads, Some(expected_digest), Some(baseline)))
            },
        )
        .unwrap();
        assert_eq!(loads, 4);
        assert!(!Arc::ptr_eq(&m3, &m4));

        // Making the cached file unreadable post-load (`chmod 000`) also invalidates.
        std::fs::set_permissions(&bad_onnx, std::fs::Permissions::from_mode(0o000)).unwrap();
        let res5 = get_or_load_authorized_slot_with_baseline(
            &map,
            &cfg.model,
            || resolved_embedder_identity(&cfg),
            |expected_digest| {
                loads += 1;
                std::fs::set_permissions(&bad_onnx, std::fs::Permissions::from_mode(0o644))
                    .unwrap();
                let baseline =
                    codesage_embed::model::SessionReuseBaseline::from_artifacts(snap_artifacts());
                Ok((loads, Some(expected_digest), Some(baseline)))
            },
        );
        let _ = std::fs::set_permissions(&bad_onnx, std::fs::Permissions::from_mode(0o644));
        let (m5, _) = res5.unwrap();
        assert_eq!(loads, 5);
        assert!(!Arc::ptr_eq(&m4, &m5));
    }

    #[test]
    fn watcher_key_changes_with_pooling_and_retires_the_running_watcher() {
        let mut config = EmbeddingConfig::default();
        let mean_key = watcher_key(&config, "digest-a");
        config.pooling = Some(codesage_embed::config::PoolingStrategy::Cls);
        let cls_key = watcher_key(&config, "digest-a");
        assert_ne!(
            mean_key, cls_key,
            "a pooling change must not keep the watcher embedding the old way"
        );
        assert_ne!(
            watcher_key(&config, "digest-b"),
            cls_key,
            "changed model bytes must not keep the watcher"
        );

        let watchers: Mutex<HashMap<PathBuf, WatcherEntry>> = Mutex::new(HashMap::new());
        let root = PathBuf::from("/proj");
        let (old_shutdown, _old_alive) =
            fake_watcher(&watchers, &root, &mean_key, Duration::from_millis(0));
        let shutdown = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));
        let slot = reserve_watcher_slot(
            &watchers,
            &root,
            &cls_key,
            &shutdown,
            &alive,
            Duration::from_secs(5),
        );
        assert!(matches!(slot, WatcherSlot::Reserved), "{slot:?}");
        assert!(
            old_shutdown.load(Ordering::SeqCst),
            "the old-pooling watcher must have been signalled to stop"
        );
        let entry = watchers.lock();
        assert_eq!(entry.get(&root).unwrap().config_key, cls_key);
    }

    #[test]
    fn watcher_reservation_releases_on_drop_and_keeps_on_disarm() {
        let watchers: Mutex<HashMap<PathBuf, WatcherEntry>> = Mutex::new(HashMap::new());
        let root = PathBuf::from("/proj");
        let make_entry = || {
            let shutdown = Arc::new(AtomicBool::new(false));
            let entry = WatcherEntry {
                shutdown: shutdown.clone(),
                alive: Arc::new(AtomicBool::new(true)),
                config_key: "k".to_string(),
                thread: None,
                stopping_since: None,
            };
            (shutdown, entry)
        };

        let (token, entry) = make_entry();
        watchers.lock().insert(root.clone(), entry);
        drop(WatcherReservation {
            watchers: &watchers,
            root: root.clone(),
            token,
            armed: true,
        });
        assert!(watchers.lock().is_empty(), "armed drop must release");

        let (token, entry) = make_entry();
        watchers.lock().insert(root.clone(), entry);
        WatcherReservation {
            watchers: &watchers,
            root: root.clone(),
            token,
            armed: true,
        }
        .disarm();
        assert!(watchers.lock().contains_key(&root), "disarm must keep");

        let (_other_token, entry) = make_entry();
        watchers.lock().insert(root.clone(), entry);
        drop(WatcherReservation {
            watchers: &watchers,
            root: root.clone(),
            token: Arc::new(AtomicBool::new(false)),
            armed: true,
        });
        assert!(
            watchers.lock().contains_key(&root),
            "foreign entry must survive another reservation's drop"
        );
    }

    /// Simulate a watcher drain, using the production liveness guard.
    fn fake_watcher(
        watchers: &Mutex<HashMap<PathBuf, WatcherEntry>>,
        root: &Path,
        config_key: &str,
        drain: Duration,
    ) -> (Arc<AtomicBool>, Arc<AtomicBool>) {
        let shutdown = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));
        let (shutdown_t, alive_t) = (shutdown.clone(), alive.clone());
        let thread = std::thread::spawn(move || {
            let _guard = AliveGuard(alive_t);
            while !shutdown_t.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(2));
            }
            std::thread::sleep(drain);
        });
        watchers.lock().insert(
            root.to_path_buf(),
            WatcherEntry {
                shutdown: shutdown.clone(),
                alive: alive.clone(),
                config_key: config_key.to_string(),
                thread: Some(thread),
                stopping_since: None,
            },
        );
        (shutdown, alive)
    }

    #[test]
    fn stop_then_start_race_yields_exactly_one_watcher() {
        let watchers: Arc<Mutex<HashMap<PathBuf, WatcherEntry>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let root = PathBuf::from("/proj");
        let (_old_shutdown, old_alive) =
            fake_watcher(&watchers, &root, "k", Duration::from_millis(300));

        let stopper = {
            let watchers = watchers.clone();
            std::thread::spawn(move || stop_all_watchers(&watchers, Duration::from_secs(10)))
        };
        // Let the stop signal land so the start observes a STOPPING entry.
        std::thread::sleep(Duration::from_millis(30));
        assert!(
            old_alive.load(Ordering::SeqCst),
            "old watcher must still be draining"
        );

        let new_shutdown = Arc::new(AtomicBool::new(false));
        let new_alive = Arc::new(AtomicBool::new(true));
        let slot = reserve_watcher_slot(
            &watchers,
            &root,
            "k",
            &new_shutdown,
            &new_alive,
            Duration::from_secs(10),
        );

        assert_eq!(slot, WatcherSlot::Reserved);
        assert!(
            !old_alive.load(Ordering::SeqCst),
            "the slot may be handed over only after the old watcher has exited"
        );
        assert_eq!(stopper.join().unwrap(), 0, "the stop saw every watcher out");
        let guard = watchers.lock();
        assert_eq!(guard.len(), 1, "exactly one watcher slot");
        let entry = guard.get(&root).expect("the new reservation owns the slot");
        assert!(
            Arc::ptr_eq(&entry.alive, &new_alive),
            "the surviving entry is the new one, not the stopped watcher's"
        );
        assert!(entry.thread.is_none(), "the reservation has no thread yet");
    }

    #[test]
    fn a_watcher_wedged_in_shutdown_is_detached_past_the_bound() {
        let watchers: Mutex<HashMap<PathBuf, WatcherEntry>> = Mutex::new(HashMap::new());
        let root = PathBuf::from("/proj");
        watchers.lock().insert(
            root.clone(),
            WatcherEntry {
                shutdown: Arc::new(AtomicBool::new(true)),
                alive: Arc::new(AtomicBool::new(true)),
                config_key: "k".to_string(),
                thread: None,
                stopping_since: None,
            },
        );
        let shutdown = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));
        let slot = reserve_watcher_slot(&watchers, &root, "k", &shutdown, &alive, Duration::ZERO);
        assert_eq!(slot, WatcherSlot::StillStopping);
        assert!(
            watchers.lock().get(&root).unwrap().stopping_since.is_some(),
            "first sighting of the wedge must start the clock"
        );
        watchers.lock().get_mut(&root).unwrap().stopping_since =
            Some(Instant::now() - WATCHER_STUCK_FORCE_DETACH - Duration::from_secs(1));
        let fresh_shutdown = Arc::new(AtomicBool::new(false));
        let fresh_alive = Arc::new(AtomicBool::new(true));
        let slot = reserve_watcher_slot(
            &watchers,
            &root,
            "k",
            &fresh_shutdown,
            &fresh_alive,
            Duration::ZERO,
        );
        assert_eq!(slot, WatcherSlot::Reserved);
        let guard = watchers.lock();
        let entry = guard
            .get(&root)
            .expect("the fresh reservation owns the slot");
        assert!(
            Arc::ptr_eq(&entry.alive, &fresh_alive),
            "the wedged entry must be gone, replaced by the fresh reservation"
        );
    }

    #[test]
    fn a_session_producing_another_identity_than_the_table_is_refused_as_stale() {
        let config = EmbeddingConfig {
            device: "cuda".to_string(),
            ..EmbeddingConfig::default()
        };
        let table = codesage_graph::SemanticFingerprint::with_artifact_digest(&config, 4, "d");
        let db = Database::open_in_memory().unwrap();
        db.record_semantic_fingerprint(table.as_str()).unwrap();
        codesage_graph::require_current_semantic_table(&db, &table).unwrap();

        let produces = table.with_execution_provider("cpu");
        let err = codesage_graph::require_current_semantic_table(&db, &produces).unwrap_err();
        assert!(
            err.downcast_ref::<codesage_graph::StaleSemanticTable>()
                .is_some(),
            "typed as the stale-table refusal: {err}"
        );
        let err = err.to_string();
        assert!(err.contains("codesage index --full"), "{err}");
        assert!(
            err.contains("device=cuda") && err.contains("device=cpu"),
            "{err}"
        );
    }

    /// Both MCP semantic search and query export execute their retrieval closures through
    /// `with_project_query` and this production snapshot helper. Only inference is synthetic.
    #[test]
    fn query_retrieves_generation_a_after_inference_commits_generation_b() {
        use codesage_embed::config::PoolingStrategy;
        use codesage_graph::SemanticFingerprint;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.db");
        let config = EmbeddingConfig {
            model: "codesage-test/snapshot".into(),
            pooling: Some(PoolingStrategy::Mean),
            ..EmbeddingConfig::default()
        };
        let a = SemanticFingerprint::with_artifact_digest(&config, 4, "same-artifact");
        let b = SemanticFingerprint::with_artifact_digest(
            &EmbeddingConfig {
                pooling: Some(PoolingStrategy::Cls),
                ..config.clone()
            },
            4,
            "same-artifact",
        );
        assert_ne!(a.as_str(), b.as_str());
        let reader = Database::open_for_model(&path, &config.model, 4).unwrap();
        let writer = Database::open_for_model(&path, &config.model, 4).unwrap();
        assert_wal(&reader);
        let vector_a = [0.25; 4];
        reader
            .insert_chunks("gen.rs", "rust", &[("generation-A", 1, 1, &vector_a)])
            .unwrap();
        reader.record_semantic_fingerprint(a.as_str()).unwrap();

        let rows = with_query_snapshot(
            &reader,
            &a,
            || {
                writer.clear_semantic_fingerprint()?;
                writer.execute_batch(|db| {
                    db.delete_chunks_for_file("gen.rs")?;
                    db.insert_chunks("gen.rs", "rust", &[("generation-B", 1, 1, &[-0.75; 4])])
                })?;
                writer.record_semantic_fingerprint(b.as_str())?;
                assert_eq!(writer.semantic_fingerprint()?.as_deref(), Some(b.as_str()));
                Ok(vector_a.to_vec())
            },
            |db, embedding| {
                assert_eq!(db.semantic_fingerprint()?.as_deref(), Some(a.as_str()));
                db.search_knn(&codesage_storage::embedding_to_bytes(embedding), 1, None)
            },
        )
        .unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row.content.as_str())
                .collect::<Vec<_>>(),
            ["generation-A"]
        );

        // The next request cannot reuse the old session against the newly committed setup.
        let err = with_query_snapshot(
            &reader,
            &a,
            || panic!("stale request must fail before inference"),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(
            err.downcast_ref::<codesage_graph::StaleSemanticTable>()
                .is_some()
        );
        assert_eq!(
            reader.semantic_fingerprint().unwrap().as_deref(),
            Some(b.as_str())
        );
    }

    fn assert_wal(db: &Database) {
        db.execute_raw_for_tests(
            "CREATE TEMP TABLE wal_control(mode TEXT NOT NULL CHECK(mode = 'wal'));
             INSERT INTO wal_control SELECT journal_mode FROM pragma_journal_mode;",
        )
        .unwrap();
    }

    #[test]
    fn embed_texts_fingerprint_gate_refuses_a_mismatch_and_an_unbound_batch() {
        let ok = check_expected_fingerprint(Some("v3;a"), "v3;a", false);
        assert!(ok.is_ok());
        assert!(
            check_expected_fingerprint(None, "v3;a", true).is_ok(),
            "a probe may omit it"
        );

        let err = check_expected_fingerprint(Some("v3;a"), "v3;b", false)
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with(super::super::EMBED_TEXTS_FINGERPRINT_MISMATCH),
            "{err}"
        );
        assert!(err.contains("v3;a") && err.contains("v3;b"), "{err}");

        let err = check_expected_fingerprint(Some("v3;a"), "v3;b", true)
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with(super::super::EMBED_TEXTS_FINGERPRINT_MISMATCH),
            "{err}"
        );

        let err = check_expected_fingerprint(None, "v3;a", false)
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with(super::super::EMBED_TEXTS_FINGERPRINT_MISMATCH),
            "{err}"
        );
        assert!(err.contains("no fingerprint"), "{err}");
    }

    #[test]
    fn embed_texts_batch_size_override_applies_to_planning_and_rejects_out_of_range() {
        use codesage_embed::config::{EmbeddingConfig, MAX_BATCH_SIZE};
        use codesage_embed::model::{BatchPlanner, EmbedStats, Tokenizer};

        let cfg = EmbeddingConfig {
            batch_size: std::num::NonZeroUsize::new(64),
            ..Default::default()
        };

        // Explicit request override beats the daemon's cached config batch size.
        let params: super::super::params::EmbedTextsParams =
            serde_json::from_value(serde_json::json!({
                "project": "/proj",
                "model": cfg.model,
                "batch_size": 2,
                "texts": ["a", "b", "c", "d", "e"]
            }))
            .unwrap();
        let resolved = resolve_embed_texts_batch_size(&cfg, params.batch_size).unwrap();
        assert_eq!(resolved.get(), 2);

        // Planning with the resolved override produces ceil(5 / 2) = 3 batches instead of 1.
        let tokenizer = Arc::new(
            Tokenizer::from_bytes(
                br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4,"e":5},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#,
            )
            .unwrap(),
        );
        let refs: Vec<&str> = params.texts.iter().map(String::as_str).collect();
        let plan = BatchPlanner::for_dim(tokenizer, 384, resolved)
            .plan(&refs)
            .unwrap();
        let mut stats = EmbedStats::default();
        let mut batch_sizes = Vec::new();
        plan.run_encoded(&mut stats, |batch, _| {
            batch_sizes.push(batch.len());
            Ok(vec![vec![0.0; 2]; batch.len()])
        })
        .unwrap();
        assert_eq!(batch_sizes, vec![2, 2, 1]);
        assert_eq!(stats.planned_batches, 3);

        // Omitted batch_size deserializes to None and keeps daemon default.
        let omitted: super::super::params::EmbedTextsParams =
            serde_json::from_value(serde_json::json!({
                "project": "/proj",
                "model": cfg.model,
                "texts": []
            }))
            .unwrap();
        assert_eq!(omitted.batch_size, None);
        assert_eq!(
            resolve_embed_texts_batch_size(&cfg, omitted.batch_size)
                .unwrap()
                .get(),
            cfg.effective_batch_size().unwrap().get()
        );

        // Bounds: 0 and > MAX_BATCH_SIZE are rejected; MAX_BATCH_SIZE is accepted.
        assert!(resolve_embed_texts_batch_size(&cfg, Some(0)).is_err());
        assert!(resolve_embed_texts_batch_size(&cfg, Some(MAX_BATCH_SIZE + 1)).is_err());
        assert_eq!(
            resolve_embed_texts_batch_size(&cfg, Some(MAX_BATCH_SIZE))
                .unwrap()
                .get(),
            MAX_BATCH_SIZE
        );
    }

    #[test]
    fn last_client_stop_aborts_when_a_client_connected_before_it_landed() {
        let watchers: Mutex<HashMap<PathBuf, WatcherEntry>> = Mutex::new(HashMap::new());
        let root = PathBuf::from("/proj");
        let (shutdown, alive) = fake_watcher(&watchers, &root, "k", Duration::ZERO);
        let active = std::sync::atomic::AtomicUsize::new(0);

        active.fetch_add(1, Ordering::SeqCst);
        let stopped = stop_all_watchers_if(&watchers, Duration::from_secs(5), || {
            active.load(Ordering::SeqCst) == 0
        });

        assert_eq!(stopped, None, "a stop with a client connected must abort");
        assert!(!shutdown.load(Ordering::SeqCst), "no shutdown signalled");
        assert!(alive.load(Ordering::SeqCst), "the watcher keeps running");
        assert!(watchers.lock().contains_key(&root));

        active.fetch_sub(1, Ordering::SeqCst);
        let stopped = stop_all_watchers_if(&watchers, Duration::from_secs(5), || {
            active.load(Ordering::SeqCst) == 0
        });
        assert_eq!(stopped, Some(0));
        assert!(shutdown.load(Ordering::SeqCst));
        assert!(!alive.load(Ordering::SeqCst));
        assert!(watchers.lock().is_empty());
    }

    #[test]
    fn start_during_a_stop_that_outlives_the_wait_spawns_nothing() {
        let watchers: Mutex<HashMap<PathBuf, WatcherEntry>> = Mutex::new(HashMap::new());
        let root = PathBuf::from("/proj");
        let (old_shutdown, old_alive) =
            fake_watcher(&watchers, &root, "k", Duration::from_millis(400));
        old_shutdown.store(true, Ordering::SeqCst);

        let slot = reserve_watcher_slot(
            &watchers,
            &root,
            "k",
            &Arc::new(AtomicBool::new(false)),
            &Arc::new(AtomicBool::new(true)),
            Duration::from_millis(50),
        );

        assert_eq!(slot, WatcherSlot::StillStopping);
        {
            let guard = watchers.lock();
            assert_eq!(guard.len(), 1);
            let entry = guard.get(&root).unwrap();
            assert!(
                Arc::ptr_eq(&entry.alive, &old_alive),
                "the stopping entry keeps its slot"
            );
            assert!(
                entry.thread.is_some(),
                "the join handle is put back for the next waiter"
            );
        }

        assert!(wait_for_watcher_exit(
            &old_alive,
            Instant::now() + Duration::from_secs(5)
        ));
        let new_alive = Arc::new(AtomicBool::new(true));
        let slot = reserve_watcher_slot(
            &watchers,
            &root,
            "k",
            &Arc::new(AtomicBool::new(false)),
            &new_alive,
            Duration::from_millis(50),
        );
        assert_eq!(slot, WatcherSlot::Reserved);
        let guard = watchers.lock();
        assert_eq!(guard.len(), 1);
        assert!(Arc::ptr_eq(&guard.get(&root).unwrap().alive, &new_alive));
    }

    #[test]
    fn stop_all_keeps_a_slot_whose_thread_outlives_the_wait() {
        let watchers: Mutex<HashMap<PathBuf, WatcherEntry>> = Mutex::new(HashMap::new());
        let root = PathBuf::from("/proj");
        let (_shutdown, alive) = fake_watcher(&watchers, &root, "k", Duration::from_millis(300));

        let still = stop_all_watchers(&watchers, Duration::from_millis(30));

        assert_eq!(still, 1);
        assert!(alive.load(Ordering::SeqCst));
        assert!(
            watchers.lock().contains_key(&root),
            "a draining watcher must keep its slot so nothing spawns beside it"
        );
        assert!(wait_for_watcher_exit(
            &alive,
            Instant::now() + Duration::from_secs(5)
        ));
        assert_eq!(stop_all_watchers(&watchers, Duration::from_millis(30)), 0);
        assert!(watchers.lock().is_empty());
    }

    #[test]
    fn reserve_returns_running_for_a_live_watcher_with_the_same_config() {
        let watchers: Mutex<HashMap<PathBuf, WatcherEntry>> = Mutex::new(HashMap::new());
        let root = PathBuf::from("/proj");
        let (shutdown, alive) = fake_watcher(&watchers, &root, "k", Duration::ZERO);

        let slot = reserve_watcher_slot(
            &watchers,
            &root,
            "k",
            &Arc::new(AtomicBool::new(false)),
            &Arc::new(AtomicBool::new(true)),
            Duration::from_millis(50),
        );
        assert_eq!(slot, WatcherSlot::Running);
        assert!(!shutdown.load(Ordering::SeqCst));

        let new_alive = Arc::new(AtomicBool::new(true));
        let slot = reserve_watcher_slot(
            &watchers,
            &root,
            "k2",
            &Arc::new(AtomicBool::new(false)),
            &new_alive,
            Duration::from_secs(5),
        );
        assert_eq!(slot, WatcherSlot::Reserved);
        assert!(shutdown.load(Ordering::SeqCst));
        assert!(!alive.load(Ordering::SeqCst));
        assert!(Arc::ptr_eq(
            &watchers.lock().get(&root).unwrap().alive,
            &new_alive
        ));
    }

    /// Onboarded project scaffold: `.codesage/index.db` exists, optional
    /// config.toml content. Returns (tempdir guard, canonical root).
    fn onboarded_project(config: Option<&str>) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let codesage_dir = root.join(".codesage");
        std::fs::create_dir_all(&codesage_dir).unwrap();
        Database::open(&codesage_dir.join("index.db")).unwrap();
        if let Some(content) = config {
            std::fs::write(codesage_dir.join("config.toml"), content).unwrap();
        }
        (dir, root)
    }

    #[test]
    fn resolve_project_caps_raw_aliases() {
        let (_dir, root) = onboarded_project(Some("[index]\nwatch = false\n"));
        let server = CodeSageServer::new();
        for suffix in 0..RAW_PROJECT_CACHE_CAPACITY {
            let raw = format!("{}{}", root.display(), "/.".repeat(suffix));
            let state = server.resolve_project_inner(&raw).unwrap();
            assert_eq!(state.db_path, root.join(".codesage/index.db"));
        }
        server
            .resolve_project_inner(root.to_str().unwrap())
            .unwrap();
        server
            .resolve_project_inner(&format!("{}{}", root.display(), "/.".repeat(256)))
            .unwrap();
        assert_eq!(server.state.project_cache_stats()["canonical_roots"], 1);
        assert_eq!(server.state.project_cache_stats()["raw_paths"], 256);
        let cache = server.state.project_cache.lock();
        assert!(
            cache
                .resolved
                .iter()
                .any(|(raw, _)| raw == root.to_str().unwrap())
        );
        assert!(
            !cache
                .resolved
                .iter()
                .any(|(raw, _)| raw == &format!("{}/.", root.display()))
        );
    }

    #[test]
    fn project_cache_evicts_least_recent_root_and_reloads_it() {
        let projects: Vec<_> = (0..=PROJECT_CACHE_CAPACITY)
            .map(|_| onboarded_project(Some("[index]\nwatch = false\n")))
            .collect();
        let server = CodeSageServer::new();
        for (_, root) in &projects[..PROJECT_CACHE_CAPACITY] {
            server.resolve_project(root.to_str().unwrap()).unwrap();
        }
        server
            .resolve_project(projects[0].1.to_str().unwrap())
            .unwrap();
        server
            .resolve_project(projects[PROJECT_CACHE_CAPACITY].1.to_str().unwrap())
            .unwrap();
        {
            let cache = server.state.project_cache.lock();
            assert_eq!(cache.projects.len(), PROJECT_CACHE_CAPACITY);
            assert!(
                cache
                    .projects
                    .iter()
                    .any(|(root, _)| root == &projects[0].1)
            );
            assert!(
                !cache
                    .projects
                    .iter()
                    .any(|(root, _)| root == &projects[1].1)
            );
            assert!(
                !cache
                    .resolved
                    .iter()
                    .any(|(_, root)| root == &projects[1].1)
            );
        }
        std::fs::write(
            projects[1].1.join(".codesage/config.toml"),
            "[embedding]\nmodel = \"reloaded/model\"\ndevice = \"cpu\"\n[index]\nwatch = false\n",
        )
        .unwrap();
        let reloaded = server
            .resolve_project(projects[1].1.to_str().unwrap())
            .unwrap();
        assert_eq!(reloaded.embedding_config.model, "reloaded/model");
        assert_eq!(server.state.project_cache_stats()["canonical_roots"], 64);
        assert_eq!(server.state.project_cache_stats()["lifecycle_locks"], 0);
    }

    #[test]
    fn pinned_root_alias_pressure_preserves_the_watcher_and_cache_bounds() {
        let (_dir, root) = onboarded_project(Some("[index]\nwatch = false\n"));
        let server = CodeSageServer::new();
        let state = server
            .resolve_project_inner(root.to_str().unwrap())
            .unwrap();
        let (shutdown, alive) = fake_watcher(
            &server.state.watchers,
            &root,
            &watcher_config_key(&state),
            Duration::ZERO,
        );
        for suffix in 1..=RAW_PROJECT_CACHE_CAPACITY + 16 {
            let raw = format!("{}{}", root.display(), "/.".repeat(suffix));
            assert_eq!(
                server.resolve_project_inner(&raw).unwrap().db_path,
                state.db_path
            );
        }
        let stats = server.state.project_cache_stats();
        assert_eq!(stats["raw_paths"], 256);
        assert_eq!(stats["canonical_roots"], 1);
        assert_eq!(stats["live_watchers"], 1);
        assert!(alive.load(Ordering::SeqCst));
        assert!(!shutdown.load(Ordering::SeqCst));
        assert!(
            server
                .state
                .project_cache
                .lock()
                .resolved
                .iter()
                .any(|(raw, _)| raw == root.to_str().unwrap())
        );
        assert_eq!(
            server.state.shutdown_all_watchers(Duration::from_secs(5)),
            0
        );
    }

    #[test]
    fn all_pinned_roots_allow_uncached_resolution_without_replacing_watchers() {
        let projects: Vec<_> = (0..=PROJECT_CACHE_CAPACITY)
            .map(|_| onboarded_project(Some("[index]\nwatch = false\n")))
            .collect();
        let server = CodeSageServer::new();
        let mut watchers = Vec::new();
        for (_, root) in &projects {
            let state = server
                .resolve_project_inner(root.to_str().unwrap())
                .unwrap();
            watchers.push(fake_watcher(
                &server.state.watchers,
                root,
                &watcher_config_key(&state),
                Duration::ZERO,
            ));
        }
        let extra = &projects[PROJECT_CACHE_CAPACITY].1;
        for _ in 0..3 {
            let state = server
                .resolve_project_inner(extra.to_str().unwrap())
                .unwrap();
            assert_eq!(state.db_path, extra.join(".codesage/index.db"));
            server.ensure_watcher(extra, &state);
        }
        let stats = server.state.project_cache_stats();
        assert_eq!(stats["canonical_roots"], 64);
        assert_eq!(stats["raw_paths"], 64);
        assert_eq!(stats["live_watchers"], 65);
        assert_eq!(stats["watcher_entries"], 65);
        assert!(
            !server
                .state
                .project_cache
                .lock()
                .projects
                .iter()
                .any(|(root, _)| root == extra)
        );
        for ((_, root), (shutdown, alive)) in projects.iter().zip(&watchers) {
            assert!(!shutdown.load(Ordering::SeqCst));
            assert!(alive.load(Ordering::SeqCst));
            assert!(Arc::ptr_eq(
                &server.state.watchers.lock()[root].alive,
                alive
            ));
        }
        watchers[0].0.store(true, Ordering::SeqCst);
        assert!(wait_for_watcher_exit(
            &watchers[0].1,
            Instant::now() + Duration::from_secs(5)
        ));
        server
            .resolve_project_inner(extra.to_str().unwrap())
            .unwrap();
        assert!(
            server
                .state
                .project_cache
                .lock()
                .projects
                .iter()
                .any(|(root, _)| root == extra)
        );
        assert_eq!(server.state.project_cache_stats()["canonical_roots"], 64);
        assert_eq!(server.state.project_cache_stats()["watcher_entries"], 64);
        assert_eq!(
            server.state.shutdown_all_watchers(Duration::from_secs(5)),
            0
        );
    }

    #[test]
    fn lifecycle_lease_keeps_waiters_on_the_same_lock() {
        let registry = Mutex::new(HashMap::new());
        let root = Path::new("/project");
        let first = WatcherLifecycleLease::acquire(&registry, root);
        let waiting = WatcherLifecycleLease::acquire(&registry, root);
        drop(first);
        let next = WatcherLifecycleLease::acquire(&registry, root);
        assert!(Arc::ptr_eq(
            waiting.slot.as_ref().unwrap(),
            next.slot.as_ref().unwrap()
        ));
        let guard = waiting.lock();
        assert!(next.slot.as_ref().unwrap().try_lock().is_none());
        drop(guard);
        drop(waiting);
        assert_eq!(registry.lock().len(), 1);
        drop(next);
        assert!(registry.lock().is_empty());
    }

    #[test]
    fn concurrent_lifecycle_leases_serialize_and_release_the_registry() {
        use std::sync::atomic::AtomicUsize;

        let registry = Mutex::new(HashMap::new());
        let entered = AtomicUsize::new(0);
        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    barrier.wait();
                    for _ in 0..256 {
                        let lease = WatcherLifecycleLease::acquire(&registry, Path::new("/shared"));
                        let _guard = lease.lock();
                        assert_eq!(entered.fetch_add(1, Ordering::SeqCst), 0);
                        std::thread::yield_now();
                        assert_eq!(entered.fetch_sub(1, Ordering::SeqCst), 1);
                    }
                });
            }
        });
        assert!(registry.lock().is_empty());
    }

    #[test]
    fn resolve_project_rejects_relative_path() {
        let server = CodeSageServer::new();
        let err = server
            .resolve_project_inner("relative/path")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("absolute"),
            "relative-path error must tell the agent to pass an absolute path: {err}"
        );
    }

    #[test]
    fn resolve_project_reports_nonexistent_path() {
        let server = CodeSageServer::new();
        let err = server
            .resolve_project_inner("/codesage-test-no-such-dir-e23c52d8")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("does not exist"),
            "nonexistent-path error must say the path does not exist: {err}"
        );
    }

    #[test]
    fn resolve_project_reports_not_onboarded() {
        let dir = tempfile::tempdir().unwrap();
        let server = CodeSageServer::new();
        let err = server
            .resolve_project_inner(dir.path().to_str().unwrap())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("not onboarded") && err.contains("onboard"),
            "not-onboarded error must carry the onboarding remediation hint: {err}"
        );
    }

    #[test]
    fn resolve_project_walks_up_to_the_enclosing_onboarded_root() {
        let (_dir, root) = onboarded_project(None);
        let sub = root.join("src").join("nested");
        std::fs::create_dir_all(&sub).unwrap();
        let server = CodeSageServer::new();
        let state = server.resolve_project_inner(sub.to_str().unwrap()).unwrap();
        assert_eq!(state.db_path, root.join(".codesage").join("index.db"));
    }

    #[test]
    fn resolve_project_prefers_the_nearest_enclosing_codesage() {
        let (_outer_dir, outer) = onboarded_project(None);
        let inner = outer.join("inner");
        std::fs::create_dir_all(inner.join(".codesage")).unwrap();
        Database::open(&inner.join(".codesage").join("index.db")).unwrap();
        let deep = inner.join("src");
        std::fs::create_dir_all(&deep).unwrap();
        let server = CodeSageServer::new();
        let state = server
            .resolve_project_inner(deep.to_str().unwrap())
            .unwrap();
        assert_eq!(state.db_path, inner.join(".codesage").join("index.db"));
    }

    #[test]
    fn resolve_project_errors_after_index_db_deleted_without_recreating_it() {
        let (_dir, root) = onboarded_project(None);
        let project = root.to_str().unwrap();
        let server = CodeSageServer::new();

        server.resolve_project_inner(project).unwrap();
        server.resolve_project_inner(project).unwrap();

        let db_path = root.join(".codesage/index.db");
        std::fs::remove_file(&db_path).unwrap();

        let err = server
            .resolve_project_inner(project)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("not onboarded"),
            "deleted index.db must surface the not-onboarded error, got: {err}"
        );
        assert!(
            !db_path.exists(),
            "resolution must not recreate the index file"
        );
    }

    #[test]
    fn with_project_db_errors_after_index_db_deleted() {
        let (_dir, root) = onboarded_project(None);
        let project = root.to_str().unwrap();
        let server = CodeSageServer::new();
        server.resolve_project_inner(project).unwrap();

        let db_path = root.join(".codesage/index.db");
        std::fs::remove_file(&db_path).unwrap();

        let err = server
            .with_project_db(project, |db| db.file_count())
            .unwrap_err();
        assert!(
            err.to_string().contains("not onboarded"),
            "tool call on a deleted index must error, not return empty results: {err:#}"
        );
        assert!(
            !db_path.exists(),
            "tool call must not recreate an empty index"
        );
    }

    #[test]
    fn watcher_starts_on_semantic_queries_or_explicit_opt_in_only() {
        assert!(!watcher_start_wanted(None, false));
        assert!(watcher_start_wanted(None, true));
        assert!(watcher_start_wanted(Some(true), false));
        assert!(watcher_start_wanted(Some(true), true));
        assert!(!watcher_start_wanted(Some(false), false));
        assert!(!watcher_start_wanted(Some(false), true));
    }

    /// Each request opens its own handle, so the path-sidecar verdict one
    /// request reached must be stored where the next request's handle finds it.
    #[test]
    fn context_requests_share_the_path_sidecar_verdict() {
        let (_dir, root) = onboarded_project(Some(
            "[index]\nwatch = false\n[embedding]\nmodel = \"m\"\ndevice = \"cpu\"\n",
        ));
        let db_path = root.join(".codesage/index.db");
        let table = {
            let db = Database::open_for_model(&db_path, "m", 4).unwrap();
            db.insert_chunks("src/a.rs", "rust", &[("fn a() {}", 1, 1, &[0.25; 4])])
                .unwrap();
            db.chunk_table_name().to_string()
        };
        let server = CodeSageServer::new();
        let project = root.to_str().unwrap();
        let verdicts = &server.state.sidecar_verdicts;
        assert_eq!(verdicts.stored_verdict_for_tests(&db_path, &table), None);
        let read = || {
            server
                .with_project_context_db(project, |db| {
                    let rows = db.chunks_for_file("src/a.rs")?.len();
                    Ok((rows, db.path_sidecar_probes_for_tests()))
                })
                .unwrap()
        };
        assert_eq!(read(), (1, 1));
        assert_eq!(
            verdicts.stored_verdict_for_tests(&db_path, &table),
            Some(true)
        );
        assert_eq!(read(), (1, 0), "the second request must reuse the verdict");
    }

    /// A semantic search reads per-file chunks through the writable handle
    /// `open_db_for` opens, inside its query snapshot. The embedder load and
    /// the fingerprint resolution behind its gate need real model files, so
    /// a test identity stands in for those two values.
    #[test]
    fn semantic_requests_share_the_path_sidecar_verdict() {
        let (_dir, root) = onboarded_project(Some(
            "[index]\nwatch = false\n[embedding]\nmodel = \"m\"\ndevice = \"cpu\"\n",
        ));
        let db_path = root.join(".codesage/index.db");
        let server = CodeSageServer::new();
        let state = server
            .resolve_project_inner(root.to_str().unwrap())
            .unwrap();
        let fingerprint = codesage_graph::SemanticFingerprint::with_artifact_digest(
            &state.embedding_config,
            4,
            "test-artifact",
        );
        let table = {
            let db = Database::open_for_model(&db_path, "m", 4).unwrap();
            db.insert_chunks("src/a.rs", "rust", &[("fn a() {}", 1, 1, &[0.25; 4])])
                .unwrap();
            db.record_semantic_fingerprint(fingerprint.as_str())
                .unwrap();
            db.chunk_table_name().to_string()
        };
        server
            .state
            .semantic_identity_for_tests
            .set((4, fingerprint))
            .unwrap();
        let verdicts = &server.state.sidecar_verdicts;
        let search = || {
            let db = server.open_db_for(&state).unwrap();
            let _snapshot = db.read_snapshot().unwrap();
            let query = codesage_storage::embedding_to_bytes(&[0.5; 4]);
            assert_eq!(db.search_knn(&query, 5, None).unwrap().len(), 1);
            let rows = db.chunks_for_file("src/a.rs").unwrap().len();
            (rows, db.path_sidecar_probes_for_tests())
        };
        assert_eq!(verdicts.stored_verdict_for_tests(&db_path, &table), None);
        assert_eq!(verdicts.vector_bytes_for_tests(), 0);
        assert_eq!(search(), (1, 1));
        verdicts.finish_loading_vectors_for_tests();
        assert!(
            verdicts.vector_bytes_for_tests() > 0,
            "a search must leave the vectors in memory"
        );
        assert_eq!(
            verdicts.stored_verdict_for_tests(&db_path, &table),
            Some(true)
        );
        assert_eq!(
            search(),
            (1, 0),
            "the second request must reuse the verdict"
        );
    }

    /// The daemon's index observer sweep calls this on its timer; the
    /// deleted project's index is released with no further attach.
    #[test]
    fn observer_sweep_releases_a_deleted_projects_index_observer() {
        let (dir, root) = onboarded_project(Some(
            "[index]\nwatch = false\n[embedding]\nmodel = \"m\"\ndevice = \"cpu\"\n",
        ));
        {
            let db = Database::open_for_model(&root.join(".codesage/index.db"), "m", 4).unwrap();
            db.insert_chunks("src/a.rs", "rust", &[("fn a() {}", 1, 1, &[0.25; 4])])
                .unwrap();
        }
        let server = CodeSageServer::new();
        server
            .with_project_context_db(root.to_str().unwrap(), |db| {
                Ok(db.chunks_for_file("src/a.rs")?.len())
            })
            .unwrap();
        assert_eq!(server.state.release_stale_index_observers(), 0);
        std::fs::remove_dir_all(root.join(".codesage")).unwrap();
        assert_eq!(server.state.release_stale_index_observers(), 1);
        assert_eq!(server.state.release_stale_index_observers(), 0);
        drop(dir);
    }

    #[test]
    fn resolve_project_does_not_spawn_a_watcher_for_a_structural_call() {
        let (_dir, root) = onboarded_project(None);
        let server = CodeSageServer::new();
        let state = server.resolve_project(root.to_str().unwrap()).unwrap();
        assert_eq!(state.watch, None);
        assert!(
            server.state.watchers.lock().is_empty(),
            "a structural resolution must not start a live watcher"
        );
    }

    #[test]
    fn index_watch_setting_is_read_into_project_state() {
        let (_dir, root) = onboarded_project(Some("[index]\nwatch = false\n"));
        let server = CodeSageServer::new();
        let state = server
            .resolve_project_inner(root.to_str().unwrap())
            .unwrap();
        assert_eq!(state.watch, Some(false));
        assert!(state.embedding_config_error.is_none());

        let (_dir2, root2) = onboarded_project(Some(
            "[index]\nwatch = true\n[embedding]\nmodel = \"m\"\ndevice = \"cpu\"\n",
        ));
        let state2 = server
            .resolve_project_inner(root2.to_str().unwrap())
            .unwrap();
        assert_eq!(state2.watch, Some(true));
        assert_eq!(state2.embedding_config.model, "m");
    }

    #[test]
    fn stale_enabled_query_cannot_restore_a_disabled_watcher() {
        let (_dir, root) = onboarded_project(Some("[index]\nwatch = true\n"));
        let server = CodeSageServer::new();
        let stale = server
            .resolve_project_inner(root.to_str().unwrap())
            .unwrap();
        let (shutdown, alive) = fake_watcher(
            &server.state.watchers,
            &root,
            &watcher_config_key(&stale),
            Duration::ZERO,
        );
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(
            root.join(".codesage/config.toml"),
            "[index]\nwatch = false\n",
        )
        .unwrap();
        server.maybe_start_watcher(&stale, true);
        assert!(shutdown.load(Ordering::SeqCst));
        assert!(!alive.load(Ordering::SeqCst));
        assert!(server.state.watchers.lock().is_empty());
    }

    #[test]
    fn ensure_watcher_skips_spawn_when_config_is_malformed() {
        let (_dir, root) = onboarded_project(Some("embedding = { this is not valid toml ==="));
        let server = CodeSageServer::new();
        let state = server
            .resolve_project_inner(root.to_str().unwrap())
            .unwrap();
        assert!(state.embedding_config_error.is_some());

        server.ensure_watcher(&root, &state);

        assert!(
            server.state.watchers.lock().is_empty(),
            "unloadable config must skip the watcher spawn"
        );
    }

    #[test]
    fn resolve_project_retries_after_config_error_is_fixed() {
        let (_dir, root) = onboarded_project(Some("embedding = { this is not valid toml ==="));
        let project = root.to_str().unwrap();
        let server = CodeSageServer::new();

        let broken = server.resolve_project_inner(project).unwrap();
        assert!(
            broken.embedding_config_error.is_some(),
            "malformed config must surface a semantic error"
        );

        std::fs::write(
            root.join(".codesage/config.toml"),
            "[embedding]\nmodel = \"fixed/model\"\ndevice = \"cpu\"\n",
        )
        .unwrap();

        let fixed = server.resolve_project_inner(project).unwrap();
        assert!(
            fixed.embedding_config_error.is_none(),
            "fixing the file must clear the error without a daemon restart"
        );
        assert_eq!(fixed.embedding_config.model, "fixed/model");
    }

    #[test]
    fn resolve_project_reloads_config_on_mtime_change() {
        let (_dir, root) =
            onboarded_project(Some("[embedding]\nmodel = \"model/a\"\ndevice = \"cpu\"\n"));
        let project = root.to_str().unwrap();
        let config_path = root.join(".codesage/config.toml");
        let server = CodeSageServer::new();

        let first = server.resolve_project_inner(project).unwrap();
        assert_eq!(first.embedding_config.model, "model/a");
        let cached = server.resolve_project_inner(project).unwrap();
        assert_eq!(cached.embedding_config.model, "model/a");

        std::fs::write(
            &config_path,
            "[embedding]\nmodel = \"model/b\"\ndevice = \"cpu\"\n",
        )
        .unwrap();
        // Force a distinct mtime: same-second writes can collide on coarse
        // filesystem timestamp granularity.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&config_path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() + Duration::from_secs(2))
            .unwrap();

        let reloaded = server.resolve_project_inner(project).unwrap();
        assert_eq!(
            reloaded.embedding_config.model, "model/b",
            "mtime bump must reload the embedding config"
        );
    }

    #[test]
    fn resolve_project_picks_up_config_created_after_first_resolution() {
        let (_dir, root) = onboarded_project(None);
        let project = root.to_str().unwrap();
        let server = CodeSageServer::new();

        let defaults = server.resolve_project_inner(project).unwrap();
        assert_eq!(
            defaults.embedding_config.model,
            EmbeddingConfig::default().model
        );

        std::fs::write(
            root.join(".codesage/config.toml"),
            "[embedding]\nmodel = \"late/model\"\ndevice = \"cpu\"\n",
        )
        .unwrap();

        let reloaded = server.resolve_project_inner(project).unwrap();
        assert_eq!(reloaded.embedding_config.model, "late/model");
    }

    #[test]
    fn slot_loader_runs_exactly_once_under_concurrent_first_callers() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let map: Arc<ModelMap<u32>> = Arc::new(Mutex::new(HashMap::new()));
        let load_count = Arc::new(AtomicUsize::new(0));

        let start = Arc::new(std::sync::Barrier::new(16));

        let handles: Vec<_> = (0..16)
            .map(|i| {
                let map = map.clone();
                let load_count = load_count.clone();
                let start = start.clone();
                std::thread::spawn(move || {
                    start.wait();
                    get_or_load_slot(&map, "shared-key".to_string(), || {
                        load_count.fetch_add(1, Ordering::SeqCst);
                        // Widen the concurrent cold-load window.
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        Ok::<u32, anyhow::Error>(42 + i as u32)
                    })
                })
            })
            .collect();

        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();

        assert_eq!(
            load_count.load(Ordering::SeqCst),
            1,
            "loader must run exactly once across all concurrent callers"
        );

        let first = results[0].as_ref().unwrap().clone();
        for r in &results {
            let arc = r.as_ref().unwrap();
            assert!(Arc::ptr_eq(&first, arc), "all callers should share one Arc");
        }
    }

    #[test]
    fn slot_loader_runs_per_key_in_parallel() {
        use std::sync::mpsc;

        let map: Arc<ModelMap<u32>> = Arc::new(Mutex::new(HashMap::new()));
        let (started_1, sees_1) = mpsc::channel();
        let (started_2, sees_2) = mpsc::channel();
        // Each load finishes only once the other one has started, so a loader
        // that serialized them could finish neither.
        let load = |key: &str, value: u32, started: mpsc::Sender<()>, other: mpsc::Receiver<()>| {
            let (map, key) = (map.clone(), key.to_string());
            std::thread::spawn(move || {
                get_or_load_slot(&map, key, || {
                    started.send(())?;
                    other.recv_timeout(std::time::Duration::from_secs(30))?;
                    Ok::<u32, anyhow::Error>(value)
                })
            })
        };
        let h1 = load("k1", 1, started_1, sees_2);
        let h2 = load("k2", 2, started_2, sees_1);
        for (handle, value) in [(h1, 1), (h2, 2)] {
            let slot = handle
                .join()
                .unwrap()
                .expect("distinct keys must load in parallel");
            assert_eq!(*slot.lock(), value);
        }
    }

    #[test]
    fn slot_loader_failure_leaves_slot_retryable() {
        let map: Arc<ModelMap<u32>> = Arc::new(Mutex::new(HashMap::new()));

        let first: Result<_, anyhow::Error> =
            get_or_load_slot(&map, "k".to_string(), || anyhow::bail!("boom"));
        assert!(first.is_err());

        let second = get_or_load_slot(&map, "k".to_string(), || Ok::<u32, anyhow::Error>(99));
        let arc = second.unwrap();
        assert_eq!(*arc.lock(), 99);
    }

    #[test]
    fn pooled_slot_preserves_load_time_artifact_digest_and_shared_embedder_rejects_drift() {
        use codesage_embed::fingerprint::model_artifact_digest;
        use codesage_embed::model::{ModelArtifacts, test_support};
        use codesage_graph::{SemanticFingerprint, TextEmbedder};

        let dir = tempfile::tempdir().unwrap();
        let tokenizer_path = dir.path().join("tokenizer.json");
        let onnx_path = dir.path().join("model.onnx");
        std::fs::write(&tokenizer_path, test_support::TEST_WORD_TOKENIZER_JSON).unwrap();
        std::fs::write(&onnx_path, test_support::tiny_onnx_bytes(4, false, None)).unwrap();
        let artifacts = ModelArtifacts {
            tokenizer: tokenizer_path,
            onnx: onnx_path.clone(),
            onnx_data: None,
            ort_runtime: None,
        };
        let digest_a = model_artifact_digest(&artifacts).unwrap();

        let map: ModelMap<Embedder> = Mutex::new(HashMap::new());
        let (cold_model, cold_digest) =
            get_or_load_slot_with_digest(&map, "pool-key".to_string(), || {
                let embedder = test_support::tiny_embedder(artifacts.clone(), "cpu", "cpu:0", 8);
                let captured = model_artifact_digest(embedder.artifacts())?;
                Ok((embedder, Some(captured)))
            })
            .unwrap();
        let cold_digest = cold_digest.expect("cold load must capture artifact digest");
        assert_eq!(cold_digest, digest_a);

        let cfg = EmbeddingConfig {
            device: "cpu".into(),
            ..EmbeddingConfig::default()
        };
        let fp_a = SemanticFingerprint::with_artifact_digest(&cfg, 4, &digest_a);
        let mut shared_before = crate::shared_model::SharedEmbedder::with_loaded_artifact_digest(
            Arc::clone(&cold_model),
            None,
            cold_digest.clone(),
        );
        shared_before
            .bind_fingerprint(&fp_a)
            .expect("binding to load-time digest must succeed before on-disk drift");

        // Replace the ONNX file on disk in place while the resident session still
        // runs graph A in memory. Re-hashing `model.lock().artifacts()` now yields
        // digest B, NOT digest A.
        std::fs::write(&onnx_path, test_support::tiny_onnx_bytes(8, false, None)).unwrap();
        let digest_b = model_artifact_digest(cold_model.lock().artifacts()).unwrap();
        assert_ne!(digest_a, digest_b);

        let (warm_model, warm_digest) =
            get_or_load_slot_with_digest(&map, "pool-key".to_string(), || {
                unreachable!("warm pool lookup must not invoke cold loader")
            })
            .unwrap();
        assert!(Arc::ptr_eq(&cold_model, &warm_model));
        let warm_digest = warm_digest.expect("warm pool handle must carry load-time digest");
        assert_eq!(
            warm_digest, digest_a,
            "pooled handle must return load-time digest A rather than post-mutation disk digest B"
        );

        let fp_b = SemanticFingerprint::with_artifact_digest(&cfg, 4, &digest_b);
        let mut shared_after = crate::shared_model::SharedEmbedder::with_loaded_artifact_digest(
            warm_model,
            None,
            warm_digest,
        );
        let err = shared_after.bind_fingerprint(&fp_b).expect_err(
            "pooled handle carrying load-time digest A must reject post-mutation digest B",
        );
        assert!(
            err.to_string().contains(&digest_a) && err.to_string().contains(&digest_b),
            "{err:#}"
        );

        // Both `Embedder::fingerprint` and `session_fingerprint` must derive from
        // the session's load-time verified digest and actual execution provider
        // rather than re-hashing live paths after an in-place replacement, while a
        // fresh disk fingerprint observes post-mutation digest B.
        let gpu_cfg = EmbeddingConfig {
            device: "gpu".into(),
            ..EmbeddingConfig::default()
        };
        let guard = cold_model.lock();
        let embedder_fp = guard.fingerprint(&gpu_cfg).unwrap();
        assert_eq!(
            embedder_fp.artifact_digest(),
            digest_a,
            "Embedder::fingerprint must retain load-time digest A after on-disk replacement"
        );
        assert_eq!(
            embedder_fp.execution_provider(),
            "cpu",
            "Embedder::fingerprint must attribute vectors to the resident execution provider"
        );
        let attested_fp = session_fingerprint(&gpu_cfg, &guard, &cold_digest);
        assert_eq!(
            attested_fp.artifact_digest(),
            digest_a,
            "session_fingerprint must keep load-time digest A after on-disk replacement"
        );
        assert_eq!(
            attested_fp.execution_provider(),
            "cpu",
            "session_fingerprint must attribute vectors to the resident execution provider"
        );
        assert_eq!(attested_fp.as_str(), embedder_fp.as_str());
        let fresh_disk_fp =
            SemanticFingerprint::for_artifacts(&gpu_cfg, guard.dim(), guard.artifacts()).unwrap();
        assert_eq!(
            fresh_disk_fp.artifact_digest(),
            digest_b,
            "fresh disk fingerprint must observe post-mutation digest B"
        );
        assert_ne!(attested_fp.as_str(), fresh_disk_fp.as_str());
        assert_ne!(embedder_fp.as_str(), fresh_disk_fp.as_str());
    }

    #[cfg(unix)]
    #[test]
    fn embed_texts_applies_request_batch_size_override_over_invalid_toml_default() {
        const CHILD: &str = "CODESAGE_TEST_MCP_BATCH_OVERRIDE_CHILD";
        const MODEL: &str = "custom/batch-override";
        if std::env::var_os(CHILD).is_none() {
            let scratch = tempfile::tempdir().unwrap();
            let project = scratch.path().join("project");
            let hf_home = scratch.path().join("hf");
            let xdg = scratch.path().join("xdg");
            std::fs::create_dir_all(project.join(".codesage")).unwrap();
            std::fs::create_dir_all(xdg.join("codesage")).unwrap();
            let canonical_project = project.canonicalize().unwrap();
            std::fs::write(
                xdg.join("codesage/allowed-models"),
                format!("{}\n", canonical_project.display()),
            )
            .unwrap();
            std::fs::write(
                canonical_project.join(".codesage/config.toml"),
                format!("[embedding]\nmodel = {MODEL:?}\ndevice = \"cpu\"\nbatch_size = 257\n"),
            )
            .unwrap();
            Database::open(&canonical_project.join(".codesage/index.db")).unwrap();

            const COMMIT_1: &str = "1111111111111111111111111111111111111111";
            let repo_dir = hf_home
                .join("hub")
                .join(format!("models--{}", MODEL.replace('/', "--")));
            let snap = repo_dir.join(format!("snapshots/{COMMIT_1}"));
            std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
            std::fs::create_dir_all(snap.join("onnx")).unwrap();
            std::fs::write(
                snap.join("tokenizer.json"),
                codesage_embed::model::test_support::TEST_WORD_TOKENIZER_JSON,
            )
            .unwrap();
            std::fs::write(
                snap.join("onnx/model.onnx"),
                codesage_embed::model::test_support::tiny_onnx_bytes(4, false, None),
            )
            .unwrap();
            std::fs::write(snap.join("onnx/model.onnx_data"), b"").unwrap();
            std::fs::write(repo_dir.join("refs/main"), COMMIT_1).unwrap();

            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "mcp::state::tests::embed_texts_applies_request_batch_size_override_over_invalid_toml_default",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("CODESAGE_ALLOW_ANY_MODEL", "1")
                .env("HF_HOME", &hf_home)
                .env("XDG_CONFIG_HOME", &xdg)
                .env("MCP_BATCH_OVERRIDE_PROJECT", &canonical_project)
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

        let project = std::env::var("MCP_BATCH_OVERRIDE_PROJECT").unwrap();
        let server = CodeSageServer::new();

        // Without a request override, the invalid TOML default (`batch_size = 257`) fails.
        let err = server
            .embed_texts_for(&EmbedTextsParams {
                project: project.clone(),
                model: MODEL.to_string(),
                texts: Vec::new(),
                fingerprint: None,
                batch_size: None,
            })
            .expect_err("invalid TOML batch_size = 257 without request override must fail");
        assert!(
            err.to_string().contains("exceeds max supported batch size"),
            "{err:#}"
        );

        // With a valid request override (`batch_size = Some(1)`), both the empty probe and
        // non-empty embedding succeed during pool lookup, model loading, and batch execution.
        let probe = server
            .embed_texts_for(&EmbedTextsParams {
                project: project.clone(),
                model: MODEL.to_string(),
                texts: Vec::new(),
                fingerprint: None,
                batch_size: Some(1),
            })
            .expect(
                "explicit valid request batch_size must override invalid TOML default on probe",
            );
        assert_eq!(probe.dim, 4);

        let embedded = server
            .embed_texts_for(&EmbedTextsParams {
                project,
                model: MODEL.to_string(),
                texts: vec!["a".to_string(), "b".to_string(), "a b".to_string()],
                fingerprint: Some(probe.fingerprint),
                batch_size: Some(1),
            })
            .expect("explicit valid request batch_size must embed texts cleanly");
        assert_eq!(embedded.embeddings.len(), 3);
        assert!(embedded.embeddings.iter().all(|v| v.len() == 4));
    }

    #[test]
    fn structural_project_db_does_not_load_embedding_model() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let codesage_dir = root.join(".codesage");
        std::fs::create_dir_all(&codesage_dir).unwrap();
        std::fs::write(
            codesage_dir.join("config.toml"),
            "[embedding]\nmodel = \"codesage-test/does-not-exist\"\ndevice = \"cpu\"\n",
        )
        .unwrap();
        let db_path = codesage_dir.join("index.db");
        Database::open(&db_path).unwrap();

        let server = CodeSageServer::new();
        let count = server
            .with_project_db(root.to_str().unwrap(), |db| db.file_count())
            .unwrap();

        assert_eq!(count, 0);
    }

    #[test]
    fn rerank_pairs_validates_caps_cancellation_and_configuration_before_loading() {
        let (_dir, root) = onboarded_project(Some(
            "[embedding]\nmodel = \"codesage-test/missing\"\nreranker = \"cross-encoder/ms-marco-MiniLM-L6-v2\"\ndevice = \"cpu\"\n[index]\nwatch = false\n",
        ));
        let server = CodeSageServer::new();
        let mut params = RerankPairsParams {
            project: root.to_str().unwrap().into(),
            model: "cross-encoder/ms-marco-MiniLM-L6-v2".into(),
            device: "cpu".into(),
            query: "query".into(),
            documents: Vec::new(),
        };
        assert!(
            server
                .rerank_pairs_for(&params, || false)
                .unwrap()
                .scores
                .is_empty()
        );
        params.documents.push("doc".into());
        assert!(
            server
                .rerank_pairs_for(&params, || true)
                .unwrap_err()
                .to_string()
                .contains("cancelled")
        );
        params.device = "gpu".into();
        assert!(
            server
                .rerank_pairs_for(&params, || false)
                .unwrap_err()
                .to_string()
                .contains("configuration")
        );
        params.device = "cpu".into();
        params.model = "other".into();
        assert!(
            server
                .rerank_pairs_for(&params, || false)
                .unwrap_err()
                .to_string()
                .contains("configuration")
        );
        params.documents = vec!["x".repeat(crate::query_reranker::MAX_RERANK_TEXT_BYTES + 1)];
        assert!(
            server
                .rerank_pairs_for(&params, || false)
                .unwrap_err()
                .to_string()
                .contains("over cap")
        );
        assert!(server.state.rerankers.lock().is_empty());
        assert!(server.state.embedders.lock().is_empty());
    }

    #[test]
    fn structural_project_db_still_opens_with_malformed_config() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let codesage_dir = root.join(".codesage");
        std::fs::create_dir_all(&codesage_dir).unwrap();
        std::fs::write(
            codesage_dir.join("config.toml"),
            "embedding = { this is not valid toml ===",
        )
        .unwrap();
        let db_path = codesage_dir.join("index.db");
        Database::open(&db_path).unwrap();

        let server = CodeSageServer::new();
        let count = server
            .with_project_db(root.to_str().unwrap(), |db| db.file_count())
            .unwrap();

        assert_eq!(count, 0);
    }

    #[test]
    fn semantic_project_query_rejects_malformed_config_without_creating_default_table() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let codesage_dir = root.join(".codesage");
        std::fs::create_dir_all(&codesage_dir).unwrap();
        std::fs::write(
            codesage_dir.join("config.toml"),
            "embedding = { this is not valid toml ===",
        )
        .unwrap();
        let db_path = codesage_dir.join("index.db");
        Database::open(&db_path).unwrap();

        let server = CodeSageServer::new();
        let err = server
            .with_project_query(root.to_str().unwrap(), "query", |_, _, _, _| Ok(()))
            .unwrap_err();

        assert!(
            err.to_string().contains("could not parse project config"),
            "unexpected error: {err:#}"
        );
        let db = Database::open(&db_path).unwrap();
        assert!(
            db.list_vec_tables().unwrap().is_empty(),
            "semantic query should fail before creating a default vec table"
        );
    }

    #[test]
    fn test_override_ignored_when_not_honored_release_path() {
        // This debug test verifies release-path logic, not the release build flag.
        assert!(
            CodeSageServer::parse_test_query_embedding_override(Some("0.1,0.2,0.3,0.4"), false)
                .unwrap()
                .is_none(),
            "release path must ignore the override even when set"
        );
        assert!(
            CodeSageServer::parse_test_query_embedding_override(None, false)
                .unwrap()
                .is_none()
        );
        assert!(
            !CodeSageServer::test_override_active() || cfg!(debug_assertions),
            "override must never report active in a release build"
        );
    }

    #[test]
    fn test_override_parses_comma_floats_when_honored() {
        assert!(
            CodeSageServer::parse_test_query_embedding_override(None, true)
                .unwrap()
                .is_none(),
            "unset variable means no override"
        );
        let parsed =
            CodeSageServer::parse_test_query_embedding_override(Some("0.1, 0.2,0.3, 0.4"), true)
                .unwrap()
                .expect("honored debug build must parse the override");
        assert_eq!(parsed, vec![0.1_f32, 0.2, 0.3, 0.4]);
    }

    #[test]
    fn test_override_rejects_malformed_components() {
        for raw in [
            "",
            "   ",
            "0.1,,0.3",
            "0.1,abc,0.3",
            "0.1,nan,0.3",
            "0.1,inf,0.3",
            "0.1,-inf,0.3",
        ] {
            assert!(
                CodeSageServer::parse_test_query_embedding_override(Some(raw), true).is_err(),
                "override {raw:?} must be refused"
            );
        }
    }

    #[test]
    fn test_override_caps_attacker_controlled_dim() {
        let at_cap = (0..MAX_TEST_QUERY_EMBEDDING_DIM)
            .map(|_| "0.5")
            .collect::<Vec<_>>()
            .join(",");
        assert!(
            CodeSageServer::parse_test_query_embedding_override(Some(&at_cap), true)
                .unwrap()
                .is_some(),
            "exactly the cap must still parse"
        );
        let over_cap = format!("{at_cap},0.5");
        let err = CodeSageServer::parse_test_query_embedding_override(Some(&over_cap), true)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("over the"),
            "over-cap override must name the cap: {err}"
        );
    }

    /// Onboard a project on the uncached fake model and resolve its state.
    fn override_project_with_recorded_dim() -> (
        tempfile::TempDir,
        std::path::PathBuf,
        CodeSageServer,
        ProjectState,
    ) {
        const MODEL: &str = "codesage-test/does-not-exist";
        let (dir, root, server, state) = onboarded_project_and_state(
            "[embedding]\nmodel = \"codesage-test/does-not-exist\"\ndevice = \"cpu\"\n",
        );
        assert_eq!(state.embedding_config.model, MODEL);
        // The nonexistent model keeps CachedOnly resolution independent of local caches.
        let db_path = root.join(".codesage").join("index.db");
        Database::open_for_model(&db_path, MODEL, 4).unwrap();
        (dir, root, server, state)
    }

    /// Variant of `onboarded_project` that also resolves the project state.
    fn onboarded_project_and_state(
        config: &str,
    ) -> (
        tempfile::TempDir,
        std::path::PathBuf,
        CodeSageServer,
        ProjectState,
    ) {
        let (dir, root) = onboarded_project(Some(config));
        let server = CodeSageServer::new();
        let project = root.to_str().unwrap().to_string();
        let state = server.resolve_project_inner(&project).unwrap();
        (dir, root, server, state)
    }

    #[test]
    fn debug_query_retrieves_generation_a_after_writer_commits_generation_b() {
        let (_dir, _root, server, state) = override_project_with_recorded_dim();
        let writer =
            Database::open_for_model(&state.db_path, &state.embedding_config.model, 4).unwrap();
        assert_wal(&writer);
        let vector = [0.25; 4];
        writer
            .insert_chunks("gen.rs", "rust", &[("generation-A", 1, 1, &vector)])
            .unwrap();
        let rows = server
            .with_test_override_db(&state, &state.embedding_config, 4, |db| {
                writer.execute_batch(|writer| {
                    writer.delete_chunks_for_file("gen.rs")?;
                    writer.insert_chunks("gen.rs", "rust", &[("generation-B", 1, 1, &vector)])
                })?;
                db.search_knn(&codesage_storage::embedding_to_bytes(&vector), 1, None)
            })
            .unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row.content.as_str())
                .collect::<Vec<_>>(),
            ["generation-A"]
        );

        // Unattested debug fixtures remain allowed; a fresh request sees the committed data.
        let rows = server
            .with_test_override_db(&state, &state.embedding_config, 4, |db| {
                db.search_knn(&codesage_storage::embedding_to_bytes(&vector), 1, None)
            })
            .unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row.content.as_str())
                .collect::<Vec<_>>(),
            ["generation-B"]
        );
    }

    #[test]
    fn test_override_open_accepts_recorded_dim() {
        let (_dir, _root, server, state) = override_project_with_recorded_dim();
        let recorded = server
            .with_test_override_db(&state, &state.embedding_config, 4, |db| {
                db.recorded_semantic_dim()
            })
            .expect("matching dim must open");
        assert_eq!(recorded, Some(4));
    }

    #[test]
    fn test_override_open_refuses_dim_mismatch_without_creating_tables() {
        let (_dir, root, server, state) = override_project_with_recorded_dim();
        let err = server
            .with_test_override_db(&state, &state.embedding_config, 8, |_| Ok(()))
            .expect_err("dim mismatch must be refused")
            .to_string();
        assert!(
            err.contains("recorded dim 4"),
            "dim mismatch must name the recorded dim: {err}"
        );
        let db = Database::open(&root.join(".codesage").join("index.db")).unwrap();
        assert!(
            !db.list_vec_tables()
                .unwrap()
                .iter()
                .any(|t| t.contains("_8")),
            "a refused dim must not mint a dim-8 chunk table"
        );
    }

    #[test]
    fn test_override_open_refuses_model_without_recorded_table() {
        let (_dir, _root, server, state) = onboarded_project_and_state(
            "[embedding]\nmodel = \"codesage-test/does-not-exist\"\ndevice = \"cpu\"\n",
        );
        let err = server
            .with_test_override_db(&state, &state.embedding_config, 4, |_| Ok(()))
            .expect_err("unindexed model must be refused")
            .to_string();
        assert!(
            err.contains("no recorded chunk table"),
            "unindexed model must fail instead of minting tables: {err}"
        );
    }

    #[test]
    fn test_override_freshness_refuses_mismatch_accepts_current() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("index.db");
        let config = EmbeddingConfig::default();
        let db = Database::open_for_model(&db_path, &config.model, 4).unwrap();

        CodeSageServer::enforce_test_override_freshness(&db, None)
            .expect("absent artifacts must not fail a debug-only override");

        let expected = codesage_graph::SemanticFingerprint::with_artifact_digest(
            &config,
            4,
            "digest-for-override-test",
        );
        CodeSageServer::enforce_test_override_freshness(&db, Some(&expected))
            .expect("unattested table must not fail the debug-only override");

        db.record_semantic_fingerprint("stale-setup-fingerprint")
            .unwrap();
        let err = CodeSageServer::enforce_test_override_freshness(&db, Some(&expected))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("different setup") && err.contains("codesage index --full"),
            "stale table must name the repair: {err}"
        );

        db.record_semantic_fingerprint(expected.as_str()).unwrap();
        CodeSageServer::enforce_test_override_freshness(&db, Some(&expected))
            .expect("current table must pass the override gate");
    }
}
