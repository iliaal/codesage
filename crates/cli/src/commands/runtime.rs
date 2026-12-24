//! Runtime and integration commands: `mcp`, `daemon`, `watch`, `install`,
//! `uninstall`, `init`.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use codesage_embed::model::Embedder;

use crate::{
    PROJECT_DIR, daemon, db_path, find_project_root, find_project_root_opt, get_exclude_patterns,
    installer, load_project_config, mcp, statewatcher,
};

pub(crate) fn cmd_mcp(
    direct: bool,
    runtime_dir: Option<PathBuf>,
    project: Option<PathBuf>,
) -> Result<()> {
    // Canonicalize the default project to an absolute path so injected
    // tool-call args resolve regardless of the agent's cwd.
    let default_project = match project {
        Some(p) => {
            let canon = std::fs::canonicalize(&p)
                .with_context(|| format!("resolving --project path {}", p.display()))?;
            Some(
                canon
                    .to_str()
                    .with_context(|| {
                        format!("--project path is not valid UTF-8: {}", canon.display())
                    })?
                    .to_owned(),
            )
        }
        None => None,
    };
    let rt = tokio::runtime::Runtime::new()?;
    if direct {
        rt.block_on(mcp::run_mcp_server(default_project))
    } else {
        rt.block_on(daemon::run_mcp_shim(runtime_dir, default_project))
    }
}

pub(crate) fn cmd_daemon(runtime_dir: Option<PathBuf>) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(daemon::run_daemon(runtime_dir))
}

pub(crate) fn cmd_daemon_ensure(runtime_dir: Option<PathBuf>) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(daemon::run_daemon_ensure(runtime_dir))
}

pub(crate) fn cmd_daemon_status(runtime_dir: Option<PathBuf>) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(daemon::run_daemon_status(runtime_dir))
}

pub(crate) fn cmd_daemon_stop(runtime_dir: Option<PathBuf>) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(daemon::run_daemon_stop(runtime_dir))
}

pub(crate) fn cmd_daemon_stats(
    runtime_dir: Option<PathBuf>,
    json: bool,
    recent: usize,
) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(daemon::run_daemon_stats(runtime_dir, json, recent))
}

fn resolve_install_targets(target: &str) -> Result<Vec<Box<dyn installer::AgentTarget>>> {
    if target == "all" {
        return Ok(installer::all_targets());
    }
    match installer::target_by_id(target) {
        Some(t) => Ok(vec![t]),
        None => {
            let ids: Vec<&str> = installer::all_targets().iter().map(|t| t.id()).collect();
            bail!(
                "unknown agent '{target}'. Known: {}, or 'all'",
                ids.join(", ")
            );
        }
    }
}

fn home_dir() -> Result<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("$HOME is not set; cannot resolve agent config paths"))
}

fn canonical_project_utf8() -> Result<(PathBuf, String)> {
    let root = find_project_root()?;
    let canon = std::fs::canonicalize(&root).unwrap_or(root);
    let utf8 = canon
        .to_str()
        .with_context(|| format!("project path is not valid UTF-8: {}", canon.display()))?
        .to_owned();
    Ok((canon, utf8))
}

/// Global registration can omit a project; local registration requires an onboarded root.
fn resolve_install_project(global: bool) -> Result<(Option<PathBuf>, Option<String>)> {
    if !global {
        return canonical_project_utf8().map(|(p, s)| (Some(p), Some(s)));
    }
    let Some(root) = find_project_root_opt() else {
        return Ok((None, None));
    };
    let canon = std::fs::canonicalize(&root).unwrap_or(root);
    let utf8 = canon
        .to_str()
        .with_context(|| format!("project path is not valid UTF-8: {}", canon.display()))?
        .to_owned();
    Ok((Some(canon), Some(utf8)))
}

pub(crate) fn cmd_install(target: &str, global: bool) -> Result<()> {
    let (project, project_utf8) = resolve_install_project(global)?;
    let home = home_dir()?;
    let targets = resolve_install_targets(target)?;
    let ctx = installer::InstallCtx {
        home: &home,
        project: project.as_deref(),
        project_utf8: project_utf8.as_deref(),
        global,
    };
    for t in &targets {
        let path = t.config_path(&ctx);
        match t.install(&ctx)? {
            installer::InstallOutcome::Wrote => {
                println!("registered {} → {}", t.display_name(), path.display());
            }
            installer::InstallOutcome::Unchanged => {
                println!(
                    "{} already up to date ({})",
                    t.display_name(),
                    path.display()
                );
            }
        }
    }
    match &project {
        Some(p) => println!(
            "\nCodeSage MCP server registered for project: {}",
            p.display()
        ),
        None => println!(
            "\nCodeSage MCP server registered globally with no project default \
             (outside any onboarded project); pass a project per call or run inside one"
        ),
    }
    Ok(())
}

pub(crate) fn cmd_uninstall(target: &str, global: bool) -> Result<()> {
    let (project, project_utf8) = resolve_install_project(global)?;
    let home = home_dir()?;
    let targets = resolve_install_targets(target)?;
    let ctx = installer::InstallCtx {
        home: &home,
        project: project.as_deref(),
        project_utf8: project_utf8.as_deref(),
        global,
    };
    for t in &targets {
        let path = t.config_path(&ctx);
        match t.uninstall(&ctx)? {
            installer::UninstallOutcome::Removed => {
                println!("removed {} ({})", t.display_name(), path.display());
            }
            installer::UninstallOutcome::NotConfigured => {
                println!("{} was not configured", t.display_name());
            }
        }
    }
    Ok(())
}

/// Directories under `$HOME` that hold credentials or key material. Indexing
/// one would embed secrets into a same-UID-readable index, so `init` refuses
/// them without `--force`.
const SENSITIVE_HOME_DIRS: &[&str] = &[
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".docker",
    ".password-store",
];

/// Canonicalize both sides to catch symlinked sensitive roots. `--force` intentionally bypasses this guard.
fn init_root_refusal(cwd: &std::path::Path) -> Option<String> {
    let cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
    if cwd.parent().is_none() {
        return Some("the filesystem root".to_string());
    }
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(std::path::PathBuf::from)?;
    let home = home.canonicalize().unwrap_or(home);
    if cwd == home {
        return Some("your home directory".to_string());
    }
    for dir in SENSITIVE_HOME_DIRS {
        let sensitive = home.join(dir);
        let sensitive = sensitive.canonicalize().unwrap_or(sensitive);
        if cwd.starts_with(&sensitive) {
            return Some(format!("~/{dir}, which holds credentials"));
        }
    }
    None
}

pub(crate) fn cmd_init(force: bool) -> Result<()> {
    let cwd = std::env::current_dir()?;

    if let Some(reason) = init_root_refusal(&cwd) {
        if force {
            eprintln!("warning: initializing in {reason} (--force)");
        } else {
            bail!(
                "refusing to initialize in {reason}: indexing here would embed \
                 everything readable below it into a queryable index. Run from \
                 the project root instead, or pass --force to override."
            );
        }
    }

    let project_dir = cwd.join(PROJECT_DIR);

    match std::fs::symlink_metadata(&project_dir) {
        Ok(meta) if meta.is_dir() => {
            println!("Already initialized in {}", cwd.display());
            return Ok(());
        }
        Ok(_) => {
            bail!("{} exists but is not a directory", project_dir.display());
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err).with_context(|| format!("stat {}", project_dir.display())),
    }

    let embedder = codesage_embed::model::init_embedder()?;
    std::fs::create_dir_all(&project_dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        std::fs::set_permissions(&project_dir, std::fs::Permissions::from_mode(0o700))?;
    }

    let dir_name = cwd
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "project".to_string());

    let reranker = codesage_embed::model::default_reranker();
    let portable = codesage_embed::model::CODESAGE_RERANKER_HEADER_MODEL;
    let device_note = if reranker == portable {
        String::new()
    } else {
        format!(
            "# This reranker needs device = \"gpu\". For other devices use:\n# reranker = \"{portable}\"\n"
        )
    };
    std::fs::write(
        project_dir.join("config.toml"),
        format!(
            "[project]\nname = {}\n\n\
             [embedding]\nmodel = \"{}\"\ndevice = \"gpu\"\nreranker = \"{}\"\n{}\
             # Optional. Defaults to 64 on non-Apple targets and 10 on Apple targets.\n\
             # batch_size = 64\n\n\
             [index]\n\
             # Built-in defaults always apply (vendored deps, build outputs, lock files,\n\
             # caches, IDE state). Test files are indexed structurally and semantically,\n\
             # then demoted at search time. See DEFAULT_EXCLUDE_PATTERNS in\n\
             # crates/parser/src/discover.rs. Patterns listed here ADD to the defaults.\n\
             exclude_patterns = []\n",
            toml_basic_string(&dir_name),
            embedder,
            reranker,
            device_note,
        ),
    )?;

    // A committed .codesage/.gitignore protects teammates who did not run init themselves.
    std::fs::write(
        project_dir.join(".gitignore"),
        "# CodeSage local index and session state — not for version control.\n*\n!.gitignore\n",
    )?;

    println!("Initialized CodeSage in {}", cwd.display());
    Ok(())
}

fn toml_basic_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch <= '\u{1f}' || ch == '\u{7f}' => {
                use std::fmt::Write as _;
                write!(out, "\\u{:04X}", ch as u32).expect("writing to String cannot fail");
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn resolve_watch_root(project: Option<PathBuf>) -> Result<PathBuf> {
    match project {
        Some(p) => std::fs::canonicalize(&p)
            .with_context(|| format!("resolving project path {}", p.display())),
        None => find_project_root(),
    }
}

/// Identity of a foreground watch embedder session: invalidating when either
/// authorization policy or resolved model artifact bytes/location change.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ForegroundSessionKey {
    cache_key: String,
    artifact_digest: String,
}

fn foreground_embedder_key(
    root: &std::path::Path,
    cfg: &codesage_embed::config::EmbeddingConfig,
) -> Result<ForegroundSessionKey> {
    codesage_embed::model::ModelAuthorization::for_project(root).scope(|| {
        let policy = codesage_embed::model::ModelAuthorization::current().pool_key(&cfg.model)?;
        codesage_embed::config::validate_device(&cfg.device)?;
        if let Some(artifact_digest) =
            codesage_embed::model::pinned_model_artifact_digest(&cfg.model, &cfg.device)?
        {
            return Ok(ForegroundSessionKey {
                cache_key: format!("{policy}|{artifact_digest}"),
                artifact_digest,
            });
        }
        // For unpinned bypasses, prefer `cached_model_artifacts` (fresh `refs/main`
        // read, matching `resolve_semantic_fingerprint`) before falling back to
        // `resolve_model_artifacts`, so advancing an unpinned HF ref invalidates
        // the cached foreground session.
        let artifacts = if let Some(artifacts) =
            codesage_embed::model::cached_model_artifacts(&cfg.model, &cfg.device)
        {
            artifacts
        } else {
            codesage_embed::model::resolve_model_artifacts(&cfg.model, &cfg.device)
                .with_context(|| format!("resolving model files for {:?}", cfg.model))?
        };
        let artifact_digest = codesage_embed::fingerprint::model_artifact_digest(&artifacts)?;
        let stat_key = artifacts.stat_key().unwrap_or_default();
        Ok(ForegroundSessionKey {
            cache_key: format!("{policy}|{artifact_digest}|{stat_key}"),
            artifact_digest,
        })
    })
}

type ForegroundEmbedderProvider<T> = std::sync::Arc<
    dyn Fn() -> Result<(std::sync::Arc<crate::shared_model::FairMutex<T>>, String)> + Send + Sync,
>;

/// Memoize a private embedder across debounced foreground watch passes,
/// invalidating and reloading whenever authorization, artifact digest, or the
/// verified-read `SessionReuseBaseline` no longer matches disk, and binding the
/// returned handle to the artifact digest captured at load.
fn foreground_embedder_provider<T, K, F>(resolve_key: K, load: F) -> ForegroundEmbedderProvider<T>
where
    T: Send + 'static,
    K: Fn() -> Result<ForegroundSessionKey> + Send + Sync + 'static,
    F: Fn(
            &str,
        ) -> Result<(
            T,
            String,
            Option<codesage_embed::model::SessionReuseBaseline>,
        )> + Send
        + Sync
        + 'static,
{
    type Slot<T> = Option<(
        ForegroundSessionKey,
        Option<codesage_embed::model::SessionReuseBaseline>,
        std::sync::Arc<crate::shared_model::FairMutex<T>>,
        String,
    )>;
    let cached: std::sync::Arc<parking_lot::Mutex<Slot<T>>> =
        std::sync::Arc::new(parking_lot::Mutex::new(None));
    std::sync::Arc::new(move || {
        let mut slot = cached.lock();
        if let Err(err) = codesage_embed::model::ensure_ort_runtime_unpoisoned() {
            *slot = None;
            return Err(err);
        }
        let key = match resolve_key() {
            Ok(key) => key,
            Err(err) => {
                // Evict any cached session when authorization or artifact resolution fails.
                *slot = None;
                return Err(err);
            }
        };
        if let Some((cached_key, baseline, existing, loaded_digest)) = slot.as_ref()
            && *cached_key == key
            && baseline
                .as_ref()
                .is_none_or(codesage_embed::model::SessionReuseBaseline::still_matches)
        {
            return Ok((std::sync::Arc::clone(existing), loaded_digest.clone()));
        }
        // Drop any stale session before loading the replacement.
        *slot = None;
        let (model, loaded_digest, baseline) = load(&key.artifact_digest)?;
        let created = std::sync::Arc::new(crate::shared_model::FairMutex::new(model));
        *slot = Some((
            key,
            baseline,
            std::sync::Arc::clone(&created),
            loaded_digest.clone(),
        ));
        Ok((created, loaded_digest))
    })
}

pub(crate) fn cmd_watch_run(project: Option<PathBuf>, debounce_ms: Option<u64>) -> Result<()> {
    let root = resolve_watch_root(project)?;
    let config = load_project_config(&root)?;
    let excludes = get_exclude_patterns(&config);
    let emb_config = config.embedding.clone().unwrap_or_default();
    let debounce = match debounce_ms {
        Some(ms) => {
            let floored = statewatcher::floor_debounce_ms(ms);
            if floored != ms {
                eprintln!(
                    "warning: --reindex-debounce {ms}ms is below the {}ms floor; using {floored}ms",
                    statewatcher::MIN_DEBOUNCE_MS,
                );
            }
            floored
        }
        None => statewatcher::resolve_debounce_ms(),
    };

    // Foreground watch overrides a prior stop; failure to clear the marker must abort startup.
    clear_watch_disabled_marker(&root)?;

    let shutdown = statewatcher::register_shutdown_flag();

    let embedder: Option<statewatcher::EmbedderProvider> = if emb_config.model.is_empty() {
        None
    } else {
        let key_root = root.clone();
        let key_cfg = emb_config.clone();
        let load_root = root.clone();
        let load_cfg = emb_config.clone();
        let memo = foreground_embedder_provider(
            move || foreground_embedder_key(&key_root, &key_cfg),
            move |expected_digest| {
                codesage_embed::model::ModelAuthorization::for_project(&load_root).scope(|| {
                    let embedder = Embedder::new(&load_cfg)?;
                    let loaded_digest = embedder.loaded_artifact_digest().to_string();
                    if embedder.execution_provider()
                        == codesage_embed::fingerprint::configured_execution_provider(
                            &load_cfg.device,
                        )
                    {
                        anyhow::ensure!(
                            loaded_digest == expected_digest,
                            "model artifacts changed while loading foreground watch embedder \
                             (expected {expected_digest}, loaded {loaded_digest})"
                        );
                    }
                    let baseline = embedder.reuse_baseline();
                    Ok((embedder, loaded_digest, Some(baseline)))
                })
            },
        );
        Some(std::sync::Arc::new(move || {
            let (model, artifact_digest) = memo()?;
            Ok(statewatcher::ProvidedEmbedder {
                model,
                artifact_digest,
            })
        }))
    };

    let watcher_config = statewatcher::StateWatcherConfig {
        project_root: root.clone(),
        db_path: db_path(&root),
        embed_config: emb_config,
        exclude_patterns: excludes,
        debounce_ms: debounce,
        // Foreground watchers run until Ctrl-C; no idle self-exit.
        idle_timeout: std::time::Duration::ZERO,
        mode: statewatcher::WatcherMode::Foreground,
        embedder,
        shutdown,
        backpressure: true,
    };

    eprintln!(
        "Watching {} for file changes (debounce: {}ms). Ctrl-C to stop.",
        root.display(),
        debounce
    );
    statewatcher::run_statewatcher(watcher_config)
}

/// Remove unconditionally: exists() misses dangling symlinks that would block later stop commands.
fn clear_watch_disabled_marker(root: &std::path::Path) -> Result<()> {
    let marker = statewatcher::watch_disabled_path(root);
    match crate::fsguard::remove_state_file(&marker) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => {
            Err(anyhow::Error::from(e)).with_context(|| format!("removing {}", marker.display()))
        }
    }
}

pub(crate) fn cmd_watch_status(project: Option<PathBuf>, json: bool) -> Result<()> {
    let root = resolve_watch_root(project)?;
    let status = statewatcher::read_status(&root);
    let disabled = statewatcher::watch_disabled_marker_present(&root);

    if json {
        let obj = serde_json::json!({
            "project": root.display().to_string(),
            "active": status.is_some(),
            "disabled": disabled,
            "status": status,
        });
        println!("{}", serde_json::to_string_pretty(&obj)?);
    } else {
        match status {
            Some(s) => {
                let parked_note = match s.stale_parked {
                    0 => String::new(),
                    1 => ", 1 path parked after repeated failures".to_string(),
                    n => format!(", {n} paths parked after repeated failures"),
                };
                let reconciliation_note = if s.reconciliation_parked {
                    ", watch coverage/index reconciliation incomplete; retry parked for up to 30 minutes"
                } else if s.reconciliation_pending {
                    ", watch coverage/index reconciliation pending"
                } else {
                    ""
                };
                println!(
                    "watcher active for {} (mode: {:?}, pid: {}{parked_note}{reconciliation_note})",
                    root.display(),
                    s.mode,
                    s.pid
                );
            }
            None => println!(
                "watcher not active for {}{}",
                root.display(),
                if disabled { " (disabled)" } else { "" }
            ),
        }
    }
    Ok(())
}

pub(crate) fn cmd_watch_stop(project: Option<PathBuf>) -> Result<()> {
    let root = resolve_watch_root(project)?;
    // The marker both stops any running watcher (its loop polls for it) and
    // suppresses auto-restart on the next tool call.
    let marker = statewatcher::watch_disabled_path(&root);
    // Repository-controlled marker paths must not redirect truncation through a symlink.
    crate::fsguard::create_no_follow(&marker)
        .with_context(|| format!("writing {}", marker.display()))?;
    println!("watcher stopped and disabled for {}", root.display());
    Ok(())
}

pub(crate) fn cmd_watch_start(project: Option<PathBuf>) -> Result<()> {
    let root = resolve_watch_root(project)?;
    clear_watch_disabled_marker(&root)?;
    println!(
        "watcher enabled for {}; the daemon starts it on the next tool call, \
         or run `codesage watch run` for a foreground instance",
        root.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toml_basic_string_escapes_project_names() {
        assert_eq!(toml_basic_string("plain"), "\"plain\"");
        assert_eq!(
            toml_basic_string("quote\"and\\slash"),
            "\"quote\\\"and\\\\slash\""
        );
        assert_eq!(toml_basic_string("line\nfeed"), "\"line\\nfeed\"");
        assert_eq!(toml_basic_string("del\u{7f}"), "\"del\\u007F\"");
    }

    #[test]
    fn init_refuses_dangerous_roots() {
        assert!(init_root_refusal(std::path::Path::new("/")).is_some());
        if let Some(home) = std::env::var_os("HOME").map(std::path::PathBuf::from) {
            assert!(init_root_refusal(&home).is_some());
            assert!(init_root_refusal(&home.join(".ssh")).is_some());
            assert!(init_root_refusal(&home.join(".aws/config-dir")).is_some());
            assert!(init_root_refusal(&home.join("projects/app")).is_none());
            assert!(init_root_refusal(&home.join(".sshfs")).is_none());
        }
        assert!(init_root_refusal(std::path::Path::new("/tmp/some/project")).is_none());
    }

    #[test]
    fn foreground_embedder_provider_reuses_single_loaded_instance() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let key_state: Arc<
            parking_lot::Mutex<std::result::Result<ForegroundSessionKey, &'static str>>,
        > = Arc::new(parking_lot::Mutex::new(Ok(ForegroundSessionKey {
            cache_key: "policy-a|digest-v1|stat-1".to_string(),
            artifact_digest: "digest-v1".to_string(),
        })));
        let loads = Arc::new(AtomicUsize::new(0));

        let key_for_fn = Arc::clone(&key_state);
        let loads_for_factory = Arc::clone(&loads);
        let provider = foreground_embedder_provider(
            move || {
                key_for_fn
                    .lock()
                    .clone()
                    .map_err(|msg| anyhow::anyhow!("{msg}"))
            },
            move |digest| {
                let n = loads_for_factory.fetch_add(1, Ordering::SeqCst);
                Ok(((n + 100, digest.to_string()), digest.to_string(), None))
            },
        );

        let (first, d1) = provider().unwrap();
        let (second, d2) = provider().unwrap();
        assert_eq!(
            loads.load(Ordering::SeqCst),
            1,
            "foreground watch must initialize its embedder once when artifact identity is unchanged"
        );
        assert!(
            Arc::ptr_eq(&first, &second),
            "subsequent passes with identical key must receive the memoized embedder"
        );
        assert_eq!(d1, "digest-v1");
        assert_eq!(d2, "digest-v1");
        assert_eq!(*first.lock(), (100, "digest-v1".to_string()));

        // Changing the cached revision / artifact digest invalidates and reloads a fresh session.
        *key_state.lock() = Ok(ForegroundSessionKey {
            cache_key: "policy-a|digest-v2|stat-2".to_string(),
            artifact_digest: "digest-v2".to_string(),
        });
        let (reloaded, d3) = provider().unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert!(
            !Arc::ptr_eq(&first, &reloaded),
            "artifact revision change must evict the stale session and reload"
        );
        assert_eq!(d3, "digest-v2");
        assert_eq!(*reloaded.lock(), (101, "digest-v2".to_string()));

        // Authorization / artifact resolution failure must evict the cached session rather than
        // returning a stale handle, and recovery must reload cleanly.
        *key_state.lock() = Err("model authorization revoked");
        assert!(provider().is_err());
        *key_state.lock() = Ok(ForegroundSessionKey {
            cache_key: "policy-a|digest-v2|stat-2".to_string(),
            artifact_digest: "digest-v2".to_string(),
        });
        let (after_revoke, _) = provider().unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 3);
        assert!(!Arc::ptr_eq(&reloaded, &after_revoke));

        // A transient load failure must remain retryable until a load succeeds.
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_for_factory = Arc::clone(&attempts);
        let retry_provider = foreground_embedder_provider(
            || {
                Ok(ForegroundSessionKey {
                    cache_key: "policy|digest|stat".to_string(),
                    artifact_digest: "digest".to_string(),
                })
            },
            move |digest| {
                let attempt = attempts_for_factory.fetch_add(1, Ordering::SeqCst);
                if attempt == 0 {
                    anyhow::bail!("transient load error");
                }
                Ok((attempt, digest.to_string(), None))
            },
        );
        assert!(retry_provider().is_err());
        let (recovered, _) = retry_provider().unwrap();
        let (reused, _) = retry_provider().unwrap();
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert!(Arc::ptr_eq(&recovered, &reused));
        assert_eq!(*recovered.lock(), 1);
    }

    #[test]
    fn foreground_embedder_provider_stores_and_returns_actual_loaded_digest() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let loads = Arc::new(AtomicUsize::new(0));
        let loads_for_factory = Arc::clone(&loads);
        // Simulate CUDA-to-CPU fallback: the key hashes the configured CUDA graph
        // while the loader opens and digests the portable CPU graph instead.
        let provider = foreground_embedder_provider(
            || {
                Ok(ForegroundSessionKey {
                    cache_key: "pinned|cuda-graph-digest|stat-1".to_string(),
                    artifact_digest: "cuda-graph-digest".to_string(),
                })
            },
            move |_expected| {
                let n = loads_for_factory.fetch_add(1, Ordering::SeqCst);
                Ok((n, "cpu-fallback-digest".to_string(), None))
            },
        );

        let (cold, cold_digest) = provider().unwrap();
        let (warm, warm_digest) = provider().unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(&cold, &warm));
        assert_eq!(
            cold_digest, "cpu-fallback-digest",
            "cold load must return the session's actual loaded digest, not the key's pre-load digest"
        );
        assert_eq!(
            warm_digest, "cpu-fallback-digest",
            "warm cache hits must keep returning the stored actual loaded digest"
        );
    }

    #[cfg(unix)]
    #[test]
    fn foreground_embedder_key_and_provider_invalidate_when_unpinned_hf_ref_advances() {
        const CHILD: &str = "CODESAGE_TEST_FG_WATCH_REF_ADVANCE_CHILD";
        const MODEL: &str = "custom/watch-ref-advance";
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
            let fake_ort = scratch.path().join("libonnxruntime.so");
            std::fs::write(&fake_ort, b"fake-ort-dylib").unwrap();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "commands::runtime::tests::foreground_embedder_key_and_provider_invalidate_when_unpinned_hf_ref_advances",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("CODESAGE_ALLOW_ANY_MODEL", "1")
                .env("HF_HOME", &hf_home)
                .env("XDG_CONFIG_HOME", &xdg)
                .env("ORT_DYLIB_PATH", &fake_ort)
                .env("FG_WATCH_PROJECT", &canonical_project)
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

        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        const COMMIT_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const COMMIT_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let project = PathBuf::from(std::env::var_os("FG_WATCH_PROJECT").unwrap());
        let hf_home = PathBuf::from(std::env::var_os("HF_HOME").unwrap());
        let repo_dir = hf_home
            .join("hub")
            .join(format!("models--{}", MODEL.replace('/', "--")));
        let refs_dir = repo_dir.join("refs");
        let snap_a = repo_dir.join(format!("snapshots/{COMMIT_A}"));
        let snap_b = repo_dir.join(format!("snapshots/{COMMIT_B}"));
        std::fs::create_dir_all(&refs_dir).unwrap();
        std::fs::create_dir_all(snap_a.join("onnx")).unwrap();
        std::fs::create_dir_all(snap_b.join("onnx")).unwrap();
        std::fs::write(snap_a.join("tokenizer.json"), b"{\"rev\":\"a\"}").unwrap();
        std::fs::write(snap_a.join("onnx/model.onnx"), b"onnx-graph-a").unwrap();
        std::fs::write(snap_b.join("tokenizer.json"), b"{\"rev\":\"b\"}").unwrap();
        std::fs::write(snap_b.join("onnx/model.onnx"), b"onnx-graph-b-longer").unwrap();
        std::fs::write(refs_dir.join("main"), COMMIT_A).unwrap();

        let cfg = codesage_embed::config::EmbeddingConfig {
            model: MODEL.to_string(),
            device: "cpu".to_string(),
            ..Default::default()
        };
        let loads = Arc::new(AtomicUsize::new(0));
        let loads_for_factory = Arc::clone(&loads);
        let key_project = project.clone();
        let key_cfg = cfg.clone();
        let provider = foreground_embedder_provider(
            move || foreground_embedder_key(&key_project, &key_cfg),
            move |digest| {
                let n = loads_for_factory.fetch_add(1, Ordering::SeqCst);
                Ok(((n, digest.to_string()), digest.to_string(), None))
            },
        );

        let (first, digest_a) = provider().unwrap();
        let (reused, digest_a2) = provider().unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(&first, &reused));
        assert_eq!(digest_a, digest_a2);

        // Advance `refs/main` from COMMIT_A to COMMIT_B while BOTH snapshots remain on disk.
        std::fs::write(refs_dir.join("main"), COMMIT_B).unwrap();
        assert!(snap_a.join("onnx/model.onnx").is_file());
        assert!(snap_b.join("onnx/model.onnx").is_file());

        let (second, digest_b) = provider().unwrap();
        assert_eq!(
            loads.load(Ordering::SeqCst),
            2,
            "advancing unpinned refs/main with snapshot A still present must invalidate and reload"
        );
        assert!(!Arc::ptr_eq(&first, &second));
        assert_ne!(digest_a, digest_b);
    }

    #[cfg(unix)]
    #[test]
    fn foreground_embedder_key_skips_unreadable_pinned_cache_so_loader_can_repair() {
        const CHILD: &str = "CODESAGE_TEST_FG_WATCH_PINNED_UNREADABLE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let scratch = tempfile::tempdir().unwrap();
            let project = scratch.path().join("project");
            let hf_home = scratch.path().join("hf");
            std::fs::create_dir_all(project.join(".codesage")).unwrap();
            let fake_ort = scratch.path().join("libonnxruntime.so");
            std::fs::write(&fake_ort, b"fake-ort-dylib").unwrap();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "commands::runtime::tests::foreground_embedder_key_skips_unreadable_pinned_cache_so_loader_can_repair",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("HF_HOME", &hf_home)
                .env("ORT_DYLIB_PATH", &fake_ort)
                .env("FG_WATCH_PROJECT", project.canonicalize().unwrap())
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

        let project = PathBuf::from(std::env::var_os("FG_WATCH_PROJECT").unwrap());
        let hf_home = PathBuf::from(std::env::var_os("HF_HOME").unwrap());
        let snap = hf_home.join(
            "hub/models--IA0x00--all-MiniLM-L6-v2-codesage/snapshots/292b973de823b96bb970cd40b233c8075427110d",
        );
        std::fs::create_dir_all(snap.join("onnx")).unwrap();
        let bad_onnx = snap.join("onnx/model.onnx");
        std::fs::write(snap.join("tokenizer.json"), b"bad-tok").unwrap();
        std::fs::write(&bad_onnx, b"unreadable-onnx").unwrap();
        std::fs::set_permissions(&bad_onnx, std::fs::Permissions::from_mode(0o000)).unwrap();

        let cfg = codesage_embed::config::EmbeddingConfig {
            model: "sentence-transformers/all-MiniLM-L6-v2".to_string(),
            device: "cpu".to_string(),
            ..Default::default()
        };
        let key = foreground_embedder_key(&project, &cfg)
            .expect("pinned foreground key must not fail on unreadable cached weights");
        let expected = codesage_embed::model::ModelAuthorization::for_project(&project)
            .scope(|| codesage_embed::model::pinned_model_artifact_digest(&cfg.model, &cfg.device))
            .unwrap()
            .expect("pinned allowlisted model must yield canonical pinned digest");
        assert_eq!(key.artifact_digest, expected);
        assert_eq!(key.cache_key, format!("pinned|{expected}"));

        // Exercise foreground memoization: verified-read baseline lets untouched
        // repaired sessions warm-hit, while adjacent `onnx/model.onnx_data`,
        // post-load weight replacement, and `chmod 000` invalidate the memo.
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let loads = Arc::new(AtomicUsize::new(0));
        let loads_cb = Arc::clone(&loads);
        let key_project = project.clone();
        let key_cfg = cfg.clone();
        let load_project = project.clone();
        let load_cfg = cfg.clone();
        let bad_onnx_cb = bad_onnx.clone();
        let stray_sidecar = snap.join("onnx/model.onnx_data");
        let stray_sidecar_cb = stray_sidecar.clone();
        let provider = foreground_embedder_provider(
            move || foreground_embedder_key(&key_project, &key_cfg),
            move |digest| {
                let n = loads_cb.fetch_add(1, Ordering::SeqCst) + 1;
                let _ = std::fs::remove_file(&stray_sidecar_cb);
                std::fs::set_permissions(&bad_onnx_cb, std::fs::Permissions::from_mode(0o644))
                    .unwrap();
                std::fs::write(&bad_onnx_cb, format!("repaired-v{n}")).unwrap();
                let baseline = codesage_embed::model::ModelAuthorization::for_project(
                    &load_project,
                )
                .scope(|| {
                    let arts = codesage_embed::model::cached_model_artifacts(
                        &load_cfg.model,
                        &load_cfg.device,
                    )
                    .expect("cached pinned artifacts must resolve");
                    codesage_embed::model::SessionReuseBaseline::from_artifacts(arts)
                });
                Ok((n, digest.to_string(), Some(baseline)))
            },
        );
        let (first, d1) = provider().unwrap();
        let (warm, d2) = provider().unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(&first, &warm));
        assert_eq!(d1, expected);
        assert_eq!(d2, expected);

        // Adding adjacent `onnx/model.onnx_data` must invalidate the warm foreground memo.
        std::fs::write(&stray_sidecar, b"stray-sidecar").unwrap();
        let (after_sidecar, _) = provider().unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert!(!Arc::ptr_eq(&first, &after_sidecar));

        // Post-load weight replacement must invalidate the warm foreground memo.
        std::fs::write(&bad_onnx, b"damaged-post-load-weights-longer").unwrap();
        let (reloaded, d3) = provider().unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 3);
        assert!(!Arc::ptr_eq(&after_sidecar, &reloaded));
        assert_eq!(d3, expected);

        // Post-load `chmod 000` must also invalidate the warm foreground memo.
        std::fs::set_permissions(&bad_onnx, std::fs::Permissions::from_mode(0o000)).unwrap();
        let reloaded2 = provider();
        let _ = std::fs::set_permissions(&bad_onnx, std::fs::Permissions::from_mode(0o644));
        let (reloaded2, _) = reloaded2.unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 4);
        assert!(!Arc::ptr_eq(&reloaded, &reloaded2));
    }
}
