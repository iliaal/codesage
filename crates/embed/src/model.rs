use std::collections::HashMap;
use std::ffi::OsStr;
use std::io::Read;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
#[cfg(not(target_vendor = "apple"))]
use std::sync::LazyLock;
#[cfg(feature = "cuda")]
use std::sync::Once;
use std::sync::{Arc, Mutex, OnceLock, PoisonError, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use crate::hf_cache::{Cache, Repo};
use crate::hf_client::Pin;
use anyhow::{Context, Result, ensure};
use ort::environment::Environment;
use ort::session::{Session, builder::GraphOptimizationLevel};
pub use tokenizers::{Encoding, Tokenizer};

use crate::config::{EmbeddingConfig, MAX_SEQ_LENGTH, PoolingStrategy, wants_coreml, wants_cuda};

#[cfg(not(target_vendor = "apple"))]
#[derive(Clone, Debug, PartialEq, Eq)]
enum SelectedOrtDylib {
    Path(PathBuf),
    UnlocatedBareSoname(PathBuf),
    Unset,
}

#[cfg(not(target_vendor = "apple"))]
static ORT_DYLIB: LazyLock<SelectedOrtDylib> = LazyLock::new(|| match ort_dylib_path_from_env() {
    SelectedOrtDylib::Unset => {
        discover_ort_dylib().map_or(SelectedOrtDylib::Unset, SelectedOrtDylib::Path)
    }
    selected => selected,
});
#[cfg(feature = "cuda")]
static CUDA_PRELOAD: Once = Once::new();
/// Fallback preload set, used only when the ONNX Runtime CUDA provider next to
/// the selected runtime is absent or unparseable: the CUDA 12 sonames pip's
/// `onnxruntime-gpu` 1.24 provider links against. ort's `ep::cuda::CUDA_DYLIBS`
/// follows the CUDA major of ort's own prebuilt binaries (CUDA 13 since rc.14),
/// not the runtime this crate loads.
#[cfg(feature = "cuda")]
const CUDA_DYLIBS: &[&str] = &[
    "libcudart.so.12",
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libnvrtc.so.12",
    "libcurand.so.10",
    "libcufft.so.11",
];
static ORT_ENVIRONMENT: Mutex<Option<Environment>> = Mutex::new(None);

pub(crate) fn public_nvidia_lib_dirs() -> Vec<PathBuf> {
    discover_nvidia_lib_dirs().clone()
}

/// Where ONNX Runtime and NVIDIA CUDA libraries live on this machine. Resolved once,
/// lazily, via: `CODESAGE_NVIDIA_LIBS` env var → pip site-packages probe → standard
/// system paths. Returns an empty Vec if nothing is found; callers must handle that.
fn discover_nvidia_lib_dirs() -> &'static Vec<PathBuf> {
    static CACHE: OnceLock<Vec<PathBuf>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut roots: Vec<PathBuf> = Vec::new();

        if let Ok(explicit) = std::env::var("CODESAGE_NVIDIA_LIBS")
            && !explicit.is_empty()
        {
            roots.push(PathBuf::from(explicit));
        }

        roots.extend(
            probe_python_site_packages()
                .into_iter()
                .map(|p| p.join("nvidia")),
        );

        for sys in [
            "/usr/lib/x86_64-linux-gnu/nvidia",
            "/usr/local/lib/nvidia",
            "/opt/nvidia",
        ] {
            roots.push(PathBuf::from(sys));
        }

        collect_nvidia_lib_dirs(&roots)
    })
}

pub(crate) fn collect_nvidia_lib_dirs(roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut lib_dirs: Vec<PathBuf> = Vec::new();
    for root in roots {
        if !root.is_dir() {
            continue;
        }
        if looks_like_cuda_lib_dir(root) && !lib_dirs.contains(root) {
            lib_dirs.push(root.clone());
        }
        let root_lib = root.join("lib");
        if root_lib.is_dir() && !lib_dirs.contains(&root_lib) {
            lib_dirs.push(root_lib);
        }
        if let Ok(entries) = std::fs::read_dir(root) {
            let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            children.sort();
            for child in children {
                let lib_dir = child.join("lib");
                if lib_dir.is_dir() && !lib_dirs.contains(&lib_dir) {
                    lib_dirs.push(lib_dir);
                }
            }
        }
    }
    lib_dirs
}

fn looks_like_cuda_lib_dir(path: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(path) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry
            .file_name()
            .to_str()
            .is_some_and(is_cuda_shared_library_name)
    })
}

fn is_cuda_shared_library_name(name: &str) -> bool {
    [
        "libcuda.so",
        "libcudart.so",
        "libcublas.so",
        "libcudnn.so",
        "libcufft.so",
        "libcurand.so",
        "libnvrtc.so",
    ]
    .iter()
    .any(|prefix| name.starts_with(prefix))
}

/// Maximum time to wait for the Python site-packages probe before killing the
/// child and falling back. The probe runs inside `OnceLock::get_or_init`, so a
/// hung interpreter would block every thread waiting on `Embedder::new` /
/// `Reranker::new` indefinitely.
const PROBE_PYTHON_TIMEOUT: Duration = Duration::from_secs(10);
const HF_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(120);
/// Upper bound for `CODESAGE_HF_DOWNLOAD_TIMEOUT_SECS` (24 hours): prevents
/// overflowing `Instant::now() + timeout` on arbitrary `u64` inputs.
const MAX_HF_DOWNLOAD_TIMEOUT_SECS: u64 = 24 * 60 * 60;
const HF_DOWNLOAD_TIMEOUT_ENV: &str = "CODESAGE_HF_DOWNLOAD_TIMEOUT_SECS";

fn hf_download_timeout_from_env_value(value: Option<&str>) -> Result<Duration> {
    let Some(value) = value else {
        return Ok(HF_DOWNLOAD_TIMEOUT);
    };
    let value = value.trim();
    if value.is_empty() {
        return Ok(HF_DOWNLOAD_TIMEOUT);
    }
    let secs: u64 = value.parse().with_context(|| {
        format!("{HF_DOWNLOAD_TIMEOUT_ENV} must be a positive integer number of seconds")
    })?;
    if secs == 0 {
        anyhow::bail!("{HF_DOWNLOAD_TIMEOUT_ENV} must be greater than zero seconds");
    }
    if secs > MAX_HF_DOWNLOAD_TIMEOUT_SECS {
        anyhow::bail!(
            "{HF_DOWNLOAD_TIMEOUT_ENV} must be at most {MAX_HF_DOWNLOAD_TIMEOUT_SECS} seconds"
        );
    }
    let duration = Duration::from_secs(secs);
    ensure!(
        Instant::now().checked_add(duration).is_some(),
        "{HF_DOWNLOAD_TIMEOUT_ENV} ({secs}s) is not representable as an Instant deadline"
    );
    Ok(duration)
}

fn compute_hf_deadline(
    started: Instant,
    timeout: Duration,
    work_deadline: Option<Instant>,
) -> Result<(Instant, bool)> {
    match (started.checked_add(timeout), work_deadline) {
        (Some(hf_deadline), Some(wd)) if wd < hf_deadline => Ok((wd, true)),
        (Some(hf_deadline), _) => Ok((hf_deadline, false)),
        (None, Some(wd)) => Ok((wd, true)),
        (None, None) => anyhow::bail!(
            "HuggingFace download timeout ({}s) overflows Instant deadline",
            timeout.as_secs()
        ),
    }
}

fn hf_download_timeout() -> Duration {
    match hf_download_timeout_from_env_value(std::env::var(HF_DOWNLOAD_TIMEOUT_ENV).ok().as_deref())
    {
        Ok(timeout) => timeout,
        Err(e) => {
            tracing::warn!(
                error = %e,
                fallback_secs = HF_DOWNLOAD_TIMEOUT.as_secs(),
                "invalid HuggingFace download timeout; using default"
            );
            HF_DOWNLOAD_TIMEOUT
        }
    }
}

/// Runs `work` on a worker thread and waits at most [`hf_download_timeout`]
/// for its result. `action` names the operation in the timeout message
/// ("downloading onnx/model.onnx").
#[cfg(test)]
fn hf_with_deadline<T: Send + 'static>(
    action: &str,
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    hf_with_deadline_timeout(action, hf_download_timeout(), move |_| work())
}

fn hf_with_deadline_timeout<T: Send + 'static>(
    action: &str,
    timeout: Duration,
    work: impl FnOnce(Instant) -> Result<T> + Send + 'static,
) -> Result<T> {
    codesage_protocol::work::checkpoint()?;
    let control = codesage_protocol::work::current();
    let controlled = control.is_some();
    let lease = control.as_ref().and_then(|control| control.worker_lease());
    let started = Instant::now();
    let work_deadline = control
        .as_ref()
        .and_then(codesage_protocol::work::WorkControl::deadline);
    let (deadline, clamped_by_work) = compute_hf_deadline(started, timeout, work_deadline)?;
    let (tx, rx) = mpsc::sync_channel(1);

    thread::spawn(move || {
        let _lease = lease;
        let _scope = control.as_ref().map(|control| control.enter());
        let result: Result<T> = (|| {
            codesage_protocol::work::checkpoint()?;
            let result = work(deadline)?;
            codesage_protocol::work::checkpoint()?;
            Ok(result)
        })();
        let _ = tx.send(result);
    });

    loop {
        codesage_protocol::work::checkpoint()?;
        let remaining = timeout.saturating_sub(started.elapsed());
        let wait = if controlled {
            remaining.min(Duration::from_millis(25))
        } else {
            remaining
        };
        match rx.recv_timeout(wait) {
            Ok(Ok(value)) => {
                codesage_protocol::work::checkpoint()?;
                return Ok(value);
            }
            Ok(Err(error)) => {
                codesage_protocol::work::checkpoint()?;
                if error
                    .chain()
                    .any(|cause| cause.is::<crate::hf_client::HfTimeoutError>())
                {
                    if clamped_by_work {
                        if let Some(jitter) = deadline.checked_duration_since(Instant::now()) {
                            thread::sleep(jitter);
                        }
                        codesage_protocol::work::checkpoint()?;
                    }
                    anyhow::bail!(
                        "timed out after {}s {action} from HuggingFace; \
                         set {HF_DOWNLOAD_TIMEOUT_ENV} to adjust the limit",
                        timeout.as_secs()
                    );
                }
                return Err(error);
            }
            Err(mpsc::RecvTimeoutError::Timeout) if started.elapsed() < timeout => {}
            Err(mpsc::RecvTimeoutError::Timeout) => {
                anyhow::bail!(
                    "timed out after {}s {action} from HuggingFace; \
                     set {HF_DOWNLOAD_TIMEOUT_ENV} to adjust the limit",
                    timeout.as_secs()
                )
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                anyhow::bail!("HuggingFace worker exited before {action}")
            }
        }
    }
}

/// The HuggingFace client every download and file-list probe shares, built
/// from the same [`hf_cache_from_env`] root the cached-only probe
/// ([`cached_model_artifacts`]) consults. Unresolvable environments (neither
/// `HF_HOME` nor `HOME` set) are an error naming both variables, raised here
/// rather than as a worker-thread panic surfacing as a misleading
/// `RecvTimeoutError::Disconnected`.
fn hf_api_from_cache_opt(cache: Option<Cache>) -> Result<crate::hf_client::HfClient> {
    let Some(cache) = cache else {
        anyhow::bail!(
            "cannot resolve the HuggingFace cache directory: HF_HOME is unset and HOME is \
             unset or empty, so neither an explicit cache root nor the ~/.cache/huggingface \
             fallback resolves; set HF_HOME (or HOME) to a writable directory"
        );
    };
    crate::hf_client::HfClient::from_cache(cache)
}

#[cfg(test)]
fn hf_api() -> Result<crate::hf_client::HfClient> {
    hf_api_from_cache_opt(hf_cache_from_env())
}

fn hf_repo(model: String, revision: Option<String>) -> Repo {
    if let Some(revision) = revision {
        Repo::with_revision(model, revision)
    } else {
        Repo::model(model)
    }
}

fn hf_get_model_file(
    model: &str,
    revision: Option<&str>,
    artifact: &'static str,
) -> Result<PathBuf> {
    hf_get_model_file_in_cache(hf_cache_from_env(), model, revision, artifact)
}

fn hf_get_model_file_in_cache(
    cache: Option<Cache>,
    model: &str,
    revision: Option<&str>,
    artifact: &'static str,
) -> Result<PathBuf> {
    let model = model.to_string();
    let revision = revision.map(str::to_string);
    hf_with_deadline_timeout(
        &format!("downloading {artifact}"),
        hf_download_timeout(),
        move |deadline| {
            let client = hf_api_from_cache_opt(cache)?;
            let repo = hf_repo(model, revision);
            let pin = pinned_file(&repo, artifact);
            client
                .get(&repo, artifact, pin, deadline)
                .with_context(|| format!("failed to download {artifact}"))
        },
    )
}

fn hf_get_model_file_at_commit_in_cache(
    cache: Option<Cache>,
    model: &str,
    commit: &str,
    artifact: &'static str,
) -> Result<PathBuf> {
    let model = model.to_string();
    let commit = commit.to_string();
    hf_with_deadline_timeout(
        &format!("downloading {artifact}"),
        hf_download_timeout(),
        move |deadline| {
            let client = hf_api_from_cache_opt(cache)?;
            let repo = Repo::with_revision(model.clone(), commit.clone());
            let pin = pinned_file(&repo, artifact);
            client
                .get_at_commit(&model, &commit, artifact, pin, deadline)
                .with_context(|| format!("failed to download {artifact}"))
        },
    )
}

#[cfg(test)]
fn hf_get_model_file_with(
    client: crate::hf_client::HfClient,
    timeout: Duration,
    model: &str,
    revision: Option<&str>,
    artifact: &'static str,
) -> Result<PathBuf> {
    let model = model.to_string();
    let revision = revision.map(str::to_string);
    hf_with_deadline_timeout(
        &format!("downloading {artifact}"),
        timeout,
        move |deadline| {
            let repo = hf_repo(model, revision);
            let pin = pinned_file(&repo, artifact);
            client
                .get(&repo, artifact, pin, deadline)
                .with_context(|| format!("failed to download {artifact}"))
        },
    )
}

/// Whether the repository ships `onnx/model.onnx_data` at `revision`,
/// according to the hub's file list for that revision (`Repo::api_url`
/// embeds `revision/<rev>`, so the answer is for the pinned snapshot, not
/// `main`). One metadata request; does not download anything.
fn hf_sidecar_listed_in_cache(
    cache: Option<Cache>,
    model: &str,
    revision: Option<&str>,
) -> Result<bool> {
    let model = model.to_string();
    let revision = revision.map(str::to_string);
    hf_with_deadline_timeout(
        &format!("listing the files of {model}"),
        hf_download_timeout(),
        move |deadline| {
            let client = hf_api_from_cache_opt(cache)?;
            let repo = hf_repo(model.clone(), revision);
            let info = client
                .repo_info(&repo, deadline)
                .with_context(|| format!("failed to list the files of {model}"))?;
            Ok(info
                .siblings
                .iter()
                .any(|sibling| sibling.rfilename == ONNX_DATA_ARTIFACT))
        },
    )
}

#[cfg(test)]
fn hf_sidecar_listed(model: &str, revision: Option<&str>) -> Result<bool> {
    hf_sidecar_listed_in_cache(hf_cache_from_env(), model, revision)
}

#[cfg(test)]
fn hf_sidecar_listed_with(
    client: crate::hf_client::HfClient,
    timeout: Duration,
    model: &str,
    revision: Option<&str>,
) -> Result<bool> {
    let model = model.to_string();
    let revision = revision.map(str::to_string);
    hf_with_deadline_timeout(
        &format!("listing the files of {model}"),
        timeout,
        move |deadline| {
            let repo = hf_repo(model.clone(), revision);
            let info = client
                .repo_info(&repo, deadline)
                .with_context(|| format!("failed to list the files of {model}"))?;
            Ok(info
                .siblings
                .iter()
                .any(|sibling| sibling.rfilename == ONNX_DATA_ARTIFACT))
        },
    )
}

/// Best-effort probe of Python `site-packages` directories. Does not fail on
/// missing Python; just returns an empty Vec. Bounded by `PROBE_PYTHON_TIMEOUT`
/// so a wedged interpreter can't deadlock the whole process.
fn probe_python_site_packages() -> Vec<PathBuf> {
    static CACHE: OnceLock<Vec<PathBuf>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let candidates = ["python3", "python"];
            for py in &candidates {
                if let Some(paths) = probe_one(py) {
                    return paths;
                }
            }
            Vec::new()
        })
        .clone()
}

fn probe_one(py: &str) -> Option<Vec<PathBuf>> {
    let mut child = std::process::Command::new(py)
        .args([
            "-c",
            "import site, sys; \
             paths = list(site.getsitepackages()); \
             paths.append(site.getusersitepackages()); \
             print('\\n'.join(paths))",
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let status = match wait_with_deadline(&mut child, PROBE_PYTHON_TIMEOUT) {
        Ok(Some(s)) => s,
        Ok(None) => {
            tracing::warn!(
                interpreter = py,
                timeout_ms = PROBE_PYTHON_TIMEOUT.as_millis() as u64,
                "python site-packages probe timed out; killing child and skipping"
            );
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        Err(e) => {
            tracing::warn!(interpreter = py, error = %e, "python probe wait failed");
            return None;
        }
    };
    if !status.success() {
        return None;
    }
    let mut stdout = String::new();
    if let Some(mut out) = child.stdout.take()
        && out.read_to_string(&mut stdout).is_err()
    {
        return None;
    }
    Some(
        stdout
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter_map(validate_site_packages_dir)
            .collect(),
    )
}

/// Polls with `try_wait` instead of installing a SIGCHLD handler: sandboxes
/// such as Codex's deny the handler's self-pipe write, and the handler then
/// panics where it cannot unwind, aborting the process.
fn wait_with_deadline(
    child: &mut std::process::Child,
    timeout: Duration,
) -> std::io::Result<Option<std::process::ExitStatus>> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Some(status));
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok(None);
        }
        std::thread::sleep((deadline - now).min(Duration::from_millis(10)));
    }
}

fn validate_site_packages_dir(line: &str) -> Option<PathBuf> {
    let path = PathBuf::from(line);
    let meta = std::fs::symlink_metadata(&path).ok()?;
    if !meta.is_dir() || meta.file_type().is_symlink() {
        return None;
    }
    let name = path.file_name().and_then(|n| n.to_str())?;
    if name != "site-packages" && name != "dist-packages" {
        return None;
    }
    Some(path)
}

/// ORT can report CUDA registration success while running on CPU.
/// Require mapped CUDA runtime and math libraries after session creation.
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub(crate) fn require_cuda_libs_mapped() -> anyhow::Result<()> {
    let maps = std::fs::read("/proc/self/maps")
        .context("reading /proc/self/maps to verify CUDA libraries are loaded")?;
    verify_cuda_libs_mapped(&maps)
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn bytes_contain(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn verify_cuda_libs_mapped(maps: &[u8]) -> anyhow::Result<()> {
    let has_libcuda = bytes_contain(maps, b"libcuda.so");
    let has_cudart = bytes_contain(maps, b"libcudart.so");
    // Either cuDNN or cuBLAS is enough evidence the CUDA EP is functional;
    // they get pulled in by the first GPU op, not at session-create time.
    let has_dnn_or_blas = bytes_contain(maps, b"libcudnn") || bytes_contain(maps, b"libcublas");

    if !has_libcuda || !has_cudart {
        anyhow::bail!(
            "GPU was requested (device = \"gpu\") but CUDA runtime libraries are not loaded \
             into this process — ORT silently fell back to CPU. Refusing to continue.\n\
             Missing: libcuda={missing_libcuda}, libcudart={missing_cudart}\n\
             Fixes: (1) confirm the binary was built with `--features cuda`; \
             (2) install the nvidia-* pip packages for the CUDA major onnxruntime-gpu was built \
             against (cuda-runtime, cudnn, cublas, cudart, \
             nvrtc); (3) set CODESAGE_NVIDIA_LIBS to the directory containing them; \
             (4) check `codesage doctor` for nvidia-lib discovery details. \
             To override (e.g. for tests), set CODESAGE_ALLOW_CPU_FALLBACK=1.",
            missing_libcuda = !has_libcuda,
            missing_cudart = !has_cudart,
        );
    }
    if !has_dnn_or_blas {
        anyhow::bail!(
            "GPU was requested (device = \"gpu\") but neither libcudnn nor libcublas \
             is loaded into this process — ORT may be running inference on CPU. \
             Refusing to continue.\n\
             Missing: libcudnn=true, libcublas=true\n\
             Fixes: install the nvidia cuDNN and cuBLAS pip packages for onnxruntime-gpu's CUDA major, set \
             CODESAGE_NVIDIA_LIBS to the directory containing them, and check \
             `codesage doctor` for nvidia-lib discovery details. \
             To override (e.g. for tests), set CODESAGE_ALLOW_CPU_FALLBACK=1."
        );
    }
    Ok(())
}

/// Resolve native-library locations ahead of the first session, without loading
/// the runtime or changing the process environment. Safe after threads start.
/// Session loading and fingerprinting also resolve these locations lazily, so
/// library consumers do not need to call this startup optimization.
pub fn init_for_main() {
    #[cfg(not(target_vendor = "apple"))]
    let _ = selected_ort_dylib();
    #[cfg(feature = "cuda")]
    let _ = discover_nvidia_lib_dirs();
}

/// dlopen the CUDA/cuDNN stack from the discovered NVIDIA library
/// directories, once per process. Maps ~200 MB RSS and ~1.9 GB virtual, so
/// it runs only from the session loader when a session actually requests the
/// CUDA execution provider, never at startup.
///
/// The sonames are the CUDA/cuDNN `DT_NEEDED` entries of the
/// `libonnxruntime_providers_cuda.so` beside the selected ONNX Runtime, so the
/// preload follows the CUDA major that provider was built against; the static
/// list applies only when that file is absent or unparseable. Directory choice
/// follows `cuda_preload::resolve_dir`.
///
/// Writes no environment variables: this runs from whatever thread builds the
/// session, where a `set_var` would race every concurrent `getenv` in the
/// process. Discovery and absolute-path preloading do not require a startup hook.
#[cfg(feature = "cuda")]
pub fn preload_native_libs() {
    CUDA_PRELOAD.call_once(|| {
        let lib_dirs = discover_nvidia_lib_dirs();
        if lib_dirs.is_empty() {
            return;
        }

        let fallback: Vec<&str> = CUDA_DYLIBS
            .iter()
            .chain(ort::ep::cuda::CUDNN_DYLIBS.iter())
            .copied()
            .collect();
        let provider = crate::cuda_preload::provider_path(selected_ort_dylib());
        let plan = crate::cuda_preload::plan(provider.as_deref(), &fallback, lib_dirs);
        if let crate::cuda_preload::PlanSource::Fallback(reason) = &plan.source {
            tracing::warn!(%reason, "CUDA provider dependencies not derived; preloading the static CUDA 12 list");
        }
        let cuda_major = crate::cuda_preload::cuda_major(&plan.sonames);

        // ort::ep::cuda::preload_dylibs accepts one CUDA root and one cuDNN root,
        // but pip's nvidia-* packages place the libraries in separate directories.
        let mut chosen = Vec::with_capacity(plan.sonames.len());
        for lib_name in &plan.sonames {
            let dir = crate::cuda_preload::resolve_dir(lib_name, cuda_major, lib_dirs);
            if let Some(dir) = dir
                && let Err(e) = ort::util::preload_dylib(dir.join(lib_name))
            {
                tracing::warn!(lib = %lib_name, error = %e, "CUDA preload failed");
            }
            chosen.push(format!(
                "{lib_name}={}",
                dir.map_or_else(|| "<not found>".to_string(), |d| d.display().to_string())
            ));
        }
        tracing::debug!(
            source = ?plan.source,
            cuda_major = ?cuda_major,
            preload = %chosen.join(", "),
            "CUDA preload plan"
        );
    });
}

/// Locate ONNX Runtime in pip site-packages, then standard system locations.
#[cfg(not(target_vendor = "apple"))]
fn discover_ort_dylib() -> Option<PathBuf> {
    for base in probe_python_site_packages() {
        let capi = base.join("onnxruntime").join("capi");
        if !capi.is_dir() {
            continue;
        }
        if let Ok(entries) = std::fs::read_dir(&capi) {
            // Prefer `.so.<version>` over plain `.so` (matches what pip installs).
            let mut best: Option<PathBuf> = None;
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with("libonnxruntime.so") {
                    let candidate = entry.path();
                    if candidate.is_file() {
                        match best {
                            None => best = Some(candidate),
                            Some(ref prev) if name.len() > prev.file_name().unwrap().len() => {
                                best = Some(candidate);
                            }
                            _ => {}
                        }
                    }
                }
            }
            if best.is_some() {
                return best;
            }
        }
    }

    for sys in [
        "/usr/lib/libonnxruntime.so",
        "/usr/local/lib/libonnxruntime.so",
    ] {
        let p = PathBuf::from(sys);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

#[cfg(not(target_vendor = "apple"))]
fn path_has_separator(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().contains(&b'/')
    }
    #[cfg(not(unix))]
    {
        path.to_string_lossy().contains(['/', '\\'])
    }
}

/// Resolve `ORT_DYLIB_PATH` while preserving the distinction between explicit
/// relative paths (`./libort.so`, `sub/libort.so`) and bare sonames (`libort.so`).
/// Matches `ort::load_dynamic::load_library`'s executable-directory precedence first;
/// on an executable-directory miss, only paths containing a separator resolve against
/// the working directory so a bare soname can never load a library from a repo checkout.
#[cfg(not(target_vendor = "apple"))]
fn resolve_ort_dylib_path(
    raw: PathBuf,
    exe_dir: Option<&Path>,
    cwd: impl FnOnce() -> Option<PathBuf>,
) -> SelectedOrtDylib {
    if raw.is_absolute() {
        return SelectedOrtDylib::Path(raw);
    }
    if let Some(dir) = exe_dir {
        let exe_relative = dir.join(&raw);
        if exe_relative.exists() {
            return SelectedOrtDylib::Path(exe_relative);
        }
    }
    if path_has_separator(&raw) {
        return SelectedOrtDylib::Path(match cwd() {
            Some(dir) => dir.join(&raw),
            None => raw,
        });
    }
    SelectedOrtDylib::UnlocatedBareSoname(raw)
}

/// Treat an empty ORT_DYLIB_PATH as unset so discovery and fingerprints agree.
#[cfg(not(target_vendor = "apple"))]
fn ort_dylib_path_from_env() -> SelectedOrtDylib {
    let Some(raw) = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
    else {
        return SelectedOrtDylib::Unset;
    };
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    resolve_ort_dylib_path(raw, exe_dir.as_deref(), || std::env::current_dir().ok())
}

/// Select one runtime path for both fingerprinting and session loading. Keep it
/// process-local: publishing discovery through `set_var` is unsound once other
/// threads may be reading the native environment.
#[cfg(not(target_vendor = "apple"))]
fn selected_ort_dylib() -> Option<&'static Path> {
    match &*ORT_DYLIB {
        SelectedOrtDylib::Path(path) => Some(path.as_path()),
        SelectedOrtDylib::UnlocatedBareSoname(_) | SelectedOrtDylib::Unset => None,
    }
}

#[cfg(not(target_vendor = "apple"))]
fn bare_soname_error(soname: &Path) -> anyhow::Error {
    anyhow::anyhow!(
        "ORT_DYLIB_PATH {} is a bare soname not found beside the executable; \
         set ORT_DYLIB_PATH to an absolute path or an explicit relative path \
         (for example ./...) so CodeSage can verify and fingerprint the exact \
         ONNX Runtime shared library without searching the working directory \
         or dynamic linker path",
        soname.display()
    )
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileDevIno {
    major: u64,
    minor: u64,
    ino: u64,
}

#[cfg(target_os = "linux")]
fn dev_ino_from_metadata(meta: &std::fs::Metadata) -> FileDevIno {
    use std::os::unix::fs::MetadataExt;
    let dev = meta.dev();
    let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
    let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
    FileDevIno {
        major,
        minor,
        ino: meta.ino(),
    }
}

#[cfg(not(target_vendor = "apple"))]
#[derive(Clone, Debug, PartialEq, Eq)]
struct OrtFileObservation {
    digest: String,
    snapshot: crate::fingerprint::FileSnapshotMeta,
    reuse_part: Option<String>,
    #[cfg(target_os = "linux")]
    dev_ino: FileDevIno,
}

#[cfg(not(target_vendor = "apple"))]
impl OrtFileObservation {
    fn matches(&self, other: &Self) -> bool {
        let same_inode = {
            #[cfg(target_os = "linux")]
            {
                self.dev_ino == other.dev_ino
            }
            #[cfg(not(target_os = "linux"))]
            {
                true
            }
        };
        same_inode && self.digest == other.digest && self.snapshot.matches(&other.snapshot)
    }
}

#[cfg(not(target_vendor = "apple"))]
fn observe_ort_file(path: &Path) -> Result<OrtFileObservation> {
    let (digest, meta) = crate::fingerprint::fresh_file_digest_with_file_meta(path)
        .with_context(|| format!("reading ONNX Runtime shared library {}", path.display()))?;
    let snapshot = crate::fingerprint::FileSnapshotMeta::from_metadata(&meta);
    let reuse_part = std::fs::canonicalize(path)
        .ok()
        .filter(|canon| {
            std::fs::metadata(canon).ok().is_some_and(|cm| {
                crate::fingerprint::FileSnapshotMeta::from_metadata(&cm).matches(&snapshot)
            })
        })
        .and_then(|canon| format_artifact_reuse_part("ort_runtime", &canon, &meta));
    Ok(OrtFileObservation {
        digest,
        snapshot,
        reuse_part,
        #[cfg(target_os = "linux")]
        dev_ino: dev_ino_from_metadata(&meta),
    })
}

#[cfg(target_os = "linux")]
fn next_ascii_token(mut rest: &[u8]) -> Option<(&[u8], &[u8])> {
    while let Some((&first, tail)) = rest.split_first() {
        if first.is_ascii_whitespace() {
            rest = tail;
        } else {
            break;
        }
    }
    if rest.is_empty() {
        return None;
    }
    let end = rest
        .iter()
        .position(u8::is_ascii_whitespace)
        .unwrap_or(rest.len());
    Some((&rest[..end], &rest[end..]))
}

/// Escape a pathname the way Linux `seq_file_path(m, file, "\n")` formats
/// `/proc/self/maps` pathnames: only `\n` is rendered as `\012`; backslashes
/// and trailing spaces stay literal.
#[cfg(target_os = "linux")]
fn procfs_escape_maps_path(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    for &b in raw {
        if b == b'\n' {
            out.extend_from_slice(b"\\012");
        } else {
            out.push(b);
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn parse_maps_line_fields(raw_line: &[u8]) -> Option<(usize, usize, FileDevIno, &[u8])> {
    let (range, rest) = next_ascii_token(raw_line)?;
    let range_str = std::str::from_utf8(range).ok()?;
    let (lo_hex, hi_hex) = range_str.split_once('-')?;
    let lo = usize::from_str_radix(lo_hex, 16).ok()?;
    let hi = usize::from_str_radix(hi_hex, 16).ok()?;
    let (_perms, rest) = next_ascii_token(rest)?;
    let (_offset, rest) = next_ascii_token(rest)?;
    let (dev_bytes, rest) = next_ascii_token(rest)?;
    let (ino_bytes, mut tail) = next_ascii_token(rest)?;
    let dev_str = std::str::from_utf8(dev_bytes).ok()?;
    let ino_str = std::str::from_utf8(ino_bytes).ok()?;
    let (maj_hex, min_hex) = dev_str.split_once(':')?;
    let major = u64::from_str_radix(maj_hex, 16).ok()?;
    let minor = u64::from_str_radix(min_hex, 16).ok()?;
    let ino: u64 = ino_str.parse().ok()?;
    // Strip only the column-padding spaces between inode and pathname; preserve
    // any meaningful trailing whitespace in the mapped filename itself.
    while let Some((&b, next)) = tail.split_first() {
        if b == b' ' || b == b'\t' {
            tail = next;
        } else {
            break;
        }
    }
    Some((lo, hi, FileDevIno { major, minor, ino }, tail))
}

#[cfg(target_os = "linux")]
fn expected_maps_path_bytes(expected_path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    let canonical = std::fs::canonicalize(expected_path).ok();
    procfs_escape_maps_path(
        canonical
            .as_deref()
            .unwrap_or(expected_path)
            .as_os_str()
            .as_bytes(),
    )
}

#[cfg(target_os = "linux")]
fn verify_no_conflicting_preloaded_inode(
    maps: &[u8],
    expected: FileDevIno,
    expected_path: &Path,
) -> Result<()> {
    let expected_procfs = expected_maps_path_bytes(expected_path);
    let mut expected_deleted_procfs = Vec::with_capacity(expected_procfs.len() + 10);
    expected_deleted_procfs.extend_from_slice(&expected_procfs);
    expected_deleted_procfs.extend_from_slice(b" (deleted)");
    // A distinct live sibling literally named `<expected> (deleted)` renders the
    // same pathname bytes in `/proc/self/maps` as an unlinked mapping of
    // `<expected>`. Only treat a matching different-inode row as an unlinked old
    // runtime when no live sibling with that exact `(dev, ino)` exists on disk.
    let live_deleted_sibling_dev_ino = {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        let canonical = std::fs::canonicalize(expected_path).ok();
        let base = canonical.as_deref().unwrap_or(expected_path);
        let mut raw = base.as_os_str().as_bytes().to_vec();
        raw.extend_from_slice(b" (deleted)");
        std::fs::metadata(PathBuf::from(std::ffi::OsString::from_vec(raw)))
            .ok()
            .map(|m| dev_ino_from_metadata(&m))
    };
    for raw_line in maps.split(|&b| b == b'\n') {
        let Some((_, _, dev_ino, tail)) = parse_maps_line_fields(raw_line) else {
            continue;
        };
        let mapped_display = String::from_utf8_lossy(tail);
        if dev_ino != expected {
            if tail == expected_procfs.as_slice() {
                anyhow::bail!(
                    "configured ONNX Runtime path {} is already mapped in /proc/self/maps from \
                     a different inode ({}, mapping {mapped_display:?}); restart the process or \
                     daemon before loading new sessions",
                    expected_path.display(),
                    dev_ino.ino
                );
            }
            if tail == expected_deleted_procfs.as_slice()
                && live_deleted_sibling_dev_ino != Some(dev_ino)
            {
                anyhow::bail!(
                    "configured ONNX Runtime path {} is already mapped in /proc/self/maps from \
                     a different inode ({}, mapping {mapped_display:?}); restart the process or \
                     daemon before loading new sessions",
                    expected_path.display(),
                    dev_ino.ino
                );
            }
            continue;
        }
        if tail == expected_procfs.as_slice() {
            anyhow::bail!(
                "ONNX Runtime shared library {} (inode {}) is already mapped in /proc/self/maps \
                 before initialization ({mapped_display:?}); restart the process or daemon before \
                 loading new sessions",
                expected_path.display(),
                expected.ino
            );
        }
        if tail.ends_with(b" (deleted)") {
            anyhow::bail!(
                "inode {} for {} is already mapped as unlinked ({mapped_display:?}) in \
                 /proc/self/maps; restart the process or daemon before loading new sessions",
                expected.ino,
                expected_path.display()
            );
        }
        anyhow::bail!(
            "inode {} for {} is already mapped in /proc/self/maps under another pathname \
             ({mapped_display:?}); restart the process or daemon before loading new sessions",
            expected.ino,
            expected_path.display()
        );
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn verify_mapped_addr_matches_inode(
    maps: &[u8],
    addr: usize,
    expected: FileDevIno,
    expected_path: &Path,
    resident_mapped_path: Option<&[u8]>,
) -> Result<Vec<u8>> {
    for raw_line in maps.split(|&b| b == b'\n') {
        let Some((range, rest)) = next_ascii_token(raw_line) else {
            continue;
        };
        let Ok(range_str) = std::str::from_utf8(range) else {
            continue;
        };
        let Some((lo_hex, hi_hex)) = range_str.split_once('-') else {
            continue;
        };
        let (Ok(lo), Ok(hi)) = (
            usize::from_str_radix(lo_hex, 16),
            usize::from_str_radix(hi_hex, 16),
        ) else {
            continue;
        };
        if addr < lo || addr >= hi {
            continue;
        }
        let Some((_perms, rest)) = next_ascii_token(rest) else {
            anyhow::bail!("malformed /proc/self/maps line for resident ONNX Runtime");
        };
        let Some((_offset, rest)) = next_ascii_token(rest) else {
            anyhow::bail!("malformed /proc/self/maps line for resident ONNX Runtime");
        };
        let Some((dev_bytes, rest)) = next_ascii_token(rest) else {
            anyhow::bail!("malformed /proc/self/maps line for resident ONNX Runtime");
        };
        let Some((ino_bytes, mut tail)) = next_ascii_token(rest) else {
            anyhow::bail!("malformed /proc/self/maps line for resident ONNX Runtime");
        };
        let dev_str =
            std::str::from_utf8(dev_bytes).context("non-UTF-8 device entry in /proc/self/maps")?;
        let ino_str =
            std::str::from_utf8(ino_bytes).context("non-UTF-8 inode entry in /proc/self/maps")?;
        let Some((maj_hex, min_hex)) = dev_str.split_once(':') else {
            anyhow::bail!("malformed device entry {dev_str:?} in /proc/self/maps");
        };
        let major = u64::from_str_radix(maj_hex, 16)
            .with_context(|| format!("parsing /proc/self/maps major device {maj_hex:?}"))?;
        let minor = u64::from_str_radix(min_hex, 16)
            .with_context(|| format!("parsing /proc/self/maps minor device {min_hex:?}"))?;
        let ino: u64 = ino_str
            .parse()
            .with_context(|| format!("parsing /proc/self/maps inode {ino_str:?}"))?;
        // Strip only column-padding spaces before the pathname; never trim trailing
        // spaces that belong to the mapped filename.
        while let Some((&b, next)) = tail.split_first() {
            if b == b' ' || b == b'\t' {
                tail = next;
            } else {
                break;
            }
        }
        let mapped_display = String::from_utf8_lossy(tail);
        ensure!(
            major == expected.major && minor == expected.minor && ino == expected.ino,
            "resident ONNX Runtime in this process is mapped from {mapped_display:?} \
             (dev {major:x}:{minor:x}, ino {ino}), not {} (dev {:x}:{:x}, ino {}); \
             another ONNX Runtime library was already resident or replaced on disk; \
             restart the process or daemon before loading new sessions",
            expected_path.display(),
            expected.major,
            expected.minor,
            expected.ino
        );
        if let Some(recorded_path) = resident_mapped_path {
            if tail != recorded_path {
                if tail.ends_with(b" (deleted)") {
                    anyhow::bail!(
                        "resident ONNX Runtime mapping ({mapped_display}) was unlinked on disk \
                         (expected resident pathname {} for {}); restart the process or daemon \
                         before loading new sessions",
                        String::from_utf8_lossy(recorded_path),
                        expected_path.display()
                    );
                }
                anyhow::bail!(
                    "resident ONNX Runtime mapping ({mapped_display}) changed pathname from {} \
                     while {} was expected; restart the process or daemon before loading new sessions",
                    String::from_utf8_lossy(recorded_path),
                    expected_path.display()
                );
            }
        } else {
            let expected_procfs = expected_maps_path_bytes(expected_path);
            if tail != expected_procfs.as_slice() {
                if tail.ends_with(b" (deleted)") {
                    anyhow::bail!(
                        "resident ONNX Runtime mapping ({mapped_display}) was unlinked on disk \
                         while {} was expected; restart the process or daemon before loading new sessions",
                        expected_path.display()
                    );
                }
                anyhow::bail!(
                    "resident ONNX Runtime in this process is mapped from {mapped_display:?}, \
                     not {}; another ONNX Runtime library or alias was already resident; \
                     restart the process or daemon before loading new sessions",
                    expected_path.display()
                );
            }
        }
        return Ok(tail.to_vec());
    }
    anyhow::bail!(
        "could not locate resident ONNX Runtime API pointer {addr:#x} in /proc/self/maps \
         to verify {}",
        expected_path.display()
    )
}

/// A one-byte read-only mapping of an open file, never dereferenced.
#[cfg(target_os = "linux")]
struct ProbeMapping(std::ptr::NonNull<std::ffi::c_void>);

#[cfg(target_os = "linux")]
impl ProbeMapping {
    fn new(file: &std::fs::File) -> Result<Self> {
        use std::os::fd::AsRawFd;
        // SAFETY: a null hint without MAP_FIXED lets the kernel pick an unused
        // range, so no existing mapping is replaced; `file` keeps the descriptor
        // open for the call.
        let addr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                1,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if addr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error()).context("mapping the file");
        }
        std::ptr::NonNull::new(addr)
            .map(Self)
            .context("the file was mapped at address zero")
    }

    fn addr(&self) -> usize {
        self.0.as_ptr() as usize
    }
}

#[cfg(target_os = "linux")]
impl Drop for ProbeMapping {
    fn drop(&mut self) {
        // SAFETY: `self.0` came from the successful one-byte `mmap` in `new`, no
        // reference into it is ever created, and it is unmapped only here.
        unsafe { libc::munmap(self.0.as_ptr(), 1) };
    }
}

#[cfg(target_os = "linux")]
fn mapped_dev_ino_at(maps: &[u8], addr: usize) -> Option<FileDevIno> {
    maps.split(|&b| b == b'\n')
        .filter_map(parse_maps_line_fields)
        .find(|(lo, hi, ..)| (*lo..*hi).contains(&addr))
        .map(|(_, _, dev_ino, _)| dev_ino)
}

/// The device and inode `/proc/self/maps` shows for a mapping of `path`. On
/// overlayfs the kernel can name the underlying filesystem there, so `stat` and
/// `maps` disagree about one file.
#[cfg(target_os = "linux")]
fn maps_dev_ino(path: &Path, stat: FileDevIno) -> Result<FileDevIno> {
    let context = || format!("identifying ONNX Runtime shared library {}", path.display());
    let file = std::fs::File::open(path).with_context(context)?;
    let opened = dev_ino_from_metadata(&file.metadata().with_context(context)?);
    ensure!(
        opened == stat,
        "ONNX Runtime shared library {} was replaced on disk while it was being verified; \
         restart the process or daemon before loading new sessions",
        path.display()
    );
    let probe = ProbeMapping::new(&file).with_context(context)?;
    let maps = std::fs::read("/proc/self/maps").with_context(context)?;
    mapped_dev_ino_at(&maps, probe.addr())
        .context("its probe mapping is missing from /proc/self/maps")
        .with_context(context)
}

#[cfg(target_os = "linux")]
fn verify_resident_ort_mapping(
    path: &Path,
    expected: FileDevIno,
    resident_mapped_path: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let expected = maps_dev_ino(path, expected)?;
    let maps = std::fs::read("/proc/self/maps")
        .context("reading /proc/self/maps to verify resident ONNX Runtime library")?;
    let api_addr = ort::api() as *const ort::sys::OrtApi as usize;
    verify_mapped_addr_matches_inode(&maps, api_addr, expected, path, resident_mapped_path)
}

#[cfg(target_os = "linux")]
fn reject_preloaded_conflicting_inode(path: &Path, expected: FileDevIno) -> Result<()> {
    let expected = maps_dev_ino(path, expected)?;
    let maps = std::fs::read("/proc/self/maps")
        .context("reading /proc/self/maps before initializing ONNX Runtime library")?;
    verify_no_conflicting_preloaded_inode(&maps, expected, path)
}

#[cfg(not(target_vendor = "apple"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
enum ResidentOrtState {
    Unloaded,
    Loaded {
        path: PathBuf,
        digest: String,
        snapshot: crate::fingerprint::FileSnapshotMeta,
        #[cfg(target_os = "linux")]
        dev_ino: FileDevIno,
        #[cfg(target_os = "linux")]
        mapped_path: Vec<u8>,
    },
    Poisoned {
        path: PathBuf,
        reason: String,
    },
}

#[cfg(not(target_vendor = "apple"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct ResidentOrtTracker {
    state: ResidentOrtState,
}

#[cfg(not(target_vendor = "apple"))]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
impl ResidentOrtTracker {
    const fn new() -> Self {
        Self {
            state: ResidentOrtState::Unloaded,
        }
    }

    fn ensure_unpoisoned(&self) -> Result<()> {
        if let ResidentOrtState::Poisoned {
            path: poisoned_path,
            reason,
        } = &self.state
        {
            anyhow::bail!(
                "ONNX Runtime shared library {} failed resident verification \
                 ({reason}); restart the process or daemon before running inference or loading sessions",
                poisoned_path.display()
            );
        }
        Ok(())
    }

    fn poison_and_bail(&mut self, path: PathBuf, err: anyhow::Error) -> Result<String> {
        let reason = format!("{err:#}");
        self.state = ResidentOrtState::Poisoned {
            path: path.clone(),
            reason: reason.clone(),
        };
        anyhow::bail!(
            "ONNX Runtime shared library {} failed resident verification \
             ({reason}); restart the process or daemon before loading new sessions",
            path.display()
        )
    }

    fn init_or_verify(
        &mut self,
        path: &Path,
        load: impl FnOnce(&Path) -> Result<()>,
        #[cfg(target_os = "linux")] verify_resident: impl FnOnce(
            &Path,
            FileDevIno,
            Option<&[u8]>,
        ) -> Result<Vec<u8>>,
        #[cfg(not(target_os = "linux"))] verify_resident: impl FnOnce(&Path) -> Result<()>,
    ) -> Result<String> {
        match &self.state {
            ResidentOrtState::Poisoned {
                path: poisoned_path,
                reason,
            } => {
                anyhow::bail!(
                    "ONNX Runtime shared library {} failed resident verification \
                     ({reason}); restart the process or daemon before loading new sessions",
                    poisoned_path.display()
                );
            }
            ResidentOrtState::Loaded {
                path: resident_path,
                digest: resident_digest,
                snapshot: resident_snapshot,
                #[cfg(target_os = "linux")]
                dev_ino,
                #[cfg(target_os = "linux")]
                mapped_path,
            } => {
                let resident_path = resident_path.clone();
                let resident_digest = resident_digest.clone();
                let resident_snapshot = *resident_snapshot;
                #[cfg(target_os = "linux")]
                let resident_dev_ino = *dev_ino;
                #[cfg(target_os = "linux")]
                let resident_mapped_path = mapped_path.clone();
                let check: Result<()> = (|| {
                    let current = observe_ort_file(path)?;
                    #[cfg(target_os = "linux")]
                    ensure!(
                        current.dev_ino == resident_dev_ino,
                        "ONNX Runtime shared library at {} changed inode on disk since this \
                         process initialized {} (resident ino {}, current ino {})",
                        path.display(),
                        resident_path.display(),
                        resident_dev_ino.ino,
                        current.dev_ino.ino
                    );
                    ensure!(
                        path == resident_path && current.digest == resident_digest,
                        "ONNX Runtime shared library at {} changed on disk since this process \
                         initialized {} (resident sha256 {resident_digest}, current sha256 {})",
                        path.display(),
                        resident_path.display(),
                        current.digest
                    );
                    #[cfg(target_os = "linux")]
                    {
                        let _ =
                            verify_resident(path, resident_dev_ino, Some(&resident_mapped_path))?;
                    }
                    #[cfg(not(target_os = "linux"))]
                    verify_resident(path)?;
                    ensure!(
                        current.snapshot.matches(&resident_snapshot),
                        "ONNX Runtime shared library at {} changed metadata (size, mtime, or \
                         ctime) on disk since this process initialized {}",
                        path.display(),
                        resident_path.display()
                    );
                    Ok(())
                })();
                match check {
                    Ok(()) => Ok(resident_digest),
                    Err(err) => self.poison_and_bail(resident_path, err),
                }
            }
            ResidentOrtState::Unloaded => {
                let pre = observe_ort_file(path)?;

                #[cfg(target_os = "linux")]
                reject_preloaded_conflicting_inode(path, pre.dev_ino)?;

                // If `load` fails, no library was retained and retries remain valid.
                load(path)?;

                // Once `load` succeeds, `ort` retains the library for the process
                // lifetime. Any failure to verify identity after this point must
                // poison the tracker permanently so retries cannot record a
                // replacement file's digest against the earlier resident runtime.
                #[cfg(target_os = "linux")]
                let post_check: Result<(OrtFileObservation, Vec<u8>)> = (|| {
                    let mapped_path = verify_resident(path, pre.dev_ino, None)?;
                    let post = observe_ort_file(path)?;
                    ensure!(
                        post.dev_ino == pre.dev_ino,
                        "ONNX Runtime shared library {} changed inode during process \
                         initialization (pre-init ino {}, post-init ino {})",
                        path.display(),
                        pre.dev_ino.ino,
                        post.dev_ino.ino
                    );
                    ensure!(
                        post.digest == pre.digest,
                        "ONNX Runtime shared library {} changed on disk during process \
                         initialization (pre-init sha256 {}, post-init sha256 {})",
                        path.display(),
                        pre.digest,
                        post.digest
                    );
                    ensure!(
                        post.snapshot.matches(&pre.snapshot),
                        "ONNX Runtime shared library {} changed metadata (size, mtime, or ctime) \
                         on disk during process initialization",
                        path.display()
                    );
                    Ok((post, mapped_path))
                })();
                #[cfg(not(target_os = "linux"))]
                let post_check: Result<OrtFileObservation> = (|| {
                    verify_resident(path)?;
                    let post = observe_ort_file(path)?;
                    ensure!(
                        post.digest == pre.digest,
                        "ONNX Runtime shared library {} changed on disk during process \
                         initialization (pre-init sha256 {}, post-init sha256 {})",
                        path.display(),
                        pre.digest,
                        post.digest
                    );
                    ensure!(
                        post.snapshot.matches(&pre.snapshot),
                        "ONNX Runtime shared library {} changed metadata (size, mtime, or ctime) \
                         on disk during process initialization",
                        path.display()
                    );
                    Ok(post)
                })();

                match post_check {
                    #[cfg(target_os = "linux")]
                    Ok((post, mapped_path)) => {
                        self.state = ResidentOrtState::Loaded {
                            path: path.to_path_buf(),
                            digest: post.digest.clone(),
                            snapshot: post.snapshot,
                            dev_ino: post.dev_ino,
                            mapped_path,
                        };
                        Ok(post.digest)
                    }
                    #[cfg(not(target_os = "linux"))]
                    Ok(post) => {
                        self.state = ResidentOrtState::Loaded {
                            path: path.to_path_buf(),
                            digest: post.digest.clone(),
                            snapshot: post.snapshot,
                        };
                        Ok(post.digest)
                    }
                    Err(err) => self.poison_and_bail(path.to_path_buf(), err),
                }
            }
        }
    }

    fn check_observation(
        &self,
        path: &Path,
        observed: &OrtFileObservation,
        #[cfg(target_os = "linux")] verify_resident: impl FnOnce(
            &Path,
            FileDevIno,
            Option<&[u8]>,
        ) -> Result<Vec<u8>>,
        #[cfg(not(target_os = "linux"))] verify_resident: impl FnOnce(&Path) -> Result<()>,
    ) -> std::result::Result<(), (Option<PathBuf>, anyhow::Error)> {
        match &self.state {
            ResidentOrtState::Loaded {
                path: resident_path,
                digest: resident_digest,
                snapshot: resident_snapshot,
                #[cfg(target_os = "linux")]
                dev_ino,
                #[cfg(target_os = "linux")]
                mapped_path,
            } => {
                let check: Result<()> = (|| {
                    #[cfg(target_os = "linux")]
                    ensure!(
                        observed.dev_ino == *dev_ino,
                        "ONNX Runtime shared library at {} no longer matches the resident \
                         runtime {} inode (resident ino {}, observed ino {})",
                        path.display(),
                        resident_path.display(),
                        dev_ino.ino,
                        observed.dev_ino.ino
                    );
                    ensure!(
                        path == resident_path && observed.digest == *resident_digest,
                        "ONNX Runtime shared library at {} no longer matches the resident \
                         runtime {} loaded at initialization (resident sha256 {resident_digest}, \
                         observed sha256 {})",
                        path.display(),
                        resident_path.display(),
                        observed.digest
                    );
                    #[cfg(target_os = "linux")]
                    {
                        let _ = verify_resident(path, *dev_ino, Some(mapped_path))?;
                    }
                    #[cfg(not(target_os = "linux"))]
                    verify_resident(path)?;
                    ensure!(
                        observed.snapshot.matches(resident_snapshot),
                        "ONNX Runtime shared library at {} changed metadata (size, mtime, or \
                         ctime) on disk since this process initialized {}",
                        path.display(),
                        resident_path.display()
                    );
                    Ok(())
                })();
                check.map_err(|err| (Some(resident_path.clone()), err))
            }
            ResidentOrtState::Poisoned {
                path: poisoned_path,
                reason,
            } => Err((
                None,
                anyhow::anyhow!(
                    "ONNX Runtime shared library {} failed resident verification \
                     ({reason}); restart the process or daemon before loading new sessions",
                    poisoned_path.display()
                ),
            )),
            ResidentOrtState::Unloaded => Err((
                None,
                anyhow::anyhow!(
                    "ONNX Runtime shared library {} has not been initialized in this process",
                    path.display()
                ),
            )),
        }
    }

    fn verify_observation(
        &mut self,
        path: &Path,
        observed: &OrtFileObservation,
        #[cfg(target_os = "linux")] verify_resident: impl FnOnce(
            &Path,
            FileDevIno,
            Option<&[u8]>,
        ) -> Result<Vec<u8>>,
        #[cfg(not(target_os = "linux"))] verify_resident: impl FnOnce(&Path) -> Result<()>,
    ) -> Result<()> {
        match self.check_observation(path, observed, verify_resident) {
            Ok(()) => Ok(()),
            Err((Some(resident_path), err)) => self.poison_and_bail(resident_path, err).map(|_| ()),
            Err((None, err)) => Err(err),
        }
    }
    fn record_observation_failure(&mut self, path: &Path, err: &anyhow::Error) -> Result<()> {
        match &self.state {
            ResidentOrtState::Loaded {
                path: resident_path,
                ..
            } => {
                let resident_path = resident_path.clone();
                self.poison_and_bail(resident_path, anyhow::anyhow!("{err:#}"))
                    .map(|_| ())
            }
            ResidentOrtState::Poisoned {
                path: poisoned_path,
                reason,
            } => {
                anyhow::bail!(
                    "ONNX Runtime shared library {} failed resident verification \
                     ({reason}); restart the process or daemon before loading new sessions",
                    poisoned_path.display()
                );
            }
            ResidentOrtState::Unloaded => {
                anyhow::bail!(
                    "ONNX Runtime shared library {} has not been initialized in this process \
                     (observation error: {err:#})",
                    path.display()
                );
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[derive(Clone)]
struct LoadedOrtIdentity {
    path: PathBuf,
    digest: String,
    snapshot: crate::fingerprint::FileSnapshotMeta,
    dev_ino: FileDevIno,
    mapped_path: Vec<u8>,
}

#[cfg(target_os = "linux")]
impl LoadedOrtIdentity {
    fn verify_observation(
        &self,
        path: &Path,
        observed: &OrtFileObservation,
        verify_resident: impl FnOnce(&Path, FileDevIno, Option<&[u8]>) -> Result<Vec<u8>>,
    ) -> Result<()> {
        ensure!(
            observed.dev_ino == self.dev_ino,
            "ONNX Runtime shared library at {} changed inode on disk since this \
             process initialized {} (resident ino {}, observed ino {})",
            path.display(),
            self.path.display(),
            self.dev_ino.ino,
            observed.dev_ino.ino
        );
        ensure!(
            path == self.path && observed.digest == self.digest,
            "ONNX Runtime shared library at {} no longer matches the resident \
             runtime {} loaded at initialization (resident sha256 {}, \
             observed sha256 {})",
            path.display(),
            self.path.display(),
            self.digest,
            observed.digest
        );
        let _ = verify_resident(path, self.dev_ino, Some(&self.mapped_path))?;
        ensure!(
            observed.snapshot.matches(&self.snapshot),
            "ONNX Runtime shared library at {} changed metadata (size, mtime, or \
             ctime) on disk since this process initialized {}",
            path.display(),
            self.path.display()
        );
        Ok(())
    }
}

/// Lock-free single-assignment cell published with one atomic compare-and-exchange.
/// Unlike `OnceLock::set`, there is no intermediate initializing state where
/// concurrent publishers block or readers observe `None` after publication starts.
#[cfg(target_os = "linux")]
struct AtomicOnceCell<T> {
    ptr: std::sync::atomic::AtomicPtr<T>,
    _marker: std::marker::PhantomData<T>,
}

#[cfg(target_os = "linux")]
impl<T> AtomicOnceCell<T> {
    const fn new() -> Self {
        Self {
            ptr: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            _marker: std::marker::PhantomData,
        }
    }

    fn get(&self) -> Option<&T>
    where
        T: Sync,
    {
        let ptr = self.ptr.load(std::sync::atomic::Ordering::Acquire);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: `publish` only installs a non-null pointer allocated via
            // `Box::into_raw` and leaves the pointee immutable until `Drop`.
            Some(unsafe { &*ptr })
        }
    }

    fn publish(&self, value: T) -> &T
    where
        T: Send + Sync,
    {
        let existing = self.ptr.load(std::sync::atomic::Ordering::Acquire);
        if !existing.is_null() {
            // SAFETY: non-null pointers in `self.ptr` remain valid and
            // immutable until `Self::drop`.
            return unsafe { &*existing };
        }
        let raw = Box::into_raw(Box::new(value));
        match self.ptr.compare_exchange(
            std::ptr::null_mut(),
            raw,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        ) {
            Ok(_) => {
                // SAFETY: `raw` is now owned by `self.ptr` and immutable until
                // `Self::drop`.
                unsafe { &*raw }
            }
            Err(winner) => {
                // SAFETY: `raw` was never published; reclaim the losing allocation.
                unsafe { drop(Box::from_raw(raw)) };
                // SAFETY: `winner` is non-null (CAS failed from null to non-null)
                // and remains immutable until `Self::drop`.
                unsafe { &*winner }
            }
        }
    }
}

#[cfg(target_os = "linux")]
impl<T> Drop for AtomicOnceCell<T> {
    fn drop(&mut self) {
        let ptr = *self.ptr.get_mut();
        if !ptr.is_null() {
            // SAFETY: `&mut self` guarantees exclusive access to the published
            // `Box::into_raw` allocation.
            unsafe { drop(Box::from_raw(ptr)) };
        }
    }
}

#[cfg(target_os = "linux")]
struct ResidentOrtGate {
    tracker: std::sync::RwLock<ResidentOrtTracker>,
    /// Set once `ort::init_from` has retained a runtime in this process.
    /// Pre-init errors stay retryable; post-init verification or observation
    /// failures publish to `poison` immediately without waiting on any lock.
    retained: std::sync::atomic::AtomicBool,
    /// Immutable resident identity published once initialization succeeds so
    /// subsequent observation checks can compare and publish drift lock-free,
    /// even while a concurrent writer holds `tracker.write()` and the caller's
    /// `WorkControl` has already expired.
    loaded: AtomicOnceCell<LoadedOrtIdentity>,
    /// Single-CAS irreversible poison publication so concurrent publishers never
    /// block each other and no `None` window exists during publication.
    poison: AtomicOnceCell<(PathBuf, String)>,
}

#[cfg(target_os = "linux")]
impl ResidentOrtGate {
    const fn new() -> Self {
        Self {
            tracker: std::sync::RwLock::new(ResidentOrtTracker::new()),
            retained: std::sync::atomic::AtomicBool::new(false),
            loaded: AtomicOnceCell::new(),
            poison: AtomicOnceCell::new(),
        }
    }

    fn check_published_poison(&self) -> Result<()> {
        if let Some((path, reason)) = self.poison.get() {
            anyhow::bail!(
                "ONNX Runtime shared library {} failed resident verification \
                 ({reason}); restart the process or daemon before running inference or loading sessions",
                path.display()
            );
        }
        Ok(())
    }

    fn publish_poison(&self, path: PathBuf, reason: String) {
        let _ = self.poison.publish((path, reason));
    }

    fn poison_and_bail_lock_free(&self, path: PathBuf, err: anyhow::Error) -> Result<()> {
        let reason = format!("{err:#}");
        self.publish_poison(path.clone(), reason);
        if let Ok(mut writer) = self.tracker.try_write() {
            let _ = writer.poison_and_bail(path, err);
        }
        self.check_published_poison()
    }

    fn sync_tracker_state(&self, tracker: &ResidentOrtTracker) {
        match &tracker.state {
            ResidentOrtState::Loaded {
                path,
                digest,
                snapshot,
                dev_ino,
                mapped_path,
            } => {
                self.retained
                    .store(true, std::sync::atomic::Ordering::Release);
                let _ = self.loaded.publish(LoadedOrtIdentity {
                    path: path.clone(),
                    digest: digest.clone(),
                    snapshot: *snapshot,
                    dev_ino: *dev_ino,
                    mapped_path: mapped_path.clone(),
                });
            }
            ResidentOrtState::Poisoned { path, reason } => {
                self.retained
                    .store(true, std::sync::atomic::Ordering::Release);
                self.publish_poison(path.clone(), reason.clone());
            }
            ResidentOrtState::Unloaded => {}
        }
    }

    fn acquire_run_guard(
        &self,
        control: Option<&codesage_protocol::work::WorkControl>,
    ) -> Result<std::sync::RwLockReadGuard<'_, ResidentOrtTracker>> {
        self.check_published_poison()?;
        let guard = acquire_run_guard_from(&self.tracker, control)?;
        self.check_published_poison()?;
        Ok(guard)
    }

    fn init_or_verify(
        &self,
        path: &Path,
        control: Option<&codesage_protocol::work::WorkControl>,
        load: impl FnOnce(&Path) -> Result<()>,
        verify_resident: impl FnOnce(&Path, FileDevIno, Option<&[u8]>) -> Result<Vec<u8>>,
    ) -> Result<String> {
        self.check_published_poison()?;
        if let Some(loaded) = self.loaded.get() {
            if let Some(ctrl) = control {
                ctrl.check()?;
            }
            let verified = observe_ort_file(path)
                .and_then(|current| loaded.verify_observation(path, &current, verify_resident));
            return match verified {
                Ok(()) => {
                    self.check_published_poison()?;
                    Ok(loaded.digest.clone())
                }
                Err(err) => self
                    .poison_and_bail_lock_free(loaded.path.clone(), err)
                    .map(|()| String::new()),
            };
        }
        let mut tracker = acquire_write_guard_from(&self.tracker, control)?;
        if let Some((poison_path, reason)) = self.poison.get() {
            let _ = tracker.poison_and_bail(poison_path.clone(), anyhow::anyhow!("{reason}"));
            return self.check_published_poison().map(|()| String::new());
        }
        let retained = &self.retained;
        let result = tracker.init_or_verify(
            path,
            |dylib_path| {
                load(dylib_path)?;
                retained.store(true, std::sync::atomic::Ordering::Release);
                Ok(())
            },
            verify_resident,
        );
        self.sync_tracker_state(&tracker);
        if let Some((poison_path, reason)) = self.poison.get() {
            let _ = tracker.poison_and_bail(poison_path.clone(), anyhow::anyhow!("{reason}"));
            return self.check_published_poison().map(|()| String::new());
        }
        result
    }

    fn verify_artifact(
        &self,
        path: &Path,
        observed: OrtRuntimeArg<'_>,
        control: Option<&codesage_protocol::work::WorkControl>,
        verify_resident: impl FnOnce(&Path, FileDevIno, Option<&[u8]>) -> Result<Vec<u8>>,
    ) -> Result<()> {
        self.check_published_poison()?;
        match observed {
            Err(err) => {
                // Publish post-init observation failures wait-free BEFORE any
                // cancellable write-lock wait so an expired request can never
                // discard the failure and let warm pooled sessions keep running.
                if self.retained.load(std::sync::atomic::Ordering::Acquire) {
                    let poison_path = self
                        .loaded
                        .get()
                        .map(|loaded| loaded.path.clone())
                        .unwrap_or_else(|| path.to_path_buf());
                    self.publish_poison(poison_path, format!("{err:#}"));
                    if let Ok(mut writer) = self.tracker.try_write() {
                        let _ = writer.record_observation_failure(path, err);
                        self.sync_tracker_state(&writer);
                    }
                    return self.check_published_poison();
                }
                let mut tracker = acquire_write_guard_from(&self.tracker, control)?;
                let res = tracker.record_observation_failure(path, err);
                self.sync_tracker_state(&tracker);
                if let Some((poison_path, reason)) = self.poison.get() {
                    let _ =
                        tracker.poison_and_bail(poison_path.clone(), anyhow::anyhow!("{reason}"));
                    return self.check_published_poison();
                }
                res
            }
            Ok(obs) => {
                // Compare against the immutable published resident identity
                // lock-free so neither active readers nor a concurrent writer
                // (plus an expired WorkControl) can ever discard a detected drift.
                if let Some(loaded) = self.loaded.get() {
                    return match loaded.verify_observation(path, obs, verify_resident) {
                        Ok(()) => {
                            self.check_published_poison()?;
                            Ok(())
                        }
                        Err(err) => self.poison_and_bail_lock_free(loaded.path.clone(), err),
                    };
                }
                let mut tracker = acquire_write_guard_from(&self.tracker, control)?;
                let res = tracker.verify_observation(path, obs, verify_resident);
                self.sync_tracker_state(&tracker);
                if let Some((poison_path, reason)) = self.poison.get() {
                    let _ =
                        tracker.poison_and_bail(poison_path.clone(), anyhow::anyhow!("{reason}"));
                    return self.check_published_poison();
                }
                res
            }
        }
    }
}

#[cfg(target_os = "linux")]
static RESIDENT_ORT_RUNTIME: ResidentOrtGate = ResidentOrtGate::new();

/// Guard holding a shared read lock on the resident ONNX Runtime tracker across
/// a native `session.run` / `session.run_with_options` invocation, synchronizing
/// run admission with write-locked poison transitions so no racing maintenance
/// or query thread can enter native inference after the runtime is poisoned.
pub(crate) struct OrtRuntimeRunGuard {
    #[cfg(target_os = "linux")]
    _lock: std::sync::RwLockReadGuard<'static, ResidentOrtTracker>,
}

#[cfg(target_os = "linux")]
fn acquire_write_guard_from<'a>(
    lock: &'a std::sync::RwLock<ResidentOrtTracker>,
    control: Option<&codesage_protocol::work::WorkControl>,
) -> Result<std::sync::RwLockWriteGuard<'a, ResidentOrtTracker>> {
    const POLL_SLICE: Duration = Duration::from_millis(5);
    let Some(control) = control else {
        return Ok(lock.write().unwrap_or_else(PoisonError::into_inner));
    };
    loop {
        control.check()?;
        match lock.try_write() {
            Ok(guard) => {
                control.check()?;
                return Ok(guard);
            }
            Err(std::sync::TryLockError::Poisoned(err)) => {
                let guard = err.into_inner();
                control.check()?;
                return Ok(guard);
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                let wait = match control.deadline() {
                    Some(deadline) => {
                        let now = std::time::Instant::now();
                        if now >= deadline {
                            control.check()?;
                            Duration::ZERO
                        } else {
                            deadline.saturating_duration_since(now).min(POLL_SLICE)
                        }
                    }
                    None => POLL_SLICE,
                };
                if !wait.is_zero() {
                    std::thread::sleep(wait);
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn acquire_run_guard_from<'a>(
    lock: &'a std::sync::RwLock<ResidentOrtTracker>,
    control: Option<&codesage_protocol::work::WorkControl>,
) -> Result<std::sync::RwLockReadGuard<'a, ResidentOrtTracker>> {
    const POLL_SLICE: Duration = Duration::from_millis(5);
    let Some(control) = control else {
        let guard = lock.read().unwrap_or_else(PoisonError::into_inner);
        guard.ensure_unpoisoned()?;
        return Ok(guard);
    };
    loop {
        control.check()?;
        match lock.try_read() {
            Ok(guard) => {
                control.check()?;
                guard.ensure_unpoisoned()?;
                return Ok(guard);
            }
            Err(std::sync::TryLockError::Poisoned(err)) => {
                let guard = err.into_inner();
                control.check()?;
                guard.ensure_unpoisoned()?;
                return Ok(guard);
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                let wait = match control.deadline() {
                    Some(deadline) => {
                        let now = std::time::Instant::now();
                        if now >= deadline {
                            control.check()?;
                            Duration::ZERO
                        } else {
                            deadline.saturating_duration_since(now).min(POLL_SLICE)
                        }
                    }
                    None => POLL_SLICE,
                };
                if !wait.is_zero() {
                    std::thread::sleep(wait);
                }
            }
        }
    }
}

/// Acquire a shared read guard over the resident ONNX Runtime tracker after
/// verifying cancellation/deadline state and confirming the runtime is not
/// poisoned. Hold the returned guard across the native ORT session run and drop
/// it before returning to callers.
pub(crate) fn acquire_ort_runtime_run_guard_for(
    control: Option<&codesage_protocol::work::WorkControl>,
) -> Result<OrtRuntimeRunGuard> {
    #[cfg(target_os = "linux")]
    {
        let guard = RESIDENT_ORT_RUNTIME.acquire_run_guard(control)?;
        Ok(OrtRuntimeRunGuard { _lock: guard })
    }
    #[cfg(not(target_os = "linux"))]
    {
        if let Some(control) = control {
            control.check()?;
        }
        Ok(OrtRuntimeRunGuard {})
    }
}

pub(crate) fn acquire_ort_runtime_run_guard() -> Result<OrtRuntimeRunGuard> {
    acquire_ort_runtime_run_guard_for(None)
}

/// Verify that the process's resident ONNX Runtime tracker has not been
/// poisoned by a failed library verification check, honoring any scoped
/// `WorkControl` cancellation or deadline while acquiring the shared lock.
/// Call before reusing any cached or pooled session so a poisoned daemon
/// refuses inference until restart rather than serving from a warm session.
pub fn ensure_ort_runtime_unpoisoned() -> Result<()> {
    let control = codesage_protocol::work::current();
    acquire_ort_runtime_run_guard_for(control.as_ref()).map(|_| ())
}

/// Load the configured or discovered ONNX Runtime without changing environment
/// variables. Safe to call after other threads have started. On Linux, if
/// discovery finds nothing, leave ort's normal platform-soname fallback
/// available to sessions. Call before using other ort APIs: ort retains the
/// first runtime loaded in the process, including one loaded by the embedding
/// application's own ort calls. Subsequent calls verify that the on-disk shared
/// library still matches the resident library captured at initialization and
/// permanently reject disk drift until restart. Non-Linux dynamic-loading
/// targets without OS resident-mapping attestation fail closed rather than
/// fingerprinting an unverified runtime.
#[cfg(not(target_vendor = "apple"))]
pub fn init_ort_dylib() -> Result<()> {
    let path = match &*ORT_DYLIB {
        SelectedOrtDylib::Path(path) => path.as_path(),
        SelectedOrtDylib::UnlocatedBareSoname(soname) => return Err(bare_soname_error(soname)),
        SelectedOrtDylib::Unset => {
            #[cfg(target_os = "linux")]
            return Ok(());
            #[cfg(not(target_os = "linux"))]
            anyhow::bail!(
                "cannot verify resident ONNX Runtime library on this non-Linux \
                 dynamic-loading target; refusing to load an unverified runtime"
            );
        }
    };
    #[cfg(not(target_os = "linux"))]
    {
        anyhow::bail!(
            "cannot verify resident ONNX Runtime library {} on this non-Linux \
             dynamic-loading target; refusing to attest an unverified runtime",
            path.display()
        );
    }
    #[cfg(target_os = "linux")]
    {
        let control = codesage_protocol::work::current();
        // ort loads the library inside init_from; the returned builder is
        // dropped unbuilt because ort_environment builds the process's one
        // Environment after this load.
        RESIDENT_ORT_RUNTIME.init_or_verify(
            path,
            control.as_ref(),
            |dylib_path| {
                drop(ort::init_from(dylib_path).with_context(|| {
                    format!(
                        "loading ONNX Runtime shared library {}",
                        dylib_path.display()
                    )
                })?);
                Ok(())
            },
            verify_resident_ort_mapping,
        )?;
        Ok(())
    }
}

#[cfg(not(target_vendor = "apple"))]
type OrtRuntimeArg<'a> = std::result::Result<&'a OrtFileObservation, &'a anyhow::Error>;
#[cfg(target_vendor = "apple")]
type OrtRuntimeArg<'a> = std::result::Result<&'a str, &'a anyhow::Error>;

#[cfg(not(target_vendor = "apple"))]
fn verify_resident_ort_artifact(path: &Path, observed: OrtRuntimeArg<'_>) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = observed;
        anyhow::bail!(
            "cannot verify resident ONNX Runtime library {} on this non-Linux \
             dynamic-loading target; refusing to attest an unverified runtime",
            path.display()
        );
    }
    #[cfg(target_os = "linux")]
    {
        let control = codesage_protocol::work::current();
        RESIDENT_ORT_RUNTIME.verify_artifact(
            path,
            observed,
            control.as_ref(),
            verify_resident_ort_mapping,
        )
    }
}

#[cfg(target_vendor = "apple")]
fn verify_resident_ort_artifact(_path: &Path, _observed: OrtRuntimeArg<'_>) -> Result<()> {
    Ok(())
}

/// The process's ONNX Runtime environment, built on first use after loading the
/// selected runtime. ort allows one Environment per process and refuses a second
/// build even after the first is dropped, so it is retained for the process
/// lifetime and shared by every session. An embedding application that already
/// built its own Environment makes this fail.
pub fn ort_environment() -> Result<Environment> {
    #[cfg(not(target_vendor = "apple"))]
    init_ort_dylib()?;
    let mut slot = ORT_ENVIRONMENT
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(environment) = slot.as_ref() {
        return Ok(environment.clone());
    }
    let environment = ort::init()
        .build()
        .context("creating the ONNX Runtime environment")?;
    *slot = Some(environment.clone());
    Ok(environment)
}

/// Distilled MiniLM-L6 code reranker trained on `# <file_path>` and symbol headers.
pub const CODESAGE_RERANKER_HEADER_MODEL: &str = "IA0x00/codesage-reranker-minilm-l6-header";

/// 22-layer ModernBERT code reranker trained on the same headers. Its repository
/// has a CUDA graph only.
pub const CODESAGE_RERANKER_MODERNBERT_MODEL: &str =
    "IA0x00/codesage-reranker-modernbert-l22-header";

/// The reranker `codesage init` configures: a build without CUDA cannot run the
/// ModernBERT graph.
pub const fn default_reranker() -> &'static str {
    if cfg!(feature = "cuda") {
        CODESAGE_RERANKER_MODERNBERT_MODEL
    } else {
        CODESAGE_RERANKER_HEADER_MODEL
    }
}

/// Distilled 12-layer JinaBERT (ALiBi) code embedder trained with Qwen3 teachers.
pub const CODESAGE_EMBED_JINA_V2_12L_MODEL: &str = "IA0x00/codesage-embed-jina-v2-12l";

/// 6-layer code embedder trained to reproduce the 12-layer one's vectors.
pub const CODESAGE_EMBED_JINA_V2_6L_MODEL: &str = "IA0x00/codesage-embed-jina-v2-6l";

/// The embedder `codesage init` configures unless the user names another; see [`init_embedder`].
pub const DEFAULT_EMBEDDER: &str = CODESAGE_EMBED_JINA_V2_6L_MODEL;

const INIT_EMBEDDERS: &[&str] = &[
    CODESAGE_EMBED_JINA_V2_6L_MODEL,
    CODESAGE_EMBED_JINA_V2_12L_MODEL,
    "jinaai/jina-embeddings-v2-base-code",
    "sentence-transformers/all-MiniLM-L6-v2",
];

/// The embedder for a new project: the one named in the user-owned
/// `init-model` file beside `allowed-models`, else [`DEFAULT_EMBEDDER`].
pub fn init_embedder() -> Result<String> {
    let Some(path) = user_config_path("init-model") else {
        return Ok(DEFAULT_EMBEDDER.to_string());
    };
    let contents = match std::fs::read_to_string(&path) {
        Ok(contents) => contents,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(err) => return Err(err).with_context(|| format!("reading {}", path.display())),
    };
    init_embedder_from(&contents)
        .map(str::to_string)
        .with_context(|| format!("in {}", path.display()))
}

fn init_embedder_from(contents: &str) -> Result<&str> {
    let named = contents
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'));
    match named {
        None => Ok(DEFAULT_EMBEDDER),
        Some(model) if INIT_EMBEDDERS.contains(&model) => Ok(model),
        Some(model) => anyhow::bail!(
            "{model:?} is not an embedding model CodeSage can set up; use one of {INIT_EMBEDDERS:?}"
        ),
    }
}

/// Repo-local model names are untrusted: require an allowlisted model and
/// pinned hashes before native ONNX loading. Bypass requires both env eligibility
/// and a canonical project root in the user-owned allowlist; see
/// [`allow_any_model_from_env`].
const ALLOWED_MODELS: &[&str] = &[
    "sentence-transformers/all-MiniLM-L6-v2",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "IA0x00/codesage-reranker-minilm-l6-header",
    "IA0x00/codesage-reranker-modernbert-l22-header",
    "jinaai/jina-embeddings-v2-base-code",
    "IA0x00/codesage-embed-jina-v2-12l",
    "IA0x00/codesage-embed-jina-v2-6l",
];

/// Whether `model` was trained with `# <file_path>` and overlapping symbol
/// headers prepended to reranker inputs and expects header formatting plus
/// fused-query reranking by default unless overridden via environment variables.
pub fn reranker_prefers_code_defaults(model: &str) -> bool {
    model == CODESAGE_RERANKER_HEADER_MODEL || model == CODESAGE_RERANKER_MODERNBERT_MODEL
}

struct ModelPin {
    model: &'static str,
    /// Hugging Face repository the artifacts are fetched from. Differs from
    /// `model` where CodeSage loads graphs derived from the upstream model
    /// (`scripts/derive-jina-onnx.py`); the config keeps the upstream name.
    repo: &'static str,
    revision: &'static str,
    tokenizer_sha256: &'static str,
    /// `onnx/model.onnx`, which runs on every device. `None` for a repository
    /// with a CUDA graph only.
    onnx_sha256: Option<&'static str>,
    /// Required when this revision uses external weights. `None` forbids an
    /// on-disk sidecar: ORT loads adjacent weights independently of our fetches,
    /// so [`refuse_undeclared_sidecar`] must reject unverified leftovers.
    onnx_data_sha256: Option<&'static str>,
    /// Graph at the same revision that replaces `onnx/model.onnx` when the
    /// device selects the CUDA execution provider.
    cuda_onnx: Option<GraphPin>,
    /// Tokens an embedding input or a reranker pair is truncated to; bounded by
    /// the model's position embeddings.
    max_seq_length: usize,
    sizes: PinSizes,
}

/// Byte size of each pinned file, under the name of its digest. A download is
/// held to it.
struct PinSizes {
    tokenizer: u64,
    onnx: Option<u64>,
    onnx_data: Option<u64>,
    cuda_onnx: Option<u64>,
}

struct GraphPin {
    file: &'static str,
    sha256: &'static str,
}

/// Commit of the derived all-MiniLM-L6-v2 graphs (portable fp32 pooled plus an
/// ORT-fused fp16 CUDA graph), built from upstream revision
/// c9745ed1d9f207416be6d2e6f8de32d1f16199bf.
pub(crate) const MINILM_DERIVED_REVISION: &str = "292b973de823b96bb970cd40b233c8075427110d";

/// Commit of the derived jina-embeddings-v2-base-code graphs, built from
/// upstream revision 516f4baf13dec4ddddda8631e019b5737c8bc250.
pub(crate) const JINA_CODE_DERIVED_REVISION: &str = "211266c1a2fdf1191f617611af2cbef9b7a96944";

/// Commit of the ms-marco-MiniLM-L6-v2 graphs (upstream plus a fused fp16
/// CUDA graph), built from upstream revision
/// c5ee24cb16019beea0893ab7796b1df96625c6b8.
const MS_MARCO_DERIVED_REVISION: &str = "3a8dae18b7a92308d7d63b834f3bfa01bab02d32";

/// Commit of the distilled code reranker (opset-14 fp32 graph plus ORT-fused
/// fp16 CUDA graph), trained on `# <file_path>` and symbol headers from
/// `cross-encoder/ms-marco-MiniLM-L6-v2` with `Qwen/Qwen3-Reranker-4B` teacher
/// scores (`bench/reranker_distill/`).
const CODESAGE_RERANKER_HEADER_REVISION: &str = "082d5bf9f19f85d182433d94b8cd469a40a12dfb";

/// Commit of the 22-layer code reranker (fused fp16 CUDA graph only,
/// `scripts/derive-modernbert-reranker-onnx.py`), trained on the same headers
/// from `Alibaba-NLP/gte-reranker-modernbert-base` with
/// `Qwen/Qwen3-Reranker-4B` teacher scores.
const CODESAGE_RERANKER_MODERNBERT_REVISION: &str = "adfa785ffb4df98b3f0b443a94e4d46f23ac07f3";

/// Commit of the distilled 12-layer JinaBERT code embedder (portable fp32
/// pooled graph plus fused fp16 CUDA graph), trained from
/// `jinaai/jina-embeddings-v2-base-code` with `Qwen/Qwen3-Embedding-8B` and
/// `Qwen/Qwen3-Reranker-4B` teachers (`bench/embedder_distill/`).
const CODESAGE_EMBED_JINA_V2_12L_REVISION: &str = "80ac3e6b38fa61adf9114154839e358295f995d3";

/// Commit of the 6-layer code embedder (the same two graph kinds, built by
/// `bench/embedder_distill/export_jina_onnx.py`).
const CODESAGE_EMBED_JINA_V2_6L_REVISION: &str = "640bbe4cb757edbc359f144ec9614453dd8e9bcd";

const MODEL_PINS: &[ModelPin] = &[
    ModelPin {
        model: "sentence-transformers/all-MiniLM-L6-v2",
        repo: "IA0x00/all-MiniLM-L6-v2-codesage",
        revision: MINILM_DERIVED_REVISION,
        tokenizer_sha256: "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        onnx_sha256: Some("99154eb07d13eb3de6b2132a7f043195f53cc944f957f69710eed3dfcea62858"),
        onnx_data_sha256: None,
        cuda_onnx: Some(GraphPin {
            file: "onnx/model_cuda_fp16.onnx",
            sha256: "f46f5f118a6473f8da23c6b2856c97680abd2836f993b16d8fa3e2499f3eee88",
        }),
        max_seq_length: MAX_SEQ_LENGTH,
        sizes: PinSizes {
            tokenizer: 466_247,
            onnx: Some(90_405_885),
            onnx_data: None,
            cuda_onnx: Some(45_149_431),
        },
    },
    ModelPin {
        model: "cross-encoder/ms-marco-MiniLM-L6-v2",
        repo: "IA0x00/ms-marco-MiniLM-L6-v2-codesage",
        revision: MS_MARCO_DERIVED_REVISION,
        tokenizer_sha256: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        onnx_sha256: Some("5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a"),
        onnx_data_sha256: None,
        cuda_onnx: Some(GraphPin {
            file: "onnx/model_cuda_fp16.onnx",
            sha256: "32eef6d63e978aba96b6c4134b93b252eab2eb6ae3f8b1b5d15c96b4473f7eb2",
        }),
        max_seq_length: MAX_SEQ_LENGTH,
        sizes: PinSizes {
            tokenizer: 711_396,
            onnx: Some(91_011_230),
            onnx_data: None,
            cuda_onnx: Some(45_447_611),
        },
    },
    ModelPin {
        model: "IA0x00/codesage-reranker-minilm-l6-header",
        repo: "IA0x00/codesage-reranker-minilm-l6-header",
        revision: CODESAGE_RERANKER_HEADER_REVISION,
        tokenizer_sha256: "91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854",
        onnx_sha256: Some("13b6403998204c2f13fb46355bd9facca2fbb2ca35fd8ce17f746dc341089189"),
        onnx_data_sha256: None,
        cuda_onnx: Some(GraphPin {
            file: "onnx/model_cuda_fp16.onnx",
            sha256: "587a07d4b941234930eb1eabaeae6ab12cbd8d294df1d459fb29ee2f84f4a059",
        }),
        max_seq_length: MAX_SEQ_LENGTH,
        sizes: PinSizes {
            tokenizer: 711_649,
            onnx: Some(90_977_967),
            onnx_data: None,
            cuda_onnx: Some(45_447_589),
        },
    },
    ModelPin {
        model: "IA0x00/codesage-reranker-modernbert-l22-header",
        repo: "IA0x00/codesage-reranker-modernbert-l22-header",
        revision: CODESAGE_RERANKER_MODERNBERT_REVISION,
        tokenizer_sha256: "2aea6ff4701d063e7e029b6be695a1659f2caaa2ae4fb0e8b18285818271becd",
        onnx_sha256: None,
        onnx_data_sha256: None,
        cuda_onnx: Some(GraphPin {
            file: "onnx/model_cuda_fp16.onnx",
            sha256: "9ecc83873819ce0481ee788def35c63d7817724bf44d86ad32956e92079a2bf0",
        }),
        // The graph accepts 512. 384 costs little quality and saves a third of
        // the time on long chunks.
        max_seq_length: 384,
        sizes: PinSizes {
            tokenizer: 3_583_499,
            onnx: None,
            onnx_data: None,
            cuda_onnx: Some(301_609_283),
        },
    },
    ModelPin {
        model: "jinaai/jina-embeddings-v2-base-code",
        repo: "IA0x00/jina-embeddings-v2-base-code-codesage",
        revision: JINA_CODE_DERIVED_REVISION,
        tokenizer_sha256: "b01c78a902aa4facb2f47f95449f48e2f7bbfea5d2472ee2f6ce92323c6f86e5",
        onnx_sha256: Some("b38da98ce812d0f2c1057e734c138e058f3c4f0f2c7060855ef02f03bfb6f066"),
        onnx_data_sha256: None,
        cuda_onnx: Some(GraphPin {
            file: "onnx/model_cuda_fp16.onnx",
            sha256: "cc6736d11d8a73c174359e9263216ce55e98682763206ca3369860e8159dd59e",
        }),
        // ALiBi has no learned positions. Real C code in php-src runs a median
        // of 611 tokens per 1500-byte chunk; data tables are dropped by the
        // chunker before they reach the cap.
        max_seq_length: 1024,
        sizes: PinSizes {
            tokenizer: 2_561_316,
            onnx: Some(641_444_150),
            onnx_data: None,
            cuda_onnx: Some(320_724_771),
        },
    },
    ModelPin {
        model: "IA0x00/codesage-embed-jina-v2-12l",
        repo: "IA0x00/codesage-embed-jina-v2-12l",
        revision: CODESAGE_EMBED_JINA_V2_12L_REVISION,
        tokenizer_sha256: "b01c78a902aa4facb2f47f95449f48e2f7bbfea5d2472ee2f6ce92323c6f86e5",
        onnx_sha256: Some("1848cc92c9c6391aa91ecc66a3fdd4661ce73305dbc92b50175fb95e6d9c2366"),
        onnx_data_sha256: None,
        cuda_onnx: Some(GraphPin {
            file: "onnx/model_cuda_fp16.onnx",
            sha256: "93bc25c7a3584576e6f4e0b8d8d7e8d7400158dafe7a657b957979ad1a979535",
        }),
        max_seq_length: 1024,
        sizes: PinSizes {
            tokenizer: 2_561_316,
            onnx: Some(641_444_150),
            onnx_data: None,
            cuda_onnx: Some(320_724_771),
        },
    },
    ModelPin {
        model: "IA0x00/codesage-embed-jina-v2-6l",
        repo: "IA0x00/codesage-embed-jina-v2-6l",
        revision: CODESAGE_EMBED_JINA_V2_6L_REVISION,
        tokenizer_sha256: "b01c78a902aa4facb2f47f95449f48e2f7bbfea5d2472ee2f6ce92323c6f86e5",
        onnx_sha256: Some("c7e9fde78be573cd63d25aa20af40ff2f4ebf1310ec93545810b7fbfe47bf05a"),
        onnx_data_sha256: None,
        cuda_onnx: Some(GraphPin {
            file: "onnx/model_cuda_fp16.onnx",
            sha256: "348ebd77b1008b9f25077154a2563f011c439adabcbe378dea1b9e6076b8504c",
        }),
        max_seq_length: 1024,
        sizes: PinSizes {
            tokenizer: 2_561_316,
            onnx: Some(414_509_580),
            onnx_data: None,
            cuda_onnx: Some(207_265_630),
        },
    },
];

fn model_pin(model: &str) -> Option<&'static ModelPin> {
    MODEL_PINS.iter().find(|pin| pin.model == model)
}

/// The pin of `artifact` at exactly this repository commit. A download is
/// checked against it before the file gets its final name.
fn pinned_file(repo: &Repo, artifact: &str) -> Option<Pin<'static>> {
    MODEL_PINS
        .iter()
        .filter(|pin| pin.repo == repo.url() && pin.revision == repo.revision())
        .find_map(|pin| match artifact {
            "tokenizer.json" => Some((pin.tokenizer_sha256, pin.sizes.tokenizer)),
            ONNX_ARTIFACT => pin.onnx_sha256.zip(pin.sizes.onnx),
            ONNX_DATA_ARTIFACT => pin.onnx_data_sha256.zip(pin.sizes.onnx_data),
            _ => pin
                .cuda_onnx
                .as_ref()
                .filter(|graph| graph.file == artifact)
                .map(|graph| graph.sha256)
                .zip(pin.sizes.cuda_onnx),
        })
        .map(|(sha256, size)| Pin { sha256, size })
}

fn shell_quote(arg: &str) -> String {
    if !arg.is_empty()
        && arg.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'+' | b':' | b'@')
        })
    {
        return arg.to_string();
    }
    format!("'{}'", arg.replace('\'', "'\\''"))
}

fn needs_explicit_cache_dir(
    cache_dir: &Path,
    hf_home: Option<&OsStr>,
    home: Option<&OsStr>,
    hf_hub_cache: Option<&OsStr>,
    huggingface_hub_cache: Option<&OsStr>,
    xdg_cache_home: Option<&OsStr>,
) -> bool {
    if hf_home.is_some_and(|v| Path::new(v).join("hub") != cache_dir)
        || hf_hub_cache.is_some_and(|v| Path::new(v) != cache_dir)
        || huggingface_hub_cache.is_some_and(|v| Path::new(v) != cache_dir)
        || xdg_cache_home.is_some_and(|v| Path::new(v).join("huggingface").join("hub") != cache_dir)
    {
        return true;
    }
    let default_hub = home.filter(|home| !home.is_empty()).map(|home| {
        PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("hub")
    });
    default_hub.as_deref() != Some(cache_dir)
}

fn download_hint_command(
    repo: &str,
    revision: Option<&str>,
    files: &[&str],
    cache_dir: Option<&Path>,
    force_download: bool,
) -> String {
    let mut parts = vec!["hf".to_string(), "download".to_string(), shell_quote(repo)];
    parts.extend(files.iter().map(|file| shell_quote(file)));
    parts.push("--revision".to_string());
    parts.push(shell_quote(revision.unwrap_or("main")));
    if let Some(dir) = cache_dir {
        parts.push("--cache-dir".to_string());
        parts.push(shell_quote(&dir.to_string_lossy()));
    }
    if force_download {
        parts.push("--force-download".to_string());
    }
    parts.join(" ")
}

/// With no usable curl, name the command that fills the cache instead.
fn with_download_hint(
    error: anyhow::Error,
    repo: &str,
    revision: Option<&str>,
    files: &[&str],
    cache_dir: Option<&Path>,
    force_download: bool,
) -> anyhow::Error {
    if !error
        .chain()
        .any(|cause| cause.is::<crate::hf_client::CurlUnusable>())
    {
        return error;
    }
    let cache_dir = cache_dir.filter(|dir| {
        needs_explicit_cache_dir(
            dir,
            std::env::var_os("HF_HOME").as_deref(),
            std::env::var_os("HOME").as_deref(),
            std::env::var_os("HF_HUB_CACHE").as_deref(),
            std::env::var_os("HUGGINGFACE_HUB_CACHE").as_deref(),
            std::env::var_os("XDG_CACHE_HOME").as_deref(),
        )
    });
    let cache_dir = cache_dir.map(|dir| std::path::absolute(dir).unwrap_or_else(|_| dir.into()));
    let command =
        download_hint_command(repo, revision, files, cache_dir.as_deref(), force_download);
    error.context(format!(
        "cannot download the model; fill the cache with\n  {command}\nThe download failed"
    ))
}

/// The files a model load opens: the tokenizer, the ONNX graph, and the
/// external-weights sidecar when the repository ships one. Resolved by
/// [`resolve_model_artifacts`] through the same hf-hub lookups the session
/// loader performs, so a digest over these paths is a digest over the bytes
/// ONNX Runtime will execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArtifacts {
    pub tokenizer: PathBuf,
    pub onnx: PathBuf,
    pub onnx_data: Option<PathBuf>,
    /// The ONNX Runtime shared library a session would `dlopen`, on a
    /// target that loads it dynamically; `None` where the runtime is linked
    /// statically. Part of the artifact set because the runtime decides the
    /// graph partitioning and the kernels, so an upgraded library produces
    /// other vectors from unchanged model files.
    pub ort_runtime: Option<PathBuf>,
}

/// Metadata baseline captured during the verified session read so pooled and
/// foreground-memoized sessions can check cheaply (via `stat(2)` only, without
/// opening or reading weights) whether any artifact they depend on was replaced,
/// deleted, made unreadable, or gained an adjacent `model.onnx_data` since the
/// verified read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionReuseBaseline {
    loaded_artifacts: ModelArtifacts,
    loaded_reuse_key: Option<String>,
    configured_artifacts: Option<(ModelArtifacts, Option<String>)>,
}

impl SessionReuseBaseline {
    /// Build a baseline directly from on-disk metadata of `artifacts` (for tests
    /// that construct sessions without `load_onnx_session`).
    #[cfg(any(test, feature = "test-support"))]
    pub fn from_artifacts(artifacts: ModelArtifacts) -> Self {
        let loaded_reuse_key = artifacts.session_reuse_key();
        Self {
            loaded_artifacts: artifacts,
            loaded_reuse_key,
            configured_artifacts: None,
        }
    }

    /// True only when every artifact set captured during the verified read still
    /// matches its verified-read metadata on disk (including inode, mode, size,
    /// mtime, ctime, and absence of undeclared `model.onnx_data`).
    pub fn still_matches(&self) -> bool {
        let Some(expected_loaded) = self.loaded_reuse_key.as_deref() else {
            return false;
        };
        if self.loaded_artifacts.session_reuse_key().as_deref() != Some(expected_loaded) {
            return false;
        }
        if let Some((ref cfg_artifacts, ref cfg_expected)) = self.configured_artifacts {
            let Some(cfg_expected) = cfg_expected.as_deref() else {
                return false;
            };
            if cfg_artifacts.session_reuse_key().as_deref() != Some(cfg_expected) {
                return false;
            }
        }
        true
    }
}

fn format_artifact_reuse_part(
    label: &str,
    canonical: &Path,
    meta: &std::fs::Metadata,
) -> Option<String> {
    let modified = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(format!(
            "{label}={}:{}:{}:{:o}:{}:{}.{:09}:{}.{:09}",
            canonical.display(),
            meta.dev(),
            meta.ino(),
            meta.mode(),
            meta.len(),
            modified.as_secs(),
            modified.subsec_nanos(),
            meta.ctime(),
            meta.ctime_nsec(),
        ))
    }
    #[cfg(not(unix))]
    {
        Some(format!(
            "{label}={}:{}:{}.{:09}",
            canonical.display(),
            meta.len(),
            modified.as_secs(),
            modified.subsec_nanos(),
        ))
    }
}

fn build_verified_reuse_key(
    tokenizer_meta: Option<&crate::fingerprint::VerifiedFileMeta>,
    onnx_meta: Option<&crate::fingerprint::VerifiedFileMeta>,
    onnx_data_meta: Option<Option<&crate::fingerprint::VerifiedFileMeta>>,
    ort_part: Option<Option<&str>>,
) -> Option<String> {
    let mut parts = Vec::with_capacity(4);
    let (tok_canon, tok_meta) = tokenizer_meta?;
    parts.push(format_artifact_reuse_part(
        "tokenizer",
        tok_canon,
        tok_meta,
    )?);
    let (onnx_canon, onnx_meta) = onnx_meta?;
    parts.push(format_artifact_reuse_part("onnx", onnx_canon, onnx_meta)?);
    match onnx_data_meta {
        Some(Some((data_canon, data_meta))) => {
            parts.push(format_artifact_reuse_part(
                "onnx_data",
                data_canon,
                data_meta,
            )?);
        }
        Some(None) => return None,
        None => {}
    }
    match ort_part {
        Some(Some(part)) => parts.push(part.to_string()),
        Some(None) => return None,
        None => {}
    }
    if onnx_data_meta.is_none() {
        parts.push("sidecar=absent".to_string());
    }
    Some(parts.join(";"))
}

impl ModelArtifacts {
    /// Path, size, and mtime of every artifact: the same key the digest
    /// cache is invalidated by, without reading a byte. For a per-call
    /// change detector that must stay cheap; `None` when a file cannot be
    /// stat'ed or its path cannot be canonicalised.
    ///
    /// The path component is canonical (absolute, symlinks resolved), so a
    /// relative `HF_HOME` keys the same files as its absolute spelling, and
    /// the same relative spelling from another directory keys other files.
    pub fn stat_key(&self) -> Option<String> {
        let mut parts = Vec::new();
        for (label, path) in self.labelled_files() {
            let path = std::fs::canonicalize(path).ok()?;
            let meta = std::fs::metadata(&path).ok()?;
            let modified = meta
                .modified()
                .ok()?
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?;
            parts.push(format!(
                "{label}={}:{}:{}.{:09}",
                path.display(),
                meta.len(),
                modified.as_secs(),
                modified.subsec_nanos()
            ));
        }
        Some(parts.join(";"))
    }

    /// Cheap, in-memory metadata fingerprint for warm session reuse checks.
    /// Includes inode, mode, size, mtime, and ctime on Unix plus adjacent
    /// `model.onnx_data` presence when no sidecar is bound, without reading
    /// file contents so unreadable (`000`-mode) or replaced pinned files still
    /// invalidate resident sessions and reach `Embedder::new` cache repair.
    pub fn session_reuse_key(&self) -> Option<String> {
        let mut parts = Vec::new();
        for (label, path) in self.labelled_files() {
            let canonical = std::fs::canonicalize(path).ok()?;
            let meta = std::fs::metadata(&canonical).ok()?;
            parts.push(format_artifact_reuse_part(label, &canonical, &meta)?);
        }
        if self.onnx_data.is_none() {
            let sidecar = adjacent_sidecar_path(&self.onnx);
            match std::fs::symlink_metadata(&sidecar) {
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    parts.push("sidecar=absent".to_string());
                }
                Ok(_) => {
                    parts.push("sidecar=present".to_string());
                }
                Err(_) => return None,
            }
        }
        Some(parts.join(";"))
    }

    /// Every artifact with its label, in the fixed order a digest covers.
    pub fn labelled_files(&self) -> Vec<(&'static str, &Path)> {
        let mut files = vec![
            ("tokenizer", self.tokenizer.as_path()),
            ("onnx", self.onnx.as_path()),
        ];
        if let Some(data) = &self.onnx_data {
            files.push(("onnx_data", data.as_path()));
        }
        if let Some(runtime) = &self.ort_runtime {
            files.push(("ort_runtime", runtime.as_path()));
        }
        files
    }
}

/// The ONNX Runtime shared library a session built by this process would
/// load: the configured or discovered path passed directly to ort. `Ok(None)`
/// on a target that links the runtime statically. On a dynamic-loading
/// target an unlocated library is an error, never an absent component: the
/// loader would resolve a bare soname through the dynamic linker's search
/// path, and a fingerprint that cannot name the runtime it attests must not
/// vouch for the vectors.
pub fn ort_runtime_dylib() -> Result<Option<PathBuf>> {
    #[cfg(target_vendor = "apple")]
    {
        Ok(None)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        match &*ORT_DYLIB {
            SelectedOrtDylib::Path(path) => Ok(Some(path.clone())),
            SelectedOrtDylib::UnlocatedBareSoname(soname) => Err(bare_soname_error(soname)),
            SelectedOrtDylib::Unset => anyhow::bail!(
                "ONNX Runtime shared library not located (no ORT_DYLIB_PATH, no pip \
                 onnxruntime, nothing under /usr/lib or /usr/local/lib); set \
                 ORT_DYLIB_PATH to the libonnxruntime.so the embedder should load"
            ),
        }
    }
}

/// The revision a load of `model` resolves against: the pinned commit for a
/// validated model, the repository head under the per-project unpinned
/// bypass (see [`allow_any_model_from_env`]). The fingerprint and the
/// session loader must agree on this, or the fingerprint would digest files
/// the session never opens.
fn load_revision(model: &str, allow_any: bool) -> Option<&'static str> {
    load_pin(model, allow_any).map(|pin| pin.revision)
}

/// The Hugging Face repository a load of `model` fetches from: the pin's for
/// a validated model, the model name itself under the per-project unpinned
/// bypass.
fn load_repo(model: &str, allow_any: bool) -> &str {
    load_pin(model, allow_any).map_or(model, |pin| pin.repo)
}

/// The graph file a load of `model` on `device` opens: the pin's CUDA graph
/// when the device selects CUDA and the pin ships one, `onnx/model.onnx`
/// otherwise. The fingerprint and the loader both resolve through this, so a
/// device switch digests the graph that actually runs.
fn load_graph(model: &str, allow_any: bool, device: &str) -> Result<&'static str> {
    match load_pin(model, allow_any) {
        Some(pin) => Ok(pinned_graph(model, pin, graph_pin(Some(pin), device))?.0),
        None => Ok(ONNX_ARTIFACT),
    }
}

/// File and sha256 of the graph a pinned load opens.
fn pinned_graph(
    model: &str,
    pin: &ModelPin,
    cuda_graph: Option<&GraphPin>,
) -> Result<(&'static str, &'static str)> {
    if let Some(graph) = cuda_graph {
        return Ok((graph.file, graph.sha256));
    }
    let portable = pin.onnx_sha256.with_context(|| {
        format!(
            "{model} has a CUDA graph only: set [embedding] device = \"gpu\", or \
             reranker = \"{CODESAGE_RERANKER_HEADER_MODEL}\" for other devices"
        )
    })?;
    Ok((ONNX_ARTIFACT, portable))
}

/// Refuse a model that has no graph for `device`, without touching the network.
pub fn validate_model_device(model: &str, device: &str) -> Result<()> {
    load_graph(model, allow_any_model_from_env(), device).map(drop)
}

/// Tokens an input for `model` is truncated to.
pub fn max_seq_length(model: &str) -> usize {
    load_pin(model, allow_any_model_from_env()).map_or(MAX_SEQ_LENGTH, |pin| pin.max_seq_length)
}

fn graph_pin(pin: Option<&'static ModelPin>, device: &str) -> Option<&'static GraphPin> {
    pin.and_then(|pin| pin.cuda_onnx.as_ref())
        .filter(|_| wants_cuda(device))
}

/// The pin a load verifies against: the entry for a validated model, none
/// under the per-project unpinned bypass (see [`allow_any_model_from_env`]).
/// The fingerprint's revision and sidecar expectation and the loader's
/// derive from this one lookup, so they agree by construction.
fn load_pin(model: &str, allow_any: bool) -> Option<&'static ModelPin> {
    if allow_any { None } else { model_pin(model) }
}

/// What the pin a load verifies against says about the external-weights
/// sidecar. The one derivation the loader, the resolver, and the cache probe
/// share, so a pinned verdict can never be applied to an unpinned-bypass
/// resolution by one of them alone.
fn sidecar_expectation(model: &str, allow_any: bool) -> SidecarExpectation {
    SidecarExpectation::from_pin(load_pin(model, allow_any))
}

/// Expected combined artifact digest for a pinned allowlisted model under the
/// current authorization scope, derived from the canonical `ModelPin` SHA-256
/// hashes plus the resolved ONNX Runtime shared library digest without opening
/// cached model weights on disk.
///
/// Returns `Ok(None)` when the current scope runs unpinned (such as under
/// `CODESAGE_ALLOW_ANY_MODEL`), where pool/memo keys must digest the live disk
/// snapshot to detect ref advances or in-place edits. Keeping pinned pre-load
/// keys independent of cached weight reads avoids redundant multi-hundred-MB
/// passes and lets `Embedder::new` reach its single-pass verification + repair
/// path even when a cached blob is unreadable or corrupted.
pub fn pinned_model_artifact_digest(model: &str, device: &str) -> Result<Option<String>> {
    crate::config::validate_device(device)?;
    let allow_any = allow_any_model_from_env();
    validate_model_allowed(model, allow_any)?;
    let Some(pin) = load_pin(model, allow_any) else {
        return Ok(None);
    };
    let (_, graph_sha) = pinned_graph(model, pin, graph_pin(Some(pin), device))?;
    let ort_runtime = ort_runtime_dylib()?;
    let ort_sha = ort_runtime
        .as_deref()
        .map(|path| {
            crate::fingerprint::cached_file_digest(path)
                .with_context(|| format!("digesting model ort_runtime at {}", path.display()))
        })
        .transpose()?;
    Ok(Some(crate::fingerprint::combine_artifact_digests(
        pin.tokenizer_sha256,
        graph_sha,
        pin.onnx_data_sha256,
        ort_sha.as_deref(),
    )))
}

/// Locate exactly the files [`load_onnx_session`] would open for `model`,
/// downloading on a cache miss the way the loader does. The allowlist is
/// checked first, as the loader checks it: the model name comes from the
/// indexed repo's config, and an unvalidated name must not reach the network
/// through this path any more than through a session build. Performs no pin
/// verification: that is the loader's separate gate, and the semantic
/// fingerprint must reflect the bytes on disk whether or not they match a
/// pin.
pub fn resolve_model_artifacts(model: &str, device: &str) -> Result<ModelArtifacts> {
    let allow_any = allow_any_model_from_env();
    validate_model_allowed(model, allow_any)?;
    resolve_model_artifacts_at(
        load_repo(model, allow_any),
        load_revision(model, allow_any),
        load_graph(model, allow_any, device)?,
        sidecar_expectation(model, allow_any),
    )
}

/// Whether the local cache holds the tokenizer, the graph and any weights file
/// that a load of `model` on `device` opens. Never touches the network.
pub fn model_files_cached(model: &str, device: &str) -> bool {
    let allow_any = allow_any_model_from_env();
    let expectation = sidecar_expectation(model, allow_any);
    let weights_required = matches!(expectation, SidecarExpectation::Required);
    hf_cache_root_from_env()
        .zip(load_graph(model, allow_any, device).ok())
        .and_then(|(hub_root, graph)| {
            cached_model_artifacts_in_hub(
                &hub_root,
                load_repo(model, allow_any),
                load_revision(model, allow_any),
                graph,
                expectation,
                None,
            )
        })
        .is_some_and(|found| !weights_required || found.onnx_data.is_some())
}

/// The artifacts for `model` already present in the local hf-hub cache, at
/// the revision a load would open. Never touches the network: `None` when
/// the model is not allowlisted or the tokenizer or the graph is not cached
/// yet. Reads `refs/<revision>` once so every returned path belongs to one
/// snapshot commit even if an unpinned ref advances concurrently.
pub fn cached_model_artifacts(model: &str, device: &str) -> Option<ModelArtifacts> {
    let allow_any = allow_any_model_from_env();
    validate_model_allowed(model, allow_any).ok()?;
    let hub_root = hf_cache_root_from_env()?;
    let ort_runtime = ort_runtime_dylib().ok()?;
    cached_model_artifacts_in_hub(
        &hub_root,
        load_repo(model, allow_any),
        load_revision(model, allow_any),
        load_graph(model, allow_any, device).ok()?,
        sidecar_expectation(model, allow_any),
        ort_runtime,
    )
}

fn is_valid_snapshot_commit(commit: &str) -> bool {
    crate::hf_client::validate_commit_hash(commit).is_ok()
}

fn cached_model_artifacts_in_hub(
    hub_root: &Path,
    repo_id: &str,
    revision: Option<&str>,
    graph: &str,
    expectation: SidecarExpectation,
    ort_runtime: Option<PathBuf>,
) -> Option<ModelArtifacts> {
    let (repo, commit_hash) = match revision {
        Some(revision) if is_valid_snapshot_commit(revision) => (
            Repo::with_revision(repo_id.to_string(), revision.to_string()),
            revision.to_string(),
        ),
        Some(revision) => {
            let repo = Repo::with_revision(repo_id.to_string(), revision.to_string());
            let commit_hash = cached_ref_target(hub_root, &repo)?;
            if !is_valid_snapshot_commit(&commit_hash) {
                return None;
            }
            (repo, commit_hash)
        }
        None => {
            let repo = Repo::model(repo_id.to_string());
            let commit_hash = cached_ref_target(hub_root, &repo)?;
            if !is_valid_snapshot_commit(&commit_hash) {
                return None;
            }
            (repo, commit_hash)
        }
    };
    let snapshot = Cache::new(hub_root.to_path_buf())
        .repo(repo)
        .pointer_path(&commit_hash);
    let existing = |rel: &str| {
        let path = snapshot.join(rel);
        path.exists().then_some(path)
    };
    let tokenizer = existing("tokenizer.json")?;
    let onnx = existing(graph)?;
    // Match resolution's artifact set or every pass re-embeds. Resolution
    // rejects undeclared sidecars; this non-failing probe omits them.
    let onnx_data = match expectation {
        SidecarExpectation::Absent => None,
        SidecarExpectation::Required | SidecarExpectation::Unknown => existing(ONNX_DATA_ARTIFACT),
    };
    Some(ModelArtifacts {
        tokenizer,
        onnx,
        onnx_data,
        ort_runtime,
    })
}

/// Match hf-hub's HF_HOME precedence; `None` without HOME, never a panic.
/// Non-UTF-8 HF_HOME falls back to HOME; no passwd lookup is attempted.
/// Shared by the fetcher, cache-only probes, memo keys, and unpinned ref
/// observer so every cache operation watches the exact same hub directory.
fn hf_cache_root_from_env_values(
    hf_home: Option<&std::ffi::OsStr>,
    home: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    match hf_home.and_then(|v| v.to_str()) {
        Some(hf_home) => Some(PathBuf::from(hf_home).join("hub")),
        None => {
            let home = home.filter(|home| !home.is_empty())?;
            Some(
                PathBuf::from(home)
                    .join(".cache")
                    .join("huggingface")
                    .join("hub"),
            )
        }
    }
}

fn hf_cache_root_from_env() -> Option<PathBuf> {
    hf_cache_root_from_env_values(
        std::env::var_os("HF_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
}

#[cfg(test)]
fn hf_cache_from_env_values(
    hf_home: Option<&std::ffi::OsStr>,
    home: Option<&std::ffi::OsStr>,
) -> Option<Cache> {
    hf_cache_root_from_env_values(hf_home, home).map(Cache::new)
}

fn hf_cache_from_env() -> Option<Cache> {
    hf_cache_root_from_env().map(Cache::new)
}

const ONNX_ARTIFACT: &str = "onnx/model.onnx";
const ONNX_DATA_ARTIFACT: &str = "onnx/model.onnx_data";

/// What the pin says about `onnx/model.onnx_data` at the revision being
/// resolved. Every allowlisted model is pinned, so on a real deployment the
/// answer to "is there a sidecar?" costs no network request at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SidecarExpectation {
    /// The pin declares the sidecar and its hash: fetch it.
    Required,
    /// The pin declares this revision ships none. A HuggingFace revision is
    /// an immutable commit, so the declaration cannot go stale: no fetch, no
    /// file-list probe, no network. One `fs::metadata` on the path ONNX
    /// Runtime would load a sidecar from, and a refusal if a file is there
    /// (`refuse_undeclared_sidecar`).
    Absent,
    /// No pin (per-project unpinned bypass, or an allowlisted model without
    /// a pin entry): fetch, and fall back to the hub's file list when that
    /// fetch fails.
    Unknown,
}

impl SidecarExpectation {
    fn from_pin(pin: Option<&ModelPin>) -> Self {
        match pin {
            Some(ModelPin {
                onnx_data_sha256: Some(_),
                ..
            }) => Self::Required,
            Some(ModelPin {
                onnx_data_sha256: None,
                ..
            }) => Self::Absent,
            None => Self::Unknown,
        }
    }
}

/// Tokenizer, graph, and optional external-weights sidecar, in that order.
type ArtifactPaths = (PathBuf, PathBuf, Option<PathBuf>);

/// Effective hub cache root (from [`hf_cache_root_from_env`]), model, revision,
/// and graph: everything that decides which snapshot files a resolution lands on.
/// Derived from the exact same root the fetcher uses, including when `HF_HOME`
/// is non-UTF-8 and falls back to `HOME`.
type ArtifactKey = (Option<PathBuf>, String, Option<String>, &'static str);

/// One memo entry. `sidecar` is `None` while the sidecar outcome is
/// unresolved (a pinned sidecar's fetch failed, or an unpinned one's fetch
/// failed and the hub's file list either names the file or could not be
/// retrieved), `Some(None)` once the pin or the file list established that
/// the revision does not ship it, and `Some(Some(path))` once it was
/// fetched.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ArtifactMemo {
    tokenizer: PathBuf,
    onnx: PathBuf,
    sidecar: Option<Option<PathBuf>>,
    /// Live local `refs/main` content observed when caching an unpinned
    /// (`revision == None`) resolution, matching `hf-hub`'s raw ref read.
    observed_ref: Option<String>,
    /// Single snapshot commit resolved for an unpinned entry, retained so a
    /// partial memo hit (`sidecar == None`) retries the sidecar against the
    /// exact same commit rather than floating `main`.
    resolved_commit: Option<String>,
}

// Memoize snapshot paths to avoid repeated hub-client construction on queries.
// Refetches preserve paths; content digests separately track size and mtime.
// Follow symlinks when checking existence so deleted blobs invalidate the memo.
static ARTIFACT_PATHS: OnceLock<Mutex<HashMap<ArtifactKey, ArtifactMemo>>> = OnceLock::new();

fn artifact_paths_memo() -> &'static Mutex<HashMap<ArtifactKey, ArtifactMemo>> {
    ARTIFACT_PATHS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Read `refs/<revision>` verbatim, matching `hf-hub::CacheRepo::get` (which
/// uses `std::fs::read_to_string` without trimming).
fn cached_ref_target(hub_root: &Path, repo: &Repo) -> Option<String> {
    let ref_path = hub_root
        .join(repo.folder_name())
        .join("refs")
        .join(repo.revision());
    std::fs::read_to_string(ref_path).ok()
}

fn cached_unpinned_ref_target(hub_root: Option<&Path>, repo: &str) -> Option<String> {
    cached_ref_target(hub_root?, &Repo::model(repo.to_string()))
}

/// Extract a strictly validated 40- or 64-character ASCII-hex `<commit>` from
/// `<hub_root>/<repo_folder>/snapshots/<commit>/<artifact_rel>` without
/// normalizing redundant path components such as `.` or `//`.
fn snapshot_commit_for_artifact(
    hub_root: Option<&Path>,
    repo: &str,
    artifact_path: &Path,
    artifact_rel: &str,
) -> Option<String> {
    let snapshots_dir = hub_root?
        .join(Repo::model(repo.to_string()).folder_name())
        .join("snapshots");
    #[cfg(unix)]
    let commit = {
        use std::os::unix::ffi::OsStrExt;
        let prefix = snapshots_dir.as_os_str().as_bytes();
        let full = artifact_path.as_os_str().as_bytes();
        let after_prefix = full.strip_prefix(prefix)?.strip_prefix(b"/")?;
        let commit_bytes = after_prefix
            .strip_suffix(artifact_rel.as_bytes())?
            .strip_suffix(b"/")?;
        std::str::from_utf8(commit_bytes).ok()?
    };
    #[cfg(not(unix))]
    let commit = {
        let prefix = snapshots_dir.to_str()?;
        let full = artifact_path.to_str()?;
        let after_prefix = full
            .strip_prefix(prefix)?
            .strip_prefix(['/', std::path::MAIN_SEPARATOR])?;
        let rel_win = artifact_rel.replace('/', "\\");
        let before_rel = after_prefix
            .strip_suffix(artifact_rel)
            .or_else(|| after_prefix.strip_suffix(rel_win.as_str()))?;
        before_rel.strip_suffix(['/', std::path::MAIN_SEPARATOR])?
    };
    is_valid_snapshot_commit(commit).then(|| commit.to_string())
}

fn memoized_artifacts(key: &ArtifactKey) -> Option<ArtifactMemo> {
    let current_ref = if key.2.is_none() {
        cached_unpinned_ref_target(key.0.as_deref(), &key.1)
    } else {
        None
    };
    let mut memo = artifact_paths_memo()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let entry = memo.get(key)?;
    if key.2.is_none() && entry.observed_ref != current_ref {
        tracing::debug!(
            model = %key.1,
            cached_ref = ?entry.observed_ref,
            current_ref = ?current_ref,
            "unpinned model ref changed on disk; invalidating memoized artifact paths"
        );
        memo.remove(key);
        return None;
    }
    let unreadable = [&entry.tokenizer, &entry.onnx]
        .into_iter()
        .chain(entry.sidecar.iter().flatten())
        .find_map(|path| std::fs::metadata(path).err().map(|e| (path.clone(), e)));
    match unreadable {
        None => Some(entry.clone()),
        Some((path, error)) => {
            // Invalidate on any stat error; log the cause to distinguish
            // eviction from persistent access failures.
            tracing::debug!(
                path = %path.display(),
                error = %error,
                "memoized model artifact path no longer stats; dropping the entry so the next resolution re-fetches"
            );
            memo.remove(key);
            None
        }
    }
}

/// Memoize paths while their files exist; tokenizer/graph failures cache nothing.
/// Pinned absence is checked on disk even on memo hits. Failed required-sidecar
/// fetches remain unresolved and retry on the next call.
///
/// For unpinned resolutions (`revision == None`), the tokenizer fetch resolves
/// one snapshot commit and pins graph, sidecar, and absence checks to that same
/// commit so concurrent ref moves can neither return nor cache a mixed tuple.
///
/// Unpinned fetch errors cannot prove absence: an HTTP error and a network
/// failure look alike here. Only the revision's file list can settle absence. An unavailable
/// list or a listed-but-unfetched sidecar leaves that sidecar retryable.
/// Never hold the memo lock across network calls; racing first calls may refetch.
struct HfArtifactRequest<'a> {
    hub_root: Option<&'a Path>,
    model: &'a str,
    revision: Option<&'a str>,
    graph: &'static str,
    expectation: SidecarExpectation,
    require_snapshot_commit: bool,
}

fn resolve_hf_artifact_paths_with_revision(
    req: HfArtifactRequest<'_>,
    mut fetch: impl FnMut(Option<&str>, &'static str) -> Result<PathBuf>,
    sidecar_listed: impl FnOnce(Option<&str>) -> Result<bool>,
) -> Result<ArtifactPaths> {
    let HfArtifactRequest {
        hub_root,
        model,
        revision,
        graph,
        expectation,
        require_snapshot_commit,
    } = req;
    let key = (
        hub_root.map(Path::to_path_buf),
        model.to_string(),
        revision.map(str::to_string),
        graph,
    );
    let pre_ref = if revision.is_none() {
        cached_unpinned_ref_target(hub_root, model)
    } else {
        None
    };
    let (tokenizer, onnx, resolved_commit) = match memoized_artifacts(&key) {
        Some(ArtifactMemo {
            tokenizer,
            onnx,
            sidecar: Some(sidecar),
            ..
        }) => {
            if expectation == SidecarExpectation::Absent {
                refuse_undeclared_sidecar(&onnx)?;
            }
            return Ok((tokenizer, onnx, sidecar));
        }
        Some(ArtifactMemo {
            tokenizer,
            onnx,
            sidecar: None,
            resolved_commit,
            ..
        }) => {
            let commit = resolved_commit.or_else(|| {
                revision
                    .is_none()
                    .then(|| {
                        snapshot_commit_for_artifact(hub_root, model, &tokenizer, "tokenizer.json")
                    })
                    .flatten()
            });
            if revision.is_none() && require_snapshot_commit && commit.is_none() {
                anyhow::bail!(
                    "unpinned model {model:?} tokenizer at {} is outside a single valid \
                     HuggingFace snapshot commit; refusing to query floating ref `main`",
                    tokenizer.display()
                );
            }
            (tokenizer, onnx, commit)
        }
        None => {
            let tokenizer = fetch(revision, "tokenizer.json")?;
            let resolved_commit = if revision.is_none() {
                snapshot_commit_for_artifact(hub_root, model, &tokenizer, "tokenizer.json")
            } else {
                None
            };
            if revision.is_none() && require_snapshot_commit && resolved_commit.is_none() {
                anyhow::bail!(
                    "unpinned model {model:?} resolved tokenizer at {} outside a single valid \
                     HuggingFace snapshot commit under {}; refusing to fetch remaining artifacts \
                     against floating ref `main`",
                    tokenizer.display(),
                    hub_root.map_or_else(|| "<unset>".to_string(), |p| p.display().to_string())
                );
            }
            let effective_rev = revision.or(resolved_commit.as_deref());
            let onnx = fetch(effective_rev, graph)?;
            if let Some(ref expected_commit) = resolved_commit {
                let onnx_commit = snapshot_commit_for_artifact(hub_root, model, &onnx, graph);
                ensure!(
                    onnx_commit.as_deref() == Some(expected_commit.as_str()),
                    "unpinned model {model:?} resolved mixed snapshot revisions \
                     (tokenizer at {expected_commit:?}, {graph} at {onnx_commit:?})"
                );
            }
            (tokenizer, onnx, resolved_commit)
        }
    };
    let effective_rev = revision.or(resolved_commit.as_deref());
    // Keep fetch diagnostics: ORT's later external-data error omits this cause.
    let sidecar = match expectation {
        SidecarExpectation::Absent => {
            refuse_undeclared_sidecar(&onnx)?;
            Some(None)
        }
        SidecarExpectation::Required => match fetch(effective_rev, ONNX_DATA_ARTIFACT) {
            Ok(path) => {
                if let Some(ref expected_commit) = resolved_commit {
                    let sidecar_commit =
                        snapshot_commit_for_artifact(hub_root, model, &path, ONNX_DATA_ARTIFACT);
                    ensure!(
                        sidecar_commit.as_deref() == Some(expected_commit.as_str()),
                        "unpinned model {model:?} resolved mixed snapshot revisions \
                         (tokenizer at {expected_commit:?}, {ONNX_DATA_ARTIFACT} at {sidecar_commit:?})"
                    );
                }
                Some(Some(path))
            }
            Err(fetch_error) => {
                tracing::debug!(
                    error = %fetch_error,
                    "onnx/model.onnx_data is pinned but its fetch failed; will retry on the next resolution"
                );
                None
            }
        },
        SidecarExpectation::Unknown => match fetch(effective_rev, ONNX_DATA_ARTIFACT) {
            Ok(path) => {
                if let Some(ref expected_commit) = resolved_commit {
                    let sidecar_commit =
                        snapshot_commit_for_artifact(hub_root, model, &path, ONNX_DATA_ARTIFACT);
                    ensure!(
                        sidecar_commit.as_deref() == Some(expected_commit.as_str()),
                        "unpinned model {model:?} resolved mixed snapshot revisions \
                         (tokenizer at {expected_commit:?}, {ONNX_DATA_ARTIFACT} at {sidecar_commit:?})"
                    );
                }
                Some(Some(path))
            }
            Err(fetch_error) => match sidecar_listed(effective_rev) {
                Ok(false) => {
                    tracing::debug!(
                        error = %fetch_error,
                        "onnx/model.onnx_data is not in the repository's file list (normal for small models); memoized as absent"
                    );
                    Some(None)
                }
                Ok(true) => {
                    tracing::debug!(
                        error = %fetch_error,
                        "onnx/model.onnx_data is listed in the repository but its fetch failed; will retry on the next resolution"
                    );
                    None
                }
                Err(list_error) => {
                    tracing::debug!(
                        fetch_error = %fetch_error,
                        list_error = %list_error,
                        "onnx/model.onnx_data fetch failed and the repository's file list is unavailable; will retry on the next resolution"
                    );
                    None
                }
            },
        },
    };
    let post_ref = if revision.is_none() {
        cached_unpinned_ref_target(hub_root, model)
    } else {
        None
    };
    let can_memoize = if revision.is_some() {
        true
    } else if let Some(ref commit) = resolved_commit {
        post_ref.as_deref() == Some(commit.as_str())
    } else {
        pre_ref == post_ref
    };
    let entry = ArtifactMemo {
        tokenizer,
        onnx,
        sidecar,
        observed_ref: post_ref,
        resolved_commit,
    };
    if can_memoize {
        artifact_paths_memo()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, entry.clone());
    }
    Ok((entry.tokenizer, entry.onnx, entry.sidecar.flatten()))
}

#[cfg(test)]
fn resolve_hf_artifact_paths(
    hub_root: Option<&Path>,
    model: &str,
    revision: Option<&str>,
    graph: &'static str,
    expectation: SidecarExpectation,
    mut fetch: impl FnMut(&'static str) -> Result<PathBuf>,
    sidecar_listed: impl FnOnce() -> Result<bool>,
) -> Result<ArtifactPaths> {
    resolve_hf_artifact_paths_with_revision(
        HfArtifactRequest {
            hub_root,
            model,
            revision,
            graph,
            expectation,
            require_snapshot_commit: false,
        },
        |_, artifact| fetch(artifact),
        |_| sidecar_listed(),
    )
}

/// Refuse a `model.onnx_data` next to the graph when the pin declares this
/// revision ships none. One stat, no network. A stat failure other than
/// `NotFound` is refused too: the check cannot vouch for a path it cannot inspect.
fn refuse_undeclared_sidecar(onnx: &Path) -> Result<()> {
    refuse_sidecar_beside_graph(
        onnx,
        "CodeSage's model pin declares no external-weights sidecar for this revision; \
         the file is unverified and refused. Remove it, or update the model pin deliberately.",
    )
}

/// Refuse a `model.onnx_data` next to the graph when the resolved artifact set
/// (pinned or unpinned) carries no external-weights sidecar, so an undigested
/// sidecar on disk cannot silently accompany the graph.
fn refuse_undigested_sidecar(onnx: &Path) -> Result<()> {
    refuse_sidecar_beside_graph(
        onnx,
        "no external-weights sidecar was resolved or included in the session digest; \
         refusing to load with an undigested sidecar on disk. Remove it or resolve the \
         sidecar cleanly before loading.",
    )
}

fn adjacent_sidecar_path(onnx: &Path) -> PathBuf {
    onnx.parent()
        .unwrap_or(Path::new(""))
        .join("model.onnx_data")
}

fn refuse_sidecar_beside_graph(onnx: &Path, reason: &str) -> Result<()> {
    let sidecar = adjacent_sidecar_path(onnx);
    // Use symlink_metadata so a dangling symlink named model.onnx_data next to
    // the graph is detected and refused rather than treated as absent.
    match std::fs::symlink_metadata(&sidecar) {
        Ok(_) => anyhow::bail!(
            "found {} next to the ONNX graph, but {reason}",
            sidecar.display()
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| {
            format!(
                "checking for an undeclared external-weights sidecar at {}",
                sidecar.display()
            )
        }),
    }
}

fn resolve_model_artifacts_at(
    repo: &str,
    revision: Option<&str>,
    graph: &'static str,
    expectation: SidecarExpectation,
) -> Result<ModelArtifacts> {
    let hub_root = hf_cache_root_from_env();
    let cache = hub_root.clone().map(Cache::new);
    let mut files = vec!["tokenizer.json", graph];
    if expectation != SidecarExpectation::Absent {
        files.push(ONNX_DATA_ARTIFACT);
    }
    let (tokenizer, onnx, onnx_data) = resolve_hf_artifact_paths_with_revision(
        HfArtifactRequest {
            hub_root: hub_root.as_deref(),
            model: repo,
            revision,
            graph,
            expectation,
            require_snapshot_commit: true,
        },
        |effective_rev, artifact| match (revision, effective_rev) {
            (None, Some(commit)) => {
                hf_get_model_file_at_commit_in_cache(cache.clone(), repo, commit, artifact)
            }
            _ => hf_get_model_file_in_cache(cache.clone(), repo, effective_rev, artifact),
        },
        |effective_rev| hf_sidecar_listed_in_cache(cache.clone(), repo, effective_rev),
    )
    .map_err(|error| {
        with_download_hint(error, repo, revision, &files, hub_root.as_deref(), false)
    })?;
    Ok(ModelArtifacts {
        tokenizer,
        onnx,
        onnx_data,
        ort_runtime: ort_runtime_dylib()?,
    })
}

/// A request's model policy, resolved from its canonical project rather than the
/// daemon's working directory. Resolve again for each operation so revocation
/// also applies to resident sessions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelAuthorization {
    root: Option<PathBuf>,
    allow_any: bool,
}

thread_local! {
    static MODEL_AUTHORIZATION: std::cell::RefCell<Option<ModelAuthorization>> = const {
        std::cell::RefCell::new(None)
    };
}

impl ModelAuthorization {
    #[cfg(test)]
    pub(crate) fn pinned() -> Self {
        Self {
            root: None,
            allow_any: false,
        }
    }

    pub fn for_project(root: &Path) -> Self {
        let root = std::fs::canonicalize(root).ok();
        let allow_any = allow_any_eligible_from_env()
            && root.as_deref().is_some_and(project_allow_any_opted_in);
        Self { root, allow_any }
    }

    /// Validate before looking up a resident session, including after revocation.
    /// Pinned allowlisted models share one resident session across projects;
    /// unpinned bypasses stay isolated per canonical project root so revoking
    /// one project never shares a session with another.
    pub fn pool_key(&self, model: &str) -> Result<String> {
        validate_model_allowed(model, self.allow_any)?;
        if self.allow_any {
            Ok(format!("{:?}|unpinned:true", self.root))
        } else {
            Ok("pinned".to_string())
        }
    }

    /// Bind all nested synchronous model/artifact/fingerprint operations to this
    /// request. Never span an async suspension or expect propagation to a spawned
    /// thread: establish a fresh scope there. Restores the outer scope on unwind.
    pub fn scope<T>(&self, operation: impl FnOnce() -> T) -> T {
        struct Restore(Option<ModelAuthorization>);
        impl Drop for Restore {
            fn drop(&mut self) {
                MODEL_AUTHORIZATION.with(|slot| {
                    slot.replace(self.0.take());
                });
            }
        }
        let _restore = Restore(MODEL_AUTHORIZATION.with(|slot| slot.replace(Some(self.clone()))));
        operation()
    }

    /// Policy of the current synchronous operation; cwd discovery is reserved
    /// for standalone callers that did not supply a requested project.
    pub fn current() -> Self {
        MODEL_AUTHORIZATION
            .with(|slot| slot.borrow().clone())
            .unwrap_or_else(|| {
                current_project_root().map_or(
                    Self {
                        root: None,
                        allow_any: false,
                    },
                    |root| Self::for_project(&root),
                )
            })
    }
}

/// Bypass requires CODESAGE_ALLOW_ANY_MODEL plus the project's canonical root
/// in the user-owned allowlist (one path per line; blanks and # comments ignored).
/// Repo-local opt-in would let a cloned repo authorize its own ONNX graph.
/// An explicit request scope wins; only standalone callers fall back to cwd.
/// See [`user_config_path`] for the external configuration location.
pub fn allow_any_model_from_env() -> bool {
    ModelAuthorization::current().allow_any
}

/// Raw eligibility signal behind [`allow_any_model_from_env`]: the env var
/// alone. Process-global: never consult it directly on a load path; loads
/// require the per-project opt-in on top.
fn allow_any_eligible_from_env() -> bool {
    matches!(
        std::env::var("CODESAGE_ALLOW_ANY_MODEL").as_deref(),
        Ok("1") | Ok("true")
    )
}

/// Nearest ancestor of the process working directory holding a `.codesage/`
/// directory, if any. `None` outside a project or when the cwd is unknown:
/// callers fail closed.
fn current_project_root() -> Option<PathBuf> {
    find_project_root_from(&std::env::current_dir().ok()?)
}

fn find_project_root_from(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|dir| dir.join(".codesage").is_dir())
        .map(Path::to_path_buf)
}

/// Whether `root` is opted in: its canonical path is listed in the
/// user-owned allowlist file. A missing or unreadable file, or an
/// unresolvable config home (notably HOME-less daemon environments; see
/// [`hf_cache_from_env`]), is "not listed": fail closed, never panic.
fn project_allow_any_opted_in(root: &Path) -> bool {
    let Ok(canonical) = std::fs::canonicalize(root) else {
        return false;
    };
    let Some(path) = user_config_path(ALLOWED_MODELS_FILE) else {
        return false;
    };
    let Ok(contents) = std::fs::read_to_string(&path) else {
        return false;
    };
    allow_any_for_project_root(Some(&canonical), true, &contents)
}

const ALLOWED_MODELS_FILE: &str = "allowed-models";

/// A user-owned CodeSage configuration file, or `None` when no config home
/// resolves. `$XDG_CONFIG_HOME/codesage/<file>` wins when set and non-empty,
/// else `$HOME/.config/codesage/<file>`.
/// Read with `var_os` exactly like [`hf_cache_from_env`], so a non-UTF-8
/// value falls back the same way instead of erroring.
fn user_config_path(file: &str) -> Option<PathBuf> {
    user_config_path_from(
        std::env::var_os("XDG_CONFIG_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
        file,
    )
}

fn user_config_path_from(
    xdg_config_home: Option<&OsStr>,
    home: Option<&OsStr>,
    file: &str,
) -> Option<PathBuf> {
    let config_home = match xdg_config_home.filter(|v| !v.is_empty()) {
        Some(xdg) => PathBuf::from(xdg),
        None => PathBuf::from(home.filter(|v| !v.is_empty())?).join(".config"),
    };
    Some(config_home.join("codesage").join(file))
}

/// Pure core: does `contents` (the allowlist file) name `canonical_root`?
/// Blank lines and `#` comments are ignored; entries compare as paths, so a
/// trailing slash on either side still matches.
fn project_listed_in_allowlist(canonical_root: &Path, contents: &str) -> bool {
    contents.lines().any(|line| {
        let line = line.trim();
        !line.is_empty() && !line.starts_with('#') && Path::new(line) == canonical_root
    })
}

/// Require both env eligibility and an explicitly allowlisted project.
fn allow_any_for_project_root(
    project_root: Option<&Path>,
    eligible: bool,
    allowlist_contents: &str,
) -> bool {
    eligible
        && project_root.is_some_and(|root| project_listed_in_allowlist(root, allowlist_contents))
}

/// Message for the loud warning emitted when a load proceeds unpinned: names
/// the model and the resolved revision (`None` is the floating repository
/// head; the bypass never pins).
fn unpinned_load_message(model: &str, revision: Option<&str>) -> String {
    format!(
        "loading model {model:?} outside the validated-model pin set at {} — no hash \
         verification will run; the bytes ONNX Runtime executes are whatever the hub serves. \
         Bypass is active for this project (CODESAGE_ALLOW_ANY_MODEL plus project opt-in): \
         only use models you trust.",
        revision.map_or_else(
            || "the floating repository head (unpinned)".to_string(),
            |rev| format!("pinned revision {rev:?}")
        )
    )
}

pub fn validate_model_allowed(model: &str, allow_any: bool) -> Result<()> {
    if allow_any || ALLOWED_MODELS.contains(&model) {
        return Ok(());
    }
    anyhow::bail!(
        "model {model:?} is not on CodeSage's validated-model allowlist. \
         The model name comes from the project's .codesage/config.toml, which \
         is untrusted when the repo isn't yours — an arbitrary name would \
         download and execute an attacker-chosen ONNX graph inside ONNX \
         Runtime. Validated models: {ALLOWED_MODELS:?}. To experiment with \
         another model you trust, set CODESAGE_ALLOW_ANY_MODEL=1 AND list \
         this project's canonical root in {}.",
        user_allowlist_display()
    )
}

/// Where [`validate_model_allowed`] tells the user to opt their project in:
/// the resolved allowlist path, or the `~` shorthand when no config home
/// resolves (e.g. HOME-less environments) so the error still names the file.
pub fn user_allowlist_display() -> String {
    user_config_path(ALLOWED_MODELS_FILE).map_or_else(
        || "~/.config/codesage/allowed-models".to_string(),
        |path| path.display().to_string(),
    )
}

#[cfg(test)]
fn verify_model_artifact_sha256(
    model: &str,
    artifact: &str,
    path: &Path,
    expected: &str,
) -> Result<()> {
    let actual = crate::fingerprint::fresh_file_digest(path)
        .with_context(|| format!("reading {artifact} for pinned model {model:?}"))?;
    if actual != expected {
        anyhow::bail!(
            "pinned model artifact hash mismatch for {model:?} {artifact}: \
             expected sha256 {expected}, got {actual}. Refusing to load cached/downloaded \
             bytes into ONNX Runtime; clear the HuggingFace cache or update CodeSage's model pin deliberately."
        );
    }
    Ok(())
}

/// One-retry policy for pinned-artifact verification. A first hash mismatch
/// is usually local cache corruption (bit rot, truncated write), so the
/// cached file is evicted and fetched fresh; a mismatch on the freshly
/// fetched bytes is the supply-chain signal the pins exist to catch and
/// stays a hard failure.
#[cfg(test)]
fn verify_with_refetch<P>(
    cached: P,
    mut verify: impl FnMut(&P) -> Result<()>,
    evict: impl FnOnce(&P) -> Result<()>,
    refetch: impl FnOnce() -> Result<P>,
) -> Result<P> {
    let Err(cache_err) = verify(&cached) else {
        return Ok(cached);
    };
    evict(&cached).with_context(|| {
        format!("evicting cached artifact that failed verification: {cache_err}")
    })?;
    let fresh = refetch()?;
    verify(&fresh).context(
        "artifact hash still mismatched after evicting the cached copy and re-downloading once",
    )?;
    Ok(fresh)
}

/// Remove a failing cached snapshot pointer so the next fetch re-downloads and
/// re-links it. Never unlinks the target blob under `blobs/`: content-addressed
/// blobs may be shared with another already-verified snapshot (e.g., if a wrong
/// graph download returned the tokenizer's bytes) or locked by a concurrent
/// download. The locked downloader (`HfClient::download`) verifies or repairs
/// the blob itself under its lock and atomically replaces the snapshot link.
fn evict_cached_artifact(path: &Path) -> Result<()> {
    // Purge before refetch: identical size/mtime must not reuse the old digest.
    crate::fingerprint::forget_cached_digest(path);
    if let Ok(target) = std::fs::read_link(path) {
        let blob = if target.is_absolute() {
            target
        } else {
            path.parent().unwrap_or(Path::new("")).join(target)
        };
        crate::fingerprint::forget_cached_digest(&blob);
    }
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("removing cached artifact {}", path.display())),
    }
}

fn validate_pinned_sidecar_presence(
    model: &str,
    pin: &ModelPin,
    artifacts: &ModelArtifacts,
) -> Result<()> {
    match (pin.onnx_data_sha256, &artifacts.onnx_data) {
        (Some(_), None) => {
            anyhow::bail!(
                "pinned model {model:?} requires onnx/model.onnx_data at revision {}, but it was not downloaded",
                pin.revision
            );
        }
        (None, Some(path)) => {
            anyhow::bail!(
                "pinned model {model:?} unexpectedly resolved onnx/model.onnx_data at {}; refusing unpinned sidecar",
                path.display()
            );
        }
        _ => Ok(()),
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct PinnedRepairNeeds {
    tokenizer: bool,
    onnx: bool,
    onnx_data: bool,
}

impl PinnedRepairNeeds {
    fn any(self) -> bool {
        self.tokenizer || self.onnx || self.onnx_data
    }
}

/// Evict and re-download once ONLY the pinned artifacts whose pass-1 read or
/// buffer digest verification failed. Returns `Ok(None)` when `needs` is empty.
fn repair_pinned_model_artifacts(
    model: &str,
    pin: &ModelPin,
    graph: Option<&GraphPin>,
    mut artifacts: ModelArtifacts,
    needs: PinnedRepairNeeds,
) -> Result<Option<ModelArtifacts>> {
    let mut repaired = false;
    let hub_root = hf_cache_root_from_env();
    let fetch = |file: &'static str| {
        hf_get_model_file(pin.repo, Some(pin.revision), file).map_err(|error| {
            with_download_hint(
                error,
                pin.repo,
                Some(pin.revision),
                &[file],
                hub_root.as_deref(),
                true,
            )
        })
    };
    if needs.tokenizer {
        tracing::warn!(
            model,
            artifact = "tokenizer.json",
            path = %artifacts.tokenizer.display(),
            "cached model artifact failed verification; evicting and re-downloading once"
        );
        evict_cached_artifact(&artifacts.tokenizer)?;
        artifacts.tokenizer = fetch("tokenizer.json")?;
        repaired = true;
    }
    let graph_file = graph.map_or(ONNX_ARTIFACT, |g| g.file);
    if needs.onnx {
        tracing::warn!(
            model,
            artifact = graph_file,
            path = %artifacts.onnx.display(),
            "cached model artifact failed verification; evicting and re-downloading once"
        );
        evict_cached_artifact(&artifacts.onnx)?;
        artifacts.onnx = fetch(graph_file)?;
        repaired = true;
    }
    if needs.onnx_data
        && let Some(path) = &artifacts.onnx_data
    {
        tracing::warn!(
            model,
            artifact = ONNX_DATA_ARTIFACT,
            path = %path.display(),
            "cached model artifact failed verification; evicting and re-downloading once"
        );
        evict_cached_artifact(path)?;
        artifacts.onnx_data = Some(fetch(ONNX_DATA_ARTIFACT)?);
        repaired = true;
    }
    Ok(repaired.then_some(artifacts))
}

/// Whether a model's declared input names include `token_type_ids`, i.e. the
/// inference call must supply that third tensor alongside ids + mask.
pub(crate) fn wants_token_type_ids<'a>(mut input_names: impl Iterator<Item = &'a str>) -> bool {
    input_names.any(|name| name == "token_type_ids")
}

/// Shared model-loading path for [`Embedder`] and [`Reranker`]: downloads the
/// tokenizer + ONNX model (and the optional external-weights sidecar), builds a
/// padding/truncating tokenizer, creates an ORT session (registering the CUDA
/// execution provider when `device` requests the GPU), and asserts the CUDA
/// libraries actually mapped (the silent-CPU-fallback guard). Returns the
/// session, tokenizer, and whether the model takes a `token_type_ids` input.
pub(crate) fn load_onnx_session(model: &str, device: &str) -> Result<(Session, Tokenizer, bool)> {
    let loaded = load_onnx_session_with_provider(model, device, false)?;
    Ok((loaded.session, loaded.tokenizer, loaded.has_token_type_ids))
}

/// What [`load_onnx_session_with_provider`] produced, including the
/// execution provider the session actually runs on and the artifacts it opened.
pub(crate) struct LoadedSession {
    pub(crate) session: Session,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) has_token_type_ids: bool,
    /// `cpu`, `cuda`, or `coreml`: the provider that succeeded, which under
    /// `CODESAGE_ALLOW_CPU_FALLBACK=1` may differ from the configured one.
    pub(crate) execution_provider: &'static str,
    /// The verified model artifacts this session actually opened.
    pub(crate) artifacts: ModelArtifacts,
    /// Content digest verified across opening the tokenizer and committing the ONNX graph.
    pub(crate) artifact_digest: String,
    /// Metadata baseline captured during the verified read for warm-reuse validation.
    pub(crate) reuse_baseline: SessionReuseBaseline,
}

/// The provider a session runs on after the CUDA-library check. `configured`
/// is the provider the device string selects; `cuda_check` is the result of
/// the mapped-libraries guard (only meaningful when CUDA was requested). A
/// failed check is fatal unless the fallback is allowed, in which case the
/// session runs on the CPU and the second element says so.
fn effective_execution_provider(
    configured: &'static str,
    cuda_check: Result<()>,
    allow_cpu_fallback: bool,
) -> Result<(&'static str, bool)> {
    match cuda_check {
        Ok(()) => Ok((configured, false)),
        Err(_) if allow_cpu_fallback => Ok(("cpu", true)),
        Err(e) => Err(e),
    }
}

struct CudaSessionContext<'a> {
    model: &'a str,
    device: &'a str,
    configured: &'static str,
    has_cuda_graph: bool,
    allow_cpu_fallback: bool,
}

/// Resolve the final session, execution provider, and loaded artifacts after a
/// CUDA session-commit attempt.
///
/// When CUDA libraries are absent and `allow_cpu_fallback` is true:
/// - If the initial load targeted a CUDA-specific derived graph (whether
///   `commit_result` failed on a CUDA-only op such as Jina's `BiasSplitGelu` or
///   succeeded on CPU such as MiniLM's fp16 graph), drop any initial session
///   and load the verified portable `onnx/model.onnx` graph on CPU instead.
/// - Otherwise (the initial load already targeted `onnx/model.onnx`), keep the
///   committed session on CPU or propagate its commit error.
///
/// When CUDA libraries are absent and `allow_cpu_fallback` is false, surface
/// the actionable `cuda_check` error even when `commit_result` failed first.
fn resolve_cuda_session<S, A>(
    ctx: CudaSessionContext<'_>,
    commit_result: Result<S>,
    initial_artifacts: A,
    cuda_check: impl FnOnce() -> Result<()>,
    load_portable_cpu: impl FnOnce() -> Result<(S, A)>,
) -> Result<(S, &'static str, A)> {
    let (provider, fell_back) =
        effective_execution_provider(ctx.configured, cuda_check(), ctx.allow_cpu_fallback)?;
    if fell_back {
        if ctx.has_cuda_graph {
            drop(commit_result);
            tracing::warn!(
                model = ctx.model,
                configured_device = ctx.device,
                execution_provider = provider,
                fallback_graph = ONNX_ARTIFACT,
                "CODESAGE_ALLOW_CPU_FALLBACK: CUDA was requested but its libraries are not \
                 mapped; loading the verified portable graph on CPU and fingerprinting as a CPU setup"
            );
            let (cpu_session, portable_artifacts) = load_portable_cpu()?;
            return Ok((cpu_session, provider, portable_artifacts));
        }
        let session = commit_result?;
        tracing::warn!(
            model = ctx.model,
            configured_device = ctx.device,
            execution_provider = provider,
            "CODESAGE_ALLOW_CPU_FALLBACK: CUDA was requested but its libraries are not \
             mapped; this session runs on the CPU and fingerprints as a CPU setup"
        );
        return Ok((session, provider, initial_artifacts));
    }
    let session = commit_result?;
    Ok((session, provider, initial_artifacts))
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn cpu_fallback_allowed_from_env() -> bool {
    matches!(
        std::env::var("CODESAGE_ALLOW_CPU_FALLBACK").as_deref(),
        Ok("1") | Ok("true")
    )
}

struct SessionWiring {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    same_as_requested_arena: bool,
    #[cfg_attr(not(any(feature = "cuda", target_vendor = "apple")), allow(dead_code))]
    register_execution_providers: bool,
    enforce_platform_gates: bool,
    verify_pin_digests: bool,
}

struct ArtifactResolution<'a> {
    repo: &'a str,
    revision: Option<&'static str>,
    graph: &'static str,
    expectation: SidecarExpectation,
}

type PinnedRepairFn = fn(
    &str,
    &ModelPin,
    Option<&GraphPin>,
    ModelArtifacts,
    PinnedRepairNeeds,
) -> Result<Option<ModelArtifacts>>;

type CudaLibsCheck = fn() -> Result<()>;

fn verify_pin_matches_fresh_digests(
    model: &str,
    pin: &ModelPin,
    graph_pin: Option<&GraphPin>,
    digests: &crate::fingerprint::FreshArtifactDigests,
) -> Result<()> {
    ensure!(
        digests.tokenizer == pin.tokenizer_sha256,
        "pinned model artifact hash mismatch for {model:?} tokenizer.json: \
         expected sha256 {}, got {}",
        pin.tokenizer_sha256,
        digests.tokenizer
    );
    let (graph_file, expected_graph_sha) = pinned_graph(model, pin, graph_pin)?;
    ensure!(
        digests.onnx == expected_graph_sha,
        "pinned model artifact hash mismatch for {model:?} {graph_file}: \
         expected sha256 {expected_graph_sha}, got {}",
        digests.onnx
    );
    match (pin.onnx_data_sha256, digests.onnx_data.as_deref()) {
        (Some(expected), Some(actual)) => {
            ensure!(
                actual == expected,
                "pinned model artifact hash mismatch for {model:?} {ONNX_DATA_ARTIFACT}: \
                 expected sha256 {expected}, got {actual}"
            );
        }
        (Some(_), None) => {
            anyhow::bail!(
                "pinned model {model:?} requires {ONNX_DATA_ARTIFACT} at revision {}, \
                 but it was absent during session load",
                pin.revision
            );
        }
        (None, Some(_)) => {
            anyhow::bail!(
                "pinned model {model:?} unexpectedly supplied {ONNX_DATA_ARTIFACT} during session load"
            );
        }
        (None, None) => {}
    }
    Ok(())
}

const MAX_ONNX_SUBGRAPH_DEPTH: usize = 32;

fn pb_read_varint(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut value = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let &byte = buf.get(*pos).context("truncated varint in ONNX protobuf")?;
        *pos += 1;
        ensure!(
            !(shift == 63 && byte > 1),
            "varint overflow in ONNX protobuf"
        );
        value |= u64::from(byte & 0x7f) << shift;
        if (byte & 0x80) == 0 {
            return Ok(value);
        }
        shift += 7;
    }
    anyhow::bail!("overlong varint in ONNX protobuf")
}

fn pb_write_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn pb_read_tag(buf: &[u8], pos: &mut usize) -> Result<(u32, u8)> {
    let mut tag = 0u32;
    let mut shift = 0u32;
    for i in 0..5 {
        let &byte = buf
            .get(*pos)
            .context("truncated protobuf tag in ONNX model")?;
        *pos += 1;
        ensure!(
            !(i == 4 && byte > 0x0f),
            "protobuf tag overflows 32 bits in ONNX model"
        );
        tag |= u32::from(byte & 0x7f) << shift;
        if (byte & 0x80) == 0 {
            let field_num = tag >> 3;
            let wire_type = (tag & 0x7) as u8;
            ensure!(
                field_num >= 1,
                "invalid protobuf field number 0 in ONNX model"
            );
            return Ok((field_num, wire_type));
        }
        shift += 7;
    }
    anyhow::bail!("overlong protobuf tag (>5 bytes) in ONNX model")
}

fn pb_read_field<'a>(buf: &'a [u8], pos: &mut usize) -> Result<(u32, u8, usize, &'a [u8])> {
    let (field_num, wire_type) = pb_read_tag(buf, pos)?;
    let tag_end = *pos;
    let slice = match wire_type {
        0 => {
            let start = *pos;
            let _ = pb_read_varint(buf, pos)?;
            &buf[start..*pos]
        }
        1 => {
            let end = pos
                .checked_add(8)
                .filter(|&e| e <= buf.len())
                .context("truncated 64-bit field in ONNX protobuf")?;
            let s = &buf[*pos..end];
            *pos = end;
            s
        }
        2 => {
            let len_u64 = pb_read_varint(buf, pos)?;
            ensure!(
                len_u64 <= i32::MAX as u64,
                "length-delimited field exceeds 2 GiB protobuf limit in ONNX model"
            );
            let len = usize::try_from(len_u64).context("length overflow in ONNX protobuf")?;
            let end = pos
                .checked_add(len)
                .filter(|&e| e <= buf.len())
                .context("truncated length-delimited field in ONNX protobuf")?;
            let s = &buf[*pos..end];
            *pos = end;
            s
        }
        5 => {
            let end = pos
                .checked_add(4)
                .filter(|&e| e <= buf.len())
                .context("truncated 32-bit field in ONNX protobuf")?;
            let s = &buf[*pos..end];
            *pos = end;
            s
        }
        other => anyhow::bail!("unsupported protobuf wire type {other} in ONNX model"),
    };
    Ok((field_num, wire_type, tag_end, slice))
}

fn pb_walk_and_rewrite(
    buf: &[u8],
    mut visit: impl FnMut(u32, u8, &[u8]) -> Result<Option<Vec<u8>>>,
) -> Result<Option<Vec<u8>>> {
    let mut pos = 0usize;
    let mut out: Option<Vec<u8>> = None;
    let mut copied_until = 0usize;
    while pos < buf.len() {
        let (field_num, wire_type, tag_end, payload) = pb_read_field(buf, &mut pos)?;
        let field_end = pos;
        if let Some(new_payload) = visit(field_num, wire_type, payload)? {
            debug_assert_eq!(wire_type, 2);
            let dest = out.get_or_insert_with(|| Vec::with_capacity(buf.len()));
            // Copy untouched fields plus the exact original field tag bytes verbatim
            // so unknown fields and non-canonical 32-bit tag encodings stay intact.
            dest.extend_from_slice(&buf[copied_until..tag_end]);
            pb_write_varint(dest, new_payload.len() as u64);
            dest.extend_from_slice(&new_payload);
            copied_until = field_end;
        }
    }
    if let Some(mut dest) = out {
        dest.extend_from_slice(&buf[copied_until..]);
        Ok(Some(dest))
    } else {
        Ok(None)
    }
}

fn pb_process_tensor(
    buf: &[u8],
    expected_sidecar: Option<&str>,
    allow_external_binding: bool,
    has_external_data: &mut bool,
) -> Result<Option<Vec<u8>>> {
    let mut data_location = 0u64;
    let mut saw_external_data = false;
    let mut location: Option<String> = None;
    let rewritten = pb_walk_and_rewrite(buf, |field_num, wire_type, slice| {
        match (field_num, wire_type) {
            (14, 0) => {
                let mut vp = 0usize;
                data_location = pb_read_varint(slice, &mut vp)?;
                ensure!(
                    data_location <= 1,
                    "unsupported ONNX tensor data_location {data_location}"
                );
                Ok(None)
            }
            (14, other) => {
                anyhow::bail!("unexpected wire type {other} for ONNX TensorProto.data_location")
            }
            (13, 2) => {
                saw_external_data = true;
                let mut ep = 0usize;
                let mut key: Option<&str> = None;
                let mut val: Option<&str> = None;
                while ep < slice.len() {
                    let (ef, ew, _, es) = pb_read_field(slice, &mut ep)?;
                    match (ef, ew) {
                        (1, 2) => {
                            key = Some(
                                std::str::from_utf8(es)
                                    .context("non-UTF-8 external_data key in ONNX tensor")?,
                            );
                        }
                        (2, 2) => {
                            val = Some(
                                std::str::from_utf8(es)
                                    .context("non-UTF-8 external_data value in ONNX tensor")?,
                            );
                        }
                        (1 | 2, other) => {
                            anyhow::bail!(
                                "unexpected wire type {other} in ONNX external_data entry"
                            );
                        }
                        _ => {}
                    }
                }
                if key == Some("location") {
                    ensure!(
                        location.is_none(),
                        "ONNX tensor declares duplicate external_data location"
                    );
                    let loc = val
                        .filter(|s| !s.is_empty())
                        .context("ONNX tensor declares empty external_data location")?;
                    location = Some(loc.to_string());
                    if allow_external_binding
                        && let Some(file_name) = expected_sidecar
                        && matches_sidecar_filename(loc, file_name)
                        && loc != file_name
                    {
                        // Rewrite only field 2 (value), preserving field 1, field order,
                        // original tag bytes, and any unknown fields in StringStringEntryProto.
                        return pb_walk_and_rewrite(slice, |ef, ew, _| {
                            if ef == 2 && ew == 2 {
                                Ok(Some(file_name.as_bytes().to_vec()))
                            } else {
                                Ok(None)
                            }
                        });
                    }
                }
                Ok(None)
            }
            (13, other) => {
                anyhow::bail!("unexpected wire type {other} for ONNX TensorProto.external_data")
            }
            _ => Ok(None),
        }
    })?;
    if data_location == 1 || saw_external_data {
        let loc = location
            .as_deref()
            .filter(|s| !s.is_empty())
            .context("ONNX tensor declares external data without a non-empty location")?;
        ensure!(
            allow_external_binding,
            "ONNX graph references external tensor data ({loc:?}) in an unsupported position \
             (sparse tensors, subgraphs, functions, training_info, and non-Constant node \
             attributes cannot be safely bound in memory)"
        );
        *has_external_data = true;
        match expected_sidecar {
            None => anyhow::bail!(
                "ONNX graph references external tensor data ({loc:?}), but no \
                 verified external-weights sidecar is bound to this session"
            ),
            Some(file_name) => {
                ensure!(
                    matches_sidecar_filename(loc, file_name),
                    "ONNX graph references unverified external data location {loc:?}, \
                     which does not match bound sidecar {file_name:?}"
                );
            }
        }
    }
    Ok(rewritten)
}

fn pb_process_sparse_tensor(
    buf: &[u8],
    expected_sidecar: Option<&str>,
    has_external_data: &mut bool,
) -> Result<Option<Vec<u8>>> {
    // ORT densifies sparse initializers before InjectExternalInitializersFromFilesInMemory,
    // so external data inside any SparseTensorProto must be refused.
    pb_walk_and_rewrite(buf, |field_num, wire_type, slice| {
        match (field_num, wire_type) {
            (1 | 2, 2) => pb_process_tensor(slice, expected_sidecar, false, has_external_data),
            (1 | 2, other) => {
                anyhow::bail!("unexpected wire type {other} in ONNX SparseTensorProto")
            }
            _ => Ok(None),
        }
    })
}

fn pb_process_attribute(
    buf: &[u8],
    depth: usize,
    allow_constant_value: bool,
    expected_sidecar: Option<&str>,
    has_external_data: &mut bool,
) -> Result<Option<Vec<u8>>> {
    let mut is_value_attr = false;
    if allow_constant_value {
        let mut scan_pos = 0usize;
        let mut attr_name: Option<&str> = None;
        while scan_pos < buf.len() {
            let (field_num, wire_type, _, slice) = pb_read_field(buf, &mut scan_pos)?;
            match (field_num, wire_type) {
                (1, 2) => {
                    attr_name = Some(
                        std::str::from_utf8(slice)
                            .context("non-UTF-8 attribute name in ONNX AttributeProto")?,
                    );
                }
                (1, other) => {
                    anyhow::bail!("unexpected wire type {other} for ONNX AttributeProto.name");
                }
                _ => {}
            }
        }
        is_value_attr = attr_name == Some("value");
    }
    pb_walk_and_rewrite(buf, |field_num, wire_type, slice| {
        match (field_num, wire_type) {
            (5, 2) => pb_process_tensor(slice, expected_sidecar, is_value_attr, has_external_data),
            (10, 2) => pb_process_tensor(slice, expected_sidecar, false, has_external_data),
            (22 | 23, 2) => pb_process_sparse_tensor(slice, expected_sidecar, has_external_data),
            // ORT's AddExternalInitializersFromFilesInMemory does not bind subgraph initializers.
            (6 | 11, 2) => {
                pb_process_graph(slice, depth + 1, false, expected_sidecar, has_external_data)
            }
            (5 | 6 | 10 | 11 | 22 | 23, other) => {
                anyhow::bail!("unexpected wire type {other} in ONNX AttributeProto")
            }
            _ => Ok(None),
        }
    })
}

fn pb_process_node(
    buf: &[u8],
    depth: usize,
    allow_main_constant: bool,
    expected_sidecar: Option<&str>,
    has_external_data: &mut bool,
) -> Result<Option<Vec<u8>>> {
    let mut is_main_constant = false;
    if allow_main_constant {
        let mut scan_pos = 0usize;
        let mut op_type: Option<&str> = None;
        let mut domain: Option<&str> = None;
        while scan_pos < buf.len() {
            let (field_num, wire_type, _, slice) = pb_read_field(buf, &mut scan_pos)?;
            match (field_num, wire_type) {
                (4, 2) => {
                    op_type = Some(
                        std::str::from_utf8(slice)
                            .context("non-UTF-8 op_type in ONNX NodeProto")?,
                    );
                }
                (4, other) => {
                    anyhow::bail!("unexpected wire type {other} for ONNX NodeProto.op_type");
                }
                (7, 2) => {
                    domain = Some(
                        std::str::from_utf8(slice).context("non-UTF-8 domain in ONNX NodeProto")?,
                    );
                }
                (7, other) => {
                    anyhow::bail!("unexpected wire type {other} for ONNX NodeProto.domain");
                }
                _ => {}
            }
        }
        is_main_constant =
            op_type == Some("Constant") && matches!(domain, None | Some("") | Some("ai.onnx"));
    }
    pb_walk_and_rewrite(buf, |field_num, wire_type, slice| {
        match (field_num, wire_type) {
            (5, 2) => pb_process_attribute(
                slice,
                depth,
                is_main_constant,
                expected_sidecar,
                has_external_data,
            ),
            (5, other) => {
                anyhow::bail!("unexpected wire type {other} for ONNX NodeProto.attribute")
            }
            _ => Ok(None),
        }
    })
}

fn pb_process_graph(
    buf: &[u8],
    depth: usize,
    allow_external_binding: bool,
    expected_sidecar: Option<&str>,
    has_external_data: &mut bool,
) -> Result<Option<Vec<u8>>> {
    ensure!(
        depth <= MAX_ONNX_SUBGRAPH_DEPTH,
        "ONNX subgraph nesting exceeds limit ({MAX_ONNX_SUBGRAPH_DEPTH})"
    );
    pb_walk_and_rewrite(buf, |field_num, wire_type, slice| {
        match (field_num, wire_type) {
            (1, 2) => pb_process_node(
                slice,
                depth,
                allow_external_binding,
                expected_sidecar,
                has_external_data,
            ),
            (5, 2) => pb_process_tensor(
                slice,
                expected_sidecar,
                allow_external_binding,
                has_external_data,
            ),
            (15, 2) => pb_process_sparse_tensor(slice, expected_sidecar, has_external_data),
            (1 | 5 | 15, other) => {
                anyhow::bail!("unexpected wire type {other} in ONNX GraphProto")
            }
            _ => Ok(None),
        }
    })
}

fn pb_process_training_info(
    buf: &[u8],
    depth: usize,
    expected_sidecar: Option<&str>,
    has_external_data: &mut bool,
) -> Result<Option<Vec<u8>>> {
    pb_walk_and_rewrite(buf, |field_num, wire_type, slice| {
        match (field_num, wire_type) {
            (1 | 2, 2) => {
                pb_process_graph(slice, depth, false, expected_sidecar, has_external_data)
            }
            (1 | 2, other) => {
                anyhow::bail!("unexpected wire type {other} in ONNX TrainingInfoProto")
            }
            _ => Ok(None),
        }
    })
}

fn pb_process_function(
    buf: &[u8],
    depth: usize,
    expected_sidecar: Option<&str>,
    has_external_data: &mut bool,
) -> Result<Option<Vec<u8>>> {
    pb_walk_and_rewrite(buf, |field_num, wire_type, slice| {
        match (field_num, wire_type) {
            (7, 2) => pb_process_node(slice, depth, false, expected_sidecar, has_external_data),
            (11, 2) => {
                pb_process_attribute(slice, depth, false, expected_sidecar, has_external_data)
            }
            (7 | 11, other) => {
                anyhow::bail!("unexpected wire type {other} in ONNX FunctionProto")
            }
            _ => Ok(None),
        }
    })
}

/// Inspect an ONNX ModelProto's protobuf bytes across `graph`, `training_info`,
/// `functions`, initializers, sparse initializers, and nested attribute tensors/subgraphs.
/// Fails closed on malformed protobufs, out-of-range tags, or any external-data reference
/// outside the positions ORT's `AddExternalInitializersFromFilesInMemory` actually binds
/// (main-graph dense initializers and top-level `Constant` `value` tensors), preventing
/// ORT from opening unverified working-directory files during `commit_from_memory`.
///
/// When a supported external tensor uses an equivalent sibling spelling such as
/// `./model.onnx_data`, rewrites only that location value in the returned in-memory copy
/// (after raw bytes were hashed), preserving all untouched fields and tag encodings verbatim.
fn prepare_onnx_bytes_for_commit<'a>(
    onnx_bytes: &'a [u8],
    expected_sidecar: Option<&str>,
) -> Result<(std::borrow::Cow<'a, [u8]>, bool)> {
    let mut has_external_data = false;
    let rewritten = pb_walk_and_rewrite(onnx_bytes, |field_num, wire_type, slice| {
        match (field_num, wire_type) {
            (7, 2) => pb_process_graph(slice, 0, true, expected_sidecar, &mut has_external_data),
            (20, 2) => pb_process_training_info(slice, 0, expected_sidecar, &mut has_external_data),
            (25, 2) => pb_process_function(slice, 0, expected_sidecar, &mut has_external_data),
            (7 | 20 | 25, other) => {
                anyhow::bail!("unexpected wire type {other} in ONNX ModelProto")
            }
            _ => Ok(None),
        }
    })?;
    let bytes = match rewritten {
        Some(owned) => std::borrow::Cow::Owned(owned),
        None => std::borrow::Cow::Borrowed(onnx_bytes),
    };
    Ok((bytes, has_external_data))
}

/// Whether an ONNX tensor's external-data `location` names the same sibling
/// file as `expected_file_name` (accepting `./model.onnx_data` and `model.onnx_data`,
/// rejecting any other file, directory traversal, or separator-bearing path).
fn matches_sidecar_filename(location: &str, expected_file_name: &str) -> bool {
    if location.is_empty()
        || location.contains('\\')
        || location.ends_with('/')
        || location.chars().any(char::is_control)
    {
        return false;
    }
    let mut parts = location.split('/').peekable();
    while parts.peek() == Some(&".") {
        parts.next();
        while parts.peek() == Some(&"") {
            parts.next();
        }
    }
    matches!(parts.next(), Some(name) if name == expected_file_name && parts.next().is_none())
}

#[cfg(not(target_vendor = "apple"))]
fn observe_and_verify_ort_runtime(
    runtime_path: &Path,
    verify_ort_runtime: &mut impl FnMut(&Path, OrtRuntimeArg<'_>) -> Result<()>,
) -> Result<OrtFileObservation> {
    match observe_ort_file(runtime_path) {
        Ok(obs) => {
            verify_ort_runtime(runtime_path, Ok(&obs))?;
            Ok(obs)
        }
        Err(err) => {
            let _ = verify_ort_runtime(runtime_path, Err(&err));
            Err(err)
        }
    }
}

#[cfg(not(target_vendor = "apple"))]
fn verify_ort_runtime_bracket(
    model: &str,
    runtime_path: Option<&Path>,
    initial_obs: Option<&OrtFileObservation>,
    verify_ort_runtime: &mut impl FnMut(&Path, OrtRuntimeArg<'_>) -> Result<()>,
) -> Result<()> {
    if let Some(runtime_path) = runtime_path {
        let post_obs = observe_and_verify_ort_runtime(runtime_path, verify_ort_runtime)?;
        if initial_obs.is_none_or(|initial| !initial.matches(&post_obs)) {
            let drift_err = anyhow::anyhow!(
                "ONNX Runtime shared library at {} changed on disk while loading ONNX session \
                 for {model:?}; restart the process or daemon before loading new sessions",
                runtime_path.display()
            );
            let _ = verify_ort_runtime(runtime_path, Err(&drift_err));
            return Err(drift_err);
        }
    }
    Ok(())
}

#[cfg(target_vendor = "apple")]
fn observe_and_verify_ort_runtime(
    runtime_path: &Path,
    verify_ort_runtime: &mut impl FnMut(&Path, OrtRuntimeArg<'_>) -> Result<()>,
) -> Result<(String, Option<String>)> {
    match crate::fingerprint::fresh_file_digest_with_file_meta(runtime_path)
        .with_context(|| format!("digesting model ort_runtime at {}", runtime_path.display()))
    {
        Ok((digest, meta)) => {
            verify_ort_runtime(runtime_path, Ok(&digest))?;
            let snapshot = crate::fingerprint::FileSnapshotMeta::from_metadata(&meta);
            let reuse_part = std::fs::canonicalize(runtime_path)
                .ok()
                .filter(|canon| {
                    std::fs::metadata(canon).ok().is_some_and(|cm| {
                        crate::fingerprint::FileSnapshotMeta::from_metadata(&cm).matches(&snapshot)
                    })
                })
                .and_then(|canon| format_artifact_reuse_part("ort_runtime", &canon, &meta));
            Ok((digest, reuse_part))
        }
        Err(err) => {
            let _ = verify_ort_runtime(runtime_path, Err(&err));
            Err(err)
        }
    }
}

struct VerifiedSessionSnapshot {
    tokenizer_bytes: Vec<u8>,
    onnx_bytes: Vec<u8>,
    onnx_data: Option<(String, Vec<u8>)>,
    digests: crate::fingerprint::FreshArtifactDigests,
    reuse_key: Option<String>,
    #[cfg(not(target_vendor = "apple"))]
    ort_runtime_obs: Option<OrtFileObservation>,
}

/// Read the tokenizer, ONNX graph, and optional external-weights sidecar directly
/// from disk into memory once, hashing the exact bytes that will be loaded into
/// `Tokenizer::from_bytes` and `SessionBuilder::commit_from_memory` (with
/// `with_external_initializer_file_in_memory` for external weights). Refuses any
/// unexpected adjacent `model.onnx_data` on disk (including dangling symlinks)
/// whenever `artifacts.onnx_data` is `None`, covering both pinned and unpinned loads.
fn load_verified_session_snapshot(
    artifacts: &ModelArtifacts,
    pinned_absent_sidecar: bool,
    verify_ort_runtime: &mut impl FnMut(&Path, OrtRuntimeArg<'_>) -> Result<()>,
) -> Result<VerifiedSessionSnapshot> {
    let (tokenizer_bytes, tokenizer_sha, tokenizer_meta) =
        crate::fingerprint::read_fresh_file_bytes_with_meta(&artifacts.tokenizer).with_context(
            || {
                format!(
                    "reading model tokenizer at {}",
                    artifacts.tokenizer.display()
                )
            },
        )?;
    let (onnx_bytes, onnx_sha, onnx_meta) =
        crate::fingerprint::read_fresh_file_bytes_with_meta(&artifacts.onnx)
            .with_context(|| format!("reading model onnx at {}", artifacts.onnx.display()))?;
    let (onnx_data, onnx_data_sha, onnx_data_meta) = match &artifacts.onnx_data {
        Some(path) => {
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|n| !n.is_empty())
                .with_context(|| {
                    format!(
                        "external-weights sidecar path {} has no valid filename",
                        path.display()
                    )
                })?
                .to_string();
            let (bytes, sha, meta) = crate::fingerprint::read_fresh_file_bytes_with_meta(path)
                .with_context(|| format!("reading model onnx_data at {}", path.display()))?;
            (Some((file_name, bytes)), Some(sha), Some(meta))
        }
        None => {
            if pinned_absent_sidecar {
                refuse_undeclared_sidecar(&artifacts.onnx)?;
            } else {
                refuse_undigested_sidecar(&artifacts.onnx)?;
            }
            (None, None, None)
        }
    };
    #[cfg(not(target_vendor = "apple"))]
    let (ort_runtime_obs, ort_runtime_sha, ort_reuse_part) = match &artifacts.ort_runtime {
        Some(path) => {
            let obs = observe_and_verify_ort_runtime(path, verify_ort_runtime)?;
            let digest = obs.digest.clone();
            let reuse = obs.reuse_part.clone();
            (Some(obs), Some(digest), Some(reuse))
        }
        None => (None, None, None),
    };
    #[cfg(target_vendor = "apple")]
    let (ort_runtime_sha, ort_reuse_part) = match &artifacts.ort_runtime {
        Some(path) => {
            let (digest, reuse) = observe_and_verify_ort_runtime(path, verify_ort_runtime)?;
            (Some(digest), Some(reuse))
        }
        None => (None, None),
    };
    let reuse_key = build_verified_reuse_key(
        tokenizer_meta.as_ref(),
        onnx_meta.as_ref(),
        onnx_data_meta.as_ref().map(|m| m.as_ref()),
        ort_reuse_part.as_ref().map(|p| p.as_deref()),
    );
    let combined = crate::fingerprint::combine_artifact_digests(
        &tokenizer_sha,
        &onnx_sha,
        onnx_data_sha.as_deref(),
        ort_runtime_sha.as_deref(),
    );
    Ok(VerifiedSessionSnapshot {
        tokenizer_bytes,
        onnx_bytes,
        onnx_data,
        digests: crate::fingerprint::FreshArtifactDigests {
            tokenizer: tokenizer_sha,
            onnx: onnx_sha,
            onnx_data: onnx_data_sha,
            combined,
        },
        reuse_key,
        #[cfg(not(target_vendor = "apple"))]
        ort_runtime_obs,
    })
}

fn verify_load_pins(
    model: &str,
    pin: Option<&ModelPin>,
    graph_pin: Option<&GraphPin>,
    verify_pin_digests: bool,
    artifacts: &ModelArtifacts,
    digests: &crate::fingerprint::FreshArtifactDigests,
) -> Result<()> {
    if verify_pin_digests && let Some(pin) = pin {
        verify_pin_matches_fresh_digests(model, pin, graph_pin, digests)?;
        if pin.onnx_data_sha256.is_none() {
            refuse_undeclared_sidecar(&artifacts.onnx)?;
        }
    }
    Ok(())
}

/// Read the session artifacts into memory once, hash the exact loaded buffers,
/// and verify pinned digests directly against those buffer hashes. Only on a
/// pinned read or digest failure does this evict and refetch the failing
/// artifact(s) once via `repair_pinned`, avoiding redundant disk reads/hashes
/// on valid loads while still recovering from unreadable or corrupted cache files.
#[allow(clippy::too_many_arguments)]
fn load_and_verify_session_snapshot(
    model: &str,
    pin: Option<&ModelPin>,
    graph_pin: Option<&GraphPin>,
    verify_pin_digests: bool,
    pinned_absent_sidecar: bool,
    artifacts: ModelArtifacts,
    verify_ort_runtime: &mut impl FnMut(&Path, OrtRuntimeArg<'_>) -> Result<()>,
    mut repair_pinned: impl FnMut(
        &str,
        &ModelPin,
        Option<&GraphPin>,
        ModelArtifacts,
        PinnedRepairNeeds,
    ) -> Result<Option<ModelArtifacts>>,
) -> Result<(ModelArtifacts, VerifiedSessionSnapshot)> {
    let Some(pin) = verify_pin_digests.then_some(pin).flatten() else {
        let snapshot =
            load_verified_session_snapshot(&artifacts, pinned_absent_sidecar, verify_ort_runtime)?;
        return Ok((artifacts, snapshot));
    };

    validate_pinned_sidecar_presence(model, pin, &artifacts)?;
    let sidecar_name = match &artifacts.onnx_data {
        Some(path) => Some(
            path.file_name()
                .and_then(|n| n.to_str())
                .filter(|n| !n.is_empty())
                .with_context(|| {
                    format!(
                        "external-weights sidecar path {} has no valid filename",
                        path.display()
                    )
                })?
                .to_string(),
        ),
        None => {
            if pinned_absent_sidecar || pin.onnx_data_sha256.is_none() {
                refuse_undeclared_sidecar(&artifacts.onnx)?;
            } else {
                refuse_undigested_sidecar(&artifacts.onnx)?;
            }
            None
        }
    };

    let mut needs = PinnedRepairNeeds::default();
    let mut first_err: Option<anyhow::Error> = None;

    let mut tokenizer_bytes: Option<Vec<u8>> = None;
    let mut tokenizer_sha: Option<String> = None;
    let mut tokenizer_meta: Option<(PathBuf, std::fs::Metadata)> = None;
    match crate::fingerprint::read_fresh_file_bytes_with_meta(&artifacts.tokenizer).with_context(
        || {
            format!(
                "reading model tokenizer at {}",
                artifacts.tokenizer.display()
            )
        },
    ) {
        Ok((bytes, sha, meta)) if sha == pin.tokenizer_sha256 => {
            tokenizer_bytes = Some(bytes);
            tokenizer_sha = Some(sha);
            tokenizer_meta = meta;
        }
        Ok((_, sha, _)) => {
            needs.tokenizer = true;
            first_err.get_or_insert_with(|| {
                anyhow::anyhow!(
                    "pinned model artifact hash mismatch for {model:?} tokenizer.json: \
                     expected sha256 {}, got {sha}",
                    pin.tokenizer_sha256
                )
            });
        }
        Err(err) => {
            needs.tokenizer = true;
            first_err.get_or_insert(err);
        }
    }

    let (graph_file, expected_graph_sha) = pinned_graph(model, pin, graph_pin)?;
    let mut onnx_bytes: Option<Vec<u8>> = None;
    let mut onnx_sha: Option<String> = None;
    let mut onnx_meta: Option<(PathBuf, std::fs::Metadata)> = None;
    if !needs.any() {
        match crate::fingerprint::read_fresh_file_bytes_with_meta(&artifacts.onnx)
            .with_context(|| format!("reading model onnx at {}", artifacts.onnx.display()))
        {
            Ok((bytes, sha, meta)) if sha == expected_graph_sha => {
                onnx_bytes = Some(bytes);
                onnx_sha = Some(sha);
                onnx_meta = meta;
            }
            Ok((_, sha, _)) => {
                needs.onnx = true;
                first_err.get_or_insert_with(|| {
                    anyhow::anyhow!(
                        "pinned model artifact hash mismatch for {model:?} {graph_file}: \
                         expected sha256 {expected_graph_sha}, got {sha}"
                    )
                });
            }
            Err(err) => {
                needs.onnx = true;
                first_err.get_or_insert(err);
            }
        }
    } else {
        match crate::fingerprint::fresh_file_digest(&artifacts.onnx)
            .with_context(|| format!("reading model onnx at {}", artifacts.onnx.display()))
        {
            Ok(sha) if sha == expected_graph_sha => {}
            Ok(_) | Err(_) => {
                needs.onnx = true;
            }
        }
    }

    let mut onnx_data: Option<(String, Vec<u8>)> = None;
    let mut onnx_data_sha: Option<String> = None;
    let mut onnx_data_meta: Option<Option<(PathBuf, std::fs::Metadata)>> = None;
    if let (Some(expected_sidecar_sha), Some(path), Some(file_name)) =
        (pin.onnx_data_sha256, &artifacts.onnx_data, sidecar_name)
    {
        if !needs.any() {
            match crate::fingerprint::read_fresh_file_bytes_with_meta(path)
                .with_context(|| format!("reading model onnx_data at {}", path.display()))
            {
                Ok((bytes, sha, meta)) if sha == expected_sidecar_sha => {
                    onnx_data = Some((file_name, bytes));
                    onnx_data_sha = Some(sha);
                    onnx_data_meta = Some(meta);
                }
                Ok((_, sha, _)) => {
                    needs.onnx_data = true;
                    first_err.get_or_insert_with(|| {
                        anyhow::anyhow!(
                            "pinned model artifact hash mismatch for {model:?} {ONNX_DATA_ARTIFACT}: \
                             expected sha256 {expected_sidecar_sha}, got {sha}"
                        )
                    });
                }
                Err(err) => {
                    needs.onnx_data = true;
                    first_err.get_or_insert(err);
                }
            }
        } else {
            match crate::fingerprint::fresh_file_digest(path)
                .with_context(|| format!("reading model onnx_data at {}", path.display()))
            {
                Ok(sha) if sha == expected_sidecar_sha => {}
                Ok(_) | Err(_) => {
                    needs.onnx_data = true;
                }
            }
        }
    }

    // Verify the ONNX Runtime shared library unconditionally before either
    // returning or repairing model cache files so runtime drift fails closed
    // without touching the cache or network.
    #[cfg(not(target_vendor = "apple"))]
    let (ort_runtime_obs, ort_runtime_sha, ort_reuse_part) = match &artifacts.ort_runtime {
        Some(path) => {
            let obs = observe_and_verify_ort_runtime(path, verify_ort_runtime)?;
            let digest = obs.digest.clone();
            let reuse = obs.reuse_part.clone();
            (Some(obs), Some(digest), Some(reuse))
        }
        None => (None, None, None),
    };
    #[cfg(target_vendor = "apple")]
    let (ort_runtime_sha, ort_reuse_part) = match &artifacts.ort_runtime {
        Some(path) => {
            let (digest, reuse) = observe_and_verify_ort_runtime(path, verify_ort_runtime)?;
            (Some(digest), Some(reuse))
        }
        None => (None, None),
    };

    if !needs.any() {
        let tokenizer_bytes = tokenizer_bytes.expect("verified tokenizer bytes must be present");
        let tokenizer_sha = tokenizer_sha.expect("verified tokenizer digest must be present");
        let onnx_bytes = onnx_bytes.expect("verified onnx bytes must be present");
        let onnx_sha = onnx_sha.expect("verified onnx digest must be present");
        let reuse_key = build_verified_reuse_key(
            tokenizer_meta.as_ref(),
            onnx_meta.as_ref(),
            onnx_data_meta.as_ref().map(|m| m.as_ref()),
            ort_reuse_part.as_ref().map(|p| p.as_deref()),
        );
        let combined = crate::fingerprint::combine_artifact_digests(
            &tokenizer_sha,
            &onnx_sha,
            onnx_data_sha.as_deref(),
            ort_runtime_sha.as_deref(),
        );
        return Ok((
            artifacts,
            VerifiedSessionSnapshot {
                tokenizer_bytes,
                onnx_bytes,
                onnx_data,
                digests: crate::fingerprint::FreshArtifactDigests {
                    tokenizer: tokenizer_sha,
                    onnx: onnx_sha,
                    onnx_data: onnx_data_sha,
                    combined,
                },
                reuse_key,
                #[cfg(not(target_vendor = "apple"))]
                ort_runtime_obs,
            },
        ));
    }

    // Free any first-pass model buffers before downloading replacements.
    drop((tokenizer_bytes, onnx_bytes, onnx_data));
    let first_err = first_err.expect("repair needs set implies a pass-1 verification failure");
    let Some(repaired_artifacts) = repair_pinned(model, pin, graph_pin, artifacts, needs)
        .with_context(|| {
            format!("repairing cached artifact after verification failure: {first_err}")
        })?
    else {
        return Err(first_err);
    };
    validate_pinned_sidecar_presence(model, pin, &repaired_artifacts)?;
    let repaired_snapshot = load_verified_session_snapshot(
        &repaired_artifacts,
        pinned_absent_sidecar,
        verify_ort_runtime,
    )
    .context(
        "artifact still failed to load after evicting the cached copy and re-downloading once",
    )?;
    verify_load_pins(
        model,
        Some(pin),
        graph_pin,
        verify_pin_digests,
        &repaired_artifacts,
        &repaired_snapshot.digests,
    )
    .context(
        "artifact hash still mismatched after evicting the cached copy and re-downloading once",
    )?;
    Ok((repaired_artifacts, repaired_snapshot))
}

fn configure_tokenizer_from_bytes(bytes: &[u8], max_length: usize) -> Result<Tokenizer> {
    let mut tokenizer = Tokenizer::from_bytes(bytes).map_err(|e| anyhow::anyhow!("{e}"))?;
    tokenizer
        .with_truncation(Some(tokenizers::TruncationParams {
            max_length,
            ..Default::default()
        }))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    // ONNX Runtime's memory-efficient attention takes an additive bias only
    // when the sequence length is a multiple of 8 tokens. Preserve any
    // model-configured pad ID/token for unpinned tokenizers.
    let existing_pad = tokenizer.get_padding().cloned();
    tokenizer.with_padding(Some(tokenizers::PaddingParams {
        strategy: tokenizers::PaddingStrategy::BatchLongest,
        pad_to_multiple_of: Some(8),
        pad_id: existing_pad.as_ref().map_or(0, |p| p.pad_id),
        pad_type_id: existing_pad.as_ref().map_or(0, |p| p.pad_type_id),
        pad_token: existing_pad.map_or_else(|| "[PAD]".to_string(), |p| p.pad_token),
        ..Default::default()
    }));
    Ok(tokenizer)
}

fn commit_verified_session(
    mut builder: ort::session::builder::SessionBuilder,
    onnx_bytes: &[u8],
    onnx_data: Option<(String, Vec<u8>)>,
) -> Result<Session> {
    let expected_name = onnx_data.as_ref().map(|(name, _)| name.as_str());
    let (prepared_onnx, has_external_data) =
        prepare_onnx_bytes_for_commit(onnx_bytes, expected_name)?;
    if has_external_data {
        let (file_name, data_bytes) = onnx_data
            .context("ONNX graph references external tensor data without a bound sidecar")?;
        ensure!(
            !data_bytes.is_empty(),
            "ONNX graph references external tensor data, but bound sidecar {file_name:?} is empty"
        );
        builder = builder
            .with_external_initializer_file_in_memory(
                &file_name,
                std::borrow::Cow::Owned(data_bytes),
            )
            .map_err(|e| {
                anyhow::anyhow!("binding external weights {file_name:?} in memory: {e}")
            })?;
    }
    Ok(builder.commit_from_memory(&prepared_onnx)?)
}

/// [`load_onnx_session`], also reporting the execution provider the session
/// initialised on. Pass `same_as_requested_arena = true` only when the caller
/// pairs CUDA inference with peak-first batching and idle arena shrinkage.
pub(crate) fn load_onnx_session_with_provider(
    model: &str,
    device: &str,
    same_as_requested_arena: bool,
) -> Result<LoadedSession> {
    let wiring = SessionWiring {
        same_as_requested_arena,
        register_execution_providers: true,
        enforce_platform_gates: true,
        verify_pin_digests: true,
    };
    let mut resolve = |req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
        resolve_model_artifacts_at(req.repo, req.revision, req.graph, req.expectation)
    };
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    let cuda_fallback: Option<(CudaLibsCheck, bool)> =
        Some((require_cuda_libs_mapped, cpu_fallback_allowed_from_env()));
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    let cuda_fallback: Option<(CudaLibsCheck, bool)> = None;

    let mut verify_ort = verify_resident_ort_artifact;
    #[cfg(test)]
    let mut noop_before_commit = |_: &ModelArtifacts| {};
    load_onnx_session_with_wiring_and_repair(
        model,
        device,
        wiring,
        &mut resolve,
        Some(repair_pinned_model_artifacts),
        cuda_fallback,
        &mut verify_ort,
        #[cfg(test)]
        &mut noop_before_commit,
    )
}

#[cfg(test)]
fn load_onnx_session_with_wiring<FCheck>(
    model: &str,
    device: &str,
    wiring: SessionWiring,
    resolve_artifacts: &mut impl FnMut(ArtifactResolution<'_>) -> Result<ModelArtifacts>,
    cuda_fallback: Option<(FCheck, bool)>,
    verify_ort_runtime: &mut impl FnMut(&Path, OrtRuntimeArg<'_>) -> Result<()>,
    before_commit: &mut impl FnMut(&ModelArtifacts),
) -> Result<LoadedSession>
where
    FCheck: FnOnce() -> Result<()>,
{
    load_onnx_session_with_wiring_and_repair(
        model,
        device,
        wiring,
        resolve_artifacts,
        None,
        cuda_fallback,
        verify_ort_runtime,
        before_commit,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_onnx_session_with_wiring_and_repair<FCheck>(
    model: &str,
    device: &str,
    wiring: SessionWiring,
    resolve_artifacts: &mut impl FnMut(ArtifactResolution<'_>) -> Result<ModelArtifacts>,
    repair_pinned: Option<PinnedRepairFn>,
    cuda_fallback: Option<(FCheck, bool)>,
    verify_ort_runtime: &mut impl FnMut(&Path, OrtRuntimeArg<'_>) -> Result<()>,
    #[cfg(test)] before_commit: &mut impl FnMut(&ModelArtifacts),
) -> Result<LoadedSession>
where
    FCheck: FnOnce() -> Result<()>,
{
    let allow_any = allow_any_model_from_env();
    validate_model_allowed(model, allow_any)?;
    let pin = load_pin(model, allow_any);
    debug_assert_eq!(
        pin.map(|pin| pin.revision),
        load_revision(model, allow_any),
        "the fingerprint must resolve the revision the loader opens"
    );
    if !allow_any && pin.is_none() {
        anyhow::bail!(
            "validated model {model:?} has no pinned revision/hash metadata; refusing unpinned load"
        );
    }
    if allow_any {
        let unpinned = unpinned_load_message(model, load_revision(model, allow_any));
        tracing::warn!("{unpinned}");
    }

    #[cfg(not(target_vendor = "apple"))]
    init_ort_dylib()?;

    crate::config::validate_device(device)?;
    let want_cuda = wants_cuda(device);
    if want_cuda && wiring.enforce_platform_gates {
        #[cfg(not(feature = "cuda"))]
        {
            anyhow::bail!(
                "GPU requested but binary built without cuda feature. Rebuild with: cargo build --features cuda"
            );
        }
    }

    let want_coreml = wants_coreml(device);
    if want_coreml && wiring.enforce_platform_gates && !cfg!(target_vendor = "apple") {
        anyhow::bail!(
            "CoreML requested in .codesage/config.toml but this binary is not running on Apple hardware"
        );
    }

    let pinned_absent_sidecar = sidecar_expectation(model, allow_any) == SidecarExpectation::Absent;
    let initial_graph_pin = graph_pin(pin, device);
    let artifacts = resolve_artifacts(ArtifactResolution {
        repo: load_repo(model, allow_any),
        revision: pin.map(|pin| pin.revision),
        graph: load_graph(model, allow_any, device)?,
        expectation: sidecar_expectation(model, allow_any),
    })?;
    let (
        artifacts,
        VerifiedSessionSnapshot {
            tokenizer_bytes: initial_tokenizer_bytes,
            onnx_bytes: initial_onnx_bytes,
            onnx_data: initial_onnx_data,
            digests: initial_digests,
            reuse_key: initial_reuse_key,
            #[cfg(not(target_vendor = "apple"))]
                ort_runtime_obs: initial_ort_obs,
        },
    ) = load_and_verify_session_snapshot(
        model,
        pin,
        initial_graph_pin,
        wiring.verify_pin_digests,
        pinned_absent_sidecar,
        artifacts,
        verify_ort_runtime,
        |m, p, gp, a, d| match repair_pinned {
            Some(repair) => repair(m, p, gp, a, d),
            None => Ok(None),
        },
    )?;

    let max_seq_length = pin.map_or(MAX_SEQ_LENGTH, |pin| pin.max_seq_length);
    let initial_tokenizer =
        configure_tokenizer_from_bytes(&initial_tokenizer_bytes, max_seq_length)?;
    drop(initial_tokenizer_bytes);

    let mut builder = Session::builder(&ort_environment()?)?;

    if initial_graph_pin.is_some() {
        // ORT_ENABLE_ALL adds CPU layout passes whose LayerNorm fusion fails on
        // the fp16 graph's inserted casts; CUDA kernels gain nothing from them.
        builder = builder
            .with_optimization_level(GraphOptimizationLevel::Level2)
            .map_err(|e| anyhow::anyhow!("setting the graph optimization level: {e}"))?;
    }

    if want_cuda && wiring.register_execution_providers {
        #[cfg(feature = "cuda")]
        {
            preload_native_libs();
            let mut cuda = ort::ep::CUDA::default();
            if wiring.same_as_requested_arena {
                // Paired with peak-first batch execution in `BatchPlan`: allocating
                // the largest batch first lets SameAsRequested split one peak block
                // across all later smaller batches instead of doubling via power-of-two.
                cuda =
                    cuda.with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested);
            }
            builder = builder
                .with_execution_providers([cuda.build().error_on_failure()])
                .map_err(|e| anyhow::anyhow!("CUDA provider failed to register: {e}"))?;
        }
    }

    if want_coreml && wiring.register_execution_providers {
        #[cfg(target_vendor = "apple")]
        {
            builder = builder
                .with_execution_providers([ort::ep::CoreML::default()
                    .with_compute_units(ort::ep::coreml::ComputeUnits::All)
                    .build()
                    .error_on_failure()])
                .map_err(|e| anyhow::anyhow!("CoreML provider failed to register: {e}"))?;
        }
    }

    #[cfg(test)]
    before_commit(&artifacts);

    // Linux CUDA fallback must load the portable graph and fingerprint as CPU.
    let configured = crate::fingerprint::configured_execution_provider(device);
    let (
        session,
        execution_provider,
        (tokenizer, artifacts, loaded_digests, loaded_ort_obs, reuse_baseline),
    ) = if let Some((cuda_check, allow_cpu_fallback)) = cuda_fallback
        && want_cuda
    {
        let commit_result =
            commit_verified_session(builder, &initial_onnx_bytes, initial_onnx_data);
        drop(initial_onnx_bytes);
        // Verify resident runtime on BOTH commit success and failure, and
        // immediately after `cuda_check()` before entering CPU fallback so
        // a transient swap/unlink cannot escape poison during fallback setup.
        #[cfg(not(target_vendor = "apple"))]
        verify_ort_runtime_bracket(
            model,
            artifacts.ort_runtime.as_deref(),
            initial_ort_obs.as_ref(),
            verify_ort_runtime,
        )?;
        let cuda_check_result = cuda_check();
        #[cfg(not(target_vendor = "apple"))]
        verify_ort_runtime_bracket(
            model,
            artifacts.ort_runtime.as_deref(),
            initial_ort_obs.as_ref(),
            verify_ort_runtime,
        )?;
        #[cfg(not(target_vendor = "apple"))]
        let initial_ort_path_copy = artifacts.ort_runtime.clone();
        #[cfg(not(target_vendor = "apple"))]
        let initial_ort_obs_copy = initial_ort_obs.clone();
        #[cfg(not(target_vendor = "apple"))]
        let initial_ort_token = initial_ort_obs;
        #[cfg(target_vendor = "apple")]
        let initial_ort_token: Option<()> = None;
        let initial_artifacts_for_fallback = artifacts.clone();
        let initial_reuse_for_fallback = initial_reuse_key.clone();
        let initial_baseline = SessionReuseBaseline {
            loaded_artifacts: artifacts.clone(),
            loaded_reuse_key: initial_reuse_key,
            configured_artifacts: None,
        };
        let cuda_outcome = resolve_cuda_session(
            CudaSessionContext {
                model,
                device,
                configured,
                has_cuda_graph: initial_graph_pin.is_some(),
                allow_cpu_fallback,
            },
            commit_result,
            (
                initial_tokenizer,
                artifacts,
                initial_digests,
                initial_ort_token,
                initial_baseline,
            ),
            || cuda_check_result,
            || {
                let portable_artifacts = resolve_artifacts(ArtifactResolution {
                    repo: load_repo(model, allow_any),
                    revision: pin.map(|pin| pin.revision),
                    graph: load_graph(model, allow_any, "cpu")?,
                    expectation: sidecar_expectation(model, allow_any),
                })?;
                let (
                    portable_artifacts,
                    VerifiedSessionSnapshot {
                        tokenizer_bytes: portable_tokenizer_bytes,
                        onnx_bytes: portable_onnx_bytes,
                        onnx_data: portable_onnx_data,
                        digests: portable_digests,
                        reuse_key: portable_reuse_key,
                        #[cfg(not(target_vendor = "apple"))]
                            ort_runtime_obs: portable_ort_obs,
                    },
                ) = load_and_verify_session_snapshot(
                    model,
                    pin,
                    None,
                    wiring.verify_pin_digests,
                    pinned_absent_sidecar,
                    portable_artifacts,
                    verify_ort_runtime,
                    |m, p, gp, a, d| match repair_pinned {
                        Some(repair) => repair(m, p, gp, a, d),
                        None => Ok(None),
                    },
                )?;
                let portable_tokenizer =
                    configure_tokenizer_from_bytes(&portable_tokenizer_bytes, max_seq_length)?;
                drop(portable_tokenizer_bytes);
                #[cfg(test)]
                before_commit(&portable_artifacts);
                let cpu_builder = Session::builder(&ort_environment()?)?;
                let cpu_result =
                    commit_verified_session(cpu_builder, &portable_onnx_bytes, portable_onnx_data);
                #[cfg(not(target_vendor = "apple"))]
                verify_ort_runtime_bracket(
                    model,
                    portable_artifacts.ort_runtime.as_deref(),
                    portable_ort_obs.as_ref(),
                    verify_ort_runtime,
                )?;
                let cpu_session = cpu_result?;
                #[cfg(not(target_vendor = "apple"))]
                let portable_ort_token = portable_ort_obs;
                #[cfg(target_vendor = "apple")]
                let portable_ort_token: Option<()> = None;
                let fallback_baseline = SessionReuseBaseline {
                    loaded_artifacts: portable_artifacts.clone(),
                    loaded_reuse_key: portable_reuse_key,
                    configured_artifacts: Some((
                        initial_artifacts_for_fallback,
                        initial_reuse_for_fallback,
                    )),
                };
                Ok((
                    cpu_session,
                    (
                        portable_tokenizer,
                        portable_artifacts,
                        portable_digests,
                        portable_ort_token,
                        fallback_baseline,
                    ),
                ))
            },
        );
        match cuda_outcome {
            Ok(ok) => ok,
            Err(err) => {
                #[cfg(not(target_vendor = "apple"))]
                verify_ort_runtime_bracket(
                    model,
                    initial_ort_path_copy.as_deref(),
                    initial_ort_obs_copy.as_ref(),
                    verify_ort_runtime,
                )?;
                return Err(err);
            }
        }
    } else {
        // CoreML registration errors are fatal, but ORT exposes no post-commit
        // provider query or mapping check. Attest the configured provider.
        let commit_result =
            commit_verified_session(builder, &initial_onnx_bytes, initial_onnx_data);
        drop(initial_onnx_bytes);
        #[cfg(not(target_vendor = "apple"))]
        verify_ort_runtime_bracket(
            model,
            artifacts.ort_runtime.as_deref(),
            initial_ort_obs.as_ref(),
            verify_ort_runtime,
        )?;
        let session = commit_result?;
        #[cfg(not(target_vendor = "apple"))]
        let initial_ort_token = initial_ort_obs;
        #[cfg(target_vendor = "apple")]
        let initial_ort_token: Option<()> = None;
        let baseline = SessionReuseBaseline {
            loaded_artifacts: artifacts.clone(),
            loaded_reuse_key: initial_reuse_key,
            configured_artifacts: None,
        };
        (
            session,
            configured,
            (
                initial_tokenizer,
                artifacts,
                initial_digests,
                initial_ort_token,
                baseline,
            ),
        )
    };
    #[cfg(not(target_vendor = "apple"))]
    verify_ort_runtime_bracket(
        model,
        artifacts.ort_runtime.as_deref(),
        loaded_ort_obs.as_ref(),
        verify_ort_runtime,
    )?;
    #[cfg(target_vendor = "apple")]
    {
        let _ = loaded_ort_obs;
    }

    let has_token_type_ids = wants_token_type_ids(session.inputs().iter().map(|i| i.name()));

    Ok(LoadedSession {
        session,
        tokenizer,
        has_token_type_ids,
        execution_provider,
        artifacts,
        artifact_digest: loaded_digests.combined,
        reuse_baseline,
    })
}

/// Minimum padded token count in a CUDA batch that marks the BFC arena dirty.
/// Inclusive (`>=`) so a single-row max-length Jina chunk (1x1024) triggers
/// idle arena shrinkage while ordinary search queries stay below the threshold.
const ARENA_SHRINK_TOKEN_THRESHOLD: usize = 1024;

/// Stop retrying idle arena shrinkage for this session after this many
/// consecutive failures so a broken shrink path does not spin every daemon tick.
const MAX_ARENA_SHRINK_FAILURES: u32 = 3;

fn should_mark_arena_dirty(execution_provider: &str, total_elems: usize) -> bool {
    execution_provider == "cuda" && total_elems >= ARENA_SHRINK_TOKEN_THRESHOLD
}

pub struct Embedder {
    session: Session,
    tokenizer: Arc<Tokenizer>,
    pad_token_id: i64,
    dim: usize,
    pooling: PoolingStrategy,
    /// The graph emits one pooled vector per input ([batch, dim]) rather
    /// than token-level hidden states, so no host-side pooling runs.
    pre_pooled: bool,
    has_token_type_ids: bool,
    batch_size: NonZeroUsize,
    execution_provider: &'static str,
    artifacts: ModelArtifacts,
    /// Content digest verified across loading this ONNX session and tokenizer.
    loaded_artifact_digest: String,
    /// Metadata baseline captured during the verified read for warm-reuse validation.
    reuse_baseline: SessionReuseBaseline,
    /// ORT `memory.enable_memory_arena_shrinkage` target list.
    arena_shrink_spec: &'static str,
    /// True after a large CUDA batch expanded the BFC arena beyond single-query needs.
    arena_dirty: bool,
    /// Consecutive shrink failures; reaching [`MAX_ARENA_SHRINK_FAILURES`] disables shrinking.
    arena_shrink_failures: u32,
    /// Monotonic timestamp when the most recent inference call completed.
    last_inference_completed: Option<Instant>,
}

impl Embedder {
    pub fn new(config: &EmbeddingConfig) -> Result<Self> {
        // Reject an invalid override before resolving artifacts or creating a
        // native session. This is the private-query constructor as well as the
        // indexing constructor, so cache state cannot change the error.
        let batch_size = config.effective_batch_size()?;
        tracing::info!(model = %config.model, "loading embedding model");
        let LoadedSession {
            session,
            mut tokenizer,
            has_token_type_ids,
            execution_provider,
            artifacts,
            artifact_digest,
            reuse_baseline,
        } = load_onnx_session_with_provider(&config.model, &config.device, true)?;
        // Pad directly when assembling tensor buffers so `BatchPlanner` can
        // tokenize once without per-encoding padding allocations and plan on
        // exact token counts.
        let pad_token_id = tokenizer.get_padding().map_or(0i64, |p| p.pad_id as i64);
        tokenizer.with_padding(None);
        let dim = detect_dim(&session)?;
        let pooling = config.pooling_strategy();
        let pre_pooled = output_rank(&session) == Some(2);
        // Every derived graph folds in mean pooling; CLS cannot be recovered
        // from its output.
        if pre_pooled && pooling != PoolingStrategy::Mean {
            anyhow::bail!(
                "model {:?} emits mean-pooled [batch, {dim}] vectors, but pooling {pooling:?} \
                 is configured; remove [embedding].pooling or set it to \"mean\"",
                config.model
            );
        }

        tracing::info!(
            dim,
            pooling = ?pooling,
            pre_pooled,
            token_type_ids = has_token_type_ids,
            batch_size = batch_size.get(),
            execution_provider,
            "embedding model loaded"
        );

        Ok(Self {
            session,
            tokenizer: Arc::new(tokenizer),
            pad_token_id,
            dim,
            pooling,
            pre_pooled,
            has_token_type_ids,
            batch_size,
            execution_provider,
            artifacts,
            loaded_artifact_digest: artifact_digest,
            reuse_baseline,
            arena_shrink_spec: "gpu:0;cpu:0",
            arena_dirty: false,
            arena_shrink_failures: 0,
            last_inference_completed: None,
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The execution provider this session actually initialised on (`cpu`,
    /// `cuda`, `coreml`): the one a fingerprint over its vectors must name.
    pub fn execution_provider(&self) -> &'static str {
        self.execution_provider
    }

    /// The verified model artifacts this session actually opened and runs.
    pub fn artifacts(&self) -> &ModelArtifacts {
        &self.artifacts
    }

    /// The content digest verified when this session loaded its tokenizer and graph.
    pub fn loaded_artifact_digest(&self) -> &str {
        &self.loaded_artifact_digest
    }

    /// Verified-read metadata baseline captured during session creation for
    /// cheap warm-reuse invalidation without re-stat'ing after load.
    pub fn reuse_baseline(&self) -> SessionReuseBaseline {
        self.reuse_baseline.clone()
    }

    /// The semantic fingerprint of the vectors this session actually produces,
    /// using the load-time verified digest and its actual execution provider.
    pub fn fingerprint(
        &self,
        config: &EmbeddingConfig,
    ) -> Result<crate::fingerprint::SemanticFingerprint> {
        Ok(
            crate::fingerprint::SemanticFingerprint::with_artifact_digest(
                config,
                self.dim,
                &self.loaded_artifact_digest,
            )
            .with_execution_provider(self.execution_provider),
        )
    }

    /// When the most recent inference call on this session completed.
    pub fn last_inference_completed(&self) -> Option<Instant> {
        self.last_inference_completed
    }

    /// Whether repeated shrink failures have disabled automatic arena shrinkage.
    pub fn arena_shrink_disabled(&self) -> bool {
        self.arena_shrink_failures >= MAX_ARENA_SHRINK_FAILURES
    }

    /// Whether a large CUDA batch has expanded the device arena since the last shrink.
    pub fn needs_arena_shrink(&self) -> bool {
        self.execution_provider == "cuda" && self.arena_dirty && !self.arena_shrink_disabled()
    }

    /// Release unused CUDA and CPU BFC arena blocks back to the device and OS
    /// while keeping the resident session warm for subsequent queries.
    pub fn shrink_arena(&mut self) -> Result<()> {
        if !self.needs_arena_shrink() {
            return Ok(());
        }
        ensure_ort_runtime_unpoisoned()?;
        const SHRINK_SEQ_LEN: usize = 8;
        let input_ids = vec![self.pad_token_id; SHRINK_SEQ_LEN];
        let mut attention_mask = vec![0i64; SHRINK_SEQ_LEN];
        attention_mask[0] = 1;
        let ids_tensor = ort::value::Tensor::from_array(([1, SHRINK_SEQ_LEN], input_ids))?;
        let mask_tensor = ort::value::Tensor::from_array(([1, SHRINK_SEQ_LEN], attention_mask))?;
        let inputs = if self.has_token_type_ids {
            let type_tensor =
                ort::value::Tensor::from_array(([1, SHRINK_SEQ_LEN], vec![0i64; SHRINK_SEQ_LEN]))?;
            ort::inputs![
                "input_ids" => ids_tensor,
                "token_type_ids" => type_tensor,
                "attention_mask" => mask_tensor,
            ]
        } else {
            ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor,
            ]
        };
        match crate::run_control::run_session_shrinking(
            &mut self.session,
            inputs,
            self.arena_shrink_spec,
            |_| Ok(()),
        ) {
            Ok(()) => {
                self.arena_dirty = false;
                self.arena_shrink_failures = 0;
                Ok(())
            }
            Err(error) => {
                self.arena_shrink_failures = self.arena_shrink_failures.saturating_add(1);
                if self.arena_shrink_disabled() {
                    self.arena_dirty = false;
                }
                Err(error)
            }
        }
    }

    /// Cheap lock-free planner sharing this embedder's tokenizer and batch cap.
    pub fn planner(&self) -> BatchPlanner {
        self.planner_with_limit(self.batch_size)
    }

    /// [`Embedder::planner`] with an explicit per-call `batch_size` cap, so
    /// projects sharing one pooled session still honor their own batch limits.
    pub fn planner_with_limit(&self, batch_size: NonZeroUsize) -> BatchPlanner {
        BatchPlanner::for_dim(Arc::clone(&self.tokenizer), self.dim, batch_size)
    }

    pub fn embed_one(&mut self, text: &str) -> Result<Vec<f32>> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
        let mut stats = EmbedStats::default();
        let batch = self.embed_encoded_batch(&[&encoding], &mut stats)?;
        Ok(batch.into_iter().next().unwrap())
    }

    pub fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        self.embed_batch_with_stats(texts, &mut EmbedStats::default())
    }

    /// [`Embedder::embed_batch`], recording the work done into `stats`. The
    /// counts stay valid when the call fails or is stopped part way, so a
    /// caller can attribute a slow or abandoned run.
    pub fn embed_batch_with_stats(
        &mut self,
        texts: &[&str],
        stats: &mut EmbedStats,
    ) -> Result<Vec<Vec<f32>>> {
        ensure_ort_runtime_unpoisoned()?;
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let plan = self.plan_batches(texts)?;
        plan.run_encoded(stats, |batch, stats| self.embed_encoded_batch(batch, stats))
    }

    /// Tokenize and split `texts` the way [`Embedder::embed_batch`] does, for
    /// callers driving the batches through [`BatchPlan::run_encoded`] and
    /// [`Embedder::embed_encoded_batch`].
    pub fn plan_batches(&self, texts: &[&str]) -> Result<BatchPlan> {
        self.planner().plan(texts)
    }

    /// Run inference on one pre-tokenized batch of a [`BatchPlan`].
    pub fn embed_encoded_batch(
        &mut self,
        encodings: &[&tokenizers::Encoding],
        stats: &mut EmbedStats,
    ) -> Result<Vec<Vec<f32>>> {
        ensure_ort_runtime_unpoisoned()?;
        if encodings.is_empty() {
            return Ok(Vec::new());
        }
        let batch_size = encodings.len();
        let (seq_len, input_ids, attention_mask, tokens) =
            assemble_encoded_batch(encodings, self.pad_token_id)?;
        let total_elems = input_ids.len();

        let ids_tensor = ort::value::Tensor::from_array(([batch_size, seq_len], input_ids))?;
        let mask_tensor = ort::value::Tensor::from_array(([batch_size, seq_len], attention_mask))?;

        let inputs = if self.has_token_type_ids {
            let token_type_ids = vec![0i64; total_elems];
            let type_tensor =
                ort::value::Tensor::from_array(([batch_size, seq_len], token_type_ids))?;
            ort::inputs![
                "input_ids" => ids_tensor,
                "token_type_ids" => type_tensor,
                "attention_mask" => mask_tensor,
            ]
        } else {
            ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor,
            ]
        };

        // Mark dirty before inference so failed or cancelled large CUDA runs
        // still release any arena blocks they allocated once idle.
        if should_mark_arena_dirty(self.execution_provider, total_elems) {
            self.arena_dirty = true;
        }
        let (dim, pooling, pre_pooled) = (self.dim, self.pooling, self.pre_pooled);
        let result = crate::run_control::run_session(&mut self.session, inputs, |outputs| {
            let first = first_session_output(outputs)?;
            validate_embedder_output_metadata(first.dtype(), batch_size, seq_len, dim, pre_pooled)?;
            let (_shape, hidden) = first.try_extract_tensor::<f32>()?;
            pool_hidden(hidden, encodings, seq_len, dim, pooling, pre_pooled)
        });
        self.last_inference_completed = Some(Instant::now());
        let embeddings = result?;
        stats.tokens += tokens;
        stats.padded_tokens += total_elems;
        Ok(embeddings)
    }
}

fn assemble_encoded_batch(
    encodings: &[&tokenizers::Encoding],
    pad_token_id: i64,
) -> Result<(usize, Vec<i64>, Vec<i64>, usize)> {
    let batch_size = encodings.len();
    let max_len = encodings.iter().map(|e| e.len()).max().unwrap_or(0);
    // ONNX Runtime's memory-efficient attention takes an additive bias only
    // when the sequence length is a multiple of 8 tokens.
    let seq_len = round_up_8(max_len);
    ensure!(
        seq_len > 0,
        "cannot embed a batch whose tokenized encodings are all empty"
    );

    let total_elems = batch_size
        .checked_mul(seq_len)
        .context("embedding batch tensor size overflow")?;
    let mut input_ids = Vec::with_capacity(total_elems);
    let mut attention_mask = Vec::with_capacity(total_elems);
    let mut tokens = 0usize;

    for enc in encodings {
        let ids = enc.get_ids();
        let mask = enc.get_attention_mask();
        ensure!(
            ids.len() == mask.len() && ids.len() <= seq_len,
            "tokenizer encoding lengths mismatch: ids={} mask={} seq_len={seq_len}",
            ids.len(),
            mask.len()
        );
        input_ids.extend(ids.iter().map(|&id| id as i64));
        input_ids.resize(input_ids.len() + (seq_len - ids.len()), pad_token_id);
        attention_mask.extend(mask.iter().map(|&m| m as i64));
        attention_mask.resize(attention_mask.len() + (seq_len - mask.len()), 0);
        tokens += mask.iter().filter(|&&m| m != 0).count();
    }

    Ok((seq_len, input_ids, attention_mask, tokens))
}

/// Lock-free batch planner sharing an [`Embedder`]'s tokenizer and token budget.
#[derive(Clone)]
pub struct BatchPlanner {
    tokenizer: Arc<Tokenizer>,
    batch_size: usize,
    max_batch_tokens: usize,
}

impl BatchPlanner {
    /// Construct a planner with the model-scaled token budget for `dim` and `batch_size`.
    pub fn for_dim(tokenizer: Arc<Tokenizer>, dim: usize, batch_size: NonZeroUsize) -> Self {
        let limit = batch_size.get();
        Self {
            tokenizer,
            batch_size: limit,
            max_batch_tokens: max_batch_tokens_for(dim, limit),
        }
    }

    /// Tokenize `texts` once and group them into length-tight, descending batches.
    pub fn plan(&self, texts: &[&str]) -> Result<BatchPlan> {
        if texts.is_empty() {
            return Ok(BatchPlan::empty());
        }
        let encodings = self
            .tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
        Ok(BatchPlan::from_encodings(
            encodings,
            self.batch_size,
            self.max_batch_tokens,
        ))
    }
}

fn round_up_8(len: usize) -> usize {
    len.div_ceil(8).saturating_mul(8)
}

/// Activation memory scales with hidden dimension: 8,192 tokens at dim>=768
/// (Jina) and 16,384 tokens at dim<=384 (MiniLM) for default batch_size=64.
fn max_batch_tokens_for(dim: usize, batch_size: usize) -> usize {
    let tokens_per_slot = if dim >= 768 { 128 } else { 256 };
    batch_size.saturating_mul(tokens_per_slot)
}

/// Work one [`Embedder::embed_batch_with_stats`] call performed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct EmbedStats {
    /// Internal batches the texts were split into.
    pub planned_batches: usize,
    /// Internal batches whose inference completed.
    pub completed_batches: usize,
    /// Non-padding tokens across completed batches.
    pub tokens: usize,
    /// Rows times padded sequence length across completed batches: the
    /// tokens inference actually paid for.
    pub padded_tokens: usize,
}

fn pool_hidden(
    hidden: &[f32],
    encodings: &[&tokenizers::Encoding],
    seq_len: usize,
    dim: usize,
    pooling: PoolingStrategy,
    pre_pooled: bool,
) -> Result<Vec<Vec<f32>>> {
    let batch_size = encodings.len();
    if pre_pooled {
        let expected = batch_size
            .checked_mul(dim)
            .context("pooled output size overflow")?;
        ensure!(
            hidden.len() == expected,
            "model output has {} values but a pooled [batch={batch_size}, dim={}] tensor \
             holds {expected}",
            hidden.len(),
            dim
        );
        return hidden.chunks_exact(dim).map(l2_normalized).collect();
    }

    // detect_dim accepts pre-pooled [batch, dim] outputs, but these loops
    // require token-level [batch, seq, dim] data to avoid out-of-bounds access.
    let expected = batch_size
        .checked_mul(seq_len)
        .and_then(|n| n.checked_mul(dim))
        .context("token-level output size overflow")?;
    if hidden.len() != expected {
        anyhow::bail!(
            "model output has {} values but mean/CLS pooling expects a \
             token-level [batch={}, seq={}, dim={}] tensor ({} values). \
             The configured model likely emits a pre-pooled [batch, dim] \
             output; pick a model whose first output is token-level hidden \
             states, or set pooling accordingly in .codesage/config.toml.",
            hidden.len(),
            batch_size,
            seq_len,
            dim,
            expected
        );
    }

    let mut embeddings = Vec::with_capacity(batch_size);

    for (i, enc) in encodings.iter().enumerate() {
        let pooled = match pooling {
            PoolingStrategy::Mean => {
                let mask = enc.get_attention_mask();
                let mut vec = vec![0.0f32; dim];
                let mut mask_sum = 0.0f32;
                for (j, &m) in mask.iter().enumerate() {
                    if m == 0 {
                        continue;
                    }
                    let m = m as f32;
                    mask_sum += m;
                    let offset = (i * seq_len + j) * dim;
                    for k in 0..dim {
                        vec[k] += hidden[offset + k] * m;
                    }
                }
                if mask_sum > 0.0 {
                    for v in &mut vec {
                        *v /= mask_sum;
                    }
                }
                vec
            }
            PoolingStrategy::Cls => {
                ensure!(seq_len > 0, "cannot CLS-pool an empty token sequence");
                let offset = i * seq_len * dim;
                hidden[offset..offset + dim].to_vec()
            }
        };

        embeddings.push(l2_normalized(&pooled)?);
    }

    Ok(embeddings)
}

/// How [`Embedder::embed_batch`] splits a set of texts into internal batches.
/// Batches are grouped in ascending length order (minimizing internal padding)
/// and executed in descending order (heaviest batch first) so CUDA's
/// `SameAsRequested` BFC arena allocates one peak block and reuses it across
/// all later smaller batches.
#[derive(Debug, Clone)]
pub struct BatchPlan {
    batches: Vec<Vec<usize>>,
    texts: usize,
    encodings: Option<Vec<tokenizers::Encoding>>,
}

fn plan_descending_batches(
    lengths: &[usize],
    batch_size: usize,
    max_item_len: usize,
    max_batch_budget: usize,
    round_up_multiple_of_8: bool,
) -> Vec<Vec<usize>> {
    let batch_size = batch_size.max(1);
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|&i| lengths[i]);

    // Ascending grouping minimizes padding spread within each batch.
    let mut batches: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() {
            let rows = end + 1 - start;
            let raw = lengths[order[end]].min(max_item_len);
            let longest = if round_up_multiple_of_8 {
                round_up_8(raw)
            } else {
                raw
            };
            if rows > batch_size || rows.saturating_mul(longest) > max_batch_budget {
                break;
            }
            end += 1;
        }
        let raw_max = lengths[order[end - 1]].min(max_item_len);
        let seq_len = if round_up_multiple_of_8 {
            round_up_8(raw_max)
        } else {
            raw_max
        };
        let footprint = (end - start).saturating_mul(seq_len);
        batches.push((footprint, seq_len, order[start..end].to_vec()));
        start = end;
    }
    // Execute the largest padded-token footprint first (tie-breaking by longer
    // sequences, whose O(S^2) attention bias is heavier) rather than merely
    // reversing, so a small partial remainder at the longest tier never runs
    // ahead of a full peak batch.
    batches.sort_by_key(|(footprint, seq_len, _)| std::cmp::Reverse((*footprint, *seq_len)));
    batches.into_iter().map(|(_, _, batch)| batch).collect()
}

impl BatchPlan {
    pub fn empty() -> Self {
        Self {
            batches: Vec::new(),
            texts: 0,
            encodings: Some(Vec::new()),
        }
    }

    pub fn new(
        texts: &[&str],
        batch_size: usize,
        max_text_bytes: usize,
        max_batch_bytes: usize,
    ) -> Self {
        let lengths: Vec<usize> = texts.iter().map(|t| t.len()).collect();
        let batches =
            plan_descending_batches(&lengths, batch_size, max_text_bytes, max_batch_bytes, false);
        Self {
            batches,
            texts: texts.len(),
            encodings: None,
        }
    }

    pub fn from_encodings(
        encodings: Vec<tokenizers::Encoding>,
        batch_size: usize,
        max_batch_tokens: usize,
    ) -> Self {
        let lengths: Vec<usize> = encodings.iter().map(tokenizers::Encoding::len).collect();
        let batches =
            plan_descending_batches(&lengths, batch_size, usize::MAX, max_batch_tokens, true);
        Self {
            batches,
            texts: encodings.len(),
            encodings: Some(encodings),
        }
    }

    pub fn len(&self) -> usize {
        self.batches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    /// Embed every batch through `embed`, returning vectors in input order.
    /// `texts` must be the slice the plan was made from. A stopped
    /// `WorkControl` ends the loop before the next batch.
    pub fn run(
        &self,
        texts: &[&str],
        stats: &mut EmbedStats,
        mut embed: impl FnMut(&[&str], &mut EmbedStats) -> Result<Vec<Vec<f32>>>,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            texts.len() == self.texts,
            "batch plan covers {} texts, {} were supplied",
            self.texts,
            texts.len()
        );
        stats.planned_batches += self.batches.len();
        let mut slots: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        for batch in &self.batches {
            codesage_protocol::work::checkpoint()?;
            let batch_texts: Vec<&str> = batch.iter().map(|&i| texts[i]).collect();
            let embeddings = embed(&batch_texts, stats)?;
            stats.completed_batches += 1;
            ensure!(
                embeddings.len() == batch.len(),
                "embedder produced {} vectors for {} texts",
                embeddings.len(),
                batch.len()
            );
            for (&i, embedding) in batch.iter().zip(embeddings) {
                slots[i] = Some(embedding);
            }
        }
        Ok(slots
            .into_iter()
            .map(|v| v.expect("every text belongs to exactly one batch"))
            .collect())
    }

    /// Embed every pre-tokenized batch through `embed`, returning vectors in
    /// input order. Requires a plan built by [`BatchPlanner::plan`] or
    /// [`BatchPlan::from_encodings`].
    pub fn run_encoded(
        &self,
        stats: &mut EmbedStats,
        mut embed: impl FnMut(&[&tokenizers::Encoding], &mut EmbedStats) -> Result<Vec<Vec<f32>>>,
    ) -> Result<Vec<Vec<f32>>> {
        let encodings = self
            .encodings
            .as_deref()
            .context("batch plan carries no pre-tokenized encodings")?;
        ensure!(
            encodings.len() == self.texts,
            "batch plan covers {} texts, {} encodings are attached",
            self.texts,
            encodings.len()
        );
        stats.planned_batches += self.batches.len();
        let mut slots: Vec<Option<Vec<f32>>> = vec![None; self.texts];
        for batch in &self.batches {
            codesage_protocol::work::checkpoint()?;
            let batch_encodings: Vec<&tokenizers::Encoding> =
                batch.iter().map(|&i| &encodings[i]).collect();
            let embeddings = embed(&batch_encodings, stats)?;
            stats.completed_batches += 1;
            ensure!(
                embeddings.len() == batch.len(),
                "embedder produced {} vectors for {} texts",
                embeddings.len(),
                batch.len()
            );
            for (&i, embedding) in batch.iter().zip(embeddings) {
                slots[i] = Some(embedding);
            }
        }
        Ok(slots
            .into_iter()
            .map(|v| v.expect("every text belongs to exactly one batch"))
            .collect())
    }
}

#[cfg(test)]
fn embed_in_length_order(
    texts: &[&str],
    batch_size: usize,
    max_text_bytes: usize,
    max_batch_bytes: usize,
    stats: &mut EmbedStats,
    embed: impl FnMut(&[&str], &mut EmbedStats) -> Result<Vec<Vec<f32>>>,
) -> Result<Vec<Vec<f32>>> {
    BatchPlan::new(texts, batch_size, max_text_bytes, max_batch_bytes).run(texts, stats, embed)
}

fn first_session_output<'a, 'r>(
    outputs: &'a ort::session::SessionOutputs<'r>,
) -> Result<ort::value::ValueRef<'a>> {
    outputs
        .values()
        .next()
        .context("embedding model produced no outputs")
}

/// Validate the runtime tensor dtype, rank, dimensions, and byte length BEFORE
/// calling `ort`'s `try_extract_tensor`, which computes `shape.num_elements()`
/// with unchecked multiplication before constructing a slice.
fn validate_embedder_output_metadata(
    dtype: &ort::value::ValueType,
    batch_size: usize,
    seq_len: usize,
    dim: usize,
    pre_pooled: bool,
) -> Result<usize> {
    let (ty, shape) = match dtype {
        ort::value::ValueType::Tensor { ty, shape, .. } => (ty, &shape[..]),
        other => anyhow::bail!("embedding output is {other:?}, expected a Float32 tensor"),
    };
    ensure!(
        *ty == ort::value::TensorElementType::Float32,
        "embedding output tensor has dtype {ty:?}, expected Float32"
    );
    let expected_batch =
        i64::try_from(batch_size).context("embedding batch size exceeds i64 range")?;
    let expected_dim = i64::try_from(dim).context("embedding dim exceeds i64 range")?;
    let expected = if pre_pooled {
        match shape {
            [rows, cols] => {
                ensure!(
                    *rows == expected_batch && *cols == expected_dim,
                    "embedding output shape {shape:?} does not match expected pooled [batch={batch_size}, dim={dim}]"
                );
                batch_size
                    .checked_mul(dim)
                    .context("pooled output size overflow")?
            }
            _ => anyhow::bail!(
                "unexpected pre-pooled embedding output shape {shape:?} (rank {}); expected [batch={batch_size}, dim={dim}]",
                shape.len()
            ),
        }
    } else {
        let expected_seq =
            i64::try_from(seq_len).context("embedding sequence length exceeds i64 range")?;
        match shape {
            [rows, seq, cols] => {
                ensure!(
                    *rows == expected_batch && *seq == expected_seq && *cols == expected_dim,
                    "embedding output shape {shape:?} does not match expected token-level [batch={batch_size}, seq={seq_len}, dim={dim}]"
                );
                batch_size
                    .checked_mul(seq_len)
                    .and_then(|n| n.checked_mul(dim))
                    .context("token-level output size overflow")?
            }
            _ => anyhow::bail!(
                "unexpected token-level embedding output shape {shape:?} (rank {}); expected [batch={batch_size}, seq={seq_len}, dim={dim}]",
                shape.len()
            ),
        }
    };
    let byte_len = expected
        .checked_mul(std::mem::size_of::<f32>())
        .context("embedding output tensor byte length overflow")?;
    ensure!(
        byte_len <= isize::MAX as usize,
        "embedding output tensor byte length ({byte_len}) exceeds Rust slice limit"
    );
    Ok(expected)
}

fn l2_normalized(vector: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        vector.iter().all(|v| v.is_finite()),
        "embedding vector contains non-finite (NaN/Inf) values"
    );
    let norm_sq: f32 = vector.iter().map(|v| v * v).sum();
    ensure!(
        norm_sq.is_finite(),
        "embedding vector L2 norm overflowed to non-finite value"
    );
    let norm = norm_sq.sqrt();
    if norm > 0.0 {
        let normalized: Vec<f32> = vector.iter().map(|v| v / norm).collect();
        ensure!(
            normalized.iter().all(|v| v.is_finite()),
            "normalized embedding vector contains non-finite values"
        );
        Ok(normalized)
    } else {
        Ok(vector.to_vec())
    }
}

/// Rank of the first output tensor when the graph declares it.
fn output_rank(session: &Session) -> Option<usize> {
    match session.outputs().first()?.dtype() {
        ort::value::ValueType::Tensor { shape, .. } => Some(shape.len()),
        _ => None,
    }
}

fn detect_dim(session: &Session) -> Result<usize> {
    let output = session
        .outputs()
        .first()
        .context("embedding model declares no output tensors")?;
    if let ort::value::ValueType::Tensor { shape, .. } = output.dtype()
        && let Some(&d) = shape.last()
        && d > 0
    {
        return Ok(d as usize);
    }
    anyhow::bail!(
        "could not infer embedding dimension from model output shape; \
         the model's first output tensor has no static last-dimension. \
         Refusing to fall back to a default — index would store \
         wrong-dimension vectors. Set the model explicitly in \
         .codesage/config.toml to one with a static output shape."
    )
}

/// Test-only ONNX and `Embedder` builders shared with downstream crate unit
/// tests via the `test-support` Cargo feature (enabled only in dev-dependencies).
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod test_support {
    use super::*;

    pub const MINILM_DERIVED_REVISION: &str = super::MINILM_DERIVED_REVISION;
    pub const JINA_CODE_DERIVED_REVISION: &str = super::JINA_CODE_DERIVED_REVISION;
    pub const TEST_WORD_TOKENIZER_JSON: &str = r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#;

    pub fn test_word_tokenizer() -> Tokenizer {
        Tokenizer::from_bytes(TEST_WORD_TOKENIZER_JSON.as_bytes()).unwrap()
    }

    fn pb_varint(mut n: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let b = (n & 0x7f) as u8;
            n >>= 7;
            if n != 0 {
                out.push(b | 0x80);
            } else {
                out.push(b);
                return out;
            }
        }
    }

    fn pb_field_varint(num: u64, val: u64) -> Vec<u8> {
        let mut out = pb_varint(num << 3);
        out.extend(pb_varint(val));
        out
    }

    fn pb_field_bytes(num: u64, data: &[u8]) -> Vec<u8> {
        let mut out = pb_varint((num << 3) | 2);
        out.extend(pb_varint(data.len() as u64));
        out.extend_from_slice(data);
        out
    }

    fn onnx_value_info(name: &str, elem_type: u64, dims: &[Vec<u8>]) -> Vec<u8> {
        let mut shape = Vec::new();
        for dim in dims {
            shape.extend(pb_field_bytes(1, dim));
        }
        let mut tensor_type = pb_field_varint(1, elem_type);
        tensor_type.extend(pb_field_bytes(2, &shape));
        let type_proto = pb_field_bytes(1, &tensor_type);
        let mut out = pb_field_bytes(1, name.as_bytes());
        out.extend(pb_field_bytes(2, &type_proto));
        out
    }

    fn onnx_attr_int(name: &str, val: i64) -> Vec<u8> {
        let mut out = pb_field_bytes(1, name.as_bytes());
        out.extend(pb_field_varint(3, val as u64));
        out.extend(pb_field_varint(20, 2)); // AttributeProto::INT
        out
    }

    fn onnx_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
        let mut out = pb_field_bytes(1, name.as_bytes());
        for &v in vals {
            out.extend(pb_field_varint(7, v as u64));
        }
        out.extend(pb_field_varint(20, 7)); // AttributeProto::INTS
        out
    }

    fn onnx_node(
        op: &str,
        domain: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        for i in inputs {
            out.extend(pb_field_bytes(1, i.as_bytes()));
        }
        for o in outputs {
            out.extend(pb_field_bytes(2, o.as_bytes()));
        }
        out.extend(pb_field_bytes(4, op.as_bytes()));
        if !domain.is_empty() {
            out.extend(pb_field_bytes(7, domain.as_bytes()));
        }
        for attr in attrs {
            out.extend(pb_field_bytes(5, attr));
        }
        out
    }

    /// Build a tiny valid ONNX embedding graph emitting `[batch, dim]` floats,
    /// or a CUDA-only op graph when `unsupported_op` is `Some(...)`.
    pub fn tiny_onnx_bytes(
        dim: usize,
        with_token_type_ids: bool,
        unsupported_op: Option<&str>,
    ) -> Vec<u8> {
        const FLOAT: u64 = 1;
        const INT64: u64 = 7;
        let dim_batch = pb_field_bytes(2, b"batch");
        let dim_seq = pb_field_bytes(2, b"seq");
        let dim_out = pb_field_varint(1, dim as u64);

        let mut nodes = Vec::new();
        let ids_src = if with_token_type_ids {
            nodes.push(onnx_node(
                "Add",
                "",
                &["input_ids", "token_type_ids"],
                &["ids_sum"],
                &[],
            ));
            "ids_sum"
        } else {
            "input_ids"
        };
        nodes.push(onnx_node(
            "Cast",
            "",
            &[ids_src],
            &["ids_f"],
            &[onnx_attr_int("to", FLOAT as i64)],
        ));
        nodes.push(onnx_node(
            "Cast",
            "",
            &["attention_mask"],
            &["mask_f"],
            &[onnx_attr_int("to", FLOAT as i64)],
        ));
        nodes.push(onnx_node("Mul", "", &["ids_f", "mask_f"], &["masked"], &[]));
        let pooled_in = if let Some(op) = unsupported_op {
            nodes.push(onnx_node(
                op,
                "com.microsoft",
                &["masked"],
                &["cuda_only"],
                &[],
            ));
            "cuda_only"
        } else {
            "masked"
        };
        nodes.push(onnx_node(
            "ReduceMean",
            "",
            &[pooled_in],
            &["m"],
            &[onnx_attr_ints("axes", &[1]), onnx_attr_int("keepdims", 1)],
        ));
        let concat_inputs = vec!["m"; dim];
        nodes.push(onnx_node(
            "Concat",
            "",
            &concat_inputs,
            &["embeddings"],
            &[onnx_attr_int("axis", 1)],
        ));

        let mut graph = Vec::new();
        for node in nodes {
            graph.extend(pb_field_bytes(1, &node));
        }
        let graph_name = format!("tiny_dim{dim}_tti{with_token_type_ids}");
        graph.extend(pb_field_bytes(2, graph_name.as_bytes()));
        graph.extend(pb_field_bytes(
            11,
            &onnx_value_info("input_ids", INT64, &[dim_batch.clone(), dim_seq.clone()]),
        ));
        if with_token_type_ids {
            graph.extend(pb_field_bytes(
                11,
                &onnx_value_info(
                    "token_type_ids",
                    INT64,
                    &[dim_batch.clone(), dim_seq.clone()],
                ),
            ));
        }
        graph.extend(pb_field_bytes(
            11,
            &onnx_value_info("attention_mask", INT64, &[dim_batch.clone(), dim_seq]),
        ));
        graph.extend(pb_field_bytes(
            12,
            &onnx_value_info("embeddings", FLOAT, &[dim_batch, dim_out]),
        ));

        let mut opset = pb_field_bytes(1, b"");
        opset.extend(pb_field_varint(2, 14));
        let mut model = pb_field_varint(1, 7);
        model.extend(pb_field_bytes(7, &graph));
        model.extend(pb_field_bytes(8, &opset));
        if unsupported_op.is_some() {
            let mut ms_opset = pb_field_bytes(1, b"com.microsoft");
            ms_opset.extend(pb_field_varint(2, 1));
            model.extend(pb_field_bytes(8, &ms_opset));
        }
        model
    }

    /// Build a minimal valid 4-dim ONNX graph that adds a 4-float external
    /// initializer stored in `location` (`model.onnx_data`) onto its output.
    #[cfg(test)]
    pub(crate) fn tiny_onnx_bytes_with_external_bias(location: &str, byte_len: usize) -> Vec<u8> {
        const FLOAT: u64 = 1;
        const INT64: u64 = 7;
        let dim_batch = pb_field_bytes(2, b"batch");
        let dim_seq = pb_field_bytes(2, b"seq");
        let dim_out = pb_field_varint(1, 4);

        let nodes = vec![
            onnx_node(
                "Cast",
                "",
                &["input_ids"],
                &["ids_f"],
                &[onnx_attr_int("to", FLOAT as i64)],
            ),
            onnx_node(
                "Cast",
                "",
                &["attention_mask"],
                &["mask_f"],
                &[onnx_attr_int("to", FLOAT as i64)],
            ),
            onnx_node("Mul", "", &["ids_f", "mask_f"], &["masked"], &[]),
            onnx_node(
                "ReduceMean",
                "",
                &["masked"],
                &["m"],
                &[onnx_attr_ints("axes", &[1]), onnx_attr_int("keepdims", 1)],
            ),
            onnx_node(
                "Concat",
                "",
                &["m", "m", "m", "m"],
                &["pooled"],
                &[onnx_attr_int("axis", 1)],
            ),
            onnx_node("Add", "", &["pooled", "ext_bias"], &["embeddings"], &[]),
        ];

        let kv = |k: &str, v: &str| {
            let mut entry = pb_field_bytes(1, k.as_bytes());
            entry.extend(pb_field_bytes(2, v.as_bytes()));
            entry
        };
        let mut ext_tensor = Vec::new();
        ext_tensor.extend(pb_field_varint(1, 1));
        ext_tensor.extend(pb_field_varint(1, 4));
        ext_tensor.extend(pb_field_varint(2, FLOAT));
        ext_tensor.extend(pb_field_bytes(8, b"ext_bias"));
        ext_tensor.extend(pb_field_bytes(13, &kv("location", location)));
        ext_tensor.extend(pb_field_bytes(13, &kv("offset", "0")));
        ext_tensor.extend(pb_field_bytes(13, &kv("length", &byte_len.to_string())));
        ext_tensor.extend(pb_field_varint(14, 1));

        let mut graph = Vec::new();
        for node in nodes {
            graph.extend(pb_field_bytes(1, &node));
        }
        graph.extend(pb_field_bytes(2, b"tiny_external_bias"));
        graph.extend(pb_field_bytes(5, &ext_tensor));
        graph.extend(pb_field_bytes(
            11,
            &onnx_value_info("input_ids", INT64, &[dim_batch.clone(), dim_seq.clone()]),
        ));
        graph.extend(pb_field_bytes(
            11,
            &onnx_value_info("attention_mask", INT64, &[dim_batch.clone(), dim_seq]),
        ));
        graph.extend(pb_field_bytes(
            12,
            &onnx_value_info("embeddings", FLOAT, &[dim_batch, dim_out]),
        ));

        let mut opset = pb_field_bytes(1, b"");
        opset.extend(pb_field_varint(2, 14));
        let mut model = pb_field_varint(1, 7);
        model.extend(pb_field_bytes(7, &graph));
        model.extend(pb_field_bytes(8, &opset));
        model
    }

    /// Build a minimal valid ONNX protobuf declaring zero graph outputs.
    #[cfg(test)]
    pub(crate) fn zero_output_onnx_bytes() -> Vec<u8> {
        const INT64: u64 = 7;
        let dim_batch = pb_field_bytes(2, b"batch");
        let dim_seq = pb_field_bytes(2, b"seq");
        let mut graph = Vec::new();
        graph.extend(pb_field_bytes(2, b"zero_outputs"));
        graph.extend(pb_field_bytes(
            11,
            &onnx_value_info("input_ids", INT64, &[dim_batch.clone(), dim_seq.clone()]),
        ));
        graph.extend(pb_field_bytes(
            11,
            &onnx_value_info("attention_mask", INT64, &[dim_batch, dim_seq]),
        ));
        let mut opset = pb_field_bytes(1, b"");
        opset.extend(pb_field_varint(2, 14));
        let mut model = pb_field_varint(1, 7);
        model.extend(pb_field_bytes(7, &graph));
        model.extend(pb_field_bytes(8, &opset));
        model
    }

    pub fn tiny_embedder(
        artifacts: ModelArtifacts,
        execution_provider: &'static str,
        arena_shrink_spec: &'static str,
        batch_size: usize,
    ) -> Embedder {
        let session = Session::builder(&ort_environment().unwrap())
            .unwrap()
            .commit_from_file(&artifacts.onnx)
            .unwrap();
        let dim = detect_dim(&session).unwrap();
        let pre_pooled = output_rank(&session) == Some(2);
        let has_token_type_ids = wants_token_type_ids(session.inputs().iter().map(|i| i.name()));
        let loaded_artifact_digest = crate::fingerprint::model_artifact_digest(&artifacts).unwrap();
        let reuse_baseline = SessionReuseBaseline::from_artifacts(artifacts.clone());
        Embedder {
            session,
            tokenizer: Arc::new(test_word_tokenizer()),
            pad_token_id: 0,
            dim,
            pooling: PoolingStrategy::Mean,
            pre_pooled,
            has_token_type_ids,
            batch_size: NonZeroUsize::new(batch_size).unwrap(),
            execution_provider,
            artifacts,
            loaded_artifact_digest,
            reuse_baseline,
            arena_shrink_spec,
            arena_dirty: false,
            arena_shrink_failures: 0,
            last_inference_completed: None,
        }
    }

    pub fn set_last_inference_completed(embedder: &mut Embedder, at: Option<Instant>) {
        embedder.last_inference_completed = at;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    #[test]
    fn embedder_rejects_oversized_batch_before_model_access() {
        use std::num::NonZeroUsize;

        use crate::config::{EmbeddingConfig, MAX_BATCH_SIZE};

        let mut config = EmbeddingConfig {
            model: "not-a-real-model".into(),
            device: "cpu".into(),
            ..EmbeddingConfig::default()
        };
        config.batch_size_override = NonZeroUsize::new(MAX_BATCH_SIZE + 1);
        let error = match super::Embedder::new(&config) {
            Ok(_) => panic!("oversized batch unexpectedly constructed an embedder"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("exceeds max supported batch size")
        );
    }

    #[test]
    fn hf_cancelled_caller_retains_nested_worker_lease() {
        use codesage_protocol::work::{StopReason, WorkControl, WorkStopped};
        use std::sync::{Arc, mpsc};
        use std::time::{Duration, Instant};

        let control = WorkControl::new(None);
        let lease: Arc<dyn Send + Sync> = Arc::new(());
        let weak_lease = Arc::downgrade(&lease);
        control.set_work_lease(weak_lease.clone());
        let caller_control = control.clone();
        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let caller = std::thread::spawn(move || {
            let _lease = lease;
            let _scope = caller_control.enter();
            super::hf_with_deadline("controlled test worker", move || {
                assert!(codesage_protocol::work::current().is_some());
                started_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                Ok(())
            })
        });
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        control.cancel(StopReason::ClientCancelled);
        let error = caller.join().unwrap().unwrap_err();
        assert_eq!(
            error.downcast_ref::<WorkStopped>().unwrap().reason,
            StopReason::ClientCancelled
        );
        assert!(weak_lease.upgrade().is_some());
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while weak_lease.upgrade().is_some() && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(weak_lease.upgrade().is_none());
    }

    use super::*;
    use std::cell::Cell;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn ort_api_floor_matches_supported_runtime() {
        assert_eq!(ort::MINOR_VERSION, 24);
    }

    #[test]
    fn nvidia_lib_root_can_point_directly_at_shared_libraries() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "codesage-nvidia-lib-test-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("libcudart.so.12"), b"").unwrap();

        let dirs = collect_nvidia_lib_dirs(std::slice::from_ref(&root));
        let _ = fs::remove_dir_all(&root);

        assert!(
            dirs.contains(&root),
            "CODESAGE_NVIDIA_LIBS should accept a directory that directly contains CUDA shared libraries: {dirs:?}"
        );
    }

    #[test]
    fn allowlisted_models_pass_validation() {
        for model in ALLOWED_MODELS {
            assert!(
                validate_model_allowed(model, false).is_ok(),
                "{model} should be allowed"
            );
        }
    }

    #[test]
    fn prefix_requiring_nomic_model_is_not_allowlisted_but_bypassable() {
        let nomic = "nomic-ai/nomic-embed-text-v1.5";
        assert!(!ALLOWED_MODELS.contains(&nomic));
        assert!(model_pin(nomic).is_none());
        let err = validate_model_allowed(nomic, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("CODESAGE_ALLOW_ANY_MODEL=1"), "{err}");
        assert!(validate_model_allowed(nomic, true).is_ok());
        assert!(validate_model_allowed("jinaai/jina-embeddings-v2-base-code", false).is_ok());
        assert!(validate_model_allowed("cross-encoder/ms-marco-MiniLM-L6-v2", false).is_ok());
    }

    #[test]
    fn derived_artifacts_load_from_their_own_repository_only_when_pinned() {
        let jina = "jinaai/jina-embeddings-v2-base-code";
        assert_eq!(
            load_repo(jina, false),
            "IA0x00/jina-embeddings-v2-base-code-codesage"
        );
        assert_eq!(
            load_repo(jina, true),
            jina,
            "the unpinned bypass resolves the name the config gives"
        );
        let minilm = "sentence-transformers/all-MiniLM-L6-v2";
        assert_eq!(load_repo(minilm, false), "IA0x00/all-MiniLM-L6-v2-codesage");
        assert_eq!(load_repo(minilm, true), minilm);
        for model in [
            CODESAGE_EMBED_JINA_V2_12L_MODEL,
            CODESAGE_EMBED_JINA_V2_6L_MODEL,
        ] {
            assert_eq!(load_repo(model, false), model);
            assert_eq!(load_repo(model, true), model);
        }
    }

    #[test]
    fn cuda_devices_load_the_pinned_cuda_graph_and_others_the_portable_one() {
        for model in [
            "jinaai/jina-embeddings-v2-base-code",
            "IA0x00/codesage-embed-jina-v2-12l",
            "IA0x00/codesage-embed-jina-v2-6l",
            "sentence-transformers/all-MiniLM-L6-v2",
            "cross-encoder/ms-marco-MiniLM-L6-v2",
            "IA0x00/codesage-reranker-minilm-l6-header",
        ] {
            for device in ["gpu", "cuda", "GPU"] {
                assert_eq!(
                    load_graph(model, false, device).unwrap(),
                    "onnx/model_cuda_fp16.onnx",
                    "{model} on {device}"
                );
            }
            for device in ["cpu", "coreml"] {
                assert_eq!(
                    load_graph(model, false, device).unwrap(),
                    ONNX_ARTIFACT,
                    "{model} on {device}"
                );
            }
            assert_eq!(
                load_graph(model, true, "gpu").unwrap(),
                ONNX_ARTIFACT,
                "the unpinned bypass knows no derived graphs ({model})"
            );
        }
    }

    #[test]
    fn a_model_without_a_portable_graph_loads_on_cuda_only() {
        let model = CODESAGE_RERANKER_MODERNBERT_MODEL;
        for device in ["gpu", "cuda"] {
            assert_eq!(
                load_graph(model, false, device).unwrap(),
                "onnx/model_cuda_fp16.onnx"
            );
        }
        for device in ["cpu", "coreml"] {
            for error in [
                validate_model_device(model, device).unwrap_err(),
                pinned_model_artifact_digest(model, device).unwrap_err(),
                resolve_model_artifacts(model, device).unwrap_err(),
            ] {
                let error = error.to_string();
                assert!(error.contains("CUDA graph only"), "{device}: {error}");
                assert!(error.contains(CODESAGE_RERANKER_HEADER_MODEL), "{error}");
            }
            validate_model_device(CODESAGE_RERANKER_HEADER_MODEL, device).unwrap();
        }
    }

    #[test]
    fn code_reranker_defaults_apply_only_to_header_trained_models() {
        for model in [
            "IA0x00/codesage-reranker-minilm-l6-header",
            "IA0x00/codesage-reranker-modernbert-l22-header",
        ] {
            assert!(reranker_prefers_code_defaults(model), "{model}");
        }
        assert!(!reranker_prefers_code_defaults(
            "cross-encoder/ms-marco-MiniLM-L6-v2"
        ));
        assert!(!reranker_prefers_code_defaults("other/custom-reranker"));
    }

    #[test]
    fn sequence_caps_follow_the_pins() {
        let jina_models = [
            "jinaai/jina-embeddings-v2-base-code",
            CODESAGE_EMBED_JINA_V2_12L_MODEL,
            CODESAGE_EMBED_JINA_V2_6L_MODEL,
        ];
        for model in jina_models {
            assert_eq!(max_seq_length(model), 1024, "{model}");
        }
        assert_eq!(max_seq_length(CODESAGE_RERANKER_MODERNBERT_MODEL), 384);
        for model in ALLOWED_MODELS
            .iter()
            .filter(|m| !jina_models.contains(m) && **m != CODESAGE_RERANKER_MODERNBERT_MODEL)
        {
            assert_eq!(max_seq_length(model), MAX_SEQ_LENGTH, "{model}");
        }
        assert_eq!(max_seq_length("test/unpinned"), MAX_SEQ_LENGTH);
    }

    #[test]
    fn artifact_paths_are_memoized_per_graph() {
        let root = tempfile::tempdir().unwrap();
        let resolve = |graph: &'static str| {
            resolve_hf_artifact_paths(
                Some(root.path()),
                "test/two-graph-model",
                Some("rev"),
                graph,
                SidecarExpectation::Absent,
                |artifact| Ok(fake_fetch(root.path(), artifact)),
                no_pinned_probe,
            )
            .unwrap()
        };
        let portable = resolve(ONNX_ARTIFACT);
        let cuda = resolve("onnx/model_cuda_fp16.onnx");
        assert_eq!(portable.1, root.path().join(ONNX_ARTIFACT));
        assert_eq!(cuda.1, root.path().join("onnx/model_cuda_fp16.onnx"));
        assert_eq!(resolve(ONNX_ARTIFACT).1, portable.1);
    }

    #[test]
    fn length_ordered_batches_return_vectors_in_input_order() {
        let texts = ["ccc", "a", "eeeee", "bb", "dddd"];
        let mut batches = Vec::new();
        let mut stats = EmbedStats::default();
        let out =
            embed_in_length_order(&texts, 2, usize::MAX, usize::MAX, &mut stats, |batch, _| {
                batches.push(batch.iter().map(|t| t.to_string()).collect::<Vec<_>>());
                Ok(batch.iter().map(|t| vec![t.len() as f32]).collect())
            })
            .unwrap();
        assert_eq!(
            batches,
            [vec!["ccc", "dddd"], vec!["eeeee"], vec!["a", "bb"]]
        );
        assert_eq!(out, [vec![3.0], vec![1.0], vec![5.0], vec![2.0], vec![4.0]]);
        assert_eq!((stats.planned_batches, stats.completed_batches), (3, 3));
    }

    #[test]
    fn length_ordered_batches_shrink_to_the_byte_budget() {
        let long = "x".repeat(40);
        let texts = ["aaaa", "bbbb", "cccc", "dddd", long.as_str(), long.as_str()];
        let mut sizes = Vec::new();
        embed_in_length_order(&texts, 4, 30, 60, &mut EmbedStats::default(), |batch, _| {
            sizes.push(batch.len());
            Ok(batch.iter().map(|_| vec![0.0]).collect())
        })
        .unwrap();
        // Long texts run first (descending order) capped at 2 by the 60-byte
        // budget; short texts run next filling a batch of 4 by count.
        assert_eq!(sizes, [2, 4]);

        let mut sizes = Vec::new();
        embed_in_length_order(
            &[long.as_str()],
            4,
            100,
            10,
            &mut EmbedStats::default(),
            |batch, _| {
                sizes.push(batch.len());
                Ok(vec![vec![0.0]])
            },
        )
        .unwrap();
        assert_eq!(sizes, [1], "a text over the budget still embeds alone");
    }

    #[test]
    fn token_batch_planner_rounds_to_eight_and_executes_heaviest_first() {
        let lengths = [12, 500, 14, 510, 10, 490];
        let batches = plan_descending_batches(&lengths, 4, usize::MAX, 1024, true);
        // Ascending groups: [4, 0, 2] (3 * 16 = 48), [5, 1] (2 * 504 = 1008),
        // [3] (1 * 512 = 512). Sorted by descending padded-token footprint so
        // the full peak batch runs ahead of a small partial tail remainder.
        assert_eq!(batches, vec![vec![5, 1], vec![3], vec![4, 0, 2]]);
        assert_eq!(max_batch_tokens_for(768, 64), 8_192);
        assert_eq!(max_batch_tokens_for(384, 64), 16_384);
        assert_eq!(max_batch_tokens_for(768, 10), 1_280);
        assert_eq!(max_batch_tokens_for(384, 10), 2_560);

        // 17 long chunks with budget 8192 pack into [16 x 504 = 8064] and [1 x 504 = 504];
        // the full 16-chunk peak batch must execute before the 1-chunk remainder.
        let long_tier = vec![500; 17];
        let long_batches = plan_descending_batches(&long_tier, 64, usize::MAX, 8_192, true);
        assert_eq!(long_batches.len(), 2);
        assert_eq!(long_batches[0].len(), 16);
        assert_eq!(long_batches[1].len(), 1);
    }

    #[test]
    fn batch_plan_from_encodings_preserves_order_and_enforces_contracts() {
        let tok = test_word_tokenizer();
        let texts = ["a b c", "a", "a b c a b c a b c", "a b"];
        let encodings = tok.encode_batch(texts.to_vec(), false).unwrap();
        let plan = BatchPlan::from_encodings(encodings, 2, 16);

        let mut seen_lens = Vec::new();
        let mut stats = EmbedStats::default();
        let out = plan
            .run_encoded(&mut stats, |batch, _| {
                seen_lens.push(batch.iter().map(|e| e.len()).collect::<Vec<_>>());
                Ok(batch.iter().map(|e| vec![e.len() as f32]).collect())
            })
            .unwrap();
        assert_eq!(out, vec![vec![3.0], vec![1.0], vec![9.0], vec![2.0]]);
        assert_eq!(stats.planned_batches, seen_lens.len());
        assert_eq!(stats.completed_batches, seen_lens.len());
        // The 9-token encoding (padded to 16) runs before or alongside smaller groups.
        assert_eq!(seen_lens[0], vec![9]);

        // Mismatched vector count is rejected.
        let err = plan
            .run_encoded(&mut EmbedStats::default(), |_, _| Ok(vec![]))
            .unwrap_err();
        assert!(err.to_string().contains("produced 0 vectors"));

        // Cancelled WorkControl stops before running any batch.
        let control = codesage_protocol::work::WorkControl::new(None);
        control.cancel(codesage_protocol::work::StopReason::ClientCancelled);
        let _scope = control.enter();
        let stopped = plan
            .run_encoded(&mut EmbedStats::default(), |_, _| {
                panic!("cancelled plan must not invoke embedder")
            })
            .unwrap_err();
        drop(_scope);
        assert!(
            stopped
                .downcast_ref::<codesage_protocol::work::WorkStopped>()
                .is_some()
        );

        // A byte-only BatchPlan::new has no encodings and errors on run_encoded.
        let unencoded = BatchPlan::new(&["x"], 2, 16, 32);
        let err = unencoded
            .run_encoded(&mut EmbedStats::default(), |_, _| Ok(vec![vec![1.0]]))
            .unwrap_err();
        assert!(err.to_string().contains("no pre-tokenized encodings"));
    }

    #[test]
    fn assemble_encoded_batch_pads_to_multiple_of_8_and_guards_empty() {
        let tok = test_word_tokenizer();
        let e1 = tok.encode("a b c", false).unwrap();
        let e2 = tok.encode("a", false).unwrap();
        let (seq_len, ids, mask, tokens) = assemble_encoded_batch(&[&e1, &e2], 99).unwrap();
        assert_eq!(seq_len, 8);
        assert_eq!(tokens, 4);
        assert_eq!(
            ids,
            vec![1, 2, 3, 99, 99, 99, 99, 99, 1, 99, 99, 99, 99, 99, 99, 99]
        );
        assert_eq!(mask, vec![1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);

        // Empty encodings (special-tokenless custom tokenizer) must fail before ORT.
        let empty = tok.encode("", false).unwrap();
        assert_eq!(empty.len(), 0);
        let err = assemble_encoded_batch(&[&empty], 0).unwrap_err();
        assert!(err.to_string().contains("all empty"));
    }

    #[test]
    fn pool_hidden_handles_unpadded_mean_cls_and_pre_pooled() {
        let tok = test_word_tokenizer();
        let e1 = tok.encode("a b", false).unwrap();
        let e2 = tok.encode("a", false).unwrap();
        let seq_len = 8;
        let dim = 2;
        // Row 0: token0=(2,0), token1=(0,2), padding=(999,999) -> mean=(1,1) -> norm=(1/sqrt2, 1/sqrt2)
        // Row 1: token0=(0,4), padding=(999,999) -> mean=(0,4) -> norm=(0,1)
        let mut hidden = vec![999.0f32; 2 * seq_len * dim];
        hidden[0] = 2.0;
        hidden[1] = 0.0;
        hidden[2] = 0.0;
        hidden[3] = 2.0;
        let row1 = seq_len * dim;
        hidden[row1] = 0.0;
        hidden[row1 + 1] = 4.0;

        let mean = pool_hidden(
            &hidden,
            &[&e1, &e2],
            seq_len,
            dim,
            PoolingStrategy::Mean,
            false,
        )
        .unwrap();
        assert!((mean[0][0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!((mean[0][1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        assert!((mean[1][0]).abs() < 1e-5);
        assert!((mean[1][1] - 1.0).abs() < 1e-5);

        let cls = pool_hidden(
            &hidden,
            &[&e1, &e2],
            seq_len,
            dim,
            PoolingStrategy::Cls,
            false,
        )
        .unwrap();
        assert!((cls[0][0] - 1.0).abs() < 1e-5);
        assert!((cls[1][1] - 1.0).abs() < 1e-5);

        let pre = pool_hidden(
            &[3.0, 4.0, 0.0, 5.0],
            &[&e1, &e2],
            seq_len,
            dim,
            PoolingStrategy::Mean,
            true,
        )
        .unwrap();
        assert!((pre[0][0] - 0.6).abs() < 1e-5);
        assert!((pre[0][1] - 0.8).abs() < 1e-5);
        assert!((pre[1][1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn l2_normalized_and_pool_hidden_reject_non_finite_and_overflow_while_preserving_zeros() {
        for bad in [
            &[f32::INFINITY, 0.0][..],
            &[f32::NEG_INFINITY, 1.0][..],
            &[f32::NAN, 1.0][..],
            &[f32::MAX, f32::MAX][..],
        ] {
            assert!(
                l2_normalized(bad).is_err(),
                "l2_normalized({bad:?}) must return Err"
            );
        }
        assert_eq!(l2_normalized(&[0.0, 0.0]).unwrap(), vec![0.0, 0.0]);

        let tok = test_word_tokenizer();
        let enc = tok.encode("a", false).unwrap();
        let empty_enc = tok.encode("", false).unwrap();
        let seq_len = 8;
        let dim = 2;

        // Pre-pooled path rejects NaN, Inf, and norm overflow, while preserving finite zero rows.
        for bad in [[f32::INFINITY, 0.0], [f32::NAN, 1.0], [f32::MAX, f32::MAX]] {
            assert!(
                pool_hidden(&bad, &[&enc], seq_len, dim, PoolingStrategy::Mean, true).is_err(),
                "pre-pooled pool_hidden({bad:?}) must return Err"
            );
        }
        assert_eq!(
            pool_hidden(
                &[0.0, 0.0],
                &[&enc],
                seq_len,
                dim,
                PoolingStrategy::Mean,
                true
            )
            .unwrap(),
            vec![vec![0.0, 0.0]]
        );

        // Mean and CLS pooling paths reject non-finite and overflowed token states.
        for bad in [[f32::INFINITY, 0.0], [f32::NAN, 1.0], [f32::MAX, f32::MAX]] {
            let mut hidden = vec![1.0f32; seq_len * dim];
            hidden[0] = bad[0];
            hidden[1] = bad[1];
            assert!(
                pool_hidden(&hidden, &[&enc], seq_len, dim, PoolingStrategy::Mean, false).is_err(),
                "mean pool_hidden({bad:?}) must return Err"
            );
            assert!(
                pool_hidden(&hidden, &[&enc], seq_len, dim, PoolingStrategy::Cls, false).is_err(),
                "cls pool_hidden({bad:?}) must return Err"
            );
        }

        // Finite zero-norm rows (both all-zero hidden states and unattended rows
        // in a mixed batch) remain valid instead of failing the batch.
        let mut zero_hidden = vec![1.0f32; seq_len * dim];
        zero_hidden[0] = 0.0;
        zero_hidden[1] = 0.0;
        assert_eq!(
            pool_hidden(
                &zero_hidden,
                &[&enc],
                seq_len,
                dim,
                PoolingStrategy::Mean,
                false
            )
            .unwrap(),
            vec![vec![0.0, 0.0]]
        );
        assert_eq!(
            pool_hidden(
                &zero_hidden,
                &[&enc],
                seq_len,
                dim,
                PoolingStrategy::Cls,
                false
            )
            .unwrap(),
            vec![vec![0.0, 0.0]]
        );

        let mut mixed_hidden = vec![0.0f32; 2 * seq_len * dim];
        mixed_hidden[0] = 3.0;
        mixed_hidden[1] = 4.0;
        let mixed = pool_hidden(
            &mixed_hidden,
            &[&enc, &empty_enc],
            seq_len,
            dim,
            PoolingStrategy::Mean,
            false,
        )
        .unwrap();
        assert!((mixed[0][0] - 0.6).abs() < 1e-5);
        assert!((mixed[0][1] - 0.8).abs() < 1e-5);
        assert_eq!(mixed[1], vec![0.0, 0.0]);
    }

    #[test]
    fn pinned_pool_key_shares_across_projects_while_unpinned_stays_per_project() {
        let pinned_a = ModelAuthorization {
            root: Some(PathBuf::from("/proj-a")),
            allow_any: false,
        };
        let pinned_b = ModelAuthorization {
            root: Some(PathBuf::from("/proj-b")),
            allow_any: false,
        };
        let unpinned_a = ModelAuthorization {
            root: Some(PathBuf::from("/proj-a")),
            allow_any: true,
        };
        let unpinned_b = ModelAuthorization {
            root: Some(PathBuf::from("/proj-b")),
            allow_any: true,
        };
        let model = "jinaai/jina-embeddings-v2-base-code";
        assert_eq!(
            pinned_a.pool_key(model).unwrap(),
            pinned_b.pool_key(model).unwrap(),
            "pinned allowlisted models must share one resident session across projects"
        );
        assert_ne!(
            unpinned_a.pool_key(model).unwrap(),
            pinned_a.pool_key(model).unwrap(),
            "unpinned bypass must never share a pinned session"
        );
        assert_ne!(
            unpinned_a.pool_key(model).unwrap(),
            unpinned_b.pool_key(model).unwrap(),
            "unpinned bypasses stay isolated per project root"
        );
    }

    #[test]
    fn length_ordered_batches_reject_a_short_batch() {
        let err = embed_in_length_order(
            &["a", "b"],
            2,
            usize::MAX,
            usize::MAX,
            &mut EmbedStats::default(),
            |_, _| Ok(vec![vec![0.0]]),
        )
        .unwrap_err();
        assert!(err.to_string().contains("1 vectors for 2 texts"), "{err}");
    }

    #[test]
    fn length_ordered_batches_stop_when_the_work_control_is_cancelled() {
        use codesage_protocol::work::{StopReason, WorkControl, WorkStopped};

        let control = WorkControl::new(None);
        let _scope = control.enter();
        let mut stats = EmbedStats::default();
        let mut calls = 0;
        let err = embed_in_length_order(
            &["a", "bb", "ccc", "dddd"],
            2,
            usize::MAX,
            usize::MAX,
            &mut stats,
            |batch, _| {
                calls += 1;
                control.cancel(StopReason::ClientCancelled);
                Ok(batch.iter().map(|_| vec![0.0]).collect())
            },
        )
        .unwrap_err();
        assert_eq!(calls, 1, "the batch after the cancellation must not run");
        assert_eq!(
            err.downcast_ref::<WorkStopped>().unwrap().reason,
            StopReason::ClientCancelled
        );
        assert_eq!((stats.planned_batches, stats.completed_batches), (2, 1));
    }

    #[test]
    fn allowlisted_models_have_pinned_artifacts() {
        for model in ALLOWED_MODELS {
            let pin = model_pin(model).unwrap_or_else(|| panic!("{model} missing model pin"));
            assert_eq!(
                pin.revision.len(),
                40,
                "{model} revision should be a git SHA"
            );
            assert_eq!(
                pin.tokenizer_sha256.len(),
                64,
                "{model} tokenizer hash should be sha256 hex"
            );
            assert!(
                pin.onnx_sha256.is_some() || pin.cuda_onnx.is_some(),
                "{model} needs a graph"
            );
            if let Some(sha256) = pin.onnx_sha256 {
                assert_eq!(sha256.len(), 64, "{model} ONNX hash should be sha256 hex");
            }
            if let Some(graph) = &pin.cuda_onnx {
                assert_eq!(
                    graph.sha256.len(),
                    64,
                    "{model} CUDA graph hash should be sha256 hex"
                );
                assert_ne!(graph.file, ONNX_ARTIFACT);
            }
            // A digest without its size would be downloaded as if unpinned.
            let repo = Repo::with_revision(pin.repo.to_string(), pin.revision.to_string());
            let graph = pin.cuda_onnx.as_ref();
            for (file, sha256) in [
                ("tokenizer.json", Some(pin.tokenizer_sha256)),
                (ONNX_ARTIFACT, pin.onnx_sha256),
                (ONNX_DATA_ARTIFACT, pin.onnx_data_sha256),
                (
                    graph.map_or("", |graph| graph.file),
                    graph.map(|graph| graph.sha256),
                ),
            ] {
                let found = pinned_file(&repo, file);
                assert_eq!(found.map(|pin| pin.sha256), sha256, "{model} {file}");
                assert!(found.is_none_or(|pin| pin.size > 0), "{model} {file}");
            }
        }
    }

    #[test]
    fn model_artifact_sha256_rejects_mismatch() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "codesage-model-hash-test-{}-{unique}",
            std::process::id()
        ));
        fs::write(&path, b"abc").unwrap();

        verify_model_artifact_sha256(
            "test/model",
            "tokenizer.json",
            &path,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )
        .unwrap();
        let err = verify_model_artifact_sha256(
            "test/model",
            "tokenizer.json",
            &path,
            "0000000000000000000000000000000000000000000000000000000000000000",
        )
        .expect_err("wrong pinned hash must be rejected");
        let _ = fs::remove_file(&path);

        assert!(
            err.to_string().contains("hash mismatch"),
            "error should explain the integrity failure: {err}"
        );
    }

    #[test]
    fn load_and_verify_session_snapshot_verifies_in_one_pass_and_repairs_once_on_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let tok_path = dir.path().join("tokenizer.json");
        let good_onnx = dir.path().join("good.onnx");
        let bad_onnx = dir.path().join("bad.onnx");
        let still_bad_onnx = dir.path().join("still_bad.onnx");
        fs::write(&tok_path, b"tok-bytes").unwrap();
        fs::write(&good_onnx, b"good-onnx-bytes").unwrap();
        fs::write(&bad_onnx, b"corrupt-onnx-bytes").unwrap();
        fs::write(&still_bad_onnx, b"still-corrupt-onnx").unwrap();

        let tok_sha: &'static str = Box::leak(
            crate::fingerprint::fresh_file_digest(&tok_path)
                .unwrap()
                .into_boxed_str(),
        );
        let good_sha: &'static str = Box::leak(
            crate::fingerprint::fresh_file_digest(&good_onnx)
                .unwrap()
                .into_boxed_str(),
        );
        let pin = ModelPin {
            model: "test/pinned",
            repo: "test/pinned",
            revision: "0123456789abcdef0123456789abcdef01234567",
            tokenizer_sha256: tok_sha,
            onnx_sha256: Some(good_sha),
            onnx_data_sha256: None,
            cuda_onnx: None,
            max_seq_length: 128,
            sizes: PinSizes {
                tokenizer: 9,
                onnx: Some(15),
                onnx_data: None,
                cuda_onnx: None,
            },
        };
        let mut noop_ort = |_: &Path, _: OrtRuntimeArg<'_>| Ok(());

        // 1. Valid pinned cache: verifies directly from the loaded buffer in one pass without invoking repair.
        let mut repair_calls = 0usize;
        let (ok_artifacts, ok_snap) = load_and_verify_session_snapshot(
            "test/pinned",
            Some(&pin),
            None,
            true,
            true,
            ModelArtifacts {
                tokenizer: tok_path.clone(),
                onnx: good_onnx.clone(),
                onnx_data: None,
                ort_runtime: None,
            },
            &mut noop_ort,
            |_: &str,
             _: &ModelPin,
             _: Option<&GraphPin>,
             _: ModelArtifacts,
             _: PinnedRepairNeeds| {
                repair_calls += 1;
                Ok(None)
            },
        )
        .unwrap();
        assert_eq!(repair_calls, 0, "valid pinned load must not trigger repair");
        assert_eq!(ok_artifacts.onnx, good_onnx);
        assert_eq!(ok_snap.onnx_bytes, b"good-onnx-bytes");

        // 2. Corrupted onnx cache: invokes repair once flagging only onnx and succeeds on pass 2.
        let mut repair_recover_calls = 0usize;
        let good_onnx_clone = good_onnx.clone();
        let (repaired_artifacts, repaired_snap) = load_and_verify_session_snapshot(
            "test/pinned",
            Some(&pin),
            None,
            true,
            true,
            ModelArtifacts {
                tokenizer: tok_path.clone(),
                onnx: bad_onnx.clone(),
                onnx_data: None,
                ort_runtime: None,
            },
            &mut noop_ort,
            |_: &str,
             _: &ModelPin,
             _: Option<&GraphPin>,
             mut artifacts: ModelArtifacts,
             needs: PinnedRepairNeeds| {
                repair_recover_calls += 1;
                assert_eq!(
                    needs,
                    PinnedRepairNeeds {
                        tokenizer: false,
                        onnx: true,
                        onnx_data: false,
                    }
                );
                artifacts.onnx = good_onnx_clone.clone();
                Ok(Some(artifacts))
            },
        )
        .unwrap();
        assert_eq!(repair_recover_calls, 1);
        assert_eq!(repaired_artifacts.onnx, good_onnx);
        assert_eq!(repaired_snap.onnx_bytes, b"good-onnx-bytes");

        // 3. Persistent mismatch after single refetch fails closed without a second repair attempt.
        let mut repair_fail_calls = 0usize;
        let still_bad_clone = still_bad_onnx.clone();
        let persistent_err = match load_and_verify_session_snapshot(
            "test/pinned",
            Some(&pin),
            None,
            true,
            true,
            ModelArtifacts {
                tokenizer: tok_path.clone(),
                onnx: bad_onnx.clone(),
                onnx_data: None,
                ort_runtime: None,
            },
            &mut noop_ort,
            |_: &str,
             _: &ModelPin,
             _: Option<&GraphPin>,
             mut artifacts: ModelArtifacts,
             _: PinnedRepairNeeds| {
                repair_fail_calls += 1;
                artifacts.onnx = still_bad_clone.clone();
                Ok(Some(artifacts))
            },
        ) {
            Ok(_) => panic!("persistent mismatch after refetch must fail closed"),
            Err(err) => err,
        };
        assert_eq!(repair_fail_calls, 1);
        assert!(
            format!("{persistent_err:#}").contains("after evicting the cached copy"),
            "{persistent_err:#}"
        );

        // 4. Unreadable pinned artifact (e.g. broken/missing or unreadable blob) invokes repair once and recovers.
        let missing_onnx = dir.path().join("missing.onnx");
        let mut unreadable_repair_calls = 0usize;
        let good_onnx_clone = good_onnx.clone();
        let (unreadable_repaired, unreadable_snap) = load_and_verify_session_snapshot(
            "test/pinned",
            Some(&pin),
            None,
            true,
            true,
            ModelArtifacts {
                tokenizer: tok_path.clone(),
                onnx: missing_onnx.clone(),
                onnx_data: None,
                ort_runtime: None,
            },
            &mut noop_ort,
            |_: &str,
             _: &ModelPin,
             _: Option<&GraphPin>,
             mut artifacts: ModelArtifacts,
             needs: PinnedRepairNeeds| {
                unreadable_repair_calls += 1;
                assert_eq!(
                    needs,
                    PinnedRepairNeeds {
                        tokenizer: false,
                        onnx: true,
                        onnx_data: false,
                    }
                );
                artifacts.onnx = good_onnx_clone.clone();
                Ok(Some(artifacts))
            },
        )
        .unwrap();
        assert_eq!(unreadable_repair_calls, 1);
        assert_eq!(unreadable_repaired.onnx, good_onnx);
        assert_eq!(unreadable_snap.onnx_bytes, b"good-onnx-bytes");

        // 5. Unreadable tokenizer + corrupted onnx flags BOTH in one repair pass and recovers on pass 2.
        let missing_tok = dir.path().join("missing-tokenizer.json");
        let mut multi_repair_calls = 0usize;
        let good_tok_clone = tok_path.clone();
        let good_onnx_clone = good_onnx.clone();
        let (_, multi_snap) = load_and_verify_session_snapshot(
            "test/pinned",
            Some(&pin),
            None,
            true,
            true,
            ModelArtifacts {
                tokenizer: missing_tok,
                onnx: bad_onnx.clone(),
                onnx_data: None,
                ort_runtime: None,
            },
            &mut noop_ort,
            |_: &str,
             _: &ModelPin,
             _: Option<&GraphPin>,
             mut artifacts: ModelArtifacts,
             needs: PinnedRepairNeeds| {
                multi_repair_calls += 1;
                assert_eq!(
                    needs,
                    PinnedRepairNeeds {
                        tokenizer: true,
                        onnx: true,
                        onnx_data: false,
                    }
                );
                artifacts.tokenizer = good_tok_clone.clone();
                artifacts.onnx = good_onnx_clone.clone();
                Ok(Some(artifacts))
            },
        )
        .unwrap();
        assert_eq!(multi_repair_calls, 1);
        assert_eq!(multi_snap.tokenizer_bytes, b"tok-bytes");
        assert_eq!(multi_snap.onnx_bytes, b"good-onnx-bytes");

        // 6. Undeclared adjacent sidecar fails closed without triggering repair even when onnx is corrupt.
        let stray_dir = tempfile::tempdir().unwrap();
        let stray_onnx = stray_dir.path().join("model.onnx");
        fs::write(&stray_onnx, b"corrupt-onnx-bytes").unwrap();
        fs::write(stray_dir.path().join("model.onnx_data"), b"stray-weights").unwrap();
        let mut stray_repair_calls = 0usize;
        let stray_err = load_and_verify_session_snapshot(
            "test/pinned",
            Some(&pin),
            None,
            true,
            true,
            ModelArtifacts {
                tokenizer: tok_path.clone(),
                onnx: stray_onnx,
                onnx_data: None,
                ort_runtime: None,
            },
            &mut noop_ort,
            |_: &str,
             _: &ModelPin,
             _: Option<&GraphPin>,
             _: ModelArtifacts,
             _: PinnedRepairNeeds| {
                stray_repair_calls += 1;
                Ok(None)
            },
        )
        .err()
        .expect("undeclared sidecar must fail closed");
        assert_eq!(
            stray_repair_calls, 0,
            "undeclared sidecar must never trigger cache repair: {stray_err:#}"
        );

        // 7. ONNX Runtime verification failure fails closed without triggering repair even when onnx is corrupt.
        let fake_ort = dir.path().join("libonnxruntime.so");
        fs::write(&fake_ort, b"ort-bytes").unwrap();
        let mut fail_ort =
            |_: &Path, _: OrtRuntimeArg<'_>| anyhow::bail!("injected ort runtime drift");
        let mut ort_repair_calls = 0usize;
        let ort_err = load_and_verify_session_snapshot(
            "test/pinned",
            Some(&pin),
            None,
            true,
            true,
            ModelArtifacts {
                tokenizer: tok_path,
                onnx: bad_onnx,
                onnx_data: None,
                ort_runtime: Some(fake_ort),
            },
            &mut fail_ort,
            |_: &str,
             _: &ModelPin,
             _: Option<&GraphPin>,
             _: ModelArtifacts,
             _: PinnedRepairNeeds| {
                ort_repair_calls += 1;
                Ok(None)
            },
        )
        .err()
        .expect("ort verification failure must fail closed");
        assert_eq!(
            ort_repair_calls, 0,
            "ort runtime drift must never trigger model repair: {ort_err:#}"
        );

        // 8. Verified-read reuse baseline detects adjacent `onnx/model.onnx_data`
        // (regular file or dangling symlink) AND post-read/pre-return mutation
        // without re-stat'ing after load.
        let baseline_dir = tempfile::tempdir().unwrap();
        let onnx_dir = baseline_dir.path().join("onnx");
        fs::create_dir_all(&onnx_dir).unwrap();
        let b_tok = baseline_dir.path().join("tokenizer.json");
        let b_onnx = onnx_dir.join("model.onnx");
        fs::write(&b_tok, b"tok-bytes").unwrap();
        fs::write(&b_onnx, b"good-onnx-bytes").unwrap();
        let (b_artifacts, b_snap) = load_and_verify_session_snapshot(
            "test/pinned",
            Some(&pin),
            None,
            true,
            true,
            ModelArtifacts {
                tokenizer: b_tok,
                onnx: b_onnx.clone(),
                onnx_data: None,
                ort_runtime: None,
            },
            &mut noop_ort,
            |_: &str,
             _: &ModelPin,
             _: Option<&GraphPin>,
             _: ModelArtifacts,
             _: PinnedRepairNeeds| { Ok(None) },
        )
        .unwrap();
        let baseline = SessionReuseBaseline {
            loaded_artifacts: b_artifacts,
            loaded_reuse_key: b_snap.reuse_key,
            configured_artifacts: None,
        };
        assert!(
            baseline.still_matches(),
            "untouched verified baseline must match"
        );

        let adjacent_sidecar = onnx_dir.join("model.onnx_data");
        fs::write(&adjacent_sidecar, b"stray-sidecar").unwrap();
        assert!(
            !baseline.still_matches(),
            "adding adjacent onnx/model.onnx_data must invalidate warm reuse baseline"
        );
        fs::remove_file(&adjacent_sidecar).unwrap();
        assert!(baseline.still_matches());

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                baseline_dir.path().join("does-not-exist"),
                &adjacent_sidecar,
            )
            .unwrap();
            assert!(
                !baseline.still_matches(),
                "dangling symlink at adjacent onnx/model.onnx_data must invalidate warm reuse baseline"
            );
            fs::remove_file(&adjacent_sidecar).unwrap();
            assert!(baseline.still_matches());
        }

        // Replacing `model.onnx` after the verified read invalidates the captured baseline.
        fs::write(&b_onnx, b"damaged-after-read").unwrap();
        assert!(
            !baseline.still_matches(),
            "post-read mutation must invalidate the verified-read baseline"
        );
    }

    #[test]
    fn verify_with_refetch_returns_cached_when_hash_matches() {
        let mut evictions = 0u32;
        let mut refetches = 0u32;
        let out = verify_with_refetch(
            "cached",
            |_| Ok(()),
            |_| {
                evictions += 1;
                Ok(())
            },
            || {
                refetches += 1;
                Ok("fresh")
            },
        )
        .unwrap();
        assert_eq!(out, "cached");
        assert_eq!((evictions, refetches), (0, 0));
    }

    #[test]
    fn verify_with_refetch_evicts_and_refetches_once_on_cache_corruption() {
        let mut evictions = 0u32;
        let out = verify_with_refetch(
            "cached",
            |p: &&str| {
                if *p == "cached" {
                    Err(anyhow::anyhow!("hash mismatch"))
                } else {
                    Ok(())
                }
            },
            |_| {
                evictions += 1;
                Ok(())
            },
            || Ok("fresh"),
        )
        .unwrap();
        assert_eq!(out, "fresh");
        assert_eq!(evictions, 1);
    }

    #[test]
    fn verify_with_refetch_fails_closed_when_mismatch_survives_redownload() {
        let mut verifies = 0u32;
        let mut refetches = 0u32;
        let err = verify_with_refetch(
            "cached",
            |_: &&str| {
                verifies += 1;
                Err(anyhow::anyhow!("hash mismatch"))
            },
            |_| Ok(()),
            || {
                refetches += 1;
                Ok("fresh")
            },
        )
        .expect_err("a mismatch on freshly downloaded bytes must stay a hard failure");
        assert_eq!(refetches, 1, "exactly one re-download attempt");
        assert_eq!(verifies, 2);
        let chain = format!("{err:#}");
        assert!(
            chain.contains("hash mismatch"),
            "original error must be preserved: {chain}"
        );
        assert!(
            chain.contains("re-downloading"),
            "context should say the retry happened: {chain}"
        );
    }

    #[test]
    fn verify_with_refetch_propagates_eviction_failure_without_refetching() {
        let mut refetches = 0u32;
        let err = verify_with_refetch(
            "cached",
            |_: &&str| Err(anyhow::anyhow!("hash mismatch")),
            |_| Err(anyhow::anyhow!("permission denied")),
            || {
                refetches += 1;
                Ok("fresh")
            },
        )
        .expect_err("eviction failure must propagate");
        assert_eq!(refetches, 0);
        assert!(format!("{err:#}").contains("permission denied"));
    }

    #[test]
    fn evicting_a_plain_cached_file_removes_it() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "codesage-evict-plain-test-{}-{unique}",
            std::process::id()
        ));
        fs::write(&path, b"corrupted").unwrap();

        evict_cached_artifact(&path).unwrap();

        assert!(!path.exists(), "cached file should be gone");
    }

    #[cfg(unix)]
    #[test]
    fn evicting_a_cached_symlink_removes_only_failing_snapshot_and_preserves_shared_blob() {
        let root = tempfile::tempdir().unwrap();
        let blobs = root.path().join("blobs");
        let snapshot_dir = root.path().join("snapshots/rev1");
        let onnx_dir = snapshot_dir.join("onnx");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&onnx_dir).unwrap();

        // Simulate a content-addressed blob shared by a verified tokenizer and
        // a wrong graph download that returned the tokenizer's bytes.
        let shared_bytes = b"verified-tokenizer-payload";
        let shared_blob = blobs.join("shared-content-addressed-sha256");
        fs::write(&shared_blob, shared_bytes).unwrap();

        let tokenizer_pointer = snapshot_dir.join("tokenizer.json");
        let graph_pointer = onnx_dir.join("model.onnx");
        std::os::unix::fs::symlink(
            "../../blobs/shared-content-addressed-sha256",
            &tokenizer_pointer,
        )
        .unwrap();
        std::os::unix::fs::symlink(
            "../../../blobs/shared-content-addressed-sha256",
            &graph_pointer,
        )
        .unwrap();

        evict_cached_artifact(&graph_pointer).unwrap();

        assert!(
            graph_pointer.symlink_metadata().is_err(),
            "failing graph snapshot symlink must be removed"
        );
        assert!(
            shared_blob.is_file(),
            "shared content-addressed blob must not be unlinked on snapshot eviction"
        );
        assert_eq!(
            fs::read(&tokenizer_pointer).unwrap(),
            shared_bytes,
            "already-verified tokenizer snapshot must stay intact after evicting graph snapshot"
        );
    }

    #[cfg(unix)]
    #[test]
    fn evicting_a_symlink_escaping_the_cache_removes_only_the_link() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "codesage-evict-escape-test-{}-{unique}",
            std::process::id()
        ));
        let cache = base.join("cache");
        let blobs = cache.join("blobs");
        let snapshots = cache.join("snapshots");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snapshots).unwrap();
        let victim = base.join("victim.bin");
        fs::write(&victim, b"precious").unwrap();
        let pointer = snapshots.join("model.onnx");
        std::os::unix::fs::symlink("../../victim.bin", &pointer).unwrap();

        evict_cached_artifact(&pointer).unwrap();

        let pointer_gone = pointer.symlink_metadata().is_err();
        let victim_survives = victim.exists();
        let _ = fs::remove_dir_all(&base);
        assert!(pointer_gone, "the escaping symlink itself should be gone");
        assert!(
            victim_survives,
            "a target outside the cache boundary must never be deleted"
        );
    }

    #[cfg(unix)]
    #[test]
    fn evicting_a_dangling_symlink_removes_the_link() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "codesage-evict-dangling-test-{}-{unique}",
            std::process::id()
        ));
        let blobs = root.join("blobs");
        let snapshots = root.join("snapshots");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snapshots).unwrap();
        let pointer = snapshots.join("tokenizer.json");
        std::os::unix::fs::symlink("../blobs/never-written", &pointer).unwrap();

        evict_cached_artifact(&pointer).unwrap();

        let pointer_gone = pointer.symlink_metadata().is_err();
        let _ = fs::remove_dir_all(&root);
        assert!(pointer_gone, "dangling snapshot symlink should be gone");
    }

    #[test]
    fn arbitrary_model_is_rejected_without_override() {
        let err = validate_model_allowed("evil/backdoored-model", false)
            .expect_err("repo-supplied model names outside the allowlist must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("evil/backdoored-model"),
            "error should name the rejected model: {msg}"
        );
        assert!(
            msg.contains("CODESAGE_ALLOW_ANY_MODEL"),
            "error should name the escape hatch: {msg}"
        );
    }

    #[test]
    fn allow_any_override_bypasses_allowlist() {
        assert!(validate_model_allowed("evil/backdoored-model", true).is_ok());
    }

    #[test]
    fn allow_any_needs_env_eligibility_and_project_opt_in() {
        let root = Path::new("/home/user/proj");
        let listed = "/home/user/proj\n";
        assert!(allow_any_for_project_root(Some(root), true, listed));
        // Env flag set, but a project that was never opted in: still refused.
        assert!(!allow_any_for_project_root(
            Some(root),
            true,
            "/home/user/other\n"
        ));
        // Opted-in project, but the env flag not set: still refused.
        assert!(!allow_any_for_project_root(Some(root), false, listed));
        assert!(!allow_any_for_project_root(None, true, listed));
        assert!(!allow_any_for_project_root(None, false, ""));
    }

    #[test]
    fn effective_bypass_allows_opted_in_project_and_refuses_other_projects() {
        let listed = "/home/user/trusted\n";
        let trusted = Path::new("/home/user/trusted");
        let cloned = Path::new("/home/user/cloned-evil");
        assert!(
            validate_model_allowed(
                "evil/backdoored-model",
                allow_any_for_project_root(Some(trusted), true, listed)
            )
            .is_ok(),
            "opted-in project loads unpinned"
        );
        let err = validate_model_allowed(
            "evil/backdoored-model",
            allow_any_for_project_root(Some(cloned), true, listed),
        )
        .expect_err("flag set without project opt-in must still refuse");
        let msg = err.to_string();
        assert!(
            msg.contains("allowed-models"),
            "refusal should point at the opt-in file: {msg}"
        );
        assert!(
            msg.contains("CODESAGE_ALLOW_ANY_MODEL"),
            "refusal should still name the env half of the opt-in: {msg}"
        );
    }

    #[test]
    fn project_opt_in_ignores_comments_blanks_and_matches_trailing_slash() {
        let root = Path::new("/home/user/proj");
        let contents = "# trusted projects\n\n  /home/user/proj/  \n/home/user/other\n";
        assert!(project_listed_in_allowlist(root, contents));
        assert!(!project_listed_in_allowlist(
            Path::new("/home/user/eve"),
            contents
        ));
        assert!(
            !project_listed_in_allowlist(root, "# /home/user/proj\n"),
            "a commented-out entry must not opt a project in"
        );
    }

    #[test]
    fn project_root_discovery_walks_up_to_the_codesage_marker() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join(".codesage")).unwrap();
        let nested = dir.path().join("a").join("b");
        fs::create_dir_all(&nested).unwrap();
        assert_eq!(
            find_project_root_from(&nested),
            Some(dir.path().to_path_buf())
        );
        assert_eq!(
            find_project_root_from(dir.path()),
            Some(dir.path().to_path_buf())
        );

        let bare = tempfile::tempdir().unwrap();
        assert_eq!(find_project_root_from(bare.path()), None);
    }

    #[test]
    fn allowlist_path_prefers_xdg_over_home_and_fails_closed() {
        assert_eq!(
            user_config_path_from(
                Some(OsStr::new("/xdg")),
                Some(OsStr::new("/home/u")),
                ALLOWED_MODELS_FILE
            ),
            Some(PathBuf::from("/xdg/codesage/allowed-models"))
        );
        assert_eq!(
            user_config_path_from(None, Some(OsStr::new("/home/u")), ALLOWED_MODELS_FILE),
            Some(PathBuf::from("/home/u/.config/codesage/allowed-models"))
        );
        // Empty values are the same as unset (mirrors the HF_HOME/HOME
        // handling): XDG falls back to HOME, and no home fails closed.
        assert_eq!(
            user_config_path_from(
                Some(OsStr::new("")),
                Some(OsStr::new("/home/u")),
                ALLOWED_MODELS_FILE
            ),
            Some(PathBuf::from("/home/u/.config/codesage/allowed-models"))
        );
        assert_eq!(user_config_path_from(None, None, ALLOWED_MODELS_FILE), None);
        assert_eq!(
            user_config_path_from(None, Some(OsStr::new("")), ALLOWED_MODELS_FILE),
            None
        );
    }

    #[test]
    fn init_model_file_names_an_embedder_or_leaves_the_default() {
        for contents in ["", "\n# IA0x00/codesage-embed-jina-v2-12l\n"] {
            assert_eq!(init_embedder_from(contents).unwrap(), DEFAULT_EMBEDDER);
        }
        assert_eq!(
            init_embedder_from("# big\n  IA0x00/codesage-embed-jina-v2-12l \n").unwrap(),
            CODESAGE_EMBED_JINA_V2_12L_MODEL
        );
        for model in ["cross-encoder/ms-marco-MiniLM-L6-v2", "someone/else"] {
            let err = init_embedder_from(model).unwrap_err().to_string();
            assert!(err.contains(model), "{err}");
        }
        for model in INIT_EMBEDDERS {
            assert!(ALLOWED_MODELS.contains(model), "{model}");
        }
    }

    #[test]
    fn unpinned_warning_names_model_and_resolved_revision() {
        let msg = unpinned_load_message("evil/backdoored-model", None);
        assert!(
            msg.contains("evil/backdoored-model"),
            "warning must name the model: {msg}"
        );
        assert!(
            msg.contains("unpinned"),
            "warning must say the load is unpinned: {msg}"
        );
        let msg = unpinned_load_message("evil/backdoored-model", Some("abc123"));
        assert!(
            msg.contains("evil/backdoored-model") && msg.contains("abc123"),
            "warning must name model and revision: {msg}"
        );
    }

    #[test]
    fn artifact_resolution_is_gated_on_the_allowlist_before_any_lookup() {
        // The fingerprint path resolves model files by the repo-supplied
        // name; an unvalidated name must fail here, offline, before any
        // hub lookup. Using a thread-local pinned authorization scope avoids
        // mutating process-wide env vars across parallel tests even when the
        // outer shell sets CODESAGE_ALLOW_ANY_MODEL=1.
        ModelAuthorization::pinned().scope(|| {
            assert!(
                !allow_any_model_from_env(),
                "pinned authorization scope must disable allow-any bypass"
            );
            let err = resolve_model_artifacts("evil/backdoored-model", "cpu")
                .expect_err("unallowlisted model must not be resolved");
            assert!(
                err.to_string()
                    .contains("not on CodeSage's validated-model allowlist"),
                "{err:#}"
            );
            assert_eq!(cached_model_artifacts("evil/backdoored-model", "cpu"), None);
        });
    }

    /// Creates `root/<artifact>` so a memo hit's existence check passes,
    /// returning the path the way a real fetch would.
    fn fake_fetch(root: &Path, artifact: &str) -> PathBuf {
        let path = root.join(artifact);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, artifact).unwrap();
        path
    }

    /// The sidecar probe for a call whose sidecar fetch succeeds: the file
    /// list is only consulted after a failed fetch.
    fn no_probe() -> Result<bool> {
        panic!("the file list must not be consulted when the sidecar fetch succeeds")
    }

    /// A refetch that fails on the occupied name of a dangling snapshot link.
    fn hf_dangling_symlink_error(artifact: &str) -> anyhow::Error {
        anyhow::Error::from(std::io::Error::from(std::io::ErrorKind::AlreadyExists))
            .context(format!("failed to download {artifact}"))
    }

    #[test]
    fn artifact_paths_are_fetched_once_per_hf_home() {
        let root_a = tempfile::tempdir().unwrap();
        let root_b = tempfile::tempdir().unwrap();
        let fetches = Cell::new(0u32);
        let resolve = |root: &Path| {
            resolve_hf_artifact_paths(
                Some(root),
                "test/memoized-model",
                Some("rev"),
                ONNX_ARTIFACT,
                SidecarExpectation::Unknown,
                |artifact| {
                    fetches.set(fetches.get() + 1);
                    Ok(fake_fetch(root, artifact))
                },
                no_probe,
            )
            .unwrap()
        };

        let first = resolve(root_a.path());
        assert_eq!(
            fetches.get(),
            3,
            "tokenizer, graph, and sidecar fetched once"
        );
        assert_eq!(first.0, root_a.path().join("tokenizer.json"));
        assert_eq!(first.2, Some(root_a.path().join("onnx/model.onnx_data")));

        let again = resolve(root_a.path());
        assert_eq!(again, first, "the memo serves the same paths");
        assert_eq!(fetches.get(), 3, "a repeat resolution fetches nothing");

        let other = resolve(root_b.path());
        assert_eq!(fetches.get(), 6, "another HF_HOME resolves independently");
        assert_ne!(other, first);
        assert!(other.0.starts_with(root_b.path()), "{}", other.0.display());
    }

    #[test]
    fn artifact_paths_are_keyed_by_model() {
        let root = tempfile::tempdir().unwrap();
        let fetches = Cell::new(0u32);
        let resolve = |model: &str| {
            resolve_hf_artifact_paths(
                Some(root.path()),
                model,
                Some("rev"),
                ONNX_ARTIFACT,
                SidecarExpectation::Unknown,
                |artifact| {
                    fetches.set(fetches.get() + 1);
                    Ok(fake_fetch(&root.path().join(model), artifact))
                },
                no_probe,
            )
            .unwrap()
        };

        let minilm = resolve("test/keyed-minilm");
        assert_eq!(fetches.get(), 3);
        let jina = resolve("test/keyed-jina");
        assert_eq!(
            fetches.get(),
            6,
            "a second model under the same root is its own key"
        );
        assert_ne!(jina, minilm);
        assert!(jina.0.starts_with(root.path().join("test/keyed-jina")));
        assert!(minilm.0.starts_with(root.path().join("test/keyed-minilm")));

        assert_eq!(resolve("test/keyed-minilm"), minilm);
        assert_eq!(resolve("test/keyed-jina"), jina);
        assert_eq!(fetches.get(), 6, "both keys are served from the memo");
    }

    #[test]
    fn artifact_paths_are_keyed_by_revision() {
        let root = tempfile::tempdir().unwrap();
        let fetches = Cell::new(0u32);
        let resolve = |revision: Option<&str>| {
            resolve_hf_artifact_paths(
                Some(root.path()),
                "test/keyed-revision",
                revision,
                ONNX_ARTIFACT,
                SidecarExpectation::Unknown,
                |artifact| {
                    fetches.set(fetches.get() + 1);
                    Ok(fake_fetch(
                        &root.path().join(revision.unwrap_or("main")),
                        artifact,
                    ))
                },
                no_probe,
            )
            .unwrap()
        };

        let pinned = resolve(Some("rev"));
        assert_eq!(fetches.get(), 3);
        let unpinned = resolve(None);
        assert_eq!(
            fetches.get(),
            6,
            "the unpinned revision is a distinct key from the pinned one"
        );
        assert_ne!(unpinned, pinned);
        assert!(pinned.0.starts_with(root.path().join("rev")));
        assert!(unpinned.0.starts_with(root.path().join("main")));

        assert_eq!(resolve(Some("rev")), pinned);
        assert_eq!(resolve(None), unpinned);
        assert_eq!(fetches.get(), 6, "both keys are served from the memo");
    }

    #[test]
    fn artifact_paths_memo_is_dropped_when_a_file_disappears() {
        let root = tempfile::tempdir().unwrap();
        let fetches = Cell::new(0u32);
        let graph_symlink_dangling = Cell::new(false);
        let resolve = || {
            resolve_hf_artifact_paths(
                Some(root.path()),
                "test/evicted-model",
                Some("rev"),
                ONNX_ARTIFACT,
                SidecarExpectation::Unknown,
                |artifact| {
                    fetches.set(fetches.get() + 1);
                    if artifact == "onnx/model.onnx" && graph_symlink_dangling.get() {
                        return Err(hf_dangling_symlink_error(artifact));
                    }
                    Ok(fake_fetch(root.path(), artifact))
                },
                no_probe,
            )
        };

        let first = resolve().unwrap();
        assert_eq!(fetches.get(), 3);
        assert_eq!(resolve().unwrap(), first);
        assert_eq!(fetches.get(), 3, "all files present: served from the memo");

        fs::remove_file(&first.1).unwrap();
        assert_eq!(
            resolve().unwrap(),
            first,
            "the refetch lands on the same paths"
        );
        assert_eq!(
            fetches.get(),
            6,
            "a missing graph invalidates the entry and all three are refetched"
        );

        fs::remove_file(first.2.as_ref().unwrap()).unwrap();
        assert_eq!(resolve().unwrap(), first);
        assert_eq!(
            fetches.get(),
            9,
            "a missing sidecar invalidates the entry too"
        );

        // A snapshot symlink over a deleted blob is a miss too: the entry
        // must be dropped, and a failed refetch surfaces its error and
        // memoizes nothing.
        fs::remove_file(&first.1).unwrap();
        std::os::unix::fs::symlink(root.path().join("gone-blob"), &first.1).unwrap();
        graph_symlink_dangling.set(true);
        let err = resolve().expect_err("a dangling graph symlink surfaces the refetch failure");
        assert_eq!(
            fetches.get(),
            5 + 6,
            "the dangling symlink invalidated the entry: tokenizer and graph were re-attempted"
        );
        assert!(
            err.chain().any(|cause| {
                cause
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|io| io.kind() == std::io::ErrorKind::AlreadyExists)
            }),
            "{err:?}"
        );
        let key = (
            Some(root.path().to_path_buf()),
            "test/evicted-model".to_string(),
            Some("rev".to_string()),
            ONNX_ARTIFACT,
        );
        assert!(
            !artifact_paths_memo()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains_key(&key),
            "a failed graph fetch memoizes nothing"
        );
    }

    #[test]
    fn artifact_paths_memoize_a_sidecar_the_file_list_proves_absent() {
        let root = tempfile::tempdir().unwrap();
        let fetches = Cell::new(0u32);
        let probes = Cell::new(0u32);
        let err = resolve_hf_artifact_paths(
            Some(root.path()),
            "test/small-model",
            None,
            ONNX_ARTIFACT,
            SidecarExpectation::Unknown,
            |_| {
                fetches.set(fetches.get() + 1);
                Err(anyhow::anyhow!("network down"))
            },
            no_probe,
        )
        .expect_err("a failed tokenizer fetch must surface");
        assert!(err.to_string().contains("network down"));
        assert_eq!(fetches.get(), 1);

        let resolve = || {
            resolve_hf_artifact_paths(
                Some(root.path()),
                "test/small-model",
                None,
                ONNX_ARTIFACT,
                SidecarExpectation::Unknown,
                |artifact| {
                    fetches.set(fetches.get() + 1);
                    if artifact == ONNX_DATA_ARTIFACT {
                        return Err(anyhow::anyhow!("request error: status 404"));
                    }
                    Ok(fake_fetch(root.path(), artifact))
                },
                || {
                    probes.set(probes.get() + 1);
                    Ok(false)
                },
            )
            .unwrap()
        };

        let first = resolve();
        assert_eq!(
            fetches.get(),
            4,
            "the tokenizer failure was not memoized; all three fetched"
        );
        assert_eq!(
            probes.get(),
            1,
            "the file list is consulted once after the 404"
        );
        assert_eq!(first.2, None);

        assert_eq!(resolve(), first);
        assert_eq!(
            fetches.get(),
            4,
            "a proven-absent sidecar is not re-attempted"
        );
        assert_eq!(probes.get(), 1, "and the file list is not re-read");
    }

    #[test]
    fn artifact_paths_retry_a_sidecar_that_is_listed_or_unverifiable() {
        let root = tempfile::tempdir().unwrap();
        let fetches = Cell::new(0u32);
        let sidecar_err = Cell::new(Some("request error: status 503"));
        let resolve = |probe: &dyn Fn() -> Result<bool>| {
            resolve_hf_artifact_paths(
                Some(root.path()),
                "test/large-model",
                Some("rev"),
                ONNX_ARTIFACT,
                SidecarExpectation::Unknown,
                |artifact| {
                    fetches.set(fetches.get() + 1);
                    if artifact == ONNX_DATA_ARTIFACT
                        && let Some(message) = sidecar_err.get()
                    {
                        return Err(anyhow::anyhow!(message));
                    }
                    Ok(fake_fetch(root.path(), artifact))
                },
                probe,
            )
            .unwrap()
        };

        // Listed upstream, fetch failed: a transient failure on a model that
        // does ship external weights. Memoizing absence here would break
        // every later session build until the daemon restarts.
        let first = resolve(&|| Ok(true));
        assert_eq!(fetches.get(), 3);
        assert_eq!(
            first.2, None,
            "an unresolved sidecar is reported as absent for this call"
        );

        // The file list itself unavailable: no answer either way.
        assert_eq!(
            resolve(&|| Err(anyhow::anyhow!("request error: timeout"))),
            first
        );
        assert_eq!(
            fetches.get(),
            4,
            "only the sidecar is re-attempted; tokenizer and graph come from the memo"
        );

        // The hub recovers: the sidecar lands and the memo is complete.
        sidecar_err.set(None);
        let resolved = resolve(&no_probe);
        assert_eq!(fetches.get(), 5);
        assert_eq!(
            resolved.2,
            Some(root.path().join(ONNX_DATA_ARTIFACT)),
            "the sidecar is picked up once its fetch succeeds"
        );
        assert_eq!((&resolved.0, &resolved.1), (&first.0, &first.1));

        assert_eq!(resolve(&no_probe), resolved);
        assert_eq!(
            fetches.get(),
            5,
            "a fetched sidecar is served from the memo"
        );
    }

    /// The sidecar probe for a pinned load: the pin already answered, so the
    /// file list must never be consulted.
    fn no_pinned_probe() -> Result<bool> {
        panic!("the file list must not be consulted when the pin declares the sidecar outcome")
    }

    #[test]
    fn artifact_paths_skip_a_sidecar_the_pin_declares_absent() {
        let root = tempfile::tempdir().unwrap();
        let fetches = Cell::new(0u32);
        let resolve = || {
            resolve_hf_artifact_paths(
                Some(root.path()),
                "test/pinned-small-model",
                Some("rev"),
                ONNX_ARTIFACT,
                SidecarExpectation::Absent,
                |artifact| {
                    assert_ne!(
                        artifact, ONNX_DATA_ARTIFACT,
                        "a pin that declares no sidecar must not fetch one"
                    );
                    fetches.set(fetches.get() + 1);
                    Ok(fake_fetch(root.path(), artifact))
                },
                no_pinned_probe,
            )
            .unwrap()
        };

        let first = resolve();
        assert_eq!(fetches.get(), 2, "tokenizer and graph only; no sidecar GET");
        assert_eq!(first.2, None);

        // `fetches` cannot tell a memoized absence (`Some(None)`) from an
        // unresolved sidecar (`None`): neither fetches under `Absent`. The
        // memo entry itself is the discriminator.
        let key = (
            Some(root.path().to_path_buf()),
            "test/pinned-small-model".to_string(),
            Some("rev".to_string()),
            ONNX_ARTIFACT,
        );
        let entry = artifact_paths_memo()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned()
            .expect("a pinned resolution memoizes its paths");
        assert_eq!(
            entry.sidecar,
            Some(None),
            "the declared absence is memoized as settled, not left unresolved"
        );

        assert_eq!(resolve(), first);
        assert_eq!(fetches.get(), 2, "a repeat resolution fetches nothing");
    }

    #[test]
    fn sidecar_expectation_derives_from_the_pin_the_loader_verifies() {
        let minilm = "sentence-transformers/all-MiniLM-L6-v2";
        assert_eq!(
            model_pin(minilm).unwrap().onnx_data_sha256,
            None,
            "this test assumes the MiniLM pin declares no sidecar"
        );
        assert_eq!(
            sidecar_expectation(minilm, false),
            SidecarExpectation::Absent,
            "an allowlisted pin with onnx_data_sha256: None declares the sidecar absent"
        );
        assert_eq!(
            sidecar_expectation(minilm, true),
            SidecarExpectation::Unknown,
            "CODESAGE_ALLOW_ANY_MODEL resolves the repository head, where the pin says nothing"
        );
        assert_eq!(
            sidecar_expectation("test/model-without-a-pin-entry", false),
            SidecarExpectation::Unknown,
            "no pin entry: the network has to answer"
        );

        let pinned_with_sidecar = ModelPin {
            model: "test/pinned-large-model",
            repo: "test/pinned-large-model",
            revision: "rev",
            tokenizer_sha256: "",
            onnx_sha256: Some(""),
            onnx_data_sha256: Some(
                "0000000000000000000000000000000000000000000000000000000000000000",
            ),
            cuda_onnx: None,
            max_seq_length: MAX_SEQ_LENGTH,
            sizes: PinSizes {
                tokenizer: 1,
                onnx: Some(1),
                onnx_data: Some(1),
                cuda_onnx: None,
            },
        };
        assert_eq!(
            SidecarExpectation::from_pin(Some(&pinned_with_sidecar)),
            SidecarExpectation::Required
        );
        assert_eq!(
            SidecarExpectation::from_pin(None),
            SidecarExpectation::Unknown
        );
    }

    #[test]
    fn artifact_paths_refuse_an_on_disk_sidecar_the_pin_declares_absent() {
        let root = tempfile::tempdir().unwrap();
        let fetches = Cell::new(0u32);
        let resolve = |model: &str| {
            resolve_hf_artifact_paths(
                Some(root.path()),
                model,
                Some("rev"),
                ONNX_ARTIFACT,
                SidecarExpectation::Absent,
                |artifact| {
                    fetches.set(fetches.get() + 1);
                    Ok(fake_fetch(&root.path().join(model), artifact))
                },
                no_pinned_probe,
            )
        };

        let first = resolve("test/stray-sidecar-later").unwrap();
        assert_eq!(fetches.get(), 2);
        assert_eq!(first.2, None);

        // A sidecar appears next to the graph after memoization (an external
        // `huggingface-cli download`): the memo hit refuses it, with the path
        // ONNX Runtime would have loaded it from.
        let stray = first.1.parent().unwrap().join("model.onnx_data");
        fs::write(&stray, b"unverified weights").unwrap();
        let err = resolve("test/stray-sidecar-later")
            .expect_err("a sidecar on disk under a pin that declares none must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains(&stray.display().to_string()),
            "error should name the refused path: {msg}"
        );
        assert!(
            msg.contains("declares no external-weights sidecar"),
            "error should say why the file is refused: {msg}"
        );
        assert_eq!(fetches.get(), 2, "the refusal costs no fetch");

        // Already on disk before the first resolution: refused before
        // anything is memoized.
        let early = root.path().join("test/stray-sidecar-first/onnx");
        fs::create_dir_all(&early).unwrap();
        fs::write(early.join("model.onnx_data"), b"unverified weights").unwrap();
        let err = resolve("test/stray-sidecar-first")
            .expect_err("a pre-existing sidecar is refused on the first resolution too");
        assert!(
            err.to_string()
                .contains(&early.join("model.onnx_data").display().to_string()),
            "{err}"
        );
        let key = (
            Some(root.path().to_path_buf()),
            "test/stray-sidecar-first".to_string(),
            Some("rev".to_string()),
            ONNX_ARTIFACT,
        );
        assert!(
            !artifact_paths_memo()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains_key(&key),
            "a refused resolution memoizes nothing"
        );
    }

    #[test]
    fn artifact_paths_fetch_a_pinned_sidecar_without_the_file_list() {
        let root = tempfile::tempdir().unwrap();
        let fetches = Cell::new(0u32);
        let sidecar_err = Cell::new(Some("request error: status 503"));
        let resolve = || {
            resolve_hf_artifact_paths(
                Some(root.path()),
                "test/pinned-large-model",
                Some("rev"),
                ONNX_ARTIFACT,
                SidecarExpectation::Required,
                |artifact| {
                    fetches.set(fetches.get() + 1);
                    if artifact == ONNX_DATA_ARTIFACT
                        && let Some(message) = sidecar_err.get()
                    {
                        return Err(anyhow::anyhow!(message));
                    }
                    Ok(fake_fetch(root.path(), artifact))
                },
                no_pinned_probe,
            )
            .unwrap()
        };

        // The pin requires the sidecar and its fetch failed: unresolved, not
        // an error here. `verify_pinned_model_artifacts` reports the missing
        // pinned sidecar with its own message.
        let first = resolve();
        assert_eq!(
            fetches.get(),
            3,
            "tokenizer, graph, and the sidecar attempted"
        );
        assert_eq!(
            first.2, None,
            "an unresolved pinned sidecar is reported as absent for this call"
        );

        assert_eq!(resolve(), first);
        assert_eq!(
            fetches.get(),
            4,
            "only the sidecar is re-attempted; tokenizer and graph come from the memo"
        );

        sidecar_err.set(None);
        let resolved = resolve();
        assert_eq!(fetches.get(), 5);
        assert_eq!(
            resolved.2,
            Some(root.path().join(ONNX_DATA_ARTIFACT)),
            "the pinned sidecar is picked up once its fetch succeeds"
        );
        assert_eq!((&resolved.0, &resolved.1), (&first.0, &first.1));

        assert_eq!(resolve(), resolved);
        assert_eq!(
            fetches.get(),
            5,
            "a fetched sidecar is served from the memo"
        );
    }

    #[test]
    fn artifact_stat_key_tracks_size_and_mtime_without_reading_content() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = dir.path().join("tokenizer.json");
        let onnx = dir.path().join("model.onnx");
        std::fs::write(&tokenizer, b"{}").unwrap();
        std::fs::write(&onnx, b"aaaa").unwrap();
        let fixed = std::time::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let touch = |path: &Path, at: std::time::SystemTime| {
            std::fs::File::open(path).unwrap().set_modified(at).unwrap();
        };
        touch(&tokenizer, fixed);
        touch(&onnx, fixed);
        let artifacts = ModelArtifacts {
            tokenizer: tokenizer.clone(),
            onnx: onnx.clone(),
            onnx_data: None,
            ort_runtime: None,
        };
        let base = artifacts.stat_key().unwrap();

        // Same size, same mtime, different bytes: the stat key cannot see it
        // (the content digest can); that is the trade the per-call key makes.
        std::fs::write(&onnx, b"bbbb").unwrap();
        touch(&onnx, fixed);
        assert_eq!(artifacts.stat_key().unwrap(), base);

        std::fs::write(&onnx, b"bbbbb").unwrap();
        touch(&onnx, fixed);
        assert_ne!(
            artifacts.stat_key().unwrap(),
            base,
            "a size change is visible"
        );

        std::fs::write(&onnx, b"aaaa").unwrap();
        touch(&onnx, fixed + Duration::from_secs(1));
        assert_ne!(
            artifacts.stat_key().unwrap(),
            base,
            "an mtime change is visible"
        );

        let missing = ModelArtifacts {
            tokenizer,
            onnx: dir.path().join("absent.onnx"),
            onnx_data: None,
            ort_runtime: None,
        };
        assert_eq!(missing.stat_key(), None);
    }

    #[test]
    fn artifact_stat_key_is_keyed_by_canonical_path() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real");
        std::fs::create_dir_all(real.join("sub")).unwrap();
        std::fs::write(real.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(real.join("model.onnx"), b"aaaa").unwrap();
        let absolute = ModelArtifacts {
            tokenizer: real.join("tokenizer.json"),
            onnx: real.join("model.onnx"),
            onnx_data: None,
            ort_runtime: None,
        };
        // The same files spelled through `.` and `..` segments and through
        // a symlinked directory, as a relative HF_HOME resolves them.
        let dotted = ModelArtifacts {
            tokenizer: real.join(".").join("tokenizer.json"),
            onnx: real.join("sub").join("..").join("model.onnx"),
            onnx_data: None,
            ort_runtime: None,
        };
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let linked = ModelArtifacts {
            tokenizer: link.join("tokenizer.json"),
            onnx: link.join("model.onnx"),
            onnx_data: None,
            ort_runtime: None,
        };
        let base = absolute.stat_key().unwrap();
        assert_eq!(dotted.stat_key().unwrap(), base, "dotted spelling");
        assert_eq!(linked.stat_key().unwrap(), base, "symlinked spelling");
        assert!(
            !base.contains("/./") && !base.contains("/../") && !base.contains("/link/"),
            "the key records the canonical path: {base}"
        );

        // The directory moves: same names, same sizes, same mtimes, another
        // location: another key, and the old spelling keys nothing.
        let moved = dir.path().join("moved");
        std::fs::rename(&real, &moved).unwrap();
        let relocated = ModelArtifacts {
            tokenizer: moved.join("tokenizer.json"),
            onnx: moved.join("model.onnx"),
            onnx_data: None,
            ort_runtime: None,
        };
        assert_ne!(
            relocated.stat_key().unwrap(),
            base,
            "a moved dir keys differently"
        );
        assert_eq!(absolute.stat_key(), None);
    }

    #[test]
    fn hf_download_timeout_env_parser_rejects_unbounded_values() {
        assert_eq!(
            hf_download_timeout_from_env_value(None).unwrap(),
            HF_DOWNLOAD_TIMEOUT
        );
        assert_eq!(
            hf_download_timeout_from_env_value(Some("7")).unwrap(),
            Duration::from_secs(7)
        );
        assert!(hf_download_timeout_from_env_value(Some("0")).is_err());
        assert!(hf_download_timeout_from_env_value(Some("abc")).is_err());
        assert!(
            hf_download_timeout_from_env_value(Some(&u64::MAX.to_string())).is_err(),
            "unrepresentable u64::MAX seconds must be rejected"
        );
        assert!(
            hf_download_timeout_from_env_value(Some(
                &(MAX_HF_DOWNLOAD_TIMEOUT_SECS + 1).to_string()
            ))
            .is_err()
        );
        assert_eq!(
            hf_download_timeout_from_env_value(Some(&MAX_HF_DOWNLOAD_TIMEOUT_SECS.to_string()))
                .unwrap(),
            Duration::from_secs(MAX_HF_DOWNLOAD_TIMEOUT_SECS)
        );

        // Even if a huge Duration reaches compute_hf_deadline, it never panics.
        let now = Instant::now();
        assert!(compute_hf_deadline(now, Duration::from_secs(u64::MAX), None).is_err());
        let work_dl = now + Duration::from_secs(5);
        assert_eq!(
            compute_hf_deadline(now, Duration::from_secs(u64::MAX), Some(work_dl)).unwrap(),
            (work_dl, true)
        );
    }

    #[test]
    fn a_forced_cpu_fallback_fingerprints_as_the_cpu_setup() {
        let cuda = EmbeddingConfig {
            device: "cuda".to_string(),
            ..EmbeddingConfig::default()
        };
        let configured = crate::fingerprint::configured_execution_provider(&cuda.device);
        assert_eq!(configured, "cuda");
        let as_configured =
            crate::fingerprint::SemanticFingerprint::with_artifact_digest(&cuda, 384, "d");

        let (provider, fell_back) =
            effective_execution_provider(configured, Ok(()), false).unwrap();
        assert_eq!((provider, fell_back), ("cuda", false));
        assert_eq!(
            as_configured.with_execution_provider(provider),
            as_configured
        );

        let err =
            effective_execution_provider(configured, Err(anyhow::anyhow!("no libcuda")), false)
                .unwrap_err();
        assert!(err.to_string().contains("no libcuda"));

        let (provider, fell_back) =
            effective_execution_provider(configured, Err(anyhow::anyhow!("no libcuda")), true)
                .unwrap();
        assert_eq!((provider, fell_back), ("cpu", true));
        let effective = as_configured.with_execution_provider(provider);
        assert_ne!(effective, as_configured);
        assert!(effective.as_str().contains("device=cpu"), "{effective}");
    }

    #[test]
    fn token_type_ids_detected_from_input_names() {
        assert!(wants_token_type_ids(
            ["input_ids", "token_type_ids", "attention_mask"].into_iter()
        ));
        assert!(!wants_token_type_ids(
            ["input_ids", "attention_mask"].into_iter()
        ));
        assert!(!wants_token_type_ids(std::iter::empty()));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_preload_covers_the_cu12_provider_dependencies() {
        // NEEDED entries of onnxruntime-gpu 1.24's libonnxruntime_providers_cuda.so.
        for soname in [
            "libcublasLt.so.12",
            "libcublas.so.12",
            "libcurand.so.10",
            "libcufft.so.11",
            "libcudart.so.12",
        ] {
            assert!(CUDA_DYLIBS.contains(&soname), "{soname} is not preloaded");
        }
        assert!(ort::ep::cuda::CUDNN_DYLIBS.contains(&"libcudnn.so.9"));
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[test]
    fn cuda_maps_without_cudnn_or_cublas_are_rejected() {
        let maps = b"\
10000000-10010000 r-xp 00000000 00:00 0 /usr/lib/libcuda.so.1
10010000-10020000 r-xp 00000000 00:00 0 /usr/lib/libcudart.so.12
";

        let err = verify_cuda_libs_mapped(maps)
            .expect_err("CUDA runtime without cuDNN/cuBLAS should be treated as CPU fallback");
        let msg = err.to_string();
        assert!(
            msg.contains("libcudnn") && msg.contains("libcublas"),
            "error should name the missing math libraries: {msg}"
        );

        // Unrelated non-UTF-8 mapped pathnames must not break valid Linux CUDA verification.
        let mut ok_maps = Vec::new();
        ok_maps
            .extend_from_slice(b"10000000-10001000 r--p 00000000 00:00 0 /tmp/bad-\xff-path.so\n");
        ok_maps
            .extend_from_slice(b"10010000-10020000 r-xp 00000000 00:00 0 /usr/lib/libcuda.so.1\n");
        ok_maps.extend_from_slice(
            b"10020000-10030000 r-xp 00000000 00:00 0 /usr/lib/libcudart.so.12\n",
        );
        ok_maps.extend_from_slice(
            b"10030000-10040000 r-xp 00000000 00:00 0 /usr/lib/libcublas.so.12\n",
        );
        verify_cuda_libs_mapped(&ok_maps).expect("non-UTF-8 unrelated VMA must not block CUDA");
    }

    #[test]
    fn hf_cache_prefers_hf_home_over_home() {
        let hf_home = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();

        let cache = hf_cache_from_env_values(
            Some(hf_home.path().as_os_str()),
            Some(home.path().as_os_str()),
        )
        .expect("a set HF_HOME must resolve");
        assert_eq!(
            cache.path(),
            &hf_home.path().join("hub"),
            "HF_HOME wins over HOME, exactly as hf-hub reads it"
        );
        // The download client builds from that same root without touching
        // the network: construction is the seam under test, not the hub.
        hf_api_from_cache_opt(Some(cache))
            .expect("client construction from the resolved cache must succeed");
    }

    #[test]
    fn hf_cache_falls_back_to_home_when_hf_home_unset() {
        let home = tempfile::tempdir().unwrap();

        let cache = hf_cache_from_env_values(None, Some(home.path().as_os_str()))
            .expect("a set HOME must resolve");
        assert_eq!(
            cache.path(),
            &home.path().join(".cache").join("huggingface").join("hub")
        );
    }

    #[test]
    fn hf_cache_is_unresolvable_without_hf_home_or_home() {
        assert!(
            hf_cache_from_env_values(None, None).is_none(),
            "with neither variable set there is no cache root (and no HOME-less panic)"
        );
        let err = hf_api_from_cache_opt(None)
            .expect_err("an unresolvable cache root must be an error, not a panic");
        let msg = err.to_string();
        assert!(
            msg.contains("HF_HOME") && msg.contains("HOME"),
            "the error must name both variables so the fix is actionable: {msg}"
        );

        assert!(
            hf_cache_from_env_values(None, Some(std::ffi::OsStr::new(""))).is_none(),
            "an empty HOME resolves nothing either"
        );
    }

    #[test]
    fn evicting_a_cached_artifact_purges_its_digest() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, b"aaaaaaaaaaaaaaaaaaaa").unwrap();
        let before = crate::fingerprint::artifact_read_count(&path);
        let first = crate::fingerprint::cached_file_digest(&path).unwrap();
        assert_eq!(crate::fingerprint::artifact_read_count(&path), before + 1);
        // Same length, same mtime after the refetch: without a purge the
        // (size, mtime) key would serve the evicted bytes' hash and trip a
        // false supply-chain alarm in `verify_model_artifact_sha256`.
        let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        evict_cached_artifact(&path).unwrap();
        assert!(!path.exists(), "eviction still removes the file");
        std::fs::write(&path, b"bbbbbbbbbbbbbbbbbbbb").unwrap();
        std::fs::File::open(&path)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
        let second = crate::fingerprint::cached_file_digest(&path).unwrap();
        assert_ne!(
            second, first,
            "the post-evict digest must reflect the refetched bytes, not the evicted ones"
        );
        assert_eq!(
            crate::fingerprint::artifact_read_count(&path),
            before + 2,
            "the refetch must be re-read from disk, not served from memory"
        );
    }

    #[test]
    fn coreml_provider_is_attested_from_configuration() {
        assert_eq!(
            crate::fingerprint::configured_execution_provider("coreml"),
            "coreml"
        );
        assert_eq!(
            crate::fingerprint::configured_execution_provider("CoreML"),
            "coreml"
        );
        assert_eq!(
            crate::fingerprint::configured_execution_provider("cpu"),
            "cpu"
        );
    }

    use super::test_support::{
        TEST_WORD_TOKENIZER_JSON, test_word_tokenizer, tiny_embedder, tiny_onnx_bytes,
    };

    fn build_test_embedder(
        dir: &Path,
        execution_provider: &'static str,
        arena_shrink_spec: &'static str,
        with_token_type_ids: bool,
        batch_size: usize,
    ) -> Embedder {
        let tokenizer_path = dir.join("tokenizer.json");
        let onnx_path = dir.join(format!("model_tti_{with_token_type_ids}.onnx"));
        fs::write(&tokenizer_path, TEST_WORD_TOKENIZER_JSON).unwrap();
        fs::write(&onnx_path, tiny_onnx_bytes(4, with_token_type_ids, None)).unwrap();
        let emb = tiny_embedder(
            ModelArtifacts {
                tokenizer: tokenizer_path,
                onnx: onnx_path,
                onnx_data: None,
                ort_runtime: None,
            },
            execution_provider,
            arena_shrink_spec,
            batch_size,
        );
        assert_eq!(emb.has_token_type_ids, with_token_type_ids);
        emb
    }

    #[test]
    fn load_onnx_session_wiring_reloads_portable_graph_for_pinned_cuda_models() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer_path = dir.path().join("tokenizer.json");
        let portable_onnx = dir.path().join("portable_model.onnx");
        let minilm_fp16_onnx = dir.path().join("minilm_cuda_fp16.onnx");
        let jina_cuda_only_onnx = dir.path().join("jina_cuda_fp16.onnx");
        fs::write(&tokenizer_path, TEST_WORD_TOKENIZER_JSON).unwrap();
        fs::write(&portable_onnx, tiny_onnx_bytes(4, false, None)).unwrap();
        fs::write(&minilm_fp16_onnx, tiny_onnx_bytes(2, false, None)).unwrap();
        fs::write(
            &jina_cuda_only_onnx,
            tiny_onnx_bytes(2, false, Some("BiasSplitGelu")),
        )
        .unwrap();

        let cases = [
            ("sentence-transformers/all-MiniLM-L6-v2", &minilm_fp16_onnx),
            ("jinaai/jina-embeddings-v2-base-code", &jina_cuda_only_onnx),
        ];

        for (model, cuda_onnx) in cases {
            let mut requested_graphs = Vec::new();
            let mut resolve = |req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
                requested_graphs.push(req.graph);
                let onnx = if req.graph == ONNX_ARTIFACT {
                    portable_onnx.clone()
                } else {
                    cuda_onnx.clone()
                };
                Ok(ModelArtifacts {
                    tokenizer: tokenizer_path.clone(),
                    onnx,
                    onnx_data: None,
                    ort_runtime: None,
                })
            };
            let loaded = load_onnx_session_with_wiring(
                model,
                "gpu",
                SessionWiring {
                    same_as_requested_arena: true,
                    register_execution_providers: false,
                    enforce_platform_gates: false,
                    verify_pin_digests: false,
                },
                &mut resolve,
                Some((
                    || anyhow::bail!("CUDA runtime libraries are not loaded"),
                    true,
                )),
                &mut |_, _| Ok(()),
                &mut |_| {},
            )
            .unwrap();
            assert_eq!(
                loaded.execution_provider, "cpu",
                "{model}: fallback must report cpu provider"
            );
            assert_eq!(
                requested_graphs,
                vec!["onnx/model_cuda_fp16.onnx", ONNX_ARTIFACT],
                "{model}: wiring must reload portable onnx/model.onnx after CUDA graph fallback"
            );
            assert_eq!(
                loaded.artifacts.onnx, portable_onnx,
                "{model}: LoadedSession must retain portable artifacts"
            );
            assert_eq!(
                detect_dim(&loaded.session).unwrap(),
                4,
                "{model}: fallback session must run the portable graph (dim=4)"
            );
        }
    }

    #[test]
    fn embedder_shrink_arena_marks_dirty_at_boundary_and_clears_on_shrink() {
        assert!(!should_mark_arena_dirty("cuda", 1016));
        assert!(!should_mark_arena_dirty("cuda", 1023));
        assert!(should_mark_arena_dirty("cuda", 1024));
        assert!(should_mark_arena_dirty("cuda", 1025));
        assert!(!should_mark_arena_dirty("cpu", 1024));
        assert!(!should_mark_arena_dirty("coreml", 2048));

        let dir = tempfile::tempdir().unwrap();
        let tok = test_word_tokenizer();
        let below = tok.encode(vec!["a"; 1016].join(" "), false).unwrap();
        let exact = tok.encode(vec!["a"; 1024].join(" "), false).unwrap();
        assert_eq!(below.len(), 1016);
        assert_eq!(exact.len(), 1024);

        for with_token_type_ids in [false, true] {
            let mut emb = build_test_embedder(dir.path(), "cuda", "cpu:0", with_token_type_ids, 8);
            assert!(!emb.needs_arena_shrink());
            assert!(emb.last_inference_completed().is_none());

            let mut stats = EmbedStats::default();
            let out = emb.embed_encoded_batch(&[&below], &mut stats).unwrap();
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].len(), 4);
            assert!(
                !emb.needs_arena_shrink(),
                "1016 tokens is below the 1024-token boundary (tti={with_token_type_ids})"
            );
            assert!(emb.last_inference_completed().is_some());

            let out = emb.embed_encoded_batch(&[&exact], &mut stats).unwrap();
            assert_eq!(out.len(), 1);
            assert!(
                emb.needs_arena_shrink(),
                "a single-row 1024-token batch must mark the arena dirty (tti={with_token_type_ids})"
            );

            emb.shrink_arena().unwrap();
            assert!(
                !emb.needs_arena_shrink(),
                "successful shrink_arena must clear the dirty flag (tti={with_token_type_ids})"
            );
            assert!(!emb.arena_shrink_disabled());

            // A later large batch can mark dirty and shrink again.
            emb.embed_encoded_batch(&[&exact], &mut stats).unwrap();
            assert!(emb.needs_arena_shrink());
            emb.shrink_arena().unwrap();
            assert!(!emb.needs_arena_shrink());
        }

        // On CPU, even a 1024-token batch never marks the arena dirty and
        // shrink_arena returns Ok without touching ORT (gpu:0 would fail on CPU).
        let mut cpu_emb = build_test_embedder(dir.path(), "cpu", "gpu:0;cpu:0", false, 8);
        cpu_emb
            .embed_encoded_batch(&[&exact], &mut EmbedStats::default())
            .unwrap();
        assert!(!cpu_emb.needs_arena_shrink());
        cpu_emb.shrink_arena().unwrap();
    }

    #[test]
    fn embedder_shrink_arena_gives_up_after_repeated_failures_and_resets_on_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let tok = test_word_tokenizer();
        let exact = tok.encode(vec!["a"; 1024].join(" "), false).unwrap();

        // Real CPU ORT rejects "gpu:0;cpu:0" with INVALID_ARGUMENT.
        let mut emb = build_test_embedder(dir.path(), "cuda", "gpu:0;cpu:0", false, 8);
        emb.embed_encoded_batch(&[&exact], &mut EmbedStats::default())
            .unwrap();
        assert!(emb.needs_arena_shrink());

        for attempt in 1..MAX_ARENA_SHRINK_FAILURES {
            assert!(
                emb.shrink_arena().is_err(),
                "attempt {attempt} should surface the ORT shrink error"
            );
            assert!(
                emb.needs_arena_shrink(),
                "dirty flag stays set while retries remain"
            );
            assert!(!emb.arena_shrink_disabled());
        }
        assert!(
            emb.shrink_arena().is_err(),
            "final failure should still return Err so the caller logs one warning"
        );
        assert!(
            emb.arena_shrink_disabled(),
            "reaching MAX_ARENA_SHRINK_FAILURES must disable automatic shrinking"
        );
        assert!(
            !emb.needs_arena_shrink(),
            "disabled session must not request further shrinks"
        );
        // Subsequent shrink_arena calls are no-ops even after another large batch.
        emb.shrink_arena().unwrap();
        emb.embed_encoded_batch(&[&exact], &mut EmbedStats::default())
            .unwrap();
        assert!(!emb.needs_arena_shrink());
        emb.shrink_arena().unwrap();

        // A transient failure followed by a success resets the failure counter.
        let mut recovering = build_test_embedder(dir.path(), "cuda", "gpu:0;cpu:0", false, 8);
        recovering
            .embed_encoded_batch(&[&exact], &mut EmbedStats::default())
            .unwrap();
        assert!(recovering.shrink_arena().is_err());
        assert_eq!(recovering.arena_shrink_failures, 1);
        recovering.arena_shrink_spec = "cpu:0";
        recovering.shrink_arena().unwrap();
        assert_eq!(recovering.arena_shrink_failures, 0);
        assert!(!recovering.needs_arena_shrink());
        assert!(!recovering.arena_shrink_disabled());
    }

    #[test]
    fn embedder_planner_with_limit_caps_batches_below_session_default() {
        let dir = tempfile::tempdir().unwrap();
        let emb = build_test_embedder(dir.path(), "cpu", "cpu:0", false, 8);
        let texts = ["a", "b b", "c c c", "a b", "b c a b"];

        let default_plan = emb.planner().plan(&texts).unwrap();
        assert_eq!(default_plan.len(), 1, "default cap 8 fits all 5 texts");

        let capped_plan = emb
            .planner_with_limit(NonZeroUsize::new(2).unwrap())
            .plan(&texts)
            .unwrap();
        assert_eq!(capped_plan.len(), 3, "cap 2 splits 5 texts into [2, 2, 1]");
        let mut batch_sizes = Vec::new();
        let out = capped_plan
            .run_encoded(&mut EmbedStats::default(), |batch, _| {
                batch_sizes.push(batch.len());
                Ok(batch.iter().map(|e| vec![e.len() as f32]).collect())
            })
            .unwrap();
        assert_eq!(batch_sizes, vec![2, 2, 1]);
        assert_eq!(
            out,
            vec![vec![1.0], vec![2.0], vec![3.0], vec![2.0], vec![4.0]]
        );
    }

    #[test]
    fn cuda_fallback_loads_portable_graph_on_commit_failure_and_minilm_cpu_commit() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let dir = tempfile::tempdir().unwrap();
        let tokenizer = dir.path().join("tokenizer.json");
        let cuda_only_onnx = dir.path().join("jina_cuda_fp16.onnx");
        let minilm_fp16_onnx = dir.path().join("minilm_cuda_fp16.onnx");
        let portable_onnx = dir.path().join("portable_model.onnx");
        fs::write(&tokenizer, b"{}").unwrap();
        fs::write(
            &cuda_only_onnx,
            tiny_onnx_bytes(2, false, Some("BiasSplitGelu")),
        )
        .unwrap();
        fs::write(&minilm_fp16_onnx, tiny_onnx_bytes(2, false, None)).unwrap();
        fs::write(&portable_onnx, tiny_onnx_bytes(4, false, None)).unwrap();

        let make_artifacts = |onnx: &Path| ModelArtifacts {
            tokenizer: tokenizer.clone(),
            onnx: onnx.to_path_buf(),
            onnx_data: None,
            ort_runtime: None,
        };
        let env = ort_environment().unwrap();

        // 1. Jina-style CUDA-only op fails commit_from_file on CPU: fallback loads portable graph.
        let jina_commit = Session::builder(&env)
            .unwrap()
            .commit_from_file(&cuda_only_onnx)
            .map_err(anyhow::Error::from);
        assert!(
            jina_commit.is_err(),
            "CUDA-only BiasSplitGelu graph must fail CPU commit_from_file"
        );
        let portable_loads = Cell::new(0u32);
        let (session, provider, loaded) = resolve_cuda_session(
            CudaSessionContext {
                model: "jinaai/jina-embeddings-v2-base-code",
                device: "gpu",
                configured: "cuda",
                has_cuda_graph: true,
                allow_cpu_fallback: true,
            },
            jina_commit,
            make_artifacts(&cuda_only_onnx),
            || anyhow::bail!("CUDA runtime libraries are not loaded"),
            || {
                portable_loads.set(portable_loads.get() + 1);
                let s = Session::builder(&env)?.commit_from_file(&portable_onnx)?;
                Ok((s, make_artifacts(&portable_onnx)))
            },
        )
        .unwrap();
        assert_eq!(provider, "cpu");
        assert_eq!(portable_loads.get(), 1);
        assert_eq!(loaded.onnx, portable_onnx);
        assert_eq!(
            detect_dim(&session).unwrap(),
            4,
            "fallback session must run the portable graph (dim=4)"
        );

        // 2. MiniLM-style fp16 graph commits on CPU: fallback must drop it and load portable graph.
        struct DropWatchedSession {
            session: Session,
            dropped: Arc<AtomicBool>,
        }
        impl Drop for DropWatchedSession {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }
        let fp16_dropped = Arc::new(AtomicBool::new(false));
        let minilm_commit = Session::builder(&env)
            .unwrap()
            .commit_from_file(&minilm_fp16_onnx)
            .map(|session| DropWatchedSession {
                session,
                dropped: Arc::clone(&fp16_dropped),
            })
            .map_err(anyhow::Error::from);
        assert!(
            minilm_commit.is_ok(),
            "MiniLM fp16 fixture commits on CPU just like upstream MiniLM"
        );
        let portable_loads = Cell::new(0u32);
        let dropped_before_reload = Cell::new(false);
        let (session, provider, loaded) = resolve_cuda_session(
            CudaSessionContext {
                model: "sentence-transformers/all-MiniLM-L6-v2",
                device: "gpu",
                configured: "cuda",
                has_cuda_graph: true,
                allow_cpu_fallback: true,
            },
            minilm_commit,
            make_artifacts(&minilm_fp16_onnx),
            || anyhow::bail!("CUDA runtime libraries are not loaded"),
            || {
                dropped_before_reload.set(fp16_dropped.load(Ordering::SeqCst));
                portable_loads.set(portable_loads.get() + 1);
                let s = Session::builder(&env)?.commit_from_file(&portable_onnx)?;
                Ok((
                    DropWatchedSession {
                        session: s,
                        dropped: Arc::new(AtomicBool::new(false)),
                    },
                    make_artifacts(&portable_onnx),
                ))
            },
        )
        .unwrap();
        assert_eq!(provider, "cpu");
        assert_eq!(portable_loads.get(), 1);
        assert!(
            dropped_before_reload.get(),
            "CPU-committed fp16 session must be dropped before loading the portable graph"
        );
        assert_eq!(loaded.onnx, portable_onnx);
        assert_eq!(
            detect_dim(&session.session).unwrap(),
            4,
            "MiniLM CPU fallback must run the portable graph (dim=4), not the fp16 graph (dim=2)"
        );

        // 3. Disallowed fallback surfaces the actionable CUDA error in both commit Ok and Err.
        for commit in [
            Err(anyhow::anyhow!("BiasSplitGelu unsupported on CPU")),
            Ok(()),
        ] {
            let err = resolve_cuda_session(
                CudaSessionContext {
                    model: "jinaai/jina-embeddings-v2-base-code",
                    device: "gpu",
                    configured: "cuda",
                    has_cuda_graph: true,
                    allow_cpu_fallback: false,
                },
                commit,
                "cuda-graph",
                || anyhow::bail!("CUDA runtime libraries are not loaded"),
                || panic!("portable loader must not run when fallback is disabled"),
            )
            .unwrap_err();
            assert!(
                err.to_string()
                    .contains("CUDA runtime libraries are not loaded"),
                "expected actionable CUDA check error, got: {err:#}"
            );
        }

        // 4. When CUDA libs are mapped, genuine commit errors propagate even with fallback allowed.
        let err = resolve_cuda_session(
            CudaSessionContext {
                model: "jinaai/jina-embeddings-v2-base-code",
                device: "gpu",
                configured: "cuda",
                has_cuda_graph: true,
                allow_cpu_fallback: true,
            },
            Err::<(), _>(anyhow::anyhow!("corrupted protobuf")),
            "cuda-graph",
            || Ok(()),
            || panic!("portable loader must not run when CUDA libraries are present"),
        )
        .unwrap_err();
        assert!(err.to_string().contains("corrupted protobuf"));

        // 5. Without a separate CUDA graph, fallback keeps the committed portable session.
        let (sess, provider, art) = resolve_cuda_session(
            CudaSessionContext {
                model: "custom/unpinned",
                device: "gpu",
                configured: "cuda",
                has_cuda_graph: false,
                allow_cpu_fallback: true,
            },
            Ok("already-portable"),
            "onnx/model.onnx",
            || anyhow::bail!("no cuda"),
            || panic!("single-graph model must not reload"),
        )
        .unwrap();
        assert_eq!(
            (sess, provider, art),
            ("already-portable", "cpu", "onnx/model.onnx")
        );
    }

    #[test]
    fn cpu_fallback_embedder_fingerprint_digests_portable_graph_not_cuda_graph() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer = dir.path().join("tokenizer.json");
        let cuda_onnx = dir.path().join("model_cuda_fp16.onnx");
        let portable_onnx = dir.path().join("model.onnx");
        fs::write(&tokenizer, b"{}").unwrap();
        fs::write(&cuda_onnx, tiny_onnx_bytes(2, false, None)).unwrap();
        fs::write(&portable_onnx, tiny_onnx_bytes(4, false, None)).unwrap();

        let cuda_artifacts = ModelArtifacts {
            tokenizer: tokenizer.clone(),
            onnx: cuda_onnx,
            onnx_data: None,
            ort_runtime: None,
        };
        let portable_artifacts = ModelArtifacts {
            tokenizer,
            onnx: portable_onnx.clone(),
            onnx_data: None,
            ort_runtime: None,
        };
        let session = Session::builder(&ort_environment().unwrap())
            .unwrap()
            .commit_from_file(&portable_onnx)
            .unwrap();
        let loaded_artifact_digest =
            crate::fingerprint::model_artifact_digest(&portable_artifacts).unwrap();
        let reuse_baseline = SessionReuseBaseline::from_artifacts(portable_artifacts.clone());
        let embedder = Embedder {
            session,
            tokenizer: Arc::new(test_word_tokenizer()),
            pad_token_id: 0,
            dim: 4,
            pooling: PoolingStrategy::Mean,
            pre_pooled: true,
            has_token_type_ids: false,
            batch_size: NonZeroUsize::new(8).unwrap(),
            execution_provider: "cpu",
            artifacts: portable_artifacts.clone(),
            loaded_artifact_digest,
            reuse_baseline,
            arena_shrink_spec: "gpu:0;cpu:0",
            arena_dirty: false,
            arena_shrink_failures: 0,
            last_inference_completed: None,
        };

        let gpu_config = EmbeddingConfig {
            model: "jinaai/jina-embeddings-v2-base-code".into(),
            device: "gpu".into(),
            ..EmbeddingConfig::default()
        };
        let cpu_config = EmbeddingConfig {
            device: "cpu".into(),
            ..gpu_config.clone()
        };

        let fallback_fp = embedder.fingerprint(&gpu_config).unwrap();
        let native_cpu_fp = crate::fingerprint::SemanticFingerprint::for_artifacts(
            &cpu_config,
            4,
            &portable_artifacts,
        )
        .unwrap();
        let stale_cuda_graph_rebound =
            crate::fingerprint::SemanticFingerprint::for_artifacts(&gpu_config, 4, &cuda_artifacts)
                .unwrap()
                .with_execution_provider("cpu");

        assert_eq!(
            fallback_fp, native_cpu_fp,
            "CPU fallback session fingerprint must match native CPU over onnx/model.onnx"
        );
        assert_eq!(
            fallback_fp.artifact_digest(),
            native_cpu_fp.artifact_digest()
        );
        assert_eq!(fallback_fp.execution_provider(), "cpu");
        assert!(
            !fallback_fp.as_str().contains("cudagemm"),
            "CPU fallback must not emit CUDA GEMM options: {fallback_fp}"
        );
        assert_ne!(
            fallback_fp, stale_cuda_graph_rebound,
            "fallback fingerprint must not digest the CUDA fp16 graph"
        );
        assert_ne!(
            fallback_fp.artifact_digest(),
            stale_cuda_graph_rebound.artifact_digest()
        );
    }

    #[test]
    fn hf_stalled_download_times_out_and_drops_worker_lease() {
        use codesage_protocol::work::WorkControl;
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct LeaseDropFlag(Arc<AtomicBool>);
        impl Drop for LeaseDropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let hf_home = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let (release_server_tx, release_server_rx) = mpsc::channel::<()>();
        let server = thread::spawn(move || {
            // Accept connections and keep them open without sending a single byte
            // until the test explicitly signals after confirming lease drop.
            let mut held_streams = Vec::new();
            listener.set_nonblocking(true).unwrap();
            loop {
                match listener.accept() {
                    Ok((stream, _)) => held_streams.push(stream),
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        if release_server_rx.try_recv().is_ok() {
                            break;
                        }
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        let client = crate::hf_client::HfClient::with_parts(
            Cache::new(hf_home.path().join("hub")),
            format!("http://{addr}"),
            None,
        )
        .unwrap();

        let dropped = Arc::new(AtomicBool::new(false));
        let control = WorkControl::new(None);
        let lease: Arc<dyn Send + Sync> = Arc::new(LeaseDropFlag(Arc::clone(&dropped)));
        let weak_lease = Arc::downgrade(&lease);
        control.set_work_lease(weak_lease.clone());

        let started = Instant::now();
        let result = {
            let _scope = control.enter();
            hf_get_model_file_with(
                client,
                Duration::from_secs(1),
                "test/stalled-model",
                Some("rev-stall"),
                "tokenizer.json",
            )
        };
        let elapsed = started.elapsed();

        let err = result.expect_err("stalled HF server must time out");
        assert!(
            err.to_string().contains("timed out after 1s"),
            "expected 1s timeout message, got: {err:#}"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "timeout took unexpectedly long: {elapsed:?}"
        );

        // Drop the caller's lease while the server socket is STILL stalled open:
        // the worker thread must exit on its own via the transport deadline and
        // release the sole WorkClass::Native lease.
        drop(lease);
        let wait_deadline = Instant::now() + Duration::from_secs(3);
        while (!dropped.load(Ordering::Acquire) || weak_lease.upgrade().is_some())
            && Instant::now() < wait_deadline
        {
            thread::sleep(Duration::from_millis(10));
        }

        let lease_dropped = dropped.load(Ordering::Acquire) && weak_lease.upgrade().is_none();
        let _ = release_server_tx.send(());
        let _ = server.join();

        assert!(
            lease_dropped,
            "stalled HF worker failed to exit and release its worker_lease() after timeout"
        );
    }

    #[test]
    fn hf_cancelled_pending_connect_exits_worker_and_drops_lease() {
        use codesage_protocol::work::{StopReason, WorkControl, WorkStopped};
        use std::net::{TcpListener, TcpStream};
        use std::sync::atomic::{AtomicBool, Ordering};

        struct LeaseDropFlag(Arc<AtomicBool>);
        impl Drop for LeaseDropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let hf_home = tempfile::tempdir().unwrap();
        // Saturate a loopback listener's accept queue so subsequent TCP connects
        // remain genuinely pending in the kernel handshake until cancelled.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut backlog_fill = Vec::new();
        let mut saturated = false;
        for _ in 0..512 {
            match TcpStream::connect_timeout(&addr, Duration::from_millis(50)) {
                Ok(stream) => backlog_fill.push(stream),
                Err(err)
                    if matches!(
                        err.kind(),
                        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                    ) =>
                {
                    saturated = true;
                    break;
                }
                Err(err) => panic!("unexpected error saturating loopback backlog: {err}"),
            }
        }
        assert!(
            saturated,
            "failed to saturate loopback listen backlog after {} connections",
            backlog_fill.len()
        );

        let client = crate::hf_client::HfClient::with_parts(
            Cache::new(hf_home.path().join("hub")),
            format!("http://{addr}"),
            None,
        )
        .unwrap();

        let dropped = Arc::new(AtomicBool::new(false));
        let control = WorkControl::new(None);
        let lease: Arc<dyn Send + Sync> = Arc::new(LeaseDropFlag(Arc::clone(&dropped)));
        let weak_lease = Arc::downgrade(&lease);
        control.set_work_lease(weak_lease.clone());

        let canceller = control.clone();
        let cancel_thread = thread::spawn(move || {
            // Long enough for curl to start and sit in the connect.
            thread::sleep(Duration::from_millis(300));
            canceller.cancel(StopReason::ClientCancelled);
        });

        let started = Instant::now();
        let result = {
            let _scope = control.enter();
            hf_get_model_file_with(
                client,
                Duration::from_secs(30),
                "test/connect-cancel",
                Some("rev-connect"),
                "tokenizer.json",
            )
        };
        let elapsed = started.elapsed();
        cancel_thread.join().unwrap();

        let err = result.expect_err("cancelled pending connect must return WorkStopped");
        assert_eq!(
            err.downcast_ref::<WorkStopped>().map(|s| s.reason),
            Some(StopReason::ClientCancelled),
            "expected ClientCancelled, got: {err:#}"
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "pending-connect cancellation took too long: {elapsed:?}"
        );

        // Confirm the worker exits and releases the Native lease BEFORE dropping
        // the listener or backlog-filling sockets.
        drop(lease);
        let wait_deadline = Instant::now() + Duration::from_secs(3);
        while (!dropped.load(Ordering::Acquire) || weak_lease.upgrade().is_some())
            && Instant::now() < wait_deadline
        {
            thread::sleep(Duration::from_millis(10));
        }

        let lease_dropped = dropped.load(Ordering::Acquire) && weak_lease.upgrade().is_none();
        drop(backlog_fill);
        drop(listener);

        assert!(
            lease_dropped,
            "worker cancelled during pending TCP connect must exit promptly and drop worker_lease()"
        );
    }

    #[test]
    fn hf_cancelled_body_stream_exits_worker_drops_lease_and_cleans_lock() {
        use codesage_protocol::work::{StopReason, WorkControl, WorkStopped};
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct LeaseDropFlag(Arc<AtomicBool>);
        impl Drop for LeaseDropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        const CANCEL_ETAG: &str =
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let hf_home = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let (body_stalled_tx, body_stalled_rx) = mpsc::sync_channel::<()>(1);
        let (release_server_tx, release_server_rx) = mpsc::channel::<()>();

        let server = thread::spawn(move || {
            for request in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    line.clear();
                }
                if request == 0 {
                    let body = format!(
                        r#"{{"sha":"0123456789abcdef0123456789abcdef01234567","siblings":[{{"rfilename":"tokenizer.json","lfs":{{"sha256":"{CANCEL_ETAG}","size":1024}}}}]}}"#
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    let resp = "HTTP/1.1 200 OK\r\n\
                                Content-Length: 1024\r\n\
                                Connection: close\r\n\r\n\
                                partial-16-bytes";
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                    let _ = body_stalled_tx.send(());
                    let _ = release_server_rx.recv_timeout(Duration::from_secs(10));
                }
            }
        });

        let client = crate::hf_client::HfClient::with_parts(
            Cache::new(hf_home.path().join("hub")),
            format!("http://{addr}"),
            None,
        )
        .unwrap();

        let dropped = Arc::new(AtomicBool::new(false));
        let control = WorkControl::new(None);
        let lease: Arc<dyn Send + Sync> = Arc::new(LeaseDropFlag(Arc::clone(&dropped)));
        let weak_lease = Arc::downgrade(&lease);
        control.set_work_lease(weak_lease.clone());

        let canceller = control.clone();
        let part = hf_home.path().join(format!(
            "hub/models--test--cancel-model/blobs/{CANCEL_ETAG}.part"
        ));
        let cancel_thread = thread::spawn(move || {
            body_stalled_rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap();
            let until = Instant::now() + Duration::from_secs(5);
            while fs::metadata(&part).map_or(0, |m| m.len()) < 16 && Instant::now() < until {
                thread::sleep(Duration::from_millis(10));
            }
            canceller.cancel(StopReason::ClientCancelled);
        });

        let result = {
            let _scope = control.enter();
            hf_get_model_file_with(
                client,
                Duration::from_secs(30),
                "test/cancel-model",
                Some("rev-cancel"),
                "tokenizer.json",
            )
        };
        cancel_thread.join().unwrap();

        let err = result.expect_err("cancelled download must return WorkStopped");
        assert_eq!(
            err.downcast_ref::<WorkStopped>().map(|s| s.reason),
            Some(StopReason::ClientCancelled),
            "expected ClientCancelled, got: {err:#}"
        );

        drop(lease);
        let wait_deadline = Instant::now() + Duration::from_secs(3);
        while (!dropped.load(Ordering::Acquire) || weak_lease.upgrade().is_some())
            && Instant::now() < wait_deadline
        {
            thread::sleep(Duration::from_millis(10));
        }

        let lease_dropped = dropped.load(Ordering::Acquire) && weak_lease.upgrade().is_none();
        let _ = release_server_tx.send(());
        let _ = server.join();

        assert!(
            lease_dropped,
            "cancelled streaming HF worker must exit promptly (<3s, not 30s) and drop its lease"
        );

        // Lock file stays on disk unlocked (preserving shared inode with hf-hub),
        // and partial bytes remain in `.part` for a subsequent Range resume.
        let blobs_dir = hf_home.path().join("hub/models--test--cancel-model/blobs");
        let lock_file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(blobs_dir.join(format!("{CANCEL_ETAG}.lock")))
            .unwrap();
        lock_file
            .try_lock()
            .expect("cancelled worker must release the advisory blob lock");
        let _ = lock_file.unlock();
        assert!(
            blobs_dir.join(format!("{CANCEL_ETAG}.part")).exists(),
            "partial download should be preserved for resume"
        );
    }

    #[test]
    fn hf_download_and_sidecar_listing_preserve_cache_layout_redirects_and_auth() {
        use sha2::{Digest, Sha256};
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

        let hf_home = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let payload = b"hello-from-local-hf-hub-payload";
        let etag = hex::encode(Sha256::digest(payload));
        let etag_srv = etag.clone();
        let request_count = Arc::new(AtomicUsize::new(0));
        let seen_auth = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let stop_server = Arc::new(AtomicBool::new(false));
        let req_counter = Arc::clone(&request_count);
        let auth_log = Arc::clone(&seen_auth);
        let stop_flag = Arc::clone(&stop_server);
        let pinned_body_path = format!("/test/ok-model/resolve/{COMMIT}/onnx/model.onnx");

        let server = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let deadline = Instant::now() + Duration::from_secs(10);
            while !stop_flag.load(Ordering::Acquire) && Instant::now() < deadline {
                let (mut stream, _) = match listener.accept() {
                    Ok(conn) => conn,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                req_counter.fetch_add(1, Ordering::SeqCst);

                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                    continue;
                }
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("")
                    .to_string();
                let mut auth_header = None;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if line.to_ascii_lowercase().starts_with("authorization:") {
                        auth_header = Some(line["authorization:".len()..].trim().to_string());
                    }
                }
                auth_log.lock().unwrap().push(auth_header);

                if path == pinned_body_path {
                    let resp = "HTTP/1.1 307 Temporary Redirect\r\n\
                                Location: /redirected/model.onnx\r\n\
                                Content-Length: 0\r\n\
                                Connection: close\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes());
                } else if path == "/redirected/model.onnx" {
                    let half = payload.len() / 2;
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(&payload[..half]);
                    let _ = stream.flush();
                    thread::sleep(Duration::from_millis(250));
                    let _ = stream.write_all(&payload[half..]);
                } else if path == "/api/models/test/ok-model/revision/rev42?blobs=true" {
                    let body = format!(
                        r#"{{"sha":"{COMMIT}","siblings":[{{"rfilename":"onnx/model.onnx","lfs":{{"sha256":"{etag_srv}","size":{}}}}},{{"rfilename":"onnx/model.onnx_data"}}]}}"#,
                        payload.len()
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\n\
                         Content-Type: application/json\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n\
                         {body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    let resp =
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes());
                }
                let _ = stream.flush();
            }
        });

        let client = crate::hf_client::HfClient::with_parts(
            Cache::new(hf_home.path().join("hub")),
            format!("http://{addr}"),
            Some("test-secret-token".to_string()),
        )
        .unwrap();

        let downloaded = hf_get_model_file_with(
            client.clone(),
            Duration::from_secs(5),
            "test/ok-model",
            Some("rev42"),
            ONNX_ARTIFACT,
        )
        .unwrap();
        assert_eq!(fs::read(&downloaded).unwrap(), payload);
        assert_eq!(
            downloaded,
            hf_home.path().join(format!(
                "hub/models--test--ok-model/snapshots/{COMMIT}/onnx/model.onnx"
            ))
        );
        assert_eq!(
            fs::read_to_string(hf_home.path().join("hub/models--test--ok-model/refs/rev42"))
                .unwrap(),
            COMMIT
        );
        let blobs_dir = hf_home.path().join("hub/models--test--ok-model/blobs");
        assert!(blobs_dir.join(&etag).is_file());
        assert!(
            !blobs_dir.join(format!("{etag}.part")).exists(),
            "completed download must rename .part into the final blob"
        );
        let lock_file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(blobs_dir.join(format!("{etag}.lock")))
            .unwrap();
        lock_file
            .try_lock()
            .expect("completed download must release the shared blob lock");
        let _ = lock_file.unlock();

        let after_first = request_count.load(Ordering::SeqCst);
        let cached = hf_get_model_file_with(
            client.clone(),
            Duration::from_secs(5),
            "test/ok-model",
            Some("rev42"),
            ONNX_ARTIFACT,
        )
        .unwrap();
        assert_eq!(cached, downloaded);
        assert_eq!(
            request_count.load(Ordering::SeqCst),
            after_first,
            "second lookup must hit local cache with zero network requests"
        );

        assert!(
            hf_sidecar_listed_with(
                client,
                Duration::from_secs(5),
                "test/ok-model",
                Some("rev42"),
            )
            .unwrap()
        );

        let auth_values = seen_auth.lock().unwrap().clone();
        assert!(!auth_values.is_empty());
        assert!(
            auth_values
                .iter()
                .all(|h| h.as_deref() == Some("Bearer test-secret-token")),
            "every endpoint request must carry bearer auth: {auth_values:?}"
        );

        stop_server.store(true, Ordering::Release);
        server.join().unwrap();
    }

    #[test]
    fn hf_env_wiring_reads_endpoint_tokens_and_timeout_in_isolated_process() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::process::Command;
        use std::sync::atomic::{AtomicBool, Ordering};

        if let Ok(mode) = std::env::var("CODESAGE_TEST_HF_ENV_CHILD") {
            match mode.as_str() {
                "http" => {
                    let expected_timeout: u64 = std::env::var("CODESAGE_TEST_EXPECTED_TIMEOUT")
                        .unwrap()
                        .parse()
                        .unwrap();
                    assert_eq!(hf_download_timeout(), Duration::from_secs(expected_timeout));
                    assert!(hf_sidecar_listed("test/env-model", Some("rev1")).unwrap());
                }
                "cache_home_fallback" => {
                    let expected_hub = PathBuf::from(std::env::var("HOME").unwrap())
                        .join(".cache/huggingface/hub");
                    let cache = hf_cache_from_env().expect("HOME fallback must resolve");
                    assert_eq!(cache.path(), &expected_hub);
                    hf_api().expect("hf_api() must succeed with HOME fallback");
                }
                "cache_unresolvable" => {
                    assert!(hf_cache_from_env().is_none());
                    let err = hf_api().expect_err("missing HF_HOME and HOME must fail");
                    let msg = err.to_string();
                    assert!(msg.contains("HF_HOME") && msg.contains("HOME"), "{msg}");
                }
                "no_curl" => {
                    let err =
                        resolve_model_artifacts("sentence-transformers/all-MiniLM-L6-v2", "cpu")
                            .expect_err("an empty cache and no curl cannot resolve");
                    let msg = format!("{err:#}");
                    let command = format!(
                        "hf download IA0x00/all-MiniLM-L6-v2-codesage tokenizer.json onnx/model.onnx \
                         --revision {MINILM_DERIVED_REVISION}"
                    );
                    assert!(msg.contains(&command), "{msg}");
                    let path = std::env::var("PATH").unwrap();
                    assert!(
                        msg.contains(&format!("not found on PATH ({path})")),
                        "{msg}"
                    );
                }
                other => panic!("unexpected child mode: {other}"),
            }
            return;
        }

        let exe = std::env::current_exe().unwrap();
        let test_name =
            "model::tests::hf_env_wiring_reads_endpoint_tokens_and_timeout_in_isolated_process";

        let run_http_child_case = |env_token: Option<&str>,
                                   cached_token: Option<&str>|
         -> Option<String> {
            let hf_home = tempfile::tempdir().unwrap();
            if let Some(tok) = cached_token {
                fs::write(hf_home.path().join("token"), format!("{tok}\n")).unwrap();
            }

            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let addr = listener.local_addr().unwrap();
            let seen_auth = Arc::new(Mutex::new(None::<String>));
            let seen_auth_srv = Arc::clone(&seen_auth);
            let stop_server = Arc::new(AtomicBool::new(false));
            let stop_flag = Arc::clone(&stop_server);

            let server = thread::spawn(move || {
                const MAX_REQ_BYTES: usize = 16 * 1024;
                let deadline = Instant::now() + Duration::from_secs(10);
                while !stop_flag.load(Ordering::Acquire) && Instant::now() < deadline {
                    let (mut stream, _) = match listener.accept() {
                        Ok(conn) => conn,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                            continue;
                        }
                        Err(_) => break,
                    };
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                    let mut req_buf = Vec::new();
                    let mut chunk = [0u8; 1024];
                    while !stop_flag.load(Ordering::Acquire)
                        && Instant::now() < deadline
                        && req_buf.len() < MAX_REQ_BYTES
                        && !req_buf.windows(4).any(|w| w == b"\r\n\r\n")
                    {
                        let cap = (MAX_REQ_BYTES - req_buf.len()).min(chunk.len());
                        match stream.read(&mut chunk[..cap]) {
                            Ok(0) => break,
                            Ok(n) => req_buf.extend_from_slice(&chunk[..n]),
                            Err(e)
                                if matches!(
                                    e.kind(),
                                    std::io::ErrorKind::WouldBlock
                                        | std::io::ErrorKind::TimedOut
                                        | std::io::ErrorKind::Interrupted
                                ) =>
                            {
                                continue;
                            }
                            Err(_) => break,
                        }
                    }
                    if stop_flag.load(Ordering::Acquire) || Instant::now() >= deadline {
                        break;
                    }
                    let req_text = String::from_utf8_lossy(&req_buf);
                    for line in req_text.lines() {
                        if line.to_ascii_lowercase().starts_with("authorization:") {
                            *seen_auth_srv.lock().unwrap() =
                                Some(line["authorization:".len()..].trim().to_string());
                        }
                    }
                    let body = r#"{"sha":"0123456789abcdef0123456789abcdef01234567","siblings":[{"rfilename":"onnx/model.onnx_data"}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                    break;
                }
            });

            let mut cmd = Command::new(&exe);
            cmd.args(["--exact", test_name, "--nocapture"])
                .env("CODESAGE_TEST_HF_ENV_CHILD", "http")
                .env("CODESAGE_TEST_EXPECTED_TIMEOUT", "7")
                .env("HF_HOME", hf_home.path())
                .env("HF_ENDPOINT", format!("http://{addr}"))
                .env(HF_DOWNLOAD_TIMEOUT_ENV, "7")
                .env("NO_PROXY", "127.0.0.1,localhost")
                .env_remove("HTTP_PROXY")
                .env_remove("http_proxy")
                .env_remove("HTTPS_PROXY")
                .env_remove("https_proxy")
                .env_remove("ALL_PROXY")
                .env_remove("all_proxy");
            match env_token {
                Some(tok) => {
                    cmd.env("HF_TOKEN", tok);
                }
                None => {
                    cmd.env_remove("HF_TOKEN");
                }
            }

            let output = cmd.output();
            stop_server.store(true, Ordering::Release);
            let _ = server.join();
            let output = output.unwrap();
            assert!(
                output.status.success(),
                "isolated HF env child failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            seen_auth.lock().unwrap().clone()
        };

        assert_eq!(
            run_http_child_case(Some("env-secret-token"), Some("cached-ignored-token")).as_deref(),
            Some("Bearer env-secret-token"),
            "HF_TOKEN must take precedence over cached <HF_HOME>/token"
        );
        assert_eq!(
            run_http_child_case(None, Some("cached-file-token")).as_deref(),
            Some("Bearer cached-file-token"),
            "unset HF_TOKEN must fall back to cached <HF_HOME>/token"
        );

        let home_dir = tempfile::tempdir().unwrap();
        let home_fallback_out = Command::new(&exe)
            .args(["--exact", test_name, "--nocapture"])
            .env("CODESAGE_TEST_HF_ENV_CHILD", "cache_home_fallback")
            .env_remove("HF_HOME")
            .env("HOME", home_dir.path())
            .output()
            .unwrap();
        assert!(
            home_fallback_out.status.success(),
            "isolated HOME fallback child failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&home_fallback_out.stdout),
            String::from_utf8_lossy(&home_fallback_out.stderr)
        );

        let empty = tempfile::tempdir().unwrap();
        let no_curl_out = Command::new(&exe)
            .args(["--exact", test_name, "--nocapture"])
            .env("CODESAGE_TEST_HF_ENV_CHILD", "no_curl")
            .env("HF_HOME", empty.path())
            .env("PATH", empty.path())
            .env_remove("HF_ENDPOINT")
            .env_remove("HF_TOKEN")
            .env_remove("CODESAGE_ALLOW_ANY_MODEL")
            .output()
            .unwrap();
        assert!(
            no_curl_out.status.success(),
            "isolated missing-curl child failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&no_curl_out.stdout),
            String::from_utf8_lossy(&no_curl_out.stderr)
        );

        let unresolvable_out = Command::new(&exe)
            .args(["--exact", test_name, "--nocapture"])
            .env("CODESAGE_TEST_HF_ENV_CHILD", "cache_unresolvable")
            .env_remove("HF_HOME")
            .env_remove("HOME")
            .output()
            .unwrap();
        assert!(
            unresolvable_out.status.success(),
            "isolated unresolvable cache child failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&unresolvable_out.stdout),
            String::from_utf8_lossy(&unresolvable_out.stderr)
        );
    }

    #[test]
    fn download_hint_targets_resolved_cache_repairs_and_sidecar() {
        use std::process::Command;

        const CHILD: &str = "CODESAGE_TEST_DOWNLOAD_HINT_CHILD";
        if let Ok(mode) = std::env::var(CHILD) {
            match mode.as_str() {
                "custom_cache" => {
                    let err = resolve_model_artifacts_at(
                        "org/custom",
                        None,
                        ONNX_ARTIFACT,
                        SidecarExpectation::Unknown,
                    )
                    .expect_err("unpinned model without curl must fail with download hint");
                    let msg = format!("{err:#}");
                    let hub = PathBuf::from(std::env::var("HF_HOME").unwrap()).join("hub");
                    let quoted_hub = format!("'{}'", hub.to_string_lossy().replace('\'', "'\\''"));
                    let expected = format!(
                        "hf download org/custom tokenizer.json onnx/model.onnx \
                         onnx/model.onnx_data --revision main --cache-dir {quoted_hub}"
                    );
                    assert!(msg.contains(&expected), "{msg}");
                    let sep = std::path::MAIN_SEPARATOR;
                    assert!(
                        msg.contains(&format!("hf cache'\\''s dir{sep}hub'")),
                        "{msg}"
                    );

                    let pin = model_pin("sentence-transformers/all-MiniLM-L6-v2").unwrap();
                    fs::create_dir_all(&hub).unwrap();
                    let dummy = hub.join("stale.onnx");
                    fs::write(&dummy, b"corrupt").unwrap();
                    let artifacts = ModelArtifacts {
                        tokenizer: hub.join("tokenizer.json"),
                        onnx: dummy.clone(),
                        onnx_data: None,
                        ort_runtime: None,
                    };
                    let repair_err = repair_pinned_model_artifacts(
                        pin.model,
                        pin,
                        None,
                        artifacts,
                        PinnedRepairNeeds {
                            onnx: true,
                            ..Default::default()
                        },
                    )
                    .expect_err("repair without curl must fail with force-download hint");
                    assert!(!dummy.exists(), "corrupt snapshot must be evicted");
                    let repair_msg = format!("{repair_err:#}");
                    let expected_repair = format!(
                        "hf download {} onnx/model.onnx --revision {} \
                         --cache-dir {quoted_hub} --force-download",
                        pin.repo, pin.revision
                    );
                    assert!(repair_msg.contains(&expected_repair), "{repair_msg}");
                }
                "hf_hub_cache" => {
                    let err = resolve_model_artifacts_at(
                        "org/custom",
                        None,
                        ONNX_ARTIFACT,
                        SidecarExpectation::Absent,
                    )
                    .expect_err("missing curl must fail with download hint");
                    let msg = format!("{err:#}");
                    let hub = PathBuf::from(std::env::var("HOME").unwrap())
                        .join(".cache")
                        .join("huggingface")
                        .join("hub");
                    let expected_dir = shell_quote(&hub.to_string_lossy());
                    let expected = format!(
                        "hf download org/custom tokenizer.json onnx/model.onnx \
                         --revision main --cache-dir {expected_dir}"
                    );
                    assert!(msg.contains(&expected), "{msg}");
                    assert!(!msg.contains("--force-download"), "{msg}");
                    assert!(!msg.contains("onnx/model.onnx_data"), "{msg}");
                }
                "default_cache" => {
                    let err = resolve_model_artifacts_at(
                        "org/custom",
                        None,
                        ONNX_ARTIFACT,
                        SidecarExpectation::Absent,
                    )
                    .expect_err("missing curl must fail with download hint");
                    let msg = format!("{err:#}");
                    let expected = "hf download org/custom tokenizer.json onnx/model.onnx \
                                    --revision main";
                    assert!(msg.contains(expected), "{msg}");
                    assert!(!msg.contains("--cache-dir"), "{msg}");
                    assert!(!msg.contains("--force-download"), "{msg}");
                }
                other => panic!("unexpected child mode: {other}"),
            }
            return;
        }

        let default_hub = PathBuf::from("/home/u")
            .join(".cache")
            .join("huggingface")
            .join("hub");
        assert!(!needs_explicit_cache_dir(
            &default_hub,
            None,
            Some(OsStr::new("/home/u")),
            None,
            None,
            None,
        ));
        assert!(needs_explicit_cache_dir(
            &default_hub,
            Some(OsStr::new("/other-hf")),
            Some(OsStr::new("/home/u")),
            None,
            None,
            None,
        ));
        assert!(needs_explicit_cache_dir(
            &default_hub,
            None,
            Some(OsStr::new("/home/u")),
            None,
            Some(OsStr::new("/legacy/hub")),
            None,
        ));
        assert!(needs_explicit_cache_dir(
            &default_hub,
            None,
            Some(OsStr::new("/home/u")),
            None,
            None,
            Some(OsStr::new("/xdg")),
        ));

        let exe = std::env::current_exe().unwrap();
        let test_name = "model::tests::download_hint_targets_resolved_cache_repairs_and_sidecar";
        let empty = tempfile::tempdir().unwrap();
        let run_child = |mode: &str, extra: &[(&str, &OsStr)]| {
            let mut cmd = Command::new(&exe);
            cmd.args(["--exact", test_name, "--nocapture"])
                .env(CHILD, mode)
                .env("PATH", empty.path())
                .env_remove("HF_HOME")
                .env_remove("HF_HUB_CACHE")
                .env_remove("HUGGINGFACE_HUB_CACHE")
                .env_remove("XDG_CACHE_HOME")
                .env_remove("HF_ENDPOINT")
                .env_remove("HF_TOKEN")
                .env_remove("CODESAGE_ALLOW_ANY_MODEL");
            for (key, value) in extra {
                cmd.env(key, value);
            }
            let output = cmd.output().unwrap();
            assert!(
                output.status.success(),
                "download-hint child {mode} failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        };

        let custom_root = tempfile::tempdir().unwrap();
        let quoted_hf_home = custom_root.path().join("hf cache's dir");
        fs::create_dir_all(&quoted_hf_home).unwrap();
        run_child("custom_cache", &[("HF_HOME", quoted_hf_home.as_os_str())]);

        let home_dir = tempfile::tempdir().unwrap();
        let other_cache = tempfile::tempdir().unwrap();
        run_child(
            "hf_hub_cache",
            &[
                ("HOME", home_dir.path().as_os_str()),
                ("HF_HUB_CACHE", other_cache.path().as_os_str()),
            ],
        );

        run_child("default_cache", &[("HOME", home_dir.path().as_os_str())]);
    }

    #[test]
    fn hf_malformed_repo_info_leaves_sidecar_retryable_until_valid_listing() {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let hf_home = tempfile::tempdir().unwrap();
        let root = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let info_calls = Arc::new(AtomicUsize::new(0));
        let info_calls_srv = Arc::clone(&info_calls);
        let server = thread::spawn(move || {
            let responses = [
                // Missing required `siblings` array.
                r#"{"sha":"0123456789abcdef0123456789abcdef01234567"}"#,
                // Positional tuple-array shape.
                r#"[[]]"#,
                // Positional sibling array instead of object with string `rfilename`.
                r#"{"sha":"0123456789abcdef0123456789abcdef01234567","siblings":[["onnx/model.onnx"]]}"#,
                // Duplicate `siblings` key (last-wins under serde_json::Value would hide sidecar).
                r#"{"sha":"0123456789abcdef0123456789abcdef01234567","siblings":[{"rfilename":"onnx/model.onnx_data"}],"siblings":[]}"#,
                // Duplicate `rfilename` key inside sibling object.
                r#"{"sha":"0123456789abcdef0123456789abcdef01234567","siblings":[{"rfilename":"onnx/model.onnx_data","rfilename":"onnx/model.onnx"}]}"#,
                // Valid object listing settling sidecar absence.
                r#"{"sha":"0123456789abcdef0123456789abcdef01234567","siblings":[{"rfilename":"onnx/model.onnx"}]}"#,
            ];
            for body in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    line.clear();
                }
                info_calls_srv.fetch_add(1, Ordering::SeqCst);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let client = crate::hf_client::HfClient::with_parts(
            Cache::new(hf_home.path().join("hub")),
            format!("http://{addr}"),
            None,
        )
        .unwrap();

        let sidecar_fetches = Cell::new(0u32);
        let resolve = || {
            let client = client.clone();
            resolve_hf_artifact_paths(
                Some(root.path()),
                "test/malformed-list",
                Some("rev-malformed"),
                ONNX_ARTIFACT,
                SidecarExpectation::Unknown,
                |artifact| {
                    if artifact == ONNX_DATA_ARTIFACT {
                        sidecar_fetches.set(sidecar_fetches.get() + 1);
                        return Err(anyhow::anyhow!("transient sidecar failure"));
                    }
                    Ok(fake_fetch(root.path(), artifact))
                },
                || {
                    hf_sidecar_listed_with(
                        client,
                        Duration::from_secs(5),
                        "test/malformed-list",
                        Some("rev-malformed"),
                    )
                },
            )
            .unwrap()
        };

        // Calls 1-5: each malformed/duplicate-key shape fails -> sidecar stays retryable.
        for expected in 1..=5u32 {
            let out = resolve();
            assert_eq!(out.2, None);
            assert_eq!(sidecar_fetches.get(), expected);
            assert_eq!(info_calls.load(Ordering::SeqCst), expected as usize);
        }

        // Call 6: valid listing settles sidecar absence.
        let sixth = resolve();
        assert_eq!(sixth.2, None);
        assert_eq!(sidecar_fetches.get(), 6);
        assert_eq!(info_calls.load(Ordering::SeqCst), 6);

        // Call 7: now settled as absent, no further sidecar fetch or info call.
        let _seventh = resolve();
        assert_eq!(sidecar_fetches.get(), 6);
        assert_eq!(info_calls.load(Ordering::SeqCst), 6);

        server.join().unwrap();
    }

    #[test]
    fn hf_continuous_1xx_stream_times_out_and_drops_worker_lease() {
        use codesage_protocol::work::WorkControl;
        use std::io::Write;
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct LeaseDropFlag(Arc<AtomicBool>);
        impl Drop for LeaseDropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let hf_home = tempfile::tempdir().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop_server = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop_server);

        let server = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                while !stop_flag.load(Ordering::Acquire) {
                    if stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").is_err() {
                        break;
                    }
                    let _ = stream.flush();
                    thread::sleep(Duration::from_millis(20));
                }
            }
        });

        let client = crate::hf_client::HfClient::with_parts(
            Cache::new(hf_home.path().join("hub")),
            format!("http://{addr}"),
            None,
        )
        .unwrap();

        let dropped = Arc::new(AtomicBool::new(false));
        let control = WorkControl::new(None);
        let lease: Arc<dyn Send + Sync> = Arc::new(LeaseDropFlag(Arc::clone(&dropped)));
        let weak_lease = Arc::downgrade(&lease);
        control.set_work_lease(weak_lease.clone());

        let result = {
            let _scope = control.enter();
            hf_sidecar_listed_with(
                client,
                Duration::from_secs(1),
                "test/1xx-lease",
                Some("rev1"),
            )
        };
        assert!(result.is_err(), "1xx stream must fail instead of hanging");

        drop(lease);
        let wait_deadline = Instant::now() + Duration::from_secs(3);
        while (!dropped.load(Ordering::Acquire) || weak_lease.upgrade().is_some())
            && Instant::now() < wait_deadline
        {
            thread::sleep(Duration::from_millis(10));
        }

        let lease_dropped = dropped.load(Ordering::Acquire) && weak_lease.upgrade().is_none();
        stop_server.store(true, Ordering::Release);
        let _ = server.join();

        assert!(
            lease_dropped,
            "worker facing continuous 1xx stream must exit and release worker_lease() while peer remains connected"
        );
    }

    #[test]
    fn pre_extraction_embedder_metadata_guard_rejects_bad_dtype_rank_dims_and_byte_overflow() {
        use ort::value::{Shape, SymbolicDimensions, TensorElementType, ValueType};

        let tensor = |ty: TensorElementType, dims: &[i64]| ValueType::Tensor {
            ty,
            shape: Shape::new(dims.iter().copied()),
            dimension_symbols: SymbolicDimensions::empty(dims.len()),
        };

        assert_eq!(
            validate_embedder_output_metadata(
                &tensor(TensorElementType::Float32, &[2, 4]),
                2,
                8,
                4,
                true
            )
            .unwrap(),
            8
        );
        assert_eq!(
            validate_embedder_output_metadata(
                &tensor(TensorElementType::Float32, &[2, 8, 4]),
                2,
                8,
                4,
                false
            )
            .unwrap(),
            64
        );

        // Wrong dtype and non-tensor values fail before extraction.
        assert!(
            validate_embedder_output_metadata(
                &tensor(TensorElementType::Float16, &[2, 4]),
                2,
                8,
                4,
                true
            )
            .is_err()
        );
        assert!(
            validate_embedder_output_metadata(
                &ValueType::Sequence(Box::new(tensor(TensorElementType::Float32, &[2, 4]))),
                2,
                8,
                4,
                true
            )
            .is_err()
        );

        // Wrong rank / mismatched dimensions / negative dims fail before extraction.
        assert!(
            validate_embedder_output_metadata(
                &tensor(TensorElementType::Float32, &[2, 8, 4]),
                2,
                8,
                4,
                true
            )
            .is_err()
        );
        assert!(
            validate_embedder_output_metadata(
                &tensor(TensorElementType::Float32, &[2, 4]),
                2,
                8,
                4,
                false
            )
            .is_err()
        );
        assert!(
            validate_embedder_output_metadata(
                &tensor(TensorElementType::Float32, &[2, -1]),
                2,
                8,
                4,
                true
            )
            .is_err()
        );

        // Byte-length exceeding isize::MAX fails before try_extract_tensor.
        let huge_dim = (isize::MAX as usize / std::mem::size_of::<f32>()) + 1;
        assert!(
            validate_embedder_output_metadata(
                &tensor(TensorElementType::Float32, &[1, huge_dim as i64]),
                1,
                8,
                huge_dim,
                true
            )
            .is_err()
        );
    }

    #[test]
    fn zero_output_model_and_empty_session_outputs_fail_without_panicking() {
        let dir = tempfile::tempdir().unwrap();
        let env = ort_environment().unwrap();

        // 1. A 0-output ONNX graph must either fail cleanly at commit or fail cleanly in
        //    output_rank / detect_dim / first_session_output without indexing panics.
        let zero_path = dir.path().join("zero_outputs.onnx");
        fs::write(&zero_path, test_support::zero_output_onnx_bytes()).unwrap();
        if let Ok(mut session) = Session::builder(&env).unwrap().commit_from_file(&zero_path) {
            assert_eq!(output_rank(&session), None);
            let err = detect_dim(&session).expect_err("0-output session must fail detect_dim");
            assert!(err.to_string().contains("no output tensors"), "{err:#}");
            let ids = ort::value::Tensor::from_array(([1usize, 1], vec![1i64])).unwrap();
            let mask = ort::value::Tensor::from_array(([1usize, 1], vec![1i64])).unwrap();
            let outputs = session
                .run(ort::inputs!["input_ids" => ids, "attention_mask" => mask])
                .unwrap();
            let err = first_session_output(&outputs)
                .expect_err("0-output run must return Err instead of panicking");
            assert!(err.to_string().contains("no outputs"), "{err:#}");
        }

        // 2. Always verify first_session_output against a genuine empty SessionOutputs.
        let tiny_path = dir.path().join("tiny.onnx");
        fs::write(&tiny_path, tiny_onnx_bytes(2, false, None)).unwrap();
        let mut session = Session::builder(&env)
            .unwrap()
            .commit_from_file(&tiny_path)
            .unwrap();
        let ids = ort::value::Tensor::from_array(([1usize, 1], vec![1i64])).unwrap();
        let mask = ort::value::Tensor::from_array(([1usize, 1], vec![1i64])).unwrap();
        let mut outputs = session
            .run(ort::inputs!["input_ids" => ids, "attention_mask" => mask])
            .unwrap();
        assert!(outputs.remove("embeddings").is_some());
        assert_eq!(outputs.len(), 0);
        let err = first_session_output(&outputs)
            .expect_err("empty SessionOutputs must fail without panicking");
        assert!(err.to_string().contains("no outputs"), "{err:#}");
    }

    #[test]
    fn unpinned_artifact_memo_invalidates_when_local_main_ref_advances() {
        const REV_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const REV_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let hf_home = tempfile::tempdir().unwrap();
        let hub_root = hf_home.path().join("hub");
        let repo = "test-org/unpinned-ref-advance";
        let repo_dir = hub_root.join(format!("models--{}", repo.replace('/', "--")));
        let refs_dir = repo_dir.join("refs");
        let snap_a = repo_dir.join("snapshots").join(REV_A);
        let snap_b = repo_dir.join("snapshots").join(REV_B);
        fs::create_dir_all(&refs_dir).unwrap();
        fs::create_dir_all(snap_a.join("onnx")).unwrap();
        fs::create_dir_all(snap_b.join("onnx")).unwrap();
        fs::write(snap_a.join("tokenizer.json"), b"tok-a").unwrap();
        fs::write(snap_a.join(ONNX_ARTIFACT), b"onnx-a").unwrap();
        fs::write(snap_b.join("tokenizer.json"), b"tok-b").unwrap();
        fs::write(snap_b.join(ONNX_ARTIFACT), b"onnx-b").unwrap();
        fs::write(refs_dir.join("main"), REV_A).unwrap();

        let fetch_from_ref = |rev: Option<&str>, artifact: &'static str| -> Result<PathBuf> {
            let current = match rev {
                Some(commit) => commit.to_string(),
                None => fs::read_to_string(refs_dir.join("main"))?,
            };
            let path = repo_dir.join("snapshots").join(current).join(artifact);
            if path.is_file() {
                Ok(path)
            } else {
                anyhow::bail!("missing {artifact}")
            }
        };

        let mut fetches = 0usize;
        let (tok1, onnx1, _) = resolve_hf_artifact_paths_with_revision(
            HfArtifactRequest {
                hub_root: Some(&hub_root),
                model: repo,
                revision: None,
                graph: ONNX_ARTIFACT,
                expectation: SidecarExpectation::Unknown,
                require_snapshot_commit: true,
            },
            |rev, artifact| {
                fetches += 1;
                fetch_from_ref(rev, artifact)
            },
            |rev| {
                assert_eq!(rev, Some(REV_A));
                Ok(false)
            },
        )
        .unwrap();
        assert_eq!(tok1, snap_a.join("tokenizer.json"));
        assert_eq!(onnx1, snap_a.join(ONNX_ARTIFACT));
        assert!(fetches >= 2);

        // Memo hit while refs/main is still REV_A.
        let mut hit_fetches = 0usize;
        let (_, onnx_hit, _) = resolve_hf_artifact_paths_with_revision(
            HfArtifactRequest {
                hub_root: Some(&hub_root),
                model: repo,
                revision: None,
                graph: ONNX_ARTIFACT,
                expectation: SidecarExpectation::Unknown,
                require_snapshot_commit: true,
            },
            |rev, artifact| {
                hit_fetches += 1;
                fetch_from_ref(rev, artifact)
            },
            |_| Ok(false),
        )
        .unwrap();
        assert_eq!(onnx_hit, snap_a.join(ONNX_ARTIFACT));
        assert_eq!(hit_fetches, 0, "unchanged ref must hit memo");

        // Advance refs/main to REV_B while REV_A stays on disk; memo must invalidate.
        fs::write(refs_dir.join("main"), REV_B).unwrap();
        let mut reload_fetches = 0usize;
        let (tok2, onnx2, _) = resolve_hf_artifact_paths_with_revision(
            HfArtifactRequest {
                hub_root: Some(&hub_root),
                model: repo,
                revision: None,
                graph: ONNX_ARTIFACT,
                expectation: SidecarExpectation::Unknown,
                require_snapshot_commit: true,
            },
            |rev, artifact| {
                reload_fetches += 1;
                fetch_from_ref(rev, artifact)
            },
            |rev| {
                assert_eq!(rev, Some(REV_B));
                Ok(false)
            },
        )
        .unwrap();
        assert_eq!(tok2, snap_b.join("tokenizer.json"));
        assert_eq!(onnx2, snap_b.join(ONNX_ARTIFACT));
        assert!(
            reload_fetches >= 2,
            "advancing refs/main must invalidate ARTIFACT_PATHS memo"
        );
    }

    #[test]
    fn unpinned_resolution_pins_single_commit_when_ref_moves_between_fetches_warm_and_cold() {
        const REV_A: &str = "1111111111111111111111111111111111111111";
        const REV_B: &str = "2222222222222222222222222222222222222222";
        let hf_home = tempfile::tempdir().unwrap();
        let hub_root = hf_home.path().join("hub");

        // 1. Warm cache: refs/main moves from REV_A to REV_B right after tokenizer.json fetch.
        let warm_repo = "test-org/unpinned-mid-move-warm";
        let warm_dir = hub_root.join(format!("models--{}", warm_repo.replace('/', "--")));
        let warm_refs = warm_dir.join("refs");
        let warm_a = warm_dir.join("snapshots").join(REV_A);
        let warm_b = warm_dir.join("snapshots").join(REV_B);
        fs::create_dir_all(&warm_refs).unwrap();
        fs::create_dir_all(warm_a.join("onnx")).unwrap();
        fs::create_dir_all(warm_b.join("onnx")).unwrap();
        fs::write(warm_a.join("tokenizer.json"), b"tok-a").unwrap();
        fs::write(warm_a.join(ONNX_ARTIFACT), b"onnx-a").unwrap();
        fs::write(warm_b.join("tokenizer.json"), b"tok-b").unwrap();
        fs::write(warm_b.join(ONNX_ARTIFACT), b"onnx-b").unwrap();
        fs::write(warm_refs.join("main"), REV_A).unwrap();

        let mut seen_revs = Vec::new();
        let mut absence_rev = None;
        let (tok, onnx, sidecar) = resolve_hf_artifact_paths_with_revision(
            HfArtifactRequest {
                hub_root: Some(&hub_root),
                model: warm_repo,
                revision: None,
                graph: ONNX_ARTIFACT,
                expectation: SidecarExpectation::Unknown,
                require_snapshot_commit: true,
            },
            |rev, artifact| {
                seen_revs.push((artifact, rev.map(str::to_string)));
                let commit = match rev {
                    Some(c) => c.to_string(),
                    None => fs::read_to_string(warm_refs.join("main"))?,
                };
                let path = warm_dir.join("snapshots").join(&commit).join(artifact);
                if artifact == "tokenizer.json" {
                    // Simulate another process advancing refs/main mid-resolution.
                    fs::write(warm_refs.join("main"), REV_B)?;
                }
                if path.is_file() {
                    Ok(path)
                } else {
                    anyhow::bail!("missing {artifact}")
                }
            },
            |rev| {
                absence_rev = rev.map(str::to_string);
                Ok(false)
            },
        )
        .unwrap();
        assert_eq!(tok, warm_a.join("tokenizer.json"));
        assert_eq!(onnx, warm_a.join(ONNX_ARTIFACT));
        assert_eq!(sidecar, None);
        assert_eq!(
            seen_revs,
            vec![
                ("tokenizer.json", None),
                (ONNX_ARTIFACT, Some(REV_A.to_string())),
                (ONNX_DATA_ARTIFACT, Some(REV_A.to_string())),
            ],
            "graph and sidecar fetches must pin to the tokenizer's resolved commit"
        );
        assert_eq!(
            absence_rev.as_deref(),
            Some(REV_A),
            "sidecar absence check must query the tokenizer's resolved commit"
        );

        // Because refs/main moved to REV_B, the REV_A tuple must NOT be memoized under REV_B.
        let mut second_fetches = 0usize;
        let (tok2, onnx2, _) = resolve_hf_artifact_paths_with_revision(
            HfArtifactRequest {
                hub_root: Some(&hub_root),
                model: warm_repo,
                revision: None,
                graph: ONNX_ARTIFACT,
                expectation: SidecarExpectation::Unknown,
                require_snapshot_commit: true,
            },
            |rev, artifact| {
                second_fetches += 1;
                let commit = match rev {
                    Some(c) => c.to_string(),
                    None => fs::read_to_string(warm_refs.join("main"))?,
                };
                let path = warm_dir.join("snapshots").join(commit).join(artifact);
                if path.is_file() {
                    Ok(path)
                } else {
                    anyhow::bail!("missing {artifact}")
                }
            },
            |_| Ok(false),
        )
        .unwrap();
        assert_eq!(tok2, warm_b.join("tokenizer.json"));
        assert_eq!(onnx2, warm_b.join(ONNX_ARTIFACT));
        assert!(second_fetches >= 2);

        // 2. Cold cache: refs/main initially missing; tokenizer fetch creates REV_A,
        //    then concurrent writer advances refs/main to REV_B before onnx finishes.
        let cold_repo = "test-org/unpinned-mid-move-cold";
        let cold_dir = hub_root.join(format!("models--{}", cold_repo.replace('/', "--")));
        let cold_refs = cold_dir.join("refs");
        let cold_a = cold_dir.join("snapshots").join(REV_A);
        let cold_b = cold_dir.join("snapshots").join(REV_B);
        fs::create_dir_all(&cold_refs).unwrap();
        fs::create_dir_all(cold_a.join("onnx")).unwrap();
        fs::create_dir_all(cold_b.join("onnx")).unwrap();
        fs::write(cold_a.join("tokenizer.json"), b"tok-a").unwrap();
        fs::write(cold_a.join(ONNX_ARTIFACT), b"onnx-a").unwrap();
        fs::write(cold_b.join("tokenizer.json"), b"tok-b").unwrap();
        fs::write(cold_b.join(ONNX_ARTIFACT), b"onnx-b").unwrap();

        let (cold_tok, cold_onnx, _) = resolve_hf_artifact_paths_with_revision(
            HfArtifactRequest {
                hub_root: Some(&hub_root),
                model: cold_repo,
                revision: None,
                graph: ONNX_ARTIFACT,
                expectation: SidecarExpectation::Unknown,
                require_snapshot_commit: true,
            },
            |rev, artifact| {
                let commit = match rev {
                    Some(c) => c.to_string(),
                    None => {
                        fs::write(cold_refs.join("main"), REV_A)?;
                        REV_A.to_string()
                    }
                };
                let path = cold_dir.join("snapshots").join(&commit).join(artifact);
                if artifact == "tokenizer.json" {
                    fs::write(cold_refs.join("main"), REV_B)?;
                }
                if path.is_file() {
                    Ok(path)
                } else {
                    anyhow::bail!("missing {artifact}")
                }
            },
            |rev| {
                assert_eq!(rev, Some(REV_A));
                Ok(false)
            },
        )
        .unwrap();
        assert_eq!(cold_tok, cold_a.join("tokenizer.json"));
        assert_eq!(cold_onnx, cold_a.join(ONNX_ARTIFACT));

        // Next call must see REV_B rather than a cold-cache memo of REV_A under REV_B.
        let (cold_tok2, cold_onnx2, _) = resolve_hf_artifact_paths_with_revision(
            HfArtifactRequest {
                hub_root: Some(&hub_root),
                model: cold_repo,
                revision: None,
                graph: ONNX_ARTIFACT,
                expectation: SidecarExpectation::Unknown,
                require_snapshot_commit: true,
            },
            |rev, artifact| {
                let commit = match rev {
                    Some(c) => c.to_string(),
                    None => fs::read_to_string(cold_refs.join("main"))?,
                };
                let path = cold_dir.join("snapshots").join(commit).join(artifact);
                if path.is_file() {
                    Ok(path)
                } else {
                    anyhow::bail!("missing {artifact}")
                }
            },
            |_| Ok(false),
        )
        .unwrap();
        assert_eq!(cold_tok2, cold_b.join("tokenizer.json"));
        assert_eq!(cold_onnx2, cold_b.join(ONNX_ARTIFACT));

        // 3. Cache-only lookup reads refs/main verbatim (matching hf-hub, no trim) and
        //    resolves all paths from one snapshot directory; exact full-SHA revisions
        //    resolve directly under snapshots/<rev> even if refs/<rev> points elsewhere.
        fs::write(cold_refs.join(REV_A), REV_B).unwrap();
        let exact_cached = cached_model_artifacts_in_hub(
            &hub_root,
            cold_repo,
            Some(REV_A),
            ONNX_ARTIFACT,
            SidecarExpectation::Unknown,
            None,
        )
        .expect("exact commit cache probe must resolve directly under snapshots/REV_A");
        assert_eq!(
            exact_cached.tokenizer,
            cold_a.join("tokenizer.json"),
            "poisoned refs/REV_A -> REV_B must not redirect exact commit cache probe"
        );
        assert_eq!(exact_cached.onnx, cold_a.join(ONNX_ARTIFACT));

        let cached_ok = cached_model_artifacts_in_hub(
            &hub_root,
            warm_repo,
            None,
            ONNX_ARTIFACT,
            SidecarExpectation::Unknown,
            None,
        )
        .expect("exact refs/main hex commit must resolve from single snapshot");
        assert_eq!(cached_ok.tokenizer, warm_b.join("tokenizer.json"));
        assert_eq!(cached_ok.onnx, warm_b.join(ONNX_ARTIFACT));
        fs::write(warm_refs.join("main"), format!("{REV_B}\n")).unwrap();
        assert!(
            cached_model_artifacts_in_hub(
                &hub_root,
                warm_repo,
                None,
                ONNX_ARTIFACT,
                SidecarExpectation::Unknown,
                None,
            )
            .is_none(),
            "trailing newline in refs/main must match hf-hub's raw un-trimmed ref lookup"
        );
    }

    #[test]
    fn unpinned_resolution_rejects_malformed_nested_ref_before_fetching_graph_or_sidecar() {
        const VALID_HEX: &str = "abcdef0123456789abcdef0123456789abcdef01";
        let hf_home = tempfile::tempdir().unwrap();
        let hub_root = hf_home.path().join("hub");
        let repo = "test-org/unpinned-malformed-nested-ref";
        let repo_dir = hub_root.join(format!("models--{}", repo.replace('/', "--")));
        let refs_dir = repo_dir.join("refs");
        let nested_snap = repo_dir.join("snapshots/nested/sub");
        fs::create_dir_all(&refs_dir).unwrap();
        fs::create_dir_all(nested_snap.join("onnx")).unwrap();
        fs::write(nested_snap.join("tokenizer.json"), b"tok-nested").unwrap();
        fs::write(nested_snap.join(ONNX_ARTIFACT), b"onnx-nested").unwrap();
        fs::write(refs_dir.join("main"), "nested/sub").unwrap();

        let mut fetched_artifacts = Vec::new();
        let err = resolve_hf_artifact_paths_with_revision(
            HfArtifactRequest {
                hub_root: Some(&hub_root),
                model: repo,
                revision: None,
                graph: ONNX_ARTIFACT,
                expectation: SidecarExpectation::Unknown,
                require_snapshot_commit: true,
            },
            |_rev, artifact| {
                fetched_artifacts.push(artifact);
                Ok(nested_snap.join(artifact))
            },
            |_| unreachable!("sidecar_listed must not run after unidentifiable tokenizer snapshot"),
        )
        .expect_err("malformed nested snapshot path must fail closed without falling back to main");
        assert!(
            err.to_string()
                .contains("outside a single valid HuggingFace snapshot commit"),
            "{err:#}"
        );
        assert_eq!(
            fetched_artifacts,
            vec!["tokenizer.json"],
            "must fail before fetching graph or sidecar"
        );

        assert!(
            cached_model_artifacts_in_hub(
                &hub_root,
                repo,
                None,
                ONNX_ARTIFACT,
                SidecarExpectation::Unknown,
                None,
            )
            .is_none(),
            "cache-only probe must also reject malformed nested refs"
        );

        // Non-hex, abbreviated, and redundant raw path components (./, //) must be rejected before normalization.
        let snapshots_str = repo_dir.join("snapshots").to_string_lossy().into_owned();
        for bad_ref in [
            "rev-a",
            "fixture",
            "123456",
            "abcdef0",
            "./abcdef0",
            "abcdef0/",
        ] {
            let bad_snap = repo_dir.join("snapshots").join(bad_ref);
            let _ = fs::create_dir_all(bad_snap.join("onnx"));
            let _ = fs::write(bad_snap.join("tokenizer.json"), b"tok");
            let _ = fs::write(bad_snap.join(ONNX_ARTIFACT), b"onnx");
            fs::write(refs_dir.join("main"), bad_ref).unwrap();
            assert!(
                cached_model_artifacts_in_hub(
                    &hub_root,
                    repo,
                    None,
                    ONNX_ARTIFACT,
                    SidecarExpectation::Unknown,
                    None,
                )
                .is_none(),
                "cache-only probe must reject non-hex or malformed ref {bad_ref:?}"
            );
            let raw_tok_path = PathBuf::from(format!("{snapshots_str}/{bad_ref}/tokenizer.json"));
            assert_eq!(
                snapshot_commit_for_artifact(
                    Some(&hub_root),
                    repo,
                    &raw_tok_path,
                    "tokenizer.json",
                ),
                None,
                "snapshot_commit_for_artifact must reject non-hex or malformed ref {bad_ref:?}"
            );
        }

        for redundant in [
            PathBuf::from(format!("{snapshots_str}/./{VALID_HEX}/tokenizer.json")),
            PathBuf::from(format!("{snapshots_str}/{VALID_HEX}//tokenizer.json")),
            PathBuf::from(format!("{snapshots_str}//{VALID_HEX}/tokenizer.json")),
        ] {
            assert_eq!(
                snapshot_commit_for_artifact(Some(&hub_root), repo, &redundant, "tokenizer.json"),
                None,
                "raw path with redundant component {redundant:?} must be rejected"
            );
        }
        assert_eq!(
            snapshot_commit_for_artifact(
                Some(&hub_root),
                repo,
                &repo_dir
                    .join("snapshots")
                    .join(VALID_HEX)
                    .join("tokenizer.json"),
                "tokenizer.json",
            )
            .as_deref(),
            Some(VALID_HEX)
        );
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_hf_home_unifies_fetcher_and_ref_observer_on_home_fallback() {
        use std::os::unix::ffi::OsStrExt;
        const REV_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const REV_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

        let home = tempfile::tempdir().unwrap();
        let bad_hf_home = OsStr::from_bytes(b"/tmp/non-utf8-\xff-hf");
        let effective_root =
            hf_cache_root_from_env_values(Some(bad_hf_home), Some(home.path().as_os_str()))
                .expect("non-UTF-8 HF_HOME must fall back to HOME");
        let expected_root = home.path().join(".cache/huggingface/hub");
        assert_eq!(effective_root, expected_root);
        let fetcher_cache =
            hf_cache_from_env_values(Some(bad_hf_home), Some(home.path().as_os_str())).unwrap();
        assert_eq!(fetcher_cache.path(), &effective_root);

        let repo = "test-org/non-utf8-fallback-ref";
        let repo_dir = effective_root.join(format!("models--{}", repo.replace('/', "--")));
        let refs_dir = repo_dir.join("refs");
        let snap_a = repo_dir.join("snapshots").join(REV_A);
        let snap_b = repo_dir.join("snapshots").join(REV_B);
        fs::create_dir_all(&refs_dir).unwrap();
        fs::create_dir_all(snap_a.join("onnx")).unwrap();
        fs::create_dir_all(snap_b.join("onnx")).unwrap();
        fs::write(snap_a.join("tokenizer.json"), b"tok-a").unwrap();
        fs::write(snap_a.join(ONNX_ARTIFACT), b"onnx-a").unwrap();
        fs::write(snap_b.join("tokenizer.json"), b"tok-b").unwrap();
        fs::write(snap_b.join(ONNX_ARTIFACT), b"onnx-b").unwrap();
        fs::write(refs_dir.join("main"), REV_A).unwrap();

        let resolve_once = || {
            resolve_hf_artifact_paths_with_revision(
                HfArtifactRequest {
                    hub_root: Some(&effective_root),
                    model: repo,
                    revision: None,
                    graph: ONNX_ARTIFACT,
                    expectation: SidecarExpectation::Unknown,
                    require_snapshot_commit: true,
                },
                |rev, artifact| {
                    let commit = match rev {
                        Some(c) => c.to_string(),
                        None => fs::read_to_string(refs_dir.join("main"))?,
                    };
                    let path = repo_dir.join("snapshots").join(commit).join(artifact);
                    if path.is_file() {
                        Ok(path)
                    } else {
                        anyhow::bail!("missing {artifact}")
                    }
                },
                |_| Ok(false),
            )
            .unwrap()
        };

        assert_eq!(resolve_once().1, snap_a.join(ONNX_ARTIFACT));
        fs::write(refs_dir.join("main"), REV_B).unwrap();
        assert_eq!(
            resolve_once().1,
            snap_b.join(ONNX_ARTIFACT),
            "ref observer must watch the same HOME fallback hub root as the fetcher"
        );
    }

    #[test]
    fn load_onnx_session_commits_verified_memory_snapshot_and_rejects_undigested_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        let tok_path = dir.path().join("tokenizer.json");
        let onnx_path = dir.path().join("model.onnx");
        let bytes_a = tiny_onnx_bytes(4, false, None);
        // Flip an internal tensor name of identical length so graph B is a distinct
        // valid ONNX graph with the exact same byte length as graph A.
        let mut bytes_b = bytes_a.clone();
        let needle = b"ids_f";
        let mut replaced = 0usize;
        for idx in 0..=bytes_b.len().saturating_sub(needle.len()) {
            if &bytes_b[idx..idx + needle.len()] == needle {
                bytes_b[idx..idx + needle.len()].copy_from_slice(b"ids_g");
                replaced += 1;
            }
        }
        assert!(replaced >= 2, "expected to rename internal tensor ids_f");
        assert_eq!(bytes_a.len(), bytes_b.len());
        assert_ne!(bytes_a, bytes_b);
        fs::write(&tok_path, TEST_WORD_TOKENIZER_JSON).unwrap();
        fs::write(&onnx_path, &bytes_a).unwrap();
        let orig_mtime = fs::metadata(&onnx_path).unwrap().modified().unwrap();

        // 1. Prime (path, size, mtime) cache with graph A, then replace on disk with
        //    same-size graph B preserving mtime. The loader must bypass the stale cache,
        //    commit graph B from memory, and attest graph B's fresh digest (not A).
        let cached_a = crate::fingerprint::cached_file_digest(&onnx_path).unwrap();
        fs::write(&onnx_path, &bytes_b).unwrap();
        fs::File::open(&onnx_path)
            .unwrap()
            .set_modified(orig_mtime)
            .unwrap();
        assert_eq!(
            crate::fingerprint::cached_file_digest(&onnx_path).unwrap(),
            cached_a,
            "cache must still return stale hash A before uncached load"
        );
        let expected_b_combined = crate::fingerprint::combine_artifact_digests(
            &crate::fingerprint::sha256_bytes(TEST_WORD_TOKENIZER_JSON.as_bytes()),
            &crate::fingerprint::sha256_bytes(&bytes_b),
            None,
            None,
        );
        let expected_a_combined = crate::fingerprint::combine_artifact_digests(
            &crate::fingerprint::sha256_bytes(TEST_WORD_TOKENIZER_JSON.as_bytes()),
            &crate::fingerprint::sha256_bytes(&bytes_a),
            None,
            None,
        );
        assert_ne!(expected_a_combined, expected_b_combined);

        // 2. Mutate onnx_path BETWEEN verification and commit (inside before_commit) to
        //    a different-dim graph C (dim=8) and unlink tok_path. If commit ever reopened
        //    by path, it would execute dim=8 or fail; committing the verified memory
        //    snapshot must execute dim=4 and attest digest B.
        let mut resolve = |_req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
            Ok(ModelArtifacts {
                tokenizer: tok_path.clone(),
                onnx: onnx_path.clone(),
                onnx_data: None,
                ort_runtime: None,
            })
        };
        let mut before_commit_fired = false;
        let loaded = load_onnx_session_with_wiring(
            "sentence-transformers/all-MiniLM-L6-v2",
            "gpu",
            SessionWiring {
                same_as_requested_arena: false,
                register_execution_providers: false,
                enforce_platform_gates: false,
                verify_pin_digests: false,
            },
            &mut resolve,
            Some((|| Ok(()), false)),
            &mut |_, _| Ok(()),
            &mut |arts| {
                before_commit_fired = true;
                fs::write(&arts.onnx, tiny_onnx_bytes(8, false, None)).unwrap();
                fs::remove_file(&arts.tokenizer).unwrap();
            },
        )
        .unwrap();
        assert!(before_commit_fired);
        assert_eq!(
            loaded.artifact_digest, expected_b_combined,
            "loader must attest fresh graph B bytes despite warm stale cache A and pre-commit swap"
        );
        assert_eq!(
            detect_dim(&loaded.session).unwrap(),
            4,
            "committed session must execute the verified in-memory snapshot (dim=4), not swapped dim=8"
        );

        // 2b. Portable CUDA->CPU fallback must also commit its verified in-memory snapshot
        //     even when the portable graph is overwritten with dim=8 between verification and commit.
        let fb_dir = tempfile::tempdir().unwrap();
        let fb_tok = fb_dir.path().join("tokenizer.json");
        let fb_cuda = fb_dir.path().join("cuda.onnx");
        let fb_portable = fb_dir.path().join("portable.onnx");
        let fb_portable_bytes = tiny_onnx_bytes(4, false, None);
        fs::write(&fb_tok, TEST_WORD_TOKENIZER_JSON).unwrap();
        fs::write(&fb_cuda, tiny_onnx_bytes(2, false, Some("BiasSplitGelu"))).unwrap();
        fs::write(&fb_portable, &fb_portable_bytes).unwrap();
        let expected_fb_digest = crate::fingerprint::combine_artifact_digests(
            &crate::fingerprint::sha256_bytes(TEST_WORD_TOKENIZER_JSON.as_bytes()),
            &crate::fingerprint::sha256_bytes(&fb_portable_bytes),
            None,
            None,
        );
        let mut fb_resolve = |req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
            Ok(ModelArtifacts {
                tokenizer: fb_tok.clone(),
                onnx: if req.graph == ONNX_ARTIFACT {
                    fb_portable.clone()
                } else {
                    fb_cuda.clone()
                },
                onnx_data: None,
                ort_runtime: None,
            })
        };
        let mut portable_swapped = false;
        let fb_loaded = load_onnx_session_with_wiring(
            "sentence-transformers/all-MiniLM-L6-v2",
            "gpu",
            SessionWiring {
                same_as_requested_arena: true,
                register_execution_providers: false,
                enforce_platform_gates: false,
                verify_pin_digests: false,
            },
            &mut fb_resolve,
            Some((|| anyhow::bail!("CUDA libraries missing"), true)),
            &mut |_, _| Ok(()),
            &mut |arts| {
                if arts.onnx == fb_portable {
                    portable_swapped = true;
                    fs::write(&arts.onnx, tiny_onnx_bytes(8, false, None)).unwrap();
                }
            },
        )
        .unwrap();
        assert!(portable_swapped);
        assert_eq!(fb_loaded.execution_provider, "cpu");
        assert_eq!(fb_loaded.artifact_digest, expected_fb_digest);
        assert_eq!(
            detect_dim(&fb_loaded.session).unwrap(),
            4,
            "portable fallback must commit its verified in-memory dim=4 graph despite pre-commit swap"
        );

        // 3. Pin verification must reject same-size preserved-mtime tampering despite warm cache.
        let pin_path = dir.path().join("pinned.bin");
        fs::write(&pin_path, b"AAAAAAAA").unwrap();
        let pin_mtime = fs::metadata(&pin_path).unwrap().modified().unwrap();
        let expected_sha = crate::fingerprint::cached_file_digest(&pin_path).unwrap();
        fs::write(&pin_path, b"BBBBBBBB").unwrap();
        fs::File::open(&pin_path)
            .unwrap()
            .set_modified(pin_mtime)
            .unwrap();
        assert_eq!(
            crate::fingerprint::cached_file_digest(&pin_path).unwrap(),
            expected_sha
        );
        let pin_err = verify_model_artifact_sha256(
            "sentence-transformers/all-MiniLM-L6-v2",
            "onnx/model.onnx",
            &pin_path,
            &expected_sha,
        )
        .expect_err("pin verification must hash raw bytes rather than trusting stale cache");
        assert!(pin_err.to_string().contains("hash mismatch"), "{pin_err:#}");

        // 4. External-weights sidecar under unpinned authorization:
        //    - Both "model.onnx_data" and "./model.onnx_data" (plus ".//model.onnx_data")
        //      must load verified weights from memory even when both files are overwritten
        //      and unlinked between verification and commit.
        //    - Raw on-disk graph bytes (pre-normalization) are what the digest attests.
        let bias = [10.0f32, 20.0, 30.0, 40.0];
        let mut bias_bytes = Vec::with_capacity(16);
        for v in bias {
            bias_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let poisoned_bias: Vec<u8> = [99.0f32; 4]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        for spelling in ["model.onnx_data", "./model.onnx_data", ".//model.onnx_data"] {
            let ext_dir = tempfile::tempdir().unwrap();
            let ext_tok = ext_dir.path().join("tokenizer.json");
            let ext_onnx = ext_dir.path().join("model.onnx");
            let ext_data = ext_dir.path().join("model.onnx_data");
            let raw_onnx =
                test_support::tiny_onnx_bytes_with_external_bias(spelling, bias_bytes.len());
            fs::write(&ext_tok, TEST_WORD_TOKENIZER_JSON).unwrap();
            fs::write(&ext_onnx, &raw_onnx).unwrap();
            fs::write(&ext_data, &bias_bytes).unwrap();
            let expected_ext_digest = crate::fingerprint::combine_artifact_digests(
                &crate::fingerprint::sha256_bytes(TEST_WORD_TOKENIZER_JSON.as_bytes()),
                &crate::fingerprint::sha256_bytes(&raw_onnx),
                Some(&crate::fingerprint::sha256_bytes(&bias_bytes)),
                None,
            );

            let unpinned_auth = ModelAuthorization {
                root: Some(ext_dir.path().to_path_buf()),
                allow_any: true,
            };
            let mut loaded_ext = unpinned_auth.scope(|| {
                let mut resolve_with_sidecar =
                    |_req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
                        Ok(ModelArtifacts {
                            tokenizer: ext_tok.clone(),
                            onnx: ext_onnx.clone(),
                            onnx_data: Some(ext_data.clone()),
                            ort_runtime: None,
                        })
                    };
                load_onnx_session_with_wiring(
                    "custom/unpinned-external-weights",
                    "cpu",
                    SessionWiring {
                        same_as_requested_arena: false,
                        register_execution_providers: false,
                        enforce_platform_gates: false,
                        verify_pin_digests: true,
                    },
                    &mut resolve_with_sidecar,
                    None::<(fn() -> Result<()>, bool)>,
                    &mut |_, _| Ok(()),
                    &mut |arts| {
                        fs::write(&arts.onnx, b"corrupted-after-verify").unwrap();
                        if let Some(sidecar) = &arts.onnx_data {
                            fs::write(sidecar, &poisoned_bias).unwrap();
                            fs::remove_file(sidecar).unwrap();
                        }
                        fs::remove_file(&arts.onnx).unwrap();
                    },
                )
                .unwrap()
            });
            let ids = ort::value::Tensor::from_array(([1usize, 1], vec![0i64])).unwrap();
            let mask = ort::value::Tensor::from_array(([1usize, 1], vec![1i64])).unwrap();
            let outputs = loaded_ext
                .session
                .run(ort::inputs!["input_ids" => ids, "attention_mask" => mask])
                .unwrap();
            let (_, vals) = outputs["embeddings"].try_extract_tensor::<f32>().unwrap();
            assert_eq!(
                vals, &bias,
                "spelling {spelling:?}: external initializer bound in memory must execute verified weights"
            );
            assert_eq!(
                loaded_ext.artifact_digest, expected_ext_digest,
                "spelling {spelling:?}: digest must attest exact raw pre-swap bytes"
            );
        }

        // 5. Unpinned refusal paths when no sidecar is digested or external references mismatch:
        let refuse_dir = tempfile::tempdir().unwrap();
        let refuse_tok = refuse_dir.path().join("tokenizer.json");
        let refuse_onnx = refuse_dir.path().join("model.onnx");
        let refuse_data = refuse_dir.path().join("model.onnx_data");
        fs::write(&refuse_tok, TEST_WORD_TOKENIZER_JSON).unwrap();
        fs::write(
            &refuse_onnx,
            test_support::tiny_onnx_bytes_with_external_bias("model.onnx_data", bias_bytes.len()),
        )
        .unwrap();
        fs::write(&refuse_data, &bias_bytes).unwrap();
        let unpinned_auth = ModelAuthorization {
            root: Some(refuse_dir.path().to_path_buf()),
            allow_any: true,
        };

        // 5a. Adjacent regular model.onnx_data with onnx_data: None -> refused.
        let undigested_err = unpinned_auth.scope(|| {
            let mut resolve_without_sidecar =
                |_req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
                    Ok(ModelArtifacts {
                        tokenizer: refuse_tok.clone(),
                        onnx: refuse_onnx.clone(),
                        onnx_data: None,
                        ort_runtime: None,
                    })
                };
            load_onnx_session_with_wiring(
                "custom/unpinned-sidecar-check",
                "cpu",
                SessionWiring {
                    same_as_requested_arena: false,
                    register_execution_providers: false,
                    enforce_platform_gates: false,
                    verify_pin_digests: true,
                },
                &mut resolve_without_sidecar,
                None::<(fn() -> Result<()>, bool)>,
                &mut |_, _| Ok(()),
                &mut |_| {},
            )
            .err()
            .expect("unpinned load must refuse an adjacent model.onnx_data omitted from digest")
        });
        assert!(
            undigested_err.to_string().contains("undigested sidecar"),
            "{undigested_err:#}"
        );

        // 5b. Adjacent dangling symlink model.onnx_data with onnx_data: None -> refused by symlink_metadata.
        fs::remove_file(&refuse_data).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                refuse_dir.path().join("nonexistent-target.bin"),
                &refuse_data,
            )
            .unwrap();
            let dangling_err = unpinned_auth.scope(|| {
                let mut resolve_without_sidecar =
                    |_req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
                        Ok(ModelArtifacts {
                            tokenizer: refuse_tok.clone(),
                            onnx: refuse_onnx.clone(),
                            onnx_data: None,
                            ort_runtime: None,
                        })
                    };
                load_onnx_session_with_wiring(
                    "custom/unpinned-dangling-sidecar",
                    "cpu",
                    SessionWiring {
                        same_as_requested_arena: false,
                        register_execution_providers: false,
                        enforce_platform_gates: false,
                        verify_pin_digests: true,
                    },
                    &mut resolve_without_sidecar,
                    None::<(fn() -> Result<()>, bool)>,
                    &mut |_, _| Ok(()),
                    &mut |_| {},
                )
                .err()
                .expect("dangling adjacent model.onnx_data symlink must be refused")
            });
            assert!(
                dangling_err.to_string().contains("undigested sidecar"),
                "{dangling_err:#}"
            );
            fs::remove_file(&refuse_data).unwrap();
        }

        // 5c. No adjacent model.onnx_data, but graph still references external data -> refused
        //     before ORT commit so ORT cannot fall back to reading model.onnx_data from CWD.
        let ext_no_sidecar_err = unpinned_auth.scope(|| {
            let mut resolve_without_sidecar =
                |_req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
                    Ok(ModelArtifacts {
                        tokenizer: refuse_tok.clone(),
                        onnx: refuse_onnx.clone(),
                        onnx_data: None,
                        ort_runtime: None,
                    })
                };
            load_onnx_session_with_wiring(
                "custom/unpinned-cwd-fallback-refusal",
                "cpu",
                SessionWiring {
                    same_as_requested_arena: false,
                    register_execution_providers: false,
                    enforce_platform_gates: false,
                    verify_pin_digests: true,
                },
                &mut resolve_without_sidecar,
                None::<(fn() -> Result<()>, bool)>,
                &mut |_, _| Ok(()),
                &mut |_| {},
            )
            .err()
            .expect("external-data graph without bound sidecar must be refused before ORT commit")
        });
        assert!(
            ext_no_sidecar_err
                .to_string()
                .contains("references external tensor data"),
            "{ext_no_sidecar_err:#}"
        );

        // 5d. Foreign external location (or traversal) with bound model.onnx_data -> refused.
        let foreign_onnx = test_support::tiny_onnx_bytes_with_external_bias(
            "../other_weights.bin",
            bias_bytes.len(),
        );
        let foreign_err = prepare_onnx_bytes_for_commit(&foreign_onnx, Some("model.onnx_data"))
            .expect_err("foreign external data location must be refused");
        assert!(
            foreign_err
                .to_string()
                .contains("does not match bound sidecar"),
            "{foreign_err:#}"
        );
        assert!(
            prepare_onnx_bytes_for_commit(&[0xff, 0xff, 0xff], Some("model.onnx_data")).is_err(),
            "malformed protobuf must fail closed"
        );
        assert!(matches_sidecar_filename(
            "model.onnx_data",
            "model.onnx_data"
        ));
        assert!(matches_sidecar_filename(
            "./model.onnx_data",
            "model.onnx_data"
        ));
        assert!(matches_sidecar_filename(
            ".//model.onnx_data",
            "model.onnx_data"
        ));
        assert!(!matches_sidecar_filename(
            "/model.onnx_data",
            "model.onnx_data"
        ));
        assert!(!matches_sidecar_filename(
            "../model.onnx_data",
            "model.onnx_data"
        ));
        assert!(!matches_sidecar_filename(
            "sub/model.onnx_data",
            "model.onnx_data"
        ));
        assert!(!matches_sidecar_filename(
            "model.onnx_data/",
            "model.onnx_data"
        ));
        assert!(!matches_sidecar_filename(
            r".\model.onnx_data",
            "model.onnx_data"
        ));

        // 5e. Unsupported external-data positions (sparse initializers, subgraphs, functions,
        //     training_info, non-Constant node attributes) and >32-bit tags must fail closed,
        //     while lossless normalization preserves unknown fields and exact ancestor tag bytes.
        let pb_ld = |field: u32, payload: &[u8]| -> Vec<u8> {
            let mut out = Vec::new();
            pb_write_varint(&mut out, u64::from((field << 3) | 2));
            pb_write_varint(&mut out, payload.len() as u64);
            out.extend_from_slice(payload);
            out
        };
        let pb_var = |field: u32, val: u64| -> Vec<u8> {
            let mut out = Vec::new();
            pb_write_varint(&mut out, u64::from(field << 3));
            pb_write_varint(&mut out, val);
            out
        };
        let make_ext_tensor = |loc: &str, extra_kv_field: Option<&[u8]>| -> Vec<u8> {
            let mut kv = Vec::new();
            kv.extend_from_slice(&pb_ld(1, b"location"));
            kv.extend_from_slice(&pb_ld(2, loc.as_bytes()));
            if let Some(extra) = extra_kv_field {
                kv.extend_from_slice(extra);
            }
            let mut tensor = Vec::new();
            tensor.extend_from_slice(&pb_var(14, 1));
            tensor.extend_from_slice(&pb_ld(13, &kv));
            tensor
        };
        let ext_tensor = make_ext_tensor("model.onnx_data", None);

        // Sparse initializer (GraphProto.sparse_initializer = 15, SparseTensorProto.values = 1)
        let sparse_model = pb_ld(7, &pb_ld(15, &pb_ld(1, &ext_tensor)));
        let sparse_err = prepare_onnx_bytes_for_commit(&sparse_model, Some("model.onnx_data"))
            .expect_err("sparse external initializer must be rejected");
        assert!(
            sparse_err.to_string().contains("unsupported position"),
            "{sparse_err:#}"
        );

        // Subgraph initializer (NodeProto -> AttributeProto.g = 6 -> GraphProto.initializer = 5)
        let subgraph = pb_ld(5, &ext_tensor);
        let subgraph_attr = pb_ld(6, &subgraph);
        let subgraph_model = pb_ld(7, &pb_ld(1, &pb_ld(5, &subgraph_attr)));
        let subgraph_err = prepare_onnx_bytes_for_commit(&subgraph_model, Some("model.onnx_data"))
            .expect_err("subgraph external initializer must be rejected");
        assert!(
            subgraph_err.to_string().contains("unsupported position"),
            "{subgraph_err:#}"
        );

        // Subgraph Constant node attribute (If -> GraphProto -> NodeProto Constant -> value tensor)
        let mut const_attr = pb_ld(1, b"value");
        const_attr.extend_from_slice(&pb_ld(5, &ext_tensor));
        let mut const_node = pb_ld(4, b"Constant");
        const_node.extend_from_slice(&pb_ld(5, &const_attr));
        let sub_const_model = pb_ld(7, &pb_ld(1, &pb_ld(5, &pb_ld(6, &pb_ld(1, &const_node)))));
        let sub_const_err =
            prepare_onnx_bytes_for_commit(&sub_const_model, Some("model.onnx_data"))
                .expect_err("subgraph Constant external tensor must be rejected");
        assert!(
            sub_const_err.to_string().contains("unsupported position"),
            "{sub_const_err:#}"
        );

        // Top-level Constant node `value` attribute IS allowed (bound by ORT from memory).
        let top_const_model = pb_ld(7, &pb_ld(1, &const_node));
        let (_, has_ext_const) =
            prepare_onnx_bytes_for_commit(&top_const_model, Some("model.onnx_data"))
                .expect("top-level Constant value external tensor must be allowed");
        assert!(has_ext_const);

        // Non-Constant node `value` attribute must be rejected.
        let mut other_node = pb_ld(4, b"ConstantOfShape");
        other_node.extend_from_slice(&pb_ld(5, &const_attr));
        let non_const_model = pb_ld(7, &pb_ld(1, &other_node));
        assert!(
            prepare_onnx_bytes_for_commit(&non_const_model, Some("model.onnx_data")).is_err(),
            "non-Constant external tensor attribute must be rejected"
        );

        // ModelProto.functions (25) and ModelProto.training_info (20) external tensors rejected.
        let fn_model = pb_ld(25, &pb_ld(7, &const_node));
        assert!(
            prepare_onnx_bytes_for_commit(&fn_model, Some("model.onnx_data")).is_err(),
            "FunctionProto external tensor must be rejected"
        );
        let train_model = pb_ld(20, &pb_ld(1, &pb_ld(5, &ext_tensor)));
        assert!(
            prepare_onnx_bytes_for_commit(&train_model, Some("model.onnx_data")).is_err(),
            "TrainingInfoProto external tensor must be rejected"
        );

        // Out-of-range >32-bit 5-byte/6-byte tag (which C++ protobuf could truncate to field 7).
        let mut oversized_tag_model = Vec::new();
        pb_write_varint(&mut oversized_tag_model, 0x1_0000_003a);
        pb_write_varint(&mut oversized_tag_model, 0);
        let tag_err = prepare_onnx_bytes_for_commit(&oversized_tag_model, Some("model.onnx_data"))
            .expect_err("5-byte/6-byte tag overflowing 32 bits must be rejected");
        assert!(tag_err.to_string().contains("protobuf tag"), "{tag_err:#}");

        // Lossless normalization: preserves unknown field 99 inside StringStringEntryProto
        // AND preserves a non-canonical 2-byte valid 32-bit tag on ModelProto.graph (`[0xba, 0x00]`).
        let unknown_kv_field = pb_ld(99, b"preserve-unknown");
        let tensor_with_unknown = make_ext_tensor("./model.onnx_data", Some(&unknown_kv_field));
        let graph_payload = pb_ld(5, &tensor_with_unknown);
        let mut noncanonical_model = vec![0xba, 0x00]; // 2-byte encoding of tag (7 << 3) | 2 = 0x3a
        pb_write_varint(&mut noncanonical_model, graph_payload.len() as u64);
        noncanonical_model.extend_from_slice(&graph_payload);
        let (rewritten, has_ext) =
            prepare_onnx_bytes_for_commit(&noncanonical_model, Some("model.onnx_data")).unwrap();
        assert!(has_ext);
        assert_eq!(
            &rewritten[..2],
            &[0xba, 0x00],
            "rewriter must preserve original ancestor tag bytes verbatim"
        );
        assert!(
            rewritten
                .windows(unknown_kv_field.len())
                .any(|w| w == unknown_kv_field.as_slice()),
            "rewriter must preserve unknown fields inside StringStringEntryProto"
        );
        assert!(
            !rewritten
                .windows(b"./model.onnx_data".len())
                .any(|w| w == b"./model.onnx_data"),
            "sibling ./ spelling must be normalized to model.onnx_data"
        );
    }

    #[test]
    fn cuda_fallback_reloads_portable_tokenizer_inside_digest_bracket() {
        let dir = tempfile::tempdir().unwrap();
        let cuda_tok_path = dir.path().join("cuda_tokenizer.json");
        let portable_tok_path = dir.path().join("portable_tokenizer.json");
        let cuda_onnx = dir.path().join("cuda.onnx");
        let portable_onnx = dir.path().join("portable.onnx");

        let cuda_tok_json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"[PAD]": 0, "[UNK]": 1, "cudaonly": 2},
                "unk_token": "[UNK]"
            }
        }"#;
        let portable_tok_json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"[PAD]": 0, "[UNK]": 1, "portableonly": 7},
                "unk_token": "[UNK]"
            }
        }"#;
        fs::write(&cuda_tok_path, cuda_tok_json).unwrap();
        fs::write(&portable_tok_path, portable_tok_json).unwrap();
        fs::write(&cuda_onnx, tiny_onnx_bytes(2, false, None)).unwrap();
        let portable_bytes = tiny_onnx_bytes(4, false, None);
        fs::write(&portable_onnx, &portable_bytes).unwrap();
        let expected_digest = crate::fingerprint::combine_artifact_digests(
            &crate::fingerprint::sha256_bytes(portable_tok_json.as_bytes()),
            &crate::fingerprint::sha256_bytes(&portable_bytes),
            None,
            None,
        );

        let mut resolve = |req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
            if req.graph == ONNX_ARTIFACT {
                Ok(ModelArtifacts {
                    tokenizer: portable_tok_path.clone(),
                    onnx: portable_onnx.clone(),
                    onnx_data: None,
                    ort_runtime: None,
                })
            } else {
                Ok(ModelArtifacts {
                    tokenizer: cuda_tok_path.clone(),
                    onnx: cuda_onnx.clone(),
                    onnx_data: None,
                    ort_runtime: None,
                })
            }
        };

        let loaded = load_onnx_session_with_wiring(
            "sentence-transformers/all-MiniLM-L6-v2",
            "gpu",
            SessionWiring {
                same_as_requested_arena: true,
                register_execution_providers: false,
                enforce_platform_gates: false,
                verify_pin_digests: false,
            },
            &mut resolve,
            Some((|| anyhow::bail!("CUDA libraries missing"), true)),
            &mut |_, _| Ok(()),
            &mut |arts| {
                if arts.onnx == portable_onnx {
                    // Mutate portable artifacts between snapshot verification and commit.
                    fs::write(&arts.tokenizer, cuda_tok_json).unwrap();
                    fs::write(&arts.onnx, tiny_onnx_bytes(8, false, None)).unwrap();
                }
            },
        )
        .unwrap();
        assert_eq!(loaded.execution_provider, "cpu");
        assert_eq!(loaded.artifacts.tokenizer, portable_tok_path);
        assert_eq!(loaded.artifact_digest, expected_digest);
        assert_eq!(detect_dim(&loaded.session).unwrap(), 4);
        let enc = loaded.tokenizer.encode("portableonly", false).unwrap();
        assert_eq!(
            enc.get_ids()[0],
            7,
            "returned tokenizer must come from the reloaded portable artifacts"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn ort_identity_follows_the_maps_label_and_stays_strict_about_the_device() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().canonicalize().unwrap().join("libonnxruntime.so");
        std::fs::write(&path, b"library").unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let stat = dev_ino_from_metadata(&file.metadata().unwrap());

        // Whatever filesystem holds the file, its label finds a real mapping of it.
        let label = maps_dev_ino(&path, stat).unwrap();
        let resident = ProbeMapping::new(&file).unwrap();
        let maps = std::fs::read("/proc/self/maps").unwrap();
        verify_mapped_addr_matches_inode(&maps, resident.addr(), label, &path, None).unwrap();

        let replaced = FileDevIno {
            ino: stat.ino + 1,
            ..stat
        };
        let error = maps_dev_ino(&path, replaced).unwrap_err();
        assert!(error.to_string().contains("was replaced"), "{error:#}");

        // Overlayfs: `stat` says 0:30, the kernel labels both mappings 7:0.
        let maps = b"10000000-10001000 r--p 00000000 07:00 42 /opt/ort.so\n\
                     20000000-20005000 r-xp 00000000 07:00 42 /opt/ort.so\n\
                     30000000-30005000 r-xp 00000000 08:01 42 /opt/ort.so\n";
        let label = mapped_dev_ino_at(maps, 0x1000_0000).unwrap();
        let verify = |addr, expected| {
            verify_mapped_addr_matches_inode(maps, addr, expected, Path::new("/opt/ort.so"), None)
        };
        verify(0x2000_1000, label).unwrap();
        assert!(
            verify(0x3000_1000, label).is_err(),
            "same inode, other device"
        );
        assert_eq!(mapped_dev_ino_at(maps, 0x1000_1000), None);
    }

    #[cfg(not(target_vendor = "apple"))]
    #[test]
    fn resident_ort_tracker_rejects_post_init_mid_init_unlink_and_path_precedence_drift() {
        let dir = tempfile::tempdir().unwrap();

        // 1. ORT_DYLIB_PATH resolution preserves bare-soname vs explicit-relative distinction,
        //    matches ort's executable-relative precedence, and defers cwd lookup until an
        //    executable-relative miss on a path containing a separator.
        let exe_dir = dir.path().join("exe");
        let cwd_dir = dir.path().join("cwd");
        fs::create_dir_all(&exe_dir).unwrap();
        fs::create_dir_all(&cwd_dir).unwrap();
        fs::write(cwd_dir.join("libort.so"), b"cwd-lib").unwrap();
        let cwd_calls = std::cell::Cell::new(0usize);
        let lazy_cwd = || {
            cwd_calls.set(cwd_calls.get() + 1);
            Some(cwd_dir.clone())
        };
        assert_eq!(
            resolve_ort_dylib_path(PathBuf::from("libort.so"), Some(&exe_dir), lazy_cwd),
            SelectedOrtDylib::UnlocatedBareSoname(PathBuf::from("libort.so")),
            "bare soname missing from exe_dir must NOT promote cwd file"
        );
        assert_eq!(
            cwd_calls.get(),
            0,
            "bare soname resolution must not read current_dir()"
        );
        assert_eq!(
            resolve_ort_dylib_path(PathBuf::from("./libort.so"), Some(&exe_dir), lazy_cwd),
            SelectedOrtDylib::Path(cwd_dir.join("./libort.so")),
            "explicit relative path missing from exe_dir resolves against cwd"
        );
        assert_eq!(
            cwd_calls.get(),
            1,
            "explicit relative path missing from exe_dir reads current_dir() once"
        );
        fs::write(exe_dir.join("libort.so"), b"exe-lib").unwrap();
        assert_eq!(
            resolve_ort_dylib_path(PathBuf::from("libort.so"), Some(&exe_dir), lazy_cwd),
            SelectedOrtDylib::Path(exe_dir.join("libort.so")),
            "existing executable-relative dylib must win over cwd-relative dylib"
        );
        assert_eq!(
            resolve_ort_dylib_path(PathBuf::from("./libort.so"), Some(&exe_dir), lazy_cwd),
            SelectedOrtDylib::Path(exe_dir.join("./libort.so")),
            "existing executable-relative dylib must win for explicit ./ paths too"
        );
        assert_eq!(
            cwd_calls.get(),
            1,
            "exe_dir hit must not read current_dir()"
        );

        // 2. Post-init disk drift (same-size preserved-mtime) is rejected and PERMANENTLY
        //    poisons the tracker even if the original bytes are restored on the same inode.
        let dylib = dir.path().join("libonnxruntime.so");
        fs::write(&dylib, b"ORT-RUNTIME-V1").unwrap();
        let orig_mtime = fs::metadata(&dylib).unwrap().modified().unwrap();

        #[cfg(target_os = "linux")]
        let ok_resident = |path: &Path, _: FileDevIno, recorded: Option<&[u8]>| {
            Ok(recorded
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| path.as_os_str().as_encoded_bytes().to_vec()))
        };
        #[cfg(not(target_os = "linux"))]
        let ok_resident = |_: &Path| Ok(());

        let mut tracker = ResidentOrtTracker::new();
        tracker
            .ensure_unpoisoned()
            .expect("unloaded tracker must not block");
        let init_digest = tracker
            .init_or_verify(&dylib, |_| Ok(()), ok_resident)
            .unwrap();
        tracker
            .ensure_unpoisoned()
            .expect("healthy loaded tracker must permit warm session reuse");
        assert_eq!(
            tracker
                .init_or_verify(
                    &dylib,
                    |_| unreachable!("must not reload after init"),
                    ok_resident,
                )
                .unwrap(),
            init_digest
        );
        let init_obs = observe_ort_file(&dylib).unwrap();
        tracker
            .verify_observation(&dylib, &init_obs, ok_resident)
            .unwrap();

        fs::write(&dylib, b"ORT-RUNTIME-V2").unwrap();
        fs::File::open(&dylib)
            .unwrap()
            .set_modified(orig_mtime)
            .unwrap();
        let err = tracker
            .init_or_verify(&dylib, |_| Ok(()), ok_resident)
            .expect_err("disk drift after ORT init must be rejected until restart");
        assert!(err.to_string().contains("changed on disk"), "{err:#}");
        assert!(err.to_string().contains("restart"), "{err:#}");
        let poison_err = tracker
            .ensure_unpoisoned()
            .expect_err("poisoned tracker must reject warm session reuse until restart");
        assert!(poison_err.to_string().contains("restart"), "{poison_err:#}");

        // Verify RwLock synchronization between a concurrent write-locked
        // poison transition and a racing read-locked run admission.
        let shared = std::sync::Arc::new(std::sync::RwLock::new(ResidentOrtTracker::new()));
        let mut init_guard = shared.write().unwrap();
        let dylib_sync = dir.path().join("libonnxruntime_sync.so");
        fs::write(&dylib_sync, b"ORT-SYNC-V1").unwrap();
        let sync_mtime = fs::metadata(&dylib_sync).unwrap().modified().unwrap();
        #[cfg(target_os = "linux")]
        let ok_sync = |p: &Path, _: FileDevIno, _: Option<&[u8]>| {
            Ok(p.as_os_str().as_encoded_bytes().to_vec())
        };
        #[cfg(not(target_os = "linux"))]
        let ok_sync = |_: &Path| Ok(());
        init_guard
            .init_or_verify(&dylib_sync, |_| Ok(()), ok_sync)
            .unwrap();
        drop(init_guard);

        let write_guard = shared.write().unwrap();
        let reader_shared = std::sync::Arc::clone(&shared);
        let reader = std::thread::spawn(move || {
            let guard = reader_shared.read().unwrap();
            guard.ensure_unpoisoned()
        });
        // Poison while holding the write lock; the waiting reader must observe
        // the poisoned state once the write lock releases, never slipping past.
        fs::write(&dylib_sync, b"ORT-SYNC-V2").unwrap();
        fs::File::open(&dylib_sync)
            .unwrap()
            .set_modified(sync_mtime)
            .unwrap();
        let mut write_guard = write_guard;
        let _ = write_guard.init_or_verify(&dylib_sync, |_| Ok(()), ok_sync);
        drop(write_guard);
        let racing_err = reader
            .join()
            .unwrap()
            .expect_err("racing run admission must see poison transition");
        assert!(racing_err.to_string().contains("restart"), "{racing_err:#}");

        // Cancellation/deadline-aware read-guard admission must fail promptly
        // when a deadline expires while waiting on a write lock (and must also
        // refuse an already-expired control before entering inference).
        #[cfg(target_os = "linux")]
        {
            let held_lock = std::sync::RwLock::new(ResidentOrtTracker::new());
            let _held_write = held_lock.write().unwrap();
            let short_deadline = codesage_protocol::work::WorkControl::new(Some(
                std::time::Instant::now() + Duration::from_millis(20),
            ));
            let started = std::time::Instant::now();
            let err = acquire_run_guard_from(&held_lock, Some(&short_deadline))
                .err()
                .expect("expired deadline while waiting on write lock must stop");
            assert_eq!(
                err.downcast_ref::<codesage_protocol::work::WorkStopped>()
                    .map(|s| s.reason),
                Some(codesage_protocol::work::StopReason::DeadlineExceeded),
                "{err:#}"
            );
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "deadline stop took too long: {:?}",
                started.elapsed()
            );
            drop(_held_write);
            let expired_err = acquire_run_guard_from(&held_lock, Some(&short_deadline))
                .err()
                .expect("already-expired deadline must be rejected even when uncontended");
            assert_eq!(
                expired_err
                    .downcast_ref::<codesage_protocol::work::WorkStopped>()
                    .map(|s| s.reason),
                Some(codesage_protocol::work::StopReason::DeadlineExceeded),
                "{expired_err:#}"
            );

            // Cold model loads acquiring the write lock must also honor
            // WorkControl cancellation/deadline while an inference read guard is held.
            let _held_read = held_lock.read().unwrap();
            let write_deadline = codesage_protocol::work::WorkControl::new(Some(
                std::time::Instant::now() + Duration::from_millis(20),
            ));
            let write_started = std::time::Instant::now();
            let write_err = acquire_write_guard_from(&held_lock, Some(&write_deadline))
                .err()
                .expect("expired deadline while waiting on read guard must stop");
            assert_eq!(
                write_err
                    .downcast_ref::<codesage_protocol::work::WorkStopped>()
                    .map(|s| s.reason),
                Some(codesage_protocol::work::StopReason::DeadlineExceeded),
                "{write_err:#}"
            );
            assert!(
                write_started.elapsed() < Duration::from_secs(2),
                "write-lock deadline stop took too long: {:?}",
                write_started.elapsed()
            );

            // A detected post-init observation failure under an expired
            // WorkControl while a read guard is held must STILL publish poison
            // wait-free (without blocking), blocking subsequent warm pooled runs.
            let gate = ResidentOrtGate::new();
            let dylib_gate = dir.path().join("libonnxruntime_gate.so");
            fs::write(&dylib_gate, b"ORT-GATE-V1").unwrap();
            // Pre-init observation failure must stay retryable (must not poison).
            let pre_err = anyhow::anyhow!("transient pre-init read error");
            assert!(
                gate.verify_artifact(&dylib_gate, Err(&pre_err), None, ok_sync)
                    .is_err()
            );
            gate.init_or_verify(&dylib_gate, None, |_| Ok(()), ok_sync)
                .expect("pre-init failure must not poison subsequent init");

            let active_reader = gate.acquire_run_guard(None).unwrap();
            let expired_ctrl = codesage_protocol::work::WorkControl::new(Some(
                std::time::Instant::now() - Duration::from_millis(1),
            ));
            let io_err = anyhow::anyhow!("simulated read failure on resident dylib");
            let started_pub = std::time::Instant::now();
            let pub_err = gate
                .verify_artifact(&dylib_gate, Err(&io_err), Some(&expired_ctrl), ok_sync)
                .expect_err("post-init observation failure must error");
            assert!(pub_err.to_string().contains("restart"), "{pub_err:#}");
            assert!(
                started_pub.elapsed() < Duration::from_secs(1),
                "poison publication must not block on held read guard"
            );
            drop(active_reader);
            let warm_err = gate.acquire_run_guard(None).err().expect(
                "warm pooled session must be refused after cancelled failure published poison",
            );
            assert!(warm_err.to_string().contains("restart"), "{warm_err:#}");

            // Drift detected under `Ok(obs)` while a read guard is held must
            // also publish poison immediately without blocking on the reader.
            let gate2 = ResidentOrtGate::new();
            let dylib_gate2 = dir.path().join("libonnxruntime_gate2.so");
            fs::write(&dylib_gate2, b"ORT-GATE2-V1").unwrap();
            gate2
                .init_or_verify(&dylib_gate2, None, |_| Ok(()), ok_sync)
                .unwrap();
            let active_reader2 = gate2.acquire_run_guard(None).unwrap();
            fs::write(&dylib_gate2, b"ORT-GATE2-V2").unwrap();
            let drifted_obs = observe_ort_file(&dylib_gate2).unwrap();
            let drift_err = gate2
                .verify_artifact(&dylib_gate2, Ok(&drifted_obs), Some(&expired_ctrl), ok_sync)
                .expect_err("drifted observation must poison immediately");
            assert!(drift_err.to_string().contains("restart"), "{drift_err:#}");
            drop(active_reader2);
            let warm_err2 = gate2
                .acquire_run_guard(None)
                .err()
                .expect("warm pooled session must be refused after drift poison");
            assert!(warm_err2.to_string().contains("restart"), "{warm_err2:#}");

            // Drift detected under `Ok(obs)` while a concurrent WRITER holds
            // the tracker write lock and the caller's WorkControl is already
            // expired must STILL compare lock-free against the immutable loaded
            // identity and publish poison via single CAS even when a retargeted
            // symlink is restored to an untouched target (identical inode,
            // digest, size, mtime, AND ctime).
            let gate3 = ResidentOrtGate::new();
            let target_v1 = dir.path().join("libonnxruntime_gate3_v1.so");
            let target_v2 = dir.path().join("libonnxruntime_gate3_v2.so");
            let link_gate3 = dir.path().join("libonnxruntime_gate3_link.so");
            let link_tmp = dir.path().join("libonnxruntime_gate3_link.tmp");
            fs::write(&target_v1, b"ORT-GATE3-V1").unwrap();
            fs::write(&target_v2, b"ORT-GATE3-V2").unwrap();
            std::os::unix::fs::symlink(&target_v1, &link_gate3).unwrap();
            let orig_obs3 = observe_ort_file(&link_gate3).unwrap();
            gate3
                .init_or_verify(&link_gate3, None, |_| Ok(()), ok_sync)
                .unwrap();
            let active_writer = gate3.tracker.write().unwrap();
            std::os::unix::fs::symlink(&target_v2, &link_tmp).unwrap();
            fs::rename(&link_tmp, &link_gate3).unwrap();
            let drifted_obs3 = observe_ort_file(&link_gate3).unwrap();
            // Restore symlink to the untouched original target before submitting
            // the captured drift so a buggy verifier that rereads disk would see
            // identical inode, digest, size, mtime, and ctime.
            std::os::unix::fs::symlink(&target_v1, &link_tmp).unwrap();
            fs::rename(&link_tmp, &link_gate3).unwrap();
            let restored_obs3 = observe_ort_file(&link_gate3).unwrap();
            assert_eq!(restored_obs3.dev_ino, orig_obs3.dev_ino);
            assert_eq!(restored_obs3.digest, orig_obs3.digest);
            assert!(
                restored_obs3.snapshot.matches(&orig_obs3.snapshot),
                "restored symlink must match original size, mtime, and ctime"
            );
            let started_w = std::time::Instant::now();
            let drift_err3 = gate3
                .verify_artifact(&link_gate3, Ok(&drifted_obs3), Some(&expired_ctrl), ok_sync)
                .expect_err("drifted observation under held writer must poison lock-free");
            assert!(drift_err3.to_string().contains("restart"), "{drift_err3:#}");
            assert!(
                started_w.elapsed() < Duration::from_secs(1),
                "lock-free drift comparison must not block on held writer"
            );
            // Second concurrent poison publication must be wait-free and preserve
            // the first publisher's record atomically.
            gate3.publish_poison(link_gate3.clone(), "secondary-reason".to_string());
            let (_, first_reason) = gate3
                .poison
                .get()
                .expect("poison must be atomically visible");
            assert_ne!(first_reason, "secondary-reason");
            drop(active_writer);
            let warm_err3 = gate3
                .acquire_run_guard(None)
                .err()
                .expect("warm inference must stay refused even after restoring the symlink");
            assert!(warm_err3.to_string().contains("restart"), "{warm_err3:#}");
            let reinit_err3 = gate3
                .init_or_verify(&link_gate3, None, |_| Ok(()), ok_sync)
                .expect_err("subsequent init_or_verify must also observe published poison");
            assert!(
                reinit_err3.to_string().contains("restart"),
                "{reinit_err3:#}"
            );
        }

        // Restore exact original bytes + mtime onto the SAME inode: tracker MUST remain poisoned!
        fs::write(&dylib, b"ORT-RUNTIME-V1").unwrap();
        fs::File::open(&dylib)
            .unwrap()
            .set_modified(orig_mtime)
            .unwrap();
        let restored_obs = observe_ort_file(&dylib).unwrap();
        assert_eq!(restored_obs.digest, init_obs.digest);
        let still_poisoned_init = tracker
            .init_or_verify(&dylib, |_| unreachable!(), ok_resident)
            .expect_err("restoring original bytes on original inode must NOT unpoison tracker");
        assert!(
            still_poisoned_init
                .to_string()
                .contains("failed resident verification"),
            "{still_poisoned_init:#}"
        );
        let still_poisoned_verify = tracker
            .verify_observation(&dylib, &restored_obs, ok_resident)
            .expect_err("verify_observation must stay permanently poisoned until restart");
        assert!(
            still_poisoned_verify
                .to_string()
                .contains("failed resident verification"),
            "{still_poisoned_verify:#}"
        );

        // 2b. Byte-identical atomic-rename replacement (same SHA-256, different inode) must
        //     fail post-commit session verification and permanently poison the tracker.
        #[cfg(target_os = "linux")]
        {
            let tok_path = dir.path().join("tokenizer.json");
            let onnx_path = dir.path().join("model.onnx");
            let renamed_dylib = dir.path().join("libonnxruntime-rename.so");
            let replacement_tmp = dir.path().join("libonnxruntime-rename.so.new");
            fs::write(&tok_path, TEST_WORD_TOKENIZER_JSON).unwrap();
            fs::write(&onnx_path, tiny_onnx_bytes(4, false, None)).unwrap();
            fs::write(&renamed_dylib, b"ORT-BYTE-IDENTICAL").unwrap();
            fs::write(&replacement_tmp, b"ORT-BYTE-IDENTICAL").unwrap();

            let mut rename_tracker = ResidentOrtTracker::new();
            rename_tracker
                .init_or_verify(&renamed_dylib, |_| Ok(()), ok_resident)
                .unwrap();
            let mut resolve = |_req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
                Ok(ModelArtifacts {
                    tokenizer: tok_path.clone(),
                    onnx: onnx_path.clone(),
                    onnx_data: None,
                    ort_runtime: Some(renamed_dylib.clone()),
                })
            };
            let load_err = load_onnx_session_with_wiring(
                "sentence-transformers/all-MiniLM-L6-v2",
                "cpu",
                SessionWiring {
                    same_as_requested_arena: false,
                    register_execution_providers: false,
                    enforce_platform_gates: false,
                    verify_pin_digests: false,
                },
                &mut resolve,
                None::<(fn() -> Result<()>, bool)>,
                &mut |path, obs| match obs {
                    Ok(o) => rename_tracker.verify_observation(path, o, ok_resident),
                    Err(e) => rename_tracker.record_observation_failure(path, e),
                },
                &mut |_| {
                    // Replace with byte-identical file on a brand new inode right before commit!
                    fs::rename(&replacement_tmp, &renamed_dylib).unwrap();
                },
            )
            .err()
            .expect("byte-identical inode replacement during session load must be rejected");
            assert!(load_err.to_string().contains("inode"), "{load_err:#}");
            assert!(
                rename_tracker
                    .init_or_verify(&renamed_dylib, |_| unreachable!(), ok_resident)
                    .is_err(),
                "inode replacement during session load must poison tracker permanently"
            );

            // 2c. Mid-session unlink before post-commit check must also permanently poison tracker.
            let unlinked_dylib = dir.path().join("libonnxruntime-midunlink.so");
            let unlinked_backup = dir.path().join("libonnxruntime-midunlink.so.bak");
            fs::write(&unlinked_dylib, b"ORT-MID-UNLINK").unwrap();
            fs::hard_link(&unlinked_dylib, &unlinked_backup).unwrap();
            let mut unlink_session_tracker = ResidentOrtTracker::new();
            unlink_session_tracker
                .init_or_verify(&unlinked_dylib, |_| Ok(()), ok_resident)
                .unwrap();
            let mut resolve_unlinked = |_req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
                Ok(ModelArtifacts {
                    tokenizer: tok_path.clone(),
                    onnx: onnx_path.clone(),
                    onnx_data: None,
                    ort_runtime: Some(unlinked_dylib.clone()),
                })
            };
            let _ = load_onnx_session_with_wiring(
                "sentence-transformers/all-MiniLM-L6-v2",
                "cpu",
                SessionWiring {
                    same_as_requested_arena: false,
                    register_execution_providers: false,
                    enforce_platform_gates: false,
                    verify_pin_digests: false,
                },
                &mut resolve_unlinked,
                None::<(fn() -> Result<()>, bool)>,
                &mut |path, obs| match obs {
                    Ok(o) => unlink_session_tracker.verify_observation(path, o, ok_resident),
                    Err(e) => unlink_session_tracker.record_observation_failure(path, e),
                },
                &mut |_| {
                    fs::remove_file(&unlinked_dylib).unwrap();
                },
            )
            .err()
            .expect("unlinking ORT runtime during session load must fail");
            // Even restoring the exact original hardlink inode must remain rejected!
            fs::hard_link(&unlinked_backup, &unlinked_dylib).unwrap();
            let post_unlink_err = unlink_session_tracker
                .init_or_verify(&unlinked_dylib, |_| unreachable!(), ok_resident)
                .expect_err("mid-session unlink must permanently poison tracker");
            assert!(
                post_unlink_err
                    .to_string()
                    .contains("failed resident verification"),
                "{post_unlink_err:#}"
            );

            // 2d. Mid-session same-inode overwrite-and-restore (identical bytes, inode, and mtime)
            //     must be caught via ctime change and permanently poison the tracker.
            let bounced_dylib = dir.path().join("libonnxruntime-session-bounce.so");
            fs::write(&bounced_dylib, b"ORT-SESSION-BOUNCE-V1").unwrap();
            let bounced_mtime = fs::metadata(&bounced_dylib).unwrap().modified().unwrap();
            let mut bounce_session_tracker = ResidentOrtTracker::new();
            bounce_session_tracker
                .init_or_verify(&bounced_dylib, |_| Ok(()), ok_resident)
                .unwrap();
            let mut resolve_bounced = |_req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
                Ok(ModelArtifacts {
                    tokenizer: tok_path.clone(),
                    onnx: onnx_path.clone(),
                    onnx_data: None,
                    ort_runtime: Some(bounced_dylib.clone()),
                })
            };
            let bounce_session_err = load_onnx_session_with_wiring(
                "sentence-transformers/all-MiniLM-L6-v2",
                "cpu",
                SessionWiring {
                    same_as_requested_arena: false,
                    register_execution_providers: false,
                    enforce_platform_gates: false,
                    verify_pin_digests: false,
                },
                &mut resolve_bounced,
                None::<(fn() -> Result<()>, bool)>,
                &mut |path, obs| match obs {
                    Ok(o) => bounce_session_tracker.verify_observation(path, o, ok_resident),
                    Err(e) => bounce_session_tracker.record_observation_failure(path, e),
                },
                &mut |_| {
                    std::thread::sleep(std::time::Duration::from_millis(15));
                    fs::write(&bounced_dylib, b"ORT-SESSION-BOUNCE-V2").unwrap();
                    fs::write(&bounced_dylib, b"ORT-SESSION-BOUNCE-V1").unwrap();
                    fs::File::open(&bounced_dylib)
                        .unwrap()
                        .set_modified(bounced_mtime)
                        .unwrap();
                },
            )
            .err()
            .expect(
                "same-inode overwrite-and-restore during session commit must be rejected via ctime",
            );
            assert!(
                bounce_session_err.to_string().contains("changed metadata"),
                "{bounce_session_err:#}"
            );
            assert!(
                bounce_session_tracker
                    .init_or_verify(&bounced_dylib, |_| unreachable!(), ok_resident)
                    .is_err(),
                "mid-session ctime change must permanently poison tracker"
            );

            // 2e. Failed session commit (corrupt ONNX bytes) must STILL run post-commit
            //     runtime verification and permanently poison the tracker if the runtime
            //     symlink was unlinked during the failed commit, even if restored afterward.
            let bad_onnx_path = dir.path().join("corrupt.onnx");
            // Valid protobuf header with unsupported opset/empty graph so inspection passes
            // but ORT commit fails.
            fs::write(&bad_onnx_path, b"\x08\x07").unwrap();
            let fail_target = dir.path().join("libonnxruntime-fail-target.so");
            let fail_symlink = dir.path().join("libonnxruntime-fail-link.so");
            fs::write(&fail_target, b"ORT-FAIL-COMMIT").unwrap();
            std::os::unix::fs::symlink(&fail_target, &fail_symlink).unwrap();
            let mut fail_commit_tracker = ResidentOrtTracker::new();
            fail_commit_tracker
                .init_or_verify(&fail_symlink, |_| Ok(()), ok_resident)
                .unwrap();
            let mut resolve_bad_onnx = |_req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
                Ok(ModelArtifacts {
                    tokenizer: tok_path.clone(),
                    onnx: bad_onnx_path.clone(),
                    onnx_data: None,
                    ort_runtime: Some(fail_symlink.clone()),
                })
            };
            let fail_commit_err = load_onnx_session_with_wiring(
                "sentence-transformers/all-MiniLM-L6-v2",
                "cpu",
                SessionWiring {
                    same_as_requested_arena: false,
                    register_execution_providers: false,
                    enforce_platform_gates: false,
                    verify_pin_digests: false,
                },
                &mut resolve_bad_onnx,
                None::<(fn() -> Result<()>, bool)>,
                &mut |path, obs| match obs {
                    Ok(o) => fail_commit_tracker.verify_observation(path, o, ok_resident),
                    Err(e) => fail_commit_tracker.record_observation_failure(path, e),
                },
                &mut |_| {
                    fs::remove_file(&fail_symlink).unwrap();
                },
            )
            .err()
            .expect("failed session commit with unlinked ORT symlink must fail");
            assert!(
                fail_commit_err
                    .to_string()
                    .contains("reading ONNX Runtime shared library"),
                "failed commit must still run post-commit ORT observation, got: {fail_commit_err:#}"
            );
            std::os::unix::fs::symlink(&fail_target, &fail_symlink).unwrap();
            let post_restore_err = fail_commit_tracker
                .init_or_verify(&fail_symlink, |_| unreachable!(), ok_resident)
                .expect_err(
                    "restoring symlink after failed-commit drift must NOT unpoison tracker",
                );
            assert!(
                post_restore_err
                    .to_string()
                    .contains("failed resident verification"),
                "{post_restore_err:#}"
            );

            // 2f. CUDA-check failure with CPU fallback enabled must verify ORT BEFORE
            //     invoking portable fallback resolution, so unlinking the ORT symlink
            //     during `cuda_check` and restoring it inside fallback resolution cannot
            //     escape poisoning.
            let cuda_target = dir.path().join("libonnxruntime-cuda-check-target.so");
            let cuda_symlink = dir.path().join("libonnxruntime-cuda-check-link.so");
            fs::write(&cuda_target, b"ORT-CUDA-CHECK").unwrap();
            std::os::unix::fs::symlink(&cuda_target, &cuda_symlink).unwrap();
            let mut cuda_check_tracker = ResidentOrtTracker::new();
            cuda_check_tracker
                .init_or_verify(&cuda_symlink, |_| Ok(()), ok_resident)
                .unwrap();
            let fallback_resolve_calls = std::cell::Cell::new(0usize);
            let mut resolve_cuda_fallback =
                |req: ArtifactResolution<'_>| -> Result<ModelArtifacts> {
                    if req.graph == ONNX_ARTIFACT && fallback_resolve_calls.get() > 0 {
                        // Would have restored the symlink if fallback were entered!
                        let _ = std::os::unix::fs::symlink(&cuda_target, &cuda_symlink);
                    }
                    fallback_resolve_calls.set(fallback_resolve_calls.get() + 1);
                    Ok(ModelArtifacts {
                        tokenizer: tok_path.clone(),
                        onnx: onnx_path.clone(),
                        onnx_data: None,
                        ort_runtime: Some(cuda_symlink.clone()),
                    })
                };
            let cuda_symlink_for_check = cuda_symlink.clone();
            let cuda_check_err = load_onnx_session_with_wiring(
                "sentence-transformers/all-MiniLM-L6-v2",
                "cuda",
                SessionWiring {
                    same_as_requested_arena: false,
                    register_execution_providers: false,
                    enforce_platform_gates: false,
                    verify_pin_digests: false,
                },
                &mut resolve_cuda_fallback,
                Some((
                    move || {
                        fs::remove_file(&cuda_symlink_for_check).unwrap();
                        anyhow::bail!("simulated missing CUDA libraries")
                    },
                    true,
                )),
                &mut |path, obs| match obs {
                    Ok(o) => cuda_check_tracker.verify_observation(path, o, ok_resident),
                    Err(e) => cuda_check_tracker.record_observation_failure(path, e),
                },
                &mut |_| {},
            )
            .err()
            .expect("drift during cuda_check must fail before entering CPU fallback");
            assert!(
                cuda_check_err
                    .to_string()
                    .contains("reading ONNX Runtime shared library"),
                "expected post-cuda_check ORT observation error, got: {cuda_check_err:#}"
            );
            assert_eq!(
                fallback_resolve_calls.get(),
                1,
                "portable CPU fallback must never start after post-cuda_check ORT drift"
            );
            let _ = std::os::unix::fs::symlink(&cuda_target, &cuda_symlink);
            assert!(
                cuda_check_tracker
                    .init_or_verify(&cuda_symlink, |_| unreachable!(), ok_resident)
                    .is_err(),
                "post-cuda_check ORT drift must permanently poison tracker"
            );
        }

        // 3. Mid-init content swap poisons the tracker permanently.
        let dylib2 = dir.path().join("libonnxruntime2.so");
        fs::write(&dylib2, b"ORT-INIT-A").unwrap();
        let mut mid_tracker = ResidentOrtTracker::new();
        let mid_err = mid_tracker
            .init_or_verify(
                &dylib2,
                |p| {
                    fs::write(p, b"ORT-INIT-B")?;
                    Ok(())
                },
                ok_resident,
            )
            .expect_err("mid-init runtime change must fail");
        assert!(
            mid_err.to_string().contains("failed resident verification"),
            "{mid_err:#}"
        );
        let follow_err = mid_tracker
            .init_or_verify(&dylib2, |_| Ok(()), ok_resident)
            .expect_err("poisoned mid-init tracker must stay failed until restart");
        assert!(
            follow_err
                .to_string()
                .contains("failed resident verification"),
            "{follow_err:#}"
        );

        // 3b. Same-inode overwrite-and-restore (restoring identical bytes and mtime)
        //     during init MUST still fail via ctime change and poison the tracker.
        #[cfg(unix)]
        {
            let dylib_bounce = dir.path().join("libonnxruntime-bounce.so");
            fs::write(&dylib_bounce, b"ORT-BOUNCE-V1").unwrap();
            let bounce_mtime = fs::metadata(&dylib_bounce).unwrap().modified().unwrap();
            let mut bounce_tracker = ResidentOrtTracker::new();
            let bounce_err = bounce_tracker
                .init_or_verify(
                    &dylib_bounce,
                    |p| {
                        // Sleep briefly so kernel coarse/fine ctime advances on overwrite + restore.
                        std::thread::sleep(std::time::Duration::from_millis(15));
                        fs::write(p, b"ORT-BOUNCE-V2")?;
                        fs::write(p, b"ORT-BOUNCE-V1")?;
                        fs::File::open(p)?.set_modified(bounce_mtime)?;
                        Ok(())
                    },
                    ok_resident,
                )
                .expect_err("same-inode overwrite-and-restore during init must fail via ctime");
            assert!(
                bounce_err.to_string().contains("changed metadata"),
                "{bounce_err:#}"
            );
            assert!(
                bounce_tracker
                    .init_or_verify(&dylib_bounce, |_| unreachable!(), ok_resident)
                    .is_err(),
                "ctime drift during init must leave tracker poisoned"
            );
        }

        // 4. Failed post-load read (e.g. file unlinked after load succeeds) must ALSO poison
        //    the tracker so recreating the file later cannot record a replacement digest.
        let dylib3 = dir.path().join("libonnxruntime3.so");
        fs::write(&dylib3, b"ORT-UNLINK-A").unwrap();
        let mut unlink_tracker = ResidentOrtTracker::new();
        let unlink_err = unlink_tracker
            .init_or_verify(
                &dylib3,
                |p| {
                    fs::remove_file(p)?;
                    Ok(())
                },
                ok_resident,
            )
            .expect_err("post-load missing file must fail");
        assert!(
            unlink_err
                .to_string()
                .contains("failed resident verification"),
            "{unlink_err:#}"
        );
        fs::write(&dylib3, b"ORT-REPLACEMENT-B").unwrap();
        let retry_err = unlink_tracker
            .init_or_verify(
                &dylib3,
                |_| unreachable!("poisoned tracker must never retry load"),
                ok_resident,
            )
            .expect_err("poisoned tracker must reject retries even after file is recreated");
        assert!(
            retry_err
                .to_string()
                .contains("failed resident verification"),
            "{retry_err:#}"
        );

        // 5. Resident mapping mismatch (another ORT already loaded) must poison the tracker.
        let dylib4 = dir.path().join("libonnxruntime4.so");
        fs::write(&dylib4, b"ORT-PRELOADED").unwrap();
        let mut preloaded_tracker = ResidentOrtTracker::new();
        #[cfg(target_os = "linux")]
        let mismatch_resident = |_: &Path, _: FileDevIno, _: Option<&[u8]>| -> Result<Vec<u8>> {
            anyhow::bail!("resident ORT belongs to another library")
        };
        #[cfg(not(target_os = "linux"))]
        let mismatch_resident = |_: &Path| anyhow::bail!("resident ORT belongs to another library");
        let preload_err = preloaded_tracker
            .init_or_verify(&dylib4, |_| Ok(()), mismatch_resident)
            .expect_err("resident library mismatch must fail");
        assert!(
            preload_err.to_string().contains("another library"),
            "{preload_err:#}"
        );
        assert!(
            preloaded_tracker
                .init_or_verify(&dylib4, |_| unreachable!(), ok_resident)
                .is_err(),
            "resident mismatch must leave tracker poisoned"
        );

        // 6. On Linux, verify raw-byte /proc/self/maps VMA matching directly (using 32-bit-safe
        //    address literals), including unrelated non-UTF-8 path lines, trailing whitespace,
        //    procfs newline escaping (\012), live filenames literally ending in " (deleted)",
        //    tracked post-init resident pathnames, and preloaded hardlink/unlinked conflicts.
        #[cfg(target_os = "linux")]
        {
            let mut maps = Vec::new();
            maps.extend_from_slice(
                b"10000000-10000fff r--p 00000000 08:30 1 /tmp/non-utf8-\xff-lib.so\n",
            );
            maps.extend_from_slice(
                b"10001000-10005000 r--p 00000000 08:30 12345 /opt/ort/libonnxruntime.so.1.24.4\n",
            );
            maps.extend_from_slice(
                b"10006000-1000a000 r--p 00000000 08:30 99999 /opt/other/libonnxruntime.so (deleted)\n",
            );
            maps.extend_from_slice(
                b"1000b000-1000f000 r--p 00000000 08:30 77777 /tmp/live-ort.so (deleted)\n",
            );
            maps.extend_from_slice(
                b"10010000-10014000 r--p 00000000 08:30 77778 /tmp/live-ort.so (deleted) (deleted)\n",
            );
            maps.extend_from_slice(
                b"10015000-10019000 r--p 00000000 08:30 88881 /tmp/space-ort.so \n",
            );
            maps.extend_from_slice(
                b"1001a000-1001e000 r--p 00000000 08:30 88882 /tmp/nl\\012ort.so\n",
            );
            let ok_id = FileDevIno {
                major: 0x08,
                minor: 0x30,
                ino: 12345,
            };
            let recorded_ok = verify_mapped_addr_matches_inode(
                &maps,
                0x1000_2000,
                ok_id,
                Path::new("/opt/ort/libonnxruntime.so.1.24.4"),
                None,
            )
            .unwrap();
            assert_eq!(recorded_ok, b"/opt/ort/libonnxruntime.so.1.24.4");
            verify_mapped_addr_matches_inode(
                &maps,
                0x1000_2000,
                ok_id,
                Path::new("/opt/ort/libonnxruntime.so.1.24.4"),
                Some(&recorded_ok),
            )
            .unwrap();

            let wrong_ino = FileDevIno {
                major: 0x08,
                minor: 0x30,
                ino: 54321,
            };
            assert!(
                verify_mapped_addr_matches_inode(
                    &maps,
                    0x1000_2000,
                    wrong_ino,
                    Path::new("/opt/ort/libonnxruntime.so.1.24.4"),
                    None,
                )
                .is_err()
            );

            let del_id = FileDevIno {
                major: 0x08,
                minor: 0x30,
                ino: 99999,
            };
            let del_err = verify_mapped_addr_matches_inode(
                &maps,
                0x1000_7000,
                del_id,
                Path::new("/opt/other/libonnxruntime.so"),
                None,
            )
            .expect_err("deleted VMA must be rejected");
            assert!(
                del_err.to_string().contains("unlinked on disk"),
                "{del_err:#}"
            );

            // Post-init check tracks the resident pathname independently of the configured alias:
            // unlinking /opt/other/libonnxruntime.so so /proc/self/maps shows "... (deleted)"
            // fails even if expected_path is a hardlink literally named "... (deleted)".
            let alias_post_err = verify_mapped_addr_matches_inode(
                &maps,
                0x1000_7000,
                del_id,
                Path::new("/opt/other/libonnxruntime.so (deleted)"),
                Some(b"/opt/other/libonnxruntime.so"),
            )
            .expect_err("post-init check must reject unlinked resident pathname even against hardlink alias");
            assert!(
                alias_post_err.to_string().contains("unlinked on disk"),
                "{alias_post_err:#}"
            );

            // Pre-init check rejects:
            // (a) an already-mapped unlinked inode for the expected path,
            // (b) an inode already mapped under another pathname (hardlink alias),
            // (c) the expected inode already mapped at the configured path (cannot attest load-time identity),
            // (d) a DIFFERENT inode already mapped at the configured path (live or unlinked after replacement).
            let preloaded_del_err = verify_no_conflicting_preloaded_inode(
                &maps,
                del_id,
                Path::new("/opt/other/libonnxruntime.so"),
            )
            .expect_err("preloaded unlinked inode must be rejected before load");
            assert!(
                preloaded_del_err
                    .to_string()
                    .contains("already mapped as unlinked"),
                "{preloaded_del_err:#}"
            );
            let preloaded_same_err = verify_no_conflicting_preloaded_inode(
                &maps,
                ok_id,
                Path::new("/opt/ort/libonnxruntime.so.1.24.4"),
            )
            .expect_err("preloaded runtime at configured path must be rejected before load");
            assert!(
                preloaded_same_err
                    .to_string()
                    .contains("already mapped in /proc/self/maps before initialization"),
                "{preloaded_same_err:#}"
            );
            let preloaded_alias_err = verify_no_conflicting_preloaded_inode(
                &maps,
                ok_id,
                Path::new("/opt/ort/libonnxruntime.so.1.24.4 (deleted)"),
            )
            .expect_err("preloaded inode under another pathname must be rejected before load");
            assert!(
                preloaded_alias_err
                    .to_string()
                    .contains("under another pathname"),
                "{preloaded_alias_err:#}"
            );
            let replaced_new_id = FileDevIno {
                major: 0x08,
                minor: 0x30,
                ino: 99998,
            };
            let preloaded_replaced_deleted_err = verify_no_conflicting_preloaded_inode(
                &maps,
                replaced_new_id,
                Path::new("/opt/other/libonnxruntime.so"),
            )
            .expect_err(
                "different-inode deleted mapping at configured path must be rejected before load",
            );
            assert!(
                preloaded_replaced_deleted_err
                    .to_string()
                    .contains("different inode"),
                "{preloaded_replaced_deleted_err:#}"
            );
            let preloaded_replaced_live_err = verify_no_conflicting_preloaded_inode(
                &maps,
                replaced_new_id,
                Path::new("/opt/ort/libonnxruntime.so.1.24.4"),
            )
            .expect_err(
                "different-inode live mapping at configured path must be rejected before load",
            );
            assert!(
                preloaded_replaced_live_err
                    .to_string()
                    .contains("different inode"),
                "{preloaded_replaced_live_err:#}"
            );

            // A live library whose filename literally ends in " (deleted)" must be accepted
            // on cold load (preflight sees no prior mapping of its path/inode, and post-load
            // accepts the live "... (deleted)" VMA), while a preloaded mapping at that path
            // or an unlinked mapping ("... (deleted) (deleted)") must be rejected.
            let literal_id = FileDevIno {
                major: 0x08,
                minor: 0x30,
                ino: 77777,
            };
            let unrelated_maps =
                b"10000000-10000fff r--p 00000000 08:30 1 /tmp/non-utf8-\xff-lib.so\n";
            verify_no_conflicting_preloaded_inode(
                unrelated_maps,
                literal_id,
                Path::new("/tmp/live-ort.so (deleted)"),
            )
            .expect("preflight must accept cold load of live file literally named '... (deleted)'");
            let live_literal_maps =
                b"1000b000-1000f000 r--p 00000000 08:30 77777 /tmp/live-ort.so (deleted)\n";
            let preloaded_literal_err = verify_no_conflicting_preloaded_inode(
                live_literal_maps,
                literal_id,
                Path::new("/tmp/live-ort.so (deleted)"),
            )
            .expect_err(
                "preflight must reject already-mapped runtime even when filename ends in ' (deleted)'",
            );
            assert!(
                preloaded_literal_err
                    .to_string()
                    .contains("already mapped in /proc/self/maps before initialization"),
                "{preloaded_literal_err:#}"
            );
            verify_no_conflicting_preloaded_inode(
                &maps,
                literal_id,
                Path::new("/tmp/live-ort.so (deleted)"),
            )
            .expect_err(
                "preflight must reject when the configured literal '... (deleted)' inode is already mapped",
            );
            let recorded_literal = verify_mapped_addr_matches_inode(
                &maps,
                0x1000_c000,
                literal_id,
                Path::new("/tmp/live-ort.so (deleted)"),
                None,
            )
            .expect("live filename literally ending in ' (deleted)' must not be falsely rejected");
            assert_eq!(recorded_literal, b"/tmp/live-ort.so (deleted)");
            let unlinked_literal_id = FileDevIno {
                major: 0x08,
                minor: 0x30,
                ino: 77778,
            };
            let unlinked_literal_maps = b"10010000-10014000 r--p 00000000 08:30 77778 /tmp/live-ort.so (deleted) (deleted)\n";
            let unlinked_literal_preflight_err = verify_no_conflicting_preloaded_inode(
                unlinked_literal_maps,
                unlinked_literal_id,
                Path::new("/tmp/live-ort.so (deleted)"),
            )
            .expect_err("preflight must reject unlinked mapping of literal '... (deleted)' file");
            assert!(
                unlinked_literal_preflight_err
                    .to_string()
                    .contains("already mapped as unlinked"),
                "{unlinked_literal_preflight_err:#}"
            );

            // An unrelated live sibling literally named `<configured> (deleted)` with a
            // different inode on disk must NOT be mistaken for an unlinked old mapping of
            // `<configured>`, whereas an unlinked mapping (no matching live sibling inode)
            // is still rejected.
            let real_ort = dir.path().join("real-ort.so");
            let real_deleted_sibling = dir.path().join("real-ort.so (deleted)");
            fs::write(&real_ort, b"REAL-ORT").unwrap();
            fs::write(&real_deleted_sibling, b"UNRELATED-LIVE-SIBLING").unwrap();
            let real_ort_id = dev_ino_from_metadata(&fs::metadata(&real_ort).unwrap());
            let sibling_id = dev_ino_from_metadata(&fs::metadata(&real_deleted_sibling).unwrap());
            let sibling_maps = format!(
                "10020000-10024000 r--p 00000000 {:02x}:{:02x} {} {}\n",
                sibling_id.major,
                sibling_id.minor,
                sibling_id.ino,
                real_deleted_sibling.canonicalize().unwrap().display()
            );
            verify_no_conflicting_preloaded_inode(sibling_maps.as_bytes(), real_ort_id, &real_ort)
                .expect(
                    "live unrelated sibling literally named '<configured> (deleted)' must not fail preflight",
                );
            fs::remove_file(&real_deleted_sibling).unwrap();
            verify_no_conflicting_preloaded_inode(sibling_maps.as_bytes(), real_ort_id, &real_ort)
                .expect_err(
                    "once no live sibling with that inode exists, '<configured> (deleted)' must be rejected as an unlinked mapping",
                );
            let unlinked_literal_err = verify_mapped_addr_matches_inode(
                &maps,
                0x1001_1000,
                unlinked_literal_id,
                Path::new("/tmp/live-ort.so (deleted)"),
                None,
            )
            .expect_err("unlinked file literally ending in ' (deleted)' must be rejected");
            assert!(
                unlinked_literal_err
                    .to_string()
                    .contains("unlinked on disk"),
                "{unlinked_literal_err:#}"
            );
            let unlinked_literal_post_err = verify_mapped_addr_matches_inode(
                &maps,
                0x1001_1000,
                unlinked_literal_id,
                Path::new("/tmp/live-ort.so (deleted)"),
                Some(&recorded_literal),
            )
            .expect_err("post-init unlink of literal ' (deleted)' filename must be rejected");
            assert!(
                unlinked_literal_post_err
                    .to_string()
                    .contains("unlinked on disk"),
                "{unlinked_literal_post_err:#}"
            );

            // Trailing spaces in mapped pathnames are preserved, never trimmed.
            let space_id = FileDevIno {
                major: 0x08,
                minor: 0x30,
                ino: 88881,
            };
            let recorded_space = verify_mapped_addr_matches_inode(
                &maps,
                0x1001_6000,
                space_id,
                Path::new("/tmp/space-ort.so "),
                None,
            )
            .expect("exact trailing-space filename must match");
            assert_eq!(recorded_space, b"/tmp/space-ort.so ");
            assert!(
                verify_mapped_addr_matches_inode(
                    &maps,
                    0x1001_6000,
                    space_id,
                    Path::new("/tmp/space-ort.so"),
                    None,
                )
                .is_err(),
                "trailing space must not be stripped during VMA pathname comparison"
            );

            // Embedded newlines use Linux procfs \012 escaping.
            let nl_id = FileDevIno {
                major: 0x08,
                minor: 0x30,
                ino: 88882,
            };
            let recorded_nl = verify_mapped_addr_matches_inode(
                &maps,
                0x1001_b000,
                nl_id,
                Path::new("/tmp/nl\nort.so"),
                None,
            )
            .expect("procfs \\012-escaped newline pathname must match raw path with newline");
            assert_eq!(recorded_nl, b"/tmp/nl\\012ort.so");

            assert!(
                verify_mapped_addr_matches_inode(
                    &maps,
                    0x100f_f000,
                    ok_id,
                    Path::new("/opt/ort/libonnxruntime.so.1.24.4"),
                    None,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn embedder_fingerprint_stays_bound_to_load_time_digest_after_in_place_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let tok_path = dir.path().join("tokenizer.json");
        let onnx_path = dir.path().join("model.onnx");
        fs::write(&tok_path, b"tok-v1").unwrap();
        fs::write(&onnx_path, tiny_onnx_bytes(2, false, None)).unwrap();
        let artifacts = ModelArtifacts {
            tokenizer: tok_path.clone(),
            onnx: onnx_path.clone(),
            onnx_data: None,
            ort_runtime: None,
        };
        let embedder = test_support::tiny_embedder(artifacts.clone(), "cpu", "cpu:0", 4);
        let load_digest = embedder.loaded_artifact_digest().to_string();
        let cfg = EmbeddingConfig {
            model: "test-org/bound-digest".into(),
            device: "cpu".into(),
            ..EmbeddingConfig::default()
        };
        let before = embedder.fingerprint(&cfg).unwrap();
        assert_eq!(before.artifact_digest(), load_digest);

        // Mutate the on-disk ONNX bytes in place after load; session fingerprint must keep digest A.
        fs::write(&onnx_path, b"replaced-bytes-after-load").unwrap();
        let live_digest = crate::fingerprint::model_artifact_digest(&artifacts).unwrap();
        assert_ne!(live_digest, load_digest);
        let after = embedder.fingerprint(&cfg).unwrap();
        assert_eq!(after.artifact_digest(), load_digest);
    }
}
