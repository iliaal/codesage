//! Model downloads from the Hugging Face Hub, through the system's `curl`.
//!
//! `curl` does the network: TLS, proxies, redirects and range requests. This
//! module keeps the deadline, cancellation, size limits, integrity checks and
//! the cache layout that other programs share (`blobs/`, `.lock`, `.part`,
//! `snapshots/`, `refs/`).

use std::ffi::OsString;
use std::fmt;
use std::fs::{File, OpenOptions, TryLockError};
use std::hash::{BuildHasher, RandomState};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::hf_cache::{Cache, Repo};
use anyhow::{Context, Result, anyhow, bail, ensure};
use sha2::{Digest, Sha256};

const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
const USER_AGENT: &str = concat!("codesage-embed/", env!("CARGO_PKG_VERSION"));
const POLL_INTERVAL: Duration = Duration::from_millis(20);
const MAX_REDIRECTS: &str = "10";
const MAX_REPO_INFO_BYTES: u64 = 10 * 1024 * 1024;
/// No model file CodeSage loads comes near this; it stops an endless body.
const MAX_ARTIFACT_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const MAX_TEMP_ATTEMPTS: usize = 64;
/// Ubuntu 20.04 ships it.
const OLDEST_CURL: &str = "7.68";

#[derive(Debug)]
pub(crate) struct HfTimeoutError;

impl fmt::Display for HfTimeoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HuggingFace request timed out")
    }
}

impl std::error::Error for HfTimeoutError {}

/// No `curl` that can do the download: missing, or too old.
#[derive(Debug)]
pub(crate) struct CurlUnusable(String);

impl fmt::Display for CurlUnusable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CurlUnusable {}

/// The server would not continue the bytes already there.
#[derive(Debug)]
struct ResumeRefused;

impl fmt::Display for ResumeRefused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the server cannot resume this download")
    }
}

impl std::error::Error for ResumeRefused {}

/// The expected content of one pinned file.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pin<'a> {
    pub(crate) sha256: &'a str,
    pub(crate) size: u64,
}

/// The answer of `/api/models/<repo>/revision/<rev>?blobs=true`. For a model
/// without a pin, commit, sizes and SHA-256 come from here: they find broken
/// downloads, and are no protection against a dishonest server, which chooses
/// both the bytes and their hash.
#[derive(Debug, serde::Deserialize)]
pub(crate) struct RepoInfo {
    sha: String,
    pub(crate) siblings: Vec<RepoSibling>,
}

#[derive(Debug, serde::Deserialize)]
pub(crate) struct RepoSibling {
    pub(crate) rfilename: String,
    size: Option<u64>,
    lfs: Option<LfsInfo>,
}

/// Only files stored with Git LFS have a SHA-256 in the listing.
#[derive(Debug, serde::Deserialize)]
struct LfsInfo {
    sha256: String,
    size: u64,
}

#[derive(Clone)]
pub(crate) struct HfClient {
    cache: Cache,
    endpoint: String,
    token: Option<String>,
    #[cfg(test)]
    child_env: Vec<(&'static str, OsString)>,
}

impl fmt::Debug for HfClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HfClient")
            .field("cache", &self.cache)
            .finish_non_exhaustive()
    }
}

/// A held blob lock. Unlocking releases it even while another thread's fork
/// still has a copy of the descriptor; curl has been waited for by then.
struct Locked(File);

impl Drop for Locked {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// A child that is killed, if it still runs, and waited for on every path out.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl HfClient {
    pub(crate) fn from_cache(cache: Cache) -> Result<Self> {
        let var = |name: &str| {
            std::env::var(name)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let endpoint = var("HF_ENDPOINT").unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_string());
        let token = var("HF_TOKEN").or_else(|| cache.token());
        Self::with_parts(cache, endpoint, token)
    }

    pub(crate) fn with_parts(
        cache: Cache,
        endpoint: String,
        token: Option<String>,
    ) -> Result<Self> {
        let endpoint = endpoint.trim().trim_end_matches('/').to_string();
        check_endpoint(&endpoint)?;
        Ok(Self {
            cache,
            endpoint,
            token,
            #[cfg(test)]
            child_env: vec![("no_proxy", "127.0.0.1,localhost".into())],
        })
    }

    /// `filename` of `repo`, from the cache or the network. `pin` is that of the
    /// file at the full commit `repo` names.
    pub(crate) fn get(
        &self,
        repo: &Repo,
        filename: &str,
        pin: Option<Pin>,
        deadline: Instant,
    ) -> Result<PathBuf> {
        // A full commit names its snapshot itself: a stale or poisoned
        // `refs/<commit>` must not redirect it.
        let commit = if validate_commit_hash(repo.revision()).is_ok() {
            Some(repo.revision().to_string())
        } else {
            let ref_path = self.ref_path(repo);
            match std::fs::read_to_string(&ref_path) {
                Ok(commit) => {
                    validate_commit_hash(&commit).with_context(|| {
                        format!(
                            "cached HuggingFace ref {} contains invalid commit hash {commit:?}",
                            ref_path.display()
                        )
                    })?;
                    Some(commit)
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("reading cached HuggingFace ref {}", ref_path.display())
                    });
                }
            }
        };
        if let Some(commit) = commit {
            let pointer = self.pointer(repo, &commit, filename);
            if pointer.exists() {
                return Ok(pointer);
            }
        }
        self.download(repo, filename, pin, deadline)
    }

    /// `filename` from the snapshot of one exact commit, without reading any ref.
    pub(crate) fn get_at_commit(
        &self,
        repo_id: &str,
        commit: &str,
        filename: &str,
        pin: Option<Pin>,
        deadline: Instant,
    ) -> Result<PathBuf> {
        validate_commit_hash(commit)
            .with_context(|| format!("invalid snapshot commit hash {commit:?}"))?;
        let repo = Repo::with_revision(repo_id.to_string(), commit.to_string());
        self.get(&repo, filename, pin, deadline)
    }

    fn pointer(&self, repo: &Repo, commit: &str, filename: &str) -> PathBuf {
        self.cache
            .repo(repo.clone())
            .pointer_path(commit)
            .join(filename)
    }

    fn ref_path(&self, repo: &Repo) -> PathBuf {
        self.cache
            .path()
            .join(repo.folder_name())
            .join("refs")
            .join(repo.revision())
    }

    pub(crate) fn repo_info(&self, repo: &Repo, deadline: Instant) -> Result<RepoInfo> {
        check_path("repository id", &repo.url())?;
        check_path("revision", repo.revision())?;
        let url = format!("{}/api/{}?blobs=true", self.endpoint, repo.api_url());
        std::fs::create_dir_all(self.cache.path())?;
        let out = reserve_temp_sibling(&self.cache.path().join("repo-info"))
            .context("creating temporary file for HuggingFace repository info")?;
        let body = self
            .curl(&url, &out, MAX_REPO_INFO_BYTES, None, deadline)
            .and_then(|()| Ok(std::fs::read(&out)?));
        let _ = std::fs::remove_file(&out);
        let info: RepoInfo =
            serde_json::from_slice(&body?).context("parsing HuggingFace repository info JSON")?;
        validate_commit_hash(&info.sha)?;
        let requested = repo.revision();
        ensure!(
            validate_commit_hash(requested).is_err() || info.sha == requested,
            "HuggingFace returned commit {} for {} while exact commit {requested} was requested",
            info.sha,
            repo.url()
        );
        Ok(info)
    }

    fn download(
        &self,
        repo: &Repo,
        filename: &str,
        pin: Option<Pin>,
        deadline: Instant,
    ) -> Result<PathBuf> {
        check_path("repository id", &repo.url())?;
        check_path("revision", repo.revision())?;
        check_path("file name", filename)?;
        let requested = repo.revision();
        let exact = validate_commit_hash(requested).is_ok();
        let (commit, digest, size) = match pin {
            Some(pin) if exact => (
                requested.to_string(),
                Some(pin.sha256.to_string()),
                Some(pin.size),
            ),
            _ => {
                let info = self.repo_info(repo, deadline)?;
                let file = info
                    .siblings
                    .into_iter()
                    .find(|sibling| sibling.rfilename == filename)
                    .with_context(|| {
                        format!(
                            "{} has no file {filename} at commit {}",
                            repo.url(),
                            info.sha
                        )
                    })?;
                let listed_size = file.lfs.as_ref().map(|lfs| lfs.size).or(file.size);
                let listed = file.lfs.map(|lfs| lfs.sha256);
                (
                    info.sha,
                    pin.map(|pin| pin.sha256.to_string()).or(listed),
                    pin.map(|pin| pin.size).or(listed_size),
                )
            }
        };
        let size = size.with_context(|| {
            let host = host(&self.endpoint);
            format!(
                "{host} listed {filename} of {} at commit {commit} with neither a size nor a \
                 SHA-256; refusing to download an unchecked file (use an HF_ENDPOINT that \
                 returns file sizes for ?blobs=true, or fill the cache with `hf download`)",
                repo.url()
            )
        })?;
        ensure!(
            size <= MAX_ARTIFACT_BYTES,
            "{filename} of {} is listed as {size} bytes, past the {MAX_ARTIFACT_BYTES}-byte limit",
            repo.url()
        );
        // The digest becomes a file name.
        ensure!(
            digest.as_deref().is_none_or(is_sha256_hex),
            "invalid SHA-256 for {filename}"
        );

        let cache_repo = self.cache.repo(repo.clone());
        let key = digest.clone().unwrap_or_else(|| {
            let id = Sha256::digest(format!("{commit}/{filename}"));
            format!("commit-{}", hex::encode(id))
        });
        let staging = cache_repo.blob_path(&key);
        std::fs::create_dir_all(staging.parent().context("blob path has no directory")?)?;
        let lock = lock(&staging.with_extension("lock"), deadline)?;
        let cached = digest.as_deref().is_some_and(|expected| {
            // An unreadable blob counts as missing.
            staging.is_file() && hash_file(&staging, deadline).is_ok_and(|h| h == expected)
        });
        remaining(deadline)?;
        let blob = if cached {
            staging
        } else {
            let url = format!(
                "{}/{}/resolve/{commit}/{filename}",
                self.endpoint,
                repo.url()
            );
            let part = staging.with_extension("part");
            let actual = self
                .fetch(&url, &part, digest.as_deref(), size, &lock.0, deadline)
                .with_context(|| {
                    let host = host(&self.endpoint);
                    format!("downloading {filename} of {} from {host}", repo.url())
                })?;
            let blob = cache_repo.blob_path(&actual);
            remaining(deadline)?;
            std::fs::rename(&part, &blob)
                .with_context(|| format!("publishing {}", blob.display()))?;
            blob
        };
        remaining(deadline)?;
        let pointer = cache_repo.pointer_path(&commit).join(filename);
        link_snapshot(&blob, &pointer)?;
        replace(&self.ref_path(repo), |tmp| {
            write_new(tmp, commit.as_bytes())
        })?;
        ensure!(
            pointer.exists(),
            "downloaded snapshot path {} does not exist after linking",
            pointer.display()
        );
        Ok(pointer)
    }

    /// Download `url` into `part` and return the SHA-256 of the complete file.
    /// Earlier bytes are only continued when the expected digest is known,
    /// because nothing else proves that they belong to the same file.
    fn fetch(
        &self,
        url: &str,
        part: &Path,
        digest: Option<&str>,
        size: u64,
        lock: &File,
        deadline: Instant,
    ) -> Result<String> {
        if digest.is_none() {
            let _ = std::fs::remove_file(part);
        }
        // A second round only follows a resumed one that could not be used.
        loop {
            let mut have = std::fs::metadata(part).map_or(0, |m| m.len());
            if have > size {
                std::fs::remove_file(part)?;
                have = 0;
            }
            // A transfer that ended before the rename left the whole file, and
            // a range request for what follows it cannot succeed.
            if let Some(expected) = digest
                && have > 0
                && size == have
                && hash_file(part, deadline)? == expected
            {
                return Ok(expected.to_string());
            }
            let resumed = have > 0;
            match self.curl(url, part, size, Some(lock), deadline) {
                Err(err) if resumed && err.is::<ResumeRefused>() => {
                    std::fs::remove_file(part)?;
                    continue;
                }
                other => other?,
            }
            let length = std::fs::metadata(part).map_or(0, |m| m.len());
            ensure!(length >= size, "ended after {length} of {size} bytes");
            let actual = hash_file(part, deadline)?;
            if size == length && digest.is_none_or(|d| d == actual) {
                return Ok(actual);
            }
            std::fs::remove_file(part)?;
            ensure!(
                resumed,
                "failed SHA-256 verification: got {length} bytes with digest {actual}"
            );
        }
    }

    /// Run curl once, until it ends, the deadline passes, the work is cancelled
    /// or `out` grows past `limit`. Nothing from outside is in the argument list
    /// except the output path: the address and the token go through the config
    /// on stdin. With `lock`, the transfer continues `out`, and curl gets the
    /// locked file as its stdout, so the lock lasts as long as curl can write.
    fn curl(
        &self,
        url: &str,
        out: &Path,
        limit: u64,
        lock: Option<&File>,
        deadline: Instant,
    ) -> Result<()> {
        let mut config = format!("url = \"{url}\"\n");
        if let Some(token) = &self.token {
            ensure!(
                token
                    .bytes()
                    .all(|b| b.is_ascii_graphic() && b != b'"' && b != b'\\'),
                "HF_TOKEN (or the token file) holds characters that cannot be sent"
            );
            config.push_str(&format!("header = \"Authorization: Bearer {token}\"\n"));
        }
        // Written before curl starts: a write to a curl that has already exited
        // raises SIGPIPE, which the CLI leaves at its default. The size bound
        // keeps the write inside the pipe's buffer while nothing reads it.
        ensure!(config.len() <= 4096, "HF_ENDPOINT or HF_TOKEN is too long");
        let (config_in, mut config_out) = std::io::pipe()?;
        config_out.write_all(config.as_bytes())?;
        drop(config_out);
        let https = self.endpoint.to_ascii_lowercase().starts_with("https:");
        let protocols = if https { "=https" } else { "=http,https" };
        let max_time = remaining(deadline)?.as_secs() + 2;
        let program = self.find_curl()?;
        let mut command = Command::new(&program);
        command
            // `--disable` only skips `~/.curlrc` as the first argument.
            // `--no-progress-meter` is new in 7.67: an older curl, which may
            // forward `Authorization` to another host, stops before any request.
            .args([
                "--disable",
                "--no-progress-meter",
                "--silent",
                "--show-error",
            ])
            .args(["--fail", "--location", "--max-redirs", MAX_REDIRECTS])
            .args(["--proto", protocols, "--proto-redir", protocols])
            .args(["--globoff", "--no-buffer", "--user-agent", USER_AGENT])
            .args(["--max-filesize", &limit.to_string()])
            .args(["--max-time", &max_time.to_string()])
            .args(["--config", "-", "--output"])
            .arg(std::path::absolute(out)?)
            // Not the caller's directory, which is often a cloned repository.
            .current_dir("/")
            .env_remove("HF_TOKEN")
            .env_remove("HUGGING_FACE_HUB_TOKEN")
            .stdin(config_in)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        if let Some(lock) = lock {
            command
                .args(["--continue-at", "-"])
                .stdout(lock.try_clone()?);
        }
        #[cfg(test)]
        command.envs(self.child_env.iter().map(|(name, value)| (name, value)));
        die_with_parent(&mut command);
        let child = command.spawn().map_err(|err| {
            anyhow!(CurlUnusable(format!(
                "cannot start {}: {err}",
                program.display()
            )))
        })?;
        let mut child = Running(child);
        let status = loop {
            let ended = child.0.try_wait()?;
            // 63: curl stopped at `--max-filesize`. An older one ignores the
            // option when no length is declared.
            if ended.is_some_and(|status| status.code() == Some(63))
                || std::fs::metadata(out).is_ok_and(|m| m.len() > limit)
            {
                drop(child);
                let _ = std::fs::remove_file(out);
                bail!("HuggingFace response exceeded {limit}-byte limit");
            }
            if let Some(status) = ended {
                break status;
            }
            remaining(deadline)?;
            thread::sleep(POLL_INTERVAL);
        };
        let mut stderr = Vec::new();
        if let Some(pipe) = child.0.stderr.take() {
            let _ = pipe.take(4096).read_to_end(&mut stderr);
        }
        let mut stderr = String::from_utf8_lossy(&stderr).trim().to_string();
        if let Some(token) = &self.token {
            stderr = stderr.replace(token.as_str(), "***");
        }
        match status.code() {
            Some(0) => Ok(()),
            Some(28) => Err(HfTimeoutError.into()),
            // 2: curl did not accept an option.
            Some(2) => Err(CurlUnusable(format!(
                "curl is too old or cannot start ({stderr}); the oldest supported version \
                 is {OLDEST_CURL}"
            ))
            .into()),
            // 33: the server ignored the range request.
            Some(33) => Err(ResumeRefused.into()),
            // Nothing lies past the bytes there. Other HTTP errors keep them.
            Some(22) if stderr.contains("returned error: 416") => Err(ResumeRefused.into()),
            _ => bail!("curl failed ({status}): {stderr}"),
        }
    }

    /// `curl` from an absolute entry of PATH. An empty or relative entry means
    /// the working directory, which is often a cloned repository.
    fn find_curl(&self) -> Result<PathBuf> {
        let searched: Vec<PathBuf> = std::env::split_paths(&self.search_path())
            .filter(|entry| entry.is_absolute())
            .collect();
        let name = format!("curl{}", std::env::consts::EXE_SUFFIX);
        let found = searched.iter().map(|entry| entry.join(&name));
        found
            .into_iter()
            .find(|file| is_executable(file))
            .ok_or_else(|| {
                let searched = std::env::join_paths(&searched).unwrap_or_default();
                anyhow!(CurlUnusable(format!(
                    "curl was not found on PATH ({}); install curl {OLDEST_CURL} or newer",
                    searched.to_string_lossy(),
                )))
            })
    }

    fn search_path(&self) -> OsString {
        #[cfg(test)]
        if let Some((_, path)) = self.child_env.iter().rfind(|(name, _)| *name == "PATH") {
            return path.clone();
        }
        std::env::var_os("PATH").unwrap_or_default()
    }
}

fn is_executable(file: &Path) -> bool {
    std::fs::metadata(file).is_ok_and(|metadata| {
        #[cfg(unix)]
        let runnable =
            std::os::unix::fs::PermissionsExt::mode(&metadata.permissions()) & 0o111 != 0;
        #[cfg(not(unix))]
        let runnable = true;
        metadata.is_file() && runnable
    })
}

/// Kill curl when this process dies, so that it cannot go on writing into a
/// file another process takes over. Linux sends the signal when the spawning
/// *thread* ends, so curl must be waited for on the thread that started it.
#[cfg(target_os = "linux")]
fn die_with_parent(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    let parent = std::process::id();
    // SAFETY: between fork and exec only `prctl` and `getppid` run, both
    // async-signal-safe, and neither error value allocates.
    unsafe {
        command.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // The parent may have died before `prctl` took effect.
            if libc::getppid().cast_unsigned() != parent {
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            Ok(())
        });
    }
}

#[cfg(not(target_os = "linux"))]
fn die_with_parent(_: &mut Command) {}

/// The endpoint goes into curl's config and into every URL, so it must be a
/// plain http or https base address.
fn check_endpoint(endpoint: &str) -> Result<()> {
    let scheme = endpoint.split_once("://").map_or("", |(scheme, _)| scheme);
    ensure!(
        scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("http"),
        "invalid HF_ENDPOINT: only http and https URLs are allowed"
    );
    ensure!(
        !endpoint.bytes().any(|b| b.is_ascii_whitespace()
            || b.is_ascii_control()
            || matches!(b, b'"' | b'\\' | b'?' | b'#')),
        "invalid HF_ENDPOINT: whitespace, quotes, backslashes, queries and fragments are refused"
    );
    ensure!(!host(endpoint).is_empty(), "invalid HF_ENDPOINT: no host");
    Ok(())
}

/// Host and port of an endpoint, without any user name or password.
fn host(endpoint: &str) -> &str {
    let authority = endpoint.split_once("://").map_or("", |(_, rest)| rest);
    let authority = authority.split('/').next().unwrap_or_default();
    authority.rsplit('@').next().unwrap_or_default()
}

/// Repository ids, revisions and file names become parts of URLs and paths.
fn check_path(what: &str, value: &str) -> Result<()> {
    ensure!(
        value.split('/').all(|part| !matches!(part, "" | "." | "..")
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))),
        "invalid HuggingFace {what}: {value:?}"
    );
    Ok(())
}

/// A full commit hash. Abbreviated ones are refused: the Hub does not resolve them.
pub(crate) fn validate_commit_hash(commit_hash: &str) -> Result<()> {
    ensure!(
        matches!(commit_hash.len(), 40 | 64) && commit_hash.bytes().all(|b| b.is_ascii_hexdigit()),
        "not a valid 40- or 64-character hex commit hash: {commit_hash:?}"
    );
    Ok(())
}

fn is_sha256_hex(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn remaining(deadline: Instant) -> Result<Duration> {
    codesage_protocol::work::checkpoint()?;
    let left = deadline.saturating_duration_since(Instant::now());
    ensure!(!left.is_zero(), HfTimeoutError);
    Ok(left)
}

/// The lock file stays on disk: other Hugging Face clients lock the same inode.
fn lock(path: &Path, deadline: Instant) -> Result<Locked> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .with_context(|| format!("opening lock file {}", path.display()))?;
    loop {
        let left = remaining(deadline)?;
        match file.try_lock() {
            Ok(()) => return Ok(Locked(file)),
            Err(TryLockError::WouldBlock) => thread::sleep(left.min(POLL_INTERVAL)),
            Err(TryLockError::Error(err)) => {
                return Err(err).with_context(|| format!("acquiring lock {}", path.display()));
            }
        }
    }
}

fn hash_file(path: &Path, deadline: Instant) -> Result<String> {
    let mut file = File::open(path)
        .with_context(|| format!("opening {} for SHA-256 verification", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        remaining(deadline)?;
        match file.read(&mut buf)? {
            0 => return Ok(hex::encode(hasher.finalize())),
            n => hasher.update(&buf[..n]),
        }
    }
}

fn temp_sibling(path: &Path) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let next = NEXT.fetch_add(1, Ordering::Relaxed);
    let nonce = RandomState::new().hash_one(next);
    path.with_file_name(format!(".tmp-{}-{nonce:016x}-{next}", std::process::id()))
}

fn create_temp_sibling_with(
    mut next_path: impl FnMut() -> PathBuf,
    mut create: impl FnMut(&Path) -> std::io::Result<()>,
) -> std::io::Result<PathBuf> {
    for _ in 0..MAX_TEMP_ATTEMPTS {
        let tmp = next_path();
        match create(&tmp) {
            Ok(()) => return Ok(tmp),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!("could not reserve a unique temporary file after {MAX_TEMP_ATTEMPTS} attempts"),
    ))
}

fn reserve_temp_sibling(path: &Path) -> std::io::Result<PathBuf> {
    create_temp_sibling_with(
        || temp_sibling(path),
        |tmp| {
            OpenOptions::new().write(true).create_new(true).open(tmp)?;
            Ok(())
        },
    )
}

fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    if let Err(err) = file.write_all(bytes) {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(err);
    }
    Ok(())
}

/// Create a file under a unique temporary sibling name and rename it over `path`.
/// `create` must fail with `AlreadyExists` without overwriting an existing entry.
fn replace(path: &Path, create: impl FnMut(&Path) -> std::io::Result<()>) -> Result<()> {
    std::fs::create_dir_all(path.parent().context("cache path has no parent")?)?;
    let tmp = create_temp_sibling_with(|| temp_sibling(path), create)
        .with_context(|| format!("creating temporary file for {}", path.display()))?;
    let done = std::fs::rename(&tmp, path);
    if done.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    done.with_context(|| format!("publishing {}", path.display()))
}

/// Point `snapshots/<commit>/<file>` at the blob with a relative link, as every
/// Hugging Face client writes it.
fn link_snapshot(blob: &Path, pointer: &Path) -> Result<()> {
    let repo_dir = blob
        .parent()
        .and_then(Path::parent)
        .context("blob path has no repository")?;
    let depth = pointer.strip_prefix(repo_dir)?.components().count() - 1;
    let mut target: PathBuf = std::iter::repeat_n("..", depth).collect();
    target.push("blobs");
    target.push(blob.file_name().context("blob path has no name")?);
    replace(pointer, |tmp| {
        #[cfg(unix)]
        return std::os::unix::fs::symlink(&target, tmp);
        #[cfg(windows)]
        return match std::os::windows::fs::symlink_file(&target, tmp) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Err(err),
            Err(_) => {
                let mut src = File::open(blob)?;
                let mut out = OpenOptions::new().write(true).create_new(true).open(tmp)?;
                if let Err(err) = std::io::copy(&mut src, &mut out) {
                    drop(out);
                    let _ = std::fs::remove_file(tmp);
                    return Err(err);
                }
                Ok(())
            }
        };
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex};

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    const OTHER_COMMIT: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    #[derive(Clone)]
    struct Request {
        line: String,
        path: String,
        auth: Option<String>,
        range: Option<String>,
    }

    type Requests = Arc<Mutex<Vec<Request>>>;

    /// A local hub. `answer` writes the whole response to each request.
    fn serve(
        answer: impl Fn(&Request, &mut TcpStream) + Send + Sync + 'static,
    ) -> (String, Requests) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let seen = Requests::default();
        let log = Arc::clone(&seen);
        let answer = Arc::new(answer);
        thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let (log, answer) = (Arc::clone(&log), Arc::clone(&answer));
                thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut lines = Vec::new();
                    let mut line = String::new();
                    while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                        lines.push(std::mem::take(&mut line).trim_end().to_string());
                    }
                    let header = |name: &str| {
                        lines.iter().skip(1).find_map(|line| {
                            let (key, value) = line.split_once(':')?;
                            key.eq_ignore_ascii_case(name)
                                .then(|| value.trim().to_string())
                        })
                    };
                    let line = lines.first().cloned().unwrap_or_default();
                    let request = Request {
                        path: line.split(' ').nth(1).unwrap_or_default().to_string(),
                        auth: header("authorization"),
                        range: header("range"),
                        line,
                    };
                    log.lock().unwrap().push(request.clone());
                    answer(&request, &mut stream);
                });
            }
        });
        (endpoint, seen)
    }

    fn reply(stream: &mut TcpStream, status: &str, headers: &str, body: &[u8]) {
        let head = format!("HTTP/1.1 {status}\r\n{headers}Connection: close\r\n\r\n");
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(body);
    }

    fn full(stream: &mut TcpStream, body: &[u8]) {
        let length = format!("Content-Length: {}\r\n", body.len());
        reply(stream, "200 OK", &length, body);
    }

    /// Honors a range request the way the Hub's storage does.
    fn ranged(request: &Request, stream: &mut TcpStream, body: &[u8]) {
        let Some(start) = request.range.as_deref() else {
            return full(stream, body);
        };
        let start: usize = start["bytes=".len()..start.len() - 1].parse().unwrap();
        if start >= body.len() {
            // As the Hub's storage answers: curl 7.81 exits 22 only with the
            // Content-Range.
            let headers = format!(
                "Content-Range: bytes */{}\r\nContent-Length: 0\r\n",
                body.len()
            );
            return reply(stream, "416 Range Not Satisfiable", &headers, b"");
        }
        let rest = &body[start..];
        let headers = format!(
            "Content-Length: {}\r\nContent-Range: bytes {start}-{}/{}\r\n",
            rest.len(),
            body.len() - 1,
            body.len()
        );
        reply(stream, "206 Partial Content", &headers, rest);
    }

    fn sha(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    /// The pin of a file holding `body`, whose digest is `sha256`.
    fn pin<'a>(sha256: &'a str, body: &[u8]) -> Option<Pin<'a>> {
        let size = body.len() as u64;
        Some(Pin { sha256, size })
    }

    fn client(dir: &Path, endpoint: &str, token: Option<&str>) -> HfClient {
        HfClient::with_parts(
            Cache::new(dir.join("hub")),
            endpoint.to_string(),
            token.map(str::to_string),
        )
        .unwrap()
    }

    /// Put a `curl` that is this shell script first on the client's PATH.
    fn fake_curl(client: &mut HfClient, dir: &Path, script: &str) {
        let bin = dir.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        // Written by another process: a write descriptor held here while another
        // test forks would make the exec fail with ETXTBSY.
        let status = Command::new("/bin/sh")
            .args([
                "-c",
                "printf '%s\\n' \"$1\" > \"$2\" && chmod 755 \"$2\"",
                "sh",
            ])
            .arg(format!("#!/bin/sh\nPATH=/usr/bin:/bin\n{script}"))
            .arg(bin.join("curl"))
            .status()
            .unwrap();
        assert!(status.success());
        client.child_env.push(("PATH", bin.into_os_string()));
    }

    fn no_curl(client: &mut HfClient, dir: &Path) {
        client
            .child_env
            .push(("PATH", dir.join("empty").into_os_string()));
    }

    fn soon() -> Instant {
        Instant::now() + Duration::from_secs(10)
    }

    fn unlocked(path: &Path) -> bool {
        File::open(path).unwrap().try_lock().is_ok()
    }

    fn listing(commit: &str, files: &[(&str, &[u8], bool)]) -> String {
        let siblings: Vec<String> = files
            .iter()
            .map(|(name, body, lfs)| {
                let extra = if *lfs {
                    format!(
                        r#","lfs":{{"sha256":"{}","size":{},"pointerSize":1}}"#,
                        sha(body),
                        body.len()
                    )
                } else {
                    String::new()
                };
                format!(
                    r#"{{"rfilename":"{name}","size":{},"blobId":"x"{extra}}}"#,
                    body.len()
                )
            })
            .collect();
        format!(
            r#"{{"sha":"{commit}","siblings":[{}]}}"#,
            siblings.join(",")
        )
    }

    #[test]
    fn curl_gets_address_and_token_on_stdin_and_a_fixed_argument_list() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().display().to_string();
        let mut client = client(dir.path(), "https://hub.invalid/", Some("hf_secret"));
        fake_curl(
            &mut client,
            dir.path(),
            &format!(
                "printf '%s\\n' \"$@\" > '{out}/args'; env > '{out}/env'; cat > '{out}/stdin'\n\
                 held=$(readlink /proc/$$/fd/1); echo \"$held\" > '{out}/stdout'\n\
                 echo 'curl: (22) refused hf_secret' >&2; exit 22"
            ),
        );
        let digest = sha(b"graph");
        let err = client
            .get_at_commit(
                "org/name",
                COMMIT,
                "onnx/model.onnx",
                pin(&digest, b"graph"),
                soon(),
            )
            .unwrap_err();
        let message = format!("{err:#}");
        assert!(message.contains("refused ***"), "{message}");
        assert!(!message.contains("hf_secret"), "{message}");

        let read = |name: &str| std::fs::read_to_string(dir.path().join(name)).unwrap();
        let blobs = dir.path().join("hub/models--org--name/blobs");
        let args = read("args");
        let mut args: Vec<&str> = args.lines().collect();
        let max_time = args.iter().position(|a| *a == "--max-time").unwrap() + 1;
        assert!((2..=12).contains(&args[max_time].parse::<u64>().unwrap()));
        args[max_time] = "<seconds>";
        let part = blobs.join(format!("{digest}.part")).display().to_string();
        let expected = [
            "--disable",
            "--no-progress-meter",
            "--silent",
            "--show-error",
            "--fail",
            "--location",
            "--max-redirs",
            "10",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--globoff",
            "--no-buffer",
            "--user-agent",
            USER_AGENT,
            "--max-filesize",
            "5",
            "--max-time",
            "<seconds>",
            "--config",
            "-",
            "--output",
            part.as_str(),
            "--continue-at",
            "-",
        ];
        assert_eq!(args, expected);
        assert!(!read("env").contains("hf_secret"));
        assert_eq!(
            read("stdin"),
            format!(
                "url = \"https://hub.invalid/org/name/resolve/{COMMIT}/onnx/model.onnx\"\n\
                 header = \"Authorization: Bearer hf_secret\"\n"
            )
        );
        #[cfg(target_os = "linux")]
        assert_eq!(
            read("stdout").trim(),
            blobs.join(format!("{digest}.lock")).display().to_string(),
            "curl must hold the lock it writes under"
        );
    }

    #[test]
    fn the_token_follows_a_relative_redirect_but_not_one_to_another_host() {
        let (cdn, cdn_seen) = serve(|_, stream| full(stream, b"payload"));
        let elsewhere = cdn.replace("127.0.0.1", "localhost");
        let other_port = cdn.clone();
        let (hub, seen) = serve(move |request, stream| {
            let to = match request.path.as_str() {
                "/moved" => format!("{elsewhere}/cdn"),
                path if path.ends_with("/port") => format!("{other_port}/cdn"),
                path if path.ends_with("/loop") => path.to_string(),
                _ => "/moved".to_string(),
            };
            let headers = format!("Location: {to}\r\nContent-Length: 0\r\n");
            reply(stream, "307 Temporary Redirect", &headers, b"");
        });
        let dir = tempfile::tempdir().unwrap();
        let client = client(dir.path(), &hub, Some("hf_secret"));
        let digest = sha(b"payload");
        client
            .get_at_commit("org/name", COMMIT, "file", pin(&digest, b"payload"), soon())
            .unwrap();
        let auth = |seen: &Requests| {
            let seen = seen.lock().unwrap();
            seen.iter().map(|r| r.auth.clone()).collect::<Vec<_>>()
        };
        let bearer = Some("Bearer hf_secret".to_string());
        assert_eq!(auth(&seen), [bearer.clone(), bearer]);
        assert_eq!(auth(&cdn_seen), [None]);
        client
            .get_at_commit("org/name", COMMIT, "port", pin(&sha(b"x"), b"x"), soon())
            .unwrap_err();
        assert_eq!(auth(&cdn_seen), [None, None], "another port, no token");
        seen.lock().unwrap().clear();

        // Another digest: the blob of the first one would be linked without curl.
        let err = client
            .get_at_commit(
                "org/name",
                COMMIT,
                "loop",
                pin(&sha(b"other"), b"other"),
                soon(),
            )
            .unwrap_err();
        assert!(format!("{err:#}").contains("(47)"), "{err:#}");
        assert_eq!(seen.lock().unwrap().len(), 11);
    }

    #[test]
    fn a_pinned_download_fills_the_hub_layout_and_is_then_served_without_curl() {
        let body = b"pinned-graph-bytes";
        let (hub, seen) = serve(|_, stream| full(stream, b"pinned-graph-bytes"));
        let dir = tempfile::tempdir().unwrap();
        let mut client = client(dir.path(), &hub, None);
        let digest = sha(body);
        let get = |client: &HfClient| {
            let pin = pin(&digest, body);
            client.get_at_commit("org/name", COMMIT, "onnx/model.onnx", pin, soon())
        };
        let path = get(&client).unwrap();

        let repo = dir.path().join("hub/models--org--name");
        assert_eq!(
            path,
            repo.join(format!("snapshots/{COMMIT}/onnx/model.onnx"))
        );
        assert_eq!(std::fs::read(&path).unwrap(), body);
        assert_eq!(
            std::fs::read_link(&path).unwrap(),
            PathBuf::from(format!("../../../blobs/{digest}"))
        );
        assert_eq!(
            std::fs::read_to_string(repo.join("refs").join(COMMIT)).unwrap(),
            COMMIT
        );
        assert!(!repo.join(format!("blobs/{digest}.part")).exists());
        // The ref was published by rename and left no temporary file.
        assert_eq!(std::fs::read_dir(repo.join("refs")).unwrap().count(), 1);
        assert!(unlocked(&repo.join(format!("blobs/{digest}.lock"))));
        let requests: Vec<String> = seen
            .lock()
            .unwrap()
            .iter()
            .map(|r| r.path.clone())
            .collect();
        assert_eq!(
            requests,
            [format!("/org/name/resolve/{COMMIT}/onnx/model.onnx")]
        );

        no_curl(&mut client, dir.path());
        assert_eq!(get(&client).unwrap(), path);
        // A verified blob whose link is gone needs no transfer either.
        std::fs::remove_file(&path).unwrap();
        assert_eq!(get(&client).unwrap(), path);

        // `hf download --revision <commit>` names small blobs by their git hash
        // and writes no ref.
        let other = dir.path().join("hub/models--org--by-hf");
        std::fs::create_dir_all(other.join("blobs")).unwrap();
        std::fs::create_dir_all(other.join(format!("snapshots/{COMMIT}"))).unwrap();
        std::fs::write(other.join("blobs").join(OTHER_COMMIT), body).unwrap();
        let linked = other.join(format!("snapshots/{COMMIT}/tokenizer.json"));
        std::os::unix::fs::symlink(format!("../../blobs/{OTHER_COMMIT}"), &linked).unwrap();
        let found = client
            .get_at_commit(
                "org/by-hf",
                COMMIT,
                "tokenizer.json",
                pin(&digest, body),
                soon(),
            )
            .unwrap();
        assert_eq!(found, linked);
    }

    #[test]
    fn an_unpinned_download_takes_commit_size_and_hash_from_the_file_list() {
        let (hub, seen) = serve(|request, stream| {
            let newer = request.path.contains(OTHER_COMMIT);
            let commit = if newer { OTHER_COMMIT } else { COMMIT };
            let tok: &[u8] = if newer { b"tok2" } else { b"tok" };
            let files = [
                ("model.onnx", &b"graph"[..], true),
                ("tokenizer.json", tok, false),
            ];
            match request.path.as_str() {
                path if path.starts_with("/api/") => {
                    full(stream, listing(commit, &files).as_bytes());
                }
                path if path.ends_with("model.onnx") => full(stream, b"graph"),
                _ => full(stream, tok),
            }
        });
        let dir = tempfile::tempdir().unwrap();
        let client = client(dir.path(), &hub, None);
        let repo = Repo::model("org/name".to_string());
        let tokenizer = client.get(&repo, "tokenizer.json", None, soon()).unwrap();
        assert_eq!(std::fs::read(&tokenizer).unwrap(), b"tok");
        let root = dir.path().join("hub/models--org--name");
        assert_eq!(
            std::fs::read_to_string(root.join("refs/main")).unwrap(),
            COMMIT
        );
        assert!(root.join("blobs").join(sha(b"tok")).is_file());
        assert_eq!(
            seen.lock().unwrap()[0].path,
            "/api/models/org/name/revision/main?blobs=true"
        );
        let count = seen.lock().unwrap().len();
        assert_eq!(
            client.get(&repo, "tokenizer.json", None, soon()).unwrap(),
            tokenizer
        );
        assert_eq!(seen.lock().unwrap().len(), count);

        let graph = client
            .get_at_commit("org/name", COMMIT, "model.onnx", None, soon())
            .unwrap();
        assert!(graph.ends_with(format!("snapshots/{COMMIT}/model.onnx")));
        // Another commit with other content leaves the first snapshot alone.
        let newer = client
            .get_at_commit("org/name", OTHER_COMMIT, "tokenizer.json", None, soon())
            .unwrap();
        assert_eq!(std::fs::read(newer).unwrap(), b"tok2");
        assert_eq!(std::fs::read(&tokenizer).unwrap(), b"tok");

        let err = client.get(&repo, "absent.json", None, soon()).unwrap_err();
        assert!(
            err.to_string().contains("has no file absent.json"),
            "{err:#}"
        );
    }

    #[test]
    fn an_unpinned_listing_without_size_or_digest_is_refused() {
        let (hub, seen) = serve(|request, stream| match request.path.as_str() {
            path if path.starts_with("/api/") => {
                let body = format!(
                    r#"{{"sha":"{COMMIT}","siblings":[{{"rfilename":"tokenizer.json"}}]}}"#
                );
                full(stream, body.as_bytes());
            }
            // Close-delimited truncated body: without a size or digest, curl would accept it.
            _ => reply(stream, "200 OK", "", b"trunc"),
        });
        let dir = tempfile::tempdir().unwrap();
        let client = client(dir.path(), &hub, None);
        let repo = Repo::model("org/name".to_string());
        let err = client
            .get(&repo, "tokenizer.json", None, soon())
            .unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("tokenizer.json")
                && message.contains(host(&hub))
                && message.contains("hf download"),
            "{message}"
        );
        let root = dir.path().join("hub/models--org--name");
        assert!(!root.join("blobs").exists());
        assert!(!root.join("snapshots").exists());
        assert!(!root.join("refs").exists());
        assert_eq!(seen.lock().unwrap().len(), 1);

        let digest = sha(b"trunc");
        let path = client
            .get_at_commit(
                "org/name",
                COMMIT,
                "tokenizer.json",
                pin(&digest, b"trunc"),
                soon(),
            )
            .unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"trunc");
    }

    #[test]
    fn repo_info_rejects_a_listing_for_another_commit() {
        let (hub, _) = serve(|_, stream| {
            let files: &[(&str, &[u8], bool)] = &[("onnx/model.onnx", b"bytes", true)];
            full(stream, listing(OTHER_COMMIT, files).as_bytes());
        });
        let dir = tempfile::tempdir().unwrap();
        let client = client(dir.path(), &hub, None);
        let exact = Repo::with_revision("org/name".to_string(), COMMIT.to_string());
        let err = client.repo_info(&exact, soon()).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains(COMMIT) && message.contains(OTHER_COMMIT),
            "{err:#}"
        );

        let branch = Repo::model("org/name".to_string());
        assert_eq!(client.repo_info(&branch, soon()).unwrap().sha, OTHER_COMMIT);
        let matching = Repo::with_revision("org/name".to_string(), OTHER_COMMIT.to_string());
        assert_eq!(
            client.repo_info(&matching, soon()).unwrap().sha,
            OTHER_COMMIT
        );
    }

    #[test]
    fn a_server_answering_for_another_commit_publishes_nothing() {
        let (hub, _) = serve(|_, stream| {
            let files: &[(&str, &[u8], bool)] = &[("onnx/model.onnx", b"bytes", true)];
            full(stream, listing(OTHER_COMMIT, files).as_bytes());
        });
        let dir = tempfile::tempdir().unwrap();
        let mut client = client(dir.path(), &hub, None);
        let err = client
            .get_at_commit("org/name", COMMIT, "onnx/model.onnx", None, soon())
            .unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains(COMMIT) && message.contains(OTHER_COMMIT),
            "{err:#}"
        );
        let root = dir.path().join("hub/models--org--name");
        assert!(!root.join("snapshots").join(OTHER_COMMIT).exists());
        assert!(!root.join("refs").join(COMMIT).exists());

        // A poisoned `refs/<commit>` never redirects an exact commit lookup.
        for (commit, body) in [(COMMIT, "tok-a"), (OTHER_COMMIT, "tok-b")] {
            std::fs::create_dir_all(root.join("snapshots").join(commit)).unwrap();
            std::fs::write(
                root.join("snapshots").join(commit).join("tokenizer.json"),
                body,
            )
            .unwrap();
        }
        std::fs::create_dir_all(root.join("refs")).unwrap();
        std::fs::write(root.join("refs").join(COMMIT), OTHER_COMMIT).unwrap();
        no_curl(&mut client, dir.path());
        let exact = Repo::with_revision("org/name".to_string(), COMMIT.to_string());
        let path = client.get(&exact, "tokenizer.json", None, soon()).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"tok-a");
    }

    #[test]
    fn an_interrupted_download_resumes_and_keeps_the_lock_inode() {
        use std::os::unix::fs::MetadataExt;
        const BODY: &[u8] = b"0123456789abcdef-second-half-of-resumable-payload";
        let (hub, seen) = serve(|request, stream| {
            if request.range.is_some() {
                return ranged(request, stream, BODY);
            }
            let length = format!("Content-Length: {}\r\n", BODY.len());
            reply(stream, "200 OK", &length, &BODY[..16]);
        });
        let dir = tempfile::tempdir().unwrap();
        let client = client(dir.path(), &hub, None);
        let digest = sha(BODY);
        let get = || client.get_at_commit("org/name", COMMIT, "file", pin(&digest, BODY), soon());
        get().expect_err("a truncated transfer must fail");

        let blobs = dir.path().join("hub/models--org--name/blobs");
        let part = blobs.join(format!("{digest}.part"));
        let lock = blobs.join(format!("{digest}.lock"));
        assert_eq!(std::fs::read(&part).unwrap(), &BODY[..16]);
        let inode = std::fs::metadata(&lock).unwrap().ino();

        assert_eq!(std::fs::read(get().unwrap()).unwrap(), BODY);
        assert!(!part.exists());
        assert_eq!(std::fs::metadata(&lock).unwrap().ino(), inode);
        let ranges: Vec<_> = seen
            .lock()
            .unwrap()
            .iter()
            .map(|r| r.range.clone())
            .collect();
        assert_eq!(ranges, [None, Some("bytes=16-".to_string())]);
    }

    #[test]
    fn old_bytes_that_cannot_be_continued_are_downloaded_again() {
        const BODY: &[u8] = b"clean-authoritative-payload-bytes";
        let (hub, seen) = serve(|request, stream| match request.path.as_str() {
            path if path.starts_with("/api/") => {
                let files: &[(&str, &[u8], bool)] =
                    &[("listed", BODY, true), ("plain", BODY, false)];
                full(stream, listing(COMMIT, files).as_bytes());
            }
            path if path.ends_with("/norange") => full(stream, BODY),
            path if path.ends_with("/busy") => {
                reply(
                    stream,
                    "503 Service Unavailable",
                    "Content-Length: 0\r\n",
                    b"",
                );
            }
            _ => ranged(request, stream, BODY),
        });
        let dir = tempfile::tempdir().unwrap();
        let client = client(dir.path(), &hub, None);
        let digest = sha(BODY);
        let long = [BODY, b"trailing"].concat();
        let some = |n: usize| Some(format!("bytes={n}-"));
        type Case<'a> = (&'a str, bool, &'a [u8], Vec<Option<String>>);
        let cases: [Case; 7] = [
            // The server ignores the range.
            ("norange", true, b"01234", vec![some(5), None]),
            // The old bytes belong to something else.
            ("corrupt", true, b"XXXXX", vec![some(5), None]),
            // Complete but never renamed: published without a request.
            ("complete", true, BODY, vec![]),
            // Longer than the pinned size: dropped before asking.
            ("overlong", true, &long, vec![None]),
            // A full-size part that is wrong: the server answers 416.
            (
                "full",
                true,
                &[b'X'; BODY.len()],
                vec![some(BODY.len()), None],
            ),
            // Longer than the listed size: dropped before asking.
            ("listed", false, &long, vec![None]),
            // Without a digest nothing is ever continued.
            ("plain", false, b"BADPREFX", vec![None]),
        ];
        for (name, pinned, old, ranges) in cases {
            let repo = format!("org/{name}");
            let blobs = dir.path().join(format!("hub/models--org--{name}/blobs"));
            std::fs::create_dir_all(&blobs).unwrap();
            let key = if name == "plain" {
                format!("commit-{}", sha(format!("{COMMIT}/{name}").as_bytes()))
            } else {
                digest.clone()
            };
            let part = blobs.join(format!("{key}.part"));
            std::fs::write(&part, old).unwrap();
            seen.lock().unwrap().clear();
            let pin = pin(&digest, BODY).filter(|_| pinned);
            let path = client
                .get_at_commit(&repo, COMMIT, name, pin, soon())
                .unwrap();
            assert_eq!(std::fs::read(path).unwrap(), BODY, "{name}");
            assert!(!part.exists(), "{name}");
            let seen: Vec<_> = seen
                .lock()
                .unwrap()
                .iter()
                .filter(|r| !r.path.starts_with("/api/"))
                .map(|r| r.range.clone())
                .collect();
            assert_eq!(seen, ranges, "{name}");
        }

        // Any other refusal keeps the bytes for the next try.
        let blobs = dir.path().join("hub/models--org--busy/blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let part = blobs.join(format!("{digest}.part"));
        std::fs::write(&part, b"01234").unwrap();
        let err = client
            .get_at_commit("org/busy", COMMIT, "busy", pin(&digest, BODY), soon())
            .unwrap_err();
        assert!(format!("{err:#}").contains("503"), "{err:#}");
        assert_eq!(std::fs::read(&part).unwrap(), b"01234");
    }

    #[test]
    fn wrong_bytes_are_never_published() {
        let (hub, _) = serve(|_, stream| full(stream, b"bad pinned graph"));
        let dir = tempfile::tempdir().unwrap();
        let client = client(dir.path(), &hub, None);
        let digest = sha(b"the pinned graph");
        let pin = pin(&digest, b"the pinned graph");
        let err = client
            .get_at_commit("org/name", COMMIT, "file", pin, soon())
            .unwrap_err();
        assert!(format!("{err:#}").contains("SHA-256"), "{err:#}");
        let root = dir.path().join("hub/models--org--name");
        let left: Vec<_> = std::fs::read_dir(root.join("blobs"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(left, [OsString::from(format!("{digest}.lock"))]);
        assert!(!root.join("snapshots").exists() && !root.join("refs").exists());
    }

    #[test]
    fn a_body_past_the_size_limit_stops_curl() {
        let (hub, _) = serve(|request, stream| {
            if request.path.ends_with("declared") {
                return reply(stream, "200 OK", "Content-Length: 2000000\r\n", b"");
            }
            reply(stream, "200 OK", "", b"");
            while stream.write_all(&[0; 4096]).is_ok() {
                thread::sleep(Duration::from_millis(1));
            }
        });
        let dir = tempfile::tempdir().unwrap();
        let mut client = client(dir.path(), &hub, None);
        let digest = sha(b"x");
        let part = dir
            .path()
            .join(format!("hub/models--org--name/blobs/{digest}.part"));
        for name in ["endless", "declared", "stopped by a newer curl"] {
            if name.starts_with("stopped") {
                let script = "while [ \"$1\" != --output ]; do shift; done\n\
                              head -c 65536 /dev/zero > \"$2\"; exit 63";
                fake_curl(&mut client, dir.path(), script);
            }
            let err = client
                .get_at_commit(
                    "org/name",
                    COMMIT,
                    name.split(' ').next().unwrap(),
                    pin(&digest, &[0; 1 << 16]),
                    soon(),
                )
                .unwrap_err();
            let err = format!("{err:#}");
            assert!(err.contains("exceeded 65536-byte limit"), "{name}: {err}");
            assert!(!part.exists(), "{name}");
        }
    }

    #[test]
    fn the_deadline_covers_the_lock_and_leaves_no_curl_behind() {
        let dir = tempfile::tempdir().unwrap();
        let pid = dir.path().join("pid");
        let mut client = client(dir.path(), "http://127.0.0.1:1", None);
        fake_curl(
            &mut client,
            dir.path(),
            &format!("echo $$ > '{}'; exec sleep 30", pid.display()),
        );
        let digest = sha(b"x");
        let get = |wait| {
            let deadline = Instant::now() + Duration::from_millis(wait);
            client.get_at_commit("org/name", COMMIT, "file", pin(&digest, b"x"), deadline)
        };
        let blobs = dir.path().join("hub/models--org--name/blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let held = File::create(blobs.join(format!("{digest}.lock"))).unwrap();
        held.try_lock().unwrap();
        let err = get(200).expect_err("another process holds the lock");
        assert!(err.is::<HfTimeoutError>(), "{err:#}");
        assert!(!pid.exists(), "curl must not start without the lock");
        drop(held);

        let part = blobs.join(format!("{digest}.part"));
        std::fs::write(&part, b"x").unwrap();
        let control = codesage_protocol::work::WorkControl::new(None);
        control.cancel(codesage_protocol::work::StopReason::ClientCancelled);
        let err = {
            let _scope = control.enter();
            get(5_000).expect_err("cancelled work must not publish a complete part")
        };
        assert!(err.is::<codesage_protocol::work::WorkStopped>(), "{err:#}");
        let err = get(0).expect_err("nor may an expired deadline");
        assert!(err.is::<HfTimeoutError>(), "{err:#}");
        assert!(part.exists() && !blobs.join(&digest).exists() && !pid.exists());
        std::fs::remove_file(&part).unwrap();

        let err = get(500).expect_err("curl never answers");
        assert!(err.chain().any(|c| c.is::<HfTimeoutError>()), "{err:#}");
        let pid = std::fs::read_to_string(pid).unwrap();
        let alive = Command::new("sh")
            .args(["-c", "kill -0 \"$0\"", pid.trim()])
            .stderr(Stdio::null())
            .status()
            .unwrap();
        assert!(!alive.success(), "curl must be killed and waited for");
        assert!(unlocked(&blobs.join(format!("{digest}.lock"))));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn kill_9_ends_curl_and_frees_the_lock() {
        const CHILD: &str = "CODESAGE_TEST_KILL_DIR";
        let digest = sha(b"never complete");
        if let Ok(dir) = std::env::var(CHILD) {
            let endpoint = std::env::var("CODESAGE_TEST_KILL_ENDPOINT").unwrap();
            let _ = client(Path::new(&dir), &endpoint, None).get_at_commit(
                "org/name",
                COMMIT,
                "file",
                Some(Pin {
                    sha256: &digest,
                    size: 1_000_000,
                }),
                Instant::now() + Duration::from_secs(30),
            );
            return;
        }
        let (closed_tx, closed) = std::sync::mpsc::channel();
        let closed_tx = Mutex::new(closed_tx);
        let (hub, _) = serve(move |_, stream| {
            reply(stream, "200 OK", "Content-Length: 1000000\r\n", b"");
            while stream.write_all(b"slow").is_ok() {
                thread::sleep(Duration::from_millis(10));
            }
            let _ = closed_tx.lock().unwrap().send(());
        });
        let dir = tempfile::tempdir().unwrap();
        let mut codesage = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hf_client::tests::kill_9_ends_curl_and_frees_the_lock",
            ])
            .env(CHILD, dir.path())
            .env("CODESAGE_TEST_KILL_ENDPOINT", &hub)
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let blobs = dir.path().join("hub/models--org--name/blobs");
        let part = blobs.join(format!("{digest}.part"));
        let until = Instant::now() + Duration::from_secs(8);
        while std::fs::metadata(&part).map_or(0, |m| m.len()) == 0 {
            assert!(Instant::now() < until, "the download never started");
            thread::sleep(Duration::from_millis(10));
        }
        let lock = blobs.join(format!("{digest}.lock"));
        assert!(!unlocked(&lock));
        codesage.kill().unwrap();
        codesage.wait().unwrap();
        // The server sees curl's connection close.
        closed
            .recv_timeout(Duration::from_secs(5))
            .expect("curl outlived its parent");
        let size = std::fs::metadata(&part).unwrap().len();
        thread::sleep(Duration::from_millis(100));
        assert_eq!(std::fs::metadata(&part).unwrap().len(), size);
        // curl held the lock, so this also shows that it is gone.
        assert!(unlocked(&lock));
    }

    #[test]
    fn curl_comes_from_an_absolute_path_entry_and_writes_to_an_absolute_path() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().display().to_string();
        // A name for the temporary directory relative to this process's one, as
        // "." or "bin" in PATH and a relative HF_HOME are.
        let up = "../".repeat(std::env::current_dir().unwrap().components().count() - 1);
        let relative = |path: PathBuf| format!("{up}{}", path.strip_prefix("/").unwrap().display());
        let mut client = client(dir.path(), "http://127.0.0.1:1", None);
        fake_curl(
            &mut client,
            &dir.path().join("planted"),
            &format!("touch '{out}/planted-ran'; exit 1"),
        );
        fake_curl(
            &mut client,
            dir.path(),
            &format!(
                "pwd > '{out}/cwd'; while [ \"$1\" != --output ]; do shift; done\n\
                 echo \"$2\" > '{out}/output'; printf graph > \"$2\""
            ),
        );
        let planted = relative(dir.path().join("planted/bin"));
        let path = format!("{planted}::.:{out}/bin");
        client.child_env.push(("PATH", path.into()));
        client.cache = Cache::new(relative(dir.path().join("hub")).into());
        let digest = sha(b"graph");
        let file = client
            .get_at_commit("org/name", COMMIT, "file", pin(&digest, b"graph"), soon())
            .unwrap();
        assert!(file.is_relative());
        assert_eq!(std::fs::read(file).unwrap(), b"graph");
        assert!(!dir.path().join("planted-ran").exists());
        let read = |name: &str| std::fs::read_to_string(dir.path().join(name)).unwrap();
        assert_eq!(read("cwd").trim(), "/");
        assert!(read("output").starts_with('/'), "{}", read("output"));
    }

    #[test]
    fn a_missing_or_old_curl_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let digest = sha(b"x");
        let get = |client: &HfClient| {
            client
                .get_at_commit("org/name", COMMIT, "file", pin(&digest, b"x"), soon())
                .unwrap_err()
        };
        let mut missing = client(dir.path(), "https://hub.invalid", None);
        no_curl(&mut missing, dir.path());
        let err = get(&missing);
        assert!(err.chain().any(|c| c.is::<CurlUnusable>()), "{err:#}");
        let searched = dir.path().join("empty").display().to_string();
        assert!(format!("{err:#}").contains(&searched), "{err:#}");

        let mut old = client(dir.path(), "https://hub.invalid", None);
        fake_curl(
            &mut old,
            dir.path(),
            "echo 'curl: option --no-progress-meter: is unknown' >&2; exit 2",
        );
        let err = get(&old);
        assert!(err.chain().any(|c| c.is::<CurlUnusable>()), "{err:#}");
        assert!(format!("{err:#}").contains("7.68"), "{err:#}");
    }

    #[test]
    fn proxy_variables_are_left_to_curl() {
        let (proxy, seen) = serve(|_, stream| full(stream, b"through the proxy"));
        let dir = tempfile::tempdir().unwrap();
        let mut client = client(dir.path(), "http://hub.invalid", None);
        client.child_env.push(("http_proxy", proxy.into()));
        let digest = sha(b"through the proxy");
        let pin = pin(&digest, b"through the proxy");
        client
            .get_at_commit("org/name", COMMIT, "file", pin, soon())
            .unwrap();
        assert_eq!(
            seen.lock().unwrap()[0].line,
            format!("GET http://hub.invalid/org/name/resolve/{COMMIT}/file HTTP/1.1")
        );
    }

    #[test]
    fn values_that_could_change_the_request_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        for endpoint in [
            "",
            "hub.invalid",
            "file:///etc",
            "https://",
            "https://user@",
            "https://hub.invalid/\"\noutput = \"x",
            "https://hub.invalid/a b",
            "https://hub.invalid/?q=",
        ] {
            let cache = Cache::new(dir.path().join("hub"));
            assert!(
                HfClient::with_parts(cache, endpoint.to_string(), None).is_err(),
                "{endpoint:?}"
            );
        }
        let mut client = client(dir.path(), "https://hub.invalid", None);
        no_curl(&mut client, dir.path());
        for (repo, file) in [
            ("../name", "file"),
            ("org/name?x", "file"),
            ("-o /tmp/x", "file"),
            ("org/name", "../../file"),
            ("org/name", "a\"\nb"),
            ("org//name", "file"),
        ] {
            let err = client
                .get(&Repo::model(repo.to_string()), file, None, soon())
                .unwrap_err();
            assert!(err.to_string().contains("invalid HuggingFace"), "{err:#}");
        }
        for bad in [
            "",
            ".",
            "..",
            "rev-a",
            "fixture",
            "123456",
            "a/b",
            "a\\b",
            "aaaaaaa\n",
        ] {
            let err = client
                .get_at_commit("org/name", bad, "file", None, soon())
                .unwrap_err();
            assert!(
                err.to_string().contains("invalid snapshot commit hash"),
                "{err:#}"
            );
        }
        client.token = Some("hf_a\"\nurl = \"x".to_string());
        let err = client
            .get_at_commit("org/name", COMMIT, "file", pin(&sha(b"x"), b"x"), soon())
            .unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("HF_TOKEN") && !message.contains("hf_a"),
            "{message}"
        );
    }

    #[test]
    fn malformed_file_lists_are_refused() {
        let sha = format!(r#""sha":"{COMMIT}""#);
        let mut malformed = vec!["{}".to_string(), "[]".to_string(), "[[]]".to_string()];
        malformed.extend(
            [
                r#""siblings": null"#,
                r#""siblings": [["onnx/model.onnx"]]"#,
                r#""siblings": [{}]"#,
                r#""siblings": [{"rfilename": 123}]"#,
                r#""siblings": [{"rfilename": "a"}], "siblings": []"#,
                r#""siblings": [{"rfilename": "a", "rfilename": "b"}]"#,
            ]
            .map(|siblings| format!("{{{sha},{siblings}}}")),
        );
        malformed.push(r#"{"siblings": []}"#.to_string());
        for body in malformed {
            assert!(serde_json::from_str::<RepoInfo>(&body).is_err(), "{body}");
        }
        let body = format!(r#"{{"id":"x",{sha},"siblings":[{{"rfilename":"a","size":4}}]}}"#);
        let info: RepoInfo = serde_json::from_str(&body).unwrap();
        assert_eq!(info.siblings[0].rfilename, "a");
    }

    #[test]
    fn malformed_cached_refs_are_refused_before_any_path_or_request() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("hub/models--org--name");
        std::fs::create_dir_all(root.join(format!("snapshots/{COMMIT}"))).unwrap();
        std::fs::write(
            root.join(format!("snapshots/{COMMIT}/tokenizer.json")),
            b"tok",
        )
        .unwrap();
        std::fs::create_dir_all(root.join("refs")).unwrap();
        let mut client = client(dir.path(), "http://127.0.0.1:1", None);
        no_curl(&mut client, dir.path());
        let repo = Repo::model("org/name".to_string());
        for bad in [
            format!("{COMMIT}/"),
            format!("./{COMMIT}"),
            format!("{COMMIT}\n"),
            "abcdef0".to_string(),
            "nested/sub".to_string(),
            "rev-a".to_string(),
            "123456".to_string(),
        ] {
            std::fs::write(root.join("refs/main"), &bad).unwrap();
            let err = client
                .get(&repo, "tokenizer.json", None, soon())
                .unwrap_err();
            assert!(
                err.to_string().contains("invalid commit hash"),
                "{bad:?}: {err:#}"
            );
        }
        std::fs::write(root.join("refs/main"), COMMIT).unwrap();
        client.get(&repo, "tokenizer.json", None, soon()).unwrap();
    }

    #[test]
    fn stale_links_and_unreadable_blobs_are_replaced() {
        use std::os::unix::fs::PermissionsExt;
        const BODY: &[u8] = b"verified-content-addressed-blob-bytes";
        let (hub, _) = serve(|_, stream| full(stream, BODY));
        let dir = tempfile::tempdir().unwrap();
        let client = client(dir.path(), &hub, None);
        let digest = sha(BODY);
        let root = dir.path().join("hub/models--org--name");
        let blobs = root.join("blobs");
        let snapshot = root.join(format!("snapshots/{COMMIT}"));
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(blobs.join("legacy"), b"STALE").unwrap();
        std::fs::write(blobs.join(&digest), b"unreadable").unwrap();
        let locked = std::fs::Permissions::from_mode(0o000);
        std::fs::set_permissions(blobs.join(&digest), locked).unwrap();
        // `get_at_commit` trusts a link that resolves, so go past it as
        // eviction after a failed verification does.
        let pointer = snapshot.join("file");
        std::os::unix::fs::symlink("../../blobs/does-not-exist", &pointer).unwrap();
        let out = client
            .get_at_commit("org/name", COMMIT, "file", pin(&digest, BODY), soon())
            .unwrap();
        assert_eq!(out, pointer);
        assert_eq!(std::fs::read(&out).unwrap(), BODY);
        assert_eq!(
            std::fs::read_link(&out).unwrap().as_os_str(),
            std::ffi::OsStr::new(&format!("../../blobs/{digest}"))
        );
        // Links that resolve, to stale bytes or with a `.` segment.
        let exact = Repo::with_revision("org/name".to_string(), COMMIT.to_string());
        for (name, old) in [
            ("stale", "../../blobs/legacy".to_string()),
            ("dotted", format!("../../blobs/./{digest}")),
        ] {
            std::os::unix::fs::symlink(old, snapshot.join(name)).unwrap();
            let out = client
                .download(&exact, name, pin(&digest, BODY), soon())
                .unwrap();
            assert_eq!(std::fs::read(&out).unwrap(), BODY, "{name}");
            assert_eq!(
                std::fs::read_link(&out).unwrap().as_os_str(),
                std::ffi::OsStr::new(&format!("../../blobs/{digest}")),
                "{name}"
            );
        }
        let left = std::fs::read_dir(&snapshot).unwrap().count();
        assert_eq!(left, 3, "no temporary link left");
    }

    #[test]
    fn temp_siblings_are_unique_across_processes_and_retry_collisions() {
        const CHILD: &str = "CODESAGE_TEST_TEMP_SIBLING_OUT";
        if let Ok(out) = std::env::var(CHILD) {
            let name = temp_sibling(Path::new("/tmp/repo-info"))
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            let normalized =
                name.replacen(&format!(".tmp-{}-", std::process::id()), ".tmp-PID-", 1);
            std::fs::write(out, normalized).unwrap();
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let spawn = |slot: &str| {
            let out = dir.path().join(slot);
            let status = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hf_client::tests::temp_siblings_are_unique_across_processes_and_retry_collisions",
                ])
                .env(CHILD, &out)
                .stdout(Stdio::null())
                .status()
                .unwrap();
            assert!(status.success());
            std::fs::read_to_string(out).unwrap()
        };
        let first = spawn("first");
        let second = spawn("second");
        assert!(first.starts_with(".tmp-PID-"), "{first}");
        assert!(second.starts_with(".tmp-PID-"), "{second}");
        assert_ne!(
            first, second,
            "two processes with the same PID and initial counter must not pick the same name"
        );

        let taken = dir.path().join(".tmp-taken");
        std::fs::write(&taken, b"from-another-container").unwrap();
        let free = dir.path().join(".tmp-free");
        let mut candidates = [taken.clone(), taken.clone(), free.clone()].into_iter();
        let chosen =
            create_temp_sibling_with(|| candidates.next().unwrap(), |tmp| write_new(tmp, b"ours"))
                .unwrap();
        assert_eq!(chosen, free);
        assert_eq!(std::fs::read(&taken).unwrap(), b"from-another-container");
        assert_eq!(std::fs::read(&free).unwrap(), b"ours");

        let err =
            create_temp_sibling_with(|| taken.clone(), |tmp| write_new(tmp, b"x")).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&taken).unwrap(), b"from-another-container");
    }
}
