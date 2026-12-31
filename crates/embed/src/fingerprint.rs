//! Stored vectors are reusable only with matching artifacts, dimensions,
//! pooling, chunking, pipeline policy, and execution provider. Table names
//! encode only model and dimension. Digest loaded artifact bytes, not pins:
//! pins govern supply-chain verification and may be bypassed.

use std::collections::HashMap;
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};

use crate::chunk::{CHUNKER_VERSION, ChunkConfig};
use crate::config::{EmbeddingConfig, MAX_SEQ_LENGTH, wants_coreml, wants_cuda};
use crate::model::{ModelArtifacts, resolve_model_artifacts};

/// Bump when tokenizer truncation, BatchLongest padding, or unconditional L2
/// normalization changes; these policies affect vectors without changing artifacts.
pub const EMBEDDING_PIPELINE_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineIdentity {
    pub version: u32,
    pub max_seq_length: usize,
    pub normalized: bool,
}

impl PipelineIdentity {
    pub const CURRENT: Self = Self {
        version: EMBEDDING_PIPELINE_VERSION,
        max_seq_length: MAX_SEQ_LENGTH,
        normalized: true,
    };

    /// [`Self::CURRENT`] with the sequence cap the loader applies to `model`.
    pub fn for_model(model: &str) -> Self {
        Self {
            max_seq_length: crate::model::max_seq_length(model),
            ..Self::CURRENT
        }
    }
}

/// Persisted identity compared before vector reuse. Equality uses text alone;
/// digest/stat metadata allows later processes to reuse an artifact attestation.
#[derive(Debug, Clone)]
pub struct SemanticFingerprint {
    text: String,
    artifact_digest: String,
    artifact_stat_key: Option<String>,
    /// Retained to rebind the actual execution provider without rehashing.
    inputs: FingerprintInputs,
}

#[derive(Debug, Clone)]
struct FingerprintInputs {
    model: String,
    dim: usize,
    pooling: &'static str,
    execution_provider: String,
    pipeline: PipelineIdentity,
    ort_runtime: String,
    cuda_gemm: Option<String>,
}

/// Dynamic builds record the compiled API level and digest the runtime library
/// with model artifacts. Static builds digest ORT's version/commit/build flags.
pub fn ort_runtime_tag() -> String {
    #[cfg(target_vendor = "apple")]
    {
        let build = hex::encode(Sha256::digest(ort::info().as_bytes()));
        format!("api1.{}/static:{}", ort::MINOR_VERSION, &build[..16])
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        format!("api1.{}/dylib", ort::MINOR_VERSION)
    }
}

impl PartialEq for SemanticFingerprint {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl Eq for SemanticFingerprint {}

impl SemanticFingerprint {
    /// Derive the fingerprint from the configured model's files on disk and
    /// the dimension the table was opened for. Resolves the artifacts the
    /// way the loader does (a cache miss downloads) and digests their bytes,
    /// once per process per unchanged file; never builds a session.
    ///
    /// Always reads the model files when the process cache is cold. A caller
    /// with a recorded attestation at hand should prefer
    /// `codesage_graph::resolve_semantic_fingerprint`, which compares the
    /// stat key first and reads nothing when it matches.
    pub fn compute(config: &EmbeddingConfig, dim: usize) -> Result<Self> {
        Self::compute_for_provider(config, dim, configured_execution_provider(&config.device))
    }

    /// Derive the fingerprint for `config` when the session runs on
    /// `execution_provider` (`"cpu"`, `"cuda"`, or `"coreml"`), resolving and
    /// digesting the graph that provider actually loads (for example
    /// `onnx/model.onnx` when a `device = "gpu"` config fell back to `"cpu"`).
    pub fn compute_for_provider(
        config: &EmbeddingConfig,
        dim: usize,
        execution_provider: &str,
    ) -> Result<Self> {
        let artifacts = resolve_model_artifacts(&config.model, execution_provider)
            .with_context(|| format!("resolving model files for {:?}", config.model))?;
        Ok(Self::for_artifacts(config, dim, &artifacts)?
            .with_execution_provider(execution_provider))
    }

    /// The fingerprint for `config` over an explicit artifact set. Reads
    /// every artifact the process cache does not already hold.
    pub fn for_artifacts(
        config: &EmbeddingConfig,
        dim: usize,
        artifacts: &ModelArtifacts,
    ) -> Result<Self> {
        let before = artifacts.stat_key();
        let digest = model_artifact_digest(artifacts)?;
        let mut fingerprint = Self::with_artifact_digest(config, dim, &digest);
        // A file replaced during the digest must not give the old digest the new
        // file's key: without a key, the next caller reads the files again.
        fingerprint.artifact_stat_key = artifacts
            .stat_key()
            .filter(|after| before.as_ref() == Some(after));
        Ok(fingerprint)
    }

    /// The fingerprint for `config` given an already-computed artifact
    /// digest. Reads no artifact; carries no stat key.
    pub fn with_artifact_digest(
        config: &EmbeddingConfig,
        dim: usize,
        artifact_digest: &str,
    ) -> Self {
        Self::with_pipeline(
            config,
            dim,
            artifact_digest,
            &PipelineIdentity::for_model(&config.model),
        )
    }

    /// The fingerprint for `config` given an artifact digest a persisted
    /// attestation vouches for, together with the stat key it was recorded
    /// under. Reads no artifact.
    pub fn with_attested_digest(
        config: &EmbeddingConfig,
        dim: usize,
        artifact_digest: &str,
        artifact_stat_key: &str,
    ) -> Self {
        let mut fingerprint = Self::with_artifact_digest(config, dim, artifact_digest);
        fingerprint.artifact_stat_key = Some(artifact_stat_key.to_string());
        fingerprint
    }

    /// The fingerprint for `config` as configured; see [`render`] for the
    /// persisted form.
    pub fn with_pipeline(
        config: &EmbeddingConfig,
        dim: usize,
        artifact_digest: &str,
        pipeline: &PipelineIdentity,
    ) -> Self {
        let pooling = match config.pooling_strategy() {
            crate::config::PoolingStrategy::Mean => "mean",
            crate::config::PoolingStrategy::Cls => "cls",
        };
        // CPU and CUDA vectors differ. Equivalent device spellings share an
        // identity; the loaded session can rebind the actual provider.
        let inputs = FingerprintInputs {
            model: config.model.clone(),
            dim,
            pooling,
            execution_provider: configured_execution_provider(&config.device).to_string(),
            pipeline: *pipeline,
            ort_runtime: ort_runtime_tag(),
            cuda_gemm: crate::cuda_gemm::effective(),
        };
        Self {
            text: render(&inputs, artifact_digest),
            artifact_digest: artifact_digest.to_string(),
            artifact_stat_key: None,
            inputs,
        }
    }

    /// This fingerprint with its device component replaced by `provider`,
    /// keeping the existing artifact digest and stat key unchanged. When a
    /// provider fallback also loads a different graph (such as CUDA falling
    /// back to the portable CPU graph), use [`Self::compute_for_provider`] or
    /// [`crate::model::Embedder::fingerprint`] so the digest covers the graph
    /// the session actually runs.
    pub fn with_execution_provider(&self, provider: &str) -> Self {
        let mut inputs = self.inputs.clone();
        inputs.execution_provider = provider.to_string();
        Self {
            text: render(&inputs, &self.artifact_digest),
            artifact_digest: self.artifact_digest.clone(),
            artifact_stat_key: self.artifact_stat_key.clone(),
            inputs,
        }
    }

    /// The execution provider this fingerprint's vectors are attributed to.
    pub fn execution_provider(&self) -> &str {
        &self.inputs.execution_provider
    }

    /// The persisted form.
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// The model-artifact digest this fingerprint was built over.
    pub fn artifact_digest(&self) -> &str {
        &self.artifact_digest
    }

    /// Path, size, and mtime of every artifact the digest covered, when the
    /// fingerprint was derived from files on disk (or from an attestation
    /// that recorded one).
    pub fn artifact_stat_key(&self) -> Option<&str> {
        self.artifact_stat_key.as_deref()
    }
}

impl fmt::Display for SemanticFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

fn render(inputs: &FingerprintInputs, artifact_digest: &str) -> String {
    let chunk = ChunkConfig::default();
    let normalized = if inputs.pipeline.normalized {
        "l2"
    } else {
        "none"
    };
    // Only CUDA sessions read the GEMM options, and the provider default adds
    // nothing, so fingerprints recorded before the option existed stay valid.
    let cuda_gemm = match (&inputs.cuda_gemm, inputs.execution_provider.as_str()) {
        (Some(bits), "cuda") => format!(";cudagemm={bits}"),
        _ => String::new(),
    };
    format!(
        "v4;model={};artifacts={artifact_digest};dim={};pooling={};\
         device={};ort={};pipeline={};maxseq={};norm={normalized};\
         chunker={CHUNKER_VERSION};chunk={}/{}/{}{cuda_gemm}",
        inputs.model,
        inputs.dim,
        inputs.pooling,
        inputs.execution_provider,
        inputs.ort_runtime,
        inputs.pipeline.version,
        inputs.pipeline.max_seq_length,
        chunk.chunk_size,
        chunk.min_chunk_size,
        chunk.overlap
    )
}

/// The execution provider a configured `device` string selects: what the
/// config asks for, not necessarily what a session ends up running on.
pub fn configured_execution_provider(device: &str) -> &'static str {
    if wants_cuda(device) {
        "cuda"
    } else if wants_coreml(device) {
        "coreml"
    } else {
        "cpu"
    }
}

fn combine_labelled_digests(entries: &[(&str, &str)]) -> String {
    let mut hasher = Sha256::new();
    for (label, digest) in entries {
        hasher.update(label.as_bytes());
        hasher.update(b"=");
        hasher.update(digest.as_bytes());
        hasher.update(b"\n");
    }
    hex::encode(hasher.finalize())
}

pub(crate) fn combine_artifact_digests(
    tokenizer: &str,
    onnx: &str,
    onnx_data: Option<&str>,
    ort_runtime: Option<&str>,
) -> String {
    let mut refs: Vec<(&str, &str)> = vec![("tokenizer", tokenizer), ("onnx", onnx)];
    if let Some(digest) = onnx_data {
        refs.push(("onnx_data", digest));
    }
    if let Some(digest) = ort_runtime {
        refs.push(("ort_runtime", digest));
    }
    combine_labelled_digests(&refs)
}

/// One digest over every artifact's bytes, label-prefixed and in the fixed
/// [`ModelArtifacts::labelled_files`] order, so a sidecar appearing or a file
/// swapping roles changes the result as much as a byte edit does.
pub fn model_artifact_digest(artifacts: &ModelArtifacts) -> Result<String> {
    let mut entries = Vec::new();
    for (label, path) in artifacts.labelled_files() {
        let digest = cached_file_digest(path)
            .with_context(|| format!("digesting model {label} at {}", path.display()))?;
        entries.push((label, digest));
    }
    let refs: Vec<(&str, &str)> = entries
        .iter()
        .map(|(label, digest)| (*label, digest.as_str()))
        .collect();
    Ok(combine_labelled_digests(&refs))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FreshArtifactDigests {
    pub(crate) tokenizer: String,
    pub(crate) onnx: String,
    pub(crate) onnx_data: Option<String>,
    pub(crate) combined: String,
}

pub(crate) fn sha256_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileSnapshotMeta {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    len: u64,
    #[cfg(unix)]
    mtime: i64,
    #[cfg(unix)]
    mtime_nsec: i64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
    #[cfg(not(unix))]
    modified: Option<SystemTime>,
}

impl FileSnapshotMeta {
    pub(crate) fn from_metadata(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                dev: meta.dev(),
                ino: meta.ino(),
                len: meta.len(),
                mtime: meta.mtime(),
                mtime_nsec: meta.mtime_nsec(),
                ctime: meta.ctime(),
                ctime_nsec: meta.ctime_nsec(),
            }
        }
        #[cfg(not(unix))]
        {
            Self {
                len: meta.len(),
                modified: meta.modified().ok(),
            }
        }
    }

    pub(crate) fn matches(&self, other: &Self) -> bool {
        #[cfg(unix)]
        {
            self == other
        }
        #[cfg(not(unix))]
        {
            self.len == other.len
                && matches!((self.modified, other.modified), (Some(a), Some(b)) if a == b)
        }
    }
}

fn same_file_snapshot(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    FileSnapshotMeta::from_metadata(a).matches(&FileSnapshotMeta::from_metadata(b))
}

fn cache_fresh_digest(
    path: &Path,
    pre_fd: &std::fs::Metadata,
    post_fd: &std::fs::Metadata,
    post_path: Option<&std::fs::Metadata>,
    hex: &str,
) {
    let stable = same_file_snapshot(pre_fd, post_fd)
        && post_path.is_some_and(|pm| same_file_snapshot(post_fd, pm));
    let mut cache = digest_cache().lock().unwrap_or_else(|e| e.into_inner());
    match (stable, post_fd.modified().ok()) {
        (true, Some(post_mod)) => {
            cache.insert(
                path.to_path_buf(),
                CachedDigest {
                    len: post_fd.len(),
                    modified: post_mod,
                    hex: hex.to_string(),
                },
            );
        }
        _ => {
            cache.remove(path);
        }
    }
}

/// Canonical path and open-fd metadata captured from a stable verified read.
pub(crate) type VerifiedFileMeta = (PathBuf, std::fs::Metadata);

/// Read a file directly from disk into memory, compute its SHA-256 hex digest
/// in one pass without reusing the `(path, size, mtime)` cache, and capture
/// `(canonical_path, metadata)` when the open file descriptor and pathname
/// remained stable across the read (or `None` on mid-read drift so warm-reuse
/// callers never record a drifted baseline).
pub(crate) fn read_fresh_file_bytes_with_meta(
    path: &Path,
) -> Result<(Vec<u8>, String, Option<VerifiedFileMeta>)> {
    let mut file = std::fs::File::open(path)?;
    let pre_fd = file.metadata()?;
    *read_counts()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(path.to_path_buf())
        .or_insert(0) += 1;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    let hex = sha256_bytes(&bytes);
    let post_fd = file.metadata()?;
    let post_path = std::fs::metadata(path).ok();
    cache_fresh_digest(path, &pre_fd, &post_fd, post_path.as_ref(), &hex);
    let stable = same_file_snapshot(&pre_fd, &post_fd)
        && post_path
            .as_ref()
            .is_some_and(|pm| same_file_snapshot(&post_fd, pm));
    let verified_meta = if stable {
        std::fs::canonicalize(path)
            .ok()
            .filter(|canon| {
                std::fs::metadata(canon)
                    .ok()
                    .is_some_and(|cm| same_file_snapshot(&post_fd, &cm))
            })
            .map(|canon| (canon, post_fd))
    } else {
        None
    };
    Ok((bytes, hex, verified_meta))
}

/// Hex SHA-256 read directly from disk without reusing the `(path, size, mtime)`
/// cache, so same-size preserved-mtime replacements cannot pass verification.
pub(crate) fn fresh_file_digest(path: &Path) -> Result<String> {
    fresh_file_digest_with_file_meta(path).map(|(hex, _)| hex)
}

/// Stream-hash `path` and inspect its metadata from the exact same open file
/// descriptor without consulting the `(path, size, mtime)` cache, then re-stat
/// `path` and verify identity, size, mtime, and ctime stayed unchanged across
/// the hash before returning or caching.
pub(crate) fn fresh_file_digest_with_file_meta(path: &Path) -> Result<(String, std::fs::Metadata)> {
    let mut file = std::fs::File::open(path)?;
    let pre_fd = file.metadata()?;
    *read_counts()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(path.to_path_buf())
        .or_insert(0) += 1;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total_read = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total_read += n as u64;
        hasher.update(&buf[..n]);
    }
    let hex = hex::encode(hasher.finalize());
    let post_fd = file.metadata()?;
    let post_path = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(err) => {
            digest_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(path);
            return Err(err)
                .with_context(|| format!("re-statting {} after hashing", path.display()));
        }
    };
    if total_read != pre_fd.len()
        || !same_file_snapshot(&pre_fd, &post_fd)
        || !same_file_snapshot(&post_fd, &post_path)
    {
        digest_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(path);
        anyhow::bail!(
            "file {} changed identity, size, mtime, or ctime while hashing",
            path.display()
        );
    }
    cache_fresh_digest(path, &pre_fd, &post_fd, Some(&post_path), &hex);
    Ok((hex, post_fd))
}

struct CachedDigest {
    len: u64,
    modified: SystemTime,
    hex: String,
}

fn digest_cache() -> &'static Mutex<HashMap<PathBuf, CachedDigest>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, CachedDigest>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn read_counts() -> &'static Mutex<HashMap<PathBuf, u64>> {
    static COUNTS: OnceLock<Mutex<HashMap<PathBuf, u64>>> = OnceLock::new();
    COUNTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Invalidate before replacing an artifact: same-size, same-mtime refetches
/// otherwise retain the evicted bytes' digest. Harmless if no replacement occurs.
pub(crate) fn forget_cached_digest(path: &Path) {
    digest_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(path);
}

/// Drop every cached digest, so the next lookup reads the file as a fresh
/// process would. For tests that need a cold cache without a new process;
/// nothing in a running command should call it.
pub fn forget_cached_digests() {
    digest_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

/// Full-file digest reads for this path, isolated from concurrent tests' files.
pub fn artifact_read_count(path: &Path) -> u64 {
    read_counts()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(path)
        .copied()
        .unwrap_or(0)
}

/// Hex SHA-256 cached by path, size, and mtime for the process lifetime.
/// Same-size, same-mtime rewrites are an accepted blind spot for non-security
/// callers such as fingerprint recomputation; pin verification and session
/// loading bypass this cache via [`read_fresh_file_bytes`] and
/// [`fresh_file_digest_with_file_meta`], refreshing it only when the file
/// snapshot stays unchanged across the read.
pub fn cached_file_digest(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path)?;
    let len = meta.len();
    let modified = meta.modified()?;
    {
        let cache = digest_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = cache.get(path)
            && entry.len == len
            && entry.modified == modified
        {
            return Ok(entry.hex.clone());
        }
    }
    let hex = sha256_file(path)?;
    let mut cache = digest_cache().lock().unwrap_or_else(|e| e.into_inner());
    cache.insert(
        path.to_path_buf(),
        CachedDigest {
            len,
            modified,
            hex: hex.clone(),
        },
    );
    Ok(hex)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    *read_counts()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(path.to_path_buf())
        .or_insert(0) += 1;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PoolingStrategy;
    use std::time::Duration;

    /// A scratch model: distinct tokenizer and graph bytes, no sidecar.
    fn scratch_artifacts(dir: &Path) -> ModelArtifacts {
        let tokenizer = dir.join("tokenizer.json");
        let onnx = dir.join("model.onnx");
        std::fs::write(&tokenizer, b"{\"model\":{\"type\":\"WordPiece\"}}").unwrap();
        std::fs::write(&onnx, b"ONNX graph bytes 0123456789").unwrap();
        ModelArtifacts {
            tokenizer,
            onnx,
            onnx_data: None,
            ort_runtime: None,
        }
    }

    /// Rewrite one byte of `path` in place, keeping its length, and move its
    /// mtime forward so the per-process cache cannot answer from memory.
    fn flip_one_byte(path: &Path) {
        let mut bytes = std::fs::read(path).unwrap();
        bytes[0] ^= 0x01;
        std::fs::write(path, &bytes).unwrap();
        let file = std::fs::File::open(path).unwrap();
        let later = std::fs::metadata(path).unwrap().modified().unwrap() + Duration::from_secs(2);
        file.set_modified(later).unwrap();
    }

    #[test]
    fn the_model_sequence_cap_is_part_of_the_identity() {
        let config = EmbeddingConfig {
            model: "jinaai/jina-embeddings-v2-base-code".to_string(),
            ..EmbeddingConfig::default()
        };
        let fingerprint = SemanticFingerprint::with_artifact_digest(&config, 768, "d");
        assert!(
            fingerprint.as_str().contains(";maxseq=1024;"),
            "{fingerprint}"
        );
    }

    #[test]
    fn pipeline_version_and_policy_are_part_of_the_identity() {
        let config = EmbeddingConfig::default();
        let current = SemanticFingerprint::with_artifact_digest(&config, 384, "d");
        assert!(
            current.as_str().contains(&format!(
                "pipeline={EMBEDDING_PIPELINE_VERSION};maxseq={MAX_SEQ_LENGTH};norm=l2"
            )),
            "{current}"
        );
        let bumped = SemanticFingerprint::with_pipeline(
            &config,
            384,
            "d",
            &PipelineIdentity {
                version: EMBEDDING_PIPELINE_VERSION + 1,
                ..PipelineIdentity::CURRENT
            },
        );
        assert_ne!(current, bumped, "a pipeline version bump must be visible");
        let longer = SemanticFingerprint::with_pipeline(
            &config,
            384,
            "d",
            &PipelineIdentity {
                max_seq_length: MAX_SEQ_LENGTH * 2,
                ..PipelineIdentity::CURRENT
            },
        );
        assert_ne!(current, longer, "a truncation change must be visible");
        let raw = SemanticFingerprint::with_pipeline(
            &config,
            384,
            "d",
            &PipelineIdentity {
                normalized: false,
                ..PipelineIdentity::CURRENT
            },
        );
        assert_ne!(
            current, raw,
            "dropping the L2 normalisation must be visible"
        );
    }

    #[test]
    fn for_artifacts_carries_the_stat_key_and_counts_its_reads() {
        let dir = tempfile::tempdir().unwrap();
        let artifacts = scratch_artifacts(dir.path());
        let config = EmbeddingConfig::default();
        let before = artifact_read_count(&artifacts.onnx);
        let fp = SemanticFingerprint::for_artifacts(&config, 384, &artifacts).unwrap();
        assert_eq!(fp.artifact_stat_key(), artifacts.stat_key().as_deref());
        assert_eq!(
            fp.artifact_digest(),
            model_artifact_digest(&artifacts).unwrap()
        );
        assert_eq!(artifact_read_count(&artifacts.onnx), before + 1);

        let attested = SemanticFingerprint::with_attested_digest(
            &config,
            384,
            fp.artifact_digest(),
            fp.artifact_stat_key().unwrap(),
        );
        assert_eq!(attested, fp);
        assert_eq!(attested.artifact_stat_key(), fp.artifact_stat_key());
        assert_eq!(artifact_read_count(&artifacts.onnx), before + 1);
    }

    /// A FIFO as the last artifact holds the digest open after the earlier
    /// files were read; one of them is replaced at that point.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_artifact_replaced_during_the_digest_leaves_no_stat_key() {
        use std::io::Write;
        use std::os::unix::ffi::OsStrExt;

        let config = EmbeddingConfig::default();
        for replace in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut artifacts = scratch_artifacts(dir.path());
            let fifo = dir.path().join("libonnxruntime.so");
            let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
            // SAFETY: `name` is a NUL-terminated path that outlives the call.
            assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
            artifacts.ort_runtime = Some(fifo.clone());
            let tokenizer = artifacts.tokenizer.clone();
            let writer = std::thread::spawn(move || {
                let modified = std::fs::metadata(&fifo).unwrap().modified().unwrap();
                // Returns once the digest has opened the FIFO.
                let mut pipe = std::fs::OpenOptions::new().write(true).open(&fifo).unwrap();
                if replace {
                    std::fs::write(&tokenizer, b"another tokenizer").unwrap();
                }
                pipe.write_all(b"runtime bytes").unwrap();
                // Keeps the FIFO's own part of the stat key unchanged.
                pipe.set_modified(modified).unwrap();
            });
            let fp = SemanticFingerprint::for_artifacts(&config, 384, &artifacts).unwrap();
            writer.join().unwrap();
            let expected = (!replace).then(|| artifacts.stat_key()).flatten();
            assert_eq!(
                fp.artifact_stat_key(),
                expected.as_deref(),
                "replace={replace}"
            );
        }
    }

    #[test]
    fn device_is_part_of_the_identity_by_execution_provider() {
        let gpu = EmbeddingConfig {
            device: "gpu".to_string(),
            ..EmbeddingConfig::default()
        };
        let cuda = EmbeddingConfig {
            device: "CUDA".to_string(),
            ..EmbeddingConfig::default()
        };
        let cpu = EmbeddingConfig {
            device: "cpu".to_string(),
            ..EmbeddingConfig::default()
        };
        let fp = |c: &EmbeddingConfig| SemanticFingerprint::with_artifact_digest(c, 384, "d");
        assert_eq!(fp(&gpu), fp(&cuda), "two spellings of one provider");
        assert_ne!(
            fp(&gpu),
            fp(&cpu),
            "CPU and CUDA vectors must never share a table"
        );
        assert!(fp(&gpu).as_str().contains("device=cuda"), "{}", fp(&gpu));
        assert!(fp(&cpu).as_str().contains("device=cpu"), "{}", fp(&cpu));
    }

    #[test]
    fn rebinding_the_execution_provider_changes_only_the_device_component() {
        let cuda = EmbeddingConfig {
            device: "cuda".to_string(),
            ..EmbeddingConfig::default()
        };
        let cpu = EmbeddingConfig {
            device: "cpu".to_string(),
            ..EmbeddingConfig::default()
        };
        let as_cuda = SemanticFingerprint::with_attested_digest(&cuda, 384, "d", "stat");
        assert_eq!(as_cuda.execution_provider(), "cuda");

        let fell_back = as_cuda.with_execution_provider("cpu");
        assert_ne!(fell_back, as_cuda, "the fallback is another identity");
        assert_eq!(
            fell_back,
            SemanticFingerprint::with_artifact_digest(&cpu, 384, "d")
        );
        assert_eq!(fell_back.execution_provider(), "cpu");
        assert_eq!(fell_back.artifact_digest(), "d");
        assert_eq!(fell_back.artifact_stat_key(), Some("stat"));
        assert_eq!(as_cuda.with_execution_provider("cuda"), as_cuda);
    }

    #[test]
    fn cuda_gemm_options_are_part_of_the_cuda_identity_only() {
        let cuda = EmbeddingConfig {
            device: "cuda".to_string(),
            ..EmbeddingConfig::default()
        };
        let cpu = EmbeddingConfig {
            device: "cpu".to_string(),
            ..EmbeddingConfig::default()
        };
        let with_gemm = |config: &EmbeddingConfig, bits: Option<&str>| {
            let mut fp = SemanticFingerprint::with_attested_digest(config, 768, "d", "stat");
            fp.inputs.cuda_gemm = bits.map(str::to_string);
            fp.text = render(&fp.inputs, &fp.artifact_digest);
            fp
        };

        let fp32_acc = with_gemm(&cuda, None);
        let fp16_acc = with_gemm(&cuda, Some("1"));
        assert!(
            !fp32_acc.as_str().contains("cudagemm"),
            "the provider default keeps earlier fingerprints valid: {fp32_acc}"
        );
        assert!(fp16_acc.as_str().ends_with(";cudagemm=1"), "{fp16_acc}");
        assert_ne!(fp16_acc, fp32_acc, "FP16 accumulation changes the vectors");
        assert_eq!(with_gemm(&cpu, Some("1")), with_gemm(&cpu, None));
        assert_eq!(
            fp16_acc.with_execution_provider("cpu"),
            with_gemm(&cpu, None),
            "a CPU fallback does not read the CUDA GEMM options"
        );
    }

    #[test]
    fn pooling_change_alters_the_fingerprint() {
        let mut config = EmbeddingConfig::default();
        let mean = SemanticFingerprint::with_artifact_digest(&config, 384, "d");
        config.pooling = Some(PoolingStrategy::Cls);
        let cls = SemanticFingerprint::with_artifact_digest(&config, 384, "d");
        assert_ne!(mean, cls);
        assert!(mean.as_str().contains("pooling=mean"), "{mean}");
        assert!(cls.as_str().contains("pooling=cls"), "{cls}");
    }

    #[test]
    fn fingerprint_carries_the_artifact_digest_not_the_pin_table() {
        let dir = tempfile::tempdir().unwrap();
        let artifacts = scratch_artifacts(dir.path());
        let config = EmbeddingConfig::default();
        let fp = SemanticFingerprint::for_artifacts(&config, 384, &artifacts).unwrap();
        let digest = model_artifact_digest(&artifacts).unwrap();
        assert!(fp.as_str().contains(&format!("artifacts={digest}")), "{fp}");
        assert!(fp.as_str().contains("dim=384"), "{fp}");
        assert!(
            fp.as_str().contains(&format!("chunker={CHUNKER_VERSION}")),
            "{fp}"
        );
        assert!(
            !fp.as_str().contains("revision="),
            "the pin table is the loader's gate, not the fingerprint's source: {fp}"
        );
    }

    #[test]
    fn one_rewritten_model_byte_changes_the_fingerprint() {
        let dir = tempfile::tempdir().unwrap();
        let artifacts = scratch_artifacts(dir.path());
        let config = EmbeddingConfig::default();
        let before = SemanticFingerprint::for_artifacts(&config, 384, &artifacts).unwrap();
        assert_eq!(
            before,
            SemanticFingerprint::for_artifacts(&config, 384, &artifacts).unwrap()
        );

        flip_one_byte(&artifacts.onnx);
        let after = SemanticFingerprint::for_artifacts(&config, 384, &artifacts).unwrap();
        assert_ne!(
            before, after,
            "a same-name, same-length model edit must be visible"
        );

        flip_one_byte(&artifacts.tokenizer);
        let tokenizer_edit = SemanticFingerprint::for_artifacts(&config, 384, &artifacts).unwrap();
        assert_ne!(
            after, tokenizer_edit,
            "the tokenizer is part of the identity"
        );
    }

    #[test]
    fn a_sidecar_and_a_swapped_role_both_change_the_digest() {
        let dir = tempfile::tempdir().unwrap();
        let artifacts = scratch_artifacts(dir.path());
        let plain = model_artifact_digest(&artifacts).unwrap();

        let swapped = ModelArtifacts {
            tokenizer: artifacts.onnx.clone(),
            onnx: artifacts.tokenizer.clone(),
            onnx_data: None,
            ort_runtime: None,
        };
        assert_ne!(plain, model_artifact_digest(&swapped).unwrap());

        let data = dir.path().join("model.onnx_data");
        std::fs::write(&data, b"external weights").unwrap();
        let with_sidecar = ModelArtifacts {
            onnx_data: Some(data),
            ..artifacts
        };
        assert_ne!(plain, model_artifact_digest(&with_sidecar).unwrap());
    }

    #[test]
    fn the_onnx_runtime_is_part_of_the_identity() {
        let dir = tempfile::tempdir().unwrap();
        let config = EmbeddingConfig::default();
        let without = scratch_artifacts(dir.path());
        let runtime = dir.path().join("libonnxruntime.so.1.24.1");
        std::fs::write(&runtime, b"ELF onnxruntime 1.24.1 kernels").unwrap();
        let with = ModelArtifacts {
            ort_runtime: Some(runtime.clone()),
            ..without.clone()
        };

        let fp_without = SemanticFingerprint::for_artifacts(&config, 384, &without).unwrap();
        let fp_with = SemanticFingerprint::for_artifacts(&config, 384, &with).unwrap();
        assert!(fp_with.as_str().starts_with("v4;"), "{fp_with}");
        assert!(
            fp_with
                .as_str()
                .contains(&format!(";ort={};", ort_runtime_tag())),
            "{fp_with}"
        );
        assert_ne!(
            fp_without, fp_with,
            "a runtime joining the artifact set must be visible"
        );
        assert!(
            fp_with
                .artifact_stat_key()
                .unwrap()
                .contains("ort_runtime="),
            "the stat key names the runtime: {:?}",
            fp_with.artifact_stat_key()
        );
        assert!(
            !fp_without
                .artifact_stat_key()
                .unwrap()
                .contains("ort_runtime="),
            "{:?}",
            fp_without.artifact_stat_key()
        );

        flip_one_byte(&runtime);
        let upgraded = SemanticFingerprint::for_artifacts(&config, 384, &with).unwrap();
        assert_ne!(
            fp_with, upgraded,
            "a changed runtime library must change the fingerprint"
        );
        assert_ne!(fp_with.artifact_digest(), upgraded.artifact_digest());
        assert_ne!(fp_with.artifact_stat_key(), upgraded.artifact_stat_key());
    }

    #[test]
    fn a_missing_artifact_is_an_error_not_a_default() {
        let dir = tempfile::tempdir().unwrap();
        let mut artifacts = scratch_artifacts(dir.path());
        artifacts.onnx = dir.path().join("absent.onnx");
        let err = model_artifact_digest(&artifacts).unwrap_err();
        assert!(err.to_string().contains("digesting model onnx"), "{err:#}");
    }

    #[test]
    fn dimension_and_model_are_part_of_the_identity() {
        let config = EmbeddingConfig::default();
        assert_ne!(
            SemanticFingerprint::with_artifact_digest(&config, 384, "d"),
            SemanticFingerprint::with_artifact_digest(&config, 768, "d")
        );
        let mut other = config.clone();
        other.model = "custom/model".to_string();
        assert_ne!(
            SemanticFingerprint::with_artifact_digest(&other, 384, "d"),
            SemanticFingerprint::with_artifact_digest(&config, 384, "d")
        );
    }

    #[test]
    fn compute_for_provider_digests_portable_graph_for_gpu_config_on_cpu_fallback() {
        const CHILD: &str = "CODESAGE_FP_FALLBACK_OFFLINE_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let hf_home = std::path::PathBuf::from(std::env::var_os("HF_HOME").unwrap());
            crate::model::ModelAuthorization::pinned().scope(|| {
                let fixtures = [
                    (
                        "sentence-transformers/all-MiniLM-L6-v2",
                        "models--IA0x00--all-MiniLM-L6-v2-codesage",
                        crate::model::MINILM_DERIVED_REVISION,
                        384usize,
                    ),
                    (
                        "jinaai/jina-embeddings-v2-base-code",
                        "models--IA0x00--jina-embeddings-v2-base-code-codesage",
                        crate::model::JINA_CODE_DERIVED_REVISION,
                        768usize,
                    ),
                ];

                for (model, repo_dir, rev, dim) in fixtures {
                    let repo_root = hf_home.join("hub").join(repo_dir);
                    let snap = repo_root.join("snapshots").join(rev);
                    std::fs::create_dir_all(snap.join("onnx")).unwrap();
                    let refs = repo_root.join("refs");
                    std::fs::create_dir_all(&refs).unwrap();
                    std::fs::write(refs.join(rev), rev).unwrap();
                    std::fs::write(snap.join("tokenizer.json"), b"{\"vocab\":{}}").unwrap();
                    std::fs::write(snap.join("onnx/model.onnx"), b"portable-fp32-graph-bytes")
                        .unwrap();
                    std::fs::write(
                        snap.join("onnx/model_cuda_fp16.onnx"),
                        b"cuda-fp16-fused-graph-bytes",
                    )
                    .unwrap();

                    let gpu_config = EmbeddingConfig {
                        model: model.to_string(),
                        device: "gpu".to_string(),
                        ..EmbeddingConfig::default()
                    };
                    let cpu_config = EmbeddingConfig {
                        device: "cpu".to_string(),
                        ..gpu_config.clone()
                    };

                    let gpu_fp = SemanticFingerprint::compute(&gpu_config, dim).unwrap();
                    let cpu_fp = SemanticFingerprint::compute(&cpu_config, dim).unwrap();
                    let fallback_fp =
                        SemanticFingerprint::compute_for_provider(&gpu_config, dim, "cpu").unwrap();

                    assert_eq!(
                        fallback_fp, cpu_fp,
                        "{model}: compute_for_provider(gpu_config, \"cpu\") must digest onnx/model.onnx"
                    );
                    assert_eq!(fallback_fp.artifact_digest(), cpu_fp.artifact_digest());
                    assert_eq!(fallback_fp.execution_provider(), "cpu");
                    assert_ne!(
                        fallback_fp,
                        gpu_fp.with_execution_provider("cpu"),
                        "{model}: with_execution_provider alone retains the CUDA fp16 graph digest"
                    );
                    assert_ne!(fallback_fp.artifact_digest(), gpu_fp.artifact_digest());
                }
            });
            return;
        }

        // Run in an isolated subprocess so ambient CODESAGE_ALLOW_ANY_MODEL or
        // proxy variables cannot interfere and this test mutates no process-wide env.
        let hf_home = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "fingerprint::tests::compute_for_provider_digests_portable_graph_for_gpu_config_on_cpu_fallback",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("HF_HOME", hf_home.path())
            .env("HF_ENDPOINT", "http://127.0.0.1:1")
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env_remove("CODESAGE_ALLOW_ANY_MODEL")
            .env_remove("HTTP_PROXY")
            .env_remove("http_proxy")
            .env_remove("HTTPS_PROXY")
            .env_remove("https_proxy")
            .env_remove("ALL_PROXY")
            .env_remove("all_proxy")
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
    fn same_file_snapshot_detects_in_place_size_mtime_and_ctime_mutations() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("runtime.so");
        std::fs::write(&path, b"AAAAAAAA").unwrap();
        let meta_initial = std::fs::metadata(&path).unwrap();
        assert!(same_file_snapshot(&meta_initial, &meta_initial));

        // Same-inode size change must fail snapshot equality.
        std::fs::write(&path, b"AAAAAAAAAAAA").unwrap();
        let meta_resized = std::fs::metadata(&path).unwrap();
        assert!(!same_file_snapshot(&meta_initial, &meta_resized));

        // Same-inode same-size write with restored mtime still advances ctime on Unix.
        #[cfg(unix)]
        {
            let orig_mtime = meta_initial.modified().unwrap();
            std::fs::write(&path, b"BBBBBBBB").unwrap();
            std::fs::File::open(&path)
                .unwrap()
                .set_modified(orig_mtime)
                .unwrap();
            let meta_preserved_mtime = std::fs::metadata(&path).unwrap();
            assert_eq!(meta_initial.len(), meta_preserved_mtime.len());
            assert_eq!(
                meta_initial.modified().unwrap(),
                meta_preserved_mtime.modified().unwrap()
            );
            assert!(
                !same_file_snapshot(&meta_initial, &meta_preserved_mtime),
                "same-inode preserved-mtime write must fail ctime snapshot check"
            );
        }
    }
}
