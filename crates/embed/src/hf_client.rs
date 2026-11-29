//! Timeout- and cancellation-bounded Hugging Face Hub HTTP client.
//!
//! `hf-hub`'s sync `ApiBuilder` builds a `ureq` `Agent` with every socket
//! timeout set to `None`, while `ureq`'s default `SocksConnector` waits on an
//! untimed scoped thread, its `ConnectProxyConnector` skips local target IP
//! validation (and breaks nested TLS on `https://` proxies), and its
//! `NextTimeout::not_zero` turns an expired deadline into another one-second
//! read. This module replaces transport and redirect handling with:
//! - hard per-request deadline + `WorkControl` cancellation enforced inside
//!   DNS resolution, `mio`-backed non-blocking TCP connect (`Waker` on cancel),
//!   HTTP CONNECT proxying, and `TcpStream` I/O (`shutdown(Both)` on cancel),
//! - manual hop-by-hop redirects (`max_redirects(0)`) using RFC 3986 URI
//!   reference resolution, strict origin-bound `Authorization`, HTTPS downgrade
//!   rejection, fail-closed rejection of SOCKS and `https://` proxies, and
//!   pre-connect local target IP validation (also applied before tunneling
//!   through an `http://` proxy while preserving `Host` and TLS SNI),
//! - `hf-hub`-compatible `.lock` (shared inode, never unlinked) and `.part`
//!   files with revision-pinned & validator/SHA-256-checked Range resume,
//!   strict ETag/commit validation, and strict JSON object `RepoInfo` parsing.

use std::fmt;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown, SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use codesage_protocol::work::{CancelRegistration, WorkControl, WorkStopped};
use hf_hub::{Cache, Repo};
use rustls::{ALL_VERSIONS, ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use rustls_pki_types::ServerName;
use sha2::{Digest, Sha256};
use ureq::config::Config;
use ureq::http::uri::Scheme;
use ureq::http::{StatusCode, Uri};
use ureq::tls::{TlsConfig, TlsProvider};
use ureq::unversioned::resolver::{ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{
    Buffers, ConnectionDetails, Connector, Either, LazyBuffers, NextTimeout, Transport,
    TransportAdapter,
};
use ureq::{Agent, Proxy, ProxyProtocol};

const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
const USER_AGENT_VALUE: &str = concat!("codesage-embed/", env!("CARGO_PKG_VERSION"));
/// Socket/poll slice inside transport loops so cancellation and hard deadlines
/// fire promptly without interrupting higher-level TLS/body state.
const IO_SLICE_TIMEOUT: Duration = Duration::from_millis(100);
const RESOLVE_POLL_SLICE: Duration = Duration::from_millis(50);
const LOCK_POLL_INTERVAL: Duration = Duration::from_millis(50);
const MAX_REDIRECTS: usize = 10;
const MAX_PROXY_HEADER_BYTES: usize = 64 * 1024;
const MAX_REPO_INFO_BYTES: u64 = 10 * 1024 * 1024;
const COPY_BUF_LEN: usize = 64 * 1024;

#[derive(Debug)]
pub(crate) struct HfTimeoutError;

impl fmt::Display for HfTimeoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HuggingFace request timed out")
    }
}

impl std::error::Error for HfTimeoutError {}

#[derive(Debug)]
struct ResumeValidatorMismatch(String);

impl fmt::Display for ResumeValidatorMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ResumeValidatorMismatch {}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RepoInfo {
    pub(crate) siblings: Vec<RepoSibling>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RepoSibling {
    pub(crate) rfilename: String,
}

#[derive(Debug)]
struct FileMetadata {
    commit_hash: String,
    etag: String,
    etag_is_weak: bool,
    size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Origin {
    scheme: Scheme,
    host: String,
    port: u16,
}

impl Origin {
    pub(crate) fn from_uri(uri: &Uri) -> Result<Self> {
        let scheme = uri
            .scheme()
            .cloned()
            .context("URI is missing http/https scheme")?;
        ensure!(
            scheme == Scheme::HTTP || scheme == Scheme::HTTPS,
            "unsupported URI scheme {scheme:?}; only http and https are allowed"
        );
        let raw_host = uri.host().context("URI is missing host")?;
        let host = strip_ipv6_brackets(raw_host).to_ascii_lowercase();
        ensure!(!host.is_empty(), "URI host is empty");
        let port = effective_port(&scheme, uri.port_u16())?;
        Ok(Self { scheme, host, port })
    }

    pub(crate) fn parse(url: &str) -> Result<Self> {
        let uri: Uri = url
            .parse()
            .with_context(|| format!("invalid HuggingFace URL: {url}"))?;
        Self::from_uri(&uri)
    }

    fn is_https(&self) -> bool {
        self.scheme == Scheme::HTTPS
    }
}

#[derive(Clone, Debug)]
pub(crate) struct OriginPolicy {
    configured: Origin,
    #[cfg(test)]
    allow_cross_origin_loopback_for_test: bool,
}

impl OriginPolicy {
    fn new(configured: Origin) -> Self {
        Self {
            configured,
            #[cfg(test)]
            allow_cross_origin_loopback_for_test: false,
        }
    }

    fn allows_credentials_for(&self, target: &Origin) -> bool {
        *target == self.configured
    }

    fn allows_private_target_origin(&self, target: &Origin) -> bool {
        #[cfg(test)]
        if self.allow_cross_origin_loopback_for_test {
            return true;
        }
        *target == self.configured
    }

    fn validate_hop(&self, previous: Option<&Origin>, target: &Origin) -> Result<()> {
        if let Some(prev) = previous {
            ensure!(
                !(prev.is_https() && !target.is_https()),
                "refusing HTTPS-to-HTTP redirect downgrade from {}://{} to {}://{}",
                prev.scheme,
                prev.host,
                target.scheme,
                target.host
            );
        } else if self.configured.is_https() && !target.is_https() {
            bail!(
                "refusing insecure HTTP destination {}://{} for HTTPS endpoint",
                target.scheme,
                target.host
            );
        }

        if !self.allows_private_target_origin(target) {
            ensure!(
                !is_local_hostname(&target.host),
                "refusing redirect to local hostname {:?}",
                target.host
            );
            if let Ok(ip) = target.host.parse::<IpAddr>() {
                ensure!(
                    !is_disallowed_ip(ip),
                    "refusing redirect to non-public IP destination {ip}"
                );
            }
        }
        Ok(())
    }

    fn validate_target_ip(&self, target: &Origin, ip: IpAddr) -> Result<()> {
        if self.allows_private_target_origin(target) {
            return Ok(());
        }
        ensure!(
            !is_disallowed_ip(ip),
            "refusing connection to non-public resolved IP {ip} for host {:?}",
            target.host
        );
        Ok(())
    }
}

fn strip_ipv6_brackets(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host)
}

fn effective_port(scheme: &Scheme, port: Option<u16>) -> Result<u16> {
    if let Some(port) = port {
        return Ok(port);
    }
    if *scheme == Scheme::HTTPS {
        Ok(443)
    } else if *scheme == Scheme::HTTP {
        Ok(80)
    } else {
        bail!("unsupported URI scheme {scheme:?}")
    }
}

fn is_local_hostname(host: &str) -> bool {
    let lower = host.trim_end_matches('.').to_ascii_lowercase();
    lower == "localhost" || lower.ends_with(".localhost")
}

pub(crate) fn is_disallowed_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_disallowed_ipv4(v4),
        IpAddr::V6(v6) => is_disallowed_ipv6(v6),
    }
}

fn is_disallowed_ipv4(v4: Ipv4Addr) -> bool {
    let octets = v4.octets();
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
        || v4.is_documentation()
        // 0.0.0.0/8 ("this network")
        || octets[0] == 0
        // 100.64.0.0/10 (RFC 6598 CGNAT / shared address space)
        || (octets[0] == 100 && (octets[1] & 0b1100_0000) == 64)
        // 192.0.0.0/24 (IETF protocol assignments)
        || (octets[0] == 192 && octets[1] == 0 && octets[2] == 0)
        // 198.18.0.0/15 (benchmarking)
        || (octets[0] == 198 && (octets[1] & 0b1111_1110) == 18)
        // 240.0.0.0/4 (reserved / Class E)
        || octets[0] >= 240
}

fn is_disallowed_ipv6(v6: Ipv6Addr) -> bool {
    if let Some(mapped) = v6.to_ipv4_mapped() {
        return is_disallowed_ipv4(mapped);
    }
    let seg = v6.segments();
    // Deprecated IPv4-compatible IPv6 addresses (::a.b.c.d)
    if seg[0] == 0 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0 && seg[4] == 0 && seg[5] == 0 {
        return true;
    }
    v6.is_loopback()
        || v6.is_unspecified()
        || v6.is_multicast()
        || v6.is_unique_local()
        || v6.is_unicast_link_local()
        // 2001:db8::/32 (documentation)
        || (seg[0] == 0x2001 && seg[1] == 0x0db8)
        // fec0::/10 (deprecated site-local)
        || (seg[0] & 0xffc0) == 0xfec0
        // 100::/64 (discard-only)
        || (seg[0] == 0x0100 && seg[1] == 0 && seg[2] == 0 && seg[3] == 0)
        // 64:ff9b::/96 and 64:ff9b:1::/48 (NAT64 translation)
        || (seg[0] == 0x0064 && seg[1] == 0xff9b)
}

#[cfg(test)]
#[derive(Clone)]
struct ConnectPollHook(Arc<dyn Fn() + Send + Sync>);

#[cfg(test)]
impl fmt::Debug for ConnectPollHook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConnectPollHook(..)")
    }
}

#[derive(Clone, Debug)]
pub(crate) struct HfClient {
    cache: Cache,
    endpoint: String,
    origin: Origin,
    token: Option<String>,
    proxy: Option<Proxy>,
    tls_config: Arc<ClientConfig>,
    #[cfg(test)]
    allow_cross_origin_loopback_for_test: bool,
    #[cfg(test)]
    on_connect_poll_registered: Option<ConnectPollHook>,
}

#[derive(Clone, Copy)]
struct ResumeValidation<'a> {
    expected_etag: &'a str,
    expected_etag_is_weak: bool,
    expected_commit: &'a str,
    require_commit_header: bool,
}

fn default_rustls_client_config() -> Result<Arc<ClientConfig>> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let root_store = RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    let config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(ALL_VERSIONS)
        .context("initializing TLS protocol versions")?
        .with_root_certificates(root_store)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

impl HfClient {
    pub(crate) fn from_cache(cache: Cache) -> Result<Self> {
        let endpoint = std::env::var("HF_ENDPOINT")
            .ok()
            .map(|e| e.trim().trim_end_matches('/').to_string())
            .filter(|e| !e.is_empty())
            .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_string());

        let token = std::env::var("HF_TOKEN")
            .ok()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .or_else(|| cache.token());

        let mut client = Self::with_parts(cache, endpoint, token)?;
        client.proxy = Proxy::try_from_env();
        Ok(client)
    }

    pub(crate) fn with_parts(
        cache: Cache,
        endpoint: String,
        token: Option<String>,
    ) -> Result<Self> {
        let endpoint = endpoint.trim().trim_end_matches('/').to_string();
        let origin = Origin::parse(&endpoint)?;
        let tls_config = default_rustls_client_config()?;
        Ok(Self {
            cache,
            endpoint,
            origin,
            token,
            proxy: None,
            tls_config,
            #[cfg(test)]
            allow_cross_origin_loopback_for_test: false,
            #[cfg(test)]
            on_connect_poll_registered: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn with_proxy(mut self, proxy: Option<Proxy>) -> Self {
        self.proxy = proxy;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_test_root_cert(mut self, cert_der: &[u8]) -> Result<Self> {
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let mut root_store = RootCertStore::empty();
        root_store
            .add(rustls_pki_types::CertificateDer::from(cert_der.to_vec()))
            .context("adding test root certificate")?;
        let config = ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(ALL_VERSIONS)
            .context("initializing test TLS protocol versions")?
            .with_root_certificates(root_store)
            .with_no_client_auth();
        self.tls_config = Arc::new(config);
        Ok(self)
    }

    #[cfg(test)]
    pub(crate) fn allow_cross_origin_loopback_for_test(mut self) -> Self {
        self.allow_cross_origin_loopback_for_test = true;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_on_connect_poll_registered(
        mut self,
        hook: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        self.on_connect_poll_registered = Some(ConnectPollHook(Arc::new(hook)));
        self
    }

    fn resolve_url(&self, repo: &Repo, filename: &str) -> String {
        format!(
            "{}/{}/resolve/{}/{}",
            self.endpoint,
            repo.url(),
            repo.url_revision(),
            filename
        )
    }

    fn resolve_commit_url(&self, repo: &Repo, commit_hash: &str, filename: &str) -> String {
        format!(
            "{}/{}/resolve/{commit_hash}/{filename}",
            self.endpoint,
            repo.url(),
        )
    }

    fn info_url(&self, repo: &Repo) -> String {
        format!("{}/api/{}", self.endpoint, repo.api_url())
    }

    pub(crate) fn get(&self, repo: &Repo, filename: &str, deadline: Instant) -> Result<PathBuf> {
        let cache_repo = self.cache.repo(repo.clone());
        // When the caller requested an exact full commit hash, resolve directly
        // under `snapshots/<commit>` rather than consulting `refs/<commit>`, so
        // a stale or poisoned `refs/<A> -> <B>` pointer cannot redirect exact
        // commit lookups to a different snapshot.
        if validate_commit_hash(repo.revision()).is_ok() {
            let mut pointer_path = cache_repo.pointer_path(repo.revision());
            pointer_path.push(filename);
            if pointer_path.exists() {
                return Ok(pointer_path);
            }
            return self.download(repo, filename, deadline);
        }
        let ref_path = self
            .cache
            .path()
            .join(repo.folder_name())
            .join("refs")
            .join(repo.revision());
        match std::fs::read_to_string(&ref_path) {
            Ok(commit_hash) => {
                validate_commit_hash(&commit_hash).with_context(|| {
                    format!(
                        "cached HuggingFace ref {} contains invalid commit hash {commit_hash:?}",
                        ref_path.display()
                    )
                })?;
                let mut pointer_path = cache_repo.pointer_path(&commit_hash);
                pointer_path.push(filename);
                if pointer_path.exists() {
                    return Ok(pointer_path);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("reading cached HuggingFace ref {}", ref_path.display())
                });
            }
        }
        self.download(repo, filename, deadline)
    }

    /// Resolve `filename` from one exact snapshot `commit_hash` without re-reading
    /// floating `refs/main`. Checks `snapshots/<commit_hash>/<filename>` directly
    /// first so locally cached unpinned snapshots (which only write `refs/main`,
    /// not `refs/<commit_hash>`) remain usable offline, and downloads pinned to
    /// `commit_hash` on a cache miss.
    pub(crate) fn get_at_commit(
        &self,
        repo_id: &str,
        commit_hash: &str,
        filename: &str,
        deadline: Instant,
    ) -> Result<PathBuf> {
        validate_commit_hash(commit_hash)
            .with_context(|| format!("invalid snapshot commit hash {commit_hash:?}"))?;
        let pinned_repo = Repo::with_revision(
            repo_id.to_string(),
            hf_hub::RepoType::Model,
            commit_hash.to_string(),
        );
        let cache_repo = self.cache.repo(pinned_repo.clone());
        let mut pointer_path = cache_repo.pointer_path(commit_hash);
        pointer_path.push(filename);
        if pointer_path.exists() {
            return Ok(pointer_path);
        }
        self.download(&pinned_repo, filename, deadline)
    }

    pub(crate) fn download(
        &self,
        repo: &Repo,
        filename: &str,
        deadline: Instant,
    ) -> Result<PathBuf> {
        let probe_url = self.resolve_url(repo, filename);
        let metadata = self.fetch_metadata(&probe_url, deadline)?;
        // When the caller requested an exact full commit hash, verify the server's
        // reported commit BEFORE staging blobs or publishing snapshots/refs so a
        // mismatched response cannot pollute `snapshots/<B>` or `refs/<A> -> <B>`.
        if validate_commit_hash(repo.revision()).is_ok() {
            ensure!(
                metadata.commit_hash == repo.revision(),
                "HuggingFace returned commit {} for {filename} while exact commit {} was requested",
                metadata.commit_hash,
                repo.revision()
            );
        }
        // Bind the transfer to the exact immutable commit observed during the
        // metadata probe so floating refs cannot swap representations mid-resume.
        let pinned_url = self.resolve_commit_url(repo, &metadata.commit_hash, filename);

        let cache_repo = self.cache.repo(repo.clone());
        let etag_is_strong_sha256 = !metadata.etag_is_weak && is_sha256_hex(&metadata.etag);
        let staging_key = if etag_is_strong_sha256 {
            metadata.etag.clone()
        } else {
            let kind = if metadata.etag_is_weak {
                "weak"
            } else {
                "opaque"
            };
            scoped_artifact_key(
                kind,
                &self.origin,
                repo,
                &metadata.commit_hash,
                filename,
                &metadata.etag,
            )
        };
        let staging_base = cache_repo.blob_path(&staging_key);
        let blobs_dir = staging_base
            .parent()
            .context("blob cache path has no parent directory")?;
        std::fs::create_dir_all(blobs_dir)?;

        let staging_lock = BlobLock::acquire(&staging_base, deadline)?;
        let final_blob_path = if etag_is_strong_sha256
            && blob_matches_metadata(&staging_base, &metadata, deadline)?
        {
            staging_base.clone()
        } else {
            let part_path = part_file_path(&staging_base);
            let provenance_scope = ProvenanceScope {
                origin: &self.origin,
                repo_url: repo.url(),
                filename,
            };
            let downloaded_sha256 = self.download_resumable(
                &pinned_url,
                &part_path,
                &staging_base,
                &metadata,
                &provenance_scope,
                deadline,
            )?;
            if etag_is_strong_sha256 {
                staging_base.clone()
            } else {
                // Publish weak and opaque downloads under immutable content-addressed
                // `blobs/<sha256>` paths so distinct contents sharing a tag never clobber
                // existing snapshot symlinks.
                let content_blob_path = cache_repo.blob_path(&downloaded_sha256);
                let _content_lock = BlobLock::acquire(&content_blob_path, deadline)?;
                let already_present = std::fs::metadata(&content_blob_path)
                    .ok()
                    .is_some_and(|m| m.is_file() && m.len() == metadata.size)
                    && verify_cached_blob_sha256(&content_blob_path, &downloaded_sha256, deadline)?;
                if already_present {
                    let _ = std::fs::remove_file(&part_path);
                } else {
                    let _ = remaining_timeout(deadline)?;
                    std::fs::rename(&part_path, &content_blob_path).with_context(|| {
                        format!(
                            "renaming downloaded blob {} to {}",
                            part_path.display(),
                            content_blob_path.display()
                        )
                    })?;
                }
                content_blob_path
            }
        };
        drop(staging_lock);

        let _ = remaining_timeout(deadline)?;
        let mut pointer_path = cache_repo.pointer_path(&metadata.commit_hash);
        pointer_path.push(filename);
        if let Some(parent) = pointer_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let _ = remaining_timeout(deadline)?;
        symlink_or_rename(&final_blob_path, &pointer_path)?;
        let _ = remaining_timeout(deadline)?;
        let ref_path = self
            .cache
            .path()
            .join(repo.folder_name())
            .join("refs")
            .join(repo.revision());
        write_ref_atomically(&ref_path, &metadata.commit_hash)?;

        ensure!(
            pointer_path.exists(),
            "downloaded snapshot path {} does not exist after linking",
            pointer_path.display()
        );
        Ok(pointer_path)
    }

    pub(crate) fn repo_info(&self, repo: &Repo, deadline: Instant) -> Result<RepoInfo> {
        let url = self.info_url(repo);
        let (_, response) =
            self.get_following_redirects(&url, None, None, None, false, deadline)?;
        let (_, body) = response.into_parts();
        let mut reader = body.into_reader();
        let mut bytes = Vec::new();
        copy_body_with_deadline(&mut reader, &mut bytes, Some(MAX_REPO_INFO_BYTES), deadline)?;
        parse_repo_info_json(&bytes)
    }

    fn fetch_metadata(&self, url: &str, deadline: Instant) -> Result<FileMetadata> {
        let policy = self.origin_policy();
        let mut current_uri = parse_http_uri(url)?;
        let mut current_origin = Origin::from_uri(&current_uri)?;
        policy.validate_hop(None, &current_origin)?;

        // Follow only relative URI references while collecting hub metadata headers
        // (matching huggingface_hub's metadata probe before jumping to a CDN).
        let mut redirects = 0usize;
        let response = loop {
            let response = self.single_hop_get(
                &current_uri,
                &current_origin,
                &policy,
                Some("bytes=0-0"),
                None,
                true,
                deadline,
            )?;

            if is_redirect_status(response.status())
                && let Some(location) = response.headers().get("location")
            {
                let location_str = std::str::from_utf8(location.as_bytes())
                    .map_err(|_| anyhow::anyhow!("invalid UTF-8 in Location header"))?;
                if is_relative_location(location_str) {
                    redirects += 1;
                    ensure!(
                        redirects <= MAX_REDIRECTS,
                        "too many relative redirects ({redirects}) while fetching metadata"
                    );
                    let next_uri = resolve_redirect_uri(&current_uri, location_str)?;
                    let next_origin = Origin::from_uri(&next_uri)?;
                    policy.validate_hop(Some(&current_origin), &next_origin)?;
                    current_uri = next_uri;
                    current_origin = next_origin;
                    continue;
                }
            }
            break response;
        };

        let raw_etag = response
            .headers()
            .get("x-linked-etag")
            .or_else(|| response.headers().get("etag"))
            .context("Header etag is missing")?;
        let parsed_etag = parse_etag_header(raw_etag)?;
        validate_etag(&parsed_etag.value)?;

        let raw_commit = response
            .headers()
            .get("x-repo-commit")
            .context("Header x-repo-commit is missing")?;
        let commit_hash = std::str::from_utf8(raw_commit.as_bytes())
            .map_err(|_| anyhow::anyhow!("Header x-repo-commit is invalid"))?
            .trim()
            .to_string();
        validate_commit_hash(&commit_hash)?;

        let size_response = if is_redirect_status(response.status()) {
            let location = response
                .headers()
                .get("location")
                .context("redirect response is missing Location header")?;
            let location_str = std::str::from_utf8(location.as_bytes())
                .map_err(|_| anyhow::anyhow!("invalid UTF-8 in redirect Location header"))?;
            let next_uri = resolve_redirect_uri(&current_uri, location_str)?;
            drop(response);
            let (_, resp) = self.get_following_redirects_from(
                next_uri,
                Some(&current_origin),
                &policy,
                Some("bytes=0-0"),
                None,
                None,
                true,
                deadline,
            )?;
            resp
        } else {
            response
        };

        let size = parse_response_size(&size_response)?;
        Ok(FileMetadata {
            commit_hash,
            etag: parsed_etag.value,
            etag_is_weak: parsed_etag.is_weak,
            size,
        })
    }

    /// Downloads `url` into `part_path` and returns the verified lowercase SHA-256
    /// hex digest of the completed bytes. For strong SHA-256 ETags, atomically
    /// renames `part_path` to `staging_base` (`blobs/<etag>`); for weak/opaque
    /// ETags, leaves the verified file at `part_path` so the caller can publish it
    /// under its immutable content-addressed `blobs/<sha256>` path.
    fn download_resumable(
        &self,
        url: &str,
        part_path: &Path,
        staging_base: &Path,
        metadata: &FileMetadata,
        scope: &ProvenanceScope<'_>,
        deadline: Instant,
    ) -> Result<String> {
        let filename = scope.filename;
        let provenance_path = part_provenance_path(staging_base);
        let etag_is_sha256 = !metadata.etag_is_weak && is_sha256_hex(&metadata.etag);
        // At most two attempts inside one call: attempt 0 may try Range resume
        // from a proven `.part`, and if validation or SHA-256 fails, attempt 1
        // truncates and performs a clean download from byte 0.
        let mut force_restart = false;
        for attempt in 0..2 {
            let _ = remaining_timeout(deadline)?;
            let mut file = OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(part_path)
                .with_context(|| {
                    format!("opening partial download file {}", part_path.display())
                })?;

            let existing_len = if force_restart {
                let _ = std::fs::remove_file(&provenance_path);
                file.set_len(0)?;
                file.seek(SeekFrom::Start(0))?;
                0
            } else {
                file.metadata()?.len()
            };

            let mut content_hasher: Option<Sha256> = None;
            let mut resume_offset = if existing_len > metadata.size || metadata.etag_is_weak {
                // Weak ETags cannot validate byte ranges (RFC 9110 §13.1.5 / §14.2).
                let _ = std::fs::remove_file(&provenance_path);
                file.set_len(0)?;
                file.seek(SeekFrom::Start(0))?;
                0
            } else if existing_len == metadata.size && metadata.size > 0 {
                // Only promote an already full-sized `.part` if we can verify its
                // cryptographic SHA-256 digest against a strong probed ETag.
                if etag_is_sha256 && verify_file_sha256(part_path, &metadata.etag, deadline)? {
                    drop(file);
                    let _ = std::fs::remove_file(&provenance_path);
                    let _ = remaining_timeout(deadline)?;
                    std::fs::rename(part_path, staging_base).with_context(|| {
                        format!(
                            "renaming verified partial {} to {}",
                            part_path.display(),
                            staging_base.display()
                        )
                    })?;
                    return Ok(metadata.etag.clone());
                }
                let _ = std::fs::remove_file(&provenance_path);
                file.set_len(0)?;
                file.seek(SeekFrom::Start(0))?;
                0
            } else if existing_len > 0 {
                if etag_is_sha256 {
                    // Full file digest will authenticate both prefix and resumed suffix.
                    existing_len
                } else if let Some(verified_hasher) = PartProvenance::load_verified(
                    &provenance_path,
                    part_path,
                    metadata,
                    scope,
                    existing_len,
                    deadline,
                )? {
                    content_hasher = Some(verified_hasher);
                    existing_len
                } else {
                    // Opaque ETag without origin/artifact/commit-bound + prefix-hash provenance: restart from 0.
                    let _ = std::fs::remove_file(&provenance_path);
                    file.set_len(0)?;
                    file.seek(SeekFrom::Start(0))?;
                    0
                }
            } else {
                0
            };

            let attempted_resume = resume_offset > 0;
            let range_header = attempted_resume.then(|| format!("bytes={resume_offset}-"));
            let if_range = attempted_resume.then(|| format!("\"{}\"", metadata.etag));
            let validator = Some(ResumeValidation {
                expected_etag: &metadata.etag,
                expected_etag_is_weak: metadata.etag_is_weak,
                expected_commit: &metadata.commit_hash,
                require_commit_header: attempted_resume,
            });

            let (final_origin, response) = match self.get_following_redirects(
                url,
                range_header.as_deref(),
                if_range.as_deref(),
                validator,
                true,
                deadline,
            ) {
                Ok(pair) => pair,
                Err(err)
                    if attempted_resume
                        && attempt == 0
                        && err.chain().any(|c| c.is::<ResumeValidatorMismatch>()) =>
                {
                    force_restart = true;
                    continue;
                }
                Err(err) => return Err(err),
            };

            if attempted_resume {
                match response.status() {
                    StatusCode::PARTIAL_CONTENT => {
                        let range_ok =
                            validate_resume_content_range(&response, resume_offset, metadata.size);
                        let validator_ok = validate_resume_response_etag(
                            &response,
                            &final_origin,
                            &self.origin,
                            &metadata.etag,
                        );
                        if range_ok.is_err() || validator_ok.is_err() {
                            if attempt == 0 {
                                force_restart = true;
                                continue;
                            }
                            range_ok?;
                            validator_ok?;
                        }
                        file.seek(SeekFrom::End(0))?;
                    }
                    StatusCode::OK => {
                        // Server declined Range (or If-Range failed) and returned the full file.
                        let _ = std::fs::remove_file(&provenance_path);
                        file.set_len(0)?;
                        file.seek(SeekFrom::Start(0))?;
                        resume_offset = 0;
                        content_hasher = None;
                    }
                    other => {
                        bail!("unexpected HTTP status {other} while resuming {filename}");
                    }
                }
            } else {
                ensure!(
                    response.status() == StatusCode::OK,
                    "unexpected HTTP status {} while downloading {filename}",
                    response.status()
                );
                let _ = std::fs::remove_file(&provenance_path);
                file.set_len(0)?;
                file.seek(SeekFrom::Start(0))?;
            }

            let track_provenance = !metadata.etag_is_weak && !etag_is_sha256;
            let hash_stream = !etag_is_sha256;
            if hash_stream {
                let _ = std::fs::remove_file(&provenance_path);
                if content_hasher.is_none() {
                    content_hasher = Some(Sha256::new());
                }
            }

            let remaining_expected = metadata
                .size
                .checked_sub(resume_offset)
                .context("resume offset exceeds expected file size")?;
            let (_, body) = response.into_parts();
            let mut reader = body.into_reader();
            let copy_res = copy_body_with_deadline_hashed(
                &mut reader,
                &mut file,
                Some(remaining_expected),
                deadline,
                content_hasher.as_mut(),
            );
            let written = match copy_res {
                Ok(written) => written,
                Err((written_now, err)) => {
                    let _ = file.flush();
                    if track_provenance
                        && let Some(hasher) = content_hasher
                        && let Some(partial_len) = resume_offset.checked_add(written_now)
                        && partial_len > 0
                        && partial_len < metadata.size
                        && file.metadata().is_ok_and(|m| m.len() == partial_len)
                    {
                        let _ = PartProvenance::write(
                            &provenance_path,
                            metadata,
                            scope,
                            partial_len,
                            &hex::encode(hasher.finalize()),
                        );
                    }
                    return Err(err);
                }
            };
            file.flush()?;

            let total = resume_offset
                .checked_add(written)
                .context("downloaded byte count overflow")?;
            if total != metadata.size {
                if track_provenance
                    && let Some(hasher) = content_hasher
                    && total > 0
                    && total < metadata.size
                    && file.metadata().is_ok_and(|m| m.len() == total)
                {
                    let _ = PartProvenance::write(
                        &provenance_path,
                        metadata,
                        scope,
                        total,
                        &hex::encode(hasher.finalize()),
                    );
                }
                bail!(
                    "downloaded {total} bytes for {filename}, expected {}",
                    metadata.size
                );
            }
            drop(file);

            if etag_is_sha256 {
                if !verify_file_sha256(part_path, &metadata.etag, deadline)? {
                    if attempted_resume && attempt == 0 {
                        force_restart = true;
                        continue;
                    }
                    let _ = std::fs::remove_file(&provenance_path);
                    let _ = std::fs::remove_file(part_path);
                    bail!(
                        "downloaded {filename} failed SHA-256 verification against ETag {}",
                        metadata.etag
                    );
                }
                let _ = std::fs::remove_file(&provenance_path);
                let _ = remaining_timeout(deadline)?;
                std::fs::rename(part_path, staging_base).with_context(|| {
                    format!(
                        "renaming downloaded blob {} to {}",
                        part_path.display(),
                        staging_base.display()
                    )
                })?;
                return Ok(metadata.etag.clone());
            }

            let _ = std::fs::remove_file(&provenance_path);
            let final_digest = hex::encode(
                content_hasher
                    .expect("non-SHA256 downloads always hash streamed bytes")
                    .finalize(),
            );
            let _ = remaining_timeout(deadline)?;
            return Ok(final_digest);
        }

        bail!("failed to download {filename} after clean restart from byte 0")
    }

    fn get_following_redirects(
        &self,
        url: &str,
        range: Option<&str>,
        if_range: Option<&str>,
        validator: Option<ResumeValidation<'_>>,
        raw_identity: bool,
        deadline: Instant,
    ) -> Result<(Origin, ureq::http::Response<ureq::Body>)> {
        let policy = self.origin_policy();
        let initial_uri = parse_http_uri(url)?;
        self.get_following_redirects_from(
            initial_uri,
            None,
            &policy,
            range,
            if_range,
            validator,
            raw_identity,
            deadline,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "redirect loop threads hop origin, policy, range/validator, and deadline"
    )]
    fn get_following_redirects_from(
        &self,
        mut current_uri: Uri,
        mut previous_origin: Option<&Origin>,
        policy: &OriginPolicy,
        range: Option<&str>,
        if_range: Option<&str>,
        validator: Option<ResumeValidation<'_>>,
        raw_identity: bool,
        deadline: Instant,
    ) -> Result<(Origin, ureq::http::Response<ureq::Body>)> {
        let mut owned_prev: Option<Origin> = previous_origin.cloned();
        for _ in 0..=MAX_REDIRECTS {
            let current_origin = Origin::from_uri(&current_uri)?;
            policy.validate_hop(owned_prev.as_ref().or(previous_origin), &current_origin)?;

            let hop_if_range = if policy.allows_credentials_for(&current_origin) {
                if_range
            } else {
                None
            };
            let response = self.single_hop_get(
                &current_uri,
                &current_origin,
                policy,
                range,
                hop_if_range,
                raw_identity,
                deadline,
            )?;

            if let Some(v) = validator
                && current_origin == self.origin
            {
                validate_origin_hop_headers(&response, v)?;
            }

            if !is_redirect_status(response.status()) {
                return Ok((current_origin, response));
            }

            let location = response
                .headers()
                .get("location")
                .context("redirect response is missing Location header")?;
            let location_str = std::str::from_utf8(location.as_bytes())
                .map_err(|_| anyhow::anyhow!("invalid UTF-8 in redirect Location header"))?;
            let next_uri = resolve_redirect_uri(&current_uri, location_str)?;
            // Drop redirect response immediately without consuming any redirect body.
            drop(response);
            owned_prev = Some(current_origin);
            previous_origin = None;
            current_uri = next_uri;
        }
        bail!("too many redirects (exceeded {MAX_REDIRECTS} hops)")
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single hop takes URI, origin, policy, conditional headers, and deadline"
    )]
    fn single_hop_get(
        &self,
        uri: &Uri,
        target_origin: &Origin,
        policy: &OriginPolicy,
        range: Option<&str>,
        if_range: Option<&str>,
        raw_identity: bool,
        deadline: Instant,
    ) -> Result<ureq::http::Response<ureq::Body>> {
        let rem = remaining_timeout(deadline)?;
        let control = codesage_protocol::work::current();

        // Check proxy mode BEFORE any resolution/dialing so unsupported proxies
        // (SOCKS and HTTPS) fail closed immediately without touching the network.
        let active_http_proxy = self.active_http_proxy_for(uri)?;

        // Always resolve and validate destination IPs locally BEFORE dialing
        // either directly or through an HTTP CONNECT proxy.
        let validated_target_addrs =
            resolve_and_validate_target(target_origin, policy, deadline, control.as_ref())
                .map_err(map_ureq_error)?;

        let agent = self.build_hop_agent(
            validated_target_addrs,
            active_http_proxy,
            rem,
            deadline,
            control,
        );

        let mut cfg = agent
            .get(uri.to_string())
            .header("User-Agent", USER_AGENT_VALUE)
            .config();
        if raw_identity {
            cfg = cfg.accept_encoding("");
        }
        let mut req = cfg.build();
        if policy.allows_credentials_for(target_origin)
            && let Some(token) = &self.token
        {
            req = req.header("Authorization", &format!("Bearer {token}"));
        }
        if let Some(range) = range {
            req = req.header("Range", range);
        }
        if let Some(if_range) = if_range {
            req = req.header("If-Range", if_range);
        }

        match req.call() {
            Ok(response) => {
                codesage_protocol::work::checkpoint()?;
                Ok(response)
            }
            Err(err) => Err(map_ureq_error(err)),
        }
    }

    fn active_http_proxy_for(&self, uri: &Uri) -> Result<Option<ActiveHttpProxy>> {
        let Some(proxy) = &self.proxy else {
            return Ok(None);
        };
        if proxy.is_no_proxy(uri) {
            return Ok(None);
        }
        match proxy.protocol() {
            ProxyProtocol::Http => {
                let proxy_origin =
                    Origin::from_uri(proxy.uri()).context("invalid HTTP proxy URI configured")?;
                let auth_header = if proxy.username().is_some() || proxy.password().is_some() {
                    let user = proxy.username().unwrap_or_default();
                    let pass = proxy.password().unwrap_or_default();
                    Some(format!(
                        "Basic {}",
                        base64_encode(format!("{user}:{pass}").as_bytes())
                    ))
                } else {
                    None
                };
                Ok(Some(ActiveHttpProxy {
                    origin: proxy_origin,
                    auth_header,
                }))
            }
            ProxyProtocol::Https => bail!(
                "HTTPS proxies (https://...) are not supported for HuggingFace downloads because \
                 nested origin TLS over an HTTPS proxy tunnel is unsupported; use an HTTP CONNECT \
                 proxy (http://...) or bypass via NO_PROXY"
            ),
            ProxyProtocol::Socks4
            | ProxyProtocol::Socks4A
            | ProxyProtocol::Socks5
            | ProxyProtocol::Socks5h => bail!(
                "SOCKS proxies are not supported for bounded HuggingFace downloads because the \
                 SOCKS handshake cannot be time-bounded; use an HTTP CONNECT proxy (http://...) \
                 or bypass via NO_PROXY"
            ),
            other => bail!("unsupported proxy protocol: {other:?}"),
        }
    }

    fn origin_policy(&self) -> OriginPolicy {
        #[cfg(test)]
        {
            let mut policy = OriginPolicy::new(self.origin.clone());
            policy.allow_cross_origin_loopback_for_test = self.allow_cross_origin_loopback_for_test;
            policy
        }
        #[cfg(not(test))]
        {
            OriginPolicy::new(self.origin.clone())
        }
    }

    fn build_hop_agent(
        &self,
        validated_target_addrs: Vec<SocketAddr>,
        active_http_proxy: Option<ActiveHttpProxy>,
        timeout: Duration,
        deadline: Instant,
        control: Option<WorkControl>,
    ) -> Agent {
        // Proxy is set to `None` in ureq's Config so ureq always formats origin-form
        // requests with the original Host header and runs RustlsConnector for `https://`
        // origins (SNI + cert verification), while ValidatedHttpProxyConnector tunnels
        // CONNECT <validated_ip>:<port> when an HTTP proxy is active.
        let config = Config::builder()
            .tls_config(TlsConfig::builder().provider(TlsProvider::Rustls).build())
            .proxy(None)
            .max_redirects(0)
            .max_idle_connections(0)
            .timeout_global(Some(timeout))
            .timeout_resolve(Some(timeout))
            .timeout_connect(Some(timeout))
            .timeout_send_request(Some(timeout))
            .timeout_recv_response(Some(timeout))
            .timeout_recv_body(Some(timeout))
            .build();

        let connector = ()
            .chain(ValidatedHttpProxyConnector {
                proxy: active_http_proxy,
                deadline,
                control: control.clone(),
                #[cfg(test)]
                on_connect_poll_registered: self.on_connect_poll_registered.clone(),
            })
            .chain(DeadlineTcpConnector {
                deadline,
                control: control.clone(),
                #[cfg(test)]
                on_connect_poll_registered: self.on_connect_poll_registered.clone(),
            })
            .chain(Ipv6AwareRustlsConnector {
                config: Arc::clone(&self.tls_config),
            });

        let resolver = StaticValidatedResolver {
            addrs: validated_target_addrs,
        };

        Agent::with_parts(config, connector, resolver)
    }
}

#[derive(Clone)]
struct ActiveHttpProxy {
    origin: Origin,
    auth_header: Option<String>,
}

impl fmt::Debug for ActiveHttpProxy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActiveHttpProxy")
            .field("origin", &self.origin)
            .field("has_auth", &self.auth_header.is_some())
            .finish()
    }
}

/// Rustls connector that unbrackets IPv6 URI literals (`[::1]` -> `::1`) when
/// constructing `ServerName` for certificate verification, while keeping the
/// bracketed authority intact for `CONNECT` and HTTP `Host` headers.
#[derive(Debug)]
struct Ipv6AwareRustlsConnector {
    config: Arc<ClientConfig>,
}

fn server_name_from_uri(uri: &Uri) -> Result<ServerName<'static>, ureq::Error> {
    let raw_host = uri.authority().ok_or(ureq::Error::HostNotFound)?.host();
    let unbracketed = strip_ipv6_brackets(raw_host);
    ServerName::try_from(unbracketed.to_string())
        .map_err(|_| ureq::Error::Tls("Rustls invalid server name error"))
}

impl<In: Transport> Connector<In> for Ipv6AwareRustlsConnector {
    type Out = Either<In, RustlsTlsTransport>;

    fn connect(
        &self,
        details: &ConnectionDetails,
        chained: Option<In>,
    ) -> Result<Option<Self::Out>, ureq::Error> {
        let Some(transport) = chained else {
            return Err(ureq::Error::ConnectionFailed);
        };
        if !details.needs_tls() || transport.is_tls() {
            return Ok(Some(Either::A(transport)));
        }

        let server_name = server_name_from_uri(details.uri)?;
        let conn = ClientConnection::new(Arc::clone(&self.config), server_name)
            .map_err(|e| ureq::Error::Other(Box::new(e)))?;
        let stream = StreamOwned {
            conn,
            sock: TransportAdapter::new(transport.boxed()),
        };
        let buffers = LazyBuffers::new(
            details.config.input_buffer_size(),
            details.config.output_buffer_size(),
        );
        Ok(Some(Either::B(RustlsTlsTransport { buffers, stream })))
    }
}

struct RustlsTlsTransport {
    buffers: LazyBuffers,
    stream: StreamOwned<ClientConnection, TransportAdapter>,
}

impl fmt::Debug for RustlsTlsTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RustlsTlsTransport")
            .field("chained", &self.stream.sock.inner())
            .finish()
    }
}

impl Transport for RustlsTlsTransport {
    fn buffers(&mut self) -> &mut dyn Buffers {
        &mut self.buffers
    }

    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), ureq::Error> {
        self.stream.get_mut().set_timeout(timeout);
        let output = &self.buffers.output()[..amount];
        self.stream.write_all(output)?;
        Ok(())
    }

    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, ureq::Error> {
        self.stream.get_mut().set_timeout(timeout);
        let input = self.buffers.input_append_buf();
        let amount = self.stream.read(input)?;
        self.buffers.input_appended(amount);
        Ok(amount > 0)
    }

    fn is_open(&mut self) -> bool {
        false
    }

    fn is_tls(&self) -> bool {
        true
    }
}

#[derive(Debug)]
struct StaticValidatedResolver {
    addrs: Vec<SocketAddr>,
}

impl Resolver for StaticValidatedResolver {
    fn resolve(
        &self,
        _uri: &Uri,
        config: &Config,
        _timeout: NextTimeout,
    ) -> Result<ResolvedSocketAddrs, ureq::Error> {
        let mut out = self.empty();
        for addr in config
            .ip_family()
            .keep_wanted(self.addrs.iter().copied())
            .take(16)
        {
            out.push(addr);
        }
        if out.is_empty() {
            Err(ureq::Error::HostNotFound)
        } else {
            Ok(out)
        }
    }
}

fn resolve_and_validate_target(
    target: &Origin,
    policy: &OriginPolicy,
    deadline: Instant,
    control: Option<&WorkControl>,
) -> Result<Vec<SocketAddr>, ureq::Error> {
    let _ = check_transport_budget(deadline, control)?;
    let raw_addrs: Vec<SocketAddr> = if let Ok(ip) = target.host.parse::<IpAddr>() {
        vec![SocketAddr::new(ip, target.port)]
    } else {
        resolve_host_bounded(&target.host, target.port, deadline, control)?
    };
    if raw_addrs.is_empty() {
        return Err(ureq::Error::HostNotFound);
    }
    let mut validated = Vec::with_capacity(raw_addrs.len().min(16));
    for addr in raw_addrs.into_iter().take(16) {
        if let Err(err) = policy.validate_target_ip(target, addr.ip()) {
            return Err(ureq::Error::Other(err.into_boxed_dyn_error()));
        }
        validated.push(addr);
    }
    Ok(validated)
}

fn resolve_host_bounded(
    host: &str,
    port: u16,
    deadline: Instant,
    control: Option<&WorkControl>,
) -> Result<Vec<SocketAddr>, ureq::Error> {
    let target = (host.to_string(), port);
    let (tx, rx) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let _ = tx.send(target.to_socket_addrs().map(Iterator::collect::<Vec<_>>));
    });

    loop {
        let rem = check_transport_budget(deadline, control)?;
        match rx.recv_timeout(rem.min(RESOLVE_POLL_SLICE)) {
            Ok(Ok(addrs)) => return Ok(addrs),
            Ok(Err(err)) => return Err(ureq::Error::Io(err)),
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(ureq::Error::HostNotFound),
        }
    }
}

/// Tunnels through an explicitly configured `http://` CONNECT proxy to the
/// already-validated target `SocketAddr`, preserving the target's hostname for
/// the inner HTTP `Host` header and TLS SNI. The private-IP allowance applies
/// ONLY here when dialing the proxy server itself.
struct ValidatedHttpProxyConnector {
    proxy: Option<ActiveHttpProxy>,
    deadline: Instant,
    control: Option<WorkControl>,
    #[cfg(test)]
    on_connect_poll_registered: Option<ConnectPollHook>,
}

impl fmt::Debug for ValidatedHttpProxyConnector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ValidatedHttpProxyConnector")
            .field("proxy", &self.proxy)
            .finish()
    }
}

impl<In: Transport> Connector<In> for ValidatedHttpProxyConnector {
    type Out = Either<In, DeadlineTcpTransport>;

    fn connect(
        &self,
        details: &ConnectionDetails,
        chained: Option<In>,
    ) -> Result<Option<Self::Out>, ureq::Error> {
        if let Some(transport) = chained {
            return Ok(Some(Either::A(transport)));
        }
        let Some(proxy) = &self.proxy else {
            return Ok(None);
        };
        if details.addrs.is_empty() {
            return Err(ureq::Error::HostNotFound);
        }

        // Dial the proxy itself (local/private proxy addresses are explicitly allowed).
        let proxy_addrs = if let Ok(ip) = proxy.origin.host.parse::<IpAddr>() {
            vec![SocketAddr::new(ip, proxy.origin.port)]
        } else {
            resolve_host_bounded(
                &proxy.origin.host,
                proxy.origin.port,
                self.deadline,
                self.control.as_ref(),
            )?
        };
        if proxy_addrs.is_empty() {
            return Err(ureq::Error::HostNotFound);
        }

        let mut last_err = None;
        for &target_addr in details.addrs.iter() {
            let mut transport = dial_tcp_addrs(
                &proxy_addrs,
                details.config,
                self.deadline,
                self.control.as_ref(),
                #[cfg(test)]
                self.on_connect_poll_registered.as_ref(),
            )?;

            let connect_authority = format_socket_authority(target_addr);
            let mut req = format!(
                "CONNECT {connect_authority} HTTP/1.1\r\n\
                 Host: {connect_authority}\r\n\
                 User-Agent: {USER_AGENT_VALUE}\r\n\
                 Proxy-Connection: Keep-Alive\r\n"
            );
            if let Some(auth) = &proxy.auth_header {
                req.push_str(&format!("Proxy-Authorization: {auth}\r\n"));
            }
            req.push_str("\r\n");

            write_all_transport(&mut transport, req.as_bytes(), details.timeout)?;
            match read_connect_proxy_response(&mut transport, details.timeout) {
                Ok(()) => return Ok(Some(Either::B(transport))),
                Err((true, err)) => {
                    last_err = Some(err);
                    continue;
                }
                Err((false, err)) => return Err(err),
            }
        }

        Err(last_err.unwrap_or(ureq::Error::HostNotFound))
    }
}

fn format_socket_authority(addr: SocketAddr) -> String {
    match addr {
        SocketAddr::V4(v4) => format!("{}:{}", v4.ip(), v4.port()),
        SocketAddr::V6(v6) => format!("[{}]:{}", v6.ip(), v6.port()),
    }
}

fn write_all_transport(
    transport: &mut DeadlineTcpTransport,
    data: &[u8],
    timeout: NextTimeout,
) -> Result<(), ureq::Error> {
    let mut offset = 0usize;
    while offset < data.len() {
        let out = transport.buffers().output();
        let n = (data.len() - offset).min(out.len());
        out[..n].copy_from_slice(&data[offset..offset + n]);
        transport.transmit_output(n, timeout)?;
        offset += n;
    }
    Ok(())
}

/// Returns `Err((retryable_for_next_target_ip, error))`.
fn read_connect_proxy_response<T: Transport>(
    transport: &mut T,
    timeout: NextTimeout,
) -> Result<(), (bool, ureq::Error)> {
    loop {
        let cur_len = transport.buffers().input().len();
        if cur_len >= MAX_PROXY_HEADER_BYTES || transport.buffers().input_append_buf().is_empty() {
            return Err((
                false,
                ureq::Error::LargeResponseHeader(cur_len, MAX_PROXY_HEADER_BYTES),
            ));
        }
        let made_progress = transport.await_input(timeout).map_err(|e| (false, e))?;
        let input = transport.buffers().input();
        if let Some(header_end) = find_header_end(input) {
            if header_end > MAX_PROXY_HEADER_BYTES {
                return Err((
                    false,
                    ureq::Error::LargeResponseHeader(header_end, MAX_PROXY_HEADER_BYTES),
                ));
            }
            let header_bytes = &input[..header_end];
            let status_line_end = header_bytes
                .windows(2)
                .position(|w| w == b"\r\n")
                .unwrap_or(header_bytes.len());
            let status_line =
                std::str::from_utf8(&header_bytes[..status_line_end]).map_err(|_| {
                    (
                        false,
                        ureq::Error::ConnectProxyFailed("invalid proxy status line".into()),
                    )
                })?;
            let mut parts = status_line.split_whitespace();
            let http_ver = parts.next().unwrap_or("");
            let code_str = parts.next().unwrap_or("");
            let code: u16 = code_str.parse().map_err(|_| {
                (
                    false,
                    ureq::Error::ConnectProxyFailed(format!(
                        "malformed proxy status: {status_line}"
                    )),
                )
            })?;
            if !http_ver.starts_with("HTTP/1.") {
                return Err((
                    false,
                    ureq::Error::ConnectProxyFailed(format!(
                        "unsupported proxy HTTP version: {status_line}"
                    )),
                ));
            }
            transport.buffers().input_consume(header_end);
            if (200..300).contains(&code) {
                return Ok(());
            }
            let retryable = matches!(code, 502..=504);
            return Err((
                retryable,
                ureq::Error::ConnectProxyFailed(format!("proxy server responded {code}")),
            ));
        }
        if input.len() >= MAX_PROXY_HEADER_BYTES {
            return Err((
                false,
                ureq::Error::LargeResponseHeader(input.len(), MAX_PROXY_HEADER_BYTES),
            ));
        }
        if !made_progress {
            return Err((
                false,
                ureq::Error::ConnectProxyFailed(
                    "proxy server closed connection before completing CONNECT".into(),
                ),
            ));
        }
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|pos| pos + 4)
}

struct DeadlineTcpConnector {
    deadline: Instant,
    control: Option<WorkControl>,
    #[cfg(test)]
    on_connect_poll_registered: Option<ConnectPollHook>,
}

impl fmt::Debug for DeadlineTcpConnector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeadlineTcpConnector").finish()
    }
}

impl<In: Transport> Connector<In> for DeadlineTcpConnector {
    type Out = Either<In, DeadlineTcpTransport>;

    fn connect(
        &self,
        details: &ConnectionDetails,
        chained: Option<In>,
    ) -> Result<Option<Self::Out>, ureq::Error> {
        if let Some(transport) = chained {
            return Ok(Some(Either::A(transport)));
        }
        let addrs: Vec<SocketAddr> = details.addrs.iter().copied().collect();
        let transport = dial_tcp_addrs(
            &addrs,
            details.config,
            self.deadline,
            self.control.as_ref(),
            #[cfg(test)]
            self.on_connect_poll_registered.as_ref(),
        )?;
        Ok(Some(Either::B(transport)))
    }
}

fn dial_tcp_addrs(
    addrs: &[SocketAddr],
    config: &Config,
    deadline: Instant,
    control: Option<&WorkControl>,
    #[cfg(test)] on_connect_poll_registered: Option<&ConnectPollHook>,
) -> Result<DeadlineTcpTransport, ureq::Error> {
    let mut last_refused = false;
    for &addr in addrs {
        match connect_tcp_cancellable(
            addr,
            deadline,
            control,
            #[cfg(test)]
            on_connect_poll_registered,
        ) {
            Ok(stream) => {
                if config.no_delay() {
                    stream.set_nodelay(true)?;
                }
                let cancel_reg = control.and_then(|ctrl| {
                    let shutdown_sock = stream.try_clone().ok()?;
                    Some(ctrl.on_cancel(Arc::new(move || {
                        let _ = shutdown_sock.shutdown(Shutdown::Both);
                    })))
                });
                let _ = check_transport_budget(deadline, control)?;
                let buffers =
                    LazyBuffers::new(config.input_buffer_size(), config.output_buffer_size());
                return Ok(DeadlineTcpTransport {
                    stream,
                    buffers,
                    deadline,
                    control: control.cloned(),
                    _cancel_reg: cancel_reg,
                    timeout_read: None,
                    timeout_write: None,
                });
            }
            Err(ureq::Error::Io(e)) if e.kind() == io::ErrorKind::ConnectionRefused => {
                last_refused = true;
                continue;
            }
            Err(err) => return Err(err),
        }
    }

    if last_refused {
        Err(ureq::Error::Io(io::Error::new(
            io::ErrorKind::ConnectionRefused,
            "Connection refused",
        )))
    } else {
        Err(ureq::Error::ConnectionFailed)
    }
}

/// Non-blocking TCP connect driven by `mio::Poll` + `mio::Waker` so both hard
/// deadlines and `WorkControl` cancellation abort a pending connect immediately
/// without leaking threads or retaining the daemon's Native lease.
fn connect_tcp_cancellable(
    addr: SocketAddr,
    deadline: Instant,
    control: Option<&WorkControl>,
    #[cfg(test)] on_connect_poll_registered: Option<&ConnectPollHook>,
) -> Result<TcpStream, ureq::Error> {
    let _ = check_transport_budget(deadline, control)?;
    let mut mio_stream = mio::net::TcpStream::connect(addr)?;
    let mut poll = mio::Poll::new()?;
    let mut events = mio::Events::with_capacity(8);
    const SOCK_TOKEN: mio::Token = mio::Token(0);
    const WAKE_TOKEN: mio::Token = mio::Token(1);

    poll.registry()
        .register(&mut mio_stream, SOCK_TOKEN, mio::Interest::WRITABLE)?;

    let _cancel_reg = register_poll_cancel_waker(poll.registry(), WAKE_TOKEN, deadline, control)?;
    #[cfg(test)]
    if let Some(hook) = on_connect_poll_registered {
        (hook.0)();
    }

    loop {
        if !wait_for_poll_token(&mut poll, &mut events, SOCK_TOKEN, deadline, control)? {
            continue;
        }
        if let Some(err) = mio_stream.take_error()? {
            return Err(err.into());
        }
        match mio_stream.peer_addr() {
            Ok(_) => break,
            Err(e) if is_connect_pending_error(&e) => continue,
            Err(e) => return Err(e.into()),
        }
    }

    let _ = poll.registry().deregister(&mut mio_stream);
    let std_stream: TcpStream = mio_stream.into();
    std_stream.set_nonblocking(false)?;
    Ok(std_stream)
}

fn register_poll_cancel_waker(
    registry: &mio::Registry,
    wake_token: mio::Token,
    deadline: Instant,
    control: Option<&WorkControl>,
) -> Result<Option<CancelRegistration>, ureq::Error> {
    let Some(ctrl) = control else {
        return Ok(None);
    };
    let waker = Arc::new(mio::Waker::new(registry, wake_token)?);
    let reg = ctrl.on_cancel(Arc::new(move || {
        let _ = waker.wake();
    }));
    // Re-check after registering so a cancellation racing registration is observed.
    let _ = check_transport_budget(deadline, Some(ctrl))?;
    Ok(Some(reg))
}

fn wait_for_poll_token(
    poll: &mut mio::Poll,
    events: &mut mio::Events,
    target: mio::Token,
    deadline: Instant,
    control: Option<&WorkControl>,
) -> Result<bool, ureq::Error> {
    let rem = check_transport_budget(deadline, control)?;
    match poll.poll(events, Some(rem.min(IO_SLICE_TIMEOUT))) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::Interrupted => {
            let _ = check_transport_budget(deadline, control)?;
            return Ok(false);
        }
        Err(e) => return Err(e.into()),
    }
    let _ = check_transport_budget(deadline, control)?;
    Ok(events.iter().any(|ev| ev.token() == target))
}

fn is_connect_pending_error(err: &io::Error) -> bool {
    if matches!(
        err.kind(),
        io::ErrorKind::NotConnected | io::ErrorKind::WouldBlock
    ) {
        return true;
    }
    #[cfg(target_os = "linux")]
    if err.raw_os_error() == Some(115) {
        return true;
    }
    #[cfg(any(target_os = "macos", target_os = "freebsd", target_os = "openbsd"))]
    if err.raw_os_error() == Some(36) {
        return true;
    }
    false
}

struct DeadlineTcpTransport {
    stream: TcpStream,
    buffers: LazyBuffers,
    deadline: Instant,
    control: Option<WorkControl>,
    _cancel_reg: Option<CancelRegistration>,
    timeout_read: Option<Duration>,
    timeout_write: Option<Duration>,
}

impl fmt::Debug for DeadlineTcpTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeadlineTcpTransport")
            .field("peer", &self.stream.peer_addr().ok())
            .finish()
    }
}

impl Transport for DeadlineTcpTransport {
    fn buffers(&mut self) -> &mut dyn Buffers {
        &mut self.buffers
    }

    fn transmit_output(&mut self, amount: usize, _timeout: NextTimeout) -> Result<(), ureq::Error> {
        let mut written = 0usize;
        while written < amount {
            let rem = check_transport_budget(self.deadline, self.control.as_ref())?;
            let slice = rem.min(IO_SLICE_TIMEOUT);
            if self.timeout_write != Some(slice) {
                self.stream.set_write_timeout(Some(slice))?;
                self.timeout_write = Some(slice);
            }
            let chunk = &self.buffers.output()[written..amount];
            match self.stream.write(chunk) {
                Ok(0) => {
                    let _ = check_transport_budget(self.deadline, self.control.as_ref())?;
                    return Err(ureq::Error::Io(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "failed to write whole buffer",
                    )));
                }
                Ok(n) => {
                    written += n;
                    let _ = check_transport_budget(self.deadline, self.control.as_ref())?;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    continue;
                }
                Err(e) => {
                    let _ = check_transport_budget(self.deadline, self.control.as_ref())?;
                    return Err(e.into());
                }
            }
        }
        Ok(())
    }

    fn await_input(&mut self, _timeout: NextTimeout) -> Result<bool, ureq::Error> {
        loop {
            let rem = check_transport_budget(self.deadline, self.control.as_ref())?;
            let slice = rem.min(IO_SLICE_TIMEOUT);
            if self.timeout_read != Some(slice) {
                self.stream.set_read_timeout(Some(slice))?;
                self.timeout_read = Some(slice);
            }
            let input = self.buffers.input_append_buf();
            match self.stream.read(input) {
                Ok(amount) => {
                    let _ = check_transport_budget(self.deadline, self.control.as_ref())?;
                    self.buffers.input_appended(amount);
                    return Ok(amount > 0);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    continue;
                }
                Err(e) => {
                    let _ = check_transport_budget(self.deadline, self.control.as_ref())?;
                    return Err(e.into());
                }
            }
        }
    }

    fn is_open(&mut self) -> bool {
        false
    }
}

fn check_transport_budget(
    deadline: Instant,
    control: Option<&WorkControl>,
) -> Result<Duration, ureq::Error> {
    if let Some(control) = control
        && let Err(stopped) = control.check()
    {
        return Err(ureq::Error::Other(Box::new(stopped)));
    }
    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
        return Err(ureq::Error::Timeout(ureq::Timeout::Global));
    };
    if remaining.is_zero() {
        return Err(ureq::Error::Timeout(ureq::Timeout::Global));
    }
    Ok(remaining)
}

fn map_ureq_error(err: ureq::Error) -> anyhow::Error {
    if let Err(stopped) = codesage_protocol::work::checkpoint() {
        return anyhow::Error::new(stopped);
    }
    match err {
        ureq::Error::Other(inner) => match inner.downcast::<WorkStopped>() {
            Ok(stopped) => anyhow::Error::new(*stopped),
            Err(other) => anyhow::Error::from_boxed(other),
        },
        ureq::Error::Timeout(kind) => anyhow::Error::new(HfTimeoutError)
            .context(format!("HuggingFace HTTP request timed out ({kind})")),
        other => anyhow::Error::new(other),
    }
}

fn remaining_timeout(deadline: Instant) -> Result<Duration> {
    codesage_protocol::work::checkpoint()?;
    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
        return Err(HfTimeoutError.into());
    };
    if remaining.is_zero() {
        return Err(HfTimeoutError.into());
    }
    Ok(remaining)
}

fn is_redirect_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::MOVED_PERMANENTLY
            | StatusCode::FOUND
            | StatusCode::SEE_OTHER
            | StatusCode::TEMPORARY_REDIRECT
            | StatusCode::PERMANENT_REDIRECT
    )
}

fn parse_http_uri(raw: &str) -> Result<Uri> {
    let uri: Uri = raw
        .parse()
        .with_context(|| format!("invalid HTTP URI: {raw:?}"))?;
    let _ = Origin::from_uri(&uri)?;
    Ok(uri)
}

/// RFC 3986 §3.1 scheme prefix check (`ALPHA *( ALPHA / DIGIT / "+" / "-" / "." ) ":"`).
/// Classifies URI references before invoking `http::Uri::parse`, which otherwise
/// misparses bare path-relative segments like `next` as an authority host.
fn has_rfc3986_scheme(reference: &str) -> bool {
    let Some(colon) = reference.find(':') else {
        return false;
    };
    let scheme = &reference[..colon];
    let mut bytes = scheme.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

pub(crate) fn is_relative_location(location: &str) -> bool {
    let raw = location.trim();
    let without_frag = raw.split('#').next().unwrap_or("");
    // Empty (`""`) and fragment-only (`#section`) references are relative URI
    // references under RFC 3986 §4.2 / §5.2.2.
    if without_frag.is_empty() {
        return true;
    }
    !without_frag.starts_with("//") && !has_rfc3986_scheme(without_frag)
}

pub(crate) fn resolve_redirect_uri(base: &Uri, location: &str) -> Result<Uri> {
    let raw = location.trim();
    let location = raw.split('#').next().unwrap_or("");

    let base_parts = base.clone().into_parts();
    let scheme = base_parts.scheme.context("base URI missing scheme")?;
    let authority = base_parts.authority.context("base URI missing authority")?;

    // RFC 3986 §5.2.2: empty or fragment-only reference inherits base scheme,
    // authority, path, and query.
    if location.is_empty() {
        let path_and_query = base_parts
            .path_and_query
            .unwrap_or_else(|| "/".parse().expect("root path is valid"));
        let mut parts = ureq::http::uri::Parts::default();
        parts.scheme = Some(scheme);
        parts.authority = Some(authority);
        parts.path_and_query = Some(path_and_query);
        let resolved = Uri::from_parts(parts).context("failed to assemble redirect URI")?;
        let _ = Origin::from_uri(&resolved)?;
        return Ok(resolved);
    }

    if let Some(rest) = location.strip_prefix("//") {
        return normalize_http_uri_path(parse_http_uri(&format!("{scheme}://{rest}"))?);
    }

    if has_rfc3986_scheme(location) {
        return normalize_http_uri_path(parse_http_uri(location)?);
    }

    let new_path_and_query = if location.starts_with('/') {
        let (path, query) = match location.split_once('?') {
            Some((p, q)) => (p, Some(q)),
            None => (location, None),
        };
        let normalized = remove_dot_segments(path);
        match query {
            Some(q) => format!("{normalized}?{q}"),
            None => normalized,
        }
    } else if location.starts_with('?') {
        let base_path = if base.path().is_empty() {
            "/"
        } else {
            base.path()
        };
        format!("{base_path}{location}")
    } else {
        let base_path = base.path();
        let dir = match base_path.rfind('/') {
            Some(idx) => &base_path[..=idx],
            None => "/",
        };
        let (rel_path, query) = match location.split_once('?') {
            Some((p, q)) => (p, Some(q)),
            None => (location, None),
        };
        let merged = format!("{dir}{rel_path}");
        let normalized = remove_dot_segments(&merged);
        match query {
            Some(q) => format!("{normalized}?{q}"),
            None => normalized,
        }
    };

    let mut parts = ureq::http::uri::Parts::default();
    parts.scheme = Some(scheme);
    parts.authority = Some(authority);
    parts.path_and_query = Some(
        new_path_and_query
            .parse()
            .with_context(|| format!("invalid redirect path {new_path_and_query:?}"))?,
    );
    let resolved = Uri::from_parts(parts).context("failed to assemble redirect URI")?;
    let _ = Origin::from_uri(&resolved)?;
    Ok(resolved)
}

fn normalize_http_uri_path(uri: Uri) -> Result<Uri> {
    let mut parts = uri.into_parts();
    if let Some(pq) = parts.path_and_query {
        let normalized = remove_dot_segments(pq.path());
        let rebuilt = match pq.query() {
            Some(q) => format!("{normalized}?{q}"),
            None => normalized,
        };
        parts.path_and_query = Some(
            rebuilt
                .parse()
                .with_context(|| format!("invalid normalized URI path {rebuilt:?}"))?,
        );
    }
    let resolved = Uri::from_parts(parts).context("failed to reassemble normalized URI")?;
    let _ = Origin::from_uri(&resolved)?;
    Ok(resolved)
}

/// RFC 3986 §5.2.4 `remove_dot_segments` preserving empty segments (`/a//b`)
/// and trailing slashes.
fn remove_dot_segments(mut input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    while !input.is_empty() {
        if let Some(rest) = input.strip_prefix("../") {
            input = rest;
        } else if let Some(rest) = input.strip_prefix("./") {
            input = rest;
        } else if input.starts_with("/./") {
            input = &input[2..];
        } else if input == "/." {
            input = "/";
        } else if input.starts_with("/../") {
            input = &input[3..];
            pop_last_segment(&mut output);
        } else if input == "/.." {
            input = "/";
            pop_last_segment(&mut output);
        } else if input == "." || input == ".." {
            input = "";
        } else {
            let seg_end = if let Some(after_slash) = input.strip_prefix('/') {
                after_slash.find('/').map_or(input.len(), |idx| idx + 1)
            } else {
                input.find('/').unwrap_or(input.len())
            };
            output.push_str(&input[..seg_end]);
            input = &input[seg_end..];
        }
    }
    output
}

fn pop_last_segment(output: &mut String) {
    match output.rfind('/') {
        Some(idx) => output.truncate(idx),
        None => output.clear(),
    }
}

impl<'de> serde::Deserialize<'de> for RepoSibling {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RepoSiblingVisitor;

        impl<'de> serde::de::Visitor<'de> for RepoSiblingVisitor {
            type Value = RepoSibling;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a HuggingFace sibling JSON object with a string 'rfilename'")
            }

            fn visit_map<M>(self, mut map: M) -> std::result::Result<RepoSibling, M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                let mut rfilename: Option<String> = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "rfilename" {
                        if rfilename.is_some() {
                            return Err(serde::de::Error::duplicate_field("rfilename"));
                        }
                        rfilename = Some(map.next_value::<String>()?);
                    } else {
                        let _: serde::de::IgnoredAny = map.next_value()?;
                    }
                }
                let rfilename =
                    rfilename.ok_or_else(|| serde::de::Error::missing_field("rfilename"))?;
                Ok(RepoSibling { rfilename })
            }
        }

        deserializer.deserialize_map(RepoSiblingVisitor)
    }
}

impl<'de> serde::Deserialize<'de> for RepoInfo {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct RepoInfoVisitor;

        impl<'de> serde::de::Visitor<'de> for RepoInfoVisitor {
            type Value = RepoInfo;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a HuggingFace repository info JSON object with a 'siblings' array")
            }

            fn visit_map<M>(self, mut map: M) -> std::result::Result<RepoInfo, M::Error>
            where
                M: serde::de::MapAccess<'de>,
            {
                let mut siblings: Option<Vec<RepoSibling>> = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "siblings" {
                        if siblings.is_some() {
                            return Err(serde::de::Error::duplicate_field("siblings"));
                        }
                        siblings = Some(map.next_value::<Vec<RepoSibling>>()?);
                    } else {
                        let _: serde::de::IgnoredAny = map.next_value()?;
                    }
                }
                let siblings =
                    siblings.ok_or_else(|| serde::de::Error::missing_field("siblings"))?;
                Ok(RepoInfo { siblings })
            }
        }

        deserializer.deserialize_map(RepoInfoVisitor)
    }
}

fn parse_repo_info_json(bytes: &[u8]) -> Result<RepoInfo> {
    serde_json::from_slice(bytes).context("parsing HuggingFace repository info JSON")
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedEtag {
    value: String,
    is_weak: bool,
}

fn parse_etag_header(raw: &ureq::http::HeaderValue) -> Result<ParsedEtag> {
    let s = std::str::from_utf8(raw.as_bytes())
        .map_err(|_| anyhow::anyhow!("Header etag is invalid"))?
        .trim();
    let (is_weak, rest) = if let Some(stripped) = s.strip_prefix("W/") {
        (true, stripped)
    } else {
        (false, s)
    };
    let value = rest
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .unwrap_or(rest)
        .to_string();
    Ok(ParsedEtag { value, is_weak })
}

fn validate_origin_hop_headers(
    response: &ureq::http::Response<ureq::Body>,
    expected: ResumeValidation<'_>,
) -> Result<()> {
    match response.headers().get("x-repo-commit") {
        Some(raw_commit) => {
            let commit = std::str::from_utf8(raw_commit.as_bytes())
                .map_err(|_| anyhow::anyhow!("Header x-repo-commit is invalid"))?
                .trim();
            if commit != expected.expected_commit {
                return Err(ResumeValidatorMismatch(format!(
                    "x-repo-commit changed from {} to {commit}",
                    expected.expected_commit
                ))
                .into());
            }
        }
        None if expected.require_commit_header => {
            return Err(ResumeValidatorMismatch(
                "origin response is missing required x-repo-commit header during resume".into(),
            )
            .into());
        }
        None => {}
    }
    if let Some(raw_etag) = response
        .headers()
        .get("x-linked-etag")
        .or_else(|| response.headers().get("etag"))
    {
        let parsed = parse_etag_header(raw_etag)?;
        if expected.require_commit_header && parsed.is_weak {
            return Err(ResumeValidatorMismatch(
                "origin response returned weak ETag during resume".into(),
            )
            .into());
        }
        if !expected.expected_etag_is_weak && parsed.is_weak {
            return Err(ResumeValidatorMismatch(
                "origin ETag downgraded from strong to weak".into(),
            )
            .into());
        }
        if parsed.value != expected.expected_etag {
            return Err(ResumeValidatorMismatch(format!(
                "ETag changed from {} to {}",
                expected.expected_etag, parsed.value
            ))
            .into());
        }
    }
    Ok(())
}

fn validate_resume_response_etag(
    response: &ureq::http::Response<ureq::Body>,
    final_origin: &Origin,
    configured_origin: &Origin,
    expected_etag: &str,
) -> Result<()> {
    let header_etag = response
        .headers()
        .get("x-linked-etag")
        .or_else(|| response.headers().get("etag"));

    if let Some(raw) = header_etag {
        let actual = parse_etag_header(raw)?;
        if actual.is_weak {
            return Err(ResumeValidatorMismatch(
                "206 Partial Content response returned weak ETag validator".into(),
            )
            .into());
        }
        if *final_origin == *configured_origin || response.headers().get("x-linked-etag").is_some()
        {
            if actual.value != expected_etag {
                return Err(ResumeValidatorMismatch(format!(
                    "206 ETag {:?} does not match expected {expected_etag:?}",
                    actual.value
                ))
                .into());
            }
            return Ok(());
        }
        // Cross-origin CDN responses for LFS blobs often carry S3 MD5 in `etag`
        // while `expected_etag` is the SHA-256 hash verified post-download.
        if is_sha256_hex(expected_etag) {
            return Ok(());
        }
        if actual.value != expected_etag {
            return Err(ResumeValidatorMismatch(format!(
                "206 CDN ETag {:?} does not match expected {expected_etag:?}",
                actual.value
            ))
            .into());
        }
        return Ok(());
    }

    if is_sha256_hex(expected_etag) {
        return Ok(());
    }

    Err(ResumeValidatorMismatch(
        "206 Partial Content response is missing an ETag validator for non-SHA256 resume".into(),
    )
    .into())
}

fn is_sha256_hex(etag: &str) -> bool {
    etag.len() == 64 && etag.bytes().all(|b| b.is_ascii_hexdigit())
}

fn verify_file_sha256_with_hasher(
    path: &Path,
    expected_hex: &str,
    deadline: Instant,
) -> Result<Option<Sha256>> {
    let _ = remaining_timeout(deadline)?;
    let mut file = File::open(path)
        .with_context(|| format!("opening {} for SHA-256 verification", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; COPY_BUF_LEN];
    loop {
        let _ = remaining_timeout(deadline)?;
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let _ = remaining_timeout(deadline)?;
    let digest = hex::encode(hasher.clone().finalize());
    if digest.eq_ignore_ascii_case(expected_hex) {
        Ok(Some(hasher))
    } else {
        Ok(None)
    }
}

fn verify_file_sha256(path: &Path, expected_hex: &str, deadline: Instant) -> Result<bool> {
    Ok(verify_file_sha256_with_hasher(path, expected_hex, deadline)?.is_some())
}

fn is_budget_or_cancel_error(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.is::<WorkStopped>() || cause.is::<HfTimeoutError>())
}

/// Verifies an existing cached blob against `expected_hex`, treating I/O read
/// failures (e.g., an unreadable `000`-mode cached file in a writable cache dir)
/// as a cache miss while still propagating deadline and cancellation stops.
fn verify_cached_blob_sha256(path: &Path, expected_hex: &str, deadline: Instant) -> Result<bool> {
    match verify_file_sha256(path, expected_hex, deadline) {
        Ok(matches) => Ok(matches),
        Err(err) if is_budget_or_cancel_error(&err) => Err(err),
        Err(_) => Ok(false),
    }
}

fn blob_matches_metadata(
    blob_path: &Path,
    metadata: &FileMetadata,
    deadline: Instant,
) -> Result<bool> {
    let _ = remaining_timeout(deadline)?;
    if metadata.etag_is_weak {
        return Ok(false);
    }
    let Ok(meta) = std::fs::metadata(blob_path) else {
        return Ok(false);
    };
    if !meta.is_file() || meta.len() != metadata.size {
        return Ok(false);
    }
    if is_sha256_hex(&metadata.etag) {
        return verify_cached_blob_sha256(blob_path, &metadata.etag, deadline);
    }
    Ok(true)
}

fn scoped_artifact_key(
    kind: &str,
    origin: &Origin,
    repo: &Repo,
    commit_hash: &str,
    filename: &str,
    etag: &str,
) -> String {
    let mut h = Sha256::new();
    let port_str = origin.port.to_string();
    let repo_url = repo.url();
    for part in [
        "codesage-hf-v1",
        kind,
        origin.scheme.as_str(),
        origin.host.as_str(),
        port_str.as_str(),
        repo_url.as_str(),
        commit_hash,
        filename,
        etag,
    ] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part.as_bytes());
    }
    format!("{kind}-{}", hex::encode(h.finalize()))
}

struct ProvenanceScope<'a> {
    origin: &'a Origin,
    repo_url: String,
    filename: &'a str,
}

impl ProvenanceScope<'_> {
    fn origin_key(&self) -> String {
        format!(
            "{}://{}:{}",
            self.origin.scheme, self.origin.host, self.origin.port
        )
    }
}

struct PartProvenance {
    origin: String,
    repo_url: String,
    filename: String,
    commit_hash: String,
    etag: String,
    total_size: u64,
    written_len: u64,
    prefix_sha256: String,
}

impl PartProvenance {
    fn write(
        path: &Path,
        metadata: &FileMetadata,
        scope: &ProvenanceScope<'_>,
        written_len: u64,
        prefix_sha256: &str,
    ) -> io::Result<()> {
        // Store origin/repo/filename hex-encoded so newlines or `=` in paths cannot spoof fields.
        let content = format!(
            "origin_hex={}\nrepo_hex={}\nfilename_hex={}\ncommit={}\netag={}\nsize={}\nwritten={}\nprefix_sha256={}\n",
            hex::encode(scope.origin_key().as_bytes()),
            hex::encode(scope.repo_url.as_bytes()),
            hex::encode(scope.filename.as_bytes()),
            metadata.commit_hash,
            metadata.etag,
            metadata.size,
            written_len,
            prefix_sha256
        );
        std::fs::write(path, content)
    }

    fn load_verified(
        provenance_path: &Path,
        part_path: &Path,
        metadata: &FileMetadata,
        scope: &ProvenanceScope<'_>,
        existing_len: u64,
        deadline: Instant,
    ) -> Result<Option<Sha256>> {
        let Ok(raw) = std::fs::read_to_string(provenance_path) else {
            return Ok(None);
        };
        let Some(prov) = Self::parse(&raw) else {
            return Ok(None);
        };
        if prov.origin != scope.origin_key()
            || prov.repo_url != scope.repo_url
            || prov.filename != scope.filename
            || prov.commit_hash != metadata.commit_hash
            || prov.etag != metadata.etag
            || prov.total_size != metadata.size
            || prov.written_len != existing_len
            || !is_sha256_hex(&prov.prefix_sha256)
        {
            return Ok(None);
        }
        verify_file_sha256_with_hasher(part_path, &prov.prefix_sha256, deadline)
    }

    fn parse(raw: &str) -> Option<Self> {
        let mut origin = None;
        let mut repo_url = None;
        let mut filename = None;
        let mut commit_hash = None;
        let mut etag = None;
        let mut total_size = None;
        let mut written_len = None;
        let mut prefix_sha256 = None;
        for line in raw.lines() {
            let (k, v) = line.split_once('=')?;
            match k {
                "origin_hex" => {
                    origin = String::from_utf8(hex::decode(v).ok()?).ok();
                }
                "repo_hex" => {
                    repo_url = String::from_utf8(hex::decode(v).ok()?).ok();
                }
                "filename_hex" => {
                    filename = String::from_utf8(hex::decode(v).ok()?).ok();
                }
                "commit" => commit_hash = Some(v.to_string()),
                "etag" => etag = Some(v.to_string()),
                "size" => total_size = v.parse::<u64>().ok(),
                "written" => written_len = v.parse::<u64>().ok(),
                "prefix_sha256" => prefix_sha256 = Some(v.to_string()),
                _ => return None,
            }
        }
        Some(Self {
            origin: origin?,
            repo_url: repo_url?,
            filename: filename?,
            commit_hash: commit_hash?,
            etag: etag?,
            total_size: total_size?,
            written_len: written_len?,
            prefix_sha256: prefix_sha256?,
        })
    }
}

fn parse_response_size(response: &ureq::http::Response<ureq::Body>) -> Result<u64> {
    if let Some(content_range) = response.headers().get("content-range") {
        let range_str = std::str::from_utf8(content_range.as_bytes())
            .map_err(|_| anyhow::anyhow!("Header Content-Range is invalid"))?;
        let total = range_str
            .split('/')
            .next_back()
            .context("Header Content-Range is invalid")?
            .trim();
        return total
            .parse::<u64>()
            .with_context(|| format!("invalid total length in Content-Range: {range_str:?}"));
    }
    if response.status() == StatusCode::OK
        && let Some(content_length) = response.headers().get("content-length")
    {
        let len_str = std::str::from_utf8(content_length.as_bytes())
            .map_err(|_| anyhow::anyhow!("Header Content-Length is invalid"))?;
        return len_str
            .trim()
            .parse::<u64>()
            .with_context(|| format!("invalid Content-Length header: {len_str:?}"));
    }
    bail!("Header Content-Range is missing")
}

fn validate_resume_content_range(
    response: &ureq::http::Response<ureq::Body>,
    expected_start: u64,
    expected_total: u64,
) -> Result<()> {
    let raw = response
        .headers()
        .get("content-range")
        .context("206 Partial Content response is missing Content-Range header")?;
    let header = std::str::from_utf8(raw.as_bytes())
        .map_err(|_| anyhow::anyhow!("Header Content-Range is invalid UTF-8"))?
        .trim();
    let rest = header
        .strip_prefix("bytes ")
        .with_context(|| format!("unsupported Content-Range unit: {header:?}"))?;
    let (span, total_str) = rest
        .split_once('/')
        .with_context(|| format!("malformed Content-Range: {header:?}"))?;
    let (start_str, end_str) = span
        .split_once('-')
        .with_context(|| format!("malformed Content-Range span: {header:?}"))?;

    let start: u64 = start_str
        .trim()
        .parse()
        .with_context(|| format!("invalid Content-Range start: {header:?}"))?;
    let end: u64 = end_str
        .trim()
        .parse()
        .with_context(|| format!("invalid Content-Range end: {header:?}"))?;
    let total: u64 = total_str
        .trim()
        .parse()
        .with_context(|| format!("invalid Content-Range total: {header:?}"))?;

    ensure!(
        start == expected_start
            && total == expected_total
            && expected_total > 0
            && end == expected_total - 1,
        "Content-Range {header:?} does not match expected bytes {expected_start}-{}/{expected_total}",
        expected_total.saturating_sub(1)
    );
    Ok(())
}

/// Strictly validate an ETag used as a blob filename so server headers cannot
/// collide with `.lock`/`.part` suffixes, traverse paths, or form drive prefixes.
pub(crate) fn validate_etag(etag: &str) -> Result<()> {
    ensure!(
        !etag.is_empty() && etag.len() <= 128,
        "Header etag has invalid length ({})",
        etag.len()
    );
    let mut bytes = etag.bytes();
    let first = bytes.next().unwrap_or(0);
    ensure!(
        first.is_ascii_alphanumeric(),
        "Header etag must start with an ASCII alphanumeric character: {etag:?}"
    );
    ensure!(
        bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
        "Header etag contains disallowed cache filename characters: {etag:?}"
    );
    Ok(())
}

/// Publish a cached Hugging Face ref atomically via sibling temp file + rename
/// so concurrent readers never observe an empty truncated ref file.
fn write_ref_atomically(ref_path: &Path, commit_hash: &str) -> Result<()> {
    static NEXT_REF_TMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let trimmed = commit_hash.trim();
    validate_commit_hash(trimmed)?;
    if let Some(parent) = ref_path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating HuggingFace refs dir {}", parent.display()))?;
    }
    let parent = ref_path.parent().unwrap_or(Path::new("."));
    let pid = std::process::id();
    let (mut tmp, tmp_path) = loop {
        let seq = NEXT_REF_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let candidate = parent.join(format!(".ref.tmp.{pid}.{seq}"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => break (file, candidate),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("creating temporary ref file {}", candidate.display())
                });
            }
        }
    };
    let write_res = (|| -> Result<()> {
        tmp.write_all(trimmed.as_bytes())
            .with_context(|| format!("writing temporary ref file {}", tmp_path.display()))?;
        tmp.flush()
            .with_context(|| format!("flushing temporary ref file {}", tmp_path.display()))?;
        drop(tmp);
        std::fs::rename(&tmp_path, ref_path).with_context(|| {
            format!(
                "atomically publishing HuggingFace ref {} -> {}",
                tmp_path.display(),
                ref_path.display()
            )
        })?;
        Ok(())
    })();
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_res
}

/// Strictly validate a full Hugging Face Git commit hash (40-char SHA-1 or
/// 64-char SHA-256 ASCII hex). Abbreviated hashes are rejected because Hub
/// `/resolve/<commit>/<file>` endpoints require full hashes and return full
/// `x-repo-commit` values.
pub(crate) fn validate_commit_hash(commit_hash: &str) -> Result<()> {
    ensure!(
        matches!(commit_hash.len(), 40 | 64) && commit_hash.bytes().all(|b| b.is_ascii_hexdigit()),
        "Header x-repo-commit is not a valid 40- or 64-character hex commit hash: {commit_hash:?}"
    );
    Ok(())
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn extract_io_ureq_error(err: io::Error) -> anyhow::Error {
    if let Err(stopped) = codesage_protocol::work::checkpoint() {
        return anyhow::Error::new(stopped);
    }
    if let Some(inner) = err.get_ref() {
        if let Some(stopped) = inner.downcast_ref::<WorkStopped>() {
            return anyhow::Error::new(*stopped);
        }
        if let Some(ureq_err) = inner.downcast_ref::<ureq::Error>() {
            match ureq_err {
                ureq::Error::Timeout(kind) => {
                    return anyhow::Error::new(HfTimeoutError).context(format!(
                        "reading HuggingFace response body timed out ({kind})"
                    ));
                }
                ureq::Error::Other(other) => {
                    if let Some(stopped) = other.downcast_ref::<WorkStopped>() {
                        return anyhow::Error::new(*stopped);
                    }
                }
                _ => {}
            }
        }
    }
    if err.kind() == io::ErrorKind::TimedOut {
        return anyhow::Error::new(HfTimeoutError)
            .context(format!("reading HuggingFace response body: {err}"));
    }
    anyhow::Error::new(err).context("reading HuggingFace response body")
}

fn copy_body_with_deadline(
    reader: &mut impl Read,
    writer: &mut impl Write,
    max_bytes: Option<u64>,
    deadline: Instant,
) -> Result<u64> {
    copy_body_with_deadline_hashed(reader, writer, max_bytes, deadline, None)
        .map_err(|(_, err)| err)
}

fn copy_body_with_deadline_hashed(
    reader: &mut impl Read,
    writer: &mut impl Write,
    max_bytes: Option<u64>,
    deadline: Instant,
    mut hasher: Option<&mut Sha256>,
) -> std::result::Result<u64, (u64, anyhow::Error)> {
    let mut buf = [0u8; COPY_BUF_LEN];
    let mut total = 0u64;
    loop {
        if let Err(err) = remaining_timeout(deadline) {
            return Err((total, err));
        }
        match reader.read(&mut buf) {
            Ok(0) => return Ok(total),
            Ok(n) => {
                let Some(next_total) = total.checked_add(n as u64) else {
                    return Err((total, anyhow::anyhow!("HuggingFace response size overflow")));
                };
                if let Some(limit) = max_bytes
                    && next_total > limit
                {
                    return Err((
                        total,
                        anyhow::anyhow!("HuggingFace response exceeded {limit}-byte limit"),
                    ));
                }
                if let Err(err) = writer.write_all(&buf[..n]) {
                    return Err((total, err.into()));
                }
                if let Some(h) = hasher.as_deref_mut() {
                    h.update(&buf[..n]);
                }
                total = next_total;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err((total, extract_io_ureq_error(err))),
        }
    }
}

fn lock_file_path(blob_path: &Path) -> PathBuf {
    // Matches hf-hub's `path.set_extension("lock")` (validated ETags contain no `.`).
    blob_path.with_extension("lock")
}

fn part_file_path(blob_path: &Path) -> PathBuf {
    // Matches hf-hub sync's `path.set_extension("part")` for resumable downloads.
    blob_path.with_extension("part")
}

fn part_provenance_path(blob_path: &Path) -> PathBuf {
    blob_path.with_extension("part.provenance")
}

struct BlobLock {
    file: File,
}

impl BlobLock {
    fn acquire(blob_path: &Path, deadline: Instant) -> Result<Self> {
        let lock_path = lock_file_path(blob_path);
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("opening lock file {}", lock_path.display()))?;

        loop {
            let rem = remaining_timeout(deadline)?;
            match file.try_lock() {
                Ok(()) => return Ok(Self { file }),
                Err(TryLockError::WouldBlock) => {
                    thread::sleep(rem.min(LOCK_POLL_INTERVAL));
                }
                Err(TryLockError::Error(err)) => {
                    return Err(err)
                        .with_context(|| format!("acquiring lock {}", lock_path.display()));
                }
            }
        }
    }
}

impl Drop for BlobLock {
    fn drop(&mut self) {
        // Keep the shared lock inode on disk (matching hf-hub) so concurrent
        // hf-hub and CodeSage writers always synchronize on the same inode.
        let _ = self.file.unlock();
    }
}

fn make_relative(src: &Path, dst: &Path) -> PathBuf {
    debug_assert_eq!(src.is_absolute(), dst.is_absolute());
    let mut ita = src.components();
    let mut itb = dst.components();

    loop {
        match (ita.next(), itb.next()) {
            (Some(a), Some(b)) if a == b => (),
            (some_a, _) => {
                let mut new_path = PathBuf::new();
                for _ in itb {
                    new_path.push(Component::ParentDir);
                }
                if let Some(a) = some_a {
                    new_path.push(a);
                    for comp in ita {
                        new_path.push(comp);
                    }
                }
                return new_path;
            }
        }
    }
}

fn snapshot_already_points_to(src: &Path, dst: &Path, expected_rel_target: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let Ok(link_target) = std::fs::read_link(dst) else {
            return false;
        };
        if link_target.as_os_str() != expected_rel_target.as_os_str() {
            return false;
        }
        let (Ok(src_meta), Ok(dst_meta)) = (std::fs::metadata(src), std::fs::metadata(dst)) else {
            return false;
        };
        src_meta.dev() == dst_meta.dev() && src_meta.ino() == dst_meta.ino()
    }
    #[cfg(not(unix))]
    {
        let _ = expected_rel_target;
        let (Ok(src_canon), Ok(dst_canon)) =
            (std::fs::canonicalize(src), std::fs::canonicalize(dst))
        else {
            return false;
        };
        src_canon == dst_canon
    }
}

fn temp_symlink_sibling(dst: &Path) -> PathBuf {
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pid = std::process::id();
    let base = dst
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("snapshot");
    let tmp_name = format!(".{base}.tmp-{pid}-{seq}");
    match dst.parent() {
        Some(parent) => parent.join(tmp_name),
        None => PathBuf::from(tmp_name),
    }
}

fn symlink_or_rename(src: &Path, dst: &Path) -> io::Result<()> {
    let rel_src = make_relative(src, dst);
    if snapshot_already_points_to(src, dst, &rel_src) {
        return Ok(());
    }

    #[cfg(target_os = "windows")]
    {
        let tmp = temp_symlink_sibling(dst);
        if std::os::windows::fs::symlink_file(&rel_src, &tmp).is_ok() {
            if let Err(err) = std::fs::rename(&tmp, dst) {
                let _ = std::fs::remove_file(&tmp);
                return Err(err);
            }
        } else {
            std::fs::copy(src, &tmp)?;
            if let Err(err) = std::fs::rename(&tmp, dst) {
                let _ = std::fs::remove_file(&tmp);
                return Err(err);
            }
        }
    }

    #[cfg(target_family = "unix")]
    {
        let tmp = temp_symlink_sibling(dst);
        std::os::unix::fs::symlink(&rel_src, &tmp)?;
        if let Err(err) = std::fs::rename(&tmp, dst) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const VALID_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    #[test]
    fn etag_and_commit_validation_rejects_unsafe_and_malformed_values() {
        assert!(validate_etag("abcdef0123456789").is_ok());
        assert!(validate_etag("d41d8cd98f00b204e9800998ecf8427e-5").is_ok());
        assert!(validate_etag("A0_b-9").is_ok());
        for bad in [
            "",
            ".",
            "..",
            "foo.lock",
            "foo.part",
            "foo.incomplete",
            "C:evil",
            "../escape",
            "a/b",
            "a\\b",
            "-leading-dash",
            "has space",
            &"a".repeat(129),
        ] {
            assert!(
                validate_etag(bad).is_err(),
                "validate_etag({bad:?}) must fail"
            );
        }

        assert!(validate_commit_hash(VALID_COMMIT).is_ok());
        assert!(validate_commit_hash(&"a".repeat(64)).is_ok());
        for bad in [
            "",
            "abc123",
            "abcdef1",
            &"a".repeat(39),
            &"a".repeat(41),
            "commit0042",
            "../01234567",
            "01234567.lock",
            "C:01234567",
            &"a".repeat(65),
        ] {
            assert!(
                validate_commit_hash(bad).is_err(),
                "validate_commit_hash({bad:?}) must fail"
            );
        }
    }

    #[test]
    fn rfc3986_redirect_classification_and_resolution_handles_all_relative_forms() {
        let base: Uri = "https://huggingface.co/org/repo/resolve/main/onnx/model.onnx?rev=1"
            .parse()
            .unwrap();

        assert!(is_relative_location("next"));
        assert!(is_relative_location("../other.onnx"));
        assert!(is_relative_location("?download=1"));
        assert!(is_relative_location("/abs/path"));
        assert!(is_relative_location("#section"));
        assert!(is_relative_location(""));
        assert!(!is_relative_location("//cdn.hf.co/blob"));
        assert!(!is_relative_location("https://cdn.hf.co/blob"));

        assert_eq!(
            resolve_redirect_uri(&base, "next").unwrap().to_string(),
            "https://huggingface.co/org/repo/resolve/main/onnx/next"
        );
        assert_eq!(
            resolve_redirect_uri(&base, "../sibling.onnx#frag")
                .unwrap()
                .to_string(),
            "https://huggingface.co/org/repo/resolve/main/sibling.onnx"
        );
        assert_eq!(
            resolve_redirect_uri(&base, "?download=1")
                .unwrap()
                .to_string(),
            "https://huggingface.co/org/repo/resolve/main/onnx/model.onnx?download=1"
        );
        // RFC 3986 §5.2.2: empty and fragment-only references inherit base path and query verbatim.
        assert_eq!(
            resolve_redirect_uri(&base, "").unwrap().to_string(),
            "https://huggingface.co/org/repo/resolve/main/onnx/model.onnx?rev=1"
        );
        assert_eq!(
            resolve_redirect_uri(&base, "#section").unwrap().to_string(),
            "https://huggingface.co/org/repo/resolve/main/onnx/model.onnx?rev=1"
        );
        // RFC 3986 §5.2.4: preserve empty path segments (`/a//b`).
        assert_eq!(
            resolve_redirect_uri(&base, "/a//b").unwrap().to_string(),
            "https://huggingface.co/a//b"
        );
        assert_eq!(
            resolve_redirect_uri(&base, "/a//b/../c")
                .unwrap()
                .to_string(),
            "https://huggingface.co/a//c"
        );
        assert_eq!(
            resolve_redirect_uri(&base, "sub//leaf")
                .unwrap()
                .to_string(),
            "https://huggingface.co/org/repo/resolve/main/onnx/sub//leaf"
        );
        assert_eq!(
            resolve_redirect_uri(&base, "//cdn.hf.co/blob/123")
                .unwrap()
                .to_string(),
            "https://cdn.hf.co/blob/123"
        );
        assert!(resolve_redirect_uri(&base, "ftp://example.com/file").is_err());
    }

    #[test]
    fn metadata_lookup_handles_path_relative_query_only_and_scheme_relative_redirects() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let payload = b"metadata-redirect-chain-payload";

        let target_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let target_addr = target_listener.local_addr().unwrap();
        let target_server = thread::spawn(move || {
            if let Ok((mut stream, _)) = target_listener.accept() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    line.clear();
                }
                let resp = format!(
                    "HTTP/1.1 206 Partial Content\r\n\
                     Content-Range: bytes 0-0/{}\r\n\
                     Content-Length: 1\r\n\
                     Connection: close\r\n\r\n\
                     m",
                    payload.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let origin_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin_addr = origin_listener.local_addr().unwrap();
        let origin_server = thread::spawn(move || {
            for _ in 0..3 {
                let Ok((mut stream, _)) = origin_listener.accept() else {
                    break;
                };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    break;
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    line.clear();
                }

                let resp = if path == "/test/rel/resolve/rev1/onnx/model.onnx" {
                    // Bare path-relative segment (http::Uri would misparse `next` as host).
                    "HTTP/1.1 302 Found\r\nLocation: next\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string()
                } else if path == "/test/rel/resolve/rev1/onnx/next" {
                    // Query-only relative redirect.
                    "HTTP/1.1 302 Found\r\nLocation: ?download=1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string()
                } else if path == "/test/rel/resolve/rev1/onnx/next?download=1" {
                    // Scheme-relative redirect carrying hub metadata headers to CDN.
                    format!(
                        "HTTP/1.1 302 Found\r\n\
                         Location: //{target_addr}/cdn-blob\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         x-linked-etag: \"abcdef0123456789\"\r\n\
                         Content-Length: 0\r\n\
                         Connection: close\r\n\r\n"
                    )
                } else {
                    "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string()
                };
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let client = HfClient::with_parts(cache, format!("http://{origin_addr}"), None)
            .unwrap()
            .allow_cross_origin_loopback_for_test();
        let meta = client
            .fetch_metadata(
                &format!("http://{origin_addr}/test/rel/resolve/rev1/onnx/model.onnx"),
                Instant::now() + Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(meta.commit_hash, VALID_COMMIT);
        assert_eq!(meta.etag, "abcdef0123456789");
        assert_eq!(meta.size, payload.len() as u64);

        origin_server.join().unwrap();
        target_server.join().unwrap();
    }

    #[test]
    fn origin_policy_binds_credentials_and_blocks_downgrades_and_private_destinations() {
        let public = OriginPolicy::new(Origin::parse("https://huggingface.co").unwrap());
        let same_explicit_port = Origin::parse("https://HUGGINGFACE.CO:443").unwrap();
        let diff_port = Origin::parse("https://huggingface.co:8443").unwrap();
        let diff_host = Origin::parse("https://cdn-lfs.hf.co").unwrap();
        let downgrade = Origin::parse("http://huggingface.co").unwrap();

        assert!(public.allows_credentials_for(&same_explicit_port));
        assert!(!public.allows_credentials_for(&diff_port));
        assert!(!public.allows_credentials_for(&diff_host));
        assert!(!public.allows_credentials_for(&downgrade));

        assert!(
            public
                .validate_hop(Some(&public.configured), &downgrade)
                .is_err(),
            "HTTPS -> HTTP downgrade must be rejected"
        );
        for private_url in [
            "https://127.0.0.1/secret",
            "https://[::1]/secret",
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.1/internal",
            "https://172.16.0.1/internal",
            "https://192.168.1.1/internal",
            "https://100.64.0.1/cgnat",
            "https://localhost/secret",
            "https://sub.localhost/secret",
        ] {
            let dest = Origin::parse(private_url).unwrap();
            assert!(
                public
                    .validate_hop(Some(&public.configured), &dest)
                    .is_err(),
                "public origin must reject private destination {private_url}"
            );
        }

        for ip in [
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "fc00::1",
            "fe80::1",
            "0.0.0.0",
            "224.0.0.1",
            "100.64.0.1",
        ] {
            assert!(
                is_disallowed_ip(ip.parse().unwrap()),
                "{ip} must be disallowed"
            );
        }
        assert!(!is_disallowed_ip("93.184.216.34".parse().unwrap()));

        let local = OriginPolicy::new(Origin::parse("http://127.0.0.1:8000").unwrap());
        assert!(local.validate_hop(None, &local.configured).is_ok());
        assert!(
            local
                .validate_hop(
                    Some(&local.configured),
                    &Origin::parse("http://127.0.0.1:8001").unwrap()
                )
                .is_err()
        );
    }

    #[test]
    fn http_proxy_validates_target_ip_before_connect_and_tunnels_valid_targets() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));

        // 1. Mock HTTP CONNECT proxy that records all CONNECT requests and relays TCP.
        let proxy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        let seen_connects = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_connects_srv = Arc::clone(&seen_connects);
        let stop_proxy = Arc::new(AtomicBool::new(false));
        let stop_proxy_flag = Arc::clone(&stop_proxy);

        let proxy_server = thread::spawn(move || {
            proxy_listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(10);
            while !stop_proxy_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (mut client_stream, _) = match proxy_listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                client_stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(client_stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    line.clear();
                }
                let target = req_line.split_whitespace().nth(1).unwrap_or("").to_string();
                seen_connects_srv.lock().unwrap().push(target.clone());

                if let Ok(mut upstream) = TcpStream::connect(&target) {
                    // Send a fragmented 200 response across two writes to verify
                    // read_connect_proxy_response awaits the full header cleanly.
                    let _ = client_stream.write_all(b"HTTP/1.1 200 ");
                    let _ = client_stream.flush();
                    thread::sleep(Duration::from_millis(10));
                    let _ = client_stream.write_all(b"Connection Established\r\n\r\n");
                    let _ = client_stream.flush();
                    let mut c_in = client_stream.try_clone().unwrap();
                    let mut u_out = upstream.try_clone().unwrap();
                    let t1 = thread::spawn(move || {
                        let _ = io::copy(&mut c_in, &mut u_out);
                        let _ = u_out.shutdown(Shutdown::Write);
                    });
                    let _ = io::copy(&mut upstream, &mut client_stream);
                    let _ = client_stream.shutdown(Shutdown::Write);
                    let _ = t1.join();
                } else {
                    let _ = client_stream.write_all(b"HTTP/1.1 502 Bad Gateway\r\n\r\n");
                }
            }
        });

        // 2. Upstream origin on loopback: first serves a redirect to another private host
        //    (must be rejected BEFORE sending CONNECT to the proxy!), and on `/api/...`
        //    serves valid repo_info verifying Host header is preserved across the tunnel.
        let origin_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin_addr = origin_listener.local_addr().unwrap();
        let seen_hosts = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let seen_hosts_srv = Arc::clone(&seen_hosts);
        let stop_origin = Arc::new(AtomicBool::new(false));
        let stop_origin_flag = Arc::clone(&stop_origin);

        let origin_server = thread::spawn(move || {
            origin_listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(10);
            while !stop_origin_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (mut stream, _) = match origin_listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut host_hdr = None;
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    if line.to_ascii_lowercase().starts_with("host:") {
                        host_hdr = Some(line["host:".len()..].trim().to_string());
                    }
                    line.clear();
                }
                seen_hosts_srv.lock().unwrap().push(host_hdr);

                let resp = if path.contains("redirect-private") {
                    "HTTP/1.1 302 Found\r\n\
                     Location: http://169.254.169.254/latest/meta-data\r\n\
                     Content-Length: 0\r\n\
                     Connection: close\r\n\r\n"
                        .to_string()
                } else {
                    let body = r#"{"siblings":[{"rfilename":"onnx/model.onnx"}]}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                };
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let http_proxy = Proxy::new(&format!("http://{proxy_addr}")).unwrap();
        let client = HfClient::with_parts(
            cache,
            format!("http://localhost:{}", origin_addr.port()),
            None,
        )
        .unwrap()
        .with_proxy(Some(http_proxy));

        // Valid hop to configured origin tunnels through proxy with validated IP
        // while preserving original `Host: localhost:<port>` inside the tunnel.
        let repo_ok = Repo::model("test/proxied-ok".to_string());
        let info = client
            .repo_info(&repo_ok, Instant::now() + Duration::from_secs(5))
            .unwrap();
        assert_eq!(info.siblings.len(), 1);
        assert_eq!(info.siblings[0].rfilename, "onnx/model.onnx");
        assert!(
            seen_connects
                .lock()
                .unwrap()
                .iter()
                .any(|c| c == &format!("127.0.0.1:{}", origin_addr.port())
                    || c == &format!("[::1]:{}", origin_addr.port())),
            "proxy must receive CONNECT to validated IP: {:?}",
            seen_connects.lock().unwrap()
        );
        assert_eq!(
            seen_hosts.lock().unwrap().as_slice(),
            &[Some(format!("localhost:{}", origin_addr.port()))],
            "original Host header must be preserved inside the proxy tunnel"
        );

        // Redirect to a private destination must be rejected BEFORE sending CONNECT to proxy.
        seen_connects.lock().unwrap().clear();
        let repo_priv = Repo::model("test/redirect-private".to_string());
        let err = client
            .repo_info(&repo_priv, Instant::now() + Duration::from_secs(5))
            .expect_err("redirect to 169.254.169.254 must fail before proxying");
        assert!(
            err.to_string().contains("non-public"),
            "expected private-IP rejection, got: {err:#}"
        );
        assert!(
            seen_connects
                .lock()
                .unwrap()
                .iter()
                .all(|c| !c.contains("169.254.169.254")),
            "proxy must never receive CONNECT for rejected private target: {:?}",
            seen_connects.lock().unwrap()
        );

        stop_origin.store(true, Ordering::Release);
        stop_proxy.store(true, Ordering::Release);
        origin_server.join().unwrap();
        proxy_server.join().unwrap();
    }

    #[test]
    fn https_proxy_fails_closed_without_connecting_or_leaking_credentials() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicBool::new(false));
        let accepted_srv = Arc::clone(&accepted);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let server = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            while !stop_flag.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok(_) => {
                        accepted_srv.store(true, Ordering::Release);
                        break;
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let https_proxy = Proxy::new(&format!("https://{proxy_addr}")).unwrap();
        let client = HfClient::with_parts(
            cache,
            "https://huggingface.co".to_string(),
            Some("never-leak-token".to_string()),
        )
        .unwrap()
        .with_proxy(Some(https_proxy));

        let err = client
            .repo_info(
                &Repo::model("test/https-proxy".to_string()),
                Instant::now() + Duration::from_secs(5),
            )
            .expect_err("https:// proxy must fail closed");
        assert!(
            err.to_string().contains("HTTPS proxies"),
            "expected explicit HTTPS proxy error, got: {err:#}"
        );
        stop.store(true, Ordering::Release);
        server.join().unwrap();
        assert!(
            !accepted.load(Ordering::Acquire),
            "client must fail closed before dialing the https:// proxy"
        );
    }

    #[test]
    fn cross_port_and_cross_host_redirects_strip_auth_and_default_rejects_private_redirect() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));

        let target_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let target_addr = target_listener.local_addr().unwrap();
        let target_auth = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let target_auth_log = Arc::clone(&target_auth);
        let stop_target = Arc::new(AtomicBool::new(false));
        let stop_target_flag = Arc::clone(&stop_target);
        let target_payload = b"redirected-blob-bytes";

        let target_server = thread::spawn(move || {
            target_listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(10);
            while !stop_target_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (mut stream, _) = match target_listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut auth = None;
                let mut has_range = false;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if lower.starts_with("authorization:") {
                        auth = Some(line["authorization:".len()..].trim().to_string());
                    } else if lower.starts_with("range:") {
                        has_range = true;
                    }
                }
                target_auth_log.lock().unwrap().push(auth);
                let resp = if has_range {
                    format!(
                        "HTTP/1.1 206 Partial Content\r\n\
                         Content-Range: bytes 0-0/{}\r\n\
                         Content-Length: 1\r\n\
                         Connection: close\r\n\r\n\
                         r",
                        target_payload.len()
                    )
                } else {
                    format!(
                        "HTTP/1.1 200 OK\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n",
                        target_payload.len()
                    )
                };
                let _ = stream.write_all(resp.as_bytes());
                if !has_range {
                    let _ = stream.write_all(target_payload);
                }
                let _ = stream.flush();
            }
        });

        let origin_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin_addr = origin_listener.local_addr().unwrap();
        let redirect_host = Arc::new(Mutex::new(format!("http://{target_addr}/blob")));
        let redirect_host_srv = Arc::clone(&redirect_host);
        let origin_auth = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let origin_auth_log = Arc::clone(&origin_auth);
        let stop_origin = Arc::new(AtomicBool::new(false));
        let stop_origin_flag = Arc::clone(&stop_origin);

        let origin_server = thread::spawn(move || {
            origin_listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(10);
            while !stop_origin_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (mut stream, _) = match origin_listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut auth = None;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if line.to_ascii_lowercase().starts_with("authorization:") {
                        auth = Some(line["authorization:".len()..].trim().to_string());
                    }
                }
                origin_auth_log.lock().unwrap().push(auth);
                let loc = redirect_host_srv.lock().unwrap().clone();
                let resp = format!(
                    "HTTP/1.1 302 Found\r\n\
                     Location: {loc}\r\n\
                     x-repo-commit: {VALID_COMMIT}\r\n\
                     x-linked-etag: \"abcdef0123456789\"\r\n\
                     Content-Length: 0\r\n\
                     Connection: close\r\n\r\n"
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        let repo = Repo::with_revision(
            "test/redir-model".to_string(),
            hf_hub::RepoType::Model,
            "rev1".to_string(),
        );
        let deadline = Instant::now() + Duration::from_secs(5);

        let strict_client = HfClient::with_parts(
            cache,
            format!("http://{origin_addr}"),
            Some("super-secret-token".to_string()),
        )
        .unwrap();
        let err = strict_client
            .download(&repo, "tokenizer.json", deadline)
            .expect_err("default policy must reject cross-origin loopback redirect");
        assert!(
            err.to_string().contains("non-public"),
            "expected private-destination rejection, got: {err:#}"
        );
        assert!(target_auth.lock().unwrap().is_empty());

        let test_client = strict_client.allow_cross_origin_loopback_for_test();
        let path = test_client
            .download(&repo, "tokenizer.json", deadline)
            .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), target_payload);
        assert!(
            origin_auth
                .lock()
                .unwrap()
                .iter()
                .all(|h| h.as_deref() == Some("Bearer super-secret-token"))
        );
        assert!(
            !target_auth.lock().unwrap().is_empty()
                && target_auth.lock().unwrap().iter().all(Option::is_none),
            "cross-port redirect must strip Authorization header: {:?}",
            target_auth.lock().unwrap()
        );

        target_auth.lock().unwrap().clear();
        *redirect_host.lock().unwrap() = format!("http://localhost:{}/blob", target_addr.port());
        let _ = test_client
            .download(&repo, "other.json", Instant::now() + Duration::from_secs(5))
            .unwrap();
        assert!(
            !target_auth.lock().unwrap().is_empty()
                && target_auth.lock().unwrap().iter().all(Option::is_none),
            "cross-host redirect must strip Authorization header: {:?}",
            target_auth.lock().unwrap()
        );

        stop_origin.store(true, Ordering::Release);
        stop_target.store(true, Ordering::Release);
        origin_server.join().unwrap();
        target_server.join().unwrap();
    }

    #[test]
    fn interrupted_download_resumes_via_validated_range_and_preserves_lock_inode() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let payload = b"0123456789abcdef-second-half-of-resumable-payload";
        let etag = hex::encode(Sha256::digest(payload));
        let etag_srv = etag.clone();
        let split = 16usize;
        let download_attempts = Arc::new(AtomicUsize::new(0));
        let seen_ranges = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let seen_if_ranges = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let attempts_srv = Arc::clone(&download_attempts);
        let ranges_srv = Arc::clone(&seen_ranges);
        let if_ranges_srv = Arc::clone(&seen_if_ranges);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let server = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(10);
            while !stop_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (mut stream, _) = match listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut range = None;
                let mut if_range = None;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if lower.starts_with("range:") {
                        range = Some(line["range:".len()..].trim().to_string());
                    } else if lower.starts_with("if-range:") {
                        if_range = Some(line["if-range:".len()..].trim().to_string());
                    }
                }

                if range.as_deref() == Some("bytes=0-0") {
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         x-linked-etag: \"{etag_srv}\"\r\n\
                         Content-Range: bytes 0-0/{}\r\n\
                         Content-Length: 1\r\n\
                         Connection: close\r\n\r\n\
                         0",
                        payload.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    ranges_srv.lock().unwrap().push(range.clone());
                    if_ranges_srv.lock().unwrap().push(if_range);
                    let attempt = attempts_srv.fetch_add(1, Ordering::SeqCst);
                    if attempt == 0 {
                        let header = format!(
                            "HTTP/1.1 200 OK\r\n\
                             x-repo-commit: {VALID_COMMIT}\r\n\
                             etag: \"{etag_srv}\"\r\n\
                             Content-Length: {}\r\n\
                             Connection: close\r\n\r\n",
                            payload.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(&payload[..split]);
                    } else {
                        assert_eq!(range.as_deref(), Some("bytes=16-"));
                        let rest = &payload[split..];
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\n\
                             x-repo-commit: {VALID_COMMIT}\r\n\
                             etag: \"{etag_srv}\"\r\n\
                             Content-Range: bytes {split}-{}/{}\r\n\
                             Content-Length: {}\r\n\
                             Connection: close\r\n\r\n",
                            payload.len() - 1,
                            payload.len(),
                            rest.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(rest);
                    }
                }
                let _ = stream.flush();
            }
        });

        let client = HfClient::with_parts(cache, format!("http://{addr}"), None).unwrap();
        let repo = Repo::with_revision(
            "test/resume-model".to_string(),
            hf_hub::RepoType::Model,
            "rev1".to_string(),
        );

        let first_err = client
            .download(&repo, "model.onnx", Instant::now() + Duration::from_secs(5))
            .expect_err("truncated first attempt must fail");
        assert!(
            first_err.to_string().contains("reading")
                || first_err.to_string().contains("downloaded"),
            "{first_err:#}"
        );

        let blobs = dir.path().join("hub/models--test--resume-model/blobs");
        let part_path = blobs.join(format!("{etag}.part"));
        let lock_path = blobs.join(format!("{etag}.lock"));
        assert_eq!(std::fs::read(&part_path).unwrap(), &payload[..split]);
        assert!(lock_path.exists());
        #[cfg(unix)]
        let lock_ino_before = {
            use std::os::unix::fs::MetadataExt;
            std::fs::metadata(&lock_path).unwrap().ino()
        };

        let resumed = client
            .download(&repo, "model.onnx", Instant::now() + Duration::from_secs(5))
            .unwrap();
        assert_eq!(std::fs::read(&resumed).unwrap(), payload);
        assert!(!part_path.exists());
        assert_eq!(
            seen_ranges.lock().unwrap().as_slice(),
            &[None, Some(format!("bytes={split}-"))]
        );
        assert_eq!(
            seen_if_ranges.lock().unwrap().as_slice(),
            &[None, Some(format!("\"{etag}\""))]
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(
                std::fs::metadata(&lock_path).unwrap().ino(),
                lock_ino_before,
                "lock file inode must stay stable across download attempts"
            );
        }

        stop.store(true, Ordering::Release);
        server.join().unwrap();
    }

    #[test]
    fn resume_rejects_corrupt_full_sized_part_and_restarts_on_mismatched_206_etag() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let payload = b"clean-authoritative-payload-bytes-for-integrity-check";
        let sha_etag = hex::encode(Sha256::digest(payload));

        // 1. Corrupt full-sized `.part` with SHA-256 ETag must NOT be promoted; must redownload.
        let listener_a = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr_a = listener_a.local_addr().unwrap();
        let etag_a = sha_etag.clone();
        let stop_a = Arc::new(AtomicBool::new(false));
        let stop_a_flag = Arc::clone(&stop_a);
        let srv_a = thread::spawn(move || {
            listener_a.set_nonblocking(true).unwrap();
            while !stop_a_flag.load(Ordering::Acquire) {
                let (mut stream, _) = match listener_a.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut has_range = false;
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    if line.to_ascii_lowercase().starts_with("range:") {
                        has_range = true;
                    }
                    line.clear();
                }
                let resp = if has_range {
                    format!(
                        "HTTP/1.1 206 Partial Content\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         x-linked-etag: \"{etag_a}\"\r\n\
                         Content-Range: bytes 0-0/{}\r\n\
                         Content-Length: 1\r\n\
                         Connection: close\r\n\r\n\
                         c",
                        payload.len()
                    )
                } else {
                    format!(
                        "HTTP/1.1 200 OK\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         etag: \"{etag_a}\"\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n",
                        payload.len()
                    )
                };
                let _ = stream.write_all(resp.as_bytes());
                if !has_range {
                    let _ = stream.write_all(payload);
                }
                let _ = stream.flush();
            }
        });

        let repo_a = Repo::with_revision(
            "test/corrupt-part".to_string(),
            hf_hub::RepoType::Model,
            "rev1".to_string(),
        );
        let blobs_a = dir.path().join("hub/models--test--corrupt-part/blobs");
        std::fs::create_dir_all(&blobs_a).unwrap();
        let corrupt_full = vec![b'X'; payload.len()];
        std::fs::write(blobs_a.join(format!("{sha_etag}.part")), &corrupt_full).unwrap();

        let client_a =
            HfClient::with_parts(cache.clone(), format!("http://{addr_a}"), None).unwrap();
        let path_a = client_a
            .download(
                &repo_a,
                "model.onnx",
                Instant::now() + Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(
            std::fs::read(&path_a).unwrap(),
            payload,
            "corrupt full-sized .part must be rejected and replaced by a verified download"
        );
        stop_a.store(true, Ordering::Release);
        srv_a.join().unwrap();

        // 2. Bare opaque `.part` without provenance must NOT be resumed by length:
        //    client must discard it and fetch from byte 0 with zero Range requests.
        let listener_b = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr_b = listener_b.local_addr().unwrap();
        let etag_b = "short_non_sha_etag_1".to_string();
        let etag_b_srv = etag_b.clone();
        let seen_ranges = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let seen_ranges_srv = Arc::clone(&seen_ranges);
        let stop_b = Arc::new(AtomicBool::new(false));
        let stop_b_flag = Arc::clone(&stop_b);
        let srv_b = thread::spawn(move || {
            listener_b.set_nonblocking(true).unwrap();
            while !stop_b_flag.load(Ordering::Acquire) {
                let (mut stream, _) = match listener_b.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut range = None;
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    if line.to_ascii_lowercase().starts_with("range:") {
                        range = Some(line["range:".len()..].trim().to_string());
                    }
                    line.clear();
                }
                if range.as_deref() == Some("bytes=0-0") {
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         x-linked-etag: \"{etag_b_srv}\"\r\n\
                         Content-Range: bytes 0-0/{}\r\n\
                         Content-Length: 1\r\n\
                         Connection: close\r\n\r\n\
                         c",
                        payload.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    seen_ranges_srv.lock().unwrap().push(range);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         etag: \"{etag_b_srv}\"\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n",
                        payload.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(payload);
                }
                let _ = stream.flush();
            }
        });

        let repo_b = Repo::with_revision(
            "test/opaque-no-provenance".to_string(),
            hf_hub::RepoType::Model,
            "rev1".to_string(),
        );
        let client_b = HfClient::with_parts(cache, format!("http://{addr_b}"), None).unwrap();
        let blobs_b = dir
            .path()
            .join("hub/models--test--opaque-no-provenance/blobs");
        std::fs::create_dir_all(&blobs_b).unwrap();
        // Seed the actual scoped `.part` path WITHOUT a `.part.provenance` sidecar.
        let scoped_b = scoped_artifact_key(
            "opaque",
            &client_b.origin,
            &repo_b,
            VALID_COMMIT,
            "model.onnx",
            &etag_b,
        );
        let scoped_b_part = blobs_b.join(format!("{scoped_b}.part"));
        std::fs::write(&scoped_b_part, b"BADPREFX").unwrap();

        let path_b = client_b
            .download(
                &repo_b,
                "model.onnx",
                Instant::now() + Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(
            std::fs::read(&path_b).unwrap(),
            payload,
            "unproven scoped opaque .part must be discarded and redownloaded from byte 0"
        );
        assert!(
            !scoped_b_part.exists(),
            "completed download must move/clean up the scoped opaque .part file"
        );
        assert_eq!(
            seen_ranges.lock().unwrap().as_slice(),
            &[None],
            "unproven scoped opaque .part must not issue a Range resume request"
        );

        stop_b.store(true, Ordering::Release);
        srv_b.join().unwrap();
    }

    #[test]
    fn resume_enforces_strong_etag_commit_header_and_opaque_provenance() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let payload = b"provenance-and-strong-validator-checked-payload-bytes";
        let split = 12usize;

        // 1. Weak ETag (`W/"..."`) must never issue Range/If-Range even with `.part` on disk.
        let listener_w = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr_w = listener_w.local_addr().unwrap();
        let weak_ranges = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let weak_ranges_srv = Arc::clone(&weak_ranges);
        let stop_w = Arc::new(AtomicBool::new(false));
        let stop_w_flag = Arc::clone(&stop_w);
        let srv_w = thread::spawn(move || {
            listener_w.set_nonblocking(true).unwrap();
            while !stop_w_flag.load(Ordering::Acquire) {
                let (mut stream, _) = match listener_w.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut range = None;
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    if line.to_ascii_lowercase().starts_with("range:") {
                        range = Some(line["range:".len()..].trim().to_string());
                    }
                    line.clear();
                }
                if range.as_deref() == Some("bytes=0-0") {
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         etag: W/\"weak_etag_1\"\r\n\
                         Content-Range: bytes 0-0/{}\r\n\
                         Content-Length: 1\r\n\
                         Connection: close\r\n\r\n\
                         p",
                        payload.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    weak_ranges_srv.lock().unwrap().push(range);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         etag: W/\"weak_etag_1\"\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n",
                        payload.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(payload);
                }
                let _ = stream.flush();
            }
        });

        let repo_w = Repo::with_revision(
            "test/weak-etag".to_string(),
            hf_hub::RepoType::Model,
            "rev1".to_string(),
        );
        let client_w =
            HfClient::with_parts(cache.clone(), format!("http://{addr_w}"), None).unwrap();
        let blobs_w = dir.path().join("hub/models--test--weak-etag/blobs");
        std::fs::create_dir_all(&blobs_w).unwrap();
        // Seed the actual scoped weak `.part` path with corrupt bytes to verify rejection.
        let scoped_w = scoped_artifact_key(
            "weak",
            &client_w.origin,
            &repo_w,
            VALID_COMMIT,
            "model.onnx",
            "weak_etag_1",
        );
        let scoped_w_part = blobs_w.join(format!("{scoped_w}.part"));
        std::fs::write(&scoped_w_part, b"BADWEAKPRFX!").unwrap();

        let path_w = client_w
            .download(
                &repo_w,
                "model.onnx",
                Instant::now() + Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(std::fs::read(&path_w).unwrap(), payload);
        assert!(
            !scoped_w_part.exists(),
            "completed weak-ETag download must move/clean up the scoped .part file"
        );
        assert_eq!(
            weak_ranges.lock().unwrap().as_slice(),
            &[None],
            "weak ETag must discard existing scoped .part and restart cleanly from byte 0 without Range"
        );
        stop_w.store(true, Ordering::Release);
        srv_w.join().unwrap();

        // 2. Opaque strong ETag interrupted mid-stream writes provenance, resumes cleanly,
        //    and restarts from byte 0 when origin 206 omits `x-repo-commit` or weakens ETag.
        for bad_206_mode in ["missing_commit", "weak_etag", "valid_resume"] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let etag = format!("opaque_strong_{bad_206_mode}");
            let etag_srv = etag.clone();
            let seen_ranges = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
            let seen_ranges_srv = Arc::clone(&seen_ranges);
            let body_attempt = Arc::new(AtomicUsize::new(0));
            let body_attempt_srv = Arc::clone(&body_attempt);
            let stop = Arc::new(AtomicBool::new(false));
            let stop_flag = Arc::clone(&stop);
            let mode = bad_206_mode.to_string();

            let srv = thread::spawn(move || {
                listener.set_nonblocking(true).unwrap();
                while !stop_flag.load(Ordering::Acquire) {
                    let (mut stream, _) = match listener.accept() {
                        Ok(c) => c,
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                            continue;
                        }
                        Err(_) => break,
                    };
                    stream.set_nonblocking(false).unwrap();
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut range = None;
                    let mut line = String::new();
                    while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                        if line.to_ascii_lowercase().starts_with("range:") {
                            range = Some(line["range:".len()..].trim().to_string());
                        }
                        line.clear();
                    }
                    if range.as_deref() == Some("bytes=0-0") {
                        let resp = format!(
                            "HTTP/1.1 206 Partial Content\r\n\
                             x-repo-commit: {VALID_COMMIT}\r\n\
                             etag: \"{etag_srv}\"\r\n\
                             Content-Range: bytes 0-0/{}\r\n\
                             Content-Length: 1\r\n\
                             Connection: close\r\n\r\n\
                             p",
                            payload.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    } else {
                        seen_ranges_srv.lock().unwrap().push(range.clone());
                        let attempt = body_attempt_srv.fetch_add(1, Ordering::SeqCst);
                        if attempt == 0 {
                            // Truncate first attempt after `split` bytes so client writes provenance.
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\n\
                                 x-repo-commit: {VALID_COMMIT}\r\n\
                                 etag: \"{etag_srv}\"\r\n\
                                 Content-Length: {}\r\n\
                                 Connection: close\r\n\r\n",
                                payload.len()
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            let _ = stream.write_all(&payload[..split]);
                        } else if range.is_some() {
                            let rest = &payload[split..];
                            let resp = match mode.as_str() {
                                "missing_commit" => format!(
                                    "HTTP/1.1 206 Partial Content\r\n\
                                     etag: \"{etag_srv}\"\r\n\
                                     Content-Range: bytes {split}-{}/{}\r\n\
                                     Content-Length: {}\r\n\
                                     Connection: close\r\n\r\n",
                                    payload.len() - 1,
                                    payload.len(),
                                    rest.len()
                                ),
                                "weak_etag" => format!(
                                    "HTTP/1.1 206 Partial Content\r\n\
                                     x-repo-commit: {VALID_COMMIT}\r\n\
                                     etag: W/\"{etag_srv}\"\r\n\
                                     Content-Range: bytes {split}-{}/{}\r\n\
                                     Content-Length: {}\r\n\
                                     Connection: close\r\n\r\n",
                                    payload.len() - 1,
                                    payload.len(),
                                    rest.len()
                                ),
                                _ => format!(
                                    "HTTP/1.1 206 Partial Content\r\n\
                                     x-repo-commit: {VALID_COMMIT}\r\n\
                                     etag: \"{etag_srv}\"\r\n\
                                     Content-Range: bytes {split}-{}/{}\r\n\
                                     Content-Length: {}\r\n\
                                     Connection: close\r\n\r\n",
                                    payload.len() - 1,
                                    payload.len(),
                                    rest.len()
                                ),
                            };
                            let _ = stream.write_all(resp.as_bytes());
                            let _ = stream.write_all(rest);
                        } else {
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\n\
                                 x-repo-commit: {VALID_COMMIT}\r\n\
                                 etag: \"{etag_srv}\"\r\n\
                                 Content-Length: {}\r\n\
                                 Connection: close\r\n\r\n",
                                payload.len()
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            let _ = stream.write_all(payload);
                        }
                    }
                    let _ = stream.flush();
                }
            });

            let repo = Repo::with_revision(
                format!("test/opaque-{bad_206_mode}"),
                hf_hub::RepoType::Model,
                "rev1".to_string(),
            );
            let client =
                HfClient::with_parts(cache.clone(), format!("http://{addr}"), None).unwrap();

            assert!(
                client
                    .download(&repo, "model.onnx", Instant::now() + Duration::from_secs(5))
                    .is_err(),
                "first truncated attempt must fail"
            );
            let blobs_dir = dir
                .path()
                .join(format!("hub/models--test--opaque-{bad_206_mode}/blobs"));
            let scoped_key = scoped_artifact_key(
                "opaque",
                &client.origin,
                &repo,
                VALID_COMMIT,
                "model.onnx",
                &etag,
            );
            assert!(
                blobs_dir
                    .join(format!("{scoped_key}.part.provenance"))
                    .is_file(),
                "interrupted opaque strong-ETag download must record scoped provenance"
            );

            let path = client
                .download(&repo, "model.onnx", Instant::now() + Duration::from_secs(5))
                .unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), payload);
            assert!(
                !blobs_dir
                    .join(format!("{scoped_key}.part.provenance"))
                    .exists(),
                "completed download must remove provenance sidecar"
            );
            if bad_206_mode == "valid_resume" {
                assert_eq!(
                    seen_ranges.lock().unwrap().as_slice(),
                    &[None, Some(format!("bytes={split}-"))]
                );
            } else {
                assert_eq!(
                    seen_ranges.lock().unwrap().as_slice(),
                    &[None, Some(format!("bytes={split}-")), None],
                    "mode {bad_206_mode} must reject invalid 206 and restart from byte 0"
                );
            }

            stop.store(true, Ordering::Release);
            srv.join().unwrap();
        }
    }

    #[test]
    fn weak_etag_publishes_content_addressed_blobs_without_clobbering_earlier_snapshots() {
        const COMMIT_1: &str = "1111111111111111111111111111111111111111";
        const COMMIT_2: &str = "2222222222222222222222222222222222222222";
        let payload_1 = b"commit-one-bytes-with-shared-weak-etag";
        let payload_2 = b"commit-two-completely-different-bytes!";

        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let server = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(10);
            while !stop_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (mut stream, _) = match listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut range = None;
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    if line.to_ascii_lowercase().starts_with("range:") {
                        range = Some(line["range:".len()..].trim().to_string());
                    }
                    line.clear();
                }

                let (commit, body): (&str, &[u8]) =
                    if path.contains("/rev1/") || path.contains(COMMIT_1) {
                        (COMMIT_1, payload_1)
                    } else {
                        (COMMIT_2, payload_2)
                    };

                if range.as_deref() == Some("bytes=0-0") {
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\n\
                         x-repo-commit: {commit}\r\n\
                         etag: W/\"shared_weak_tag\"\r\n\
                         Content-Range: bytes 0-0/{}\r\n\
                         Content-Length: 1\r\n\
                         Connection: close\r\n\r\n\
                         c",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\n\
                         x-repo-commit: {commit}\r\n\
                         etag: W/\"shared_weak_tag\"\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(body);
                }
                let _ = stream.flush();
            }
        });

        let client = HfClient::with_parts(cache, format!("http://{addr}"), None).unwrap();
        let repo_1 = Repo::with_revision(
            "test/weak-commits".to_string(),
            hf_hub::RepoType::Model,
            "rev1".to_string(),
        );
        let repo_2 = Repo::with_revision(
            "test/weak-commits".to_string(),
            hf_hub::RepoType::Model,
            "rev2".to_string(),
        );

        let snap_1 = client
            .download(
                &repo_1,
                "model.onnx",
                Instant::now() + Duration::from_secs(5),
            )
            .unwrap();
        let snap_2 = client
            .download(
                &repo_2,
                "model.onnx",
                Instant::now() + Duration::from_secs(5),
            )
            .unwrap();

        assert_eq!(
            std::fs::read(&snap_1).unwrap(),
            payload_1,
            "downloading a second commit with the same weak ETag must never clobber commit 1's snapshot"
        );
        assert_eq!(std::fs::read(&snap_2).unwrap(), payload_2);

        let blobs_dir = dir.path().join("hub/models--test--weak-commits/blobs");
        let sha_1 = hex::encode(Sha256::digest(payload_1));
        let sha_2 = hex::encode(Sha256::digest(payload_2));
        assert_ne!(sha_1, sha_2);
        assert_eq!(std::fs::read(blobs_dir.join(&sha_1)).unwrap(), payload_1);
        assert_eq!(std::fs::read(blobs_dir.join(&sha_2)).unwrap(), payload_2);
        assert!(
            !blobs_dir.join("shared_weak_tag").exists(),
            "weak ETag must not publish directly under the mutable weak tag name"
        );

        stop.store(true, Ordering::Release);
        server.join().unwrap();
    }

    #[test]
    fn opaque_strong_etag_scopes_provenance_and_blobs_per_artifact_and_origin() {
        let payload_a = b"FILE-A-BYTES-0123456789-SAME-LEN!";
        let payload_b = b"FILE-B-OTHER-9876543210-SAME-LEN!";
        assert_eq!(payload_a.len(), payload_b.len());
        let split = 12usize;

        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let file_a_attempts = Arc::new(AtomicUsize::new(0));
        let file_a_attempts_srv = Arc::clone(&file_a_attempts);
        let file_a_ranges = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let file_b_ranges = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let a_ranges_srv = Arc::clone(&file_a_ranges);
        let b_ranges_srv = Arc::clone(&file_b_ranges);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let server = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(10);
            while !stop_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (mut stream, _) = match listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut range = None;
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    if line.to_ascii_lowercase().starts_with("range:") {
                        range = Some(line["range:".len()..].trim().to_string());
                    }
                    line.clear();
                }

                let is_a = path.ends_with("/file_a.bin");
                let body = if is_a { payload_a } else { payload_b };
                if range.as_deref() == Some("bytes=0-0") {
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         etag: \"shared_strong_opaque_tag\"\r\n\
                         Content-Range: bytes 0-0/{}\r\n\
                         Content-Length: 1\r\n\
                         Connection: close\r\n\r\n\
                         F",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if is_a {
                    a_ranges_srv.lock().unwrap().push(range.clone());
                    let attempt = file_a_attempts_srv.fetch_add(1, Ordering::SeqCst);
                    if attempt == 0 {
                        // Truncate first attempt of file_a.bin after `split` bytes.
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\n\
                             x-repo-commit: {VALID_COMMIT}\r\n\
                             etag: \"shared_strong_opaque_tag\"\r\n\
                             Content-Length: {}\r\n\
                             Connection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.write_all(&body[..split]);
                    } else {
                        let rest = &body[split..];
                        let resp = format!(
                            "HTTP/1.1 206 Partial Content\r\n\
                             x-repo-commit: {VALID_COMMIT}\r\n\
                             etag: \"shared_strong_opaque_tag\"\r\n\
                             Content-Range: bytes {split}-{}/{}\r\n\
                             Content-Length: {}\r\n\
                             Connection: close\r\n\r\n",
                            body.len() - 1,
                            body.len(),
                            rest.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.write_all(rest);
                    }
                } else {
                    b_ranges_srv.lock().unwrap().push(range);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         etag: \"shared_strong_opaque_tag\"\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(body);
                }
                let _ = stream.flush();
            }
        });

        let client = HfClient::with_parts(cache, format!("http://{addr}"), None).unwrap();
        let repo = Repo::with_revision(
            "test/shared-opaque".to_string(),
            hf_hub::RepoType::Model,
            "rev1".to_string(),
        );

        // 1. Interrupt file_a.bin mid-transfer (leaves scoped `.part` + provenance for file_a.bin).
        assert!(
            client
                .download(&repo, "file_a.bin", Instant::now() + Duration::from_secs(5))
                .is_err()
        );

        // 2. Download file_b.bin in the SAME commit with the SAME strong opaque ETag & size:
        //    must NOT reuse file_a.bin's partial prefix and must publish its own immutable bytes.
        let path_b = client
            .download(&repo, "file_b.bin", Instant::now() + Duration::from_secs(5))
            .unwrap();
        assert_eq!(std::fs::read(&path_b).unwrap(), payload_b);
        assert_eq!(
            file_b_ranges.lock().unwrap().as_slice(),
            &[None],
            "file_b.bin must not resume from file_a.bin's partial"
        );

        // 3. Resume file_a.bin: must resume its own scoped prefix and leave file_b.bin intact.
        let path_a = client
            .download(&repo, "file_a.bin", Instant::now() + Duration::from_secs(5))
            .unwrap();
        assert_eq!(std::fs::read(&path_a).unwrap(), payload_a);
        assert_eq!(
            std::fs::read(&path_b).unwrap(),
            payload_b,
            "publishing file_a.bin must not overwrite file_b.bin"
        );
        assert_eq!(
            file_a_ranges.lock().unwrap().as_slice(),
            &[None, Some(format!("bytes={split}-"))]
        );

        // 4. Different origin must produce a distinct staging key and fail provenance validation.
        let other_origin = Origin::parse("https://other.example.com").unwrap();
        assert_ne!(
            scoped_artifact_key(
                "opaque",
                &client.origin,
                &repo,
                VALID_COMMIT,
                "file_a.bin",
                "shared_strong_opaque_tag"
            ),
            scoped_artifact_key(
                "opaque",
                &other_origin,
                &repo,
                VALID_COMMIT,
                "file_a.bin",
                "shared_strong_opaque_tag"
            )
        );

        stop.store(true, Ordering::Release);
        server.join().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn download_atomically_replaces_stale_legacy_and_dangling_snapshot_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let verified_payload = b"verified-content-addressed-blob-bytes";
        let verified_sha = hex::encode(Sha256::digest(verified_payload));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let server = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(10);
            while !stop_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (mut stream, _) = match listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut range = None;
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    if line.to_ascii_lowercase().starts_with("range:") {
                        range = Some(line["range:".len()..].trim().to_string());
                    }
                    line.clear();
                }
                if range.as_deref() == Some("bytes=0-0") {
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         etag: \"legacy_opaque_tag\"\r\n\
                         Content-Range: bytes 0-0/{}\r\n\
                         Content-Length: 1\r\n\
                         Connection: close\r\n\r\n\
                         v",
                        verified_payload.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         etag: \"legacy_opaque_tag\"\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n",
                        verified_payload.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(verified_payload);
                }
                let _ = stream.flush();
            }
        });

        let repo = Repo::with_revision(
            "test/legacy-snapshot".to_string(),
            hf_hub::RepoType::Model,
            "rev1".to_string(),
        );
        let model_root = dir.path().join("hub/models--test--legacy-snapshot");
        let blobs_dir = model_root.join("blobs");
        let snap_dir = model_root.join(format!("snapshots/{VALID_COMMIT}"));
        std::fs::create_dir_all(&blobs_dir).unwrap();
        std::fs::create_dir_all(&snap_dir).unwrap();

        // 1. Seed a legacy ETag-named blob + snapshot symlink pointing to stale bytes.
        let legacy_blob = blobs_dir.join("legacy_opaque_tag");
        std::fs::write(&legacy_blob, b"STALE-LEGACY-BYTES").unwrap();
        let snap_path = snap_dir.join("model.onnx");
        std::os::unix::fs::symlink("../../blobs/legacy_opaque_tag", &snap_path).unwrap();

        let client = HfClient::with_parts(cache, format!("http://{addr}"), None).unwrap();
        let out = client
            .download(&repo, "model.onnx", Instant::now() + Duration::from_secs(5))
            .unwrap();
        assert_eq!(out, snap_path);
        assert_eq!(
            std::fs::read(&snap_path).unwrap(),
            verified_payload,
            "stale legacy snapshot symlink must be atomically replaced with the verified content-addressed blob"
        );
        assert_eq!(
            std::fs::read_link(&snap_path).unwrap(),
            PathBuf::from(format!("../../blobs/{verified_sha}"))
        );

        // 2. Dangling snapshot symlink must also be atomically replaced.
        let dangling_snap = snap_dir.join("dangling.onnx");
        std::os::unix::fs::symlink("../../blobs/does-not-exist", &dangling_snap).unwrap();
        let out2 = client
            .download(
                &repo,
                "dangling.onnx",
                Instant::now() + Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(out2, dangling_snap);
        assert_eq!(std::fs::read(&dangling_snap).unwrap(), verified_payload);
        assert_eq!(
            std::fs::read_link(&dangling_snap).unwrap().as_os_str(),
            std::ffi::OsStr::new(&format!("../../blobs/{verified_sha}"))
        );

        // 3. Symlink containing an unnormalized `.` segment (`../../blobs/./<sha>`)
        //    has the same Path equality and inode, but must be atomically replaced
        //    with the canonical raw relative target `../../blobs/<sha>`.
        let dot_snap = snap_dir.join("dot_segment.onnx");
        std::os::unix::fs::symlink(format!("../../blobs/./{verified_sha}"), &dot_snap).unwrap();
        let out3 = client
            .download(
                &repo,
                "dot_segment.onnx",
                Instant::now() + Duration::from_secs(5),
            )
            .unwrap();
        assert_eq!(out3, dot_snap);
        assert_eq!(std::fs::read(&dot_snap).unwrap(), verified_payload);
        assert_eq!(
            std::fs::read_link(&dot_snap).unwrap().as_os_str(),
            std::ffi::OsStr::new(&format!("../../blobs/{verified_sha}")),
            "symlink with internal `.` component must be normalized atomically"
        );

        stop.store(true, Ordering::Release);
        server.join().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_cached_blob_is_replaced_under_lock_for_sha256_and_opaque_downloads() {
        use codesage_protocol::work::{StopReason, WorkControl, WorkStopped};
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let payload = b"clean-replacement-bytes-for-unreadable-blob";
        let sha_hex = hex::encode(Sha256::digest(payload));
        let sha_srv = sha_hex.clone();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let server = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(10);
            while !stop_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (mut stream, _) = match listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut range = None;
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    if line.to_ascii_lowercase().starts_with("range:") {
                        range = Some(line["range:".len()..].trim().to_string());
                    }
                    line.clear();
                }

                let etag = if path.contains("sha256-case") {
                    sha_srv.as_str()
                } else {
                    "opaque_unreadable_tag"
                };
                if range.as_deref() == Some("bytes=0-0") {
                    let resp = format!(
                        "HTTP/1.1 206 Partial Content\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         x-linked-etag: \"{etag}\"\r\n\
                         Content-Range: bytes 0-0/{}\r\n\
                         Content-Length: 1\r\n\
                         Connection: close\r\n\r\n\
                         c",
                        payload.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\n\
                         x-repo-commit: {VALID_COMMIT}\r\n\
                         etag: \"{etag}\"\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n",
                        payload.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.write_all(payload);
                }
                let _ = stream.flush();
            }
        });

        let client = HfClient::with_parts(cache, format!("http://{addr}"), None).unwrap();

        // Test both (a) strong SHA-256 reuse path and (b) opaque/weak deduplication path.
        for model_name in ["test/sha256-case", "test/opaque-case"] {
            let repo = Repo::with_revision(
                model_name.to_string(),
                hf_hub::RepoType::Model,
                "rev1".to_string(),
            );
            let dir_name = model_name.replace('/', "--");
            let blobs_dir = dir.path().join(format!("hub/models--{dir_name}/blobs"));
            std::fs::create_dir_all(&blobs_dir).unwrap();
            let existing_blob = blobs_dir.join(&sha_hex);
            std::fs::write(&existing_blob, vec![b'X'; payload.len()]).unwrap();
            std::fs::set_permissions(&existing_blob, std::fs::Permissions::from_mode(0o000))
                .unwrap();

            // Skip chmod-enforcement check only if running as root (CAP_DAC_OVERRIDE).
            let unreadable = File::open(&existing_blob).is_err();
            if unreadable {
                let err_expired = verify_cached_blob_sha256(
                    &existing_blob,
                    &sha_hex,
                    Instant::now().checked_sub(Duration::from_secs(1)).unwrap(),
                )
                .expect_err("expired deadline must not be swallowed as cache miss");
                assert!(err_expired.chain().any(|c| c.is::<HfTimeoutError>()));

                let cancelled = WorkControl::new(None);
                cancelled.cancel(StopReason::ClientCancelled);
                let err_cancel = {
                    let _scope = cancelled.enter();
                    verify_cached_blob_sha256(
                        &existing_blob,
                        &sha_hex,
                        Instant::now() + Duration::from_secs(5),
                    )
                }
                .expect_err("WorkControl cancellation must not be swallowed as cache miss");
                assert_eq!(
                    err_cancel.downcast_ref::<WorkStopped>().map(|s| s.reason),
                    Some(StopReason::ClientCancelled)
                );

                assert!(
                    !verify_cached_blob_sha256(
                        &existing_blob,
                        &sha_hex,
                        Instant::now() + Duration::from_secs(5),
                    )
                    .unwrap(),
                    "unreadable cached blob must be treated as a cache miss"
                );
            }

            let snap = client
                .download(&repo, "model.onnx", Instant::now() + Duration::from_secs(5))
                .unwrap();
            assert_eq!(
                std::fs::read(&snap).unwrap(),
                payload,
                "unreadable same-sized cached blob for {model_name} must be replaced cleanly under lock"
            );
            assert_eq!(std::fs::read(&existing_blob).unwrap(), payload);
        }

        stop.store(true, Ordering::Release);
        server.join().unwrap();
    }

    #[test]
    fn blob_verification_and_publish_abort_on_cancellation_and_expired_deadline() {
        use codesage_protocol::work::{StopReason, WorkControl, WorkStopped};

        let dir = tempfile::tempdir().unwrap();
        let payload = vec![b'Z'; COPY_BUF_LEN * 2 + 17];
        let expected_sha = hex::encode(Sha256::digest(&payload));
        let part_path = dir.path().join("blob.part");
        let blob_path = dir.path().join("blob");
        std::fs::write(&part_path, &payload).unwrap();

        // 1. Expired deadline aborts SHA-256 verification cleanly.
        let expired = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
        let err = verify_file_sha256(&part_path, &expected_sha, expired)
            .expect_err("expired deadline must abort verification");
        assert!(err.chain().any(|c| c.is::<HfTimeoutError>()), "{err:#}");

        // 2. Cancelled WorkControl aborts verification and never publishes full-sized `.part`.
        let control = WorkControl::new(None);
        control.cancel(StopReason::ClientCancelled);
        let cache = Cache::new(dir.path().join("hub"));
        let client = HfClient::with_parts(cache, "http://127.0.0.1:1".to_string(), None).unwrap();
        let metadata = FileMetadata {
            commit_hash: VALID_COMMIT.to_string(),
            etag: expected_sha.clone(),
            etag_is_weak: false,
            size: payload.len() as u64,
        };
        let scope = ProvenanceScope {
            origin: &client.origin,
            repo_url: "test/cancel-verify".to_string(),
            filename: "model.onnx",
        };
        let err = {
            let _scope = control.enter();
            client.download_resumable(
                "http://127.0.0.1:1/unused",
                &part_path,
                &blob_path,
                &metadata,
                &scope,
                Instant::now() + Duration::from_secs(5),
            )
        }
        .expect_err("cancelled control must abort before promoting .part");
        assert_eq!(
            err.downcast_ref::<WorkStopped>().map(|s| s.reason),
            Some(StopReason::ClientCancelled),
            "{err:#}"
        );
        assert!(
            !blob_path.exists(),
            "aborted verification must never rename/publish the blob"
        );
        assert!(part_path.exists());
    }

    #[test]
    fn connect_proxy_rejects_oversized_response_headers_deterministically() {
        use std::collections::VecDeque;

        #[derive(Debug)]
        struct ChunkedMockTransport {
            buffers: LazyBuffers,
            chunks: VecDeque<Vec<u8>>,
        }

        impl ChunkedMockTransport {
            fn new(chunks: Vec<Vec<u8>>) -> Self {
                Self {
                    buffers: LazyBuffers::new(128 * 1024, 4096),
                    chunks: chunks.into(),
                }
            }
        }

        impl Transport for ChunkedMockTransport {
            fn buffers(&mut self) -> &mut dyn Buffers {
                &mut self.buffers
            }

            fn transmit_output(
                &mut self,
                _amount: usize,
                _timeout: NextTimeout,
            ) -> Result<(), ureq::Error> {
                Ok(())
            }

            fn await_input(&mut self, _timeout: NextTimeout) -> Result<bool, ureq::Error> {
                let Some(chunk) = self.chunks.pop_front() else {
                    return Ok(false);
                };
                let dst = self.buffers.input_append_buf();
                let n = chunk.len().min(dst.len());
                dst[..n].copy_from_slice(&chunk[..n]);
                self.buffers.input_appended(n);
                Ok(n > 0)
            }

            fn is_open(&mut self) -> bool {
                false
            }
        }

        let no_timeout = NextTimeout {
            after: ureq::unversioned::transport::time::Duration::NotHappening,
            reason: ureq::Timeout::Global,
        };

        // 1. Single-chunk complete CONNECT header exceeding 64 KiB must fail deterministically
        //    on the terminator-offset check (`header_end > MAX_PROXY_HEADER_BYTES`).
        let prefix = "HTTP/1.1 200 Connection Established\r\nX-Pad: ";
        let single_oversized = format!(
            "{prefix}{}\r\n\r\n",
            "a".repeat(MAX_PROXY_HEADER_BYTES + 128)
        );
        let expected_oversized_len = single_oversized.len();
        let mut t_single = ChunkedMockTransport::new(vec![single_oversized.into_bytes()]);
        let err_single = read_connect_proxy_response(&mut t_single, no_timeout)
            .expect_err("single-chunk >64 KiB header must fail");
        assert!(
            matches!(
                err_single,
                (false, ureq::Error::LargeResponseHeader(len, max))
                    if len == expected_oversized_len && max == MAX_PROXY_HEADER_BYTES
            ),
            "expected deterministic LargeResponseHeader({expected_oversized_len}, {MAX_PROXY_HEADER_BYTES}), got: {err_single:?}"
        );

        // 2. Fragmented exact 64 KiB unterminated prefix followed by `\r\n\r\n` must fail
        //    deterministically with `len == MAX_PROXY_HEADER_BYTES` before reading chunk 2.
        let frag_chunk1 = format!(
            "{prefix}{}",
            "b".repeat(MAX_PROXY_HEADER_BYTES - prefix.len())
        );
        assert_eq!(frag_chunk1.len(), MAX_PROXY_HEADER_BYTES);
        let mut t_frag =
            ChunkedMockTransport::new(vec![frag_chunk1.into_bytes(), b"\r\n\r\n".to_vec()]);
        let err_frag = read_connect_proxy_response(&mut t_frag, no_timeout)
            .expect_err("fragmented 64 KiB unterminated prefix must fail");
        assert!(
            matches!(
                err_frag,
                (false, ureq::Error::LargeResponseHeader(len, max))
                    if len == MAX_PROXY_HEADER_BYTES && max == MAX_PROXY_HEADER_BYTES
            ),
            "expected LargeResponseHeader({MAX_PROXY_HEADER_BYTES}, {MAX_PROXY_HEADER_BYTES}), got: {err_frag:?}"
        );
        assert_eq!(
            t_frag.chunks.len(),
            1,
            "rejection must occur immediately after the 64 KiB unterminated chunk"
        );

        // 3. Exact 64 KiB complete header (terminator ending at MAX_PROXY_HEADER_BYTES) is accepted.
        let exact_ok = format!(
            "{prefix}{}\r\n\r\n",
            "c".repeat(MAX_PROXY_HEADER_BYTES - prefix.len() - 4)
        );
        assert_eq!(exact_ok.len(), MAX_PROXY_HEADER_BYTES);
        let mut t_ok = ChunkedMockTransport::new(vec![exact_ok.into_bytes()]);
        read_connect_proxy_response(&mut t_ok, no_timeout)
            .expect("exact 64 KiB complete CONNECT header must succeed");

        // 4. Live socket end-to-end check against a mock HTTP CONNECT proxy returning >64 KiB.
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let proxy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let proxy_server = thread::spawn(move || {
            proxy_listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(5);
            while !stop_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (mut stream, _) = match proxy_listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    line.clear();
                }
                let pad = "a".repeat(MAX_PROXY_HEADER_BYTES + 128);
                let resp = format!("HTTP/1.1 200 Connection Established\r\nX-Pad: {pad}\r\n\r\n");
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
                break;
            }
        });

        let proxy = Proxy::new(&format!("http://{proxy_addr}")).unwrap();
        let client = HfClient::with_parts(cache, "http://127.0.0.1:9".to_string(), None)
            .unwrap()
            .with_proxy(Some(proxy));
        let err = client
            .repo_info(
                &Repo::model("test/huge-proxy-hdr".to_string()),
                Instant::now() + Duration::from_secs(5),
            )
            .expect_err("oversized >64 KiB CONNECT response header must be rejected");
        assert!(
            matches!(
                err.downcast_ref::<ureq::Error>(),
                Some(ureq::Error::LargeResponseHeader(len, max))
                    if *len >= MAX_PROXY_HEADER_BYTES && *max == MAX_PROXY_HEADER_BYTES
            ),
            "expected LargeResponseHeader >= {MAX_PROXY_HEADER_BYTES}, got: {err:#}"
        );

        stop.store(true, Ordering::Release);
        proxy_server.join().unwrap();
    }

    #[test]
    fn https_over_http_connect_supports_ipv6_literal_origin() {
        use rustls::ServerConfig;
        use rustls::ServerConnection;
        use rustls_pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};

        // Test-only ECDSA P-256 CA + leaf cert with SAN IP:::1 (valid 2020-2125).
        const TEST_CA_DER_HEX: &str = "3082016030820107a003020102020101300a06082a8648ce3d04030230173115301306035504030c0c746573742d726f6f742d63613020170d3230303130313030303030305a180f32313235303130313030303030305a30173115301306035504030c0c746573742d726f6f742d63613059301306072a8648ce3d020106082a8648ce3d0301070342000426aab5dd8db71f0f06db73907ef31edc10386f24fd02dac4514cdebf212361ce9f0e355f7a4fe5c19c7741d8af720148b47bc2226a7414f8bb1e7a95eec5f317a3423040300f0603551d130101ff040530030101ff300e0603551d0f0101ff040403020106301d0603551d0e041604148ffa1a48f88538a78fdfb7165982fc5b599adb12300a06082a8648ce3d04030203470030440220321d7b3d860516863f8b82c7b99337793c1005eca6f3c20eba1562768c65956602204e17e259677de41b0c975dd970fb382278268779e63e6b2792882d6324181b39";
        const TEST_LEAF_DER_HEX: &str = "308201b93082015fa003020102020102300a06082a8648ce3d04030230173115301306035504030c0c746573742d726f6f742d63613020170d3230303130313030303030305a180f32313235303130313030303030305a301d311b301906035504030c12697076362d6c6f6f706261636b2d746573743059301306072a8648ce3d020106082a8648ce3d0301070342000409d8d1bd7611af8786994e2d382ef8ff4043913951ad233ea960e0d3076bb5de169b84765b7c1777c38029b1c32a73f57ea664f6d5242e9e3b1ac0bb19c83422a38193308190300c0603551d130101ff04023000300e0603551d0f0101ff04040302078030130603551d25040c300a06082b06010505070301301b0603551d1104143012871000000000000000000000000000000001301d0603551d0e04160414dbc2bd7b473df75d8564f50a1f6cbab0eb9683b7301f0603551d230418301680148ffa1a48f88538a78fdfb7165982fc5b599adb12300a06082a8648ce3d040302034800304502202bb1ce5172230a62d1a187179d5a066afd7afb1ec01154733423f930cc16d7ca022100a891f6cecf0d2d72dd625b2e5ef2c95d2309c771ce2948450b04a0471df61b52";
        const TEST_KEY_DER_HEX: &str = "308187020100301306072a8648ce3d020106082a8648ce3d030107046d306b0201010420d2ab0714fd46520f26275c23ee527da59d890bc1317d3497d3640497b0e8a15ea1440342000409d8d1bd7611af8786994e2d382ef8ff4043913951ad233ea960e0d3076bb5de169b84765b7c1777c38029b1c32a73f57ea664f6d5242e9e3b1ac0bb19c83422";

        // Unit check: bracketed IPv6 URI yields unbracketed IpAddress ServerName.
        let ipv6_uri: Uri = "https://[::1]:8443/api/models/test/v6".parse().unwrap();
        assert_eq!(
            server_name_from_uri(&ipv6_uri).unwrap(),
            ServerName::IpAddress(IpAddr::V6(Ipv6Addr::LOCALHOST).into())
        );

        let ca_der = hex::decode(TEST_CA_DER_HEX).unwrap();
        let leaf_der = hex::decode(TEST_LEAF_DER_HEX).unwrap();
        let key_der = hex::decode(TEST_KEY_DER_HEX).unwrap();

        let origin_listener = TcpListener::bind("[::1]:0").unwrap();
        let origin_addr = origin_listener.local_addr().unwrap();
        let server_cfg = Arc::new(
            ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_protocol_versions(ALL_VERSIONS)
                .unwrap()
                .with_no_client_auth()
                .with_single_cert(
                    vec![CertificateDer::from(leaf_der)],
                    PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key_der)),
                )
                .unwrap(),
        );

        let seen_origin_host = Arc::new(Mutex::new(None::<String>));
        let seen_origin_auth = Arc::new(Mutex::new(None::<String>));
        let origin_host_srv = Arc::clone(&seen_origin_host);
        let origin_auth_srv = Arc::clone(&seen_origin_auth);
        let stop_origin = Arc::new(AtomicBool::new(false));
        let stop_origin_flag = Arc::clone(&stop_origin);

        let origin_server = thread::spawn(move || {
            origin_listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(10);
            while !stop_origin_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (stream, _) = match origin_listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
                let conn = ServerConnection::new(Arc::clone(&server_cfg)).unwrap();
                let mut tls = StreamOwned::new(conn, stream);
                let mut req_bytes = Vec::new();
                let mut buf = [0u8; 1024];
                while !req_bytes.windows(4).any(|w| w == b"\r\n\r\n") {
                    match tls.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => req_bytes.extend_from_slice(&buf[..n]),
                    }
                }
                let req_text = String::from_utf8_lossy(&req_bytes);
                for line in req_text.lines() {
                    let lower = line.to_ascii_lowercase();
                    if lower.starts_with("host:") {
                        *origin_host_srv.lock().unwrap() =
                            Some(line["host:".len()..].trim().to_string());
                    } else if lower.starts_with("authorization:") {
                        *origin_auth_srv.lock().unwrap() =
                            Some(line["authorization:".len()..].trim().to_string());
                    }
                }
                let body = r#"{"siblings":[{"rfilename":"onnx/model.onnx"}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = tls.write_all(resp.as_bytes());
                let _ = tls.flush();
                break;
            }
        });

        let proxy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        let seen_connect_target = Arc::new(Mutex::new(None::<String>));
        let seen_connect_host = Arc::new(Mutex::new(None::<String>));
        let seen_proxy_plaintext_auth = Arc::new(AtomicBool::new(false));
        let ct_srv = Arc::clone(&seen_connect_target);
        let ch_srv = Arc::clone(&seen_connect_host);
        let pa_srv = Arc::clone(&seen_proxy_plaintext_auth);
        let stop_proxy = Arc::new(AtomicBool::new(false));
        let stop_proxy_flag = Arc::clone(&stop_proxy);

        let proxy_server = thread::spawn(move || {
            proxy_listener.set_nonblocking(true).unwrap();
            let until = Instant::now() + Duration::from_secs(10);
            while !stop_proxy_flag.load(Ordering::Acquire) && Instant::now() < until {
                let (mut client_stream, _) = match proxy_listener.accept() {
                    Ok(c) => c,
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                client_stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(client_stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let target = req_line.split_whitespace().nth(1).unwrap_or("").to_string();
                *ct_srv.lock().unwrap() = Some(target.clone());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    let lower = line.to_ascii_lowercase();
                    if lower.starts_with("host:") {
                        *ch_srv.lock().unwrap() = Some(line["host:".len()..].trim().to_string());
                    } else if lower.starts_with("authorization:") {
                        pa_srv.store(true, Ordering::Release);
                    }
                    line.clear();
                }
                if let Ok(mut upstream) = TcpStream::connect(&target) {
                    let _ = client_stream.write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n");
                    let _ = client_stream.flush();
                    let mut c_in = client_stream.try_clone().unwrap();
                    let mut u_out = upstream.try_clone().unwrap();
                    let t1 = thread::spawn(move || {
                        let _ = io::copy(&mut c_in, &mut u_out);
                        let _ = u_out.shutdown(Shutdown::Write);
                    });
                    let _ = io::copy(&mut upstream, &mut client_stream);
                    let _ = client_stream.shutdown(Shutdown::Write);
                    let _ = t1.join();
                }
                break;
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let proxy = Proxy::new(&format!("http://{proxy_addr}")).unwrap();
        let expected_authority = format!("[::1]:{}", origin_addr.port());
        let client = HfClient::with_parts(
            cache,
            format!("https://{expected_authority}"),
            Some("ipv6-secret-token".to_string()),
        )
        .unwrap()
        .with_proxy(Some(proxy))
        .with_test_root_cert(&ca_der)
        .unwrap();

        let info = client
            .repo_info(
                &Repo::model("test/ipv6-https".to_string()),
                Instant::now() + Duration::from_secs(5),
            )
            .unwrap();
        stop_origin.store(true, Ordering::Release);
        stop_proxy.store(true, Ordering::Release);
        origin_server.join().unwrap();
        proxy_server.join().unwrap();

        assert_eq!(info.siblings.len(), 1);
        assert_eq!(info.siblings[0].rfilename, "onnx/model.onnx");
        assert_eq!(
            seen_connect_target.lock().unwrap().as_deref(),
            Some(expected_authority.as_str()),
            "CONNECT request-target must preserve brackets around IPv6 literal"
        );
        assert_eq!(
            seen_connect_host.lock().unwrap().as_deref(),
            Some(expected_authority.as_str()),
            "CONNECT Host header must preserve brackets around IPv6 literal"
        );
        assert!(
            !seen_proxy_plaintext_auth.load(Ordering::Acquire),
            "bearer auth must never be sent in plaintext to CONNECT proxy"
        );
        assert_eq!(
            seen_origin_host.lock().unwrap().as_deref(),
            Some(expected_authority.as_str()),
            "inner HTTPS Host header must preserve brackets around IPv6 literal"
        );
        assert_eq!(
            seen_origin_auth.lock().unwrap().as_deref(),
            Some("Bearer ipv6-secret-token")
        );
    }

    #[test]
    fn repo_info_rejects_malformed_json_shapes_including_positional_arrays() {
        for malformed in [
            "{}",
            "[]",
            "[[]]",
            r#"{"siblings": null}"#,
            r#"{"siblings": [["onnx/model.onnx"]]}"#,
            r#"{"siblings": [{}]}"#,
            r#"{"siblings": [{"rfilename": 123}]}"#,
            r#"{"siblings": [{"rfilename": "onnx/model.onnx_data"}], "siblings": []}"#,
            r#"{"siblings": [{"rfilename": "onnx/model.onnx_data", "rfilename": "onnx/model.onnx"}]}"#,
        ] {
            assert!(
                parse_repo_info_json(malformed.as_bytes()).is_err(),
                "malformed repo info {malformed} must fail"
            );
        }
        let ok = parse_repo_info_json(
            br#"{"id":"test/ok","siblings":[{"rfilename":"onnx/model.onnx","size":42},{"rfilename":"tokenizer.json"}]}"#,
        )
        .unwrap();
        assert_eq!(ok.siblings.len(), 2);
        assert_eq!(ok.siblings[0].rfilename, "onnx/model.onnx");
    }

    #[test]
    fn socks_proxy_is_rejected_without_blocking() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stall_addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);

        let server = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let mut held = Vec::new();
            while !stop_flag.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((s, _)) => held.push(s),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let proxy = Proxy::new(&format!("socks5://{stall_addr}")).unwrap();
        let client = HfClient::with_parts(cache, "https://huggingface.co".to_string(), None)
            .unwrap()
            .with_proxy(Some(proxy));
        let repo = Repo::model("test/socks-model".to_string());
        let started = Instant::now();
        let err = client
            .repo_info(&repo, Instant::now() + Duration::from_secs(5))
            .expect_err("SOCKS proxy must be rejected immediately");
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(err.to_string().contains("SOCKS proxies are not supported"));

        stop.store(true, Ordering::Release);
        server.join().unwrap();
    }

    #[test]
    fn continuous_1xx_and_redirect_body_stall_honor_hard_deadline_while_peer_stays_connected() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path().join("hub"));

        let listener_1xx = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr_1xx = listener_1xx.local_addr().unwrap();
        let stop_1xx = Arc::new(AtomicBool::new(false));
        let stop_1xx_flag = Arc::clone(&stop_1xx);
        let srv_1xx = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener_1xx.accept() {
                while !stop_1xx_flag.load(Ordering::Acquire) {
                    if stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").is_err() {
                        break;
                    }
                    let _ = stream.flush();
                    thread::sleep(Duration::from_millis(20));
                }
            }
        });

        let client_1xx =
            HfClient::with_parts(cache.clone(), format!("http://{addr_1xx}"), None).unwrap();
        let repo = Repo::model("test/1xx-stall".to_string());
        let started = Instant::now();
        let err = client_1xx
            .repo_info(&repo, Instant::now() + Duration::from_millis(350))
            .expect_err("continuous 1xx responses must fail at deadline");
        let elapsed = started.elapsed();
        assert!(
            err.chain().any(|c| c.is::<HfTimeoutError>()) || err.to_string().contains("100"),
            "unexpected error on 1xx flood: {err:#}"
        );
        assert!(elapsed < Duration::from_secs(2));
        stop_1xx.store(true, Ordering::Release);
        let _ = srv_1xx.join();

        let listener_redir = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr_redir = listener_redir.local_addr().unwrap();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let srv_redir = thread::spawn(move || {
            let mut held = Vec::new();
            for req in 0..2 {
                let Ok((mut stream, _)) = listener_redir.accept() else {
                    break;
                };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    line.clear();
                }
                if req == 0 {
                    let resp = "HTTP/1.1 302 Found\r\n\
                                Location: /final-info\r\n\
                                Content-Length: 65536\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                    held.push(stream);
                } else {
                    let body = r#"{"siblings":[]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\n\
                         Content-Type: application/json\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n\
                         {body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                }
            }
            let _ = release_rx.recv_timeout(Duration::from_secs(5));
        });

        let client_redir =
            HfClient::with_parts(cache, format!("http://{addr_redir}"), None).unwrap();
        let started = Instant::now();
        let info = client_redir
            .repo_info(&repo, Instant::now() + Duration::from_secs(2))
            .expect("manual redirect must drop stalled redirect body without blocking");
        assert!(info.siblings.is_empty());
        assert!(started.elapsed() < Duration::from_secs(1));
        let _ = release_tx.send(());
        let _ = srv_redir.join();
    }

    #[test]
    fn get_at_commit_uses_cached_snapshot_offline_without_commit_ref_and_rejects_bad_commits() {
        const COMMIT_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const COMMIT_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let dir = tempfile::tempdir().unwrap();
        let hub_root = dir.path().join("hub");
        let repo_id = "test-org/commit-pinned";
        let repo_dir = hub_root.join(format!("models--{}", repo_id.replace('/', "--")));
        let snap_a = repo_dir.join(format!("snapshots/{COMMIT_A}"));
        std::fs::create_dir_all(snap_a.join("onnx")).unwrap();
        std::fs::write(snap_a.join("onnx/model.onnx"), b"graph-a").unwrap();
        // Deliberately write refs/main -> COMMIT_B (and NO refs/<COMMIT_A>) to prove get_at_commit
        // resolves snapshots/<COMMIT_A> directly offline without re-reading refs/main.
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::write(repo_dir.join("refs/main"), COMMIT_B).unwrap();

        let client =
            HfClient::with_parts(Cache::new(hub_root), "http://127.0.0.1:1".into(), None).unwrap();
        let path = client
            .get_at_commit(
                repo_id,
                COMMIT_A,
                "onnx/model.onnx",
                Instant::now() + Duration::from_secs(2),
            )
            .expect("cached snapshot commit must resolve offline without refs/<commit>");
        assert_eq!(path, snap_a.join("onnx/model.onnx"));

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
                .get_at_commit(
                    repo_id,
                    bad,
                    "onnx/model.onnx",
                    Instant::now() + Duration::from_secs(2),
                )
                .expect_err("invalid commit hash must be rejected");
            assert!(
                err.to_string().contains("invalid snapshot commit hash"),
                "bad={bad:?}: {err:#}"
            );
        }
    }

    #[test]
    fn get_rejects_malformed_cached_refs_before_path_normalization_or_network() {
        const VALID_HEX: &str = "abcdef0123456789abcdef0123456789abcdef01";
        let dir = tempfile::tempdir().unwrap();
        let hub_root = dir.path().join("hub");
        let repo_id = "test-org/malformed-cached-ref";
        let repo_dir = hub_root.join(format!("models--{}", repo_id.replace('/', "--")));
        let snap_dir = repo_dir.join(format!("snapshots/{VALID_HEX}"));
        std::fs::create_dir_all(snap_dir.join("onnx")).unwrap();
        std::fs::write(snap_dir.join("tokenizer.json"), b"tok").unwrap();
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();

        let client =
            HfClient::with_parts(Cache::new(hub_root), "http://127.0.0.1:1".into(), None).unwrap();
        let repo = Repo::model(repo_id.to_string());

        // Malformed and abbreviated cached refs — including trailing `/` which PathBuf::push
        // would strip and 7-char short hashes the Hub rejects on partial-cache fetch —
        // must fail closed before constructing a snapshot path or contacting the network.
        for bad_ref in [
            format!("{VALID_HEX}/"),
            format!("./{VALID_HEX}"),
            format!("{VALID_HEX}\n"),
            "abcdef0".to_string(),
            "rev-a".to_string(),
            "nested/sub".to_string(),
            "123456".to_string(),
        ] {
            std::fs::write(repo_dir.join("refs/main"), &bad_ref).unwrap();
            let err = client
                .get(
                    &repo,
                    "tokenizer.json",
                    Instant::now() + Duration::from_secs(2),
                )
                .expect_err("malformed cached ref must fail closed");
            assert!(
                err.to_string().contains("invalid commit hash"),
                "bad_ref={bad_ref:?}: {err:#}"
            );
        }

        // Atomic ref publication writes exact trimmed full hex commit and leaves no temp file.
        let ref_file = repo_dir.join("refs/main");
        write_ref_atomically(&ref_file, &format!(" {VALID_HEX}\n")).unwrap();
        assert_eq!(std::fs::read_to_string(&ref_file).unwrap(), VALID_HEX);
        let leftovers: Vec<_> = std::fs::read_dir(repo_dir.join("refs"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".ref.tmp."))
            .collect();
        assert!(leftovers.is_empty(), "temp ref files leaked: {leftovers:?}");
        let ok_path = client
            .get(
                &repo,
                "tokenizer.json",
                Instant::now() + Duration::from_secs(2),
            )
            .expect("valid hex cached ref must resolve offline");
        assert_eq!(ok_path, snap_dir.join("tokenizer.json"));
    }

    #[test]
    fn get_at_commit_rejects_mismatched_server_commit_before_publishing_cache_entries() {
        const COMMIT_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const COMMIT_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let repo_id = "org/exact-commit-mismatch";
        let payload = b"unexpected-commit-bytes";
        let payload_sha = hex::encode(Sha256::digest(payload));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 4096];
            let _ = stream.read(&mut req_buf);
            let resp = format!(
                "HTTP/1.1 200 OK\r\n\
                 content-length: {}\r\n\
                 etag: \"{payload_sha}\"\r\n\
                 x-repo-commit: {COMMIT_B}\r\n\
                 connection: close\r\n\r\n",
                payload.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let dir = tempfile::tempdir().unwrap();
        let hub_root = dir.path().join("hub");
        let client =
            HfClient::with_parts(Cache::new(hub_root.clone()), format!("http://{addr}"), None)
                .unwrap();
        let err = client
            .get_at_commit(
                repo_id,
                COMMIT_A,
                "onnx/model.onnx",
                Instant::now() + Duration::from_secs(5),
            )
            .expect_err("get_at_commit must fail when server returns a different commit");
        server.join().unwrap();
        assert!(
            err.to_string().contains(COMMIT_B) && err.to_string().contains(COMMIT_A),
            "error must name both commits: {err:#}"
        );
        let repo_dir = hub_root.join(Repo::model(repo_id.to_string()).folder_name());
        assert!(
            !repo_dir.join("snapshots").join(COMMIT_B).exists(),
            "mismatched commit snapshot must not be published"
        );
        assert!(
            !repo_dir.join("refs").join(COMMIT_A).exists(),
            "mismatched ref pointer must not be published"
        );

        // Even if `refs/COMMIT_A` is pre-populated pointing at `COMMIT_B`, exact-commit
        // `HfClient::get()` must ignore `refs/COMMIT_A` and resolve `snapshots/COMMIT_A`.
        let snap_a = repo_dir.join("snapshots").join(COMMIT_A);
        let snap_b = repo_dir.join("snapshots").join(COMMIT_B);
        std::fs::create_dir_all(&snap_a).unwrap();
        std::fs::create_dir_all(&snap_b).unwrap();
        std::fs::write(snap_a.join("tokenizer.json"), b"tok-a").unwrap();
        std::fs::write(snap_b.join("tokenizer.json"), b"tok-b").unwrap();
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::write(repo_dir.join("refs").join(COMMIT_A), COMMIT_B).unwrap();
        let exact_repo = Repo::with_revision(
            repo_id.to_string(),
            hf_hub::RepoType::Model,
            COMMIT_A.to_string(),
        );
        let offline_client =
            HfClient::with_parts(Cache::new(hub_root), "http://127.0.0.1:1".into(), None).unwrap();
        let resolved = offline_client
            .get(
                &exact_repo,
                "tokenizer.json",
                Instant::now() + Duration::from_secs(2),
            )
            .expect("exact commit lookup must resolve directly under snapshots/COMMIT_A");
        assert_eq!(
            resolved,
            snap_a.join("tokenizer.json"),
            "poisoned refs/COMMIT_A -> COMMIT_B must never redirect exact commit lookup to snapshots/COMMIT_B"
        );
    }
}
