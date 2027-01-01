//! Reuse the running daemon's embedding session to avoid duplicate model memory.
//! If no matching daemon is running, the CLI embeds privately without starting one.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use codesage_graph::TextEmbedder;
use rmcp::ServiceExt;
use rmcp::model::{
    CallToolRequestParams, CancelledNotification, CancelledNotificationParam, ClientNotification,
    ClientRequest, ServerResult,
};
use rmcp::service::{PeerRequestOptions, RoleClient, RunningService};

use crate::mcp::params::EmbedTextsResult;
use crate::mcp::{
    EMBED_TEXTS_FINGERPRINT_MISMATCH, EMBED_TEXTS_OVER_CAP, MAX_MCP_EMBED_TEXT_BYTES,
    MAX_MCP_EMBED_TEXTS, MAX_MCP_EMBED_TOTAL_BYTES,
};

/// Texts per daemon call. The daemon admits one native call at a time and
/// rotates between projects per call, so short calls let concurrent index
/// runs take turns instead of queueing behind a 4,096-text request.
const DAEMON_CALL_MAX_TEXTS: usize = 256;
/// Bytes per daemon call, for the same reason.
const DAEMON_CALL_MAX_BYTES: usize = 2 * 1024 * 1024;

type PrivateEmbedderInit = Box<dyn FnOnce() -> Result<Box<dyn TextEmbedder>> + Send>;

/// Allow a cold model load during the handshake and dimension probe.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(120);
/// Bound each batch so a wedged daemon cannot indefinitely hold the index lock.
const EMBED_TIMEOUT: Duration = Duration::from_secs(120);
/// Retries of one indexing batch after the daemon timed out, was saturated,
/// cancelled it, or lost its session before private embedding.
const DAEMON_RETRIES: u32 = 2;
/// Wall time one batch may spend across the daemon attempts, so retries
/// cannot hold the index lock much past a single timeout.
const DAEMON_RETRY_BUDGET: Duration = Duration::from_secs(240);
/// Backoff before retry `n` is `n` times this.
const DAEMON_RETRY_BACKOFF: Duration = Duration::from_secs(2);
/// Give a replacement daemon time to bind the same-build socket.
const DAEMON_RECONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const DAEMON_RECONNECT_POLL: Duration = Duration::from_millis(100);
/// A retry with less time than this left would only time out again.
const MIN_RETRY_ATTEMPT: Duration = Duration::from_secs(10);
/// Consecutive batches that may exhaust their retries on a saturated daemon
/// before the rest of the run embeds privately.
const BUSY_BATCHES_BEFORE_BYPASS: u32 = 2;

/// The transient kind of a daemon error code; other codes are not retried.
fn transient_code(code: &str) -> Option<TransientKind> {
    match code {
        "E_TIMEOUT" | "E_CANCELLED" => Some(TransientKind::Timeout),
        "E_SATURATED" => Some(TransientKind::Busy),
        "E_SHUTDOWN" => Some(TransientKind::Unavailable),
        _ => None,
    }
}

/// Why a daemon attempt failed without a model or input fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransientKind {
    /// The call ran out of time, stalled, or was cancelled.
    Timeout,
    /// The daemon refused new work as saturated.
    Busy,
    /// The daemon is shutting down or its transport has closed.
    Unavailable,
}

/// A daemon attempt that failed for want of time or capacity; the same batch
/// may succeed on a retry. `reopen_session` means a retry must use a fresh
/// client session.
#[derive(Debug)]
struct TransientFailure {
    reason: &'static str,
    kind: TransientKind,
    reopen_session: bool,
}

impl std::fmt::Display for TransientFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.reason)
    }
}

impl std::error::Error for TransientFailure {}

fn transient_failure(error: &anyhow::Error) -> Option<&TransientFailure> {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<TransientFailure>())
}

fn daemon_service_error(error: rmcp::ServiceError) -> anyhow::Error {
    let (kind, reason) = match &error {
        rmcp::ServiceError::Timeout { .. } => (
            TransientKind::Timeout,
            "daemon embed_texts request timed out",
        ),
        rmcp::ServiceError::TransportSend(_) | rmcp::ServiceError::TransportClosed => (
            TransientKind::Unavailable,
            "daemon embed_texts connection was lost",
        ),
        _ => return anyhow::Error::new(error),
    };
    anyhow::Error::new(TransientFailure {
        reason,
        kind,
        reopen_session: true,
    })
    .context(error.to_string())
}

/// The `error.code` of a failed tool result's contract block, if any.
fn daemon_error_code(result: &rmcp::model::CallToolResult) -> Option<String> {
    result.content.iter().find_map(|block| {
        let text = block.as_text()?;
        let value: serde_json::Value = serde_json::from_str(&text.text).ok()?;
        value["error"]["code"].as_str().map(str::to_owned)
    })
}

/// How long daemon attempts may take; tests shorten them.
#[derive(Clone, Copy)]
struct RetryPolicy {
    attempt_timeout: Duration,
    retries: u32,
    budget: Duration,
    backoff: Duration,
    min_attempt: Duration,
    reconnect_timeout: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            attempt_timeout: EMBED_TIMEOUT,
            retries: DAEMON_RETRIES,
            budget: DAEMON_RETRY_BUDGET,
            backoff: DAEMON_RETRY_BACKOFF,
            min_attempt: MIN_RETRY_ATTEMPT,
            reconnect_timeout: DAEMON_RECONNECT_TIMEOUT,
        }
    }
}

/// Client session paired with a duplicated socket handle so stalled transports
/// can be forcibly shut down without contending on rmcp's transport write mutex.
struct DaemonSession {
    client: RunningService<RoleClient, ()>,
    socket_ctl: parking_lot::Mutex<Option<std::os::unix::net::UnixStream>>,
}

impl DaemonSession {
    fn force_close(&self) {
        if let Some(stream) = self.socket_ctl.lock().take() {
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
        self.client.cancellation_token().cancel();
    }
}

/// Validate and return any explicit CLI-side batch-size override (`--batch-size`
/// or CLI `CODESAGE_BATCH_SIZE`), leaving `[embedding].batch_size` unvalidated
/// until private embedding is selected.
pub(crate) fn explicit_cli_batch_size(
    config: &codesage_embed::config::EmbeddingConfig,
) -> Result<Option<std::num::NonZeroUsize>> {
    let env_batch = std::env::var("CODESAGE_BATCH_SIZE").ok();
    explicit_cli_batch_size_with_env(config, env_batch.as_deref())
}

/// Resolve an explicit CLI-side batch-size override (`--batch-size` or CLI
/// `CODESAGE_BATCH_SIZE`). Returns `Ok(None)` when neither was set so the
/// daemon preserves its own configured default (including a daemon-side
/// `CODESAGE_BATCH_SIZE` or `[embedding].batch_size`).
fn explicit_cli_batch_size_with_env(
    config: &codesage_embed::config::EmbeddingConfig,
    env_value: Option<&str>,
) -> Result<Option<std::num::NonZeroUsize>> {
    let max = codesage_embed::config::MAX_BATCH_SIZE;
    if let Some(n) = config.batch_size_override {
        ensure!(
            n.get() <= max,
            "batch size override value {} exceeds max supported batch size {max}",
            n.get()
        );
        return Ok(Some(n));
    }
    if let Some(value) = env_value {
        let parsed = value.trim().parse::<usize>().map_err(|e| {
            anyhow::anyhow!(
                "invalid CODESAGE_BATCH_SIZE value {value:?}: expected a positive integer ({e})"
            )
        })?;
        let n = std::num::NonZeroUsize::new(parsed).ok_or_else(|| {
            anyhow::anyhow!(
                "invalid CODESAGE_BATCH_SIZE value {value:?}: expected a positive integer"
            )
        })?;
        ensure!(
            n.get() <= max,
            "CODESAGE_BATCH_SIZE value {} exceeds max supported batch size {max}",
            n.get()
        );
        return Ok(Some(n));
    }
    Ok(None)
}

pub(crate) struct DaemonEmbedder {
    rt: tokio::runtime::Runtime,
    session: DaemonSession,
    socket: PathBuf,
    retry: RetryPolicy,
    project: String,
    model: String,
    batch_size: Option<std::num::NonZeroUsize>,
    dim: usize,
    /// Vector identity reported by the daemon's probe.
    daemon_fingerprint: String,
    /// Bind every daemon request and private fallback to the pass's attested identity.
    expected_fingerprint: Option<codesage_graph::SemanticFingerprint>,
    /// Lazily constructed fallback for oversized texts and daemon failures.
    private_init: Option<PrivateEmbedderInit>,
    private: Option<Box<dyn TextEmbedder>>,
    /// Reopen before the next retry or batch, including after private fallback.
    session_lost: bool,
    /// A full reconnect window passed unanswered, so later batches try once.
    reconnect_gave_up: bool,
    /// Consecutive batches that exhausted their retries on a saturated daemon.
    busy_batches: u32,
    /// The daemon kept timing out or stayed saturated; embed the rest privately.
    bypass_daemon: bool,
}

impl DaemonEmbedder {
    /// Borrow an existing daemon session; failed connections select private embedding.
    /// `config` also seeds the fallback for oversized texts and failed batches.
    pub(crate) fn connect(
        root: &Path,
        config: &codesage_embed::config::EmbeddingConfig,
    ) -> Option<Self> {
        let socket = crate::daemon::running_daemon_socket()?;
        let env_batch = std::env::var("CODESAGE_BATCH_SIZE").ok();
        Self::connect_on_socket(&socket, root, config, env_batch.as_deref())
    }

    pub(crate) fn connect_on_socket(
        socket: &Path,
        root: &Path,
        config: &codesage_embed::config::EmbeddingConfig,
        batch_size_env: Option<&str>,
    ) -> Option<Self> {
        let Some(project) = root.to_str() else {
            tracing::debug!(
                root = %root.display(),
                "project root is not UTF-8; embedding privately"
            );
            return None;
        };
        let explicit_batch_size = match explicit_cli_batch_size_with_env(config, batch_size_env) {
            Ok(bs) => bs,
            Err(e) => {
                tracing::warn!(
                    error = %format!("{e:#}"),
                    "invalid embedding batch size; deferring to private embedder validation"
                );
                return None;
            }
        };
        let model = config.model.as_str();
        match Self::connect_to_with_batch_size(socket, project, model, explicit_batch_size) {
            Ok(embedder) => {
                tracing::info!(
                    socket = %socket.display(),
                    model,
                    dim = embedder.dim,
                    batch_size_override = explicit_batch_size.map(std::num::NonZeroUsize::get),
                    "embedding through the running daemon"
                );
                let private_config = config.clone();
                let private_root = root.to_path_buf();
                Some(embedder.with_private_fallback(Box::new(move || {
                    codesage_embed::model::ModelAuthorization::for_project(&private_root).scope(
                        || {
                            let embedder = codesage_embed::model::Embedder::new(&private_config)
                                .context(
                                    "loading a private embedder for texts the daemon refused",
                                )?;
                            Ok(Box::new(embedder) as Box<dyn TextEmbedder>)
                        },
                    )
                })))
            }
            Err(e) => {
                tracing::warn!(
                    socket = %socket.display(),
                    error = %format!("{e:#}"),
                    "daemon cannot embed for this run; embedding privately"
                );
                None
            }
        }
    }

    /// Connect to `socket`, complete the MCP handshake, and probe the daemon
    /// for `model`'s dimension with an empty text list.
    #[cfg(test)]
    pub(crate) fn connect_to(socket: &Path, project: &str, model: &str) -> Result<Self> {
        Self::connect_to_with_batch_size(socket, project, model, None)
    }

    fn connect_to_with_batch_size(
        socket: &Path,
        project: &str,
        model: &str,
        batch_size: Option<std::num::NonZeroUsize>,
    ) -> Result<Self> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("building the daemon client runtime")?;
        let session = open_session(&rt, socket, CONNECT_TIMEOUT)?;
        let mut this = Self {
            rt,
            session,
            socket: socket.to_path_buf(),
            retry: RetryPolicy::default(),
            project: project.to_string(),
            model: model.to_string(),
            batch_size,
            dim: 0,
            daemon_fingerprint: String::new(),
            expected_fingerprint: None,
            private_init: None,
            private: None,
            session_lost: false,
            reconnect_gave_up: false,
            busy_batches: 0,
            bypass_daemon: false,
        };
        let probe = this.call(&[], CONNECT_TIMEOUT)?;
        ensure!(
            probe.model == model,
            "daemon answered for model {:?}, caller asked for {model:?}",
            probe.model
        );
        ensure!(probe.dim > 0, "daemon reported a zero embedding dimension");
        ensure!(
            !probe.fingerprint.is_empty(),
            "daemon reported no semantic fingerprint"
        );
        this.dim = probe.dim;
        this.daemon_fingerprint = probe.fingerprint;
        Ok(this)
    }

    /// The semantic fingerprint the daemon reported for its session.
    #[cfg(test)]
    fn daemon_fingerprint(&self) -> &str {
        &self.daemon_fingerprint
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    /// Make each batch a single daemon attempt, for interactive callers that
    /// should fall back at once rather than wait out retries.
    pub(crate) fn single_attempt(mut self) -> Self {
        self.retry.retries = 0;
        self
    }

    /// Configure lazy fallback; without it, refused or failed batches are errors.
    pub(crate) fn with_private_fallback(mut self, init: PrivateEmbedderInit) -> Self {
        self.private_init = Some(init);
        self
    }

    #[cfg(test)]
    fn private_loaded(&self) -> bool {
        self.private.is_some()
    }

    fn private_embed(&mut self, texts: &[&str], why: &str) -> Result<Vec<Vec<f32>>> {
        if self.private.is_none() {
            let init = self.private_init.take().with_context(|| {
                format!("{why}, and no private embedder is configured to fall back to")
            })?;
            // Fallback must preserve the pass's attested identity.
            let expected = self
                .expected_fingerprint
                .as_ref()
                .context("no fingerprint bound before embedding privately")?;
            tracing::warn!(texts = texts.len(), "{why}; embedding these privately");
            let mut private = init()?;
            private.bind_fingerprint(expected).with_context(|| {
                format!(
                    "{why}; the private embedder does not produce the fingerprint this pass attests"
                )
            })?;
            self.private = Some(private);
        }
        let out = self
            .private
            .as_deref_mut()
            .expect("set above")
            .embed_batch(texts)?;
        ensure!(
            out.len() == texts.len(),
            "private embedder returned {} vectors for {} texts",
            out.len(),
            texts.len()
        );
        for (i, embedding) in out.iter().enumerate() {
            ensure!(
                embedding.len() == self.dim,
                "private embedding {i} has {} values, the daemon produces {}",
                embedding.len(),
                self.dim
            );
        }
        Ok(out)
    }

    /// Send one batch, retrying it through the daemon while failures are
    /// transient and the batch's retry budget allows. A lost session is
    /// reopened within the same budget. The final error is returned so the
    /// caller's fallback policy still applies.
    fn call_with_retries(&mut self, texts: &[&str]) -> Result<EmbedTextsResult> {
        let policy = self.retry;
        let started = Instant::now();
        let left = || policy.budget.saturating_sub(started.elapsed());
        let mut retry = 0u32;
        let mut last_error: Option<anyhow::Error> = None;
        loop {
            if self.session_lost {
                let window = policy
                    .reconnect_timeout
                    .min(left().saturating_sub(policy.min_attempt));
                // Without another wait for the socket, a replacement that has
                // appeared since is still picked up.
                let reopened = if self.reconnect_gave_up {
                    open_session(&self.rt, &self.socket, CONNECT_TIMEOUT.min(window))
                } else {
                    reopen_session(&self.rt, &self.socket, window)
                };
                self.reconnect_gave_up = reopened.is_err()
                    && (self.reconnect_gave_up || window == policy.reconnect_timeout);
                match reopened {
                    Ok(session) => {
                        let old = std::mem::replace(&mut self.session, session);
                        old.force_close();
                        drop(old);
                        self.rt.block_on(async {
                            for _ in 0..8 {
                                tokio::task::yield_now().await;
                            }
                        });
                        self.session_lost = false;
                    }
                    Err(reconnect) => {
                        self.session.force_close();
                        let error = anyhow::Error::new(TransientFailure {
                            reason: "daemon session could not be reopened",
                            kind: last_error
                                .as_ref()
                                .and_then(transient_failure)
                                .map_or(TransientKind::Unavailable, |t| t.kind),
                            reopen_session: true,
                        })
                        .context(format!("reconnecting to the daemon failed: {reconnect:#}"));
                        return Err(match last_error {
                            Some(last) => error.context(format!("{last:#}")),
                            None => error,
                        });
                    }
                }
                if let Some(last) = last_error.take()
                    && left() < policy.min_attempt
                {
                    return Err(last);
                }
            }
            let error = match self.call(texts, policy.attempt_timeout.min(left())) {
                Ok(result) => return Ok(result),
                Err(error) => error,
            };
            let Some(transient) = transient_failure(&error) else {
                return Err(error);
            };
            self.session_lost |= transient.reopen_session;
            retry += 1;
            let backoff = policy.backoff * retry;
            if retry > policy.retries || left().saturating_sub(backoff) < policy.min_attempt {
                return Err(error);
            }
            tracing::warn!(
                retry,
                retries = policy.retries,
                texts = texts.len(),
                backoff_ms = backoff.as_millis(),
                reconnect = self.session_lost,
                error = %format!("{error:#}"),
                "daemon embed_texts batch failed transiently; retrying through the daemon"
            );
            std::thread::sleep(backoff);
            last_error = Some(error);
        }
    }

    fn call(&self, texts: &[&str], timeout: Duration) -> Result<EmbedTextsResult> {
        let mut arguments = serde_json::Map::new();
        arguments.insert("project".into(), self.project.clone().into());
        arguments.insert("model".into(), self.model.clone().into());
        if let Some(expected) = &self.expected_fingerprint {
            arguments.insert("fingerprint".into(), expected.as_str().into());
        }
        if let Some(batch_size) = self.batch_size {
            arguments.insert("batch_size".into(), batch_size.get().into());
        }
        arguments.insert(
            "texts".into(),
            serde_json::Value::Array(texts.iter().map(|t| (*t).into()).collect()),
        );
        let params = CallToolRequestParams::new("embed_texts").with_arguments(arguments);
        let result = self.rt.block_on(async {
            // rmcp's own request timeout only queues `notifications/cancelled`, so
            // it cannot tell a slow daemon from a stalled transport. Time the
            // request here and wait for the cancellation write instead: a
            // transport that cannot flush it within the grace is stalled, and the
            // outer timeout shuts it down.
            let delivery_grace = Duration::from_millis(250).min(timeout / 2);
            let request_timeout = timeout.saturating_sub(delivery_grace);
            let operation = async {
                let request = self
                    .session
                    .client
                    .send_cancellable_request(
                        ClientRequest::CallToolRequest(rmcp::model::Request::new(params)),
                        PeerRequestOptions::no_options(),
                    )
                    .await
                    .map_err(daemon_service_error)
                    .context("sending daemon embed_texts")?;
                let id = request.id.clone();
                let response = match tokio::time::timeout(request_timeout, request.await_response())
                    .await
                {
                    Ok(response) => response,
                    Err(_) => {
                        let cancelled =
                            CancelledNotification::new(CancelledNotificationParam::new(
                                Some(id),
                                Some("request timeout".to_owned()),
                            ));
                        let _ = self
                            .session
                            .client
                            .send_notification(ClientNotification::CancelledNotification(cancelled))
                            .await;
                        Err(rmcp::ServiceError::Timeout {
                            timeout: request_timeout,
                        })
                    }
                };
                response
                    .map_err(daemon_service_error)
                    .context("daemon embed_texts failed")
            };
            match tokio::time::timeout(timeout, operation).await {
                Ok(result) => result,
                Err(_) => {
                    // Forcibly shut down the underlying socket so a send task blocked
                    // on a full buffer wakes with EPIPE and closes its fd immediately
                    // rather than lingering on this reused current-thread runtime.
                    self.session.force_close();
                    for _ in 0..8 {
                        tokio::task::yield_now().await;
                    }
                    Err(anyhow::Error::new(TransientFailure {
                        reason: "daemon embed_texts transport did not complete cancellation",
                        kind: TransientKind::Timeout,
                        reopen_session: true,
                    })
                    .context(format!("daemon embed_texts timeout after {timeout:?}")))
                }
            }
        })?;
        let ServerResult::CallToolResult(result) = result else {
            bail!("daemon embed_texts returned an unexpected response");
        };
        if result.is_error == Some(true) {
            let text = result
                .content
                .iter()
                .filter_map(|block| block.as_text().map(|t| t.text.as_str()))
                .collect::<Vec<_>>()
                .join("\n");
            if let Some(code) = daemon_error_code(&result)
                && let Some(kind) = transient_code(&code)
            {
                return Err(anyhow::Error::new(TransientFailure {
                    reason: "daemon could not schedule or finish embed_texts",
                    kind,
                    reopen_session: kind == TransientKind::Unavailable,
                })
                .context(format!("daemon refused embed_texts ({code}): {text}")));
            }
            bail!("daemon refused embed_texts: {text}");
        }
        let value = result
            .structured_content
            .context("daemon embed_texts returned no structured content")?;
        let parsed: EmbedTextsResult =
            serde_json::from_value(value).context("parsing daemon embed_texts result")?;
        ensure!(
            parsed.embeddings.len() == texts.len(),
            "daemon returned {} embeddings for {} texts",
            parsed.embeddings.len(),
            texts.len()
        );
        Ok(parsed)
    }
}

fn reopen_session(
    rt: &tokio::runtime::Runtime,
    socket: &Path,
    timeout: Duration,
) -> Result<DaemonSession> {
    let started = Instant::now();
    loop {
        let remaining = timeout.saturating_sub(started.elapsed());
        match open_session(rt, socket, CONNECT_TIMEOUT.min(remaining)) {
            Ok(session) => return Ok(session),
            Err(error) => {
                let remaining = timeout.saturating_sub(started.elapsed());
                if remaining.is_zero() {
                    return Err(error);
                }
                std::thread::sleep(DAEMON_RECONNECT_POLL.min(remaining));
            }
        }
    }
}

/// Connect and complete the MCP handshake within `timeout`; the service
/// lives on `rt`.
fn open_session(
    rt: &tokio::runtime::Runtime,
    socket: &Path,
    timeout: Duration,
) -> Result<DaemonSession> {
    rt.block_on(async {
        tokio::time::timeout(timeout, async {
            let stream = tokio::net::UnixStream::connect(socket)
                .await
                .with_context(|| format!("connecting to {}", socket.display()))?;
            let std_stream = stream
                .into_std()
                .context("detaching daemon UnixStream for shutdown control")?;
            let socket_ctl = std_stream
                .try_clone()
                .context("duplicating daemon UnixStream for forced teardown")?;
            let stream = tokio::net::UnixStream::from_std(std_stream)
                .context("reattaching daemon UnixStream to Tokio runtime")?;
            let client = ().serve(stream).await.map_err(|e| {
                let _ = socket_ctl.shutdown(std::net::Shutdown::Both);
                anyhow::anyhow!("MCP handshake with the daemon failed: {e}")
            })?;
            Ok(DaemonSession {
                client,
                socket_ctl: parking_lot::Mutex::new(Some(socket_ctl)),
            })
        })
        .await
        .map_err(|_| anyhow::anyhow!("daemon handshake timed out after {timeout:?}"))?
    })
}

fn is_over_cap_refusal(err: &anyhow::Error) -> bool {
    format!("{err:#}").contains(EMBED_TEXTS_OVER_CAP)
}

/// Fingerprint mismatches cannot fall back to a different vector identity.
fn is_fingerprint_refusal(err: &anyhow::Error) -> bool {
    format!("{err:#}").contains(EMBED_TEXTS_FINGERPRINT_MISMATCH)
}

/// Split `lens` (byte length per text) into daemon batches that each stay
/// within `max_count` texts and `max_total` bytes, and the indices of texts
/// over `max_text` bytes, which never go to the daemon at all. Eligible texts
/// are grouped by descending byte length before slicing so each daemon RPC
/// receives tightly length-clustered chunks instead of mixed lengths.
fn plan_embed_batches(
    lens: &[usize],
    max_text: usize,
    max_total: usize,
    max_count: usize,
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut eligible = Vec::with_capacity(lens.len());
    let mut oversize = Vec::new();
    for (i, &len) in lens.iter().enumerate() {
        if len > max_text {
            oversize.push(i);
        } else {
            eligible.push(i);
        }
    }
    eligible.sort_by(|&a, &b| lens[b].cmp(&lens[a]).then_with(|| a.cmp(&b)));

    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut current_bytes = 0usize;
    for i in eligible {
        let len = lens[i];
        if !current.is_empty() && (current.len() >= max_count || current_bytes + len > max_total) {
            batches.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current.push(i);
        current_bytes += len;
    }
    if !current.is_empty() {
        batches.push(current);
    }
    (batches, oversize)
}

impl TextEmbedder for DaemonEmbedder {
    /// Model name and dimension alone cannot establish vector compatibility.
    /// Refuse mismatched fingerprints without constructing a fallback.
    fn bind_fingerprint(&mut self, expected: &codesage_graph::SemanticFingerprint) -> Result<()> {
        ensure!(
            self.daemon_fingerprint == expected.as_str(),
            "{EMBED_TEXTS_FINGERPRINT_MISMATCH} daemon session produces {:?}, this pass attests \
             {:?}; the daemon's config or model files moved — re-run `codesage index` once they \
             agree",
            self.daemon_fingerprint,
            expected.as_str()
        );
        if let Some(private) = self.private.as_deref_mut() {
            private.bind_fingerprint(expected)?;
        }
        self.expected_fingerprint = Some(expected.clone());
        Ok(())
    }

    fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        ensure!(
            self.expected_fingerprint.is_some(),
            "{EMBED_TEXTS_FINGERPRINT_MISMATCH} no fingerprint bound before embedding through the \
             daemon"
        );
        let lens: Vec<usize> = texts.iter().map(|t| t.len()).collect();
        let (batches, oversize) = plan_embed_batches(
            &lens,
            MAX_MCP_EMBED_TEXT_BYTES,
            DAEMON_CALL_MAX_BYTES.min(MAX_MCP_EMBED_TOTAL_BYTES),
            DAEMON_CALL_MAX_TEXTS.min(MAX_MCP_EMBED_TEXTS),
        );
        let mut out: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        for batch in batches {
            let chunk: Vec<&str> = batch.iter().map(|&i| texts[i]).collect();
            if self.bypass_daemon {
                let embeddings = self.private_embed(
                    &chunk,
                    "the daemon kept timing out or stayed saturated earlier this pass",
                )?;
                for (i, embedding) in batch.into_iter().zip(embeddings) {
                    out[i] = Some(embedding);
                }
                continue;
            }
            let result = self.call_with_retries(&chunk);
            let busy = result
                .as_ref()
                .err()
                .and_then(transient_failure)
                .is_some_and(|t| t.kind == TransientKind::Busy);
            if !busy {
                self.busy_batches = 0;
            }
            let embeddings = match result {
                Ok(result) => {
                    ensure!(
                        result.dim == self.dim,
                        "daemon dimension changed mid-run: {} then {}",
                        self.dim,
                        result.dim
                    );
                    for (i, embedding) in result.embeddings.iter().enumerate() {
                        ensure!(
                            embedding.len() == self.dim,
                            "daemon embedding {i} has {} values, expected {}",
                            embedding.len(),
                            self.dim
                        );
                    }
                    result.embeddings
                }
                Err(e) if is_fingerprint_refusal(&e) => {
                    return Err(e.context("daemon semantic fingerprint moved during the pass"));
                }
                // A different daemon build may enforce tighter caps than the client.
                Err(e) if is_over_cap_refusal(&e) => self.private_embed(
                    &chunk,
                    &format!("daemon refused a batch as over cap ({e:#})"),
                )?,
                // Fall back for this batch only, preserving its fingerprint; retry the
                // daemon next batch unless it kept timing out.
                Err(e) => {
                    let why = match transient_failure(&e).map(|t| t.kind) {
                        Some(TransientKind::Timeout) => Some("kept timing out"),
                        Some(TransientKind::Busy) => {
                            self.busy_batches += 1;
                            (self.busy_batches >= BUSY_BATCHES_BEFORE_BYPASS)
                                .then_some("stayed saturated")
                        }
                        Some(TransientKind::Unavailable) | None => None,
                    };
                    if let Some(why) = why {
                        self.bypass_daemon = true;
                        tracing::warn!(
                            texts = chunk.len(),
                            error = %format!("{e:#}"),
                            "daemon embed_texts {why}; embedding the rest of this pass privately"
                        );
                    }
                    self.private_embed(
                        &chunk,
                        &format!(
                            "daemon embed_texts failed for a batch of {} text(s) ({e:#})",
                            chunk.len()
                        ),
                    )?
                }
            };
            for (i, embedding) in batch.into_iter().zip(embeddings) {
                out[i] = Some(embedding);
            }
        }
        if !oversize.is_empty() {
            let chunk: Vec<&str> = oversize.iter().map(|&i| texts[i]).collect();
            let embeddings = self.private_embed(
                &chunk,
                &format!(
                    "{} text(s) exceed the daemon's per-text cap of {MAX_MCP_EMBED_TEXT_BYTES} bytes",
                    chunk.len()
                ),
            )?;
            for (i, embedding) in oversize.into_iter().zip(embeddings) {
                out[i] = Some(embedding);
            }
        }
        Ok(out
            .into_iter()
            .map(|v| v.expect("every text was routed to the daemon or the fallback"))
            .collect())
    }
}

impl Drop for DaemonEmbedder {
    fn drop(&mut self) {
        // Shut down and cancel while still alive; normal `_exit` bypasses this destructor.
        self.session.force_close();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::PathBuf;

    use rmcp::model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ServerCapabilities,
        ServerConfig,
    };
    use rmcp::service::RequestContext;
    use rmcp::{ErrorData, RoleServer, ServerHandler, ServiceExt};
    use serde_json::json;

    use super::*;

    /// Socket fixture: returns text length as the first vector component.
    #[derive(Clone)]
    pub(crate) struct FakeDaemon {
        pub(crate) dim: usize,
        pub(crate) model: String,
        /// One generic failure before normal service resumes.
        pub(crate) fail_next: std::sync::Arc<std::sync::atomic::AtomicBool>,
        /// Simulate a daemon build with tighter caps than the client.
        pub(crate) text_cap: Option<usize>,
        /// Probe identity, required on every non-empty request.
        pub(crate) fingerprint: String,
        /// Simulate a config change between the probe and first batch.
        pub(crate) fingerprint_after_probe: Option<String>,
        /// Texts embedded so far, across every accepted non-empty request.
        pub(crate) embedded: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        pub(crate) cancelled: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        /// Non-empty requests to hold until the client cancels them.
        pub(crate) stall: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// Error codes to refuse the next non-empty requests with, in order.
        pub(crate) refusals: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
        /// Non-empty requests received.
        pub(crate) requests: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// Text count and total bytes of each non-empty request.
        pub(crate) sizes: std::sync::Arc<std::sync::Mutex<Vec<(usize, usize)>>>,
        /// `batch_size` argument sent with each non-empty request.
        pub(crate) batch_sizes: std::sync::Arc<std::sync::Mutex<Vec<Option<usize>>>>,
        /// `batch_size` argument sent with each empty probe request.
        pub(crate) probe_batch_sizes: std::sync::Arc<std::sync::Mutex<Vec<Option<usize>>>>,
        /// Refuse probes that omit `batch_size` (simulating an invalid daemon default).
        pub(crate) require_probe_batch_size: bool,
        /// Client sessions accepted.
        pub(crate) sessions: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl FakeDaemon {
        pub(crate) fn new(dim: usize, model: &str) -> Self {
            Self {
                dim,
                model: model.to_string(),
                text_cap: None,
                fingerprint: fp_a().as_str().to_string(),
                fingerprint_after_probe: None,
                fail_next: Default::default(),
                embedded: Default::default(),
                cancelled: None,
                stall: Default::default(),
                refusals: Default::default(),
                requests: Default::default(),
                sizes: Default::default(),
                batch_sizes: Default::default(),
                probe_batch_sizes: Default::default(),
                require_probe_batch_size: false,
                sessions: Default::default(),
            }
        }
    }

    /// The fingerprint every client in these tests attests under.
    pub(crate) fn fp_a() -> codesage_graph::SemanticFingerprint {
        codesage_graph::SemanticFingerprint::with_artifact_digest(
            &codesage_embed::config::EmbeddingConfig::default(),
            4,
            "digest-a",
        )
    }

    /// The same model name and dimension, pooling the other way.
    pub(crate) fn fp_b() -> codesage_graph::SemanticFingerprint {
        let config = codesage_embed::config::EmbeddingConfig {
            pooling: Some(codesage_embed::config::PoolingStrategy::Cls),
            ..codesage_embed::config::EmbeddingConfig::default()
        };
        codesage_graph::SemanticFingerprint::with_artifact_digest(&config, 4, "digest-a")
    }

    // Keep the fixture compatible with Rust versions before fetch_update's
    // replacement, try_update, without suppressing deprecation diagnostics.
    fn take_stall(counter: &std::sync::atomic::AtomicUsize) -> bool {
        use std::sync::atomic::Ordering::SeqCst;

        let mut remaining = counter.load(SeqCst);
        while let Some(next) = remaining.checked_sub(1) {
            match counter.compare_exchange(remaining, next, SeqCst, SeqCst) {
                Ok(_) => return true,
                Err(current) => remaining = current,
            }
        }
        false
    }

    #[test]
    fn stall_counter_does_not_wrap_or_consume_an_empty_counter() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

        let counter = AtomicUsize::new(0);
        assert!(!take_stall(&counter));
        assert_eq!(counter.load(SeqCst), 0);
        counter.store(1, SeqCst);
        assert!(take_stall(&counter));
        assert!(!take_stall(&counter));
        assert_eq!(counter.load(SeqCst), 0);
        counter.store(usize::MAX, SeqCst);
        assert!(take_stall(&counter));
        assert_eq!(counter.load(SeqCst), usize::MAX - 1);
    }

    #[test]
    fn stall_counter_consumes_each_slot_once_across_threads() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

        let counter = AtomicUsize::new(1000);
        let consumed = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    start.wait();
                    while take_stall(&counter) {
                        consumed.fetch_add(1, SeqCst);
                    }
                });
            }
        });
        assert_eq!(consumed.load(SeqCst), 1000);
        assert_eq!(counter.load(SeqCst), 0);
    }

    impl ServerHandler for FakeDaemon {
        fn get_info(&self) -> ServerConfig {
            ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
        }

        async fn call_tool(
            &self,
            request: CallToolRequestParams,
            context: RequestContext<RoleServer>,
        ) -> Result<CallToolResponse, ErrorData> {
            assert_eq!(request.name, "embed_texts");
            let args = request.arguments.unwrap_or_default();
            let model = args["model"].as_str().unwrap_or_default().to_string();
            if model != self.model {
                return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                    "daemon serves model {:?}, caller asked for {model:?}",
                    self.model
                ))])
                .into());
            }
            let texts: Vec<String> = serde_json::from_value(args["texts"].clone()).unwrap();
            if !texts.is_empty()
                && let Some(cancelled) = &self.cancelled
            {
                context.ct.cancelled().await;
                cancelled.store(true, std::sync::atomic::Ordering::SeqCst);
                return Ok(CallToolResult::error(vec![ContentBlock::text("cancelled")]).into());
            }
            let batch_size = args
                .get("batch_size")
                .map(|v| usize::try_from(v.as_u64().expect("batch_size u64")).unwrap());
            if texts.is_empty() {
                self.probe_batch_sizes.lock().unwrap().push(batch_size);
                if self.require_probe_batch_size && batch_size.is_none() {
                    return Ok(CallToolResult::error(vec![ContentBlock::text(
                        "invalid daemon default batch_size without request override",
                    )])
                    .into());
                }
            } else {
                self.requests
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                self.sizes
                    .lock()
                    .unwrap()
                    .push((texts.len(), texts.iter().map(String::len).sum()));
                self.batch_sizes.lock().unwrap().push(batch_size);
            }
            if !texts.is_empty() && take_stall(&self.stall) {
                context.ct.cancelled().await;
                return Ok(CallToolResult::error(vec![ContentBlock::text("cancelled")]).into());
            }
            let refusal = if texts.is_empty() {
                None
            } else {
                let mut refusals = self.refusals.lock().unwrap();
                (!refusals.is_empty()).then(|| refusals.remove(0))
            };
            if let Some(code) = refusal {
                return Ok(CallToolResult::error(vec![
                    ContentBlock::text(format!("refused with {code}")),
                    ContentBlock::text(
                        json!({"tool": "embed_texts",
                            "error": {"code": code, "message": "refused"}})
                        .to_string(),
                    ),
                ])
                .into());
            }
            if !texts.is_empty()
                && self
                    .fail_next
                    .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                // Omit cap/fingerprint markers to exercise generic fallback.
                return Ok(CallToolResult::error(vec![ContentBlock::text(
                    "boom: simulated transient daemon failure".to_string(),
                )])
                .into());
            }
            let produces = if texts.is_empty() {
                self.fingerprint.as_str()
            } else {
                self.fingerprint_after_probe
                    .as_deref()
                    .unwrap_or(self.fingerprint.as_str())
            };
            let expected = args.get("fingerprint").and_then(|v| v.as_str());
            if (!texts.is_empty() && expected.is_none()) || expected.is_some_and(|e| e != produces)
            {
                return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                    "{EMBED_TEXTS_FINGERPRINT_MISMATCH} daemon session produces {produces:?}, \
                     caller attests {expected:?}"
                ))])
                .into());
            }
            if let Some(cap) = self.text_cap
                && let Some(big) = texts.iter().find(|t| t.len() > cap)
            {
                return Ok(CallToolResult::error(vec![ContentBlock::text(format!(
                    "{EMBED_TEXTS_OVER_CAP} text is {} bytes, over the per-text cap of {cap}",
                    big.len()
                ))])
                .into());
            }
            for text in &texts {
                assert!(
                    text.len() <= MAX_MCP_EMBED_TEXT_BYTES,
                    "client must never send a text over its own per-text cap"
                );
            }
            self.embedded
                .fetch_add(texts.len(), std::sync::atomic::Ordering::SeqCst);
            let embeddings: Vec<Vec<f32>> = texts
                .iter()
                .map(|t| {
                    let mut v = vec![0.0f32; self.dim];
                    v[0] = t.len() as f32;
                    v
                })
                .collect();
            Ok(CallToolResult::structured(json!({
                "model": self.model,
                "dim": self.dim,
                "fingerprint": produces,
                "embeddings": embeddings,
            }))
            .into())
        }
    }

    pub(crate) fn spawn_fake(
        daemon: FakeDaemon,
    ) -> (tempfile::TempDir, PathBuf, std::thread::JoinHandle<()>) {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("mcp-test.sock");
        let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let handle = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async move {
                listener.set_nonblocking(true).unwrap();
                let listener = tokio::net::UnixListener::from_std(listener).unwrap();
                // Serve every session a client opens; stop once none is left.
                let mut sessions = tokio::task::JoinSet::new();
                loop {
                    tokio::select! {
                        accepted = listener.accept() => {
                            let (stream, _) = accepted.unwrap();
                            daemon
                                .sessions
                                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            let daemon = daemon.clone();
                            sessions.spawn(async move {
                                let service = daemon.serve(stream).await.unwrap();
                                let _ = service.waiting().await;
                            });
                        }
                        Some(done) = sessions.join_next() => {
                            done.unwrap();
                            if sessions.is_empty() {
                                break;
                            }
                        }
                    }
                }
            });
        });
        (dir, socket, handle)
    }

    fn spawn_restarting_fake(
        shutdown: bool,
        successor: Option<FakeDaemon>,
        restart_delay: Duration,
    ) -> (tempfile::TempDir, PathBuf, std::thread::JoinHandle<()>) {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("restart.sock");
        let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let server_socket = socket.clone();
        let handle = std::thread::spawn(move || {
            use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async {
                tokio::time::timeout(Duration::from_secs(120), async {
                    listener.set_nonblocking(true).unwrap();
                    let listener = tokio::net::UnixListener::from_std(listener).unwrap();
                    let (stream, _) = listener.accept().await.unwrap();
                    let mut stream = BufReader::new(stream);
                    let mut batch = None;
                    while batch.is_none() {
                        let mut line = String::new();
                        assert!(stream.read_line(&mut line).await.unwrap() > 0);
                        let request: serde_json::Value = serde_json::from_str(&line).unwrap();
                        let result = match request["method"].as_str() {
                            Some("initialize") => json!({
                                "protocolVersion": request["params"]["protocolVersion"],
                                "capabilities": {"tools": {}},
                                "serverInfo": {"name": "restarting", "version": "1"}
                            }),
                            Some("tools/call")
                                if request["params"]["arguments"]["texts"]
                                    .as_array()
                                    .is_some_and(Vec::is_empty) =>
                            {
                                json!({
                                    "content": [],
                                    "structuredContent": {"model": "m", "dim": 4,
                                        "fingerprint": fp_a().as_str(), "embeddings": []}
                                })
                            }
                            Some("tools/call") => {
                                batch = Some(request);
                                continue;
                            }
                            _ => continue,
                        };
                        let response = json!({
                            "jsonrpc": "2.0", "id": request["id"], "result": result
                        });
                        stream
                            .get_mut()
                            .write_all(format!("{response}\n").as_bytes())
                            .await
                            .unwrap();
                    }
                    drop(listener);
                    std::fs::remove_file(&server_socket).unwrap();
                    if shutdown {
                        let response = json!({
                            "jsonrpc": "2.0", "id": batch.unwrap()["id"],
                            "result": {"isError": true, "content": [{
                                "type": "text", "text": json!({
                                    "error": {"code": "E_SHUTDOWN", "message": "stopping"}
                                }).to_string()
                            }]}
                        });
                        stream
                            .get_mut()
                            .write_all(format!("{response}\n").as_bytes())
                            .await
                            .unwrap();
                    }
                    drop(stream);
                    if let Some(daemon) = successor {
                        tokio::time::sleep(restart_delay).await;
                        let listener = tokio::net::UnixListener::bind(&server_socket).unwrap();
                        let (stream, _) = listener.accept().await.unwrap();
                        let service = daemon.serve(stream).await.unwrap();
                        let _ = service.waiting().await;
                    }
                })
                .await
                .expect("restart fixture must complete");
            });
        });
        (dir, socket, handle)
    }

    #[test]
    fn embedding_timeout_notifies_daemon_while_connection_stays_open() {
        let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let daemon = FakeDaemon {
            cancelled: Some(cancelled.clone()),
            ..FakeDaemon::new(4, "m")
        };
        let (_dir, socket, handle) = spawn_fake(daemon);
        let client = DaemonEmbedder::connect_to(&socket, "/p", "m").unwrap();
        let error = client
            .call(&["wait for cancellation"], Duration::from_millis(250))
            .unwrap_err();
        assert!(format!("{error:#}").contains("timeout"), "{error:#}");
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !cancelled.load(std::sync::atomic::Ordering::SeqCst)
            && std::time::Instant::now() < deadline
        {
            client
                .rt
                .block_on(async { tokio::time::sleep(Duration::from_millis(10)).await });
        }
        assert!(cancelled.load(std::sync::atomic::Ordering::SeqCst));
        assert!(client.call(&[], Duration::from_secs(1)).is_ok());
        drop(client);
        handle.join().unwrap();
    }

    #[test]
    fn daemon_embedder_forwards_batch_size_override_in_embed_texts() {
        let daemon = FakeDaemon::new(4, "m");
        let batch_sizes = daemon.batch_sizes.clone();
        let probe_batch_sizes = daemon.probe_batch_sizes.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        let root = tempfile::tempdir().unwrap();
        {
            // Production constructor with no explicit CLI override must omit `batch_size`
            // so a daemon started with its own `CODESAGE_BATCH_SIZE` keeps its default.
            let default_cfg = codesage_embed::config::EmbeddingConfig {
                model: "m".into(),
                ..Default::default()
            };
            let mut unflagged =
                DaemonEmbedder::connect_on_socket(&socket, root.path(), &default_cfg, None)
                    .expect("unflagged connect_on_socket must succeed");
            unflagged.bind_fingerprint(&fp_a()).unwrap();
            unflagged.embed_batch(&["a"]).unwrap();

            // `[embedding].batch_size` in config.toml is already visible to the daemon;
            // omitting the wire override preserves daemon-side env precedence.
            let config_file_cfg = codesage_embed::config::EmbeddingConfig {
                model: "m".into(),
                batch_size: std::num::NonZeroUsize::new(8),
                ..Default::default()
            };
            let mut from_config =
                DaemonEmbedder::connect_on_socket(&socket, root.path(), &config_file_cfg, None)
                    .expect("config-file connect_on_socket must succeed");
            from_config.bind_fingerprint(&fp_a()).unwrap();
            from_config.embed_batch(&["ab"]).unwrap();

            // Explicit `--batch-size 2` forwards `"batch_size": 2`.
            let mut flag_cfg = config_file_cfg.clone();
            flag_cfg.set_batch_size_override(std::num::NonZeroUsize::new(2).unwrap());
            let mut from_flag =
                DaemonEmbedder::connect_on_socket(&socket, root.path(), &flag_cfg, Some("5"))
                    .expect("flagged connect_on_socket must succeed");
            from_flag.bind_fingerprint(&fp_a()).unwrap();
            from_flag.embed_batch(&["abc", "abcd"]).unwrap();

            // Explicit CLI `CODESAGE_BATCH_SIZE=3` forwards `"batch_size": 3`.
            let mut from_env =
                DaemonEmbedder::connect_on_socket(&socket, root.path(), &default_cfg, Some("3"))
                    .expect("env-override connect_on_socket must succeed");
            from_env.bind_fingerprint(&fp_a()).unwrap();
            from_env.embed_batch(&["xyz"]).unwrap();

            // Unflagged borrowing with an out-of-range `[embedding].batch_size` in
            // config.toml must still probe the daemon (sending `batch_size: None`) so a
            // daemon launched with a valid `CODESAGE_BATCH_SIZE` override can serve it.
            let daemon_overridden_toml_cfg = codesage_embed::config::EmbeddingConfig {
                model: "m".into(),
                batch_size: std::num::NonZeroUsize::new(257),
                ..Default::default()
            };
            let mut from_overridden_toml = DaemonEmbedder::connect_on_socket(
                &socket,
                root.path(),
                &daemon_overridden_toml_cfg,
                None,
            )
            .expect(
                "unflagged borrowing must let the daemon validate its own effective batch size",
            );
            from_overridden_toml.bind_fingerprint(&fp_a()).unwrap();
            from_overridden_toml.embed_batch(&["ok"]).unwrap();

            // Explicit CLI `--batch-size 257` or CLI `CODESAGE_BATCH_SIZE=257` is still
            // rejected before borrowing.
            let mut bad_flag_cfg = default_cfg.clone();
            bad_flag_cfg.set_batch_size_override(std::num::NonZeroUsize::new(257).unwrap());
            assert!(
                DaemonEmbedder::connect_on_socket(&socket, root.path(), &bad_flag_cfg, None)
                    .is_none(),
                "explicit out-of-range --batch-size must not borrow the daemon"
            );
            assert!(
                DaemonEmbedder::connect_on_socket(&socket, root.path(), &default_cfg, Some("257"))
                    .is_none(),
                "explicit out-of-range CLI CODESAGE_BATCH_SIZE must not borrow the daemon"
            );
        }
        handle.join().unwrap();
        assert_eq!(
            *batch_sizes.lock().unwrap(),
            vec![None, None, Some(2), Some(3), None]
        );
        assert_eq!(
            *probe_batch_sizes.lock().unwrap(),
            vec![None, None, Some(2), Some(3), None],
            "explicit CLI batch_size override must also be forwarded on the initial daemon probe"
        );

        // Even when the daemon rejects unflagged probes (e.g. invalid daemon default),
        // an explicit CLI override succeeds on both the initial probe and batch calls.
        // Use separate fake servers so closing the rejected probe's sole session cannot
        // race listener shutdown before the flagged probe connects.
        let cfg = codesage_embed::config::EmbeddingConfig {
            model: "m".into(),
            batch_size: std::num::NonZeroUsize::new(257),
            ..Default::default()
        };
        let mut reject_daemon = FakeDaemon::new(4, "m");
        reject_daemon.require_probe_batch_size = true;
        let rejected_probes = reject_daemon.probe_batch_sizes.clone();
        let (_dir_reject, socket_reject, handle_reject) = spawn_fake(reject_daemon);
        assert!(
            DaemonEmbedder::connect_on_socket(&socket_reject, root.path(), &cfg, None).is_none(),
            "unflagged probe must be rejected when daemon default is invalid"
        );
        handle_reject.join().unwrap();
        assert_eq!(*rejected_probes.lock().unwrap(), vec![None]);

        let mut accept_daemon = FakeDaemon::new(4, "m");
        accept_daemon.require_probe_batch_size = true;
        let accepted_probes = accept_daemon.probe_batch_sizes.clone();
        let (_dir_accept, socket_accept, handle_accept) = spawn_fake(accept_daemon);
        {
            let mut overridden = cfg.clone();
            overridden.set_batch_size_override(std::num::NonZeroUsize::new(4).unwrap());
            let mut client =
                DaemonEmbedder::connect_on_socket(&socket_accept, root.path(), &overridden, None)
                    .expect("explicit --batch-size override must succeed on the initial probe");
            client.bind_fingerprint(&fp_a()).unwrap();
            assert_eq!(client.embed_batch(&["abcd"]).unwrap()[0][0], 4.0);
        }
        handle_accept.join().unwrap();
        assert_eq!(*accepted_probes.lock().unwrap(), vec![Some(4)]);
    }

    #[test]
    fn stalled_transport_timeout_closes_old_socket_while_client_stays_alive() {
        use std::io::{BufRead, BufReader, ErrorKind, Read, Write};

        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("stalled-close.sock");
        let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let (check_tx, check_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                assert!(reader.read_line(&mut line).unwrap() > 0);
                let request: serde_json::Value = serde_json::from_str(&line).unwrap();
                let result = match request["method"].as_str() {
                    Some("initialize") => json!({
                        "protocolVersion": request["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "stalled-close", "version": "1"}
                    }),
                    Some("tools/call") => json!({
                        "content": [],
                        "structuredContent": {"model": "m", "dim": 4,
                            "fingerprint": fp_a().as_str(), "embeddings": []}
                    }),
                    _ => continue,
                };
                writeln!(
                    stream,
                    "{}",
                    json!({"jsonrpc": "2.0", "id": request["id"], "result": result})
                )
                .unwrap();
                if request["method"] == "tools/call" {
                    break;
                }
            }
            // Wait until the client has timed out (while the client is STILL ALIVE!).
            check_rx.recv_timeout(Duration::from_secs(3)).unwrap();
            // After forced socket shutdown, peer writes must fail with BrokenPipe/ConnectionReset
            // and draining buffered bytes must reach EOF promptly rather than hanging.
            let write_err = stream
                .write_all(b"probe\n")
                .expect_err("peer write must fail once client forces transport shutdown");
            assert!(
                matches!(
                    write_err.kind(),
                    ErrorKind::BrokenPipe | ErrorKind::ConnectionReset
                ),
                "unexpected write error: {write_err:?}"
            );
            let mut sink = Vec::new();
            reader
                .read_to_end(&mut sink)
                .expect("stalled peer must observe EOF without blocking on live client");
            done_tx.send(()).unwrap();
        });

        let client = DaemonEmbedder::connect_to(&socket, "/p", "m").unwrap();
        let large_text = "x".repeat(2 * 1024 * 1024);
        let result = client.call(&[&large_text], Duration::from_millis(100));
        assert!(result.is_err());

        // Signal peer to verify EOF/BrokenPipe BEFORE dropping `client`!
        check_tx.send(()).unwrap();
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("old socket must close while DaemonEmbedder remains alive");

        drop(client);
        server.join().unwrap();
    }

    #[test]
    fn embedding_timeout_bounds_a_peer_that_stops_reading() {
        use std::io::{BufRead, BufReader, Write};

        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("non-reading.sock");
        let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let (release, wait) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(60)))
                .unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                assert!(reader.read_line(&mut line).unwrap() > 0);
                let request: serde_json::Value = serde_json::from_str(&line).unwrap();
                let result = match request["method"].as_str() {
                    Some("initialize") => json!({
                        "protocolVersion": request["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "non-reading", "version": "1"}
                    }),
                    Some("tools/call") => json!({
                        "content": [],
                        "structuredContent": {"model": "m", "dim": 4,
                            "fingerprint": fp_a().as_str(), "embeddings": []}
                    }),
                    _ => continue,
                };
                writeln!(
                    stream,
                    "{}",
                    json!({"jsonrpc": "2.0", "id": request["id"], "result": result})
                )
                .unwrap();
                if request["method"] == "tools/call" {
                    wait.recv_timeout(Duration::from_secs(60)).unwrap();
                    break;
                }
            }
        });
        let client = DaemonEmbedder::connect_to(&socket, "/p", "m").unwrap();
        let large_text = "x".repeat(2 * 1024 * 1024);
        let started = std::time::Instant::now();
        let result = client.call(&[&large_text], Duration::from_millis(100));
        let elapsed = started.elapsed();
        release.send(()).unwrap();
        drop(client);
        server.join().unwrap();
        let error = result.unwrap_err();
        assert!(format!("{error:#}").contains("timeout"), "{error:#}");
        assert!(elapsed < Duration::from_secs(10), "blocked for {elapsed:?}");
    }

    #[test]
    fn embeds_through_the_socket_and_reports_the_probed_dimension() {
        let (_dir, socket, handle) = spawn_fake(FakeDaemon::new(4, "m"));
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m").unwrap();
            assert_eq!(client.dim(), 4);
            assert_eq!(client.daemon_fingerprint(), fp_a().as_str());
            client.bind_fingerprint(&fp_a()).unwrap();
            let out = client.embed_batch(&["ab", "abcd"]).unwrap();
            assert_eq!(out.len(), 2);
            assert_eq!(out[0][0], 2.0);
            assert_eq!(out[1][0], 4.0);
            assert!(out.iter().all(|v| v.len() == 4));
            assert_eq!(client.embed_one("abc").unwrap()[0], 3.0);
        }
        handle.join().unwrap();
    }

    #[test]
    fn model_mismatch_is_refused_at_connect() {
        let (_dir, socket, handle) = spawn_fake(FakeDaemon::new(4, "served"));
        let err = DaemonEmbedder::connect_to(&socket, "/p", "wanted")
            .err()
            .expect("mismatched model must not connect")
            .to_string();
        assert!(err.contains("daemon refused embed_texts"), "{err}");
        assert!(err.contains("wanted"), "{err}");
        handle.join().unwrap();
    }

    /// Private fixture: -1 distinguishes fallback vectors from daemon results.
    struct FakePrivate {
        dim: usize,
        produces: Option<codesage_graph::SemanticFingerprint>,
        bound_with: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
        batches: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl FakePrivate {
        fn new(dim: usize) -> Self {
            Self {
                dim,
                produces: None,
                bound_with: Default::default(),
                batches: Default::default(),
            }
        }
    }

    impl TextEmbedder for FakePrivate {
        fn bind_fingerprint(
            &mut self,
            expected: &codesage_graph::SemanticFingerprint,
        ) -> Result<()> {
            self.bound_with
                .lock()
                .unwrap()
                .push(expected.as_str().to_string());
            if let Some(produces) = &self.produces {
                ensure!(
                    produces == expected,
                    "private session produces {produces}, this pass attests {expected}"
                );
            }
            Ok(())
        }

        fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            self.batches
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(texts
                .iter()
                .map(|_| {
                    let mut v = vec![0.0f32; self.dim];
                    v[0] = -1.0;
                    v
                })
                .collect())
        }
    }

    #[test]
    fn plan_embed_batches_splits_on_count_and_bytes_and_sets_oversize_aside() {
        let (batches, oversize) = plan_embed_batches(&[5, 5, 5, 5, 11, 10, 10, 10, 1], 10, 24, 3);
        assert_eq!(
            oversize,
            vec![4],
            "the 11-byte text never goes to the daemon"
        );
        // Eligible indices sorted descending by byte length:
        // 10-byte [5, 6, 7], 5-byte [0, 1, 2, 3], 1-byte [8].
        // Batch 1: 10+10=20 <= 24 (adding another 10 would exceed 24).
        // Batch 2: 10+5+5=20 <= 24 (count cap = 3).
        // Batch 3: 5+5+1=11 <= 24 (count cap = 3).
        assert_eq!(
            batches,
            vec![vec![5, 6], vec![7, 0, 1], vec![2, 3, 8]],
            "descending length clustering preserves byte and count caps"
        );
        let (batches, oversize) = plan_embed_batches(&[], 10, 25, 3);
        assert!(batches.is_empty() && oversize.is_empty());
        let (batches, oversize) = plan_embed_batches(&[10, 11], 10, 25, 3);
        assert_eq!((batches, oversize), (vec![vec![0]], vec![1]));
    }

    #[test]
    fn oversize_texts_go_to_the_private_fallback_never_the_daemon() {
        let (_dir, socket, handle) = spawn_fake(FakeDaemon::new(4, "m"));
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            client.bind_fingerprint(&fp_a()).unwrap();
            let big = "x".repeat(MAX_MCP_EMBED_TEXT_BYTES + 1);
            let out = client.embed_batch(&["ab", &big, "abcd"]).unwrap();
            assert_eq!(out.len(), 3);
            assert_eq!(out[0][0], 2.0, "small text embedded by the daemon");
            assert_eq!(
                out[1][0], -1.0,
                "oversize text embedded privately, in place"
            );
            assert_eq!(out[2][0], 4.0);
            assert!(client.private_loaded());
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_daemon_cap_refusal_falls_back_to_the_private_embedder() {
        let (_dir, socket, handle) = spawn_fake(FakeDaemon {
            text_cap: Some(3),
            ..FakeDaemon::new(4, "m")
        });
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            client.bind_fingerprint(&fp_a()).unwrap();
            assert!(!client.private_loaded());
            let out = client.embed_batch(&["ab", "abcd"]).unwrap();
            assert_eq!(out.len(), 2);
            assert_eq!(out[1][0], -1.0, "the refused batch is embedded privately");
            assert!(client.private_loaded());
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_cap_refusal_without_a_fallback_is_an_error_naming_it() {
        let (_dir, socket, handle) = spawn_fake(FakeDaemon {
            text_cap: Some(3),
            ..FakeDaemon::new(4, "m")
        });
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m").unwrap();
            client.bind_fingerprint(&fp_a()).unwrap();
            let err = format!("{:#}", client.embed_batch(&["abcd"]).unwrap_err());
            assert!(err.contains("no private embedder is configured"), "{err}");
            assert!(err.contains(EMBED_TEXTS_OVER_CAP), "{err}");
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_daemon_producing_another_fingerprint_is_refused_at_bind_without_a_private_fallback() {
        // Only pooling differs; model and dimension checks must not suffice.
        let (_dir, socket, handle) = spawn_fake(FakeDaemon {
            fingerprint: fp_b().as_str().to_string(),
            ..FakeDaemon::new(4, "m")
        });
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            let err = format!("{:#}", client.bind_fingerprint(&fp_a()).unwrap_err());
            assert!(err.contains(EMBED_TEXTS_FINGERPRINT_MISMATCH), "{err}");
            assert!(
                err.contains("pooling=cls") && err.contains("pooling=mean"),
                "{err}"
            );
            assert!(!client.private_loaded(), "no private embedder stands in");
            let err = format!("{:#}", client.embed_batch(&["ab"]).unwrap_err());
            assert!(err.contains(EMBED_TEXTS_FINGERPRINT_MISMATCH), "{err}");
            assert!(!client.private_loaded());
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_fingerprint_that_moves_mid_pass_aborts_the_batch_without_a_private_fallback() {
        let daemon = FakeDaemon {
            fingerprint_after_probe: Some(fp_b().as_str().to_string()),
            ..FakeDaemon::new(4, "m")
        };
        let requests = daemon.requests.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            client.bind_fingerprint(&fp_a()).unwrap();
            let err = format!("{:#}", client.embed_batch(&["ab", "abcd"]).unwrap_err());
            assert!(err.contains(EMBED_TEXTS_FINGERPRINT_MISMATCH), "{err}");
            assert!(err.contains("moved during the pass"), "{err}");
            assert!(!client.private_loaded(), "no private embedder stands in");
            assert_eq!(
                requests.load(std::sync::atomic::Ordering::SeqCst),
                1,
                "a fingerprint refusal is not retried"
            );
        }
        handle.join().unwrap();
    }

    #[test]
    fn the_private_fallback_is_bound_to_the_pass_fingerprint_before_it_embeds() {
        let (_dir, socket, handle) = spawn_fake(FakeDaemon {
            text_cap: Some(3),
            ..FakeDaemon::new(4, "m")
        });
        {
            let bound_with = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let batches = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let (bw, b) = (bound_with.clone(), batches.clone());
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(move || {
                    Ok(Box::new(FakePrivate {
                        bound_with: bw,
                        batches: b,
                        ..FakePrivate::new(4)
                    }) as Box<dyn TextEmbedder>)
                }));
            client.bind_fingerprint(&fp_a()).unwrap();
            let out = client.embed_batch(&["abcd"]).unwrap();
            assert_eq!(out[0][0], -1.0, "the refused batch is embedded privately");
            assert_eq!(
                *bound_with.lock().unwrap(),
                vec![fp_a().as_str().to_string()],
                "the private session is bound to the pass fingerprint exactly once, before use"
            );
            assert_eq!(batches.load(std::sync::atomic::Ordering::SeqCst), 1);
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_private_fallback_producing_another_fingerprint_is_an_error_not_a_silent_embed() {
        let (_dir, socket, handle) = spawn_fake(FakeDaemon {
            text_cap: Some(3),
            ..FakeDaemon::new(4, "m")
        });
        {
            let batches = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let b = batches.clone();
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(move || {
                    Ok(Box::new(FakePrivate {
                        produces: Some(fp_b()),
                        batches: b,
                        ..FakePrivate::new(4)
                    }) as Box<dyn TextEmbedder>)
                }));
            client.bind_fingerprint(&fp_a()).unwrap();
            let err = format!("{:#}", client.embed_batch(&["ab", "abcd"]).unwrap_err());
            assert!(err.contains("private session produces"), "{err}");
            assert!(
                err.contains("pooling=cls") && err.contains("pooling=mean"),
                "{err}"
            );
            assert!(
                err.contains("does not produce the fingerprint this pass attests"),
                "{err}"
            );
            assert_eq!(
                batches.load(std::sync::atomic::Ordering::SeqCst),
                0,
                "no text reached the mismatched private session"
            );
            let big = "x".repeat(MAX_MCP_EMBED_TEXT_BYTES + 1);
            let err = format!("{:#}", client.embed_batch(&[big.as_str()]).unwrap_err());
            assert!(err.contains("no private embedder is configured"), "{err}");
            assert_eq!(batches.load(std::sync::atomic::Ordering::SeqCst), 0);
        }
        handle.join().unwrap();
    }

    #[test]
    fn missing_socket_is_an_error_not_a_hang() {
        let dir = tempfile::tempdir().unwrap();
        let err = DaemonEmbedder::connect_to(&dir.path().join("none.sock"), "/p", "m")
            .err()
            .expect("no listener must fail")
            .to_string();
        assert!(err.contains("connecting to"), "{err}");
    }

    #[test]
    fn a_transient_daemon_failure_falls_back_for_that_batch_then_retries_the_daemon() {
        let daemon = FakeDaemon {
            fail_next: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
            ..FakeDaemon::new(4, "m")
        };
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            client.bind_fingerprint(&fp_a()).unwrap();
            let out = client.embed_batch(&["ab"]).unwrap();
            assert_eq!(out[0][0], -1.0, "failed batch falls back privately");
            assert!(client.private_loaded());
            let out = client.embed_batch(&["abcd"]).unwrap();
            assert_eq!(out[0][0], 4.0, "daemon is re-probed on the next batch");
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_transient_daemon_failure_without_a_fallback_names_the_batch() {
        let daemon = FakeDaemon {
            fail_next: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
            ..FakeDaemon::new(4, "m")
        };
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m").unwrap();
            client.bind_fingerprint(&fp_a()).unwrap();
            let err = format!("{:#}", client.embed_batch(&["ab"]).unwrap_err());
            assert!(err.contains("no private embedder is configured"), "{err}");
            assert!(err.contains("batch of 1"), "{err}");
        }
        handle.join().unwrap();
    }

    /// Limits that no healthy reply reaches, for tests in which the daemon answers.
    fn patient_retries(client: &mut DaemonEmbedder) {
        client.retry = RetryPolicy {
            attempt_timeout: Duration::from_secs(30),
            retries: 2,
            budget: Duration::from_secs(120),
            backoff: Duration::from_millis(10),
            min_attempt: Duration::from_millis(50),
            reconnect_timeout: Duration::from_secs(30),
        };
    }

    fn quick_retries(client: &mut DaemonEmbedder) {
        client.retry = RetryPolicy {
            attempt_timeout: Duration::from_millis(200),
            retries: 2,
            budget: Duration::from_secs(5),
            backoff: Duration::from_millis(10),
            min_attempt: Duration::from_millis(50),
            reconnect_timeout: Duration::from_secs(1),
        };
    }

    #[test]
    fn a_timed_out_batch_is_retried_through_the_daemon_before_any_fallback() {
        let daemon = FakeDaemon::new(4, "m");
        daemon.stall.store(1, std::sync::atomic::Ordering::SeqCst);
        daemon.refusals.lock().unwrap().push("E_SATURATED");
        let (stall, refusals) = (daemon.stall.clone(), daemon.refusals.clone());
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            quick_retries(&mut client);
            client.bind_fingerprint(&fp_a()).unwrap();
            let out = client.embed_batch(&["ab", "abcd"]).unwrap();
            assert_eq!(
                out[0][0], 2.0,
                "the retried batch is embedded by the daemon"
            );
            assert_eq!(out[1][0], 4.0);
            assert_eq!(stall.load(std::sync::atomic::Ordering::SeqCst), 0);
            assert!(refusals.lock().unwrap().is_empty());
            assert!(!client.private_loaded(), "no private embedder was loaded");
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_batch_that_keeps_timing_out_falls_back_after_bounded_retries() {
        let daemon = FakeDaemon::new(4, "m");
        daemon
            .stall
            .store(usize::MAX, std::sync::atomic::Ordering::SeqCst);
        let stall = daemon.stall.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            quick_retries(&mut client);
            client.bind_fingerprint(&fp_a()).unwrap();
            let out = client.embed_batch(&["ab"]).unwrap();
            assert_eq!(
                out[0][0], -1.0,
                "the batch falls back once retries are spent"
            );
            assert_eq!(
                usize::MAX - stall.load(std::sync::atomic::Ordering::SeqCst),
                3,
                "one attempt plus two retries reached the daemon"
            );
            let out = client.embed_batch(&["abcd"]).unwrap();
            assert_eq!(out[0][0], -1.0);
            assert_eq!(
                usize::MAX - stall.load(std::sync::atomic::Ordering::SeqCst),
                3,
                "later batches of the pass skip a daemon that kept timing out"
            );
        }
        handle.join().unwrap();
    }

    fn sent_sizes(texts: &[&str]) -> Vec<(usize, usize)> {
        let daemon = FakeDaemon::new(4, "m");
        let sizes = daemon.sizes.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m").unwrap();
            client.bind_fingerprint(&fp_a()).unwrap();
            let out = client.embed_batch(texts).unwrap();
            assert_eq!(out.len(), texts.len());
            assert!(
                out.iter().zip(texts).all(|(v, t)| v[0] == t.len() as f32),
                "every text is embedded by the daemon, in place"
            );
        }
        handle.join().unwrap();
        sizes.lock().unwrap().clone()
    }

    #[test]
    fn daemon_calls_stay_within_the_per_call_text_cap() {
        let texts: Vec<String> = (0..300).map(|i| format!("text {i}")).collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let sizes = sent_sizes(&refs);
        assert_eq!(sizes.len(), 2, "{sizes:?}");
        assert!(
            sizes
                .iter()
                .all(|&(count, _)| count <= DAEMON_CALL_MAX_TEXTS)
        );
        assert_eq!(sizes.iter().map(|&(count, _)| count).sum::<usize>(), 300);
    }

    #[tokio::test]
    async fn maximum_escaped_daemon_batch_fits_the_mcp_frame_limit() {
        use tokio::io::AsyncReadExt;

        let text = "\u{1}".repeat(DAEMON_CALL_MAX_BYTES / DAEMON_CALL_MAX_TEXTS);
        let texts = vec![text; DAEMON_CALL_MAX_TEXTS];
        let lens: Vec<_> = texts.iter().map(String::len).collect();
        let (batches, oversize) = plan_embed_batches(
            &lens,
            MAX_MCP_EMBED_TEXT_BYTES,
            DAEMON_CALL_MAX_BYTES,
            DAEMON_CALL_MAX_TEXTS,
        );
        assert!(oversize.is_empty());
        assert_eq!(batches.len(), 1);
        assert_eq!(lens.iter().sum::<usize>(), DAEMON_CALL_MAX_BYTES);
        let request = json!({
            "jsonrpc":"2.0", "id":u64::MAX, "method":"tools/call",
            "params": {"name":"embed_texts", "arguments": {
                "project": format!("/{}", "\u{1}".repeat(4096)),
                "model":"jinaai/jina-embeddings-v2-base-code",
                "fingerprint": fp_a().as_str(), "texts": texts
            }}
        });
        let mut wire = serde_json::to_vec(&request).unwrap();
        assert!(wire.len() > 6 * DAEMON_CALL_MAX_BYTES);
        assert!(wire.len() <= crate::mcp::framing::MAX_FRAME_BYTES);
        wire.push(b'\n');
        let mut input = crate::mcp::framing::FrameReader::new(wire.as_slice());
        let mut received = Vec::new();
        input.read_to_end(&mut received).await.unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&received).unwrap(),
            request
        );
    }

    #[test]
    fn daemon_calls_stay_within_the_per_call_byte_cap() {
        let text = "x".repeat(40_000);
        let refs = vec![text.as_str(); 60];
        let sizes = sent_sizes(&refs);
        assert_eq!(sizes.len(), 2, "{sizes:?}");
        assert!(
            sizes
                .iter()
                .all(|&(_, bytes)| bytes <= DAEMON_CALL_MAX_BYTES)
        );
        assert_eq!(sizes.iter().map(|&(count, _)| count).sum::<usize>(), 60);
    }

    #[test]
    fn a_daemon_that_stays_saturated_is_bypassed_after_two_batches() {
        let daemon = FakeDaemon::new(4, "m");
        daemon
            .refusals
            .lock()
            .unwrap()
            .extend(std::iter::repeat_n("E_SATURATED", 100));
        let requests = daemon.requests.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            quick_retries(&mut client);
            client.bind_fingerprint(&fp_a()).unwrap();
            assert_eq!(client.embed_batch(&["a"]).unwrap()[0][0], -1.0);
            assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 3);
            assert_eq!(client.embed_batch(&["b"]).unwrap()[0][0], -1.0);
            assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 6);
            assert_eq!(client.embed_batch(&["c"]).unwrap()[0][0], -1.0);
            assert_eq!(
                requests.load(std::sync::atomic::Ordering::SeqCst),
                6,
                "the third batch skips a daemon that stayed saturated"
            );
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_daemon_success_resets_the_saturation_count() {
        let daemon = FakeDaemon::new(4, "m");
        daemon
            .refusals
            .lock()
            .unwrap()
            .extend(std::iter::repeat_n("E_SATURATED", 3));
        let refusals = daemon.refusals.clone();
        let requests = daemon.requests.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            quick_retries(&mut client);
            client.bind_fingerprint(&fp_a()).unwrap();
            assert_eq!(client.embed_batch(&["a"]).unwrap()[0][0], -1.0);
            assert_eq!(client.embed_batch(&["bb"]).unwrap()[0][0], 2.0);
            refusals
                .lock()
                .unwrap()
                .extend(std::iter::repeat_n("E_SATURATED", 3));
            assert_eq!(client.embed_batch(&["c"]).unwrap()[0][0], -1.0);
            assert_eq!(
                client.embed_batch(&["dddd"]).unwrap()[0][0],
                4.0,
                "one saturated batch after a success does not bypass the daemon"
            );
            assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 8);
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_request_timeout_retries_on_a_fresh_session() {
        let daemon = FakeDaemon::new(4, "m");
        daemon.stall.store(1, std::sync::atomic::Ordering::SeqCst);
        let sessions = daemon.sessions.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m").unwrap();
            quick_retries(&mut client);
            // A small request whose write completes: rmcp's own request
            // timeout fires, not the outer transport guard.
            client.retry.attempt_timeout = Duration::from_secs(1);
            client.bind_fingerprint(&fp_a()).unwrap();
            assert_eq!(client.embed_batch(&["ab"]).unwrap()[0][0], 2.0);
            assert_eq!(
                sessions.load(std::sync::atomic::Ordering::SeqCst),
                2,
                "the retry ran on a second session"
            );
        }
        handle.join().unwrap();
    }

    #[test]
    fn only_consecutive_saturated_batches_bypass_the_daemon() {
        let daemon = FakeDaemon::new(4, "m");
        daemon.refusals.lock().unwrap().extend(
            std::iter::repeat_n("E_SATURATED", 3)
                .chain(["E_INTERNAL"])
                .chain(std::iter::repeat_n("E_SATURATED", 3)),
        );
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            quick_retries(&mut client);
            client.bind_fingerprint(&fp_a()).unwrap();
            assert_eq!(client.embed_batch(&["a"]).unwrap()[0][0], -1.0);
            assert_eq!(client.embed_batch(&["b"]).unwrap()[0][0], -1.0);
            assert_eq!(client.embed_batch(&["c"]).unwrap()[0][0], -1.0);
            assert_eq!(
                client.embed_batch(&["dddd"]).unwrap()[0][0],
                4.0,
                "an intervening non-saturation failure resets the count"
            );
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_single_attempt_client_falls_back_after_one_timeout() {
        let daemon = FakeDaemon::new(4, "m");
        daemon.stall.store(1, std::sync::atomic::Ordering::SeqCst);
        let requests = daemon.requests.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            quick_retries(&mut client);
            let mut client = client.single_attempt();
            client.bind_fingerprint(&fp_a()).unwrap();
            assert_eq!(client.embed_one("ab").unwrap()[0], -1.0);
            assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 1);
        }
        handle.join().unwrap();
    }

    #[test]
    fn shutdown_retries_on_a_fresh_session_before_loading_a_private_embedder() {
        let daemon = FakeDaemon::new(4, "m");
        daemon.refusals.lock().unwrap().push("E_SHUTDOWN");
        let sessions = daemon.sessions.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            patient_retries(&mut client);
            client.bind_fingerprint(&fp_a()).unwrap();
            let out = client.embed_batch(&["ab"]).unwrap();
            assert!(
                !client.private_loaded(),
                "shutdown must retry before private loading"
            );
            assert_eq!(out[0][0], 2.0);
            assert_eq!(sessions.load(std::sync::atomic::Ordering::SeqCst), 2);
        }
        handle.join().unwrap();
    }

    #[test]
    fn unknown_daemon_errors_are_not_retried() {
        let daemon = FakeDaemon::new(4, "m");
        daemon.refusals.lock().unwrap().push("E_UNKNOWN");
        let requests = daemon.requests.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            quick_retries(&mut client);
            client.bind_fingerprint(&fp_a()).unwrap();
            assert_eq!(client.embed_batch(&["ab"]).unwrap()[0][0], -1.0);
            assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert_eq!(
                client.embed_batch(&["abcd"]).unwrap()[0][0],
                4.0,
                "a non-timeout failure does not bypass the daemon for the pass"
            );
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_replacement_daemon_embeds_after_shutdown_or_transport_loss() {
        for shutdown in [false, true] {
            let daemon = FakeDaemon::new(4, "m");
            let requests = daemon.requests.clone();
            let (_dir, socket, handle) =
                spawn_restarting_fake(shutdown, Some(daemon), Duration::from_millis(100));
            {
                let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                    .unwrap()
                    .with_private_fallback(Box::new(|| {
                        Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                    }));
                patient_retries(&mut client);
                client.bind_fingerprint(&fp_a()).unwrap();
                let out = client.embed_batch(&["ab", "abcd"]).unwrap();
                assert!(
                    !client.private_loaded(),
                    "replacement must precede private loading"
                );
                assert_eq!(out[0][0], 2.0);
                assert_eq!(out[1][0], 4.0);
                assert_eq!(client.embed_batch(&["xyz"]).unwrap()[0][0], 3.0);
                assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 2);
            }
            handle.join().unwrap();
        }
    }

    #[test]
    fn a_replacement_daemon_with_another_fingerprint_is_not_retried_or_used_privately() {
        let daemon = FakeDaemon {
            fingerprint: fp_b().as_str().to_string(),
            ..FakeDaemon::new(4, "m")
        };
        let requests = daemon.requests.clone();
        let (_dir, socket, handle) =
            spawn_restarting_fake(false, Some(daemon), Duration::from_millis(100));
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            patient_retries(&mut client);
            client.bind_fingerprint(&fp_a()).unwrap();
            let error = client.embed_batch(&["ab"]).unwrap_err();
            assert!(is_fingerprint_refusal(&error), "{error:#}");
            assert!(!client.private_loaded());
            assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 1);
        }
        handle.join().unwrap();
    }

    #[test]
    fn an_absent_successor_is_bounded_and_later_batches_can_reconnect() {
        for bounded_by_budget in [false, true] {
            let (_dir, socket, stopped) = spawn_restarting_fake(false, None, Duration::ZERO);
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            patient_retries(&mut client);
            if bounded_by_budget {
                client.retry.budget = Duration::from_millis(250);
            } else {
                client.retry.reconnect_timeout = Duration::from_millis(200);
            }
            client.bind_fingerprint(&fp_a()).unwrap();
            let started = Instant::now();
            assert_eq!(client.embed_batch(&["ab"]).unwrap()[0][0], -1.0);
            let elapsed = started.elapsed();
            assert!(
                elapsed >= Duration::from_millis(150),
                "wait for a successor before private loading: {elapsed:?}"
            );
            assert!(
                elapsed < Duration::from_secs(15),
                "reconnect must respect its window and batch budget: {elapsed:?}"
            );
            assert!(client.private_loaded());
            stopped.join().unwrap();

            let daemon = FakeDaemon::new(4, "m");
            let requests = daemon.requests.clone();
            let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
            let replacement = std::thread::spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                rt.block_on(async {
                    listener.set_nonblocking(true).unwrap();
                    let listener = tokio::net::UnixListener::from_std(listener).unwrap();
                    let (stream, _) =
                        tokio::time::timeout(Duration::from_secs(30), listener.accept())
                            .await
                            .unwrap()
                            .unwrap();
                    let service = daemon.serve(stream).await.unwrap();
                    let _ = service.waiting().await;
                });
            });
            patient_retries(&mut client);
            assert_eq!(client.embed_batch(&["abcd"]).unwrap()[0][0], 4.0);
            assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 1);
            drop(client);
            replacement.join().unwrap();
        }
    }

    #[test]
    fn a_daemon_that_stays_absent_is_waited_for_once() {
        let (_dir, socket, stopped) = spawn_restarting_fake(false, None, Duration::ZERO);
        let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
            .unwrap()
            .with_private_fallback(Box::new(|| {
                Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
            }));
        patient_retries(&mut client);
        client.retry.reconnect_timeout = Duration::from_secs(2);
        client.bind_fingerprint(&fp_a()).unwrap();
        client.embed_batch(&["ab"]).unwrap();
        stopped.join().unwrap();
        let started = Instant::now();
        client.embed_batch(&["ab"]).unwrap();
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(1),
            "the reconnect window was waited out again: {elapsed:?}"
        );
    }

    #[test]
    fn a_closed_session_is_replaced_before_sending_the_next_batch() {
        let daemon = FakeDaemon::new(4, "m");
        let sessions = daemon.sessions.clone();
        let (_dir, socket, handle) = spawn_fake(daemon);
        {
            let _other_client = DaemonEmbedder::connect_to(&socket, "/p", "m").unwrap();
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            quick_retries(&mut client);
            client.bind_fingerprint(&fp_a()).unwrap();
            client.session.client.cancellation_token().cancel();
            client.rt.block_on(async { tokio::task::yield_now().await });
            assert_eq!(client.embed_batch(&["ab"]).unwrap()[0][0], 2.0);
            assert!(!client.private_loaded());
            assert_eq!(sessions.load(std::sync::atomic::Ordering::SeqCst), 3);
        }
        handle.join().unwrap();
    }

    #[test]
    fn a_stalled_transport_reconnects_and_retries_through_the_daemon() {
        use std::io::{BufRead, BufReader, Write};

        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("reconnect.sock");
        let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let (release, wait) = std::sync::mpsc::channel::<()>();
        let daemon = FakeDaemon::new(4, "m");
        let requests = daemon.requests.clone();
        let server = std::thread::spawn(move || {
            // First session: answer the handshake and probe, then stop reading.
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            loop {
                let mut line = String::new();
                assert!(reader.read_line(&mut line).unwrap() > 0);
                let request: serde_json::Value = serde_json::from_str(&line).unwrap();
                let result = match request["method"].as_str() {
                    Some("initialize") => json!({
                        "protocolVersion": request["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "stalling", "version": "1"}
                    }),
                    Some("tools/call") => json!({
                        "content": [],
                        "structuredContent": {"model": "m", "dim": 4,
                            "fingerprint": fp_a().as_str(), "embeddings": []}
                    }),
                    _ => continue,
                };
                writeln!(
                    stream,
                    "{}",
                    json!({"jsonrpc": "2.0", "id": request["id"], "result": result})
                )
                .unwrap();
                if request["method"] == "tools/call" {
                    break;
                }
            }
            // Second session: a working daemon.
            let (second, _) = listener.accept().unwrap();
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async move {
                second.set_nonblocking(true).unwrap();
                let second = tokio::net::UnixStream::from_std(second).unwrap();
                let service = daemon.serve(second).await.unwrap();
                let _ = service.waiting().await;
            });
            wait.recv_timeout(Duration::from_secs(5)).unwrap();
            drop(stream);
        });
        {
            let mut client = DaemonEmbedder::connect_to(&socket, "/p", "m")
                .unwrap()
                .with_private_fallback(Box::new(|| {
                    Ok(Box::new(FakePrivate::new(4)) as Box<dyn TextEmbedder>)
                }));
            quick_retries(&mut client);
            // The first attempt always waits this long. The retry carries the
            // whole batch through a debug-build session within the same time,
            // so leave it room on a loaded test machine.
            client.retry.attempt_timeout = Duration::from_secs(5);
            client.retry.budget = Duration::from_secs(60);
            client.bind_fingerprint(&fp_a()).unwrap();
            // Large enough that the write blocks on a peer that stopped reading.
            let text = "x".repeat(40_000);
            let texts = vec![text.as_str(); 12];
            let out = client.embed_batch(&texts).unwrap();
            assert!(
                out.iter().all(|v| v[0] == 40_000.0),
                "embedded by the daemon"
            );
            assert!(!client.private_loaded());
            assert_eq!(requests.load(std::sync::atomic::Ordering::SeqCst), 1);
        }
        release.send(()).unwrap();
        server.join().unwrap();
    }

    #[test]
    fn batch_timeout_is_bounded_to_one_batch_not_the_whole_pass() {
        assert!(
            EMBED_TIMEOUT.as_secs() <= 120,
            "one wedged batch must fail over in ~minutes, not pin the pass under the lock: {EMBED_TIMEOUT:?}"
        );
    }
}
