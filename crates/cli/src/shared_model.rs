//! Locking for model sessions the daemon pools by model key across projects.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use codesage_embed::model::{BatchPlan, BatchPlanner, EmbedStats, Embedder, Encoding};
use codesage_graph::{SemanticFingerprint, TextEmbedder};
use parking_lot::{Condvar, Mutex, MutexGuard};

const LOCK_POLL_INTERVAL: Duration = Duration::from_millis(25);

struct TurnQueue {
    held: bool,
    next_ticket: u64,
    waiters: VecDeque<u64>,
}

/// A mutex whose waiters keep their FIFO turn across cancellation checks.
pub(crate) struct FairMutex<T> {
    queue: Mutex<TurnQueue>,
    ready: Condvar,
    value: Mutex<T>,
}

/// Guard holding a [`FairMutex`]. Dropping releases the data lock before
/// handing off the turn so the next queued waiter never spins on the inner lock.
pub(crate) struct FairMutexGuard<'a, T> {
    lock: &'a FairMutex<T>,
    guard: Option<MutexGuard<'a, T>>,
}

impl<T> Deref for FairMutexGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        self.guard.as_ref().expect("guard alive until drop")
    }
}

impl<T> DerefMut for FairMutexGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.guard.as_mut().expect("guard alive until drop")
    }
}

impl<T> Drop for FairMutexGuard<'_, T> {
    fn drop(&mut self) {
        self.guard.take();
        let mut queue = self.lock.queue.lock();
        queue.held = false;
        self.lock.ready.notify_all();
    }
}

/// Removes an abandoned waiter's ticket on cancellation or unwind so later
/// queued waiters never stall behind a dead ticket.
struct TicketGuard<'a> {
    queue: &'a Mutex<TurnQueue>,
    ready: &'a Condvar,
    ticket: Option<u64>,
}

impl Drop for TicketGuard<'_> {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take() {
            let mut queue = self.queue.lock();
            if let Some(pos) = queue.waiters.iter().position(|&t| t == ticket) {
                queue.waiters.remove(pos);
                if pos == 0 && !queue.held {
                    self.ready.notify_all();
                }
            }
        }
    }
}

impl<T> FairMutex<T> {
    pub(crate) fn new(value: T) -> Self {
        Self {
            queue: Mutex::new(TurnQueue {
                held: false,
                next_ticket: 0,
                waiters: VecDeque::new(),
            }),
            ready: Condvar::new(),
            value: Mutex::new(value),
        }
    }

    pub(crate) fn try_lock(&self) -> Option<FairMutexGuard<'_, T>> {
        let mut queue = self.queue.lock();
        if queue.held || !queue.waiters.is_empty() {
            return None;
        }
        queue.held = true;
        drop(queue);
        Some(FairMutexGuard {
            lock: self,
            guard: Some(self.value.lock()),
        })
    }

    pub(crate) fn lock(&self) -> FairMutexGuard<'_, T> {
        let mut queue = self.queue.lock();
        if !queue.held && queue.waiters.is_empty() {
            queue.held = true;
            drop(queue);
            return FairMutexGuard {
                lock: self,
                guard: Some(self.value.lock()),
            };
        }
        let ticket = queue.next_ticket;
        queue.next_ticket = queue.next_ticket.wrapping_add(1);
        queue.waiters.push_back(ticket);
        drop(queue);

        let mut reservation = TicketGuard {
            queue: &self.queue,
            ready: &self.ready,
            ticket: Some(ticket),
        };
        let mut queue = self.queue.lock();
        loop {
            if !queue.held && queue.waiters.front() == Some(&ticket) {
                queue.waiters.pop_front();
                queue.held = true;
                reservation.ticket = None;
                drop(queue);
                return FairMutexGuard {
                    lock: self,
                    guard: Some(self.value.lock()),
                };
            }
            self.ready.wait(&mut queue);
        }
    }

    /// Acquire in strict FIFO order while periodically polling `check_cancelled`
    /// without relinquishing the caller's queue position.
    pub(crate) fn lock_while<E>(
        &self,
        mut check_cancelled: impl FnMut() -> std::result::Result<(), E>,
    ) -> std::result::Result<FairMutexGuard<'_, T>, E> {
        check_cancelled()?;
        let ticket = {
            let mut queue = self.queue.lock();
            if !queue.held && queue.waiters.is_empty() {
                queue.held = true;
                drop(queue);
                let guard = FairMutexGuard {
                    lock: self,
                    guard: Some(self.value.lock()),
                };
                check_cancelled()?;
                return Ok(guard);
            }
            let ticket = queue.next_ticket;
            queue.next_ticket = queue.next_ticket.wrapping_add(1);
            queue.waiters.push_back(ticket);
            ticket
        };
        let mut reservation = TicketGuard {
            queue: &self.queue,
            ready: &self.ready,
            ticket: Some(ticket),
        };
        loop {
            {
                let mut queue = self.queue.lock();
                if !queue.held && queue.waiters.front() == Some(&ticket) {
                    queue.waiters.pop_front();
                    queue.held = true;
                    reservation.ticket = None;
                    drop(queue);
                    let guard = FairMutexGuard {
                        lock: self,
                        guard: Some(self.value.lock()),
                    };
                    check_cancelled()?;
                    return Ok(guard);
                }
                self.ready.wait_for(&mut queue, LOCK_POLL_INTERVAL);
            }
            check_cancelled()?;
        }
    }
}

/// Lock a pooled model in FIFO order, giving up when the current `WorkControl` stops.
pub(crate) fn model_lock<T>(mutex: &FairMutex<T>) -> Result<FairMutexGuard<'_, T>> {
    Ok(mutex.lock_while(codesage_protocol::work::checkpoint)?)
}

/// Pooled embedding model interface used by [`run_encoded_plan_fairly`] and
/// [`SharedEmbedder`] so concurrent callers share one model fairly per batch.
pub(crate) trait EncodedBatchModel {
    fn planner(&self) -> BatchPlanner;
    fn planner_with_limit(&self, batch_size: NonZeroUsize) -> BatchPlanner;
    fn embed_encoded_batch(
        &mut self,
        encodings: &[&Encoding],
        stats: &mut EmbedStats,
    ) -> Result<Vec<Vec<f32>>>;
}

impl EncodedBatchModel for Embedder {
    fn planner(&self) -> BatchPlanner {
        Embedder::planner(self)
    }

    fn planner_with_limit(&self, batch_size: NonZeroUsize) -> BatchPlanner {
        Embedder::planner_with_limit(self, batch_size)
    }

    fn embed_encoded_batch(
        &mut self,
        encodings: &[&Encoding],
        stats: &mut EmbedStats,
    ) -> Result<Vec<Vec<f32>>> {
        Embedder::embed_encoded_batch(self, encodings, stats)
    }
}

/// Fair per-batch scheduler for a pre-tokenized [`BatchPlan`], avoiding both
/// re-tokenization and holding the model lock across tokenization.
pub(crate) fn run_encoded_plan_fairly<M: EncodedBatchModel>(
    model: &FairMutex<M>,
    plan: &BatchPlan,
    stats: &mut EmbedStats,
    lock_wait: &mut Duration,
) -> Result<Vec<Vec<f32>>> {
    plan.run_encoded(stats, |batch, stats| {
        let waiting = Instant::now();
        let mut guard = model_lock(model)?;
        *lock_wait += waiting.elapsed();
        guard.embed_encoded_batch(batch, stats)
    })
}

/// A pooled embedder that is locked only while an internal batch runs, so a
/// watcher pass does not hold it across file reads, tokenization, and DB writes.
pub(crate) struct SharedEmbedder<M = Embedder> {
    model: Arc<FairMutex<M>>,
    batch_size: Option<NonZeroUsize>,
    /// Artifact digest captured when the resident session loaded, so an in-place
    /// file replacement on disk cannot masquerade as the loaded session.
    loaded_artifact_digest: Option<String>,
}

impl<M> SharedEmbedder<M> {
    #[cfg(test)]
    pub(crate) fn new(model: Arc<FairMutex<M>>, batch_size: Option<NonZeroUsize>) -> Self {
        Self {
            model,
            batch_size,
            loaded_artifact_digest: None,
        }
    }

    pub(crate) fn with_loaded_artifact_digest(
        model: Arc<FairMutex<M>>,
        batch_size: Option<NonZeroUsize>,
        loaded_artifact_digest: String,
    ) -> Self {
        Self {
            model,
            batch_size,
            loaded_artifact_digest: Some(loaded_artifact_digest),
        }
    }
}

impl<M: EncodedBatchModel + TextEmbedder> TextEmbedder for SharedEmbedder<M> {
    fn bind_fingerprint(&mut self, expected: &SemanticFingerprint) -> Result<()> {
        let Some(loaded_digest) = self
            .loaded_artifact_digest
            .as_deref()
            .filter(|digest| !digest.is_empty())
        else {
            anyhow::bail!(
                "shared embedding session is missing its load-time artifact digest; \
                 reload the session before indexing"
            );
        };
        anyhow::ensure!(
            expected.artifact_digest() == loaded_digest,
            "the cached embedding session loaded artifacts with digest {loaded_digest} \
             but this pass fingerprints {:?}; reload the session before indexing",
            expected.artifact_digest()
        );
        TextEmbedder::bind_fingerprint(&mut *self.model.lock(), expected)
    }

    fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let planner = {
            let guard = self.model.lock();
            match self.batch_size {
                Some(limit) => guard.planner_with_limit(limit),
                None => guard.planner(),
            }
        };
        let plan = planner.plan(texts)?;
        let mut lock_wait = Duration::ZERO;
        run_encoded_plan_fairly(
            &self.model,
            &plan,
            &mut EmbedStats::default(),
            &mut lock_wait,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use codesage_embed::model::Tokenizer;
    use std::sync::mpsc;

    fn test_word_tokenizer() -> Arc<Tokenizer> {
        Arc::new(
            Tokenizer::from_bytes(
                br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"a":1,"b":2,"c":3,"d":4},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#,
            )
            .unwrap(),
        )
    }

    struct FakeEncodedModel {
        tokenizer: Arc<Tokenizer>,
        dim: usize,
        default_batch_size: NonZeroUsize,
        batch_delay: Duration,
        started_tx: Option<mpsc::SyncSender<()>>,
        wait_for_contender: Option<mpsc::Receiver<()>>,
        /// First token ID of each batch's leading item, paired with batch row count.
        log: Vec<(u32, usize)>,
    }

    impl FakeEncodedModel {
        fn new(default_batch_size: usize, batch_delay: Duration) -> Self {
            Self {
                tokenizer: test_word_tokenizer(),
                dim: 384,
                default_batch_size: NonZeroUsize::new(default_batch_size).unwrap(),
                batch_delay,
                started_tx: None,
                wait_for_contender: None,
                log: Vec::new(),
            }
        }
    }

    impl EncodedBatchModel for FakeEncodedModel {
        fn planner(&self) -> BatchPlanner {
            BatchPlanner::for_dim(
                Arc::clone(&self.tokenizer),
                self.dim,
                self.default_batch_size,
            )
        }

        fn planner_with_limit(&self, batch_size: NonZeroUsize) -> BatchPlanner {
            BatchPlanner::for_dim(Arc::clone(&self.tokenizer), self.dim, batch_size)
        }

        fn embed_encoded_batch(
            &mut self,
            encodings: &[&Encoding],
            stats: &mut EmbedStats,
        ) -> Result<Vec<Vec<f32>>> {
            let tag = encodings
                .first()
                .and_then(|enc| enc.get_ids().first().copied())
                .unwrap_or(0);
            self.log.push((tag, encodings.len()));
            if let Some(tx) = self.started_tx.take() {
                let _ = tx.try_send(());
            }
            if let Some(rx) = self.wait_for_contender.take() {
                rx.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            if !self.batch_delay.is_zero() {
                std::thread::sleep(self.batch_delay);
            }
            let out: Vec<Vec<f32>> = encodings
                .iter()
                .map(|enc| {
                    stats.tokens += enc.len();
                    let first_id = enc.get_ids().first().copied().unwrap_or(0) as f32;
                    vec![first_id, enc.len() as f32]
                })
                .collect();
            Ok(out)
        }
    }

    impl TextEmbedder for FakeEncodedModel {
        fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            let plan = self.planner().plan(texts)?;
            plan.run_encoded(&mut EmbedStats::default(), |batch, stats| {
                self.embed_encoded_batch(batch, stats)
            })
        }
    }

    #[test]
    fn run_encoded_plan_fairly_interleaves_concurrent_callers_and_preserves_order() {
        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let (contender_tx, contender_rx) = mpsc::sync_channel(1);
        let mut fake = FakeEncodedModel::new(1, Duration::from_millis(60));
        fake.started_tx = Some(started_tx);
        fake.wait_for_contender = Some(contender_rx);
        let tokenizer = Arc::clone(&fake.tokenizer);
        let model = Arc::new(FairMutex::new(fake));

        // Unsorted lengths force BatchPlan to execute in descending-footprint
        // order (3, 2, 1 and 4, 2, 1), proving input order is restored.
        let first_texts = ["a", "a a a", "a a"];
        let second_texts = ["b b", "b", "b b b b"];
        let first_plan =
            BatchPlanner::for_dim(Arc::clone(&tokenizer), 384, NonZeroUsize::new(1).unwrap())
                .plan(&first_texts)
                .unwrap();
        let second_plan =
            BatchPlanner::for_dim(Arc::clone(&tokenizer), 384, NonZeroUsize::new(1).unwrap())
                .plan(&second_texts)
                .unwrap();

        let first_model = Arc::clone(&model);
        let first = std::thread::spawn(move || {
            let mut stats = EmbedStats::default();
            let mut lock_wait = Duration::ZERO;
            let out =
                run_encoded_plan_fairly(&first_model, &first_plan, &mut stats, &mut lock_wait)
                    .unwrap();
            (out, stats, lock_wait)
        });

        let second_model = Arc::clone(&model);
        let second = std::thread::spawn(move || {
            // Wait until `first` holds the lock in batch 1, then signal right
            // before entering `run_encoded_plan_fairly` so thread-spawn delay
            // under heavy host load cannot let `first` finish uncontended.
            started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            contender_tx.send(()).unwrap();
            let mut stats = EmbedStats::default();
            let mut lock_wait = Duration::ZERO;
            let out =
                run_encoded_plan_fairly(&second_model, &second_plan, &mut stats, &mut lock_wait)
                    .unwrap();
            (out, stats, lock_wait)
        });

        let (first_out, first_stats, _) = first.join().unwrap();
        let (second_out, second_stats, second_wait) = second.join().unwrap();

        assert_eq!(
            first_out,
            vec![vec![1.0, 1.0], vec![1.0, 3.0], vec![1.0, 2.0]],
            "first caller output must preserve input order"
        );
        assert_eq!(
            second_out,
            vec![vec![2.0, 2.0], vec![2.0, 1.0], vec![2.0, 4.0]],
            "second caller output must preserve input order"
        );
        assert_eq!(
            (
                first_stats.planned_batches,
                first_stats.completed_batches,
                first_stats.tokens
            ),
            (3, 3, 6)
        );
        assert_eq!(
            (
                second_stats.planned_batches,
                second_stats.completed_batches,
                second_stats.tokens
            ),
            (3, 3, 7)
        );
        assert!(
            second_wait > Duration::ZERO,
            "second caller should record lock contention while first holds batch 1"
        );

        let log = model.lock().log.clone();
        assert_eq!(
            log.len(),
            6,
            "both callers must run 3 batches each: {log:?}"
        );
        let second_starts = log.iter().position(|&(tag, _)| tag == 2).unwrap();
        let first_ends = log.iter().rposition(|&(tag, _)| tag == 1).unwrap();
        assert!(
            second_starts < first_ends,
            "waiting caller must acquire a batch before the first finishes: {log:?}"
        );
    }

    #[test]
    fn shared_embedder_honors_per_project_planner_with_limit_override() {
        let model = Arc::new(FairMutex::new(FakeEncodedModel::new(8, Duration::ZERO)));
        let texts = ["a", "b b", "c c c", "d", "a a a a"];

        let mut capped = SharedEmbedder::new(Arc::clone(&model), NonZeroUsize::new(2));
        let capped_out = capped.embed_batch(&texts).unwrap();
        assert_eq!(
            capped_out,
            vec![
                vec![1.0, 1.0],
                vec![2.0, 2.0],
                vec![3.0, 3.0],
                vec![4.0, 1.0],
                vec![1.0, 4.0],
            ]
        );
        let capped_sizes: Vec<usize> = model.lock().log.drain(..).map(|(_, size)| size).collect();
        assert_eq!(
            capped_sizes,
            vec![2, 2, 1],
            "Some(2) override must cap every internal batch at 2 rows"
        );

        let mut default_caller = SharedEmbedder::new(Arc::clone(&model), None);
        let default_out = default_caller.embed_batch(&texts).unwrap();
        assert_eq!(default_out, capped_out);
        let default_sizes: Vec<usize> = model.lock().log.drain(..).map(|(_, size)| size).collect();
        assert_eq!(
            default_sizes,
            vec![5],
            "None must use the shared model's default batch cap (8)"
        );

        let mut mid = SharedEmbedder::new(Arc::clone(&model), NonZeroUsize::new(3));
        let mid_out = mid.embed_batch(&texts).unwrap();
        assert_eq!(mid_out, capped_out);
        let mid_sizes: Vec<usize> = model.lock().log.drain(..).map(|(_, size)| size).collect();
        assert_eq!(
            mid_sizes,
            vec![3, 2],
            "distinct projects sharing one session must each apply their own limit"
        );
    }

    #[test]
    fn model_lock_keeps_fifo_turn_across_multiple_poll_intervals_and_cancellation() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let lock = Arc::new(FairMutex::new(Vec::<u32>::new()));
        let holder_released = Arc::new(AtomicBool::new(false));
        let cancel_first = Arc::new(AtomicBool::new(false));

        let (w1_polled_tx, w1_polled_rx) = mpsc::sync_channel(1);
        let (w2_polled_tx, w2_polled_rx) = mpsc::sync_channel(1);
        let (w3_polled_tx, w3_polled_rx) = mpsc::sync_channel(1);

        let holder_guard = lock.lock();

        // Waiter 1 queues first and must complete 3 full timed 25ms waits (skipping the
        // pre-enqueue initial check) before signalling ready for cancellation.
        let lock1 = Arc::clone(&lock);
        let cancel1 = Arc::clone(&cancel_first);
        let released1 = Arc::clone(&holder_released);
        let waiter1 = std::thread::spawn(move || {
            let mut saw_initial = false;
            let mut completed_waits = 0usize;
            lock1
                .lock_while(|| {
                    if !saw_initial {
                        saw_initial = true;
                    } else if !released1.load(Ordering::SeqCst) {
                        completed_waits += 1;
                        if completed_waits == 3 {
                            let _ = w1_polled_tx.try_send(());
                        }
                    }
                    if cancel1.load(Ordering::SeqCst) {
                        anyhow::bail!("cancelled");
                    }
                    Ok(())
                })
                .map(|_| ())
        });
        w1_polled_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        // Waiter 2 queues behind waiter 1 and must complete 3 timed waits while blocked.
        let lock2 = Arc::clone(&lock);
        let released2 = Arc::clone(&holder_released);
        let waiter2 = std::thread::spawn(move || {
            let mut saw_initial = false;
            let mut completed_waits = 0usize;
            let mut guard = lock2
                .lock_while(|| {
                    if !saw_initial {
                        saw_initial = true;
                    } else if !released2.load(Ordering::SeqCst) {
                        completed_waits += 1;
                        if completed_waits == 3 {
                            let _ = w2_polled_tx.try_send(());
                        }
                    }
                    Ok::<(), anyhow::Error>(())
                })
                .unwrap();
            guard.push(2);
            completed_waits
        });
        w2_polled_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        // Waiter 3 queues behind waiter 2 and also completes 3 timed waits while blocked.
        let lock3 = Arc::clone(&lock);
        let released3 = Arc::clone(&holder_released);
        let waiter3 = std::thread::spawn(move || {
            let mut saw_initial = false;
            let mut completed_waits = 0usize;
            let mut guard = lock3
                .lock_while(|| {
                    if !saw_initial {
                        saw_initial = true;
                    } else if !released3.load(Ordering::SeqCst) {
                        completed_waits += 1;
                        if completed_waits == 3 {
                            let _ = w3_polled_tx.try_send(());
                        }
                    }
                    Ok::<(), anyhow::Error>(())
                })
                .unwrap();
            guard.push(3);
            completed_waits
        });
        w3_polled_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        // Cancel waiter 1 while holder is still held, ensuring its ticket is cleanly evicted.
        cancel_first.store(true, Ordering::SeqCst);
        assert!(waiter1.join().unwrap().is_err());

        // Release holder and immediately attempt a bounded reacquisition; both surviving waiters
        // must execute ahead of holder in strict FIFO order (2, 3, 99), and a stranded ticket
        // fails the test promptly instead of hanging.
        holder_released.store(true, Ordering::SeqCst);
        drop(holder_guard);
        {
            let deadline = Instant::now() + Duration::from_secs(2);
            let mut guard = lock
                .lock_while(|| {
                    anyhow::ensure!(
                        Instant::now() < deadline,
                        "holder reacquisition timed out (stranded FIFO ticket)"
                    );
                    Ok(())
                })
                .expect("holder reacquisition must succeed once surviving waiters finish");
            guard.push(99);
        }

        let w2_waits = waiter2.join().unwrap();
        let w3_waits = waiter3.join().unwrap();
        assert!(w2_waits >= 3, "waiter 2 completed_waits={w2_waits}");
        assert!(w3_waits >= 3, "waiter 3 completed_waits={w3_waits}");
        assert_eq!(
            *lock.lock(),
            vec![2, 3, 99],
            "surviving waiters must acquire in strict FIFO order ahead of holder reacquisition"
        );
    }

    #[test]
    fn shared_embedder_rejects_fingerprint_when_loaded_artifact_digest_differs() {
        let model = Arc::new(FairMutex::new(FakeEncodedModel::new(4, Duration::ZERO)));
        let cfg = codesage_embed::config::EmbeddingConfig::default();
        let loaded = SemanticFingerprint::with_artifact_digest(&cfg, 4, "digest-v1");
        let replaced = SemanticFingerprint::with_artifact_digest(&cfg, 4, "digest-v2");

        let mut emb = SharedEmbedder::with_loaded_artifact_digest(
            Arc::clone(&model),
            None,
            loaded.artifact_digest().to_string(),
        );
        emb.bind_fingerprint(&loaded)
            .expect("matching loaded digest must bind");
        let err = emb
            .bind_fingerprint(&replaced)
            .expect_err("in-place replaced digest must be rejected");
        assert!(
            err.to_string().contains("digest-v1") && err.to_string().contains("digest-v2"),
            "{err:#}"
        );

        let mut missing = SharedEmbedder::new(Arc::clone(&model), None);
        let missing_err = missing
            .bind_fingerprint(&loaded)
            .expect_err("binding without a load-time digest must fail closed");
        assert!(
            missing_err
                .to_string()
                .contains("missing its load-time artifact digest"),
            "{missing_err:#}"
        );

        let mut empty =
            SharedEmbedder::with_loaded_artifact_digest(Arc::clone(&model), None, String::new());
        let empty_err = empty
            .bind_fingerprint(&loaded)
            .expect_err("binding with an empty load-time digest must fail closed");
        assert!(
            empty_err
                .to_string()
                .contains("missing its load-time artifact digest"),
            "{empty_err:#}"
        );
    }
}
