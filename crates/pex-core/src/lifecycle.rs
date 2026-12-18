use crate::Result;
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use tokio::sync::Notify;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    Unloaded,
    Loading,
    Active { leases: usize },
    IdleCountdown,
    Unloading,
}

impl std::fmt::Display for ModelState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unloaded => write!(f, "unloaded"),
            Self::Loading => write!(f, "loading"),
            Self::Active { leases } => write!(f, "active ({leases} leases)"),
            Self::IdleCountdown => write!(f, "idle_countdown"),
            Self::Unloading => write!(f, "unloading"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LifecycleSnapshot {
    pub loaded_model: Option<String>,
    pub state: ModelState,
    pub idle_remaining_secs: Option<u64>,
    pub worker_pid: Option<u32>,
}

impl LifecycleSnapshot {
    /// Seconds left before the idle worker is offloaded.
    /// `None` unless the model is in its idle countdown.
    pub fn unload_in_secs(&self) -> Option<u64> {
        self.idle_remaining_secs
    }
}

pub trait ModelBackendLifecycle: Send + Sync + 'static {
    fn load_model<'a>(
        &'a self,
        model_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<u32>>> + Send + 'a>>;

    fn unload_model<'a>(&'a self) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>>;
}

fn duration_to_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

struct InnerState {
    loaded_model: Option<String>,
    state: ModelState,
    leases: usize,
    idle_deadline: Option<Instant>,
    worker_pid: Option<u32>,
    /// Bumped whenever the loaded model is torn down (`unload_immediately`,
    /// idle unload, load failure). A lease carries the generation it was
    /// acquired under and only decrements the count if it still matches,
    /// so a stale lease dropped after a reload cannot decrement the new
    /// lease's count.
    generation: u64,
}

pub struct ModelLifecycleManager<B: ModelBackendLifecycle> {
    backend: Arc<B>,
    /// Idle timeout in milliseconds; updatable at runtime via
    /// `set_idle_timeout` (milliseconds preserve sub-second test timeouts).
    idle_timeout_ms: AtomicU64,
    inner: Arc<Mutex<InnerState>>,
    notify: Arc<Notify>,
}

pub struct SynthesisLease<B: ModelBackendLifecycle> {
    manager: Arc<ModelLifecycleManager<B>>,
    generation: u64,
    released: bool,
}

impl<B: ModelBackendLifecycle> ModelLifecycleManager<B> {
    pub fn new(backend: Arc<B>, idle_timeout: Duration) -> Arc<Self> {
        let mgr = Arc::new(Self {
            backend,
            idle_timeout_ms: AtomicU64::new(duration_to_millis(idle_timeout)),
            inner: Arc::new(Mutex::new(InnerState {
                loaded_model: None,
                state: ModelState::Unloaded,
                leases: 0,
                idle_deadline: None,
                worker_pid: None,
                generation: 0,
            })),
            notify: Arc::new(Notify::new()),
        });
        Self::spawn_reaper(Arc::clone(&mgr));
        mgr
    }

    /// Current idle timeout applied to the next lease release.
    pub fn idle_timeout(&self) -> Duration {
        Duration::from_millis(self.idle_timeout_ms.load(Ordering::Relaxed))
    }

    /// Update the idle timeout for future lease releases (hot reload).
    /// An already-running idle countdown keeps its existing deadline.
    pub fn set_idle_timeout(&self, timeout: Duration) {
        self.idle_timeout_ms
            .store(duration_to_millis(timeout), Ordering::Relaxed);
    }

    /// Lock the state with a `std` mutex. Every critical section here is
    /// short and never held across an `.await`, which is what makes the
    /// synchronous release in `SynthesisLease::drop` possible. Poison is
    /// recovered rather than panicked on so that `Drop` can never panic.
    fn lock_inner(&self) -> MutexGuard<'_, InnerState> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn spawn_reaper(self_arc: Arc<Self>) {
        tokio::spawn(async move {
            loop {
                let maybe_sleep = {
                    let guard = self_arc.lock_inner();
                    match (&guard.state, guard.idle_deadline) {
                        (ModelState::IdleCountdown, Some(deadline)) => {
                            let now = Instant::now();
                            if deadline <= now {
                                Some(Duration::ZERO)
                            } else {
                                Some(deadline - now)
                            }
                        }
                        _ => None,
                    }
                };

                match maybe_sleep {
                    Some(dur) if dur.is_zero() => {
                        let _ = self_arc.unload_if_idle().await;
                    }
                    Some(dur) => {
                        tokio::select! {
                            _ = tokio::time::sleep(dur) => {
                                let _ = self_arc.unload_if_idle().await;
                            }
                            _ = self_arc.notify.notified() => {}
                        }
                    }
                    None => {
                        self_arc.notify.notified().await;
                    }
                }
            }
        });
    }

    pub async fn acquire_lease(self: &Arc<Self>, model_id: &str) -> Result<SynthesisLease<B>> {
        loop {
            // Register wakeup interest BEFORE taking the lock: a
            // `notify_waiters` fired between dropping the lock and creating
            // the `notified()` future would otherwise be lost and this
            // waiter could sleep until some unrelated future event.
            let notified = self.notify.notified();
            tokio::pin!(notified);
            let _ = notified.as_mut().enable();
            enum Action {
                Ready { generation: u64 },
                NeedLoad { unload_first: bool, generation: u64 },
                Wait,
            }

            let action = {
                let mut g = self.lock_inner();
                match (&g.state, g.loaded_model.as_deref()) {
                    (ModelState::Loading | ModelState::Unloading, _) => Action::Wait,
                    (ModelState::Active { .. } | ModelState::IdleCountdown, Some(cur))
                        if cur == model_id =>
                    {
                        g.leases += 1;
                        g.state = ModelState::Active { leases: g.leases };
                        g.idle_deadline = None;
                        Action::Ready {
                            generation: g.generation,
                        }
                    }
                    (ModelState::Active { .. }, Some(_)) => {
                        // Different model currently active; wait for its synthesis burst to release.
                        Action::Wait
                    }
                    (ModelState::IdleCountdown, Some(_)) => {
                        g.state = ModelState::Loading;
                        g.idle_deadline = None;
                        Action::NeedLoad {
                            unload_first: true,
                            generation: g.generation,
                        }
                    }
                    (ModelState::Unloaded, _) => {
                        g.state = ModelState::Loading;
                        g.idle_deadline = None;
                        Action::NeedLoad {
                            unload_first: false,
                            generation: g.generation,
                        }
                    }
                    _ => Action::Wait,
                }
            };

            match action {
                Action::Ready { generation } => {
                    self.notify.notify_waiters();
                    return Ok(SynthesisLease {
                        manager: Arc::clone(self),
                        generation,
                        released: false,
                    });
                }
                Action::Wait => {
                    notified.await;
                }
                Action::NeedLoad {
                    unload_first,
                    generation,
                } => {
                    if unload_first {
                        let _ = self.backend.unload_model().await;
                    }
                    match self.backend.load_model(model_id).await {
                        Ok(pid) => {
                            // The guard lives only inside this block; any
                            // await (the superseded unload below) happens
                            // after it has been dropped, keeping this future
                            // Send (std MutexGuard is not Send).
                            enum LoadOutcome {
                                Loaded(u64),
                                Superseded,
                            }
                            let outcome = {
                                let mut g = self.lock_inner();
                                if g.generation != generation
                                    || !matches!(g.state, ModelState::Loading)
                                {
                                    // Superseded by an unload while loading;
                                    // this load's result must not resurrect
                                    // the model.
                                    LoadOutcome::Superseded
                                } else {
                                    g.loaded_model = Some(model_id.to_string());
                                    g.worker_pid = pid;
                                    g.leases = 1;
                                    g.state = ModelState::Active { leases: 1 };
                                    g.idle_deadline = None;
                                    LoadOutcome::Loaded(g.generation)
                                }
                            };
                            match outcome {
                                LoadOutcome::Superseded => {
                                    let _ = self.backend.unload_model().await;
                                    continue;
                                }
                                LoadOutcome::Loaded(gen_now) => {
                                    self.notify.notify_waiters();
                                    return Ok(SynthesisLease {
                                        manager: Arc::clone(self),
                                        generation: gen_now,
                                        released: false,
                                    });
                                }
                            }
                        }
                        Err(e) => {
                            let mut g = self.lock_inner();
                            if g.generation == generation {
                                // Invalidate any lease minted against the
                                // failed load's generation.
                                g.generation = g.generation.wrapping_add(1);
                                g.loaded_model = None;
                                g.worker_pid = None;
                                g.leases = 0;
                                g.state = ModelState::Unloaded;
                                g.idle_deadline = None;
                            }
                            self.notify.notify_waiters();
                            return Err(e);
                        }
                    }
                }
            }
        }
    }

    /// Synchronously release one lease. A lease from a superseded generation
    /// (the model was unloaded and possibly reloaded since it was minted)
    /// is a no-op: it must not decrement the new generation's count or
    /// start an idle countdown under active synthesis.
    fn release_lease(&self, generation: u64) {
        let mut g = self.lock_inner();
        if generation != g.generation {
            return;
        }
        if g.leases > 0 {
            g.leases -= 1;
        }
        if g.leases == 0 && g.loaded_model.is_some() && matches!(g.state, ModelState::Active { .. })
        {
            g.state = ModelState::IdleCountdown;
            g.idle_deadline = Some(Instant::now() + self.idle_timeout());
            self.notify.notify_waiters();
        } else if g.leases > 0 {
            g.state = ModelState::Active { leases: g.leases };
        }
    }

    async fn unload_if_idle(&self) -> Result<()> {
        let should_unload = {
            let mut g = self.lock_inner();
            if matches!(g.state, ModelState::IdleCountdown)
                && g.leases == 0
                && g.idle_deadline
                    .map(|d| d <= Instant::now())
                    .unwrap_or(false)
            {
                g.generation = g.generation.wrapping_add(1);
                g.state = ModelState::Unloading;
                true
            } else {
                false
            }
        };
        if !should_unload {
            return Ok(());
        }
        let res = self.backend.unload_model().await;
        trim_linux_heap();
        let mut g = self.lock_inner();
        g.loaded_model = None;
        g.worker_pid = None;
        g.idle_deadline = None;
        g.state = ModelState::Unloaded;
        self.notify.notify_waiters();
        res
    }

    pub async fn force_unload(&self) -> Result<()> {
        self.unload_immediately().await
    }

    /// Drop the worker right now, without waiting for the idle countdown.
    /// Any outstanding leases are cancelled; callers must stop synthesizing first
    /// so no new lease is acquired while the worker goes away.
    pub async fn unload_now(&self) -> Result<()> {
        self.unload_immediately().await
    }

    /// Seconds left before the idle worker is offloaded. Read-only: polling a
    /// countdown must never extend the lease.
    pub async fn idle_remaining_secs(&self) -> Option<u64> {
        let g = self.lock_inner();
        match (&g.state, g.idle_deadline) {
            (ModelState::IdleCountdown, Some(d)) => {
                Some(d.saturating_duration_since(Instant::now()).as_secs())
            }
            _ => None,
        }
    }

    async fn unload_immediately(&self) -> Result<()> {
        {
            let mut g = self.lock_inner();
            if matches!(g.state, ModelState::Unloaded) {
                return Ok(());
            }
            // Bump up front: outstanding leases are stale from this moment,
            // so a lease dropped while the backend unload is still running
            // cannot touch the state either.
            g.generation = g.generation.wrapping_add(1);
            g.leases = 0;
            g.state = ModelState::Unloading;
            g.idle_deadline = None;
        }
        let res = self.backend.unload_model().await;
        trim_linux_heap();
        let mut g = self.lock_inner();
        g.loaded_model = None;
        g.worker_pid = None;
        g.state = ModelState::Unloaded;
        self.notify.notify_waiters();
        res
    }

    /// Read-only status snapshot. This never touches `idle_deadline`, so status
    /// polling cannot keep an idle worker alive.
    pub async fn snapshot(&self) -> LifecycleSnapshot {
        let g = self.lock_inner();
        let idle_remaining_secs = match (&g.state, g.idle_deadline) {
            (ModelState::IdleCountdown, Some(d)) => {
                Some(d.saturating_duration_since(Instant::now()).as_secs())
            }
            _ => None,
        };
        LifecycleSnapshot {
            loaded_model: g.loaded_model.clone(),
            state: g.state.clone(),
            idle_remaining_secs,
            worker_pid: g.worker_pid,
        }
    }
}

impl<B: ModelBackendLifecycle> Drop for SynthesisLease<B> {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        // Synchronous release: spawning an async release here would lose it
        // entirely when no runtime handle is current, and could land after
        // a reload (the generation check in `release_lease` guards the
        // latter, but releasing inline removes the race altogether).
        self.manager.release_lease(self.generation);
    }
}

#[cfg(target_os = "linux")]
pub fn trim_linux_heap() {
    // Encourage glibc ptmalloc2 to return freed pages to the OS after model unload.
    unsafe {
        // SAFETY: malloc_trim(0) is a plain glibc call with no pointer
        // arguments; it only asks the allocator to return free pages.
        libc::malloc_trim(0);
    }
}

#[cfg(not(target_os = "linux"))]
pub fn trim_linux_heap() {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FakeBackend {
        loads: AtomicUsize,
        unloads: AtomicUsize,
    }

    impl ModelBackendLifecycle for FakeBackend {
        fn load_model<'a>(
            &'a self,
            _model_id: &'a str,
        ) -> Pin<Box<dyn Future<Output = Result<Option<u32>>> + Send + 'a>> {
            Box::pin(async move {
                self.loads.fetch_add(1, Ordering::SeqCst);
                Ok(Some(4242))
            })
        }

        fn unload_model<'a>(&'a self) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
            Box::pin(async move {
                self.unloads.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        }
    }

    #[tokio::test]
    async fn offloads_model_automatically_after_idle_timeout() {
        let backend = Arc::new(FakeBackend {
            loads: AtomicUsize::new(0),
            unloads: AtomicUsize::new(0),
        });
        let mgr = ModelLifecycleManager::new(Arc::clone(&backend), Duration::from_millis(60));

        {
            let _lease = mgr.acquire_lease("kokoro-82m-int8").await.unwrap();
            let snap = mgr.snapshot().await;
            assert_eq!(snap.loaded_model.as_deref(), Some("kokoro-82m-int8"));
            assert_eq!(snap.state, ModelState::Active { leases: 1 });
        }

        tokio::time::sleep(Duration::from_millis(140)).await;
        let snap = mgr.snapshot().await;
        assert_eq!(snap.state, ModelState::Unloaded);
        assert_eq!(snap.loaded_model, None);
        assert_eq!(backend.loads.load(Ordering::SeqCst), 1);
        assert_eq!(backend.unloads.load(Ordering::SeqCst), 1);
    }

    fn fake_backend() -> Arc<FakeBackend> {
        Arc::new(FakeBackend {
            loads: AtomicUsize::new(0),
            unloads: AtomicUsize::new(0),
        })
    }

    #[tokio::test]
    async fn status_polling_never_extends_the_idle_lease() {
        let backend = fake_backend();
        let mgr = ModelLifecycleManager::new(Arc::clone(&backend), Duration::from_millis(600));
        let lease = mgr.acquire_lease("kokoro-82m-int8").await.unwrap();
        drop(lease);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(mgr.snapshot().await.state, ModelState::IdleCountdown);

        // A UI status loop polls every few ms; none of these reads may push the
        // idle deadline back.
        for _ in 0..20 {
            let _ = mgr.snapshot().await;
            let _ = mgr.idle_remaining_secs().await;
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // 200ms of polling + 500ms of quiet still exceeds the 600ms lease.
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(mgr.snapshot().await.state, ModelState::Unloaded);
        assert_eq!(backend.unloads.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn unload_in_secs_counts_down_without_being_refreshed() {
        let backend = fake_backend();
        let mgr = ModelLifecycleManager::new(Arc::clone(&backend), Duration::from_millis(1500));
        let lease = mgr.acquire_lease("kokoro-82m-int8").await.unwrap();
        drop(lease);
        tokio::time::sleep(Duration::from_millis(20)).await;

        let first = mgr.snapshot().await;
        assert_eq!(first.state, ModelState::IdleCountdown);
        assert_eq!(first.unload_in_secs(), Some(1));

        tokio::time::sleep(Duration::from_millis(900)).await;
        let later = mgr.snapshot().await;
        assert_eq!(later.unload_in_secs(), Some(0));
        assert_eq!(backend.unloads.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn set_idle_timeout_applies_to_next_release() {
        let backend = fake_backend();
        // Start with a long timeout, then hot-shrink it before release.
        let mgr = ModelLifecycleManager::new(Arc::clone(&backend), Duration::from_secs(60));
        assert_eq!(mgr.idle_timeout(), Duration::from_secs(60));
        mgr.set_idle_timeout(Duration::from_millis(60));
        assert_eq!(mgr.idle_timeout(), Duration::from_millis(60));
        let lease = mgr.acquire_lease("kokoro-82m-int8").await.unwrap();
        drop(lease);
        tokio::time::sleep(Duration::from_millis(140)).await;
        assert_eq!(mgr.snapshot().await.state, ModelState::Unloaded);
        assert_eq!(backend.unloads.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn unload_now_drops_the_worker_without_waiting() {
        let backend = fake_backend();
        let mgr = ModelLifecycleManager::new(Arc::clone(&backend), Duration::from_secs(60));
        let lease = mgr.acquire_lease("kokoro-82m-int8").await.unwrap();
        drop(lease);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(mgr.snapshot().await.state, ModelState::IdleCountdown);

        mgr.unload_now().await.unwrap();
        let snap = mgr.snapshot().await;
        assert_eq!(snap.state, ModelState::Unloaded);
        assert_eq!(snap.loaded_model, None);
        assert_eq!(snap.worker_pid, None);
        assert_eq!(mgr.idle_remaining_secs().await, None);
        assert_eq!(backend.unloads.load(Ordering::SeqCst), 1);

        // Unloading an already-unloaded model is a no-op.
        mgr.unload_now().await.unwrap();
        assert_eq!(backend.unloads.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn stale_lease_drop_does_not_decrement_new_lease_after_unload_now() {
        let backend = fake_backend();
        let mgr = ModelLifecycleManager::new(Arc::clone(&backend), Duration::from_secs(60));

        let stale = mgr.acquire_lease("kokoro-82m-int8").await.unwrap();
        mgr.unload_now().await.unwrap();
        assert_eq!(mgr.snapshot().await.state, ModelState::Unloaded);

        // Reacquire: a new lease under a new generation.
        let current = mgr.acquire_lease("kokoro-82m-int8").await.unwrap();
        assert_eq!(mgr.snapshot().await.state, ModelState::Active { leases: 1 });

        // Dropping the pre-unload lease must not decrement the new lease's
        // count or start an idle countdown under active synthesis.
        drop(stale);
        let snap = mgr.snapshot().await;
        assert_eq!(snap.state, ModelState::Active { leases: 1 });
        assert_eq!(snap.loaded_model.as_deref(), Some("kokoro-82m-int8"));
        assert_eq!(mgr.idle_remaining_secs().await, None);

        // The current lease still releases normally.
        drop(current);
        assert_eq!(mgr.snapshot().await.state, ModelState::IdleCountdown);
    }

    #[tokio::test]
    async fn lease_released_synchronously_without_a_runtime_handle() {
        let backend = fake_backend();
        let mgr = ModelLifecycleManager::new(Arc::clone(&backend), Duration::from_secs(60));
        let lease = mgr.acquire_lease("kokoro-82m-int8").await.unwrap();

        // Drop on a plain thread with no tokio runtime handle current: the
        // release must still land (the old async-spawn release was lost here).
        std::thread::spawn(move || drop(lease)).join().unwrap();
        assert_eq!(mgr.snapshot().await.state, ModelState::IdleCountdown);
    }
}
