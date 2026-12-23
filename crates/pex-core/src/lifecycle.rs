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
    pins: usize,
    idle_deadline: Option<Instant>,
    worker_pid: Option<u32>,
    /// Bumped whenever the loaded model is torn down (`unload_immediately`,
    /// idle unload, load failure, model switch). A lease carries the generation
    /// it was acquired under and only decrements the count if it still matches,
    /// so a stale lease dropped after a reload cannot decrement the new
    /// lease's count.
    generation: u64,
    shutdown: bool,
}

pub struct ModelLifecycleManager<B: ModelBackendLifecycle> {
    backend: Arc<B>,
    /// Serializes all `backend.load_model` and `backend.unload_model` calls so
    /// a superseded load can never tear down a newer generation's worker.
    backend_lock: tokio::sync::Mutex<()>,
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

/// Keeps the currently loaded (or requested) model warm without counting as an
/// active synthesis lease, preventing idle offload during a voice conversation.
pub struct SessionPin<B: ModelBackendLifecycle> {
    manager: Arc<ModelLifecycleManager<B>>,
    generation: u64,
    released: bool,
}

impl<B: ModelBackendLifecycle> ModelLifecycleManager<B> {
    pub fn new(backend: Arc<B>, idle_timeout: Duration) -> Arc<Self> {
        let mgr = Arc::new(Self {
            backend,
            backend_lock: tokio::sync::Mutex::new(()),
            idle_timeout_ms: AtomicU64::new(duration_to_millis(idle_timeout)),
            inner: Arc::new(Mutex::new(InnerState {
                loaded_model: None,
                state: ModelState::Unloaded,
                leases: 0,
                pins: 0,
                idle_deadline: None,
                worker_pid: None,
                generation: 0,
                shutdown: false,
            })),
            notify: Arc::new(Notify::new()),
        });
        Self::spawn_reaper(Arc::downgrade(&mgr), Arc::clone(&mgr.notify));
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

    /// Stop the background reaper task cleanly.
    pub fn shutdown(&self) {
        self.lock_inner().shutdown = true;
        self.notify.notify_waiters();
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

    fn spawn_reaper(weak: std::sync::Weak<Self>, notify: Arc<Notify>) {
        tokio::spawn(async move {
            loop {
                let Some(mgr) = weak.upgrade() else {
                    break;
                };
                let (shutdown, maybe_sleep) = {
                    let guard = mgr.lock_inner();
                    if guard.shutdown {
                        (true, None)
                    } else {
                        let sleep = match (&guard.state, guard.idle_deadline) {
                            (ModelState::IdleCountdown, Some(deadline)) => {
                                let now = Instant::now();
                                if deadline <= now {
                                    Some(Duration::ZERO)
                                } else {
                                    Some(deadline - now)
                                }
                            }
                            _ => None,
                        };
                        (false, sleep)
                    }
                };
                if shutdown {
                    break;
                }

                match maybe_sleep {
                    Some(dur) if dur.is_zero() => {
                        let _ = mgr.unload_if_idle().await;
                        drop(mgr);
                    }
                    Some(dur) => {
                        // Drop strong Arc before sleeping so manager drop isn't blocked.
                        let notified = notify.notified();
                        drop(mgr);
                        tokio::select! {
                            _ = tokio::time::sleep(dur) => {
                                if let Some(mgr) = weak.upgrade() {
                                    let _ = mgr.unload_if_idle().await;
                                } else {
                                    break;
                                }
                            }
                            _ = notified => {}
                        }
                    }
                    None => {
                        let notified = notify.notified();
                        drop(mgr);
                        notified.await;
                    }
                }
            }
        });
    }

    /// Pin the currently loaded model so the idle reaper won't offload it while
    /// a voice session is active. Does not acquire a synthesis lease.
    pub fn pin_loaded(self: &Arc<Self>) -> Option<SessionPin<B>> {
        let mut g = self.lock_inner();
        if g.loaded_model.is_some()
            && matches!(
                g.state,
                ModelState::Active { .. } | ModelState::IdleCountdown
            )
        {
            g.pins += 1;
            g.idle_deadline = None;
            if matches!(g.state, ModelState::IdleCountdown) {
                g.state = ModelState::Active { leases: g.leases };
            }
            Some(SessionPin {
                manager: Arc::clone(self),
                generation: g.generation,
                released: false,
            })
        } else {
            None
        }
    }

    fn release_pin(&self, generation: u64) {
        let mut g = self.lock_inner();
        if generation != g.generation {
            return;
        }
        if g.pins > 0 {
            g.pins -= 1;
        }
        if g.leases == 0
            && g.pins == 0
            && g.loaded_model.is_some()
            && matches!(g.state, ModelState::Active { .. })
        {
            g.state = ModelState::IdleCountdown;
            g.idle_deadline = Some(Instant::now() + self.idle_timeout());
            self.notify.notify_waiters();
        }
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
                        g.generation = g.generation.wrapping_add(1);
                        g.loaded_model = None;
                        g.worker_pid = None;
                        g.leases = 0;
                        g.pins = 0;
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
                    // Hold backend_lock across any unload + load + superseded
                    // cleanup so an intervening unload_now() cannot race a
                    // stale load against a newer worker generation.
                    let _backend = self.backend_lock.lock().await;
                    let still_valid = {
                        let g = self.lock_inner();
                        g.generation == generation && matches!(g.state, ModelState::Loading)
                    };
                    if !still_valid {
                        return Err(crate::PexError::Worker(format!(
                            "load of '{model_id}' was cancelled by unload"
                        )));
                    }

                    if unload_first {
                        let _ = self.backend.unload_model().await;
                    }
                    match self.backend.load_model(model_id).await {
                        Ok(pid) => {
                            enum LoadOutcome {
                                Loaded(u64),
                                Superseded,
                            }
                            let outcome = {
                                let mut g = self.lock_inner();
                                if g.generation != generation
                                    || !matches!(g.state, ModelState::Loading)
                                {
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
                                    // Safe: we still hold backend_lock, so no
                                    // newer load has started yet.
                                    let _ = self.backend.unload_model().await;
                                    self.notify.notify_waiters();
                                    return Err(crate::PexError::Worker(format!(
                                        "load of '{model_id}' was cancelled by unload"
                                    )));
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
                                g.generation = g.generation.wrapping_add(1);
                                g.loaded_model = None;
                                g.worker_pid = None;
                                g.leases = 0;
                                g.pins = 0;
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
        if g.leases == 0
            && g.pins == 0
            && g.loaded_model.is_some()
            && matches!(g.state, ModelState::Active { .. })
        {
            g.state = ModelState::IdleCountdown;
            g.idle_deadline = Some(Instant::now() + self.idle_timeout());
            self.notify.notify_waiters();
        } else if g.loaded_model.is_some() && matches!(g.state, ModelState::Active { .. }) {
            g.state = ModelState::Active { leases: g.leases };
        }
    }

    async fn unload_if_idle(&self) -> Result<()> {
        let should_unload = {
            let mut g = self.lock_inner();
            if matches!(g.state, ModelState::IdleCountdown)
                && g.leases == 0
                && g.pins == 0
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
        let _backend = self.backend_lock.lock().await;
        let res = self.backend.unload_model().await;
        let _ = tokio::task::spawn_blocking(trim_linux_heap).await;
        let mut g = self.lock_inner();
        if res.is_ok() {
            g.loaded_model = None;
            g.worker_pid = None;
            g.idle_deadline = None;
            g.state = ModelState::Unloaded;
        } else {
            // Keep metadata so we don't lose track of a live worker; retry shortly.
            g.state = ModelState::IdleCountdown;
            g.idle_deadline = Some(Instant::now() + Duration::from_secs(5));
        }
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
        let should_unload = {
            let mut g = self.lock_inner();
            if matches!(g.state, ModelState::Unloaded) {
                return Ok(());
            }
            // Bump up front: outstanding leases/pins are stale from this moment.
            g.generation = g.generation.wrapping_add(1);
            g.leases = 0;
            g.pins = 0;
            g.state = ModelState::Unloading;
            g.idle_deadline = None;
            true
        };
        if !should_unload {
            return Ok(());
        }
        let _backend = self.backend_lock.lock().await;
        let res = self.backend.unload_model().await;
        let _ = tokio::task::spawn_blocking(trim_linux_heap).await;
        let mut g = self.lock_inner();
        if res.is_ok() {
            g.loaded_model = None;
            g.worker_pid = None;
            g.state = ModelState::Unloaded;
        } else {
            g.state = ModelState::IdleCountdown;
            g.idle_deadline = Some(Instant::now() + Duration::from_secs(5));
        }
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

impl<B: ModelBackendLifecycle> Drop for ModelLifecycleManager<B> {
    fn drop(&mut self) {
        self.notify.notify_waiters();
    }
}

impl<B: ModelBackendLifecycle> Drop for SessionPin<B> {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        self.manager.release_pin(self.generation);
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

    #[tokio::test]
    async fn pin_loaded_prevents_idle_unload_without_holding_a_lease() {
        let backend = fake_backend();
        let mgr = ModelLifecycleManager::new(Arc::clone(&backend), Duration::from_millis(50));
        let lease = mgr.acquire_lease("kokoro-82m-int8").await.unwrap();
        let pin = mgr.pin_loaded().expect("loaded model should pin");
        drop(lease);
        tokio::time::sleep(Duration::from_millis(120)).await;
        let snap = mgr.snapshot().await;
        assert_eq!(snap.loaded_model.as_deref(), Some("kokoro-82m-int8"));
        assert_eq!(snap.state, ModelState::Active { leases: 0 });
        assert_eq!(backend.unloads.load(Ordering::SeqCst), 0);

        drop(pin);
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(mgr.snapshot().await.state, ModelState::Unloaded);
        assert_eq!(backend.unloads.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn unload_now_during_load_does_not_reload_or_kill_new_worker() {
        struct SlowBackend {
            active_model: Mutex<Option<String>>,
            started: Notify,
            release: Notify,
            loads: AtomicUsize,
            unloads: AtomicUsize,
        }
        impl ModelBackendLifecycle for SlowBackend {
            fn load_model<'a>(
                &'a self,
                model_id: &'a str,
            ) -> Pin<Box<dyn Future<Output = Result<Option<u32>>> + Send + 'a>> {
                Box::pin(async move {
                    let n = self.loads.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        self.started.notify_waiters();
                        self.release.notified().await;
                    }
                    *self.active_model.lock().unwrap() = Some(model_id.to_string());
                    Ok(Some((100 + n) as u32))
                })
            }
            fn unload_model<'a>(&'a self) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
                Box::pin(async move {
                    self.unloads.fetch_add(1, Ordering::SeqCst);
                    *self.active_model.lock().unwrap() = None;
                    Ok(())
                })
            }
        }

        let backend = Arc::new(SlowBackend {
            active_model: Mutex::new(None),
            started: Notify::new(),
            release: Notify::new(),
            loads: AtomicUsize::new(0),
            unloads: AtomicUsize::new(0),
        });
        let mgr = ModelLifecycleManager::new(Arc::clone(&backend), Duration::from_secs(60));
        let mgr1 = Arc::clone(&mgr);
        let t1 = tokio::spawn(async move { mgr1.acquire_lease("model-a").await });
        backend.started.notified().await;

        let mgr2 = Arc::clone(&mgr);
        let t2 = tokio::spawn(async move { mgr2.unload_now().await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        backend.release.notify_waiters();

        assert!(
            t1.await.unwrap().is_err(),
            "superseded load must not succeed"
        );
        t2.await.unwrap().unwrap();
        assert_eq!(mgr.snapshot().await.state, ModelState::Unloaded);
        assert_eq!(
            backend.loads.load(Ordering::SeqCst),
            1,
            "must not reload after unload_now"
        );
        assert!(backend.active_model.lock().unwrap().is_none());

        // Subsequent load of model-b must succeed and remain alive.
        let _b = mgr.acquire_lease("model-b").await.unwrap();
        assert_eq!(
            mgr.snapshot().await.loaded_model.as_deref(),
            Some("model-b")
        );
        assert_eq!(
            backend.active_model.lock().unwrap().as_deref(),
            Some("model-b")
        );
    }
}
