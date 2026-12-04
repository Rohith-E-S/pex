use crate::Result;
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, Notify};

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

struct InnerState {
    loaded_model: Option<String>,
    state: ModelState,
    leases: usize,
    idle_deadline: Option<Instant>,
    worker_pid: Option<u32>,
}

pub struct ModelLifecycleManager<B: ModelBackendLifecycle> {
    backend: Arc<B>,
    idle_timeout: Duration,
    inner: Arc<Mutex<InnerState>>,
    notify: Arc<Notify>,
}

pub struct SynthesisLease<B: ModelBackendLifecycle> {
    manager: Arc<ModelLifecycleManager<B>>,
    released: bool,
}

impl<B: ModelBackendLifecycle> ModelLifecycleManager<B> {
    pub fn new(backend: Arc<B>, idle_timeout: Duration) -> Arc<Self> {
        let mgr = Arc::new(Self {
            backend,
            idle_timeout,
            inner: Arc::new(Mutex::new(InnerState {
                loaded_model: None,
                state: ModelState::Unloaded,
                leases: 0,
                idle_deadline: None,
                worker_pid: None,
            })),
            notify: Arc::new(Notify::new()),
        });
        Self::spawn_reaper(Arc::clone(&mgr));
        mgr
    }

    fn spawn_reaper(self_arc: Arc<Self>) {
        tokio::spawn(async move {
            loop {
                let maybe_sleep = {
                    let guard = self_arc.inner.lock().await;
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
            enum Action {
                Ready,
                NeedLoad { unload_first: bool },
                Wait,
            }

            let action = {
                let mut g = self.inner.lock().await;
                match (&g.state, g.loaded_model.as_deref()) {
                    (ModelState::Loading | ModelState::Unloading, _) => Action::Wait,
                    (ModelState::Active { .. } | ModelState::IdleCountdown, Some(cur))
                        if cur == model_id =>
                    {
                        g.leases += 1;
                        g.state = ModelState::Active { leases: g.leases };
                        g.idle_deadline = None;
                        Action::Ready
                    }
                    (ModelState::Active { .. }, Some(_)) => {
                        // Different model currently active; wait for its synthesis burst to release.
                        Action::Wait
                    }
                    (ModelState::IdleCountdown, Some(_)) => {
                        g.state = ModelState::Loading;
                        g.idle_deadline = None;
                        Action::NeedLoad { unload_first: true }
                    }
                    (ModelState::Unloaded, _) => {
                        g.state = ModelState::Loading;
                        g.idle_deadline = None;
                        Action::NeedLoad {
                            unload_first: false,
                        }
                    }
                    _ => Action::Wait,
                }
            };

            match action {
                Action::Ready => {
                    self.notify.notify_waiters();
                    return Ok(SynthesisLease {
                        manager: Arc::clone(self),
                        released: false,
                    });
                }
                Action::Wait => {
                    self.notify.notified().await;
                }
                Action::NeedLoad { unload_first } => {
                    if unload_first {
                        let _ = self.backend.unload_model().await;
                    }
                    match self.backend.load_model(model_id).await {
                        Ok(pid) => {
                            let mut g = self.inner.lock().await;
                            g.loaded_model = Some(model_id.to_string());
                            g.worker_pid = pid;
                            g.leases = 1;
                            g.state = ModelState::Active { leases: 1 };
                            g.idle_deadline = None;
                            self.notify.notify_waiters();
                            return Ok(SynthesisLease {
                                manager: Arc::clone(self),
                                released: false,
                            });
                        }
                        Err(e) => {
                            let mut g = self.inner.lock().await;
                            g.loaded_model = None;
                            g.worker_pid = None;
                            g.leases = 0;
                            g.state = ModelState::Unloaded;
                            g.idle_deadline = None;
                            self.notify.notify_waiters();
                            return Err(e);
                        }
                    }
                }
            }
        }
    }

    async fn release_lease(&self) {
        let mut g = self.inner.lock().await;
        if g.leases > 0 {
            g.leases -= 1;
        }
        if g.leases == 0 && g.loaded_model.is_some() {
            g.state = ModelState::IdleCountdown;
            g.idle_deadline = Some(Instant::now() + self.idle_timeout);
            self.notify.notify_waiters();
        } else if g.leases > 0 {
            g.state = ModelState::Active { leases: g.leases };
        }
    }

    async fn unload_if_idle(&self) -> Result<()> {
        let should_unload = {
            let mut g = self.inner.lock().await;
            if matches!(g.state, ModelState::IdleCountdown)
                && g.leases == 0
                && g.idle_deadline
                    .map(|d| d <= Instant::now())
                    .unwrap_or(false)
            {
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
        let mut g = self.inner.lock().await;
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
        let g = self.inner.lock().await;
        match (&g.state, g.idle_deadline) {
            (ModelState::IdleCountdown, Some(d)) => {
                Some(d.saturating_duration_since(Instant::now()).as_secs())
            }
            _ => None,
        }
    }

    async fn unload_immediately(&self) -> Result<()> {
        {
            let mut g = self.inner.lock().await;
            if matches!(g.state, ModelState::Unloaded) {
                return Ok(());
            }
            g.leases = 0;
            g.state = ModelState::Unloading;
            g.idle_deadline = None;
        }
        let res = self.backend.unload_model().await;
        trim_linux_heap();
        let mut g = self.inner.lock().await;
        g.loaded_model = None;
        g.worker_pid = None;
        g.state = ModelState::Unloaded;
        self.notify.notify_waiters();
        res
    }

    /// Read-only status snapshot. This never touches `idle_deadline`, so status
    /// polling cannot keep an idle worker alive.
    pub async fn snapshot(&self) -> LifecycleSnapshot {
        let g = self.inner.lock().await;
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
        let mgr = Arc::clone(&self.manager);
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                mgr.release_lease().await;
            });
        }
    }
}

#[cfg(target_os = "linux")]
pub fn trim_linux_heap() {
    // Encourage glibc ptmalloc2 to return freed pages to the OS after model unload.
    unsafe {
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
}
