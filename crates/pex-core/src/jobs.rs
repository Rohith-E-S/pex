//! Minimal cancellation registry for long-running background jobs.
//!
//! Downloads and exports register a job id, keep the returned [`CancelToken`]
//! and check it between units of work. The daemon's `cancel_job` request flips
//! the same token through [`global`], so a cancelled job can stop early without
//! killing the process that runs it.

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

/// Shared cancellation flag handed to a background job.
#[derive(Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// Registry of active jobs keyed by id (for example `download:<model>`).
#[derive(Default)]
pub struct JobRegistry {
    jobs: Mutex<HashMap<String, CancelToken>>,
}

impl JobRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `id` with a fresh token, replacing any stale entry.
    pub fn register(&self, id: impl Into<String>) -> CancelToken {
        let token = CancelToken::new();
        if let Ok(mut jobs) = self.jobs.lock() {
            jobs.insert(id.into(), token.clone());
        }
        token
    }

    /// Cancel `id`; true when such a job was active.
    pub fn cancel(&self, id: &str) -> bool {
        let Ok(jobs) = self.jobs.lock() else {
            return false;
        };
        let Some(token) = jobs.get(id) else {
            return false;
        };
        token.cancel();
        true
    }

    /// Drop `id` from the registry once the job finished (or gave up).
    pub fn finish(&self, id: &str) {
        if let Ok(mut jobs) = self.jobs.lock() {
            jobs.remove(id);
        }
    }

    /// True while `id` is registered, cancelled or not.
    pub fn is_active(&self, id: &str) -> bool {
        self.jobs
            .lock()
            .map(|jobs| jobs.contains_key(id))
            .unwrap_or(false)
    }
}

/// Process-wide registry shared by the daemon and the job runners.
pub fn global() -> &'static JobRegistry {
    static REGISTRY: OnceLock<JobRegistry> = OnceLock::new();
    REGISTRY.get_or_init(JobRegistry::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_cancel_finish_lifecycle() {
        let registry = JobRegistry::new();
        assert!(!registry.is_active("job-1"));

        let token = registry.register("job-1");
        assert!(registry.is_active("job-1"));
        assert!(!token.is_cancelled());

        assert!(registry.cancel("job-1"));
        assert!(token.is_cancelled());
        assert!(!registry.cancel("job-1-missing"));

        registry.finish("job-1");
        assert!(!registry.is_active("job-1"));
        assert!(!registry.cancel("job-1"));
    }

    #[test]
    fn register_replaces_stale_token() {
        let registry = JobRegistry::new();
        let stale = registry.register("job-2");
        let fresh = registry.register("job-2");

        assert!(registry.cancel("job-2"));
        assert!(fresh.is_cancelled());
        assert!(!stale.is_cancelled(), "stale token keeps its own flag");
        registry.finish("job-2");
    }

    #[test]
    fn global_registry_is_shared() {
        let id = format!("test-global-{}", std::process::id());
        let token = global().register(id.clone());
        assert!(global().is_active(&id));
        assert!(global().cancel(&id));
        assert!(token.is_cancelled());
        global().finish(&id);
        assert!(!global().is_active(&id));
    }
}
