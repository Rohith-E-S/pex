use crate::catalog::ModelSpec;
use crate::{PexError, Result};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use tokio::io::AsyncWriteExt;

/// Cooperative cancellation flag shared with a long-running download/export.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    fn shares_flag_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.cancelled, &other.cancelled)
    }
}

/// Registry of cancellable jobs (downloads, exports) keyed by a caller-chosen id.
#[derive(Debug, Clone, Default)]
pub struct JobRegistry {
    jobs: Arc<Mutex<HashMap<String, CancelToken>>>,
}

impl JobRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a job and hand back a guard. Dropping the guard deregisters it.
    pub fn register(&self, job_id: impl Into<String>) -> JobHandle {
        let job_id = job_id.into();
        let token = CancelToken::new();
        self.jobs
            .lock()
            .expect("job registry poisoned")
            .insert(job_id.clone(), token.clone());
        JobHandle {
            job_id,
            token,
            registry: self.clone(),
        }
    }

    /// Cancel one job. Returns `false` when no job with that id is registered.
    pub fn cancel(&self, job_id: &str) -> bool {
        let jobs = self.jobs.lock().expect("job registry poisoned");
        match jobs.get(job_id) {
            Some(token) => {
                token.cancel();
                true
            }
            None => false,
        }
    }

    /// Cancel every registered job and return their ids.
    pub fn cancel_all(&self) -> Vec<String> {
        let jobs = self.jobs.lock().expect("job registry poisoned");
        let mut cancelled = Vec::with_capacity(jobs.len());
        for (job_id, token) in jobs.iter() {
            token.cancel();
            cancelled.push(job_id.clone());
        }
        cancelled
    }

    pub fn active_jobs(&self) -> Vec<String> {
        let jobs = self.jobs.lock().expect("job registry poisoned");
        jobs.keys().cloned().collect()
    }

    fn finish(&self, job_id: &str, token: &CancelToken) {
        let mut jobs = self.jobs.lock().expect("job registry poisoned");
        if jobs
            .get(job_id)
            .is_some_and(|registered| registered.shares_flag_with(token))
        {
            jobs.remove(job_id);
        }
    }
}

/// Registration guard for one cancellable job.
#[derive(Debug)]
pub struct JobHandle {
    job_id: String,
    token: CancelToken,
    registry: JobRegistry,
}

impl JobHandle {
    pub fn id(&self) -> &str {
        &self.job_id
    }

    pub fn token(&self) -> CancelToken {
        self.token.clone()
    }

    pub fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }
}

impl Drop for JobHandle {
    fn drop(&mut self) {
        self.registry.finish(&self.job_id, &self.token);
    }
}

pub async fn install_model(spec: &ModelSpec, models_root: &Path) -> Result<()> {
    install_model_cancellable(spec, models_root, &CancelToken::new()).await
}

/// Download a model's artifacts, aborting cleanly (and removing the partial file)
/// when `token` is cancelled.
pub async fn install_model_cancellable(
    spec: &ModelSpec,
    models_root: &Path,
    token: &CancelToken,
) -> Result<()> {
    if spec.artifacts.is_empty() {
        return Err(PexError::Config(format!(
            "model '{}' requires Python/uv sidecar (Phase 4)",
            spec.id
        )));
    }
    if token.is_cancelled() {
        return Err(cancelled(&spec.id));
    }
    let dir = spec.model_dir(models_root);
    tokio::fs::create_dir_all(&dir).await?;
    let client = reqwest::Client::new();

    for art in &spec.artifacts {
        if token.is_cancelled() {
            remove_partial_files(&dir).await?;
            return Err(cancelled(&spec.id));
        }
        let dest = dir.join(&art.filename);
        if dest.is_file() {
            continue;
        }
        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let tmp = dest.with_extension("part");
        let mut resp = client
            .get(&art.url)
            .send()
            .await
            .map_err(|e| PexError::Worker(format!("download failed for {}: {e}", art.url)))?;
        if !resp.status().is_success() {
            return Err(PexError::Worker(format!(
                "HTTP {} downloading {}",
                resp.status(),
                art.url
            )));
        }

        let mut file = tokio::fs::File::create(&tmp).await?;
        let mut hasher = Sha256::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| PexError::Worker(format!("stream read error: {e}")))?
        {
            if token.is_cancelled() {
                drop(file);
                let _ = tokio::fs::remove_file(&tmp).await;
                remove_partial_files(&dir).await?;
                return Err(cancelled(&spec.id));
            }
            hasher.update(&chunk);
            file.write_all(&chunk).await?;
        }
        file.flush().await?;
        drop(file);

        if token.is_cancelled() {
            let _ = tokio::fs::remove_file(&tmp).await;
            remove_partial_files(&dir).await?;
            return Err(cancelled(&spec.id));
        }

        if let Some(expected) = &art.sha256 {
            let actual = hex::encode(hasher.finalize());
            if !actual.eq_ignore_ascii_case(expected) {
                let _ = tokio::fs::remove_file(&tmp).await;
                return Err(PexError::Worker(format!(
                    "checksum mismatch for {}: expected {expected}, got {actual}",
                    art.filename
                )));
            }
        }
        tokio::fs::rename(&tmp, &dest).await?;
    }
    Ok(())
}

fn cancelled(model_id: &str) -> PexError {
    PexError::Worker(format!("download of '{model_id}' was cancelled"))
}

/// Delete leftover `*.part` files (partial downloads) in a model directory.
pub async fn remove_partial_files(dir: &Path) -> Result<()> {
    let mut entries = match tokio::fs::read_dir(dir).await {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    while let Some(entry) = entries.next_entry().await? {
        let path = entry.path();
        let is_part = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("part"));
        if is_part && entry.file_type().await?.is_file() {
            tokio::fs::remove_file(&path).await?;
        }
    }
    Ok(())
}

/// Delete a downloaded model's files. Missing directories are a no-op.
pub fn uninstall_model(spec: &ModelSpec, models_root: &Path) -> Result<()> {
    let dir = spec.model_dir(models_root);
    if !dir.exists() {
        return Ok(());
    }
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::find_model;

    #[test]
    fn uninstall_model_removes_the_model_directory() {
        let root = std::env::temp_dir().join(format!("pex-uninstall-test-{}", std::process::id()));
        let spec = find_model("kokoro-82m-int8").unwrap();
        let dir = spec.model_dir(&root);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model_quantized.onnx"), b"stub").unwrap();
        std::fs::create_dir_all(dir.join("voices")).unwrap();
        std::fs::write(dir.join("voices/af_heart.bin"), b"stub").unwrap();
        assert!(spec.is_installed(&root));

        uninstall_model(&spec, &root).unwrap();
        assert!(!spec.is_installed(&root));
        assert!(!dir.exists());

        // Deleting an already-removed model is harmless.
        uninstall_model(&spec, &root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn cancelled_install_returns_without_touching_the_network() {
        let root = std::env::temp_dir().join(format!("pex-cancel-test-{}", std::process::id()));
        let spec = find_model("kokoro-82m-int8").unwrap();
        let token = CancelToken::new();
        token.cancel();
        let error = install_model_cancellable(&spec, &root, &token)
            .await
            .expect_err("cancelled download must fail");
        assert!(error.to_string().contains("cancelled"), "{error}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn remove_partial_files_deletes_only_part_artifacts() {
        let root = std::env::temp_dir().join(format!("pex-part-test-{}", std::process::id()));
        let spec = find_model("kokoro-82m-int8").unwrap();
        let dir = spec.model_dir(&root);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model_quantized.onnx.part"), b"half").unwrap();
        std::fs::write(dir.join("voices.bin.part"), b"half").unwrap();
        std::fs::write(dir.join("voices.bin"), b"complete").unwrap();

        remove_partial_files(&dir).await.unwrap();
        assert!(!dir.join("model_quantized.onnx.part").exists());
        assert!(!dir.join("voices.bin.part").exists());
        assert!(dir.join("voices.bin").exists());

        // Cleaning up a missing directory is a no-op.
        remove_partial_files(&root.join("missing")).await.unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn job_registry_cancels_and_deregisters_jobs() {
        let registry = JobRegistry::new();
        let job = registry.register("pull-kokoro");
        assert_eq!(job.id(), "pull-kokoro");
        assert_eq!(registry.active_jobs(), vec!["pull-kokoro".to_string()]);
        assert!(!job.token().is_cancelled());

        assert!(registry.cancel("pull-kokoro"));
        assert!(job.is_cancelled());
        // Cancelling an already-cancelled job is idempotent.
        assert!(registry.cancel("pull-kokoro"));
        assert!(!registry.cancel("unknown"));

        drop(job);
        assert!(registry.active_jobs().is_empty());
        assert!(registry.cancel_all().is_empty());
    }
}
