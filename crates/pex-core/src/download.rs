use crate::catalog::ModelSpec;
use crate::{PexError, Result};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// Cooperative cancellation flag shared with a long-running download/export.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
    notify: Arc<tokio::sync::Notify>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&self) {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            let _ = notified.as_mut().enable();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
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
        let previous = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(job_id.clone(), token.clone());
        if let Some(prev) = previous {
            prev.cancel();
        }
        JobHandle {
            job_id,
            token,
            registry: self.clone(),
        }
    }

    /// Cancel one job. Returns `false` when no job with that id is registered.
    pub fn cancel(&self, job_id: &str) -> bool {
        let jobs = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let jobs = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut cancelled = Vec::with_capacity(jobs.len());
        for (job_id, token) in jobs.iter() {
            token.cancel();
            cancelled.push(job_id.clone());
        }
        cancelled
    }

    pub fn active_jobs(&self) -> Vec<String> {
        let jobs = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        jobs.keys().cloned().collect()
    }

    fn finish(&self, job_id: &str, token: &CancelToken) {
        let mut jobs = self
            .jobs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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
/// when `token` is cancelled or on any stream/write error.
pub async fn install_model_cancellable(
    spec: &ModelSpec,
    models_root: &Path,
    token: &CancelToken,
) -> Result<()> {
    if spec.artifacts.is_empty() {
        return Err(PexError::Config(format!(
            "model '{}' requires a Python/uv sidecar; run `pex models setup-worker {}`",
            spec.id,
            spec.engine.worker_slug().unwrap_or("python")
        )));
    }
    validate_model_id(&spec.id)?;
    for art in &spec.artifacts {
        validate_artifact_filename(&art.filename)?;
    }
    if token.is_cancelled() {
        return Err(cancelled(&spec.id));
    }
    let dir = spec.model_dir(models_root);
    tokio::fs::create_dir_all(&dir).await?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(3600))
        .build()
        .map_err(|e| PexError::Worker(format!("failed to build HTTP client: {e}")))?;

    for art in &spec.artifacts {
        if token.is_cancelled() {
            remove_partial_files(&dir).await?;
            return Err(cancelled(&spec.id));
        }
        let dest = dir.join(&art.filename);
        if dest.is_file() {
            if existing_file_is_valid(&dest, art.sha256.as_deref(), art.expected_size).await? {
                continue;
            }
            tokio::fs::remove_file(&dest).await?;
        }
        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let tmp = part_tmp_path(&dest);
        let mut resp = tokio::select! {
            biased;
            () = token.cancelled() => {
                let _ = remove_partial_files(&dir).await;
                return Err(cancelled(&spec.id));
            }
            result = client.get(&art.url).send() => result
                .map_err(|e| PexError::Worker(format!("download failed for {}: {e}", art.url)))?,
        };
        if !resp.status().is_success() {
            return Err(PexError::Worker(format!(
                "HTTP {} downloading {}",
                resp.status(),
                art.url
            )));
        }

        // Remove any stale temp file or planted symlink before creating exclusively.
        match tokio::fs::remove_file(&tmp).await {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        let mut file = tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .await?;
        let mut hasher = Sha256::new();
        let mut written: u64 = 0;
        let download_res: Result<()> = async {
            loop {
                let chunk = tokio::select! {
                    biased;
                    () = token.cancelled() => return Err(cancelled(&spec.id)),
                    result = resp.chunk() => result
                        .map_err(|e| PexError::Worker(format!("stream read error: {e}")))?,
                };
                let Some(chunk) = chunk else { break };
                written = written.saturating_add(chunk.len() as u64);
                if let Some(expected_size) = art.expected_size
                    && written > expected_size
                {
                    return Err(PexError::Worker(format!(
                        "size mismatch for {}: expected {expected_size} bytes, got more than {written} bytes",
                        art.filename
                    )));
                }
                hasher.update(&chunk);
                file.write_all(&chunk).await?;
            }
            file.flush().await?;
            file.sync_all().await?;
            Ok(())
        }
        .await;
        drop(file);

        if let Err(err) = download_res {
            let _ = tokio::fs::remove_file(&tmp).await;
            if token.is_cancelled() {
                let _ = remove_partial_files(&dir).await;
            }
            return Err(err);
        }

        if token.is_cancelled() {
            let _ = tokio::fs::remove_file(&tmp).await;
            remove_partial_files(&dir).await?;
            return Err(cancelled(&spec.id));
        }

        if let Some(expected_size) = art.expected_size
            && written != expected_size
        {
            let _ = tokio::fs::remove_file(&tmp).await;
            return Err(PexError::Worker(format!(
                "size mismatch for {}: expected {expected_size} bytes, got {written} bytes",
                art.filename
            )));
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

/// Temp path for an in-progress download: `.part` appended to the full file
/// name. (`Path::with_extension("part")` would mangle names such as
/// `en_US-lessac-medium.onnx.json` into `en_US-lessac-medium.onnx.part`.)
fn part_tmp_path(dest: &Path) -> PathBuf {
    let mut name = dest.as_os_str().to_os_string();
    name.push(".part");
    PathBuf::from(name)
}

/// Whether an existing destination file can be trusted: enforce `expected_size`
/// when pinned, check SHA-256 when pinned, or require non-empty otherwise.
async fn existing_file_is_valid(
    dest: &Path,
    expected_sha256: Option<&str>,
    expected_size: Option<u64>,
) -> Result<bool> {
    let len = tokio::fs::metadata(dest).await?.len();
    if let Some(size) = expected_size
        && len != size
    {
        return Ok(false);
    }
    match expected_sha256 {
        Some(expected) => file_matches_sha256(dest, expected).await,
        None => Ok(len > 0),
    }
}

async fn file_matches_sha256(path: &Path, expected: &str) -> Result<bool> {
    let path = path.to_path_buf();
    let expected = expected.to_string();
    tokio::task::spawn_blocking(move || -> Result<bool> {
        use std::io::Read as _;
        let mut file = std::fs::File::open(&path)?;
        let mut hasher = Sha256::new();
        let mut buffer = [0u8; 64 * 1024];
        loop {
            let read = file.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            hasher.update(&buffer[..read]);
        }
        Ok(hex::encode(hasher.finalize()).eq_ignore_ascii_case(&expected))
    })
    .await
    .map_err(|e| PexError::Worker(format!("hash task failed: {e}")))?
}

/// Delete leftover `*.part` files (partial downloads) in a model directory,
/// recursing into subdirectories (e.g. `voices/*.part`).
pub async fn remove_partial_files(dir: &Path) -> Result<()> {
    let mut pending = vec![dir.to_path_buf()];
    while let Some(current) = pending.pop() {
        let mut entries = match tokio::fs::read_dir(&current).await {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        while let Some(entry) = entries.next_entry().await? {
            let path = entry.path();
            let file_type = entry.file_type().await?;
            if file_type.is_dir() {
                pending.push(path);
                continue;
            }
            let is_part = path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("part"));
            if is_part && file_type.is_file() {
                tokio::fs::remove_file(&path).await?;
            }
        }
    }
    Ok(())
}

fn validate_model_id(id: &str) -> Result<()> {
    use std::path::Component;
    let mut components = Path::new(id).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(PexError::Config(format!("invalid model id: {id:?}"))),
    }
}

fn validate_artifact_filename(filename: &str) -> Result<()> {
    use std::path::Component;
    if filename.is_empty() {
        return Err(PexError::Config(
            "artifact filename must not be empty".into(),
        ));
    }
    if Path::new(filename)
        .components()
        .all(|c| matches!(c, Component::Normal(_)))
    {
        Ok(())
    } else {
        Err(PexError::Config(format!(
            "invalid artifact filename: {filename:?}"
        )))
    }
}

/// Delete a downloaded model's files. Missing directories are a no-op.
pub fn uninstall_model(spec: &ModelSpec, models_root: &Path) -> Result<()> {
    validate_model_id(&spec.id)?;
    let dir = spec.model_dir(models_root);
    // A planted symlink at the model dir must not redirect deletion to an
    // unrelated tree: remove the link itself, not its target.
    if std::fs::symlink_metadata(&dir).is_ok_and(|m| m.file_type().is_symlink()) {
        std::fs::remove_file(&dir)?;
        return Ok(());
    }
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
        for art in &spec.artifacts {
            let path = dir.join(&art.filename);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(&path, b"stub").unwrap();
        }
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
        std::fs::create_dir_all(dir.join("voices/nested")).unwrap();
        std::fs::write(dir.join("model_quantized.onnx.part"), b"half").unwrap();
        std::fs::write(dir.join("voices.bin.part"), b"half").unwrap();
        std::fs::write(dir.join("voices/af_heart.bin.part"), b"half").unwrap();
        std::fs::write(dir.join("voices/nested/deep.bin.part"), b"half").unwrap();
        std::fs::write(dir.join("voices.bin"), b"complete").unwrap();
        std::fs::write(dir.join("voices/af_heart.bin"), b"complete").unwrap();

        remove_partial_files(&dir).await.unwrap();
        assert!(!dir.join("model_quantized.onnx.part").exists());
        assert!(!dir.join("voices.bin.part").exists());
        assert!(!dir.join("voices/af_heart.bin.part").exists());
        assert!(!dir.join("voices/nested/deep.bin.part").exists());
        assert!(dir.join("voices.bin").exists());
        assert!(dir.join("voices/af_heart.bin").exists());

        // Cleaning up a missing directory is a no-op.
        remove_partial_files(&root.join("missing")).await.unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn part_tmp_path_appends_part_without_replacing_the_extension() {
        let dest = Path::new("en_US-lessac-medium.onnx.json");
        assert_eq!(
            part_tmp_path(dest),
            Path::new("en_US-lessac-medium.onnx.json.part")
        );
        let dest = Path::new("voices/af_heart.bin");
        assert_eq!(part_tmp_path(dest), Path::new("voices/af_heart.bin.part"));
    }

    #[tokio::test]
    async fn existing_file_is_valid_verifies_hash_or_non_empty() {
        let root = std::env::temp_dir().join(format!("pex-valid-test-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("model.onnx");
        std::fs::write(&file, b"payload").unwrap();
        let good = hex::encode(Sha256::digest(b"payload"));
        assert!(
            existing_file_is_valid(&file, Some(&good), Some(7))
                .await
                .unwrap()
        );
        assert!(
            !existing_file_is_valid(&file, Some(&good), Some(8))
                .await
                .unwrap()
        );
        assert!(
            !existing_file_is_valid(&file, Some(&"0".repeat(64)), None)
                .await
                .unwrap()
        );
        assert!(existing_file_is_valid(&file, None, Some(7)).await.unwrap());
        assert!(!existing_file_is_valid(&file, None, Some(9)).await.unwrap());

        std::fs::write(&file, b"").unwrap();
        assert!(!existing_file_is_valid(&file, None, None).await.unwrap());
        assert!(
            !existing_file_is_valid(&file, Some(&good), None)
                .await
                .unwrap()
        );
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

    #[test]
    fn path_validation_rejects_traversal_and_absolute_paths() {
        assert!(validate_model_id("kokoro-82m-int8").is_ok());
        for bad in ["", ".", "..", "../other", "/etc", "a/b"] {
            assert!(validate_model_id(bad).is_err(), "{bad:?} must be rejected");
        }
        assert!(validate_artifact_filename("model.onnx").is_ok());
        assert!(validate_artifact_filename("voices/af_heart.bin").is_ok());
        for bad in ["", "/etc/passwd", "../evil", "voices/../../evil", "./a"] {
            assert!(
                validate_artifact_filename(bad).is_err(),
                "{bad:?} must be rejected"
            );
        }
    }

    #[test]
    fn uninstall_model_refuses_traversal_model_id() {
        let root = std::env::temp_dir().join(format!("pex-traversal-test-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let mut spec = find_model("kokoro-82m-int8").unwrap();
        spec.id = "..".into();
        assert!(uninstall_model(&spec, &root).is_err());
        assert!(root.exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
