use crate::catalog::ModelSpec;
use crate::jobs::CancelToken;
use crate::{PexError, Result};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;

/// Progress for one artifact of a model download.
///
/// `percent`/`eta_secs` are per-file because the total size of all artifacts is
/// not known until each response arrives. Emitted roughly every 200 ms.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DownloadProgress {
    pub filename: String,
    pub artifact_index: usize,
    pub artifact_count: usize,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub bytes_per_sec: f64,
    pub eta_secs: Option<u64>,
    pub percent: Option<f32>,
}

pub async fn install_model(spec: &ModelSpec, models_root: &Path) -> Result<()> {
    install_model_with_progress(spec, models_root, &CancelToken::new(), |_| {}).await
}

/// Install a model, reporting per-artifact throughput and honouring `cancel`.
///
/// Cancellation removes the in-flight `.part` file and any model directory that
/// was created for this install but ended up empty. Already-complete artifacts
/// from earlier attempts are kept so a retry can resume.
pub async fn install_model_with_progress<F>(
    spec: &ModelSpec,
    models_root: &Path,
    cancel: &CancelToken,
    mut on_progress: F,
) -> Result<()>
where
    F: FnMut(DownloadProgress) + Send,
{
    if spec.artifacts.is_empty() {
        return Err(PexError::Config(format!(
            "model '{}' requires Python/uv sidecar (Phase 4)",
            spec.id
        )));
    }
    if cancel.is_cancelled() {
        return Err(PexError::Cancelled);
    }
    let dir = spec.model_dir(models_root);
    tokio::fs::create_dir_all(&dir).await?;
    let client = reqwest::Client::new();

    let artifact_count = spec.artifacts.len();
    for (artifact_index, art) in spec.artifacts.iter().enumerate() {
        if cancel.is_cancelled() {
            cleanup_empty_dir(&dir);
            return Err(PexError::Cancelled);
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

        let total_bytes = resp.content_length();
        let mut downloaded_bytes = 0u64;
        let started = Instant::now();
        let mut last_emit = started - Duration::from_secs(1);
        let mut file = tokio::fs::File::create(&tmp).await?;
        let mut hasher = Sha256::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| PexError::Worker(format!("stream read error: {e}")))?
        {
            if cancel.is_cancelled() {
                file.flush().await?;
                drop(file);
                remove_partial(&dir, &tmp);
                return Err(PexError::Cancelled);
            }
            hasher.update(&chunk);
            file.write_all(&chunk).await?;
            downloaded_bytes += chunk.len() as u64;

            if last_emit.elapsed() >= Duration::from_millis(200) {
                last_emit = Instant::now();
                let elapsed = started.elapsed().as_secs_f64().max(0.001);
                let bytes_per_sec = downloaded_bytes as f64 / elapsed;
                on_progress(progress_snapshot(
                    &art.filename,
                    artifact_index,
                    artifact_count,
                    downloaded_bytes,
                    total_bytes,
                    bytes_per_sec,
                ));
            }
        }
        file.flush().await?;
        drop(file);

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
        if cancel.is_cancelled() {
            let _ = tokio::fs::remove_file(&tmp).await;
            cleanup_empty_dir(&dir);
            return Err(PexError::Cancelled);
        }
        tokio::fs::rename(&tmp, &dest).await?;

        let elapsed = started.elapsed().as_secs_f64().max(0.001);
        on_progress(progress_snapshot(
            &art.filename,
            artifact_index,
            artifact_count,
            downloaded_bytes,
            total_bytes,
            downloaded_bytes as f64 / elapsed,
        ));
    }
    Ok(())
}

fn progress_snapshot(
    filename: &str,
    artifact_index: usize,
    artifact_count: usize,
    downloaded_bytes: u64,
    total_bytes: Option<u64>,
    bytes_per_sec: f64,
) -> DownloadProgress {
    let percent = total_bytes
        .filter(|total| *total > 0)
        .map(|total| (downloaded_bytes as f32 / total as f32 * 100.0).clamp(0.0, 100.0));
    let eta_secs = total_bytes.and_then(|total| {
        if bytes_per_sec <= 0.0 || total <= downloaded_bytes {
            None
        } else {
            Some(((total - downloaded_bytes) as f64 / bytes_per_sec).ceil() as u64)
        }
    });
    DownloadProgress {
        filename: filename.to_string(),
        artifact_index,
        artifact_count,
        downloaded_bytes,
        total_bytes,
        bytes_per_sec,
        eta_secs,
        percent,
    }
}

fn remove_partial(dir: &Path, tmp: &Path) {
    let _ = std::fs::remove_file(tmp);
    cleanup_empty_dir(dir);
}

fn cleanup_empty_dir(dir: &Path) {
    let empty = std::fs::read_dir(dir)
        .map(|mut entries| entries.next().is_none())
        .unwrap_or(false);
    if empty {
        let _ = std::fs::remove_dir(dir);
    }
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

    #[test]
    fn progress_snapshot_derives_percent_and_eta() {
        let p = progress_snapshot("model.onnx", 0, 2, 256, Some(1024), 128.0);
        assert_eq!(p.percent, Some(25.0));
        assert_eq!(p.eta_secs, Some(6));
        assert_eq!(p.filename, "model.onnx");
        assert_eq!(p.artifact_index, 0);
        assert_eq!(p.artifact_count, 2);
    }

    #[test]
    fn cancelled_token_stops_before_any_network_call() {
        let root = std::env::temp_dir().join(format!("pex-cancel-test-{}", std::process::id()));
        let spec = find_model("kokoro-82m-int8").unwrap();
        let cancel = CancelToken::new();
        cancel.cancel();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let result = runtime.block_on(install_model_with_progress(&spec, &root, &cancel, |_| {}));
        assert!(matches!(result, Err(PexError::Cancelled)));
        assert!(!spec.model_dir(&root).exists());
    }
}
