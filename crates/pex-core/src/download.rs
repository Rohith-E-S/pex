use crate::catalog::ModelSpec;
use crate::{PexError, Result};
use sha2::{Digest, Sha256};
use std::path::Path;
use tokio::io::AsyncWriteExt;

pub async fn install_model(spec: &ModelSpec, models_root: &Path) -> Result<()> {
    if spec.artifacts.is_empty() {
        return Err(PexError::Config(format!(
            "model '{}' requires Python/uv sidecar (Phase 4)",
            spec.id
        )));
    }
    let dir = spec.model_dir(models_root);
    tokio::fs::create_dir_all(&dir).await?;
    let client = reqwest::Client::new();

    for art in &spec.artifacts {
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
            hasher.update(&chunk);
            file.write_all(&chunk).await?;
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
        tokio::fs::rename(&tmp, &dest).await?;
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
}
