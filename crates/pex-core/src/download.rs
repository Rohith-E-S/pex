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
