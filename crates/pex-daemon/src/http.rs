use crate::PexDaemon;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use pex_audio::{ExportChapter, export_chapters};
use pex_core::catalog::curated_catalog;
use pex_core::ipc::{DaemonRequest, DaemonResponse, f32_slice_to_le_bytes};
use serde::Deserialize;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static HTTP_TEMP_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    pub model: Option<String>,
    pub input: String,
    pub voice: Option<String>,
    pub response_format: Option<String>,
    pub speed: Option<f32>,
}

pub fn router(daemon: Arc<PexDaemon>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/audio/speech", post(speech_handler))
        .with_state(daemon)
}

pub async fn serve_http(daemon: Arc<PexDaemon>, addr: SocketAddr) -> pex_core::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    serve_http_on(daemon, listener).await
}

/// Serve the HTTP API on an already-bound listener, so callers can surface
/// bind failures during startup instead of after printing "listening".
pub async fn serve_http_on(
    daemon: Arc<PexDaemon>,
    listener: tokio::net::TcpListener,
) -> pex_core::Result<()> {
    if let Ok(addr) = listener.local_addr()
        && !addr.ip().is_loopback()
    {
        tracing::warn!(
            "binding pex HTTP server to non-loopback address {addr}; the speech API is unauthenticated"
        );
        eprintln!(
            "warning: pex HTTP server binding non-loopback address {addr}; the speech API is unauthenticated"
        );
    }
    let shutdown_daemon = Arc::clone(&daemon);
    axum::serve(listener, router(daemon))
        .with_graceful_shutdown(async move { shutdown_daemon.wait_for_shutdown().await })
        .await
        .map_err(|e| pex_core::PexError::Worker(format!("http server failed: {e}")))
}

async fn health_handler(State(daemon): State<Arc<PexDaemon>>) -> impl IntoResponse {
    match daemon.handle_request(DaemonRequest::Status).await {
        DaemonResponse::Status(status) => (StatusCode::OK, Json(status)).into_response(),
        DaemonResponse::Error { message } => {
            (StatusCode::INTERNAL_SERVER_ERROR, message).into_response()
        }
        DaemonResponse::Ok { message } => (StatusCode::OK, message).into_response(),
    }
}

async fn models_handler() -> impl IntoResponse {
    // Only advertise models that actually have files on disk: a client that
    // picks an uninstalled id would otherwise get a confusing synthesis error.
    let root = pex_core::config::PexConfig::models_dir();
    let data: Vec<_> = curated_catalog()
        .into_iter()
        .filter(|m| m.is_installed(&root))
        .map(|m| {
            serde_json::json!({
                "id": m.id,
                "object": "model",
                "owned_by": "pex",
                "display_name": m.display_name,
                "sample_rate": m.sample_rate,
                "voices": m.voices,
            })
        })
        .collect();
    Json(serde_json::json!({ "object": "list", "data": data }))
}

/// Reserve a uniquely-named export file under `temp_dir` (pid + counter +
/// nanos) without following a pre-existing/symlinked path.
fn create_export_temp_file(ext: &str) -> std::io::Result<std::path::PathBuf> {
    for _ in 0..32 {
        let id = HTTP_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "pex-http-{}-{id}-{nanos}.{ext}",
            std::process::id()
        ));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&path) {
            Ok(_) => return Ok(path),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not create a unique temp file",
    ))
}

async fn speech_handler(
    State(daemon): State<Arc<PexDaemon>>,
    Json(req): Json<SpeechRequest>,
) -> Response {
    if req.input.trim().is_empty() {
        return (StatusCode::BAD_REQUEST, "input text must not be empty").into_response();
    }
    let fmt = req
        .response_format
        .as_deref()
        .unwrap_or("wav")
        .to_ascii_lowercase();
    // Validate the format before paying for synthesis.
    let ext = match fmt.as_str() {
        "wav" => "wav",
        "mp3" => "mp3",
        "pcm" => "pcm",
        other => {
            return (
                StatusCode::BAD_REQUEST,
                format!("unsupported response_format '{other}'; expected wav, mp3, or pcm"),
            )
                .into_response();
        }
    };
    let (sample_rate, samples) = match daemon
        .synthesize_buffer(&req.input, req.model, req.voice, req.speed)
        .await
    {
        Ok(res) => res,
        Err(err) => {
            tracing::error!("http speech synthesis failed: {err}");
            let (status, body) = match &err {
                pex_core::PexError::InsufficientMemory { .. } => {
                    (StatusCode::SERVICE_UNAVAILABLE, err.to_string())
                }
                pex_core::PexError::ModelNotInstalled(_)
                | pex_core::PexError::UnknownModel(_)
                | pex_core::PexError::Config(_) => (StatusCode::BAD_REQUEST, err.to_string()),
                _ => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "speech synthesis failed".to_string(),
                ),
            };
            return (status, body).into_response();
        }
    };

    if ext == "pcm" {
        let bytes = f32_slice_to_le_bytes(&samples);
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "audio/pcm")
            .body(Body::from(bytes))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let tmp = match create_export_temp_file(ext) {
        Ok(path) => path,
        Err(err) => {
            tracing::error!("http speech export failed: {err}");
            return (StatusCode::INTERNAL_SERVER_ERROR, "audio export failed").into_response();
        }
    };
    let chapters = [ExportChapter {
        title: "Speech".into(),
        samples,
    }];
    if let Err(err) = export_chapters(&tmp, sample_rate, &chapters, None) {
        tracing::error!("http speech export failed: {err}");
        let _ = std::fs::remove_file(&tmp);
        return (StatusCode::INTERNAL_SERVER_ERROR, "audio export failed").into_response();
    }
    let bytes = match tokio::fs::read(&tmp).await {
        Ok(b) => b,
        Err(err) => {
            tracing::error!("http speech export failed: {err}");
            let _ = std::fs::remove_file(&tmp);
            return (StatusCode::INTERNAL_SERVER_ERROR, "audio export failed").into_response();
        }
    };
    let _ = std::fs::remove_file(&tmp);
    let mime = if ext == "mp3" {
        "audio/mpeg"
    } else {
        "audio/wav"
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime)
        .body(Body::from(bytes))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}
