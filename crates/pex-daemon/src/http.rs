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
    axum::serve(listener, router(daemon))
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
    let data: Vec<_> = curated_catalog()
        .into_iter()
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
    let (sample_rate, samples) = match daemon
        .synthesize_buffer(&req.input, req.model, req.voice, req.speed)
        .await
    {
        Ok(res) => res,
        Err(err) => return (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
    };

    if fmt == "pcm" {
        let bytes = f32_slice_to_le_bytes(&samples);
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "audio/pcm")
            .body(Body::from(bytes))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let ext = match fmt.as_str() {
        "wav" => "wav",
        "mp3" => "mp3",
        other => {
            return (
                StatusCode::BAD_REQUEST,
                format!("unsupported response_format '{other}'; expected wav, mp3, or pcm"),
            )
                .into_response();
        }
    };
    let id = HTTP_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!("pex-http-{}-{id}.{ext}", std::process::id()));
    let chapters = [ExportChapter {
        title: "Speech".into(),
        samples,
    }];
    if let Err(err) = export_chapters(&tmp, sample_rate, &chapters, None) {
        let _ = std::fs::remove_file(&tmp);
        return (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()).into_response();
    }
    let bytes = match tokio::fs::read(&tmp).await {
        Ok(b) => b,
        Err(err) => {
            let _ = std::fs::remove_file(&tmp);
            return (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()).into_response();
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
