use crate::PexDaemon;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use pex_audio::{ExportChapter, export_chapters, resample_mono};
use pex_core::catalog::curated_catalog;
use pex_core::ipc::{DaemonPhase, DaemonRequest, DaemonResponse};
use serde::Deserialize;
use std::io::Cursor;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::sync::Semaphore;

static HTTP_TEMP_ID: AtomicU64 = AtomicU64::new(0);
const MAX_CONCURRENT_HTTP_SYNTH: usize = 4;
const HTTP_SYNTH_TIMEOUT: Duration = Duration::from_secs(120);
const OPENAI_PCM_SAMPLE_RATE: u32 = 24_000;

struct HttpState {
    daemon: Arc<PexDaemon>,
    synth_limit: Arc<Semaphore>,
}

struct TempFileGuard {
    path: std::path::PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    pub model: Option<String>,
    pub input: String,
    pub voice: Option<String>,
    pub response_format: Option<String>,
    pub speed: Option<f32>,
}

fn openai_error(
    status: StatusCode,
    err_type: &str,
    code: &str,
    message: impl Into<String>,
) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": message.into(),
            "type": err_type,
            "param": serde_json::Value::Null,
            "code": code,
        }
    });
    (status, Json(body)).into_response()
}

pub fn router(daemon: Arc<PexDaemon>) -> Router {
    let state = Arc::new(HttpState {
        daemon,
        synth_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_HTTP_SYNTH)),
    });
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/audio/speech", post(speech_handler))
        .with_state(state)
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

async fn health_handler(State(state): State<Arc<HttpState>>) -> impl IntoResponse {
    match state.daemon.handle_request(DaemonRequest::Status).await {
        DaemonResponse::Status(status) => {
            let code = if matches!(status.phase, DaemonPhase::Error(_)) {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::OK
            };
            (code, Json(status)).into_response()
        }
        DaemonResponse::Error { message } => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "status_error",
            message,
        ),
        DaemonResponse::Ok { message } => (StatusCode::OK, message).into_response(),
    }
}

async fn models_handler() -> impl IntoResponse {
    let data = tokio::task::spawn_blocking(|| {
        let root = pex_core::config::PexConfig::models_dir();
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        curated_catalog()
            .into_iter()
            .filter(|m| m.is_installed(&root))
            .map(|m| {
                serde_json::json!({
                    "id": m.id,
                    "object": "model",
                    "created": created,
                    "owned_by": "pex",
                    "display_name": m.display_name,
                    "sample_rate": m.sample_rate,
                    "voices": m.voices,
                })
            })
            .collect::<Vec<_>>()
    })
    .await
    .unwrap_or_default();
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

fn encode_wav_in_memory(sample_rate: u32, samples: &[f32]) -> Result<Vec<u8>, String> {
    let mut cursor = Cursor::new(Vec::with_capacity(
        samples.len().saturating_mul(2).saturating_add(64),
    ));
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(&mut cursor, spec).map_err(|e| e.to_string())?;
    for &sample in samples {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let pcm = (clamped * i16::MAX as f32).round() as i16;
        writer.write_sample(pcm).map_err(|e| e.to_string())?;
    }
    writer.finalize().map_err(|e| e.to_string())?;
    Ok(cursor.into_inner())
}

/// Encode mono f32 samples as OpenAI-compatible PCM: 24 kHz, 16-bit signed LE, mono.
fn encode_openai_pcm_s16le(sample_rate: u32, samples: &[f32]) -> Vec<u8> {
    let resampled = if sample_rate == OPENAI_PCM_SAMPLE_RATE || sample_rate == 0 {
        std::borrow::Cow::Borrowed(samples)
    } else {
        std::borrow::Cow::Owned(resample_mono(samples, sample_rate, OPENAI_PCM_SAMPLE_RATE))
    };
    let mut out = Vec::with_capacity(resampled.len().saturating_mul(2));
    for &sample in resampled.iter() {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let pcm = (clamped * i16::MAX as f32).round() as i16;
        out.extend_from_slice(&pcm.to_le_bytes());
    }
    out
}

async fn speech_handler(
    State(state): State<Arc<HttpState>>,
    Json(req): Json<SpeechRequest>,
) -> Response {
    if req.input.trim().is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_input",
            "input text must not be empty",
        );
    }
    let fmt = req
        .response_format
        .as_deref()
        .unwrap_or("wav")
        .to_ascii_lowercase();
    let ext = match fmt.as_str() {
        "wav" => "wav",
        "mp3" => "mp3",
        "pcm" => "pcm",
        other => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "unsupported_format",
                format!("unsupported response_format '{other}'; expected wav, mp3, or pcm"),
            );
        }
    };
    if let Some(speed) = req.speed
        && (!speed.is_finite() || !(0.25..=4.0).contains(&speed))
    {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_speed",
            "speed must be between 0.25 and 4.0",
        );
    }
    let Ok(_permit) = state.synth_limit.clone().try_acquire_owned() else {
        return openai_error(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "server_busy",
            "too many concurrent speech requests",
        );
    };
    let synth_result = tokio::time::timeout(
        HTTP_SYNTH_TIMEOUT,
        state
            .daemon
            .synthesize_buffer(&req.input, req.model, req.voice, req.speed),
    )
    .await;
    let (sample_rate, samples) = match synth_result {
        Ok(Ok(res)) => res,
        Err(_) => {
            return openai_error(
                StatusCode::GATEWAY_TIMEOUT,
                "server_error",
                "synthesis_timeout",
                "speech synthesis timed out",
            );
        }
        Ok(Err(err)) => {
            tracing::error!("http speech synthesis failed: {err}");
            return match &err {
                pex_core::PexError::InsufficientMemory { .. } => openai_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server_error",
                    "insufficient_memory",
                    err.to_string(),
                ),
                pex_core::PexError::ModelNotInstalled(_) => openai_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "invalid_request_error",
                    "model_not_installed",
                    err.to_string(),
                ),
                pex_core::PexError::UnknownModel(_) => openai_error(
                    StatusCode::NOT_FOUND,
                    "invalid_request_error",
                    "model_not_found",
                    err.to_string(),
                ),
                pex_core::PexError::Config(_) => openai_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request",
                    err.to_string(),
                ),
                _ => openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "synthesis_failed",
                    "speech synthesis failed",
                ),
            };
        }
    };

    if samples.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "empty_after_hygiene",
            "input produced no speakable text after cleaning",
        );
    }

    if ext == "pcm" {
        let bytes =
            tokio::task::spawn_blocking(move || encode_openai_pcm_s16le(sample_rate, &samples))
                .await
                .unwrap_or_default();
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "audio/pcm")
            .header(header::CACHE_CONTROL, "no-store")
            .body(Body::from(bytes))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    if ext == "wav" {
        let bytes =
            match tokio::task::spawn_blocking(move || encode_wav_in_memory(sample_rate, &samples))
                .await
            {
                Ok(Ok(b)) => b,
                Ok(Err(err)) => {
                    tracing::error!("http wav encoding failed: {err}");
                    return openai_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "export_failed",
                        "audio export failed",
                    );
                }
                Err(err) => {
                    tracing::error!("http wav task failed: {err}");
                    return openai_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "export_failed",
                        "audio export failed",
                    );
                }
            };
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "audio/wav")
            .header(header::CACHE_CONTROL, "no-store")
            .body(Body::from(bytes))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    // MP3 goes through ffmpeg in spawn_blocking with an RAII temp file guard.
    let bytes = match tokio::task::spawn_blocking(move || {
        let tmp = create_export_temp_file("mp3").map_err(|e| e.to_string())?;
        let guard = TempFileGuard { path: tmp };
        let chapters = [ExportChapter {
            title: "Speech".into(),
            samples,
        }];
        export_chapters(&guard.path, sample_rate, &chapters, None).map_err(|e| e.to_string())?;
        std::fs::read(&guard.path).map_err(|e| e.to_string())
    })
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(err)) => {
            tracing::error!("http mp3 export failed: {err}");
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "export_failed",
                "audio export failed",
            );
        }
        Err(err) => {
            tracing::error!("http mp3 task failed: {err}");
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "export_failed",
                "audio export failed",
            );
        }
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/mpeg")
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from(bytes))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}
