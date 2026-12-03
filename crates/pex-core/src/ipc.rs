use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonRequest {
    Speak {
        text: String,
        model_id: Option<String>,
        voice: Option<String>,
        speed: Option<f32>,
        #[serde(default)]
        app_id: Option<String>,
        #[serde(default)]
        coalesce: bool,
        /// Zero-based paragraph chunk to start playback from. Chunks before it
        /// are skipped during synthesis, so the daemon never seeks backwards
        /// into audio that is not buffered yet.
        #[serde(default)]
        start_chunk: Option<usize>,
    },
    Pause,
    Resume,
    Duck,
    Stop,
    NextSentence,
    PrevSentence,
    /// Jump to the next paragraph chunk of the active speech.
    NextChunk,
    /// Jump to the previous paragraph chunk of the active speech.
    PrevChunk,
    /// Jump to a specific zero-based paragraph chunk, if it is still buffered.
    SeekChunk {
        index: usize,
    },
    /// Release leases and unload the model immediately, ignoring the idle timer.
    UnloadNow,
    /// Cancel a background job (download/export) registered in `pex_core::jobs`.
    CancelJob {
        id: String,
    },
    SetSpeed {
        speed: f32,
    },
    UnloadModel,
    Status,
    ShutdownDaemon,
}

/// Coarse, UI-facing phase of the speak pipeline.
///
/// Derived by the daemon from audio playback, background speech tasks and the
/// lifecycle snapshot. Error carries the last reported failure string.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechPhase {
    #[default]
    Idle,
    Capturing,
    LoadingModel,
    Synthesizing,
    Playing,
    Paused,
    Error(String),
}

impl SpeechPhase {
    /// True while the pipeline holds (or is about to hold) a model lease or audio stream.
    pub fn is_active(&self) -> bool {
        matches!(
            self,
            Self::Capturing
                | Self::LoadingModel
                | Self::Synthesizing
                | Self::Playing
                | Self::Paused
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonResponse {
    Ok { message: String },
    Status(DaemonStatus),
    Error { message: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub pid: u32,
    pub loaded_model: Option<String>,
    pub worker_pid: Option<u32>,
    pub model_state: String,
    pub idle_remaining_secs: Option<u64>,
    pub playback_state: String,
    pub current_sentence: usize,
    pub total_sentences: usize,
    pub audio_stream_active: bool,
    pub rss_mb: u64,
    /// Live pipeline phase. Older daemons omit this field (`Idle`).
    #[serde(default)]
    pub phase: SpeechPhase,
    /// Short whitespace-collapsed preview of the text being spoken, when known.
    #[serde(default)]
    pub preview_text: Option<String>,
    /// Zero-based index of the chunk currently being spoken.
    ///
    /// Chunks match `pex_core::chunking` (one `SpeechChunk` per paragraph), so
    /// this is the paragraph chunk index. `current_sentence`/`total_sentences`
    /// remain for older consumers.
    #[serde(default)]
    pub current_chunk: usize,
    /// Total chunk count for the active speech; `0` when nothing has been queued.
    #[serde(default)]
    pub total_chunks: usize,
    /// Seconds left before the idle timer offloads the model, when warm-idle.
    #[serde(default)]
    pub unload_in_secs: Option<u64>,
    /// Resident set size of the worker process in MB, when a worker is running.
    #[serde(default)]
    pub worker_rss_mb: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerRequest {
    LoadModel {
        model_id: String,
        model_dir: String,
        use_gpu: bool,
        threads: usize,
    },
    Synthesize {
        text: String,
        voice: String,
        speed: f32,
        #[serde(default)]
        reference_audio: Option<String>,
        #[serde(default)]
        reference_text: Option<String>,
    },
    Shutdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerResponse {
    Loaded {
        model_id: String,
        sample_rate: u32,
        backend: String,
    },
    AudioChunk {
        sample_rate: u32,
        pcm_f32_le_bytes: usize,
    },
    Error {
        message: String,
    },
    Bye,
}

const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

pub async fn write_json_frame<W, T>(writer: &mut W, msg: &T) -> std::io::Result<()>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    let payload = serde_json::to_vec(msg)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    write_raw_frame(writer, &payload).await
}

pub async fn read_json_frame<R, T>(reader: &mut R) -> std::io::Result<Option<T>>
where
    R: AsyncRead + Unpin,
    T: for<'de> Deserialize<'de>,
{
    let Some(bytes) = read_raw_frame(reader).await? else {
        return Ok(None);
    };
    let val = serde_json::from_slice(&bytes)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(Some(val))
}

pub async fn write_raw_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    bytes: &[u8],
) -> std::io::Result<()> {
    let len = u32::try_from(bytes.len())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "frame too large"))?;
    writer.write_all(&len.to_le_bytes()).await?;
    writer.write_all(bytes).await?;
    writer.flush().await
}

pub async fn read_raw_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> std::io::Result<Option<Vec<u8>>> {
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("frame exceeds {MAX_FRAME_BYTES} bytes"),
        ));
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).await?;
    Ok(Some(buf))
}

pub fn f32_slice_to_le_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

pub fn le_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn status() -> DaemonStatus {
        DaemonStatus {
            pid: 7,
            loaded_model: Some("kokoro-82m-int8".into()),
            worker_pid: Some(8),
            model_state: "active (1 leases)".into(),
            idle_remaining_secs: None,
            playback_state: "playing".into(),
            current_sentence: 2,
            total_sentences: 3,
            audio_stream_active: true,
            rss_mb: 42,
            phase: SpeechPhase::Synthesizing,
            preview_text: Some("hello there".into()),
            current_chunk: 2,
            total_chunks: 3,
            unload_in_secs: Some(45),
            worker_rss_mb: Some(210),
        }
    }

    #[test]
    fn round_trips_new_requests() {
        let requests = [
            DaemonRequest::NextChunk,
            DaemonRequest::PrevChunk,
            DaemonRequest::SeekChunk { index: 4 },
            DaemonRequest::UnloadNow,
            DaemonRequest::CancelJob {
                id: "download:kokoro".into(),
            },
        ];
        for request in requests {
            let encoded = serde_json::to_string(&request).unwrap();
            let decoded: DaemonRequest = serde_json::from_str(&encoded).unwrap();
            assert_eq!(
                serde_json::to_value(&decoded).unwrap(),
                serde_json::to_value(&request).unwrap()
            );
        }
        assert_eq!(
            serde_json::to_value(DaemonRequest::SeekChunk { index: 2 }).unwrap(),
            json!({"type": "seek_chunk", "index": 2})
        );
    }

    #[test]
    fn round_trips_status_with_new_fields() {
        let encoded = serde_json::to_string(&status()).unwrap();
        let decoded: DaemonStatus = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.phase, SpeechPhase::Synthesizing);
        assert_eq!(decoded.preview_text.as_deref(), Some("hello there"));
        assert_eq!(decoded.current_chunk, 2);
        assert_eq!(decoded.total_chunks, 3);
        assert_eq!(decoded.unload_in_secs, Some(45));
        assert_eq!(decoded.worker_rss_mb, Some(210));
        assert_eq!(decoded.current_sentence, 2);
        assert_eq!(decoded.total_sentences, 3);
    }

    #[test]
    fn status_from_older_daemon_defaults_new_fields() {
        let legacy = json!({
            "pid": 1,
            "loaded_model": null,
            "worker_pid": null,
            "model_state": "unloaded",
            "idle_remaining_secs": null,
            "playback_state": "idle",
            "current_sentence": 0,
            "total_sentences": 0,
            "audio_stream_active": false,
            "rss_mb": 12,
        });
        let decoded: DaemonStatus = serde_json::from_value(legacy).unwrap();
        assert_eq!(decoded.phase, SpeechPhase::Idle);
        assert_eq!(decoded.preview_text, None);
        assert_eq!(decoded.current_chunk, 0);
        assert_eq!(decoded.total_chunks, 0);
        assert_eq!(decoded.unload_in_secs, None);
        assert_eq!(decoded.worker_rss_mb, None);
        assert_eq!(decoded.rss_mb, 12);
    }

    #[test]
    fn speech_phase_serializes_snake_case_and_reports_active() {
        assert_eq!(
            serde_json::to_value(SpeechPhase::Idle).unwrap(),
            Value::String("idle".into())
        );
        assert_eq!(
            serde_json::to_value(SpeechPhase::LoadingModel).unwrap(),
            Value::String("loading_model".into())
        );
        assert_eq!(
            serde_json::to_value(SpeechPhase::Error("boom".into())).unwrap(),
            json!({ "error": "boom" })
        );
        for phase in [
            SpeechPhase::Capturing,
            SpeechPhase::LoadingModel,
            SpeechPhase::Synthesizing,
            SpeechPhase::Playing,
            SpeechPhase::Paused,
        ] {
            assert!(phase.is_active(), "{phase:?} should be active");
        }
        for phase in [SpeechPhase::Idle, SpeechPhase::Error("boom".into())] {
            assert!(!phase.is_active(), "{phase:?} should be inactive");
        }
        let decoded: SpeechPhase = serde_json::from_value(json!({"error": "boom"})).unwrap();
        assert_eq!(decoded, SpeechPhase::Error("boom".into()));
    }
}
