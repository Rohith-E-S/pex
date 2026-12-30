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
        /// Optional 1-based chunk to start at (skips earlier chunks of the
        /// cleaned text's plan). Used by Studio's "play from this chunk".
        #[serde(default)]
        start_chunk: Option<usize>,
    },
    Pause,
    Resume,
    Duck,
    /// Restore playback gain after `Duck`.
    Unduck,
    /// Barge-in interrupt: fade/cancel current speech immediately and switch
    /// the voice session state to `Listening`.
    Interrupt,
    /// Update the daemon's conversational voice-mode state (used by `pex voice`,
    /// `pex listen`, and MCP `converse`).
    SetVoiceState {
        state: VoiceSessionState,
        #[serde(default)]
        mic_rms: Option<f32>,
    },
    /// Capture one live microphone utterance (VAD-segmented, echo-suppressed)
    /// and transcribe it with the active local STT model.
    Listen {
        #[serde(default)]
        timeout_ms: Option<u64>,
        #[serde(default)]
        language: Option<String>,
    },
    /// Mute or unmute microphone capture for conversational voice mode.
    SetMicMuted {
        muted: bool,
    },
    Stop,
    NextSentence,
    PrevSentence,
    /// Play the next queued chunk of the active speech.
    NextChunk,
    /// Play the previous queued chunk of the active speech.
    PrevChunk,
    /// Jump to the given 1-based chunk number of the active speech (clamped).
    SeekChunk {
        index: usize,
    },
    SetSpeed {
        speed: f32,
    },
    UnloadModel,
    /// Drop the worker immediately, cancelling any in-flight synthesis.
    UnloadNow,
    /// Cancel a running job and delete its partial temporary files.
    /// Use `"speech"` for the active playback/synthesis job.
    CancelJob {
        job_id: String,
    },
    /// Capture one dictation utterance and inject it into the focused application.
    Dictate {
        #[serde(default)]
        timeout_ms: Option<u64>,
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        submit: Option<bool>,
        #[serde(default)]
        inject_mode: Option<crate::config::DictationInjectMode>,
        #[serde(default)]
        trailing_space: Option<bool>,
        #[serde(default)]
        app_id: Option<String>,
    },
    /// Begin push-to-talk dictation capture until `StopPtt` arrives.
    StartPtt {
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        submit: Option<bool>,
        #[serde(default)]
        inject_mode: Option<crate::config::DictationInjectMode>,
        #[serde(default)]
        trailing_space: Option<bool>,
        #[serde(default)]
        app_id: Option<String>,
    },
    /// Stop active push-to-talk capture, transcribe, and inject the result.
    StopPtt,
    Status,
    ShutdownDaemon,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VoiceSessionState {
    #[default]
    Idle,
    Listening,
    Transcribing,
    Injecting,
    WaitingForAgent,
    Speaking,
    Interrupting,
}

impl std::fmt::Display for VoiceSessionState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Idle => "idle",
            Self::Listening => "listening",
            Self::Transcribing => "transcribing",
            Self::Injecting => "injecting",
            Self::WaitingForAgent => "waiting_for_agent",
            Self::Speaking => "speaking",
            Self::Interrupting => "interrupting",
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum VoiceEvent {
    StateChanged {
        voice_state: VoiceSessionState,
        phase: DaemonPhase,
        #[serde(default)]
        mic_rms: f32,
    },
    PartialTranscript {
        text: String,
    },
    Transcript {
        text: String,
        #[serde(default)]
        duration_ms: u64,
    },
    Injected {
        text: String,
        #[serde(default)]
        target_app: Option<String>,
        method: String,
        #[serde(default)]
        fallback_clipboard_only: bool,
    },
    Error {
        message: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonResponse {
    Ok {
        message: String,
    },
    // Boxed: DaemonStatus is >200 bytes and this enum is returned by value
    // on every daemon reply (clippy::large_enum_variant). Serde treats Box
    // transparently, so the wire format is unchanged.
    Status(Box<DaemonStatus>),
    Transcript {
        text: String,
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        duration_ms: u64,
    },
    DictationResult {
        text: String,
        #[serde(default)]
        target_app: Option<String>,
        method: String,
        #[serde(default)]
        submitted: bool,
        #[serde(default)]
        fallback_clipboard_only: bool,
        #[serde(default)]
        duration_ms: u64,
    },
    Error {
        message: String,
    },
}

/// What the daemon is doing right now, surfaced in [`DaemonStatus`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DaemonPhase {
    #[default]
    Idle,
    Capturing,
    LoadingModel,
    Synthesizing,
    Playing,
    Paused,
    Error(String),
}

impl DaemonPhase {
    pub fn is_idle(&self) -> bool {
        matches!(self, Self::Idle)
    }

    /// True when the phase is a terminal failure the caller should surface.
    pub fn as_error(&self) -> Option<&str> {
        match self {
            Self::Error(message) => Some(message),
            _ => None,
        }
    }
}

impl std::fmt::Display for DaemonPhase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Idle => f.write_str("idle"),
            Self::Capturing => f.write_str("capturing"),
            Self::LoadingModel => f.write_str("loading_model"),
            Self::Synthesizing => f.write_str("synthesizing"),
            Self::Playing => f.write_str("playing"),
            Self::Paused => f.write_str("paused"),
            Self::Error(message) => write!(f, "error: {message}"),
        }
    }
}

/// The transport action a play/pause gesture means for `status`, keyed on
/// the typed [`DaemonPhase`] (with the legacy `playback_state` string as a
/// fallback for older daemons). One definition shared by CLI, mini-player
/// and Studio so the same gesture behaves the same everywhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportAction {
    Pause,
    Resume,
    /// Neither playing nor paused (idle/loading/synthesizing/...).
    Idle,
}

pub fn transport_action(status: &DaemonStatus) -> TransportAction {
    if status.phase == DaemonPhase::Playing || status.playback_state.eq_ignore_ascii_case("playing")
    {
        TransportAction::Pause
    } else if status.phase == DaemonPhase::Paused
        || status.playback_state.eq_ignore_ascii_case("paused")
    {
        TransportAction::Resume
    } else {
        TransportAction::Idle
    }
}

fn default_status_speed() -> f32 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Coarse current activity. Reporting it never extends the idle-unload lease.
    #[serde(default)]
    pub phase: DaemonPhase,
    /// Whitespace-normalized start (~80 chars) of the active text.
    #[serde(default)]
    pub preview_text: Option<String>,
    /// 1-based chunk being synthesized or played; 0 when nothing is queued.
    #[serde(default)]
    pub current_chunk: usize,
    #[serde(default)]
    pub total_chunks: usize,
    /// Seconds left before the idle worker is offloaded (`None` unless counting down).
    #[serde(default)]
    pub unload_in_secs: Option<u64>,
    /// Resident memory of the live worker process; `None` while no worker runs.
    #[serde(default)]
    pub worker_rss_mb: Option<u64>,
    /// The daemon's current playback speed (the value `SetSpeed` last set,
    /// starting from `config.default_speed`). This is the single source of
    /// truth every surface displays and cycles from.
    #[serde(default = "default_status_speed")]
    pub speed: f32,
    /// Current conversational voice-mode state machine position.
    #[serde(default)]
    pub voice_state: VoiceSessionState,
    /// Latest microphone RMS energy meter reading (0.0 when inactive).
    #[serde(default)]
    pub mic_rms: f32,
    /// Whether microphone capture is muted for voice mode.
    #[serde(default)]
    pub mic_muted: bool,
    /// Most recent local STT transcript produced by the daemon.
    #[serde(default)]
    pub last_transcript: Option<String>,
    /// App id/name of the most recent dictation target window.
    #[serde(default)]
    pub last_target_app: Option<String>,
    /// Human-readable status of the most recent text injection attempt.
    #[serde(default)]
    pub inject_status: Option<String>,
    /// Streaming partial transcript text while actively capturing/transcribing.
    #[serde(default)]
    pub partial_transcript: Option<String>,
    /// Identifier of the active coding agent currently interacting with Pex.
    #[serde(default)]
    pub active_agent: Option<String>,
}

impl Default for DaemonStatus {
    fn default() -> Self {
        Self {
            pid: 0,
            loaded_model: None,
            worker_pid: None,
            model_state: String::new(),
            idle_remaining_secs: None,
            playback_state: String::new(),
            current_sentence: 0,
            total_sentences: 0,
            audio_stream_active: false,
            rss_mb: 0,
            phase: DaemonPhase::default(),
            preview_text: None,
            current_chunk: 0,
            total_chunks: 0,
            unload_in_secs: None,
            worker_rss_mb: None,
            speed: default_status_speed(),
            voice_state: VoiceSessionState::default(),
            mic_rms: 0.0,
            mic_muted: false,
            last_transcript: None,
            last_target_app: None,
            inject_status: None,
            partial_transcript: None,
            active_agent: None,
        }
    }
}

fn default_worker_true() -> bool {
    true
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
        #[serde(default)]
        exaggeration: Option<f32>,
        #[serde(default)]
        cfg_weight: Option<f32>,
        #[serde(default)]
        temperature: Option<f32>,
        #[serde(default)]
        instruct: Option<String>,
        #[serde(default = "default_worker_true")]
        natural_pauses: bool,
    },
    /// Followed immediately by a raw little-endian f32 PCM frame of
    /// `pcm_f32_le_bytes` bytes (expected mono @ `sample_rate`).
    Transcribe {
        sample_rate: u32,
        pcm_f32_le_bytes: usize,
        #[serde(default)]
        language: Option<String>,
    },
    /// Followed immediately by a raw little-endian f32 PCM frame of
    /// `pcm_f32_le_bytes` bytes (expected 16 kHz mono, 512 samples per Silero chunk).
    ScoreVad {
        #[serde(default)]
        reset: bool,
        pcm_f32_le_bytes: usize,
    },
    Cancel,
    UnloadModel,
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
    Transcript {
        text: String,
        #[serde(default)]
        language: Option<String>,
        #[serde(default)]
        duration_ms: u64,
    },
    VadScore {
        probability: f32,
    },
    Unloaded,
    Error {
        message: String,
    },
    Bye,
}

/// Largest accepted frame payload (JSON or raw audio) on daemon/worker
/// sockets. Public so every client enforces the same bound instead of
/// copying the constant.
pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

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
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("frame exceeds {MAX_FRAME_BYTES} bytes"),
        ));
    }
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
    let first = reader.read(&mut len_buf[..1]).await?;
    if first == 0 {
        return Ok(None);
    }
    reader.read_exact(&mut len_buf[1..]).await?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("frame exceeds {MAX_FRAME_BYTES} bytes"),
        ));
    }
    let mut buf = Vec::with_capacity(len.min(1024 * 1024));
    let mut limited = reader.take(len as u64);
    limited.read_to_end(&mut buf).await?;
    if buf.len() != len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "truncated frame payload: expected {len} bytes, got {}",
                buf.len()
            ),
        ));
    }
    Ok(Some(buf))
}

/// Blocking twin of [`write_json_frame`] for std-socket clients (pex-ui).
pub fn write_json_frame_sync<W, T>(writer: &mut W, msg: &T) -> std::io::Result<()>
where
    W: std::io::Write + ?Sized,
    T: Serialize,
{
    let payload = serde_json::to_vec(msg)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("frame exceeds {MAX_FRAME_BYTES} bytes"),
        ));
    }
    let len = u32::try_from(payload.len())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "frame too large"))?;
    writer.write_all(&len.to_le_bytes())?;
    writer.write_all(&payload)?;
    writer.flush()
}

/// Blocking twin of [`read_json_frame`] for std-socket clients (pex-ui).
pub fn read_json_frame_sync<R, T>(reader: &mut R) -> std::io::Result<Option<T>>
where
    R: std::io::Read + ?Sized,
    T: for<'de> Deserialize<'de>,
{
    use std::io::Read as _;
    let mut len_buf = [0u8; 4];
    let first = reader.read(&mut len_buf[..1])?;
    if first == 0 {
        return Ok(None);
    }
    reader.read_exact(&mut len_buf[1..])?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("frame exceeds {MAX_FRAME_BYTES} bytes"),
        ));
    }
    let mut buf = Vec::with_capacity(len.min(1024 * 1024));
    reader.take(len as u64).read_to_end(&mut buf)?;
    if buf.len() != len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!(
                "truncated frame payload: expected {len} bytes, got {}",
                buf.len()
            ),
        ));
    }
    let val = serde_json::from_slice(&buf)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(Some(val))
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
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Strict conversion that rejects trailing non-aligned bytes.
pub fn le_bytes_to_f32_vec_checked(bytes: &[u8]) -> std::io::Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("PCM f32 byte length {} is not a multiple of 4", bytes.len()),
        ));
    }
    Ok(le_bytes_to_f32_vec(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_requests_round_trip_through_json() {
        for request in [
            DaemonRequest::NextChunk,
            DaemonRequest::PrevChunk,
            DaemonRequest::SeekChunk { index: 3 },
            DaemonRequest::UnloadNow,
            DaemonRequest::CancelJob {
                job_id: "speech".into(),
            },
        ] {
            let json = serde_json::to_string(&request).unwrap();
            let parsed: DaemonRequest = serde_json::from_str(&json).unwrap();
            assert_eq!(
                serde_json::to_string(&parsed).unwrap(),
                json,
                "round trip for {json}"
            );
        }
        let seek = serde_json::to_string(&DaemonRequest::SeekChunk { index: 3 }).unwrap();
        assert_eq!(seek, r#"{"type":"seek_chunk","index":3}"#);
    }

    #[test]
    fn status_deserializes_from_legacy_payloads_and_round_trips_phases() {
        let legacy = r#"{"pid":1,"loaded_model":null,"worker_pid":null,"model_state":"unloaded",
            "idle_remaining_secs":null,"playback_state":"idle","current_sentence":0,
            "total_sentences":0,"audio_stream_active":false,"rss_mb":4}"#;
        let status: DaemonStatus = serde_json::from_str(legacy).unwrap();
        assert_eq!(status.phase, DaemonPhase::Idle);
        assert_eq!(status.preview_text, None);
        assert_eq!(status.current_chunk, 0);
        assert_eq!(status.total_chunks, 0);
        assert_eq!(status.unload_in_secs, None);
        assert_eq!(status.worker_rss_mb, None);

        for phase in [
            DaemonPhase::Idle,
            DaemonPhase::Capturing,
            DaemonPhase::LoadingModel,
            DaemonPhase::Synthesizing,
            DaemonPhase::Playing,
            DaemonPhase::Paused,
            DaemonPhase::Error("worker exited".into()),
        ] {
            let status = DaemonStatus {
                pid: 7,
                phase: phase.clone(),
                current_chunk: 2,
                total_chunks: 5,
                unload_in_secs: Some(42),
                worker_rss_mb: Some(120),
                ..DaemonStatus::default()
            };
            let json = serde_json::to_string(&status).unwrap();
            let parsed: DaemonStatus = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed.phase, phase);
            assert_eq!(parsed.worker_rss_mb, Some(120));
        }
    }

    #[test]
    fn phase_display_covers_every_variant() {
        assert_eq!(DaemonPhase::Idle.to_string(), "idle");
        assert_eq!(DaemonPhase::LoadingModel.to_string(), "loading_model");
        assert_eq!(DaemonPhase::Error("boom".into()).to_string(), "error: boom");
        assert_eq!(DaemonPhase::Error("boom".into()).as_error(), Some("boom"));
        assert!(DaemonPhase::Idle.is_idle());
    }

    #[test]
    fn dictation_ipc_types_round_trip_and_status_is_backward_compatible() {
        assert_eq!(VoiceSessionState::Injecting.to_string(), "injecting");
        for req in [
            DaemonRequest::Dictate {
                timeout_ms: Some(5000),
                language: Some("en".into()),
                submit: Some(true),
                inject_mode: Some(crate::config::DictationInjectMode::Clipboard),
                trailing_space: Some(false),
                app_id: Some("kitty".into()),
            },
            DaemonRequest::StartPtt {
                language: None,
                submit: Some(false),
                inject_mode: Some(crate::config::DictationInjectMode::Auto),
                trailing_space: None,
                app_id: None,
            },
            DaemonRequest::StopPtt,
        ] {
            let json = serde_json::to_string(&req).unwrap();
            let parsed: DaemonRequest = serde_json::from_str(&json).unwrap();
            assert_eq!(serde_json::to_string(&parsed).unwrap(), json);
        }

        let evt = VoiceEvent::Injected {
            text: "hello".into(),
            target_app: Some("ghostty".into()),
            method: "clipboard_wtype".into(),
            fallback_clipboard_only: false,
        };
        let evt_json = serde_json::to_string(&evt).unwrap();
        let _: VoiceEvent = serde_json::from_str(&evt_json).unwrap();
        let partial = VoiceEvent::PartialTranscript { text: "hel".into() };
        let _: VoiceEvent =
            serde_json::from_str(&serde_json::to_string(&partial).unwrap()).unwrap();

        let resp = DaemonResponse::DictationResult {
            text: "hello".into(),
            target_app: Some("ghostty".into()),
            method: "clipboard_wtype".into(),
            submitted: true,
            fallback_clipboard_only: false,
            duration_ms: 420,
        };
        let _: DaemonResponse =
            serde_json::from_str(&serde_json::to_string(&resp).unwrap()).unwrap();

        let legacy = r#"{"pid":1,"loaded_model":null,"worker_pid":null,"model_state":"unloaded",
            "idle_remaining_secs":null,"playback_state":"idle","current_sentence":0,
            "total_sentences":0,"audio_stream_active":false,"rss_mb":4}"#;
        let status: DaemonStatus = serde_json::from_str(legacy).unwrap();
        assert_eq!(status.last_target_app, None);
        assert_eq!(status.inject_status, None);
        assert_eq!(status.partial_transcript, None);
        assert_eq!(status.active_agent, None);
    }
}
