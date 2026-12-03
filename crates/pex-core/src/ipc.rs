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
    },
    Pause,
    Resume,
    Duck,
    Stop,
    NextSentence,
    PrevSentence,
    SetSpeed {
        speed: f32,
    },
    UnloadModel,
    Status,
    ShutdownDaemon,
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
