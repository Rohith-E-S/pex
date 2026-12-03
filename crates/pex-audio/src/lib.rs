use std::{
    collections::HashSet,
    fmt,
    fs::OpenOptions,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use cpal::{
    SampleFormat, SampleRate, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use pex_core::{PexError, Result};

static EXPORT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioExportFormat {
    Wav,
    Mp3,
    M4b,
}

impl AudioExportFormat {
    pub fn from_path(path: &Path) -> Result<Self> {
        match path.extension().and_then(|extension| extension.to_str()) {
            Some(extension) if extension.eq_ignore_ascii_case("wav") => Ok(Self::Wav),
            Some(extension) if extension.eq_ignore_ascii_case("mp3") => Ok(Self::Mp3),
            Some(extension) if extension.eq_ignore_ascii_case("m4b") => Ok(Self::M4b),
            _ => Err(PexError::Audio(format!(
                "unsupported audio export extension for '{}' (expected .wav, .mp3, or .m4b)",
                path.display()
            ))),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExportChapter {
    pub title: String,
    pub samples: Vec<f32>,
}

/// Build an ffmpeg FFMETADATA1 document, with chapter times in milliseconds.
pub fn build_ffmetadata(
    title: Option<&str>,
    sample_rate: u32,
    chapters: &[ExportChapter],
) -> String {
    let mut metadata = String::from(";FFMETADATA1\n");
    if let Some(title) = title {
        metadata.push_str("title=");
        metadata.push_str(&escape_ffmetadata(title));
        metadata.push('\n');
    }

    let sample_rate = u128::from(sample_rate.max(1));
    let mut samples_elapsed = 0u128;
    for chapter in chapters {
        let start_ms = samples_elapsed.saturating_mul(1000) / sample_rate;
        samples_elapsed = samples_elapsed.saturating_add(chapter.samples.len() as u128);
        let end_ms = samples_elapsed.saturating_mul(1000) / sample_rate;
        metadata.push_str("[CHAPTER]\nTIMEBASE=1/1000\nSTART=");
        metadata.push_str(&start_ms.to_string());
        metadata.push_str("\nEND=");
        metadata.push_str(&end_ms.to_string());
        metadata.push_str("\ntitle=");
        metadata.push_str(&escape_ffmetadata(&chapter.title));
        metadata.push('\n');
    }
    metadata
}

fn escape_ffmetadata(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' | '=' | ';' | '#' => {
                escaped.push('\\');
                escaped.push(ch);
            }
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\n"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

pub fn export_chapters(
    path: &Path,
    sample_rate: u32,
    chapters: &[ExportChapter],
    book_title: Option<&str>,
) -> Result<()> {
    let format = AudioExportFormat::from_path(path)?;
    let samples = chapters
        .iter()
        .flat_map(|chapter| chapter.samples.iter().copied())
        .collect::<Vec<_>>();
    match format {
        AudioExportFormat::Wav => write_wav(path, sample_rate, &samples),
        AudioExportFormat::Mp3 => {
            let sample_rate_arg = sample_rate.to_string();
            run_ffmpeg(
                path,
                &[
                    "-y",
                    "-f",
                    "f32le",
                    "-ar",
                    &sample_rate_arg,
                    "-ac",
                    "1",
                    "-i",
                    "pipe:0",
                    "-codec:a",
                    "libmp3lame",
                    "-q:a",
                    "2",
                ],
                &samples,
            )
        }
        AudioExportFormat::M4b => {
            let metadata_path =
                write_temp_metadata(&build_ffmetadata(book_title, sample_rate, chapters))?;
            let sample_rate_arg = sample_rate.to_string();
            let metadata_path_arg = metadata_path.as_os_str();
            let result = run_ffmpeg_os(
                path,
                &[
                    "-y".into(),
                    "-f".into(),
                    "f32le".into(),
                    "-ar".into(),
                    sample_rate_arg.into(),
                    "-ac".into(),
                    "1".into(),
                    "-i".into(),
                    "pipe:0".into(),
                    "-i".into(),
                    metadata_path_arg.to_owned(),
                    "-map_metadata".into(),
                    "1".into(),
                    "-codec:a".into(),
                    "aac".into(),
                    "-b:a".into(),
                    "96k".into(),
                    "-f".into(),
                    "mp4".into(),
                ],
                &samples,
            );
            let cleanup_result = std::fs::remove_file(&metadata_path).map_err(|error| {
                PexError::Audio(format!(
                    "failed to remove temporary ffmetadata file: {error}"
                ))
            });
            result.and(cleanup_result)
        }
    }
}

fn write_temp_metadata(contents: &str) -> Result<PathBuf> {
    let directory = std::env::temp_dir();
    for _ in 0..100 {
        let id = EXPORT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = directory.join(format!("pex-audio-{}-{id}.ffmetadata", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file) => {
                if let Err(error) = file.write_all(contents.as_bytes()) {
                    let _ = std::fs::remove_file(&path);
                    return Err(PexError::Audio(format!(
                        "failed to write ffmetadata: {error}"
                    )));
                }
                return Ok(path);
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(PexError::Audio(format!(
                    "failed to create ffmetadata: {error}"
                )));
            }
        }
    }
    Err(PexError::Audio(
        "could not create a unique ffmetadata file".into(),
    ))
}

fn run_ffmpeg(path: &Path, args: &[&str], samples: &[f32]) -> Result<()> {
    let owned_args = args
        .iter()
        .map(|arg| std::ffi::OsString::from(*arg))
        .collect::<Vec<_>>();
    run_ffmpeg_os(path, &owned_args, samples)
}

fn run_ffmpeg_os(path: &Path, args: &[std::ffi::OsString], samples: &[f32]) -> Result<()> {
    let mut child = Command::new("ffmpeg")
        .args(args)
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            PexError::Audio(if error.kind() == std::io::ErrorKind::NotFound {
                "ffmpeg is required to export MP3 or M4B audio but was not found on PATH".into()
            } else {
                format!("failed to start ffmpeg: {error}")
            })
        })?;
    let write_result = if let Some(mut stdin) = child.stdin.take() {
        let mut bytes = Vec::with_capacity(samples.len().saturating_mul(4));
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        stdin.write_all(&bytes)
    } else {
        Err(std::io::Error::other("ffmpeg stdin was unavailable"))
    };
    let output = child
        .wait_with_output()
        .map_err(|error| PexError::Audio(format!("failed while waiting for ffmpeg: {error}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(PexError::Audio(format!(
            "ffmpeg failed to export '{}': {}",
            path.display(),
            stderr.trim()
        )));
    }
    write_result
        .map_err(|error| PexError::Audio(format!("failed to pipe audio to ffmpeg: {error}")))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlaybackState {
    Idle,
    Playing,
    Paused,
}

impl fmt::Display for PlaybackState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Idle => "idle",
            Self::Playing => "playing",
            Self::Paused => "paused",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioSnapshot {
    pub playback_state: PlaybackState,
    pub current_paragraph: usize,
    pub total_paragraphs: usize,
    pub stream_active: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AudioSegment {
    pub paragraph_index: usize,
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

/// Linearly resample mono audio. Samples are treated as points at uniform intervals.
pub fn resample_mono(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || samples.is_empty() || from_rate == 0 || to_rate == 0 {
        return samples.to_vec();
    }
    if samples.len() == 1 {
        return samples.to_vec();
    }
    let out_len = (((samples.len() - 1) as u128 * to_rate as u128) / from_rate as u128 + 1)
        .min(usize::MAX as u128) as usize;
    (0..out_len)
        .map(|i| {
            let src = i as f64 * from_rate as f64 / to_rate as f64;
            let lo = (src.floor() as usize).min(samples.len() - 1);
            let hi = (lo + 1).min(samples.len() - 1);
            let frac = (src - lo as f64) as f32;
            samples[lo] + (samples[hi] - samples[lo]) * frac
        })
        .collect()
}

/// WSOLA-style overlap-add stretch for bridging buffered audio at a new playback speed.
/// A speed above 1 shortens the audio; a speed below 1 lengthens it.
pub fn wsola_time_stretch(samples: &[f32], sample_rate: u32, speed: f32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let speed = if speed.is_finite() {
        speed.clamp(0.5, 3.0)
    } else {
        1.0
    };
    if (speed - 1.0).abs() < f32::EPSILON {
        return samples.to_vec();
    }
    let window = ((sample_rate.max(1) as usize / 50).max(32)).min(samples.len());
    let overlap = (window / 2).max(1);
    let synth_hop = window.saturating_sub(overlap).max(1);
    let analysis_hop = (synth_hop as f32 * speed).round().max(1.0) as usize;
    if samples.len() <= window || overlap < 2 {
        let target = ((samples.len() as f64 / speed as f64).round() as usize).max(1);
        return resample_mono(samples, samples.len() as u32, target as u32);
    }
    let search = ((sample_rate.max(1) as usize) / 200).max(1);
    let capacity = ((samples.len() as f64 / speed as f64).ceil() as usize).saturating_add(window);
    let mut out = Vec::with_capacity(capacity);
    out.extend_from_slice(&samples[..window]);
    let mut previous = 0usize;
    loop {
        let expected = previous.saturating_add(analysis_hop);
        if expected.saturating_add(window) > samples.len() {
            break;
        }
        let start = expected.saturating_sub(search).max(previous + 1);
        let end = expected.saturating_add(search).min(samples.len() - window);
        let mut best = expected.min(samples.len() - window);
        let mut best_score = f64::NEG_INFINITY;
        for candidate in start..=end.max(start) {
            let mut score = 0.0f64;
            for j in 0..overlap {
                score += out[out.len() - overlap + j] as f64 * samples[candidate + j] as f64;
            }
            if score > best_score {
                best_score = score;
                best = candidate;
            }
        }
        let out_start = out.len() - overlap;
        for j in 0..overlap {
            let t = (j + 1) as f32 / (overlap + 1) as f32;
            out[out_start + j] = out[out_start + j] * (1.0 - t) + samples[best + j] * t;
        }
        out.extend_from_slice(&samples[best + overlap..best + window]);
        previous = best;
    }
    let expected_len = ((samples.len() as f64 / speed as f64).round() as usize).max(1);
    out.truncate(expected_len);
    if out.len() < expected_len {
        let fill = out.last().copied().unwrap_or(0.0);
        out.resize(expected_len, fill);
    }
    out
}

pub fn write_wav(path: &Path, sample_rate: u32, samples: &[f32]) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer =
        hound::WavWriter::create(path, spec).map_err(|e| PexError::Audio(e.to_string()))?;
    for sample in samples {
        writer
            .write_sample(*sample)
            .map_err(|e| PexError::Audio(e.to_string()))?;
    }
    writer
        .finalize()
        .map_err(|e| PexError::Audio(e.to_string()))?;
    Ok(())
}

/// Read a mono WAV file and downmix multi-channel input.
///
/// Supports float32 (the format Pex writes) and 8/16/24/32-bit PCM.
pub fn read_wav(path: &Path) -> Result<(u32, Vec<f32>)> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| PexError::Audio(format!("failed to open {}: {e}", path.display())))?;
    let spec = reader.spec();
    let samples = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| PexError::Audio(e.to_string()))?,
        hound::SampleFormat::Int => match spec.bits_per_sample {
            8 => reader
                .samples::<i8>()
                .map(|sample| sample.map(|v| v as f32 / 128.0))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| PexError::Audio(e.to_string()))?,
            16 => reader
                .samples::<i16>()
                .map(|sample| sample.map(|v| v as f32 / 32768.0))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| PexError::Audio(e.to_string()))?,
            24 => reader
                .samples::<i32>()
                .map(|sample| sample.map(|v| v as f32 / 8_388_608.0))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| PexError::Audio(e.to_string()))?,
            32 => reader
                .samples::<i32>()
                .map(|sample| sample.map(|v| v as f32 / 2_147_483_648.0))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|e| PexError::Audio(e.to_string()))?,
            bits => {
                return Err(PexError::Audio(format!(
                    "unsupported {bits}-bit PCM in {}",
                    path.display()
                )));
            }
        },
    };
    let channels = spec.channels.max(1) as usize;
    let samples = if channels == 1 {
        samples
    } else {
        samples
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    };
    Ok((spec.sample_rate, samples))
}

/// Play a WAV file through the default output device and wait for it to finish.
///
/// Intended for short UI previews; prefer `AudioPlayer` directly for speech.
pub async fn play_wav_file(path: &Path) -> Result<()> {
    play_wav_file_cancellable(path, || false).await
}

/// Like [`play_wav_file`], but stops promptly when `cancelled` returns true.
pub async fn play_wav_file_cancellable(path: &Path, cancelled: impl Fn() -> bool) -> Result<()> {
    let (sample_rate, samples) = read_wav(path)?;
    if samples.is_empty() {
        return Ok(());
    }
    let duration_secs = samples.len() as f64 / sample_rate.max(1) as f64;
    let player = AudioPlayer::new(0);
    player
        .enqueue_segments(
            vec![AudioSegment {
                paragraph_index: 0,
                sample_rate,
                samples,
            }],
            true,
        )
        .await?;
    let deadline =
        tokio::time::Instant::now() + Duration::from_secs_f64((duration_secs + 5.0).max(1.0));
    loop {
        if cancelled() {
            player.stop().await;
            return Err(PexError::Cancelled);
        }
        if player.snapshot().await.playback_state == PlaybackState::Idle {
            break;
        }
        if tokio::time::Instant::now() >= deadline {
            player.stop().await;
            return Err(PexError::Audio(format!(
                "timed out playing {}",
                path.display()
            )));
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    // Let the output device consume the final callback buffer.
    tokio::time::sleep(Duration::from_millis(80)).await;
    Ok(())
}

struct PlayerState {
    segments: Vec<AudioSegment>,
    position: usize,
    sample_offset: usize,
    playback_state: PlaybackState,
    current_paragraph: usize,
    bridge_speed: f32,
    output_sample_rate: Option<u32>,
    stream_active: bool,
}

enum StreamCommand {
    Open,
    Drop,
}

struct PlayerInner {
    state: Arc<Mutex<PlayerState>>,
    stream_tx: std::sync::mpsc::Sender<StreamCommand>,
    timer_generation: AtomicU64,
    drop_after: Duration,
    headless: bool,
}

#[derive(Clone)]
pub struct AudioPlayer {
    inner: Arc<PlayerInner>,
}

impl AudioPlayer {
    pub fn new(audio_drop_secs: u64) -> Self {
        Self::create(audio_drop_secs, false)
    }
    pub fn new_headless(audio_drop_secs: u64) -> Self {
        Self::create(audio_drop_secs, true)
    }
    fn create(audio_drop_secs: u64, headless: bool) -> Self {
        let state = Arc::new(Mutex::new(PlayerState {
            segments: Vec::new(),
            position: 0,
            sample_offset: 0,
            playback_state: PlaybackState::Idle,
            current_paragraph: 0,
            bridge_speed: 1.0,
            output_sample_rate: None,
            stream_active: false,
        }));
        let (stream_tx, stream_rx) = std::sync::mpsc::channel();
        if !headless {
            let worker_state = Arc::clone(&state);
            std::thread::Builder::new()
                .name("pex-audio-output".into())
                .spawn(move || {
                    let mut stream: Option<Stream> = None;
                    while let Ok(command) = stream_rx.recv() {
                        match command {
                            StreamCommand::Open if stream.is_none() => {
                                stream = build_stream(&worker_state);
                                let active = stream.as_ref().is_some_and(|s| s.play().is_ok());
                                if !active {
                                    stream.take();
                                    tracing::warn!(
                                        "No audio output device found; continuing with queued audio"
                                    );
                                }
                                worker_state.lock().unwrap().stream_active = active;
                            }
                            StreamCommand::Drop => {
                                stream.take();
                                let mut s = worker_state.lock().unwrap();
                                s.stream_active = false;
                                s.output_sample_rate = None;
                            }
                            _ => {}
                        }
                    }
                })
                .expect("failed to start audio output worker");
        }
        Self {
            inner: Arc::new(PlayerInner {
                state,
                stream_tx,
                timer_generation: AtomicU64::new(0),
                drop_after: Duration::from_secs(audio_drop_secs),
                headless,
            }),
        }
    }

    pub async fn enqueue_segments(
        &self,
        mut segments: Vec<AudioSegment>,
        replace_queue: bool,
    ) -> Result<()> {
        let mut prepared_rate = self.inner.state.lock().unwrap().output_sample_rate;
        loop {
            if let Some(out_rate) = prepared_rate {
                for seg in &mut segments {
                    if seg.sample_rate != out_rate {
                        seg.samples = resample_mono(&seg.samples, seg.sample_rate, out_rate);
                        seg.sample_rate = out_rate;
                    }
                }
            }
            let mut state = self.inner.state.lock().unwrap();
            if state.output_sample_rate != prepared_rate {
                prepared_rate = state.output_sample_rate;
                continue;
            }
            if replace_queue {
                state.segments = segments;
                state.position = 0;
                state.sample_offset = 0;
            } else {
                state.segments.append(&mut segments);
            }
            if state.segments.is_empty() {
                state.playback_state = PlaybackState::Idle;
                drop(state);
                self.arm_drop_timer();
                return Ok(());
            }
            state.current_paragraph = state.segments[state.position].paragraph_index;
            state.playback_state = PlaybackState::Playing;
            drop(state);
            self.ensure_stream();
            return Ok(());
        }
    }

    pub async fn pause(&self) {
        let mut s = self.inner.state.lock().unwrap();
        if s.playback_state == PlaybackState::Playing {
            s.playback_state = PlaybackState::Paused;
        }
        drop(s);
        self.arm_drop_timer();
    }
    pub async fn resume(&self) -> Result<()> {
        let mut s = self.inner.state.lock().unwrap();
        if !s.segments.is_empty() && s.position < s.segments.len() {
            s.playback_state = PlaybackState::Playing;
        }
        let should_open = s.playback_state == PlaybackState::Playing;
        drop(s);
        if should_open {
            self.ensure_stream();
        }
        Ok(())
    }
    pub async fn stop(&self) {
        let mut s = self.inner.state.lock().unwrap();
        s.playback_state = PlaybackState::Idle;
        s.segments.clear();
        s.position = 0;
        s.sample_offset = 0;
        drop(s);
        self.arm_drop_timer();
    }
    pub async fn next_paragraph(&self) {
        let mut s = self.inner.state.lock().unwrap();
        if s.position + 1 < s.segments.len() {
            s.position += 1;
            s.sample_offset = 0;
            s.current_paragraph = s.segments[s.position].paragraph_index;
        }
        drop(s);
        self.ensure_stream();
    }
    pub async fn prev_paragraph(&self) {
        let mut s = self.inner.state.lock().unwrap();
        if s.position > 0 {
            s.position -= 1;
            s.sample_offset = 0;
            s.current_paragraph = s.segments[s.position].paragraph_index;
        }
        drop(s);
        self.ensure_stream();
    }

    /// Jump to the first queued segment of `paragraph_index`.
    ///
    /// Returns false (without mutating playback) when that paragraph is not
    /// buffered yet, which is the normal case while synthesis is still streaming.
    pub async fn seek_paragraph(&self, paragraph_index: usize) -> bool {
        let (found, playing) = {
            let mut s = self.inner.state.lock().unwrap();
            let Some(position) = s
                .segments
                .iter()
                .position(|segment| segment.paragraph_index == paragraph_index)
            else {
                return false;
            };
            s.position = position;
            s.sample_offset = 0;
            s.current_paragraph = paragraph_index;
            (true, s.playback_state == PlaybackState::Playing)
        };
        if playing {
            self.ensure_stream();
        }
        found
    }
    pub async fn set_bridge_speed(&self, new_speed: f32) {
        let speed = if new_speed.is_finite() {
            new_speed.clamp(0.5, 3.0)
        } else {
            1.0
        };
        let mut s = self.inner.state.lock().unwrap();
        let old = s.bridge_speed;
        if (old - speed).abs() > f32::EPSILON && s.position < s.segments.len() {
            let pos = s.position;
            let sample_offset = s.sample_offset;
            for (i, segment) in s.segments.iter_mut().enumerate().skip(pos) {
                if i == pos {
                    let remaining = segment.samples.get(sample_offset..).unwrap_or(&[]);
                    let stretched = wsola_time_stretch(remaining, segment.sample_rate, speed / old);
                    segment.samples.truncate(sample_offset);
                    segment.samples.extend(stretched);
                } else {
                    segment.samples =
                        wsola_time_stretch(&segment.samples, segment.sample_rate, speed / old);
                }
            }
        }
        s.bridge_speed = speed;
    }
    pub async fn snapshot(&self) -> AudioSnapshot {
        let s = self.inner.state.lock().unwrap();
        let total = s
            .segments
            .iter()
            .map(|x| x.paragraph_index)
            .collect::<HashSet<_>>()
            .len();
        AudioSnapshot {
            playback_state: s.playback_state,
            current_paragraph: if total == 0 { 0 } else { s.current_paragraph },
            total_paragraphs: total,
            stream_active: s.stream_active,
        }
    }

    fn ensure_stream(&self) {
        let mut s = self.inner.state.lock().unwrap();
        if s.stream_active || s.playback_state != PlaybackState::Playing {
            return;
        }
        if self.inner.headless {
            s.stream_active = true;
            drop(s);
            self.arm_drop_timer();
            return;
        }
        let _ = self.inner.stream_tx.send(StreamCommand::Open);
        drop(s);
        self.arm_drop_timer();
    }
    fn arm_drop_timer(&self) {
        let inner = Arc::clone(&self.inner);
        let timeout = inner.drop_after;
        let generation = inner.timer_generation.fetch_add(1, Ordering::Relaxed) + 1;
        tokio::spawn(async move {
            let mut inactive_since = None;
            loop {
                if inner.timer_generation.load(Ordering::Relaxed) != generation {
                    return;
                }
                let inactive = matches!(
                    inner.state.lock().unwrap().playback_state,
                    PlaybackState::Idle | PlaybackState::Paused
                );
                if inactive {
                    let since = *inactive_since.get_or_insert_with(tokio::time::Instant::now);
                    if since.elapsed() >= timeout {
                        let mut state = inner.state.lock().unwrap();
                        if inner.timer_generation.load(Ordering::Relaxed) == generation
                            && matches!(
                                state.playback_state,
                                PlaybackState::Idle | PlaybackState::Paused
                            )
                        {
                            if inner.headless {
                                state.stream_active = false;
                            } else {
                                let _ = inner.stream_tx.send(StreamCommand::Drop);
                            }
                        }
                        return;
                    }
                } else {
                    inactive_since = None;
                }
                tokio::time::sleep(
                    Duration::from_millis(10).min(timeout.max(Duration::from_millis(1))),
                )
                .await;
            }
        });
    }
}

fn format_priority(fmt: SampleFormat) -> Option<u8> {
    match fmt {
        SampleFormat::F32 => Some(0),
        SampleFormat::I16 => Some(1),
        SampleFormat::I32 => Some(2),
        SampleFormat::U16 => Some(3),
        _ => None,
    }
}

fn rank_output_spec(
    fmt: SampleFormat,
    channels: u16,
    min_rate: u32,
    max_rate: u32,
) -> Option<((u8, u8, u8), u32)> {
    let fmt_prio = format_priority(fmt)?;
    if channels == 0 {
        return None;
    }
    let ch_prio = match channels {
        2 => 0,
        1 => 1,
        3..=8 => 2,
        _ => 3,
    };
    for (rate_idx, target) in [48_000u32, 44_100u32, 24_000u32].into_iter().enumerate() {
        if min_rate <= target && target <= max_rate {
            return Some(((fmt_prio, ch_prio, rate_idx as u8), target));
        }
    }
    let clamped = 48_000u32.clamp(min_rate, max_rate);
    Some(((fmt_prio, ch_prio, 10), clamped))
}

fn candidate_output_configs(device: &cpal::Device) -> Vec<(SampleFormat, StreamConfig)> {
    let mut ranked: Vec<((u8, u8, u8), SampleFormat, StreamConfig)> = Vec::new();
    if let Ok(ranges) = device.supported_output_configs() {
        for range in ranges {
            if let Some((score, rate)) = rank_output_spec(
                range.sample_format(),
                range.channels(),
                range.min_sample_rate().0,
                range.max_sample_rate().0,
            ) {
                let cfg = range.with_sample_rate(SampleRate(rate));
                ranked.push((score, cfg.sample_format(), cfg.into()));
            }
        }
    }
    ranked.sort_by_key(|(score, _, _)| *score);
    let mut out: Vec<(SampleFormat, StreamConfig)> =
        ranked.into_iter().map(|(_, fmt, cfg)| (fmt, cfg)).collect();
    if let Ok(default_cfg) = device.default_output_config() {
        let fmt = default_cfg.sample_format();
        if format_priority(fmt).is_some() {
            out.push((fmt, default_cfg.into()));
        }
    }
    out
}

fn resample_queued_segments(state: &mut PlayerState, out_rate: u32) {
    state.output_sample_rate = Some(out_rate);
    let pos = state.position;
    for (idx, seg) in state.segments.iter_mut().enumerate() {
        if seg.sample_rate != out_rate && seg.sample_rate > 0 {
            let old_rate = seg.sample_rate;
            seg.samples = resample_mono(&seg.samples, old_rate, out_rate);
            seg.sample_rate = out_rate;
            if idx == pos {
                state.sample_offset = ((state.sample_offset as u128 * out_rate as u128)
                    / old_rate as u128)
                    .min(seg.samples.len() as u128) as usize;
            }
        }
    }
}

fn try_build_stream(
    device: &cpal::Device,
    sample_format: SampleFormat,
    config: &StreamConfig,
    shared: &Arc<Mutex<PlayerState>>,
) -> Option<Stream> {
    let channels = config.channels as usize;
    let shared = Arc::clone(shared);
    let err_fn = |err| tracing::warn!("Audio output stream error: {err}");
    let res = match sample_format {
        SampleFormat::F32 => device.build_output_stream(
            config,
            move |out: &mut [f32], _| fill_output(out, channels, &shared, |x| x),
            err_fn,
            None,
        ),
        SampleFormat::I16 => device.build_output_stream(
            config,
            move |out: &mut [i16], _| {
                fill_output(out, channels, &shared, |x| {
                    (x.clamp(-1.0, 1.0) * i16::MAX as f32) as i16
                })
            },
            err_fn,
            None,
        ),
        SampleFormat::I32 => device.build_output_stream(
            config,
            move |out: &mut [i32], _| {
                fill_output(out, channels, &shared, |x| {
                    (x.clamp(-1.0, 1.0) as f64 * i32::MAX as f64) as i32
                })
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => device.build_output_stream(
            config,
            move |out: &mut [u16], _| {
                fill_output(out, channels, &shared, |x| {
                    ((x.clamp(-1.0, 1.0) + 1.0) * 0.5 * u16::MAX as f32) as u16
                })
            },
            err_fn,
            None,
        ),
        _ => return None,
    };
    match res {
        Ok(stream) => Some(stream),
        Err(err) => {
            tracing::warn!(
                "Audio candidate failed ({} Hz, {} ch, {:?}): {}",
                config.sample_rate.0,
                config.channels,
                sample_format,
                err
            );
            None
        }
    }
}

fn build_stream(shared: &Arc<Mutex<PlayerState>>) -> Option<Stream> {
    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let candidates = candidate_output_configs(&device);
    for (sample_format, config) in candidates {
        if let Some(stream) = try_build_stream(&device, sample_format, &config, shared) {
            let out_rate = config.sample_rate.0;
            tracing::info!(
                "Opened audio stream: {} Hz, {} ch, {:?}",
                out_rate,
                config.channels,
                sample_format
            );
            let mut state = shared.lock().unwrap();
            resample_queued_segments(&mut state, out_rate);
            return Some(stream);
        }
    }
    tracing::warn!("Could not open any audio output stream on default device");
    None
}

fn fill_output<T: Copy>(
    out: &mut [T],
    channels: usize,
    inner: &Arc<Mutex<PlayerState>>,
    convert: impl Fn(f32) -> T,
) {
    let mut state = inner.lock().unwrap();
    for frame in out.chunks_mut(channels.max(1)) {
        let sample = if state.playback_state == PlaybackState::Playing {
            loop {
                if state.position >= state.segments.len() {
                    state.playback_state = PlaybackState::Idle;
                    break 0.0;
                }
                let segment_len = state.segments[state.position].samples.len();
                if state.sample_offset < segment_len {
                    let value = state.segments[state.position].samples[state.sample_offset];
                    state.sample_offset += 1;
                    if state.sample_offset == segment_len {
                        state.position += 1;
                        state.sample_offset = 0;
                        if state.position < state.segments.len() {
                            state.current_paragraph =
                                state.segments[state.position].paragraph_index;
                        } else {
                            state.playback_state = PlaybackState::Idle;
                        }
                    }
                    break value;
                }
                state.position += 1;
                state.sample_offset = 0;
            }
        } else {
            0.0
        };
        let value = convert(sample);
        for channel in frame {
            *channel = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn export_path(extension: &str) -> PathBuf {
        let id = EXPORT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "pex-audio-export-{}-{id}.{extension}",
            std::process::id()
        ))
    }

    fn export_chapters_fixture() -> Vec<ExportChapter> {
        vec![
            ExportChapter {
                title: "Opening".into(),
                samples: vec![0.1; 800],
            },
            ExportChapter {
                title: "Second".into(),
                samples: vec![-0.1; 800],
            },
        ]
    }

    #[test]
    fn recognizes_export_extensions_case_insensitively() {
        assert_eq!(
            AudioExportFormat::from_path(Path::new("book.WAV")).unwrap(),
            AudioExportFormat::Wav
        );
        assert_eq!(
            AudioExportFormat::from_path(Path::new("book.Mp3")).unwrap(),
            AudioExportFormat::Mp3
        );
        assert_eq!(
            AudioExportFormat::from_path(Path::new("book.m4B")).unwrap(),
            AudioExportFormat::M4b
        );
        assert!(matches!(
            AudioExportFormat::from_path(Path::new("book.flac")),
            Err(PexError::Audio(_))
        ));
    }

    #[test]
    fn formats_ffmetadata_chapter_times_and_escapes_values() {
        let chapters = vec![
            ExportChapter {
                title: "Part=1; #intro\\start\nnext".into(),
                samples: vec![0.0; 1600],
            },
            ExportChapter {
                title: "End".into(),
                samples: vec![0.0; 800],
            },
        ];
        assert_eq!(
            build_ffmetadata(Some("Book=Title"), 16_000, &chapters),
            ";FFMETADATA1\ntitle=Book\\=Title\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=100\ntitle=Part\\=1\\; \\#intro\\\\start\\nnext\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=100\nEND=150\ntitle=End\n"
        );
        assert_eq!(build_ffmetadata(None, 16_000, &[]), ";FFMETADATA1\n");
    }

    #[test]
    fn reads_24_bit_pcm_at_full_scale() {
        for (bits, peak) in [(24, 8_388_607_i32), (32, i32::MAX)] {
            let path = export_path("wav");
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 16_000,
                bits_per_sample: bits,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&path, spec).unwrap();
            for sample in [peak, 0, -peak] {
                writer.write_sample(sample).unwrap();
            }
            writer.finalize().unwrap();
            let (_, samples) = read_wav(&path).unwrap();
            assert!((samples[0] - 1.0).abs() < 0.001, "{bits}-bit peak");
            assert_eq!(samples[1], 0.0);
            assert!((samples[2] + 1.0).abs() < 0.001, "{bits}-bit trough");
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn exports_concatenated_chapters_to_wav() {
        let path = export_path("wav");
        export_chapters(&path, 16_000, &export_chapters_fixture(), Some("Book")).unwrap();
        let reader = hound::WavReader::open(&path).unwrap();
        assert_eq!(reader.duration(), 1600);
        assert_eq!(reader.spec().sample_rate, 16_000);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn exports_mp3_and_m4b_when_ffmpeg_is_available() {
        if Command::new("ffmpeg")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_err()
        {
            return;
        }
        for extension in ["mp3", "m4b"] {
            let path = export_path(extension);
            export_chapters(&path, 16_000, &export_chapters_fixture(), Some("Test book"))
                .unwrap_or_else(|error| panic!("{extension} export failed: {error}"));
            assert!(std::fs::metadata(&path).unwrap().len() > 0);
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn resamples_and_preserves_exact_noop() {
        let input = [0.0, 1.0, 0.0];
        assert_eq!(resample_mono(&input, 2, 2), input);
        assert_eq!(resample_mono(&input, 2, 4), vec![0.0, 0.5, 1.0, 0.5, 0.0]);
    }
    #[test]
    fn wsola_changes_duration_and_clamps_speed() {
        let input = (0..8000)
            .map(|x| (x as f32 * 0.03).sin())
            .collect::<Vec<_>>();
        let faster = wsola_time_stretch(&input, 16_000, 2.0);
        let slower = wsola_time_stretch(&input, 16_000, 0.5);
        assert!((faster.len() as isize - 4000).abs() < 400);
        assert!((slower.len() as isize - 16000).abs() < 400);
        assert_eq!(
            wsola_time_stretch(&input, 16_000, 99.0).len(),
            wsola_time_stretch(&input, 16_000, 3.0).len()
        );
        assert!(faster.iter().all(|x| x.is_finite()));
    }
    #[test]
    fn writes_float_wav() {
        let path = std::env::temp_dir().join(format!("pex-audio-{}.wav", std::process::id()));
        write_wav(&path, 16_000, &[0.0, 0.5, -0.5]).unwrap();
        let (rate, samples) = read_wav(&path).unwrap();
        assert_eq!(rate, 16_000);
        assert_eq!(samples, vec![0.0, 0.5, -0.5]);
        let mut reader = hound::WavReader::open(&path).unwrap();
        assert_eq!(reader.spec().sample_format, hound::SampleFormat::Float);
        assert_eq!(reader.spec().sample_rate, 16_000);
        assert_eq!(
            reader
                .samples::<f32>()
                .collect::<std::result::Result<Vec<_>, _>>()
                .unwrap(),
            vec![0.0, 0.5, -0.5]
        );
        std::fs::remove_file(path).unwrap();
    }
    fn segments() -> Vec<AudioSegment> {
        (0..3)
            .map(|i| AudioSegment {
                paragraph_index: i + 10,
                sample_rate: 16_000,
                samples: vec![0.0; 100],
            })
            .collect()
    }
    #[tokio::test]
    async fn paragraph_seek_updates_snapshot() {
        let player = AudioPlayer::new_headless(10);
        player.enqueue_segments(segments(), true).await.unwrap();
        assert_eq!(player.snapshot().await.current_paragraph, 10);
        player.next_paragraph().await;
        assert_eq!(player.snapshot().await.current_paragraph, 11);
        player.next_paragraph().await;
        assert_eq!(player.snapshot().await.current_paragraph, 12);
        player.next_paragraph().await;
        assert_eq!(player.snapshot().await.current_paragraph, 12);
        player.prev_paragraph().await;
        assert_eq!(player.snapshot().await.current_paragraph, 11);
    }

    #[tokio::test]
    async fn seek_paragraph_jumps_back_and_reports_unbuffered() {
        let player = AudioPlayer::new_headless(10);
        player.enqueue_segments(segments(), true).await.unwrap();
        player.next_paragraph().await;
        player.next_paragraph().await;
        assert_eq!(player.snapshot().await.current_paragraph, 12);

        assert!(player.seek_paragraph(10).await);
        let snapshot = player.snapshot().await;
        assert_eq!(snapshot.current_paragraph, 10);
        assert_eq!(snapshot.playback_state, PlaybackState::Playing);

        // Seeking to the already-current paragraph restarts it at offset 0.
        assert!(player.seek_paragraph(10).await);
        assert_eq!(player.snapshot().await.current_paragraph, 10);

        // Unknown paragraph: no mutation, false return.
        assert!(!player.seek_paragraph(99).await);
        let after = player.snapshot().await;
        assert_eq!(after.current_paragraph, 10);
        assert_eq!(after.playback_state, PlaybackState::Playing);
    }
    #[tokio::test]
    async fn drops_headless_stream_after_idle_timeout() {
        let player = AudioPlayer::create_with_duration(Duration::from_millis(50), true);
        player.enqueue_segments(segments(), true).await.unwrap();
        assert!(player.snapshot().await.stream_active);
        player.pause().await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        let snapshot = player.snapshot().await;
        assert!(!snapshot.stream_active);
        assert_eq!(snapshot.playback_state, PlaybackState::Paused);
        player.resume().await.unwrap();
        assert!(player.snapshot().await.stream_active);
        player.stop().await;
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!player.snapshot().await.stream_active);
    }

    #[test]
    fn resamples_queued_segments_on_stream_open() {
        let mut state = PlayerState {
            segments: vec![AudioSegment {
                paragraph_index: 0,
                sample_rate: 24_000,
                samples: vec![0.25; 24_000],
            }],
            position: 0,
            sample_offset: 12_000,
            playback_state: PlaybackState::Playing,
            current_paragraph: 0,
            bridge_speed: 1.0,
            output_sample_rate: None,
            stream_active: false,
        };
        resample_queued_segments(&mut state, 48_000);
        assert_eq!(state.output_sample_rate, Some(48_000));
        assert_eq!(state.segments[0].sample_rate, 48_000);
        assert!(state.segments[0].samples.len() >= 47_998);
        assert_eq!(state.sample_offset, 24_000);
    }

    #[tokio::test]
    async fn enqueue_does_not_re_stretch_after_bridge_speed() {
        let player = AudioPlayer::new_headless(10);
        player
            .enqueue_segments(
                vec![AudioSegment {
                    paragraph_index: 0,
                    sample_rate: 24_000,
                    samples: vec![0.1; 4_800],
                }],
                true,
            )
            .await
            .unwrap();
        player.set_bridge_speed(0.8).await;
        let len_after_bridge = player.inner.state.lock().unwrap().segments[0].samples.len();
        player
            .enqueue_segments(
                vec![AudioSegment {
                    paragraph_index: 1,
                    sample_rate: 24_000,
                    samples: vec![0.1; 4_800],
                }],
                false,
            )
            .await
            .unwrap();
        let state = player.inner.state.lock().unwrap();
        assert_eq!(state.segments[0].samples.len(), len_after_bridge);
        assert_eq!(state.segments[1].samples.len(), 4_800);
    }

    #[test]
    fn ranks_output_specs_with_i32_and_standard_rate_preference() {
        let i32_48k = rank_output_spec(SampleFormat::I32, 2, 16_000, 384_000).unwrap();
        assert_eq!(i32_48k.1, 48_000);
        let f32_48k = rank_output_spec(SampleFormat::F32, 2, 44_100, 192_000).unwrap();
        assert_eq!(f32_48k.1, 48_000);
        assert!(f32_48k.0 < i32_48k.0);
        assert!(rank_output_spec(SampleFormat::F64, 2, 48_000, 48_000).is_none());
        assert!(rank_output_spec(SampleFormat::F32, 0, 48_000, 48_000).is_none());
    }
}

impl AudioPlayer {
    #[cfg(test)]
    fn create_with_duration(drop_after: Duration, headless: bool) -> Self {
        // Construct directly so timer behavior can be tested without waiting seconds.
        Self {
            inner: Arc::new(PlayerInner {
                state: Arc::new(Mutex::new(PlayerState {
                    segments: Vec::new(),
                    position: 0,
                    sample_offset: 0,
                    playback_state: PlaybackState::Idle,
                    current_paragraph: 0,
                    bridge_speed: 1.0,
                    output_sample_rate: None,
                    stream_active: false,
                })),
                stream_tx: std::sync::mpsc::channel().0,
                timer_generation: AtomicU64::new(0),
                drop_after,
                headless,
            }),
        }
    }
}
