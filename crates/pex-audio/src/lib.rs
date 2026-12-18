use std::{
    collections::HashSet,
    fmt,
    fs::{File, OpenOptions},
    io::{Read, Write},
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

/// One chapter already synthesized and spilled to a temporary WAV file,
/// so a multi-chapter export never holds more than one chapter in RAM.
#[derive(Clone, Debug, PartialEq)]
pub struct SpilledChapter {
    pub title: String,
    pub path: PathBuf,
    pub sample_count: usize,
}

/// Build an ffmpeg FFMETADATA1 document, with chapter times in milliseconds.
pub fn build_ffmetadata(
    title: Option<&str>,
    sample_rate: u32,
    chapters: &[ExportChapter],
) -> String {
    build_ffmetadata_counts(
        title,
        sample_rate,
        chapters
            .iter()
            .map(|chapter| (chapter.title.as_str(), chapter.samples.len())),
    )
}

fn build_ffmetadata_counts<'a>(
    title: Option<&str>,
    sample_rate: u32,
    chapters: impl Iterator<Item = (&'a str, usize)>,
) -> String {
    let mut metadata = String::from(";FFMETADATA1\n");
    if let Some(title) = title {
        metadata.push_str("title=");
        metadata.push_str(&escape_ffmetadata(title));
        metadata.push('\n');
    }

    let sample_rate = u128::from(sample_rate.max(1));
    let mut samples_elapsed = 0u128;
    for (chapter_title, sample_count) in chapters {
        let start_ms = samples_elapsed.saturating_mul(1000) / sample_rate;
        samples_elapsed = samples_elapsed.saturating_add(sample_count as u128);
        let end_ms = samples_elapsed.saturating_mul(1000) / sample_rate;
        metadata.push_str("[CHAPTER]\nTIMEBASE=1/1000\nSTART=");
        metadata.push_str(&start_ms.to_string());
        metadata.push_str("\nEND=");
        metadata.push_str(&end_ms.to_string());
        metadata.push_str("\ntitle=");
        metadata.push_str(&escape_ffmetadata(chapter_title));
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
    // Write to a sibling temp file and rename on success, so a failed or
    // interrupted export never truncates a previous good file at `path`.
    let temp = atomic_export_temp_path(path)?;
    let result = write_export_chapters(&temp, sample_rate, chapters, book_title);
    finish_atomic_export(temp, path, result)
}

fn write_export_chapters(
    path: &Path,
    sample_rate: u32,
    chapters: &[ExportChapter],
    book_title: Option<&str>,
) -> Result<()> {
    let format = AudioExportFormat::from_path(path)?;
    match format {
        AudioExportFormat::Wav => {
            let spec = wav_spec(sample_rate);
            let mut writer =
                hound::WavWriter::create(path, spec).map_err(|e| PexError::Audio(e.to_string()))?;
            for chapter in chapters {
                for sample in &chapter.samples {
                    writer
                        .write_sample(*sample)
                        .map_err(|e| PexError::Audio(e.to_string()))?;
                }
            }
            writer
                .finalize()
                .map_err(|e| PexError::Audio(e.to_string()))?;
            Ok(())
        }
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
                |stdin| write_chapters_to_ffmpeg(stdin, chapters),
            )
        }
        AudioExportFormat::M4b => run_ffmpeg_m4b(
            path,
            sample_rate,
            build_ffmetadata(book_title, sample_rate, chapters),
            |stdin| write_chapters_to_ffmpeg(stdin, chapters),
        ),
    }
}

/// Export chapters that were spilled to temporary WAV files, never holding
/// more than one chunk of samples in RAM. Every spill must be a mono float
/// WAV at `sample_rate` with exactly `sample_count` samples.
pub fn export_spilled_chapters(
    path: &Path,
    sample_rate: u32,
    chapters: &[SpilledChapter],
    book_title: Option<&str>,
) -> Result<()> {
    validate_spilled_chapters(sample_rate, chapters)?;
    let temp = atomic_export_temp_path(path)?;
    let result = write_export_spilled_chapters(&temp, sample_rate, chapters, book_title);
    finish_atomic_export(temp, path, result)
}

fn write_export_spilled_chapters(
    path: &Path,
    sample_rate: u32,
    chapters: &[SpilledChapter],
    book_title: Option<&str>,
) -> Result<()> {
    let format = AudioExportFormat::from_path(path)?;
    match format {
        AudioExportFormat::Wav => {
            let spec = wav_spec(sample_rate);
            let mut writer =
                hound::WavWriter::create(path, spec).map_err(|e| PexError::Audio(e.to_string()))?;
            for chapter in chapters {
                let mut reader = hound::WavReader::open(&chapter.path).map_err(|e| {
                    PexError::Audio(format!(
                        "failed to open spilled chapter '{}' ({}): {e}",
                        chapter.title,
                        chapter.path.display()
                    ))
                })?;
                for sample in reader.samples::<f32>() {
                    let sample = sample.map_err(|e| PexError::Audio(e.to_string()))?;
                    writer
                        .write_sample(sample)
                        .map_err(|e| PexError::Audio(e.to_string()))?;
                }
            }
            writer
                .finalize()
                .map_err(|e| PexError::Audio(e.to_string()))?;
            Ok(())
        }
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
                |stdin| write_spilled_to_ffmpeg(stdin, chapters),
            )
        }
        AudioExportFormat::M4b => run_ffmpeg_m4b(
            path,
            sample_rate,
            build_ffmetadata_counts(
                book_title,
                sample_rate,
                chapters
                    .iter()
                    .map(|chapter| (chapter.title.as_str(), chapter.sample_count)),
            ),
            |stdin| write_spilled_to_ffmpeg(stdin, chapters),
        ),
    }
}

/// Sibling temp path for an in-progress export, keeping the final
/// extension (ffmpeg infers the muxer from it for MP3).
fn atomic_export_temp_path(path: &Path) -> Result<PathBuf> {
    let id = EXPORT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("pex-export");
    let extension = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let file_name = if extension.is_empty() {
        format!(".{stem}.tmp-{}-{id}", std::process::id())
    } else {
        format!(".{stem}.tmp-{}-{id}.{extension}", std::process::id())
    };
    Ok(match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
        _ => PathBuf::from(file_name),
    })
}

fn finish_atomic_export(temp: PathBuf, path: &Path, result: Result<()>) -> Result<()> {
    match result {
        Ok(()) => std::fs::rename(&temp, path).map_err(|e| {
            PexError::Audio(format!("failed to save export to {}: {e}", path.display()))
        }),
        Err(error) => {
            let _ = std::fs::remove_file(&temp);
            Err(error)
        }
    }
}

fn wav_spec(sample_rate: u32) -> hound::WavSpec {
    hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    }
}

fn validate_spilled_chapters(sample_rate: u32, chapters: &[SpilledChapter]) -> Result<()> {
    for chapter in chapters {
        let reader = hound::WavReader::open(&chapter.path).map_err(|e| {
            PexError::Audio(format!(
                "failed to open spilled chapter '{}' ({}): {e}",
                chapter.title,
                chapter.path.display()
            ))
        })?;
        let spec = reader.spec();
        if spec.sample_rate != sample_rate {
            return Err(PexError::Audio(format!(
                "spilled chapter '{}' sample rate {} does not match export sample rate {sample_rate} ({})",
                chapter.title,
                spec.sample_rate,
                chapter.path.display()
            )));
        }
        if spec.channels != 1 || spec.sample_format != hound::SampleFormat::Float {
            return Err(PexError::Audio(format!(
                "spilled chapter '{}' must be mono float WAV, got {} channel(s) {:?} ({})",
                chapter.title,
                spec.channels,
                spec.sample_format,
                chapter.path.display()
            )));
        }
        let duration = reader.duration() as usize;
        if duration != chapter.sample_count {
            return Err(PexError::Audio(format!(
                "spilled chapter '{}' has {duration} samples but {} were recorded ({})",
                chapter.title,
                chapter.sample_count,
                chapter.path.display()
            )));
        }
    }
    Ok(())
}

fn write_chapters_to_ffmpeg(
    stdin: &mut dyn Write,
    chapters: &[ExportChapter],
) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(FFMPEG_STDIN_CHUNK_SAMPLES * 4);
    for chapter in chapters {
        for chunk in chapter.samples.chunks(FFMPEG_STDIN_CHUNK_SAMPLES) {
            bytes.clear();
            for sample in chunk {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
            stdin.write_all(&bytes)?;
        }
    }
    Ok(())
}

fn write_spilled_to_ffmpeg(
    stdin: &mut dyn Write,
    chapters: &[SpilledChapter],
) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(FFMPEG_STDIN_CHUNK_SAMPLES * 4);
    let mut buffered = 0usize;
    for chapter in chapters {
        let mut reader = hound::WavReader::open(&chapter.path).map_err(|e| {
            std::io::Error::other(format!(
                "failed to open spilled chapter '{}' ({}): {e}",
                chapter.title,
                chapter.path.display()
            ))
        })?;
        for sample in reader.samples::<f32>() {
            let sample = sample.map_err(std::io::Error::other)?;
            bytes.extend_from_slice(&sample.to_le_bytes());
            buffered += 1;
            if buffered == FFMPEG_STDIN_CHUNK_SAMPLES {
                stdin.write_all(&bytes)?;
                bytes.clear();
                buffered = 0;
            }
        }
    }
    if !bytes.is_empty() {
        stdin.write_all(&bytes)?;
    }
    Ok(())
}

fn run_ffmpeg_m4b<F>(
    path: &Path,
    sample_rate: u32,
    metadata: String,
    write_samples: F,
) -> Result<()>
where
    F: FnOnce(&mut dyn Write) -> std::io::Result<()> + Send,
{
    let metadata_path = write_temp_metadata(&metadata)?;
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
        write_samples,
    );
    let cleanup_result = std::fs::remove_file(&metadata_path).map_err(|error| {
        PexError::Audio(format!(
            "failed to remove temporary ffmetadata file: {error}"
        ))
    });
    result.and(cleanup_result)
}

fn write_temp_metadata(contents: &str) -> Result<PathBuf> {
    let directory = std::env::temp_dir();
    for _ in 0..100 {
        let id = EXPORT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = directory.join(format!("pex-audio-{}-{id}.ffmetadata", std::process::id()));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&path) {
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

fn run_ffmpeg<F>(path: &Path, args: &[&str], write_samples: F) -> Result<()>
where
    F: FnOnce(&mut dyn Write) -> std::io::Result<()> + Send,
{
    let owned_args = args
        .iter()
        .map(|arg| std::ffi::OsString::from(*arg))
        .collect::<Vec<_>>();
    run_ffmpeg_os(path, &owned_args, write_samples)
}

/// Number of samples encoded per stdin write on the ffmpeg writer thread.
const FFMPEG_STDIN_CHUNK_SAMPLES: usize = 8192;
/// Bytes of trailing ffmpeg stderr retained for the failure message.
const FFMPEG_STDERR_TAIL_BYTES: usize = 8192;

fn run_ffmpeg_os<F>(path: &Path, args: &[std::ffi::OsString], write_samples: F) -> Result<()>
where
    F: FnOnce(&mut dyn Write) -> std::io::Result<()> + Send,
{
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
    // Write stdin and drain stderr on scoped threads concurrently with
    // `child.wait()`. Writing stdin on this thread before draining stderr
    // deadlocks on long exports: ffmpeg's progress output fills the stderr
    // pipe while we are still blocked writing stdin. `wait_with_output`
    // cannot be used because it consumes the stdin handle, so stdin is
    // taken for the writer thread and stderr for the reader thread first.
    std::thread::scope(|scope| {
        let writer_thread = child.stdin.take().map(|mut stdin| {
            scope.spawn(move || -> std::io::Result<()> { write_samples(&mut stdin) })
        });
        let stderr_thread = child.stderr.take().map(|mut stderr| {
            scope.spawn(move || {
                let mut tail: Vec<u8> = Vec::new();
                let mut buffer = [0u8; 4096];
                loop {
                    match stderr.read(&mut buffer) {
                        Ok(0) | Err(_) => break,
                        Ok(read) => {
                            tail.extend_from_slice(&buffer[..read]);
                            if tail.len() > FFMPEG_STDERR_TAIL_BYTES {
                                tail.drain(0..tail.len() - FFMPEG_STDERR_TAIL_BYTES);
                            }
                        }
                    }
                }
                tail
            })
        });
        let status = match child.wait() {
            Ok(status) => status,
            Err(error) => {
                let _ = child.kill();
                let _ = writer_thread.map(|thread| thread.join());
                let _ = stderr_thread.map(|thread| thread.join());
                return Err(PexError::Audio(format!(
                    "failed while waiting for ffmpeg: {error}"
                )));
            }
        };
        let stderr = stderr_thread
            .and_then(|thread| thread.join().ok())
            .unwrap_or_default();
        // Surface a stdin write failure only when ffmpeg itself succeeded,
        // matching the previous `write_result` semantics.
        let write_result = match writer_thread {
            Some(thread) => thread
                .join()
                .unwrap_or_else(|_| Err(std::io::Error::other("ffmpeg writer thread panicked"))),
            None => Err(std::io::Error::other("ffmpeg stdin was unavailable")),
        };
        if !status.success() {
            let stderr = String::from_utf8_lossy(&stderr);
            return Err(PexError::Audio(format!(
                "ffmpeg failed to export '{}': {}",
                path.display(),
                stderr.trim()
            )));
        }
        write_result
            .map_err(|error| PexError::Audio(format!("failed to pipe audio to ffmpeg: {error}")))
    })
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
    /// 1-based index of the chunk (queued segment) being played; 0 when the queue is empty.
    pub current_chunk: usize,
    pub total_chunks: usize,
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
    let file = File::create(path).map_err(|e| PexError::Audio(e.to_string()))?;
    write_wav_to(file, sample_rate, samples)
}

/// Write mono float WAV samples to an already-open writer (e.g. a
/// `create_new` spill file), so callers never reopen a reserved path.
pub fn write_wav_to<W: Write + std::io::Seek>(
    writer: W,
    sample_rate: u32,
    samples: &[f32],
) -> Result<()> {
    let spec = wav_spec(sample_rate);
    let mut writer =
        hound::WavWriter::new(writer, spec).map_err(|e| PexError::Audio(e.to_string()))?;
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

struct PlayerState {
    segments: Vec<AudioSegment>,
    /// Cached count of distinct paragraph indexes in `segments`.
    ///
    /// Recomputed only when segments are replaced/appended (`enqueue_segments`)
    /// or cleared (`stop`), so `snapshot()` never rebuilds it on a status poll.
    total_paragraphs: usize,
    position: usize,
    sample_offset: usize,
    playback_state: PlaybackState,
    current_paragraph: usize,
    bridge_speed: f32,
    output_sample_rate: Option<u32>,
    stream_active: bool,
}

/// Count distinct paragraph indexes in a queue. Only called when the queue
/// changes, never from `snapshot()`.
fn count_total_paragraphs(segments: &[AudioSegment]) -> usize {
    segments
        .iter()
        .map(|segment| segment.paragraph_index)
        .collect::<HashSet<_>>()
        .len()
}

enum StreamCommand {
    Open,
    Drop,
}

struct PlayerInner {
    state: Arc<Mutex<PlayerState>>,
    stream_tx: std::sync::mpsc::Sender<StreamCommand>,
    timer_generation: AtomicU64,
    /// Idle drop timeout in milliseconds; updatable via `set_drop_after`.
    drop_after_ms: AtomicU64,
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
            total_paragraphs: 0,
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
            let spawned = std::thread::Builder::new()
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
                                worker_state
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .stream_active = active;
                            }
                            StreamCommand::Drop => {
                                stream.take();
                                let mut s = worker_state
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                s.stream_active = false;
                                s.output_sample_rate = None;
                            }
                            _ => {}
                        }
                    }
                });
            if let Err(error) = spawned {
                // No output thread: queued audio simply never plays sound
                // (the no-device path), instead of crashing the daemon.
                tracing::error!("failed to start audio output worker: {error}");
            }
        }
        Self {
            inner: Arc::new(PlayerInner {
                state,
                stream_tx,
                timer_generation: AtomicU64::new(0),
                drop_after_ms: AtomicU64::new(
                    u64::try_from(Duration::from_secs(audio_drop_secs).as_millis())
                        .unwrap_or(u64::MAX),
                ),
                headless,
            }),
        }
    }

    /// Update the idle drop timeout used by future `arm_drop_timer` calls
    /// (hot reload). Timers already armed keep the timeout they read.
    pub fn set_drop_after(&self, timeout: Duration) {
        self.inner.drop_after_ms.store(
            u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
    }

    pub async fn enqueue_segments(
        &self,
        mut segments: Vec<AudioSegment>,
        replace_queue: bool,
    ) -> Result<()> {
        let mut prepared_rate = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .output_sample_rate;
        loop {
            if let Some(out_rate) = prepared_rate {
                for seg in &mut segments {
                    if seg.sample_rate != out_rate {
                        seg.samples = resample_mono(&seg.samples, seg.sample_rate, out_rate);
                        seg.sample_rate = out_rate;
                    }
                }
            }
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
            state.total_paragraphs = count_total_paragraphs(&state.segments);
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
        let mut s = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.playback_state == PlaybackState::Playing {
            s.playback_state = PlaybackState::Paused;
        }
        drop(s);
        self.arm_drop_timer();
    }
    pub async fn resume(&self) -> Result<()> {
        let mut s = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let mut s = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        s.playback_state = PlaybackState::Idle;
        s.segments.clear();
        s.total_paragraphs = 0;
        s.position = 0;
        s.sample_offset = 0;
        drop(s);
        self.arm_drop_timer();
    }
    pub async fn next_paragraph(&self) {
        let mut s = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.position + 1 < s.segments.len() {
            s.position += 1;
            s.sample_offset = 0;
            s.current_paragraph = s.segments[s.position].paragraph_index;
        }
        drop(s);
        self.ensure_stream();
    }
    pub async fn prev_paragraph(&self) {
        let mut s = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.position > 0 {
            s.position -= 1;
            s.sample_offset = 0;
            s.current_paragraph = s.segments[s.position].paragraph_index;
        }
        drop(s);
        self.ensure_stream();
    }
    /// Jump to a 1-based chunk (queued segment) index, clamped to the queue.
    pub async fn seek_chunk(&self, index: usize) {
        let mut s = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.segments.is_empty() {
            return;
        }
        let target = index.clamp(1, s.segments.len()) - 1;
        s.position = target;
        s.sample_offset = 0;
        s.current_paragraph = s.segments[target].paragraph_index;
        drop(s);
        self.ensure_stream();
    }
    pub async fn set_bridge_speed(&self, new_speed: f32) {
        let speed = if new_speed.is_finite() {
            new_speed.clamp(0.5, 3.0)
        } else {
            1.0
        };
        // Snapshot the remaining audio under the lock, stretch it with the
        // lock dropped (the realtime cpal callback needs the same lock),
        // then splice the result back only if position/length still match
        // the snapshot. On mismatch, retry from a fresh snapshot a bounded
        // number of times.
        struct SnapshotSegment {
            index: usize,
            paragraph_index: usize,
            sample_rate: u32,
            original_len: usize,
            /// Samples to stretch: the unplayed remainder at `position`,
            /// the full samples for every later segment.
            samples: Vec<f32>,
        }
        const MAX_ATTEMPTS: usize = 3;
        for _attempt in 0..MAX_ATTEMPTS {
            let (old, position, sample_offset, segment_count, snapshot) = {
                let mut s = self
                    .inner
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let old = s.bridge_speed;
                if (old - speed).abs() <= f32::EPSILON || s.position >= s.segments.len() {
                    s.bridge_speed = speed;
                    return;
                }
                let position = s.position;
                let sample_offset = s.sample_offset;
                let snapshot = s
                    .segments
                    .iter()
                    .enumerate()
                    .skip(position)
                    .map(|(index, segment)| {
                        let samples = if index == position {
                            segment.samples.get(sample_offset..).unwrap_or(&[]).to_vec()
                        } else {
                            segment.samples.clone()
                        };
                        SnapshotSegment {
                            index,
                            paragraph_index: segment.paragraph_index,
                            sample_rate: segment.sample_rate,
                            original_len: segment.samples.len(),
                            samples,
                        }
                    })
                    .collect::<Vec<_>>();
                let segment_count = s.segments.len();
                (old, position, sample_offset, segment_count, snapshot)
            };
            let ratio = speed / old;
            let stretched = snapshot
                .iter()
                .map(|segment| wsola_time_stretch(&segment.samples, segment.sample_rate, ratio))
                .collect::<Vec<_>>();
            let mut s = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Tolerate playback having advanced `sample_offset` within the
            // same segment while we stretched: the already-played samples
            // are still the originals, and the stretched head corresponding
            // to them can simply be dropped (see splice below).
            let offset_advanced = s.position == position && s.sample_offset >= sample_offset;
            let matches_snapshot = (s.bridge_speed - old).abs() <= f32::EPSILON
                && s.position == position
                && offset_advanced
                && s.segments.len() == segment_count
                && snapshot.iter().all(|segment| {
                    s.segments.get(segment.index).is_some_and(|current| {
                        current.paragraph_index == segment.paragraph_index
                            && current.sample_rate == segment.sample_rate
                            && current.samples.len() == segment.original_len
                    })
                });
            if matches_snapshot {
                let current_offset = s.sample_offset;
                for (segment, mut new_samples) in snapshot.into_iter().zip(stretched) {
                    let current = &mut s.segments[segment.index];
                    if segment.index == position {
                        if current_offset > sample_offset && !segment.samples.is_empty() {
                            // Playback consumed `consumed` original samples
                            // past the snapshot point; drop the matching
                            // proportional head of the stretched remainder.
                            let consumed = current_offset - sample_offset;
                            let drop = ((consumed as f64 * new_samples.len() as f64
                                / segment.samples.len() as f64)
                                .round() as usize)
                                .min(new_samples.len());
                            new_samples.drain(..drop);
                        }
                        current.samples.truncate(current_offset);
                        current.samples.extend(new_samples);
                    } else {
                        current.samples = new_samples;
                    }
                }
                s.bridge_speed = speed;
                return;
            }
            // Playback (or another queue/speed change) moved on while we
            // stretched: drop the stale results and retry the whole
            // operation from a fresh snapshot.
        }
        // Best-effort after bounded retries: record the requested speed
        // without splicing possibly-stale stretched audio back over
        // segments that moved during stretching.
        self.inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bridge_speed = speed;
    }
    pub async fn snapshot(&self) -> AudioSnapshot {
        let s = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        AudioSnapshot {
            playback_state: s.playback_state,
            current_paragraph: if s.total_paragraphs == 0 {
                0
            } else {
                s.current_paragraph
            },
            total_paragraphs: s.total_paragraphs,
            current_chunk: if s.segments.is_empty() {
                0
            } else {
                (s.position + 1).min(s.segments.len())
            },
            total_chunks: s.segments.len(),
            stream_active: s.stream_active,
        }
    }

    fn ensure_stream(&self) {
        let mut s = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let timeout = Duration::from_millis(inner.drop_after_ms.load(Ordering::Relaxed));
        let generation = inner.timer_generation.fetch_add(1, Ordering::Relaxed) + 1;
        tokio::spawn(async move {
            let mut inactive_since = None;
            loop {
                if inner.timer_generation.load(Ordering::Relaxed) != generation {
                    return;
                }
                let inactive = matches!(
                    inner
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .playback_state,
                    PlaybackState::Idle | PlaybackState::Paused
                );
                if inactive {
                    let since = *inactive_since.get_or_insert_with(tokio::time::Instant::now);
                    if since.elapsed() >= timeout {
                        let mut state = inner
                            .state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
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
            let mut state = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
    let mut state = inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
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

impl AudioPlayer {
    #[cfg(test)]
    fn create_with_duration(drop_after: Duration, headless: bool) -> Self {
        // Construct directly so timer behavior can be tested without waiting seconds.
        Self {
            inner: Arc::new(PlayerInner {
                state: Arc::new(Mutex::new(PlayerState {
                    segments: Vec::new(),
                    total_paragraphs: 0,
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
                drop_after_ms: AtomicU64::new(
                    u64::try_from(drop_after.as_millis()).unwrap_or(u64::MAX),
                ),
                headless,
            }),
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
    fn exports_spilled_chapters_to_wav_mp3_and_m4b() {
        // Build two small spill WAVs, then export from the spills alone.
        let spill_paths: Vec<PathBuf> = [("Opening", 0.1f32), ("Second", -0.1f32)]
            .iter()
            .map(|(title, value)| {
                let path = export_path("wav");
                write_wav(&path, 16_000, &vec![*value; 800]).unwrap();
                let _ = title;
                path
            })
            .collect();
        let spills: Vec<SpilledChapter> = spill_paths
            .iter()
            .enumerate()
            .map(|(index, path)| SpilledChapter {
                title: ["Opening", "Second"][index].to_string(),
                path: path.clone(),
                sample_count: 800,
            })
            .collect();

        // WAV: concatenated duration and sample rate survive the spill hop.
        let wav_path = export_path("wav");
        export_spilled_chapters(&wav_path, 16_000, &spills, Some("Book")).unwrap();
        let mut reader = hound::WavReader::open(&wav_path).unwrap();
        assert_eq!(reader.duration(), 1600);
        assert_eq!(reader.spec().sample_rate, 16_000);
        let samples: Vec<f32> = reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert!(samples[..800].iter().all(|s| (*s - 0.1).abs() < 1e-6));
        assert!(samples[800..].iter().all(|s| (*s + 0.1).abs() < 1e-6));
        std::fs::remove_file(&wav_path).unwrap();

        let ffmpeg_available = Command::new("ffmpeg")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok();
        if ffmpeg_available {
            for extension in ["mp3", "m4b"] {
                let path = export_path(extension);
                export_spilled_chapters(&path, 16_000, &spills, Some("Test book"))
                    .unwrap_or_else(|error| panic!("{extension} spill export failed: {error}"));
                assert!(std::fs::metadata(&path).unwrap().len() > 0);
                if extension == "m4b" {
                    // Chapter metadata (times from recorded sample counts):
                    // 800 samples @16kHz = chapters at 0-50ms and 50-100ms.
                    let metadata = build_ffmetadata_counts(
                        Some("Test book"),
                        16_000,
                        spills.iter().map(|c| (c.title.as_str(), c.sample_count)),
                    );
                    assert!(metadata.contains("START=0\nEND=50"), "{metadata}");
                    assert!(metadata.contains("START=50\nEND=100"), "{metadata}");
                }
                std::fs::remove_file(path).unwrap();
            }
        }

        // A spill recorded at a different rate is a clear error, not a
        // silent reinterpretation at the export rate.
        let wrong_rate_err =
            export_spilled_chapters(&export_path("wav"), 24_000, &spills, None).unwrap_err();
        assert!(
            wrong_rate_err.to_string().contains("sample rate"),
            "{wrong_rate_err}"
        );

        for path in spill_paths {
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
    async fn chunk_seek_clamps_to_the_queued_segments() {
        let player = AudioPlayer::new_headless(10);
        player.enqueue_segments(segments(), true).await.unwrap();
        let snapshot = player.snapshot().await;
        assert_eq!(snapshot.total_chunks, 3);
        assert_eq!(snapshot.current_chunk, 1);

        player.seek_chunk(3).await;
        let snapshot = player.snapshot().await;
        assert_eq!(snapshot.current_chunk, 3);
        assert_eq!(snapshot.current_paragraph, 12);

        player.seek_chunk(99).await;
        assert_eq!(player.snapshot().await.current_chunk, 3);
        player.seek_chunk(0).await;
        assert_eq!(player.snapshot().await.current_chunk, 1);
        assert_eq!(player.snapshot().await.current_paragraph, 10);

        player.stop().await;
        assert_eq!(player.snapshot().await.current_chunk, 0);
        assert_eq!(player.snapshot().await.total_chunks, 0);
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
            total_paragraphs: 1,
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
        let len_after_bridge = player
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .segments[0]
            .samples
            .len();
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
        let state = player
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(state.segments[0].samples.len(), len_after_bridge);
        assert_eq!(state.segments[1].samples.len(), 4_800);
    }

    #[tokio::test]
    async fn snapshot_total_paragraphs_tracks_replace_append_and_stop() {
        let player = AudioPlayer::new_headless(10);
        let make = |paragraph_indexes: &[usize]| {
            paragraph_indexes
                .iter()
                .map(|&paragraph_index| AudioSegment {
                    paragraph_index,
                    sample_rate: 16_000,
                    samples: vec![0.0; 10],
                })
                .collect::<Vec<_>>()
        };
        // Replace path: duplicate paragraph indexes count once.
        player
            .enqueue_segments(make(&[5, 5, 7]), true)
            .await
            .unwrap();
        assert_eq!(player.snapshot().await.total_paragraphs, 2);
        // Append path: cached total is recomputed on enqueue.
        player.enqueue_segments(make(&[7, 9]), false).await.unwrap();
        assert_eq!(player.snapshot().await.total_paragraphs, 3);
        // Replace again drops the previous paragraphs from the total.
        player.enqueue_segments(make(&[42]), true).await.unwrap();
        let snapshot = player.snapshot().await;
        assert_eq!(snapshot.total_paragraphs, 1);
        assert_eq!(snapshot.current_paragraph, 42);
        // Stop clears the cached total.
        player.stop().await;
        let snapshot = player.snapshot().await;
        assert_eq!(snapshot.total_paragraphs, 0);
        assert_eq!(snapshot.current_paragraph, 0);
    }

    #[tokio::test]
    async fn bridge_speed_preserves_played_prefix_and_stretches_remaining() {
        let player = AudioPlayer::new_headless(10);
        let mut first_samples = vec![0.9; 100];
        first_samples.extend(vec![0.1; 4700]);
        player
            .enqueue_segments(
                vec![
                    AudioSegment {
                        paragraph_index: 0,
                        sample_rate: 16_000,
                        samples: first_samples,
                    },
                    AudioSegment {
                        paragraph_index: 1,
                        sample_rate: 16_000,
                        samples: vec![0.2; 4800],
                    },
                ],
                true,
            )
            .await
            .unwrap();
        player
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sample_offset = 100;
        player.set_bridge_speed(0.5).await;
        let state = player
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // sample_offset and the already-played prefix are kept exactly;
        // only the remaining audio is stretched (roughly doubled here).
        assert_eq!(state.sample_offset, 100);
        assert!(state.segments[0].samples[..100].iter().all(|&x| x == 0.9));
        assert!(state.segments[0].samples.len() > 9000);
        assert!(state.segments[1].samples.len() > 9000);
        assert_eq!(state.bridge_speed, 0.5);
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
