pub mod earcons;
pub mod input;
pub mod vad;

pub use earcons::{Earcon, earcon_samples, play_earcon};
pub use input::{AudioInput, AudioInputRing, INPUT_TARGET_SAMPLE_RATE};
pub use vad::{
    AdaptiveEchoGuard, BargeInAction, BargeInTracker, DeadInputDetector, EnergyVad, VadConfig,
    VadEvent, VoiceActivityDetector, frame_rms,
};

use std::{
    collections::HashSet,
    fmt,
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering},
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
    if sample_rate == 0 {
        return Err(PexError::Audio(
            "sample rate must be greater than zero".into(),
        ));
    }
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
    if sample_rate == 0 {
        return Err(PexError::Audio(
            "sample rate must be greater than zero".into(),
        ));
    }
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
            let _ = std::fs::remove_file(&temp);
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
        if spec.channels != 1
            || spec.sample_format != hound::SampleFormat::Float
            || spec.bits_per_sample != 32
        {
            return Err(PexError::Audio(format!(
                "spilled chapter '{}' must be 32-bit mono float WAV, got {}-bit {} channel(s) {:?} ({})",
                chapter.title,
                spec.bits_per_sample,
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
    if let Err(error) = std::fs::remove_file(&metadata_path) {
        tracing::warn!("failed to remove temporary ffmetadata file: {error}");
    }
    result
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
        let deadline = std::time::Instant::now() + Duration::from_secs(300);
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(25));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = writer_thread.map(|thread| thread.join());
                    let _ = stderr_thread.map(|thread| thread.join());
                    return Err(PexError::Audio("ffmpeg timed out after 300s".into()));
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = writer_thread.map(|thread| thread.join());
                    let _ = stderr_thread.map(|thread| thread.join());
                    return Err(PexError::Audio(format!(
                        "failed while waiting for ffmpeg: {error}"
                    )));
                }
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

/// Resample mono audio using a Blackman-windowed sinc filter to prevent
/// aliasing and imaging (especially on 22.05 kHz <-> 24/48 kHz TTS output).
/// Tiny inputs (<= 8 samples) use linear interpolation to avoid boundary ringing.
pub fn resample_mono(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if from_rate == to_rate || samples.is_empty() || from_rate == 0 || to_rate == 0 {
        return samples.to_vec();
    }
    if samples.len() == 1 {
        return samples.to_vec();
    }
    let ratio = to_rate as f64 / from_rate as f64;
    if samples.len() <= 8 {
        let out_len = (((samples.len() - 1) as u128 * to_rate as u128) / from_rate as u128 + 1)
            .min(usize::MAX as u128) as usize;
        return (0..out_len)
            .map(|i| {
                let src = i as f64 / ratio;
                let lo = (src.floor() as usize).min(samples.len() - 1);
                let hi = (lo + 1).min(samples.len() - 1);
                let frac = (src - lo as f64) as f32;
                samples[lo] + (samples[hi] - samples[lo]) * frac
            })
            .collect();
    }

    let out_len = (((samples.len() as u128 * to_rate as u128) + (from_rate as u128 / 2))
        / from_rate as u128)
        .max(1)
        .min(usize::MAX as u128) as usize;
    // Low-pass cutoff <= 0.45 * min(from_rate, to_rate) suppresses aliasing.
    let cutoff = 0.90_f64.min(0.90 * ratio);
    let half_taps: isize = 8;
    let window_radius = half_taps as f64;
    let pi = std::f64::consts::PI;

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = i as f64 / ratio;
        let center = src.floor() as isize;
        let mut acc = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        for k in (center - half_taps + 1)..=(center + half_taps) {
            if k < 0 || k as usize >= samples.len() {
                continue;
            }
            let x = src - k as f64;
            if x.abs() >= window_radius {
                continue;
            }
            let sx = cutoff * x;
            let sinc = if sx.abs() < 1e-8 {
                1.0
            } else {
                (pi * sx).sin() / (pi * sx)
            };
            // Blackman window over [-window_radius, +window_radius].
            let u = (x + window_radius) / (2.0 * window_radius);
            let win = 0.42 - 0.5 * (2.0 * pi * u).cos() + 0.08 * (4.0 * pi * u).cos();
            let w = sinc * win;
            acc += samples[k as usize] as f64 * w;
            weight_sum += w;
        }
        let val = if weight_sum.abs() > 1e-12 {
            (acc / weight_sum) as f32
        } else {
            0.0
        };
        out.push(if val.is_finite() { val } else { 0.0 });
    }
    out
}

/// WSOLA overlap-add time-stretch using Hann crossfade, normalized
/// cross-correlation, and a >=16.7 ms search range to cover male pitch periods.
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
    let sr = sample_rate.max(1) as usize;
    let window = ((sr / 40).max(64)).min(samples.len());
    let overlap = (window / 2).max(1);
    let synth_hop = window.saturating_sub(overlap).max(1);
    let analysis_hop = (synth_hop as f32 * speed).round().max(1.0) as usize;
    if samples.len() <= window || overlap < 2 {
        // Avoid pitch-shifting short clips; return copy as-is.
        return samples.to_vec();
    }
    // ~16.7 ms covers fundamental pitch periods down to ~60 Hz.
    let search = (sr / 60).max(1);
    let capacity = ((samples.len() as f64 / speed as f64).ceil() as usize).saturating_add(window);
    let mut out = Vec::with_capacity(capacity);
    out.extend_from_slice(&samples[..window]);
    let mut previous = 0usize;
    let pi = std::f32::consts::PI;
    loop {
        let expected = previous.saturating_add(analysis_hop);
        if expected.saturating_add(window) > samples.len() {
            break;
        }
        let start = expected.saturating_sub(search).max(previous + 1);
        let end = expected.saturating_add(search).min(samples.len() - window);
        let out_start = out.len() - overlap;
        let mut best = expected.min(samples.len() - window);
        let mut best_score = f64::NEG_INFINITY;
        let mut ref_energy = 0.0f64;
        for j in (0..overlap).step_by(2) {
            let v = out[out_start + j] as f64;
            ref_energy += v * v;
        }
        for candidate in start..=end.max(start) {
            let mut dot = 0.0f64;
            let mut cand_energy = 0.0f64;
            for j in (0..overlap).step_by(2) {
                let a = out[out_start + j] as f64;
                let b = samples[candidate + j] as f64;
                dot += a * b;
                cand_energy += b * b;
            }
            let denom = (ref_energy * cand_energy).sqrt();
            let score = if denom > 1e-12 { dot / denom } else { 0.0 };
            if score > best_score {
                best_score = score;
                best = candidate;
            }
        }
        // Raised-cosine (Hann half-window) crossfade avoids amplitude-modulation buzz.
        for j in 0..overlap {
            let fade_in = 0.5 * (1.0 - (pi * (j + 1) as f32 / (overlap + 1) as f32).cos());
            let fade_out = 1.0 - fade_in;
            out[out_start + j] = out[out_start + j] * fade_out + samples[best + j] * fade_in;
        }
        out.extend_from_slice(&samples[best + overlap..best + window]);
        previous = best;
    }
    let expected_len = ((samples.len() as f64 / speed as f64).round() as usize).max(1);
    out.truncate(expected_len);
    if out.len() < expected_len {
        let missing = expected_len - out.len();
        let last = out.last().copied().unwrap_or(0.0);
        let fade_len = missing.min(sr / 200).max(1);
        for i in 0..missing {
            let s = if i < fade_len {
                last * (1.0 - (i + 1) as f32 / fade_len as f32)
            } else {
                0.0
            };
            out.push(s);
        }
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
    if sample_rate == 0 {
        return Err(PexError::Audio(
            "sample rate must be greater than zero".into(),
        ));
    }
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

/// Lock-free single-producer/single-consumer ring buffer storing recent
/// post-gain playback samples for echo suppression / VAD energy comparison.
pub struct RefRingBuffer {
    slots: Box<[AtomicU32]>,
    write_pos: AtomicUsize,
}

impl RefRingBuffer {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        let slots = (0..cap).map(|_| AtomicU32::new(0.0f32.to_bits())).collect();
        Self {
            slots,
            write_pos: AtomicUsize::new(0),
        }
    }

    /// Wait-free write called from the real-time audio callback.
    pub fn push_sample(&self, sample: f32) {
        let pos = self.write_pos.load(Ordering::Relaxed);
        let idx = pos % self.slots.len();
        self.slots[idx].store(sample.to_bits(), Ordering::Relaxed);
        self.write_pos.store(pos.wrapping_add(1), Ordering::Release);
    }

    /// Compute RMS energy over the most recent `window` rendered samples.
    pub fn recent_rms(&self, window: usize) -> f32 {
        let n = window.min(self.slots.len());
        if n == 0 {
            return 0.0;
        }
        let end = self.write_pos.load(Ordering::Acquire);
        let mut sum_sq = 0.0f64;
        for i in 0..n {
            let idx = end.wrapping_sub(i + 1) % self.slots.len();
            let s = f32::from_bits(self.slots[idx].load(Ordering::Relaxed));
            if s.is_finite() {
                sum_sq += (s as f64) * (s as f64);
            }
        }
        (sum_sq / n as f64).sqrt() as f32
    }
}

enum StreamCommand {
    Open,
    Pause,
    Resume,
    Drop,
    Reopen,
    Shutdown,
}

struct PlayerInner {
    state: Arc<Mutex<PlayerState>>,
    stream_tx: std::sync::mpsc::Sender<StreamCommand>,
    timer_generation: AtomicU64,
    timer_notify: Arc<tokio::sync::Notify>,
    /// Idle drop timeout in milliseconds; updatable via `set_drop_after`.
    drop_after_ms: AtomicU64,
    /// Target output gain (f32 bits, 0.0..=1.5), ramped smoothly on the audio thread.
    target_gain: Arc<AtomicU32>,
    /// Set by cpal's error callback to force stream teardown & reopen.
    stream_errored: Arc<AtomicBool>,
    /// Recent rendered output samples (~1 s @ 24 kHz) for echo suppression / AEC.
    reference: Arc<RefRingBuffer>,
    headless: bool,
}

impl Drop for PlayerInner {
    fn drop(&mut self) {
        // The worker thread holds its own `reopen_tx` clone for cpal's error
        // callback, so closing `stream_tx` alone never wakes `recv()`.
        let _ = self.stream_tx.send(StreamCommand::Shutdown);
    }
}

struct RtContext {
    shared: Arc<Mutex<PlayerState>>,
    target_gain: Arc<AtomicU32>,
    reference: Arc<RefRingBuffer>,
    current_gain: f32,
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
        let target_gain = Arc::new(AtomicU32::new(1.0f32.to_bits()));
        let stream_errored = Arc::new(AtomicBool::new(false));
        let reference = Arc::new(RefRingBuffer::new(24_000));
        let (stream_tx, stream_rx) = std::sync::mpsc::channel();
        if !headless {
            let worker_state = Arc::clone(&state);
            let worker_gain = Arc::clone(&target_gain);
            let worker_err = Arc::clone(&stream_errored);
            let worker_ref = Arc::clone(&reference);
            let reopen_tx = stream_tx.clone();
            let spawned = std::thread::Builder::new()
                .name("pex-audio-output".into())
                .spawn(move || {
                    let mut stream: Option<Stream> = None;
                    let open_stream = |stream_slot: &mut Option<Stream>| {
                        worker_err.store(false, Ordering::SeqCst);
                        *stream_slot = build_stream(
                            &worker_state,
                            &worker_gain,
                            &worker_ref,
                            &worker_err,
                            &reopen_tx,
                        );
                        let active = stream_slot.as_ref().is_some_and(|s| s.play().is_ok());
                        if !active {
                            stream_slot.take();
                            let mut s = worker_state
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            s.stream_active = false;
                            s.output_sample_rate = None;
                            tracing::warn!(
                                "No audio output device found; continuing with queued audio"
                            );
                        } else {
                            worker_state
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .stream_active = true;
                        }
                    };
                    while let Ok(command) = stream_rx.recv() {
                        match command {
                            StreamCommand::Open if stream.is_none() => {
                                open_stream(&mut stream);
                            }
                            StreamCommand::Pause => {
                                if let Some(s) = stream.as_ref() {
                                    let _ = s.pause();
                                }
                            }
                            StreamCommand::Resume => {
                                if let Some(s) = stream.as_ref() {
                                    if s.play().is_err() {
                                        stream.take();
                                        open_stream(&mut stream);
                                    }
                                } else {
                                    open_stream(&mut stream);
                                }
                            }
                            StreamCommand::Reopen => {
                                stream.take();
                                {
                                    let mut s = worker_state
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    s.stream_active = false;
                                    s.output_sample_rate = None;
                                }
                                let should_reopen = worker_state
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .playback_state
                                    == PlaybackState::Playing;
                                if should_reopen {
                                    std::thread::sleep(Duration::from_millis(200));
                                    open_stream(&mut stream);
                                }
                            }
                            StreamCommand::Drop => {
                                stream.take();
                                let mut s = worker_state
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                s.stream_active = false;
                                s.output_sample_rate = None;
                            }
                            StreamCommand::Shutdown => {
                                stream.take();
                                break;
                            }
                            _ => {}
                        }
                    }
                });
            if let Err(error) = spawned {
                tracing::error!("failed to start audio output worker: {error}");
            }
        }
        Self {
            inner: Arc::new(PlayerInner {
                state,
                stream_tx,
                timer_generation: AtomicU64::new(0),
                timer_notify: Arc::new(tokio::sync::Notify::new()),
                drop_after_ms: AtomicU64::new(
                    u64::try_from(Duration::from_secs(audio_drop_secs).as_millis())
                        .unwrap_or(u64::MAX),
                ),
                target_gain,
                stream_errored,
                reference,
                headless,
            }),
        }
    }

    /// Update the target output gain (`0.0..=1.5`), ramped smoothly on the audio thread.
    pub fn set_gain(&self, gain: f32) {
        let clamped = if gain.is_finite() {
            gain.clamp(0.0, 1.5)
        } else {
            1.0
        };
        self.inner
            .target_gain
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub fn gain(&self) -> f32 {
        f32::from_bits(self.inner.target_gain.load(Ordering::Relaxed))
    }

    /// Access the lock-free playback reference ring buffer for echo suppression / AEC.
    pub fn reference_buffer(&self) -> Arc<RefRingBuffer> {
        Arc::clone(&self.inner.reference)
    }

    /// True if the last cpal stream reported an error and needs recovery.
    pub fn stream_errored(&self) -> bool {
        self.inner.stream_errored.load(Ordering::Relaxed)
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
            let orig_segments = segments.clone();
            if let Some(out_rate) = prepared_rate {
                let mut resampled = orig_segments.clone();
                for seg in &mut resampled {
                    if seg.sample_rate != out_rate && seg.sample_rate > 0 {
                        let from = seg.sample_rate;
                        let pcm = std::mem::take(&mut seg.samples);
                        seg.samples = tokio::task::spawn_blocking(move || {
                            resample_mono(&pcm, from, out_rate)
                        })
                        .await
                        .unwrap_or_default();
                        seg.sample_rate = out_rate;
                    }
                }
                segments = resampled;
            }
            let mut state = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.output_sample_rate != prepared_rate {
                prepared_rate = state.output_sample_rate;
                // Restore original un-resampled input before resampling to the new rate.
                segments = orig_segments;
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
                state.current_paragraph = 0;
                state.bridge_speed = 1.0;
                drop(state);
                self.arm_drop_timer();
                return Ok(());
            }
            if state.position >= state.segments.len() {
                // Appending an empty batch after playback already reached the
                // end leaves `position == segments.len()`; stay Idle instead of
                // indexing out of bounds.
                state.playback_state = PlaybackState::Idle;
                drop(state);
                self.arm_drop_timer();
                return Ok(());
            }
            state.current_paragraph = state.segments[state.position].paragraph_index;
            state.playback_state = PlaybackState::Playing;
            drop(state);
            self.inner.timer_notify.notify_waiters();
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
        let was_playing = s.playback_state == PlaybackState::Playing;
        if was_playing {
            s.playback_state = PlaybackState::Paused;
        }
        drop(s);
        if was_playing && !self.inner.headless {
            let _ = self.inner.stream_tx.send(StreamCommand::Pause);
        }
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
        let already_active = s.stream_active;
        drop(s);
        if should_open {
            self.inner.timer_notify.notify_waiters();
            if already_active && !self.inner.headless {
                let _ = self.inner.stream_tx.send(StreamCommand::Resume);
            } else {
                self.ensure_stream();
            }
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
        s.current_paragraph = 0;
        s.bridge_speed = 1.0;
        drop(s);
        if !self.inner.headless {
            let _ = self.inner.stream_tx.send(StreamCommand::Pause);
        }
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
        struct SnapshotSegment {
            index: usize,
            paragraph_index: usize,
            sample_rate: u32,
            original_len: usize,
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
            let work: Vec<(Vec<f32>, u32)> = snapshot
                .iter()
                .map(|seg| (seg.samples.clone(), seg.sample_rate))
                .collect();
            let stretched = tokio::task::spawn_blocking(move || {
                work.into_iter()
                    .map(|(pcm, sr)| stretch_by_ratio(pcm, sr, ratio))
                    .collect::<Vec<_>>()
            })
            .await
            .unwrap_or_default();
            if stretched.len() != snapshot.len() {
                continue;
            }
            let mut s = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
                            let consumed = current_offset - sample_offset;
                            let drop = ((consumed as f64 * new_samples.len() as f64
                                / segment.samples.len() as f64)
                                .round() as usize)
                                .min(new_samples.len());
                            new_samples.drain(..drop);
                        }
                        // Short ~8 ms forward crossfade starting at current_offset
                        // so already-played samples [..current_offset] stay untouched.
                        let orig_tail = current.samples.get(current_offset..).unwrap_or(&[]);
                        let xfade = ((segment.sample_rate as usize) / 125)
                            .min(orig_tail.len())
                            .min(new_samples.len());
                        for (i, out_s) in new_samples.iter_mut().take(xfade).enumerate() {
                            let t = (i + 1) as f32 / (xfade + 1) as f32;
                            *out_s = orig_tail[i] * (1.0 - t) + *out_s * t;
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
        }
        tracing::debug!(
            "set_bridge_speed({speed}) gave up after {MAX_ATTEMPTS} retries without corrupting bridge_speed"
        );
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
            return;
        }
        drop(s);
        let _ = self.inner.stream_tx.send(StreamCommand::Open);
    }

    /// Event-driven idle stream drop timer: sleeps directly for `drop_after_ms`
    /// instead of busy-polling the audio mutex at 100 Hz.
    fn arm_drop_timer(&self) {
        let inner = Arc::clone(&self.inner);
        let timeout = Duration::from_millis(inner.drop_after_ms.load(Ordering::Relaxed));
        let generation = inner.timer_generation.fetch_add(1, Ordering::Relaxed) + 1;
        tokio::spawn(async move {
            let notified = inner.timer_notify.notified();
            tokio::pin!(notified);
            let _ = notified.as_mut().enable();
            tokio::select! {
                _ = notified => return,
                _ = tokio::time::sleep(timeout) => {}
            }
            if inner.timer_generation.load(Ordering::Relaxed) != generation {
                return;
            }
            let mut state = inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if matches!(
                state.playback_state,
                PlaybackState::Idle | PlaybackState::Paused
            ) {
                if inner.headless {
                    state.stream_active = false;
                } else {
                    let _ = inner.stream_tx.send(StreamCommand::Drop);
                }
            }
        });
    }
}

/// Apply WSOLA time-stretch in bounded steps (`0.5..=3.0`) so large speed
/// transitions like `0.5x -> 3.0x` (ratio `6.0`) reach the requested ratio
/// instead of silently clamping inside `wsola_time_stretch`.
fn stretch_by_ratio(mut pcm: Vec<f32>, sample_rate: u32, ratio: f32) -> Vec<f32> {
    if !ratio.is_finite() || ratio <= 0.0 {
        return pcm;
    }
    let mut remaining = ratio;
    while (remaining - 1.0).abs() > 1e-4 {
        let step = remaining.clamp(0.5, 3.0);
        pcm = wsola_time_stretch(&pcm, sample_rate, step);
        remaining /= step;
    }
    pcm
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
    // Prefer 24 kHz (native Kokoro/TTS rate) to skip resampling entirely when supported.
    for (rate_idx, target) in [24_000u32, 48_000u32, 44_100u32].into_iter().enumerate() {
        if min_rate <= target && target <= max_rate {
            return Some(((fmt_prio, ch_prio, rate_idx as u8), target));
        }
    }
    let clamped = 24_000u32.clamp(min_rate, max_rate);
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

struct StreamHandles<'a> {
    shared: &'a Arc<Mutex<PlayerState>>,
    target_gain: &'a Arc<AtomicU32>,
    reference: &'a Arc<RefRingBuffer>,
    stream_errored: &'a Arc<AtomicBool>,
    reopen_tx: &'a std::sync::mpsc::Sender<StreamCommand>,
}

fn try_build_stream(
    device: &cpal::Device,
    sample_format: SampleFormat,
    config: &StreamConfig,
    handles: &StreamHandles<'_>,
) -> Option<Stream> {
    let channels = config.channels as usize;
    let err_flag = Arc::clone(handles.stream_errored);
    let err_tx = handles.reopen_tx.clone();
    let err_fn = move |err| {
        tracing::warn!("Audio output stream error (triggering recovery): {err}");
        if !err_flag.swap(true, Ordering::SeqCst) {
            let _ = err_tx.send(StreamCommand::Reopen);
        }
    };
    let mut ctx = RtContext {
        shared: Arc::clone(handles.shared),
        target_gain: Arc::clone(handles.target_gain),
        reference: Arc::clone(handles.reference),
        current_gain: f32::from_bits(handles.target_gain.load(Ordering::Relaxed)),
    };
    let res = match sample_format {
        SampleFormat::F32 => device.build_output_stream(
            config,
            move |out: &mut [f32], _| {
                fill_output(out, channels, &mut ctx, |x| x);
            },
            err_fn,
            None,
        ),
        SampleFormat::I16 => device.build_output_stream(
            config,
            move |out: &mut [i16], _| {
                fill_output(out, channels, &mut ctx, |x| {
                    (x * i16::MAX as f32).round() as i16
                });
            },
            err_fn,
            None,
        ),
        SampleFormat::I32 => device.build_output_stream(
            config,
            move |out: &mut [i32], _| {
                fill_output(out, channels, &mut ctx, |x| {
                    (x as f64 * i32::MAX as f64).round() as i32
                });
            },
            err_fn,
            None,
        ),
        SampleFormat::U16 => device.build_output_stream(
            config,
            move |out: &mut [u16], _| {
                fill_output(out, channels, &mut ctx, |x| {
                    ((x + 1.0) * 0.5 * u16::MAX as f32).round() as u16
                });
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

fn build_stream(
    shared: &Arc<Mutex<PlayerState>>,
    target_gain: &Arc<AtomicU32>,
    reference: &Arc<RefRingBuffer>,
    stream_errored: &Arc<AtomicBool>,
    reopen_tx: &std::sync::mpsc::Sender<StreamCommand>,
) -> Option<Stream> {
    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let candidates = candidate_output_configs(&device);
    let handles = StreamHandles {
        shared,
        target_gain,
        reference,
        stream_errored,
        reopen_tx,
    };
    for (sample_format, config) in candidates {
        if let Some(stream) = try_build_stream(&device, sample_format, &config, &handles) {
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

fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn fill_output<T: Copy>(
    out: &mut [T],
    channels: usize,
    ctx: &mut RtContext,
    convert: impl Fn(f32) -> T,
) {
    let ch = channels.max(1);
    let target_gain = f32::from_bits(ctx.target_gain.load(Ordering::Relaxed)).clamp(0.0, 1.5);
    // Exponential one-pole smoothing (~15 ms @ 24 kHz) for click-free ducking/fades.
    const GAIN_COEFF: f32 = 0.003;
    let zero = convert(0.0);

    // Non-blocking try_lock prevents priority inversion / audio glitches if
    // a control thread momentarily holds the queue mutex.
    let Ok(mut state) = ctx.shared.try_lock() else {
        for frame in out.chunks_mut(ch) {
            ctx.current_gain += (0.0 - ctx.current_gain) * GAIN_COEFF;
            for channel in frame {
                *channel = zero;
            }
        }
        return;
    };

    for frame in out.chunks_mut(ch) {
        let raw = if state.playback_state == PlaybackState::Playing {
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
        ctx.current_gain += (target_gain - ctx.current_gain) * GAIN_COEFF;
        let sample = sanitize_sample(raw * ctx.current_gain);
        ctx.reference.push_sample(sample);
        let value = convert(sample);
        // Route mono strictly to front L/R; never blast speech into LFE/surround channels.
        for (idx, channel) in frame.iter_mut().enumerate() {
            *channel = if idx < 2 { value } else { zero };
        }
    }
}

impl AudioPlayer {
    #[cfg(test)]
    fn create_with_duration(drop_after: Duration, headless: bool) -> Self {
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
                timer_notify: Arc::new(tokio::sync::Notify::new()),
                drop_after_ms: AtomicU64::new(
                    u64::try_from(drop_after.as_millis()).unwrap_or(u64::MAX),
                ),
                target_gain: Arc::new(AtomicU32::new(1.0f32.to_bits())),
                stream_errored: Arc::new(AtomicBool::new(false)),
                reference: Arc::new(RefRingBuffer::new(24_000)),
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
        let i32_24k = rank_output_spec(SampleFormat::I32, 2, 16_000, 384_000).unwrap();
        assert_eq!(i32_24k.1, 24_000);
        let f32_48k = rank_output_spec(SampleFormat::F32, 2, 44_100, 192_000).unwrap();
        assert_eq!(f32_48k.1, 48_000);
        assert!(f32_48k.0 < i32_24k.0);
        assert!(rank_output_spec(SampleFormat::F64, 2, 48_000, 48_000).is_none());
        assert!(rank_output_spec(SampleFormat::F32, 0, 48_000, 48_000).is_none());
    }

    #[test]
    fn sinc_resampler_hits_exact_integer_ratio_length_and_stays_finite() {
        let input: Vec<f32> = (0..24_000)
            .map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / 24_000.0).sin())
            .collect();
        let up = resample_mono(&input, 24_000, 48_000);
        assert_eq!(up.len(), 48_000);
        assert!(up.iter().all(|s| s.is_finite() && s.abs() <= 1.2));
        let down = resample_mono(&up, 48_000, 24_000);
        assert_eq!(down.len(), 24_000);
    }

    #[test]
    fn ref_ring_buffer_tracks_rms_and_fill_output_protects_lfe_and_nan() {
        let state = Arc::new(Mutex::new(PlayerState {
            segments: vec![AudioSegment {
                paragraph_index: 0,
                sample_rate: 24_000,
                samples: vec![0.5, f32::NAN, 5.0, -5.0],
            }],
            total_paragraphs: 1,
            position: 0,
            sample_offset: 0,
            playback_state: PlaybackState::Playing,
            current_paragraph: 0,
            bridge_speed: 1.0,
            output_sample_rate: Some(24_000),
            stream_active: true,
        }));
        let gain = Arc::new(AtomicU32::new(1.0f32.to_bits()));
        let reference = Arc::new(RefRingBuffer::new(16));
        let mut ctx = RtContext {
            shared: state,
            target_gain: gain,
            reference: Arc::clone(&reference),
            current_gain: 1.0,
        };
        // 6-channel (5.1) interleaved output: 4 frames * 6 ch = 24 samples.
        let mut out = vec![99.0f32; 24];
        fill_output(&mut out, 6, &mut ctx, |x| x);
        for frame in out.as_chunks::<6>().0 {
            assert!(frame[0].is_finite() && frame[0].abs() <= 1.0);
            assert_eq!(frame[0], frame[1]);
            assert_eq!(&frame[2..], &[0.0, 0.0, 0.0, 0.0]);
        }
        assert!(reference.recent_rms(4) > 0.1);
    }

    #[test]
    fn rejects_zero_sample_rate_for_wav_and_exports() {
        let mut buf = std::io::Cursor::new(Vec::new());
        let err = write_wav_to(&mut buf, 0, &[0.0]).unwrap_err();
        assert!(err.to_string().contains("sample rate"), "{err}");

        let path = export_path("wav");
        let err = export_chapters(&path, 0, &export_chapters_fixture(), None).unwrap_err();
        assert!(err.to_string().contains("sample rate"), "{err}");
        let err = export_spilled_chapters(&path, 0, &[], None).unwrap_err();
        assert!(err.to_string().contains("sample rate"), "{err}");
    }

    #[tokio::test]
    async fn append_empty_after_playback_finished_does_not_panic() {
        let player = AudioPlayer::new_headless(10);
        player
            .enqueue_segments(
                vec![AudioSegment {
                    paragraph_index: 3,
                    sample_rate: 16_000,
                    samples: vec![0.25; 4],
                }],
                true,
            )
            .await
            .unwrap();
        {
            let gain = Arc::clone(&player.inner.target_gain);
            let reference = Arc::clone(&player.inner.reference);
            let mut ctx = RtContext {
                shared: Arc::clone(&player.inner.state),
                target_gain: gain,
                reference,
                current_gain: 1.0,
            };
            let mut out = [0.0f32; 8];
            fill_output(&mut out, 1, &mut ctx, |x| x);
        }
        assert_eq!(player.snapshot().await.playback_state, PlaybackState::Idle);
        player.enqueue_segments(Vec::new(), false).await.unwrap();
        assert_eq!(player.snapshot().await.playback_state, PlaybackState::Idle);
    }

    #[test]
    fn stretch_by_ratio_handles_full_speed_range() {
        let input: Vec<f32> = (0..4_800).map(|i| (i as f32 * 0.05).sin()).collect();
        let fast = stretch_by_ratio(input.clone(), 16_000, 6.0);
        assert!(
            (fast.len() as isize - 800).abs() < 160,
            "len={}",
            fast.len()
        );
        let slow = stretch_by_ratio(input, 16_000, 1.0 / 6.0);
        assert!(
            (slow.len() as isize - 28_800).abs() < 1_600,
            "len={}",
            slow.len()
        );
    }
}
