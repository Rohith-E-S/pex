//! Render one chapter to an audio file by shelling out to `pex synth`.
//!
//! `pex synth` writes its file in one go when the chapter is done, so the child gives Studio no
//! byte counts to read. [`ExportJob`] therefore runs it as a child process it can poll and kill,
//! and reports an estimated percentage from the size of the chapter text; the estimate only has
//! to be good enough for the progress bar, which is capped just short of 100% until the file
//! actually exists.

use std::path::PathBuf;
use std::process::{Child, Stdio};
use std::time::{Duration, Instant};

use crate::daemon::find_pex_binary;

/// Fixed cost of booting `pex synth`: daemon start, model load, worker warm-up.
const STARTUP_SECS: f64 = 4.0;

/// Chapter text the synthesizer gets through per second, measured on a Kokoro CPU worker.
/// Deliberately low, so the bar runs ahead of the truth rather than stalling near the end.
const SYNTH_BYTES_PER_SEC: f64 = 700.0;

/// A running export and its progress.
#[derive(Debug)]
pub struct ExportJob {
    child: Child,
    input: PathBuf,
    output: PathBuf,
    /// Bytes of chapter text handed to `pex synth`; the only progress signal there is.
    source_bytes: u64,
    started: Instant,
    /// A pre-existing file is never deleted by a cancelled or failed export.
    output_existed: bool,
    finished: bool,
}

/// What an in-flight export looks like on the progress card.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportProgress {
    pub percent: f32,
    pub bytes_done: u64,
    pub bytes_total: u64,
    pub eta_secs: Option<u64>,
    pub speed_mb_s: Option<f64>,
}

/// One non-blocking look at a running export.
#[derive(Debug)]
pub enum ExportPoll {
    Running(ExportProgress),
    Done(PathBuf),
    Failed(String),
}

impl ExportJob {
    /// Start `pex synth` for `text` and return a handle that can be polled and cancelled.
    pub fn start(title: &str, text: &str, format: &str) -> Result<Self, String> {
        let pex = find_pex_binary().ok_or_else(|| "pex executable not found".to_string())?;
        let (input, output) = output_paths(title, text, format)?;
        let child = std::process::Command::new(pex)
            .arg("synth")
            .arg("--input")
            .arg(&input)
            .arg("--output")
            .arg(&output)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| error.to_string())?;
        Ok(Self {
            child,
            output_existed: output.is_file(),
            input,
            output,
            source_bytes: text.len() as u64,
            started: Instant::now(),
            finished: false,
        })
    }

    /// How far along the export should be by now.
    pub fn progress(&self) -> ExportProgress {
        progress_at(self.started.elapsed(), self.source_bytes)
    }

    /// Check on the child without blocking. Called on every progress tick.
    pub fn poll(&mut self) -> ExportPoll {
        match self.child.try_wait() {
            Ok(Some(status)) => {
                self.finished = true;
                self.cleanup_input();
                if !status.success() {
                    return ExportPoll::Failed(self.stderr());
                }
                if self.output.is_file() {
                    ExportPoll::Done(self.output.clone())
                } else {
                    ExportPoll::Failed("pex synth wrote no file".to_string())
                }
            }
            Ok(None) => ExportPoll::Running(self.progress()),
            Err(error) => {
                self.finished = true;
                self.cleanup_input();
                ExportPoll::Failed(error.to_string())
            }
        }
    }

    /// Stop the export and delete everything it wrote: the child, the temp input, and the
    /// partial audio file (unless a file with that name was already there before the export).
    pub fn cancel(&mut self) {
        if self.finished {
            return;
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.finished = true;
        self.cleanup_input();
        self.cleanup_output();
    }

    /// An export over a process the test controls, so cancellation can be checked without a
    /// real (slow, model-loading) synthesis.
    #[cfg(test)]
    fn for_test(input: PathBuf, output: PathBuf, output_existed: bool) -> Self {
        let child = std::process::Command::new("sh")
            .args(["-c", "sleep 30"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        Self {
            child,
            input,
            output,
            source_bytes: 0,
            started: Instant::now(),
            output_existed,
            finished: false,
        }
    }

    fn cleanup_input(&self) {
        let _ = std::fs::remove_file(&self.input);
    }

    fn cleanup_output(&self) {
        if !self.output_existed {
            let _ = std::fs::remove_file(&self.output);
        }
    }

    fn stderr(&mut self) -> String {
        use std::io::Read;
        let mut text = String::new();
        if let Some(mut stderr) = self.child.stderr.take() {
            let _ = stderr.read_to_string(&mut text);
        }
        match text.trim() {
            "" => "pex synth failed".to_string(),
            message => message.to_string(),
        }
    }
}

impl Drop for ExportJob {
    fn drop(&mut self) {
        // A worker that panics must not leave a synthesizer running in the background.
        self.cancel();
    }
}

/// Export one chapter, waiting for it to finish. Blocks the calling thread; the Studio worker
/// uses [`ExportJob`] directly so it can report progress and cancel, and this stays as the
/// blocking convenience wrapper for anything else that wants a file and nothing else.
#[allow(dead_code)]
pub fn export_chapter(title: &str, text: &str, format: &str) -> Result<PathBuf, String> {
    let mut job = ExportJob::start(title, text, format)?;
    loop {
        match job.poll() {
            ExportPoll::Running(_) => std::thread::sleep(Duration::from_millis(250)),
            ExportPoll::Done(path) => return Ok(path),
            ExportPoll::Failed(error) => return Err(error),
        }
    }
}

/// Write the chapter text to a temp file and pick the output file next to the user's music.
fn output_paths(title: &str, text: &str, format: &str) -> Result<(PathBuf, PathBuf), String> {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let input = std::env::temp_dir().join(format!("pex-export-{}-{nonce}.md", std::process::id()));
    std::fs::write(&input, text).map_err(|error| error.to_string())?;
    Ok((
        input,
        music_dir().join(format!("pex-{}.{format}", slug(title))),
    ))
}

fn music_dir() -> PathBuf {
    let dir = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Music");
    if std::fs::create_dir_all(&dir).is_ok() {
        dir
    } else {
        std::env::temp_dir()
    }
}

fn slug(title: &str) -> String {
    let slug = title
        .to_lowercase()
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("-");
    if slug.is_empty() {
        "chapter".to_string()
    } else {
        slug
    }
}

/// Seconds a `pex synth` run over `source_bytes` of text is expected to take.
pub fn estimated_secs(source_bytes: u64) -> f64 {
    STARTUP_SECS + source_bytes as f64 / SYNTH_BYTES_PER_SEC
}

/// The progress an export shows `elapsed` after starting.
///
/// The percentage is held at 95% until the file exists, because the child reports nothing
/// while it synthesizes: a bar that stalls at 95% reads as "still working", a bar at 100% does
/// not.
pub fn progress_at(elapsed: Duration, source_bytes: u64) -> ExportProgress {
    let estimate = estimated_secs(source_bytes);
    let fraction = (elapsed.as_secs_f64() / estimate).clamp(0.0, 1.0);
    ExportProgress {
        percent: (fraction * 100.0).min(95.0) as f32,
        bytes_done: (source_bytes as f64 * fraction) as u64,
        bytes_total: source_bytes,
        eta_secs: Some((estimate - elapsed.as_secs_f64()).max(0.0).ceil() as u64),
        speed_mb_s: (source_bytes > 0).then(|| source_bytes as f64 / estimate / 1_000_000.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug_keeps_chapters_apart_on_disk() {
        assert_eq!(slug("The Long Walk"), "the-long-walk");
        assert_eq!(slug("Chapter 1: A  Start!"), "chapter-1-a-start");
        assert_eq!(slug("???"), "chapter");
        assert_eq!(slug(""), "chapter");
    }

    #[test]
    fn export_progress_climbs_but_never_claims_completion_early() {
        let text = "a".repeat(24_000); // 24 KB of chapter text
        let estimate = estimated_secs(text.len() as u64);
        assert!(estimate > STARTUP_SECS);

        let start = progress_at(Duration::ZERO, text.len() as u64);
        assert_eq!(start.percent, 0.0);
        assert_eq!(start.bytes_done, 0);
        assert_eq!(start.bytes_total, text.len() as u64);
        assert_eq!(start.eta_secs, Some(estimate.ceil() as u64));
        assert!(start.speed_mb_s.is_some());

        let halfway = progress_at(Duration::from_secs_f64(estimate / 2.0), text.len() as u64);
        assert!((halfway.percent - 50.0).abs() < 0.5, "{}", halfway.percent);
        assert!(halfway.bytes_done > 0 && halfway.bytes_done < halfway.bytes_total);
        assert!(halfway.eta_secs.unwrap() < start.eta_secs.unwrap());

        // Running long past the estimate still leaves room for the real completion.
        let late = progress_at(Duration::from_secs(10_000), text.len() as u64);
        assert_eq!(late.percent, 95.0);
        assert_eq!(late.eta_secs, Some(0));
        assert_eq!(late.bytes_done, late.bytes_total);

        // An empty chapter still has to pay the startup cost, so it moves through the estimate
        // without any throughput to report and without a divide by zero.
        let empty = progress_at(Duration::from_secs(1), 0);
        assert_eq!(empty.percent, 25.0);
        assert_eq!((empty.bytes_done, empty.bytes_total), (0, 0));
        assert_eq!(empty.speed_mb_s, None);
        assert_eq!(empty.eta_secs, Some(3));
    }

    #[test]
    fn cancelled_export_deletes_its_partial_file_and_temp_input() {
        let dir = std::env::temp_dir().join(format!("pex-export-cancel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("chapter.md");
        let output = dir.join("pex-cancelled.m4b");
        std::fs::write(&input, "chapter text").unwrap();
        std::fs::write(&output, vec![0_u8; 1_024]).unwrap();

        let mut job = ExportJob::for_test(input.clone(), output.clone(), false);
        job.cancel();
        assert!(!input.exists());
        assert!(!output.exists());

        // A file that was already there is left alone.
        std::fs::write(&output, b"older export").unwrap();
        let mut job = ExportJob::for_test(input.clone(), output.clone(), true);
        job.cancel();
        assert!(output.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
