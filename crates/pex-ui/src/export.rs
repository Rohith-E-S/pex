//! Render one chapter to an audio file by shelling out to `pex synth`.
//!
//! `pex synth` writes its file in one go when the chapter is done, so the child gives Studio no
//! byte counts to read. [`ExportJob`] therefore runs it as a child process it can poll and kill,
//! and reports an estimated percentage from the size of the chapter text; the estimate only has
//! to be good enough for the progress bar, which is capped just short of 100% until the file
//! actually exists. The child writes to a temporary path beside the final one, renamed onto it
//! only on success, so a failed or cancelled export never clobbers an earlier good file.

use std::path::PathBuf;
use std::process::{Child, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::daemon::find_pex_binary;

/// Fixed cost of booting `pex synth`: daemon start, model load, worker warm-up.
const STARTUP_SECS: f64 = 4.0;

/// Chapter text the synthesizer gets through per second, measured on a Kokoro CPU worker.
/// Deliberately low, so the bar runs ahead of the truth rather than stalling near the end.
const SYNTH_BYTES_PER_SEC: f64 = 700.0;

/// How much of the synthesizer's stderr the reader thread retains (its most recent tail).
const STDERR_TAIL_BYTES: usize = 8 * 1024;

/// A running export and its progress.
#[derive(Debug)]
pub struct ExportJob {
    child: Child,
    input: PathBuf,
    /// Final destination in the user's music directory; only replaced by the temp
    /// output (via rename) after a successful synthesis.
    output: PathBuf,
    /// Where the child actually writes: a unique sibling of `output`, removed on any
    /// failure or cancellation.
    temp_output: PathBuf,
    /// Bytes of chapter text handed to `pex synth`; the only progress signal there is.
    source_bytes: u64,
    started: Instant,
    /// The last [`STDERR_TAIL_BYTES`] of the child's stderr, drained as raw bytes by a
    /// reader thread so a chatty synthesizer cannot block on a full pipe and multi-byte
    /// UTF-8 sequences split across reads are never corrupted.
    stderr_buf: Arc<Mutex<Vec<u8>>>,
    stderr_thread: Option<std::thread::JoinHandle<()>>,
    finished: bool,
    /// The first terminal outcome, replayed by later `poll()` calls (the temp file
    /// no longer exists after a successful rename, so it cannot be re-derived).
    terminal: Option<ExportPoll>,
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
#[derive(Clone, Debug)]
pub enum ExportPoll {
    Running(ExportProgress),
    Done(PathBuf),
    Failed(String),
}

impl ExportJob {
    /// Start `pex synth` for `text` and return a handle that can be polled and cancelled.
    /// `destination` is the exact file the user chose; `None` picks a fresh, non-overwriting
    /// path in the music directory.
    pub fn start(
        title: &str,
        text: &str,
        format: &str,
        destination: Option<PathBuf>,
    ) -> Result<Self, String> {
        let pex = find_pex_binary().ok_or_else(|| "pex executable not found".to_string())?;
        Self::start_with_binary(&pex, title, text, format, destination)
    }

    fn start_with_binary(
        pex: &std::path::Path,
        title: &str,
        text: &str,
        format: &str,
        destination: Option<PathBuf>,
    ) -> Result<Self, String> {
        let (input, temp_output, output) = output_paths(title, text, format, destination)?;
        let mut command = std::process::Command::new(pex);
        command
            .arg("synth")
            .arg("--input")
            .arg(&input)
            .arg("--output")
            .arg(&temp_output)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        // Own process group, so cancelling can SIGKILL the synthesizer's worker
        // grandchild too instead of orphaning it.
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let child = match command.spawn() {
            Ok(child) => child,
            Err(error) => {
                let _ = std::fs::remove_file(&input);
                return Err(error.to_string());
            }
        };
        Ok(Self::from_child(
            child,
            input,
            output,
            temp_output,
            text.len() as u64,
        ))
    }

    fn from_child(
        mut child: Child,
        input: PathBuf,
        output: PathBuf,
        temp_output: PathBuf,
        source_bytes: u64,
    ) -> Self {
        let (stderr_buf, stderr_thread) = match child.stderr.take() {
            Some(stderr) => {
                let (buf, handle) = spawn_stderr_reader(stderr);
                (buf, Some(handle))
            }
            None => (Arc::new(Mutex::new(Vec::new())), None),
        };
        Self {
            child,
            input,
            output,
            temp_output,
            source_bytes,
            started: Instant::now(),
            stderr_buf,
            stderr_thread,
            finished: false,
            terminal: None,
        }
    }

    /// How far along the export should be by now.
    pub fn progress(&self) -> ExportProgress {
        progress_at(self.started.elapsed(), self.source_bytes)
    }

    /// Check on the child without blocking. Called on every progress tick.
    pub fn poll(&mut self) -> ExportPoll {
        if let Some(outcome) = &self.terminal {
            return outcome.clone();
        }
        let outcome = match self.child.try_wait() {
            Ok(Some(status)) => {
                self.finished = true;
                self.join_stderr();
                self.cleanup_input();
                if !status.success() {
                    self.cleanup_temp_output();
                    ExportPoll::Failed(self.stderr())
                } else if self.temp_output.is_file() {
                    match std::fs::rename(&self.temp_output, &self.output) {
                        Ok(()) => ExportPoll::Done(self.output.clone()),
                        Err(error) => {
                            self.cleanup_temp_output();
                            ExportPoll::Failed(format!("failed to save export: {error}"))
                        }
                    }
                } else {
                    self.cleanup_temp_output();
                    ExportPoll::Failed("pex synth wrote no file".to_string())
                }
            }
            Ok(None) => return ExportPoll::Running(self.progress()),
            Err(error) => {
                self.finished = true;
                // Join the stderr reader here too: leaving it detached would
                // leak a thread per failed try_wait, and cancel() early-
                // returns once finished.
                self.join_stderr();
                self.cleanup_input();
                self.cleanup_temp_output();
                ExportPoll::Failed(error.to_string())
            }
        };
        self.terminal = Some(outcome.clone());
        outcome
    }

    /// Stop the export and delete everything it wrote: the whole child process group,
    /// the temp input, and the temp audio file. The final output path is never touched.
    pub fn cancel(&mut self) {
        if self.finished {
            return;
        }
        #[cfg(unix)]
        {
            // The child leads its own process group (see `start`), so `-pid` reaches
            // the synthesizer's worker grandchild as well as the child itself.
            let killed = i32::try_from(self.child.id())
                .is_ok_and(|pid| unsafe { libc::kill(-pid, libc::SIGKILL) } == 0);
            if !killed {
                let _ = self.child.kill();
            }
        }
        #[cfg(not(unix))]
        {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
        self.finished = true;
        self.join_stderr();
        self.cleanup_input();
        self.cleanup_temp_output();
    }

    /// An export over a process the test controls, so cancellation can be checked without a
    /// real (slow, model-loading) synthesis.
    #[cfg(test)]
    fn for_test(input: PathBuf, output: PathBuf, temp_output: PathBuf) -> Self {
        let mut command = std::process::Command::new("sh");
        command
            .args(["-c", "sleep 30"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let child = command.spawn().unwrap();
        Self::from_child(child, input, output, temp_output, 0)
    }

    fn cleanup_input(&self) {
        let _ = std::fs::remove_file(&self.input);
    }

    fn cleanup_temp_output(&self) {
        let _ = std::fs::remove_file(&self.temp_output);
    }

    fn join_stderr(&mut self) {
        if let Some(handle) = self.stderr_thread.take() {
            let _ = handle.join();
        }
    }

    fn stderr(&mut self) -> String {
        self.join_stderr();
        let bytes = self
            .stderr_buf
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let text = String::from_utf8_lossy(&bytes);
        match text.trim() {
            "" => "pex synth failed".to_string(),
            message => message.to_string(),
        }
    }
}

/// Append raw stderr bytes, retaining only the trailing `max_bytes` bytes and
/// skipping any orphaned UTF-8 continuation bytes at the cut edge.
fn append_stderr_tail(buf: &mut Vec<u8>, chunk: &[u8], max_bytes: usize) {
    buf.extend_from_slice(chunk);
    if buf.len() > max_bytes {
        let mut cut = buf.len() - max_bytes;
        // Skip up to 3 UTF-8 continuation bytes (10xx_xxxx) so the retained
        // tail starts on a code-point boundary whenever possible.
        let limit = (cut + 3).min(buf.len());
        while cut < limit && (buf[cut] & 0b1100_0000) == 0b1000_0000 {
            cut += 1;
        }
        buf.drain(..cut);
    }
}

/// Drain a child's stderr on its own thread, keeping only the most recent
/// [`STDERR_TAIL_BYTES`]. Without this a synthesizer that fills the pipe buffer
/// would block forever while Studio waits for it to exit.
fn spawn_stderr_reader(
    mut stderr: std::process::ChildStderr,
) -> (Arc<Mutex<Vec<u8>>>, std::thread::JoinHandle<()>) {
    use std::io::Read;
    let buf = Arc::new(Mutex::new(Vec::new()));
    let thread_buf = Arc::clone(&buf);
    let handle = std::thread::spawn(move || {
        let mut chunk = [0_u8; 1024];
        loop {
            match stderr.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let mut bytes = thread_buf.lock().unwrap_or_else(PoisonError::into_inner);
                    append_stderr_tail(&mut bytes, &chunk[..n], STDERR_TAIL_BYTES);
                }
            }
        }
    });
    (buf, handle)
}

impl Drop for ExportJob {
    fn drop(&mut self) {
        // A worker that panics must not leave a synthesizer running in the background.
        self.cancel();
    }
}

/// Write the chapter text to a temp file and pick the output files next to the user's music:
/// the temp path the child writes to, and the final path it is renamed onto on success.
/// The temp name keeps the final extension (the synthesizer picks its format from it)
/// and carries a pid+nanos suffix so concurrent exports cannot collide.
/// The final name is deterministic per title: re-exporting the same chapter
/// intentionally replaces its previous file.
fn output_paths(
    title: &str,
    text: &str,
    format: &str,
    destination: Option<PathBuf>,
) -> Result<(PathBuf, PathBuf, PathBuf), String> {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    let input = std::env::temp_dir().join(format!("pex-export-{pid}-{nonce}.md"));
    std::fs::write(&input, text).map_err(|error| error.to_string())?;
    let output = destination
        .map(|path| ensure_extension(path, format))
        .unwrap_or_else(|| unique_output_path(title, format));
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
        && let Err(error) = std::fs::create_dir_all(parent)
    {
        let _ = std::fs::remove_file(&input);
        return Err(format!("creating {}: {error}", parent.display()));
    }
    let stem = output
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| format!("pex-{}", slug(title)));
    let temp_output = output.with_file_name(format!(".{stem}.tmp-{pid}-{nonce}.{format}"));
    Ok((input, temp_output, output))
}

/// Ensure a chosen export path carries the `.{format}` extension so the
/// renamed file matches what `pex synth` actually encoded.
pub fn ensure_extension(path: PathBuf, format: &str) -> PathBuf {
    let matches = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case(format));
    if matches {
        return path;
    }
    let mut name = path.into_os_string();
    name.push(".");
    name.push(format);
    PathBuf::from(name)
}

/// The default destination shown in the Save dialog for an export titled `title`.
pub fn suggested_output_path(title: &str, format: &str) -> PathBuf {
    music_dir().join(format!("pex-{}.{format}", slug(title)))
}

/// A destination in the music directory that does not exist yet, so an export
/// never silently replaces an earlier file with the same title.
pub fn unique_output_path(title: &str, format: &str) -> PathBuf {
    let dir = music_dir();
    let base = format!("pex-{}", slug(title));
    let first = dir.join(format!("{base}.{format}"));
    if !first.exists() {
        return first;
    }
    for n in 2..10_000 {
        let candidate = dir.join(format!("{base}-{n}.{format}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    dir.join(format!("{base}-{}.{format}", std::process::id()))
}

pub fn music_dir() -> PathBuf {
    // Without HOME there is no user Music dir; use the temp dir rather than
    // "./Music" in whatever cwd the UI happened to start from.
    let Some(home) = std::env::var_os("HOME") else {
        return std::env::temp_dir();
    };
    let dir = PathBuf::from(home).join("Music");
    if std::fs::create_dir_all(&dir).is_ok() {
        dir
    } else {
        std::env::temp_dir()
    }
}

pub fn slug(title: &str) -> String {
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
        return "chapter".to_string();
    }
    // Keep filenames well under the 255-byte limit even for book-long
    // titles: truncate on a char boundary and disambiguate titles that
    // share the kept prefix with a short stable hash of the full slug.
    const MAX_SLUG_BYTES: usize = 80;
    if slug.len() <= MAX_SLUG_BYTES {
        return slug;
    }
    let mut end = MAX_SLUG_BYTES;
    while end > 0 && !slug.is_char_boundary(end) {
        end -= 1;
    }
    let prefix = slug[..end].trim_end_matches('-');
    format!("{prefix}-{}", fnv1a_short_hex(&slug))
}

/// FNV-1a 32-bit hash as 8 hex chars (stable across runs/processes).
fn fnv1a_short_hex(text: &str) -> String {
    let mut hash: u32 = 0x811C_9DC5;
    for byte in text.bytes() {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    format!("{hash:08x}")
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
        // Long titles stay under filename limits and remain distinct.
        let long_a = slug(&format!("{} Alpha", "word ".repeat(40)));
        let long_b = slug(&format!("{} Beta", "word ".repeat(40)));
        assert!(long_a.len() <= 89, "{long_a}");
        assert!(long_b.len() <= 89, "{long_b}");
        assert_ne!(long_a, long_b);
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
        let temp_output = dir.join("pex-cancelled.tmp-1-1.m4b");
        std::fs::write(&input, "chapter text").unwrap();
        std::fs::write(&temp_output, vec![0_u8; 1_024]).unwrap();

        let mut job = ExportJob::for_test(input.clone(), output.clone(), temp_output.clone());
        job.cancel();
        assert!(!input.exists());
        assert!(!temp_output.exists());
        assert!(!output.exists(), "a cancelled export creates no final file");

        // A pre-existing good file at the final path is left exactly as it was;
        // only the temp output and temp input are cleaned up.
        std::fs::write(&input, "chapter text").unwrap();
        std::fs::write(&output, b"older export").unwrap();
        std::fs::write(&temp_output, vec![0_u8; 1_024]).unwrap();
        let mut job = ExportJob::for_test(input.clone(), output.clone(), temp_output.clone());
        job.cancel();
        assert!(!input.exists());
        assert!(!temp_output.exists());
        assert_eq!(std::fs::read(&output).unwrap(), b"older export");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_spawn_removes_temp_input_file() {
        let dir =
            std::env::temp_dir().join(format!("pex-export-spawn-fail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let before: std::collections::HashSet<_> = std::fs::read_dir(std::env::temp_dir())
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        let dest = dir.join("out.wav");
        let err = ExportJob::start_with_binary(
            std::path::Path::new("/nonexistent/pex-does-not-exist"),
            "spawn fail",
            "hello world",
            "wav",
            Some(dest.clone()),
        )
        .unwrap_err();
        assert!(!err.is_empty());
        assert!(!dest.exists());
        let after: std::collections::HashSet<_> = std::fs::read_dir(std::env::temp_dir())
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        let leaked: Vec<_> = after
            .difference(&before)
            .filter(|name| {
                let s = name.to_string_lossy();
                s.starts_with(&format!("pex-export-{}-", std::process::id())) && s.ends_with(".md")
            })
            .collect();
        assert!(leaked.is_empty(), "leaked temp input files: {leaked:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stderr_tail_preserves_split_multibyte_utf8() {
        let mut buf = Vec::new();
        let word = "café".as_bytes();
        // Split the 2-byte 'é' (0xC3 0xA9) across two separate reads.
        append_stderr_tail(&mut buf, &word[..4], 64);
        append_stderr_tail(&mut buf, &word[4..], 64);
        assert_eq!(String::from_utf8_lossy(&buf), "café");

        // Truncating inside a multi-byte sequence advances past continuation bytes.
        let mut capped = Vec::new();
        let input = "aaaébbb"; // 'a'x3 (3) + 'é' (2) + 'b'x3 (3) = 8 bytes
        append_stderr_tail(&mut capped, input.as_bytes(), 4);
        assert_eq!(String::from_utf8_lossy(&capped), "bbb");
    }
}
