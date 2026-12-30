//! Background work for Studio: model downloads, model removal, and chapter export.
//!
//! A running job publishes live progress through [`current_progress`]; the Models tab renders it
//! as a card with a Cancel button wired to [`request_cancel_active_job`]. Nothing here loads a
//! model, so browsing, installing, or uninstalling never touches the idle-offload lease.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::sync::{
    LazyLock, Mutex,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

use pex_core::catalog::{ModelSpec, curated_catalog, fallback_default_model, find_model};
use pex_core::config::PexConfig;
use pex_core::download::{
    CancelToken, install_model_cancellable, remove_partial_files, uninstall_model,
};
use pex_core::ipc::DaemonRequest;
use pex_text::ingest;
use rune::AppHandle;

use crate::capture::capture_selected_text;
use crate::export::{ExportJob, ExportPoll};

use super::StudioState;

/// How often a running job refreshes its progress card.
const PROGRESS_TICK: Duration = Duration::from_millis(120);

#[derive(Clone, Debug)]
pub enum StudioJob {
    Install(String),
    Uninstall(String),
    /// Load a local file or HTTP(S) URL off the UI thread.
    LoadDocument(String),
    /// Capture the platform selection off the UI thread, then speak it.
    CaptureSelection,
    Export {
        format: &'static str,
        title: String,
        text: String,
        /// Exact destination chosen in the Save dialog, or `None` for a fresh path.
        output: Option<PathBuf>,
    },
}

// ------------------------------------------------------------------ progress

/// Live progress of the job Studio is running, for the Models tab's job card.
#[derive(Clone, Debug, PartialEq)]
pub struct JobProgress {
    pub job_id: String,
    pub label: String,
    /// 0..=100. `0.0` while the total size is still unknown.
    pub percent: f32,
    pub speed_mb_s: Option<f64>,
    pub eta_secs: Option<u64>,
    pub bytes_done: u64,
    pub bytes_total: Option<u64>,
}

impl JobProgress {
    pub fn new(job_id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            job_id: job_id.into(),
            label: label.into(),
            percent: 0.0,
            speed_mb_s: None,
            eta_secs: None,
            bytes_done: 0,
            bytes_total: None,
        }
    }

    /// `42.1 MB / 310.5 MB`, or just `42.1 MB` while the total is still unknown.
    pub fn bytes_label(&self) -> String {
        match self.bytes_total {
            Some(total) => format!(
                "{} / {}",
                format_bytes(self.bytes_done),
                format_bytes(total)
            ),
            None => format_bytes(self.bytes_done),
        }
    }

    /// `8.4 MB/s`, or `—` before the first measured sample.
    pub fn speed_label(&self) -> String {
        match self.speed_mb_s {
            Some(speed) => format!("{speed:.1} MB/s"),
            None => "—".to_string(),
        }
    }

    /// `32s left`, or `—` when the total size (and so the ETA) is unknown.
    pub fn eta_label(&self) -> String {
        match self.eta_secs {
            Some(secs) => format!("{} left", format_eta(secs)),
            None => "—".to_string(),
        }
    }

    /// One line under the progress bar: percent, transferred bytes, speed, and ETA.
    pub fn detail(&self) -> String {
        format!(
            "{}% · {} · {} · {}",
            self.percent.round() as u64,
            self.bytes_label(),
            self.speed_label(),
            self.eta_label()
        )
    }
}

fn format_bytes(bytes: u64) -> String {
    const MB: f64 = 1_000_000.0;
    if bytes < 1_000_000 {
        format!("{:.0} KB", bytes as f64 / 1_000.0)
    } else {
        format!("{:.1} MB", bytes as f64 / MB)
    }
}

fn format_eta(secs: u64) -> String {
    match secs {
        0..=59 => format!("{secs}s"),
        60..=3599 => format!("{}m {:02}s", secs / 60, secs % 60),
        _ => format!("{}h {:02}m", secs / 3600, (secs % 3600) / 60),
    }
}

/// Percent complete, clamped to `0..=100`; `0.0` while the total size is unknown.
pub fn percent_done(done: u64, total: Option<u64>) -> f32 {
    match total {
        Some(total) if total > 0 => ((done as f64 / total as f64) * 100.0).clamp(0.0, 100.0) as f32,
        _ => 0.0,
    }
}

/// Seconds still needed at the current speed; `None` while either is unknown.
pub fn eta_secs(done: u64, total: Option<u64>, speed_mb_s: Option<f64>) -> Option<u64> {
    let (total, speed) = (total?, speed_mb_s?);
    if !speed.is_finite() || speed <= 0.001 {
        return None;
    }
    let remaining_mb = total.saturating_sub(done) as f64 / 1_000_000.0;
    Some((remaining_mb / speed).ceil() as u64)
}

/// Smoothed transfer speed in MB/s, sampled from cumulative byte counts.
#[derive(Debug, Default)]
pub struct SpeedMeter {
    last_bytes: u64,
    last_at: Option<Instant>,
    speed: f64,
}

impl SpeedMeter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed the bytes transferred so far and return the smoothed MB/s (`None` until measured).
    pub fn sample(&mut self, bytes: u64, now: Instant) -> Option<f64> {
        if let Some(last_at) = self.last_at {
            let secs = now.duration_since(last_at).as_secs_f64();
            if secs >= 0.05 {
                let instant = bytes.saturating_sub(self.last_bytes) as f64 / secs;
                self.speed = if self.speed <= 0.0 {
                    instant
                } else {
                    self.speed * 0.6 + instant * 0.4
                };
                self.last_bytes = bytes;
                self.last_at = Some(now);
            }
        } else {
            self.last_bytes = bytes;
            self.last_at = Some(now);
        }
        (self.speed > 1.0).then(|| self.speed / 1_000_000.0)
    }
}

// ------------------------------------------------------------ shared state

#[derive(Debug)]
struct ActiveJob {
    job_id: String,
    token: CancelToken,
}

static ACTIVE_JOB: LazyLock<Mutex<Option<ActiveJob>>> = LazyLock::new(|| Mutex::new(None));
static PROGRESS: Mutex<Option<JobProgress>> = Mutex::new(None);

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Monotonic stamps for document loads / selection captures. Each request
/// takes the next stamp; a completion whose stamp is no longer the latest
/// issued is stale (a newer click superseded it) and is dropped, so the
/// LAST CLICKED document wins rather than the last to finish.
static LOAD_SEQ: AtomicU64 = AtomicU64::new(0);
static CAPTURE_SEQ: AtomicU64 = AtomicU64::new(0);

pub(super) fn next_load_seq() -> u64 {
    LOAD_SEQ.fetch_add(1, Ordering::SeqCst) + 1
}

fn next_capture_seq() -> u64 {
    CAPTURE_SEQ.fetch_add(1, Ordering::SeqCst) + 1
}

/// Progress of the job Studio is running right now, if any.
pub fn current_progress() -> Option<JobProgress> {
    lock(&PROGRESS).clone()
}

/// Store the progress the Models tab renders. Called by the worker each tick.
pub fn publish_progress(progress: JobProgress) {
    *lock(&PROGRESS) = Some(progress);
}

/// Forget the progress card, e.g. when the job finished or was cancelled.
pub fn clear_progress() {
    *lock(&PROGRESS) = None;
}

/// Ask the running job to stop, and return its id so the caller can tell the daemon too.
///
/// Downloads stop cooperatively in [`install_model_cancellable`], which also deletes the partial
/// `*.part` files; exports kill the `pex synth` child and delete its partial file.
pub fn request_cancel_active_job() -> Option<String> {
    let active = lock(&ACTIVE_JOB);
    let job = active.as_ref()?;
    job.token.cancel();
    Some(job.job_id.clone())
}

/// Serializes the tests that publish into the process-wide progress card.
#[cfg(test)]
pub(super) static PROGRESS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(super) fn progress_lock() -> std::sync::MutexGuard<'static, ()> {
    PROGRESS_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Registration guard for the job this worker thread is running.
struct JobGuard {
    job_id: String,
}

impl JobGuard {
    fn begin(job_id: &str) -> (Self, CancelToken) {
        let token = CancelToken::new();
        *lock(&ACTIVE_JOB) = Some(ActiveJob {
            job_id: job_id.to_string(),
            token: token.clone(),
        });
        clear_progress();
        (
            Self {
                job_id: job_id.to_string(),
            },
            token,
        )
    }
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        // One worker thread runs one job at a time, but only the job that still owns the slot
        // may clear it, so a late drop can never wipe the card of the job that replaced it.
        let owned = {
            let mut active = lock(&ACTIVE_JOB);
            let owned = active.as_ref().is_some_and(|job| job.job_id == self.job_id);
            if owned {
                *active = None;
            }
            owned
        };
        if owned {
            clear_progress();
        }
    }
}

// ------------------------------------------------------------------- worker

/// Drain queued jobs, reporting progress back into the Studio window.
pub fn spawn_worker(jobs: Receiver<StudioJob>, handle: AppHandle<StudioState>) {
    std::thread::spawn(move || {
        while let Ok(job) = jobs.recv() {
            match job {
                StudioJob::Install(id) => run_install(&id, &handle),
                StudioJob::Uninstall(id) => run_uninstall(&id, &handle),
                // Slow network/portal work runs beside the worker so a running install, export,
                // or cancel never waits on it.
                StudioJob::LoadDocument(target) => {
                    let handle = handle.clone();
                    let seq = next_load_seq();
                    std::thread::spawn(move || run_load_document(target, seq, handle));
                }
                StudioJob::CaptureSelection => {
                    let handle = handle.clone();
                    let seq = next_capture_seq();
                    std::thread::spawn(move || run_capture_selection(seq, handle));
                }
                StudioJob::Export {
                    format,
                    title,
                    text,
                    output,
                } => run_export(format, &title, &text, output, &handle),
            }
        }
    });
}

/// Fetch and parse a local file or URL, then install it as the Studio document.
fn run_load_document(target: String, seq: u64, handle: AppHandle<StudioState>) {
    let result = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| error.to_string())
        .and_then(|runtime| {
            runtime
                .block_on(ingest::ingest_target(&target))
                .map_err(|error| error.to_string())
        });
    handle.update(move |s, tx| {
        if seq < s.load_seq {
            return; // superseded by a newer load request
        }
        s.load_seq = seq;
        tx.animated();
        match result {
            Ok(doc) if !doc.chapters.is_empty() => {
                s.message = super::actions::apply_loaded_document(s, doc);
            }
            Ok(_) => s.message = "No readable text found".into(),
            Err(err) => s.message = format!("Could not load source: {err}"),
        }
    });
}

/// Capture the platform selection, install it as the document, and speak it.
fn run_capture_selection(seq: u64, handle: AppHandle<StudioState>) {
    match capture_selected_text() {
        Ok(Some((txt, app_id))) => {
            handle.update(move |s, tx| {
                if seq < s.capture_seq {
                    return; // superseded by a newer capture request
                }
                s.capture_seq = seq;
                super::actions::apply_captured_selection(s, txt, app_id);
                tx.animated();
            });
        }
        Ok(None) => handle.update(move |s, tx| {
            if seq < s.capture_seq {
                return;
            }
            s.capture_seq = seq;
            tx.animated();
            s.message = "No selected or copied text found".into();
        }),
        Err(err) => handle.update(move |s, tx| {
            if seq < s.capture_seq {
                return;
            }
            s.capture_seq = seq;
            tx.animated();
            s.message = format!("Capture failed: {err}");
        }),
    }
}

fn run_install(id: &str, handle: &AppHandle<StudioState>) {
    let started = id.to_string();
    handle.update(move |s, tx| {
        s.message = format!("Installing {started}...");
        tx.animated();
    });

    let job_id = format!("pull-{id}");
    let (guard, token) = JobGuard::begin(&job_id);
    let mut progress = JobProgress::new(&job_id, format!("Downloading {id}"));
    progress.bytes_total = None;
    publish_progress(progress);

    let result = download_with_progress(id, &job_id, &token, handle);
    drop(guard);

    super::models::invalidate_installed_cache();
    let message = match result {
        Ok(()) => format!("Installed {id}"),
        Err(_) if token.is_cancelled() => format!("Cancelled install of {id}"),
        Err(error) => format!("Could not install {id}: {error}"),
    };
    handle.update(move |s, tx| {
        tx.animated();
        s.message = message;
    });
}

/// Download `id`, publishing bytes, speed, ETA, and percent while it runs.
fn download_with_progress(
    id: &str,
    job_id: &str,
    token: &CancelToken,
    handle: &AppHandle<StudioState>,
) -> Result<(), String> {
    let spec = find_model(id).ok_or_else(|| "Unknown model".to_string())?;
    let root = PexConfig::models_dir();
    let dir = spec.model_dir(&root);
    // Files that already exist are not downloaded, so only new bytes count as progress.
    let known = files_under(&dir);

    // A background HEAD probe learns the download size; until it answers the card shows MB only.
    let total = std::sync::Arc::new(AtomicU64::new(0));
    spawn_size_probe(spec.clone(), dir.clone(), token.clone(), total.clone());

    let download_spec = spec.clone();
    let download_root = root.clone();
    let download_token = token.clone();
    let download = std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|error| error.to_string())?;
        runtime
            .block_on(install_model_cancellable(
                &download_spec,
                &download_root,
                &download_token,
            ))
            .map_err(|error| error.to_string())
    });

    let mut meter = SpeedMeter::new();
    let mut last_published: Option<JobProgress> = None;
    while !download.is_finished() {
        let total_bytes = match total.load(Ordering::Relaxed) {
            0 => None,
            bytes => Some(bytes),
        };
        let done = downloaded_bytes(&dir, &known);
        let speed = meter.sample(done, Instant::now());
        let progress = JobProgress {
            job_id: job_id.to_string(),
            label: format!("Downloading {}", spec.display_name),
            percent: percent_done(done, total_bytes),
            speed_mb_s: speed,
            eta_secs: eta_secs(done, total_bytes, speed),
            bytes_done: done,
            bytes_total: total_bytes,
        };
        // Only redraw when the card actually changed, so an idle tick costs nothing.
        if last_published.as_ref() != Some(&progress) {
            publish_progress(progress.clone());
            last_published = Some(progress);
            handle.update(|_, tx| tx.animated());
        }
        std::thread::sleep(PROGRESS_TICK);
    }

    let result = download
        .join()
        .unwrap_or_else(|_| Err("model installer panicked".into()));
    if token.is_cancelled() {
        remove_partial(&dir);
    }
    result
}

fn run_uninstall(id: &str, handle: &AppHandle<StudioState>) {
    let started = id.to_string();
    handle.update(move |s, tx| {
        s.message = format!("Removing {started}...");
        tx.animated();
    });
    let remove_id = id.to_string();
    let id = remove_id.clone();
    // Spawn+join here is a panic firewall for the single job-worker loop
    // thread: a panic in removal becomes an error message instead of
    // killing every future job.
    let result = std::thread::spawn(move || {
        let spec = curated_catalog()
            .into_iter()
            .find(|model| model.id == remove_id)
            .ok_or_else(|| "Unknown model".to_string())?;
        uninstall_model(&spec, &PexConfig::models_dir()).map_err(|error| error.to_string())
    })
    .join()
    .unwrap_or_else(|_| Err("model removal panicked".into()));
    super::models::invalidate_installed_cache();
    handle.update(move |s, tx| {
        tx.animated();
        match result {
            Err(error) => {
                s.message = format!("Could not remove {id}: {error}");
                return;
            }
            Ok(()) => {
                s.message = format!("Removed {id}");
            }
        }
        // Free a worker that still holds the deleted model.
        if s.status.loaded_model.as_deref() == Some(id.as_str()) {
            s.send(DaemonRequest::UnloadModel);
        }
        // Keep exactly one default: move it to an installed model.
        if s.config.default_model == id {
            match fallback_default_model(&PexConfig::models_dir(), &id) {
                Some(next) => {
                    s.config.default_model = next.id.clone();
                    if s.config_corrupt {
                        s.message = format!(
                            "Removed {id}; config.toml could not be loaded, so the default stays unset until you fix it"
                        );
                    } else {
                        match s.config.save_to(&PexConfig::config_path()) {
                            Ok(()) => {
                                s.message = format!("Removed {id}; default is now {}", next.id)
                            }
                            Err(error) => {
                                s.message =
                                    format!("Removed {id}; could not save new default: {error}")
                            }
                        }
                    }
                }
                None => {
                    s.message = format!("Removed {id}; no models installed — install one below")
                }
            }
        }
    });
}

fn run_export(
    format: &'static str,
    title: &str,
    text: &str,
    output: Option<PathBuf>,
    handle: &AppHandle<StudioState>,
) {
    let started = title.to_string();
    handle.update(move |s, tx| {
        s.message = format!("Exporting {started}...");
        tx.animated();
    });

    let mut job = match ExportJob::start(title, text, format, output) {
        Ok(job) => job,
        Err(error) => {
            handle.update(move |s, tx| {
                s.message = format!("Export failed: {error}");
                tx.animated();
            });
            return;
        }
    };

    let job_id = format!("export-{format}");
    let (guard, token) = JobGuard::begin(&job_id);
    let mut last_published: Option<JobProgress> = None;
    let message = loop {
        if token.is_cancelled() {
            job.cancel();
            break format!("Cancelled export of {title}");
        }
        match job.poll() {
            ExportPoll::Running(progress) => {
                let step = JobProgress {
                    job_id: job_id.clone(),
                    label: format!("Exporting {title} ({format})"),
                    percent: progress.percent,
                    speed_mb_s: progress.speed_mb_s,
                    eta_secs: progress.eta_secs,
                    bytes_done: progress.bytes_done,
                    bytes_total: Some(progress.bytes_total),
                };
                // Only redraw when the card actually changed, so an idle tick costs nothing.
                if last_published.as_ref() != Some(&step) {
                    publish_progress(step.clone());
                    last_published = Some(step);
                    handle.update(|_, tx| tx.animated());
                }
                std::thread::sleep(PROGRESS_TICK);
            }
            ExportPoll::Done(path) => break format!("Saved {}", path.display()),
            ExportPoll::Failed(error) => break format!("Export failed: {error}"),
        }
    };
    drop(guard);
    handle.update(move |s, tx| {
        tx.animated();
        s.message = message;
    });
}

// ------------------------------------------------------- download bookkeeping

/// Every file under `dir`, relative to it; the download only counts bytes it added itself.
fn files_under(dir: &Path) -> HashSet<PathBuf> {
    fn walk(dir: &Path, root: &Path, out: &mut HashSet<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                walk(&path, root, out);
            } else if let Ok(relative) = path.strip_prefix(root) {
                out.insert(relative.to_path_buf());
            }
        }
    }
    let mut out = HashSet::new();
    walk(dir, dir, &mut out);
    out
}

/// Bytes this job has written: finished artifacts plus the live `*.part` files.
fn downloaded_bytes(dir: &Path, known: &HashSet<PathBuf>) -> u64 {
    fn walk(dir: &Path, root: &Path, known: &HashSet<PathBuf>, done: &mut u64) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                walk(&path, root, known, done);
                continue;
            }
            let is_part = path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("part"));
            let relative = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
            if is_part || !known.contains(&relative) {
                *done += meta.len();
            }
        }
    }
    let mut done = 0;
    walk(dir, dir, known, &mut done);
    done
}

/// Best-effort total size of what still has to be downloaded.
///
/// `curl` asks the artifact hosts for `Content-Length`; when it is missing the card simply shows
/// transferred megabytes and no percentage instead of guessing.
fn spawn_size_probe(
    spec: ModelSpec,
    dir: PathBuf,
    token: CancelToken,
    total: std::sync::Arc<AtomicU64>,
) {
    std::thread::spawn(move || {
        let mut bytes = 0_u64;
        for artifact in &spec.artifacts {
            if token.is_cancelled() {
                return;
            }
            if dir.join(&artifact.filename).is_file() {
                continue;
            }
            let Some(size) = content_length(&artifact.url) else {
                return;
            };
            bytes += size;
        }
        if bytes > 0 {
            total.store(bytes, Ordering::Relaxed);
        }
    });
}

fn content_length(url: &str) -> Option<u64> {
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return None;
    }
    let output = std::process::Command::new("curl")
        .args(["-sIL", "--max-time", "20", "--", url])
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let headers = String::from_utf8_lossy(&output.stdout);
    headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .filter(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .filter_map(|(_, value)| value.trim().parse::<u64>().ok())
        // The last response wins: HEAD follows redirects to the CDN that serves the file.
        .next_back()
}

/// Delete every partial download of an aborted install.
///
/// [`remove_partial_files`] clears the model directory itself; multi-file models also leave
/// `*.part` files next to their voices, so the subdirectories are swept here too.
fn remove_partial(dir: &Path) {
    if let Ok(runtime) = tokio::runtime::Builder::new_current_thread().build() {
        let _ = runtime.block_on(remove_partial_files(dir));
    }
    fn sweep(dir: &Path) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                sweep(&path);
                continue;
            }
            let is_part = path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("part"));
            if is_part {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    sweep(dir);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn progress_at(done: u64, total: u64, speed: f64) -> JobProgress {
        JobProgress {
            bytes_done: done,
            speed_mb_s: Some(speed),
            eta_secs: eta_secs(done, Some(total), Some(speed)),
            percent: percent_done(done, Some(total)),
            bytes_total: Some(total),
            ..JobProgress::new("pull-kokoro", "Downloading Kokoro 82M")
        }
    }

    #[test]
    fn percent_is_clamped_and_unknown_totals_do_not_divide_by_zero() {
        assert_eq!(percent_done(0, Some(1_000)), 0.0);
        assert_eq!(percent_done(250, Some(1_000)), 25.0);
        assert_eq!(percent_done(1_500, Some(1_000)), 100.0);
        assert_eq!(percent_done(900, Some(0)), 0.0);
        assert_eq!(percent_done(900, None), 0.0);
    }

    #[test]
    fn eta_needs_both_a_total_and_a_measured_speed() {
        // 10 MB left at 2 MB/s.
        assert_eq!(eta_secs(40_000_000, Some(50_000_000), Some(2.0)), Some(5));
        // A ceiling, so a fast finish reads as "1s left" and never as "0s left".
        assert_eq!(eta_secs(49_000_000, Some(50_000_000), Some(500.0)), Some(1));
        assert_eq!(eta_secs(40_000_000, None, Some(2.0)), None);
        assert_eq!(eta_secs(40_000_000, Some(50_000_000), None), None);
        assert_eq!(eta_secs(40_000_000, Some(50_000_000), Some(0.0)), None);
        assert_eq!(eta_secs(40_000_000, Some(50_000_000), Some(f64::NAN)), None);
        // Already past the estimate: nothing left.
        assert_eq!(eta_secs(60_000_000, Some(50_000_000), Some(2.0)), Some(0));
    }

    #[test]
    fn progress_detail_reads_percent_speed_and_eta() {
        let progress = progress_at(42_100_000, 310_500_000, 8.4);
        assert_eq!(progress.bytes_label(), "42.1 MB / 310.5 MB");
        assert_eq!(progress.speed_label(), "8.4 MB/s");
        assert_eq!(progress.percent, 13.558_776);
        assert_eq!(progress.eta_secs, Some(32));
        let detail = progress.detail();
        assert_eq!(detail, "14% · 42.1 MB / 310.5 MB · 8.4 MB/s · 32s left");

        // Small downloads read in kilobytes.
        assert_eq!(format_bytes(900), "1 KB");
        assert_eq!(format_bytes(12_400), "12 KB");
        assert_eq!(format_bytes(15_600), "16 KB");
        // Without a total the card shows what moved, and no percentage claim.
        let unknown = JobProgress {
            bytes_done: 3_500_000,
            ..JobProgress::new("pull-kokoro", "Downloading Kokoro 82M")
        };
        assert_eq!(unknown.percent, 0.0);
        assert_eq!(unknown.detail(), "0% · 3.5 MB · — · —");
    }

    #[test]
    fn eta_formatting_covers_seconds_minutes_and_hours() {
        assert_eq!(format_eta(0), "0s");
        assert_eq!(format_eta(59), "59s");
        assert_eq!(format_eta(65), "1m 05s");
        assert_eq!(format_eta(3_600), "1h 00m");
        assert_eq!(format_eta(7_325), "2h 02m");
    }

    #[test]
    fn speed_meter_smooths_samples_and_ignores_the_first_one() {
        let mut meter = SpeedMeter::new();
        let start = Instant::now();
        assert_eq!(meter.sample(0, start), None);
        // 3 MB in 1 s.
        let speed = meter
            .sample(3_000_000, start + Duration::from_secs(1))
            .unwrap();
        assert!((speed - 3.0).abs() < 0.001, "{speed}");
        // Another 3 MB in the next second smooths to the same rate.
        let speed = meter
            .sample(6_000_000, start + Duration::from_secs(2))
            .unwrap();
        assert!((speed - 3.0).abs() < 0.001, "{speed}");
        // A stall pulls the smoothed speed down instead of snapping to zero.
        let stalled = meter
            .sample(6_000_000, start + Duration::from_secs(3))
            .unwrap();
        assert!(stalled < 3.0 && stalled > 0.0, "{stalled}");
    }

    #[test]
    fn cancelled_install_cleans_up_its_partial_files() {
        let root = std::env::temp_dir().join(format!("pex-job-cancel-{}", std::process::id()));
        let spec = find_model("kokoro-82m-int8").unwrap();
        let dir = spec.model_dir(&root);
        std::fs::create_dir_all(dir.join("voices")).unwrap();
        std::fs::write(dir.join("model_quantized.onnx.part"), b"half").unwrap();
        std::fs::write(dir.join("voices/af_heart.bin.part"), b"half").unwrap();

        let _progress = progress_lock();
        let (guard, token) = JobGuard::begin("pull-kokoro-82m-int8");
        let progress = JobProgress::new("pull-kokoro-82m-int8", "Downloading Kokoro");
        publish_progress(progress.clone());
        assert_eq!(current_progress(), Some(progress));

        // The Cancel button cancels the active job and names it.
        assert_eq!(
            request_cancel_active_job().as_deref(),
            Some("pull-kokoro-82m-int8")
        );
        assert!(token.is_cancelled());

        remove_partial(&dir);
        assert!(!dir.join("model_quantized.onnx.part").exists());
        assert!(!dir.join("voices/af_heart.bin.part").exists());

        drop(guard);
        assert_eq!(current_progress(), None);
        // Cancelling with nothing running is a no-op.
        assert_eq!(request_cancel_active_job(), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn download_meter_counts_new_files_and_partials_but_not_known_files() {
        let root = std::env::temp_dir().join(format!("pex-job-meter-{}", std::process::id()));
        std::fs::create_dir_all(root.join("voices")).unwrap();
        std::fs::write(root.join("model.onnx"), b"already here").unwrap();
        let known = files_under(&root);

        // A partial download and a finished artifact both count; the existing file does not.
        std::fs::write(root.join("model.onnx.part"), vec![0_u8; 1_000]).unwrap();
        assert_eq!(downloaded_bytes(&root, &known), 1_000);
        std::fs::write(root.join("voices/af_heart.bin"), vec![0_u8; 500]).unwrap();
        assert_eq!(downloaded_bytes(&root, &known), 1_500);

        // The partial file becoming the artifact keeps the total monotone.
        std::fs::rename(root.join("model.onnx.part"), root.join("extra.onnx")).unwrap();
        assert_eq!(downloaded_bytes(&root, &known), 1_500);
        let _ = std::fs::remove_dir_all(&root);
    }
}
