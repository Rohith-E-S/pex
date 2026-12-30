pub mod http;

pub use pex_text::spoken::{format_agent_reply, format_agent_reply_with_prefix};

use std::{
    path::{Path, PathBuf},
    process::Stdio,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use pex_audio::{
    AudioPlayer, AudioSegment, AudioSnapshot, PlaybackState, SpilledChapter,
    earcons::{Earcon, play_earcon},
    export_spilled_chapters, write_wav_to, wsola_time_stretch,
};
use pex_core::{
    PexError, Result,
    catalog::{EngineKind, RuntimeKind, find_model, installed_models},
    chunking::plan_chunks_and_bursts,
    config::{AgentProfile, DictationInjectMode, PexConfig, default_agent_label},
    download::JobRegistry,
    hardware::{HardwareProfile, LoadFitDecision},
    ipc::{
        DaemonPhase, DaemonRequest, DaemonResponse, DaemonStatus, MAX_FRAME_BYTES, VoiceEvent,
        VoiceSessionState, WorkerRequest, WorkerResponse, f32_slice_to_le_bytes,
        le_bytes_to_f32_vec_checked, read_json_frame, read_raw_frame, write_json_frame,
        write_raw_frame,
    },
    lifecycle::{ModelBackendLifecycle, ModelLifecycleManager, ModelState},
    voices::{VoiceProfile, VoiceStore},
};
use pex_platform::{
    ActiveAppInfo,
    active_window::detect_active_app,
    inject::{
        InjectMethod, InjectOptions, InjectOutcome, InjectPreference, PasteShortcut, inject_text,
    },
};
use pex_text::{
    Chapter, RulesConfig,
    dictation::{DictationCommand, process_dictation},
    prepare_speech,
    sandbox::{SpeakHookContext, maybe_run_before_speak},
};
use tokio::{
    io::BufReader,
    net::UnixListener,
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::{Mutex, Notify, broadcast, watch},
    task::JoinHandle,
};

struct WorkerHandle {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    /// Whether the loaded engine applies playback speed itself. When false
    /// (Chatterbox/Qwen3 in the Python worker), speed is applied here by
    /// time-stretching instead of being silently ignored.
    supports_native_speed: bool,
}

struct SttWorkerHandle {
    model_id: String,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for SttWorkerHandle {
    fn drop(&mut self) {
        signal_process_group(self.child.id(), libc::SIGKILL);
        let _ = self.child.start_kill();
        let _ = self.child.try_wait();
    }
}

const WORKER_LOAD_TIMEOUT: Duration = Duration::from_secs(300);
const WORKER_SYNTH_TIMEOUT: Duration = Duration::from_secs(600);
const WORKER_TRANSCRIBE_TIMEOUT: Duration = Duration::from_secs(120);
/// A paused speech unloads its model after this long; resume reloads it.
const PAUSE_UNLOAD_TIMEOUT: Duration = Duration::from_secs(30);
/// Max segments allowed to queue ahead of playback before synthesis pauses.
const MAX_QUEUED_AHEAD: usize = 16;

/// Fall back to the model's first curated voice when `voice` is not one of
/// the voices the chosen spec ships. Cloned profiles always pass through,
/// as do unknown models and specs without a curated voice list.
fn fallback_unsupported_voice(model_id: &str, voice: String, has_cloned_profile: bool) -> String {
    if has_cloned_profile {
        return voice;
    }
    if let Some(spec) = find_model(model_id)
        && !spec.voices.is_empty()
        && !spec.voices.iter().any(|candidate| candidate == &voice)
    {
        let fallback = spec.voices[0].clone();
        tracing::warn!(
            model_id,
            requested_voice = %voice,
            fallback_voice = %fallback,
            "voice is not available for model; falling back to first curated voice"
        );
        return fallback;
    }
    voice
}

/// Regular file with any execute bit (Unix); on other platforms, any file.
fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn resolve_supported_voice(model_id: &str, voice: String) -> String {
    let has_cloned_profile = VoiceStore::load_or_default()
        .ok()
        .and_then(|store| store.get(&voice).cloned())
        .is_some();
    fallback_unsupported_voice(model_id, voice, has_cloned_profile)
}

static SPILL_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Write one chapter's samples to a uniquely-named spill WAV in the temp
/// dir (`create_new`, 0600 on Unix). The partial file is removed on error.
fn create_spill_wav(sample_rate: u32, samples: &[f32]) -> Result<PathBuf> {
    for _ in 0..100 {
        let id = SPILL_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("pex-chapter-{}-{id}.wav", std::process::id()));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&path) {
            Ok(file) => {
                return match write_wav_to(file, sample_rate, samples) {
                    Ok(()) => Ok(path),
                    Err(error) => {
                        let _ = std::fs::remove_file(&path);
                        Err(error)
                    }
                };
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
    Err(PexError::Audio(
        "could not create a unique chapter spill file".into(),
    ))
}

const MAX_FAILED_RECORDINGS: usize = 20;

/// Directory where failed voice recordings are kept for retry with `pex transcribe`.
pub fn failed_audio_dir() -> PathBuf {
    if let Some(state) = std::env::var_os("XDG_STATE_HOME") {
        let path = PathBuf::from(state);
        if path.is_absolute() {
            return path.join("pex").join("failed-audio");
        }
    }
    PexConfig::data_dir().join("failed-audio")
}

static FAILED_REC_ID: AtomicU64 = AtomicU64::new(0);

/// Save a failed utterance WAV (`0o600` on Unix) and prune older files beyond 20.
fn save_failed_recording(sample_rate: u32, samples: &[f32]) -> Result<PathBuf> {
    let dir = failed_audio_dir();
    std::fs::create_dir_all(&dir)?;
    chmod_best_effort(&dir, 0o700);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let (path, mut file) = (0..100)
        .find_map(|_| {
            let id = FAILED_REC_ID.fetch_add(1, Ordering::Relaxed);
            let candidate = dir.join(format!("failed-{stamp}-{}-{id}.wav", std::process::id()));
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            match opts.open(&candidate) {
                Ok(file) => Some(Ok((candidate, file))),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(err) => Some(Err(err)),
            }
        })
        .ok_or_else(|| {
            PexError::Audio("could not create a unique failed recording file".into())
        })??;
    if let Err(err) = write_wav_to(&mut file, sample_rate, samples) {
        let _ = std::fs::remove_file(&path);
        return Err(err);
    }
    prune_failed_recordings(&dir, MAX_FAILED_RECORDINGS);
    Ok(path)
}

fn prune_failed_recordings(dir: &Path, keep: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut wavs: Vec<(std::time::SystemTime, PathBuf)> = entries
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")))
        .map(|p| {
            let mtime = std::fs::metadata(&p)
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);
            (mtime, p)
        })
        .collect();
    if wavs.len() <= keep {
        return;
    }
    wavs.sort_by_key(|(t, _)| *t);
    let remove_count = wavs.len() - keep;
    for (_, path) in wavs.into_iter().take(remove_count) {
        let _ = std::fs::remove_file(path);
    }
}

/// Most recent failed recording saved by `listen_once`, if any.
pub fn latest_failed_recording() -> Option<PathBuf> {
    let dir = failed_audio_dir();
    let entries = std::fs::read_dir(dir).ok()?;
    entries
        .filter_map(std::result::Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")))
        .max_by_key(|p| {
            std::fs::metadata(p)
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH)
        })
}

/// Clamp a requested speed to 0.5..=3.0; non-finite speeds fall back.
fn clamp_speed(speed: f32, fallback: f32) -> f32 {
    if speed.is_finite() {
        speed.clamp(0.5, 3.0)
    } else if fallback.is_finite() {
        fallback.clamp(0.5, 3.0)
    } else {
        1.0
    }
}

#[cfg(unix)]
fn chmod_best_effort(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    if let Err(err) = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)) {
        tracing::warn!(
            "failed to set permissions {mode:o} on {}: {err}",
            path.display()
        );
    }
}

#[cfg(not(unix))]
fn chmod_best_effort(_path: &Path, _mode: u32) {}

/// Poison a desynced worker: drop its handle and SIGKILL its process group so
/// the next request reloads a fresh worker instead of reusing a bad stream.
async fn poison_worker(worker: &mut Option<WorkerHandle>) {
    let Some(mut handle) = worker.take() else {
        return;
    };
    signal_process_group(handle.child.id(), libc::SIGKILL);
    let _ = handle.child.start_kill();
    let _ = tokio::time::timeout(Duration::from_secs(2), handle.child.wait()).await;
}

/// Cached [`VoiceStore`] plus the `voices.json` (mtime, len) stamp it was
/// loaded under (`None` stamp when the file is missing).
type VoiceStoreCache = std::sync::Mutex<Option<(Option<(SystemTime, u64)>, Arc<VoiceStore>)>>;

/// Owns the native worker process and its length-prefixed protocol streams.
pub struct WorkerProcessBackend {
    /// Config snapshot used at model-load time; replaced on hot reload.
    config: Mutex<PexConfig>,
    hardware: HardwareProfile,
    test_synth: bool,
    worker: Mutex<Option<WorkerHandle>>,
    /// Cached [`VoiceStore`] keyed by the `voices.json` (mtime, len) stamp
    /// (`None` stamp when the file is missing): synthesis runs per chunk, so
    /// re-reading the file for every chunk is wasted IO. Reloads only when
    /// the stamp changes; a load error caches the default (empty) store,
    /// which yields no profile exactly like the previous per-chunk load.
    voice_store_cache: VoiceStoreCache,
}

impl WorkerProcessBackend {
    fn new(config: PexConfig, hardware: HardwareProfile, test_synth: bool) -> Self {
        Self {
            config: Mutex::new(config),
            hardware,
            test_synth,
            worker: Mutex::new(None),
            voice_store_cache: std::sync::Mutex::new(None),
        }
    }

    async fn set_config(&self, config: PexConfig) {
        *self.config.lock().await = config;
    }

    async fn config_snapshot(&self) -> PexConfig {
        self.config.lock().await.clone()
    }

    fn worker_path() -> PathBuf {
        if let Some(path) = std::env::var_os("PEX_WORKER_BIN") {
            return PathBuf::from(path);
        }
        if let Ok(exe) = std::env::current_exe() {
            // Installed layout puts the worker beside the daemon binary;
            // cargo's test layout puts the test executable several levels
            // below the directory holding the built worker binary
            // (e.g. target/debug/deps/<test> or
            // target/debug/build/<pkg>/<hash>/out/<test>), so search
            // ancestors as well as the exe's own directory.
            let mut dir = exe.parent();
            for _ in 0..6 {
                let Some(current) = dir else { break };
                let candidate = current.join("pex-worker-native");
                if is_executable_file(&candidate) {
                    return candidate;
                }
                dir = current.parent();
            }
        }
        PathBuf::from("pex-worker-native")
    }

    fn map_worker_io(error: std::io::Error) -> PexError {
        PexError::Worker(error.to_string())
    }

    /// The cloned voice profile for `voice`, from the cached [`VoiceStore`]
    /// (see `voice_store_cache`). A load error yields no profile, matching
    /// the previous load-per-chunk behavior.
    fn cached_voice_profile(&self, voice: &str) -> Option<VoiceProfile> {
        let stamp = match std::fs::metadata(VoiceStore::path()) {
            Ok(metadata) => Some((metadata.modified().unwrap_or(UNIX_EPOCH), metadata.len())),
            Err(_) => None,
        };
        let mut cache = self
            .voice_store_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((cached_stamp, store)) = cache.as_ref()
            && *cached_stamp == stamp
        {
            return store.get(voice).cloned();
        }
        let store = Arc::new(VoiceStore::load_or_default().unwrap_or_default());
        let profile = store.get(voice).cloned();
        *cache = Some((stamp, store));
        profile
    }

    async fn synthesize(&self, text: &str, voice: &str, speed: f32) -> Result<(u32, Vec<f32>)> {
        let profile = self.cached_voice_profile(voice);
        let (reference_audio, reference_text) = match profile {
            Some(p) => (
                Some(p.reference_audio.to_string_lossy().into_owned()),
                p.reference_text,
            ),
            None => (None, None),
        };
        let mut worker_guard = self.worker.lock().await;
        let supports_native_speed = worker_guard
            .as_ref()
            .is_none_or(|worker| worker.supports_native_speed);
        // Engines without native speed (Chatterbox/Qwen3) are asked for
        // speed 1.0 and their audio is time-stretched below, instead of the
        // requested speed being silently ignored.
        let request_speed = if supports_native_speed { speed } else { 1.0 };

        // Drop guard: if this future is aborted/cancelled at ANY await point
        // after writing Synthesize (barge-in, stop, HTTP disconnect), kill
        // the worker process group synchronously so stale PCM can never leak
        // into the next request.
        struct InFlightGuard<'a> {
            worker: &'a mut Option<WorkerHandle>,
            armed: bool,
        }
        impl Drop for InFlightGuard<'_> {
            fn drop(&mut self) {
                if self.armed
                    && let Some(mut handle) = self.worker.take()
                {
                    signal_process_group(handle.child.id(), libc::SIGKILL);
                    let _ = handle.child.start_kill();
                }
            }
        }

        let mut in_flight = InFlightGuard {
            worker: &mut worker_guard,
            armed: false,
        };
        let mut framed_error = false;
        let result = async {
            let worker = in_flight
                .worker
                .as_mut()
                .ok_or_else(|| PexError::Worker("worker is not running".into()))?;
            // Arm before writing: even a partial write could desync the stream.
            in_flight.armed = true;
            let cfg = self.config_snapshot().await;
            let preset = cfg.tts_style_preset;
            let exaggeration = Some(
                cfg.tts_exaggeration
                    .unwrap_or_else(|| preset.default_exaggeration()),
            );
            let cfg_weight = Some(
                cfg.tts_cfg_weight
                    .unwrap_or_else(|| preset.default_cfg_weight()),
            );
            let temperature = Some(
                cfg.tts_temperature
                    .unwrap_or_else(|| preset.default_temperature()),
            );
            let instruct = Some(
                cfg.tts_instruct
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| preset.default_instruct().to_string()),
            );
            let natural_pauses = cfg.natural_pauses;
            write_json_frame(
                &mut worker.stdin,
                &WorkerRequest::Synthesize {
                    text: text.to_owned(),
                    voice: voice.to_owned(),
                    speed: request_speed,
                    reference_audio,
                    reference_text,
                    exaggeration,
                    cfg_weight,
                    temperature,
                    instruct,
                    natural_pauses,
                },
            )
            .await
            .map_err(Self::map_worker_io)?;
            let response: WorkerResponse =
                tokio::time::timeout(WORKER_SYNTH_TIMEOUT, read_json_frame(&mut worker.stdout))
                    .await
                    .map_err(|_| {
                        PexError::Worker(format!(
                            "worker timed out after {}s while synthesizing",
                            WORKER_SYNTH_TIMEOUT.as_secs()
                        ))
                    })?
                    .map_err(Self::map_worker_io)?
                    .ok_or_else(|| PexError::Worker("worker exited while synthesizing".into()))?;
            match response {
                WorkerResponse::AudioChunk {
                    sample_rate,
                    pcm_f32_le_bytes,
                } => {
                    let bytes = tokio::time::timeout(
                        WORKER_SYNTH_TIMEOUT,
                        read_raw_frame(&mut worker.stdout),
                    )
                    .await
                    .map_err(|_| {
                        PexError::Worker(format!(
                            "worker timed out after {}s while reading audio",
                            WORKER_SYNTH_TIMEOUT.as_secs()
                        ))
                    })?
                    .map_err(Self::map_worker_io)?
                    .ok_or_else(|| PexError::Worker("worker omitted audio frame".into()))?;
                    in_flight.armed = false;
                    if bytes.len() != pcm_f32_le_bytes {
                        // Frame mismatch: re-arm poison so we don't reuse bad stream.
                        in_flight.armed = true;
                        Err(PexError::Worker(format!(
                            "worker announced {pcm_f32_le_bytes} audio bytes but sent {}",
                            bytes.len()
                        )))
                    } else {
                        match le_bytes_to_f32_vec_checked(&bytes) {
                            Ok(samples) => Ok((sample_rate, samples)),
                            Err(err) => {
                                in_flight.armed = true;
                                Err(PexError::Worker(format!("invalid worker PCM frame: {err}")))
                            }
                        }
                    }
                }
                WorkerResponse::Error { message } => {
                    // Well-framed Error leaves stream in sync.
                    in_flight.armed = false;
                    framed_error = true;
                    Err(PexError::Worker(message))
                }
                other => Err(PexError::Worker(format!(
                    "unexpected worker response: {other:?}"
                ))),
            }
        }
        .await;
        let result_is_err = result.is_err();
        if result_is_err && !framed_error {
            in_flight.armed = false;
        }
        drop(in_flight);
        match result {
            Ok((sample_rate, samples)) => {
                drop(worker_guard);
                let stretched = if supports_native_speed {
                    samples
                } else {
                    tokio::task::spawn_blocking(move || {
                        wsola_time_stretch(&samples, sample_rate, speed)
                    })
                    .await
                    .map_err(|e| PexError::Worker(format!("time-stretch task failed: {e}")))?
                };
                Ok((sample_rate, stretched))
            }
            Err(error) => {
                if !framed_error {
                    poison_worker(&mut worker_guard).await;
                }
                Err(error)
            }
        }
    }

    async fn stop_worker(&self) -> Result<()> {
        let mut worker_guard = self.worker.lock().await;
        let Some(mut worker) = worker_guard.take() else {
            return Ok(());
        };
        let shutdown_deadline = tokio::time::Instant::now() + Duration::from_millis(1500);
        let _ = write_json_frame(&mut worker.stdin, &WorkerRequest::Shutdown).await;
        if tokio::time::timeout_at(
            shutdown_deadline,
            read_json_frame::<_, WorkerResponse>(&mut worker.stdout),
        )
        .await
        .is_ok_and(|result| matches!(result, Ok(Some(WorkerResponse::Bye))))
        {
            let _ = tokio::time::timeout_at(shutdown_deadline, worker.child.wait()).await;
        }
        if worker.child.try_wait().ok().flatten().is_none() {
            signal_process_group(worker.child.id(), libc::SIGTERM);
            if tokio::time::timeout(Duration::from_millis(500), worker.child.wait())
                .await
                .is_err()
            {
                signal_process_group(worker.child.id(), libc::SIGKILL);
                let _ = worker.child.wait().await;
            }
        }
        Ok(())
    }
}

#[cfg(unix)]
fn signal_process_group(pid: Option<u32>, signal: i32) {
    if let Some(pid) = pid {
        // Workers are spawned as process group leaders (pgid == pid).
        unsafe {
            // SAFETY: kill(2) with a negative pid targets the process group
            // whose leader is our direct child; the cast cannot wrap for
            // realistic pids (heavily below PID_MAX) on supported platforms.
            let _ = libc::kill(-(pid as libc::pid_t), signal);
        }
    }
}

#[cfg(not(unix))]
fn signal_process_group(pid: Option<u32>, _signal: i32) {
    let _ = pid;
}

const EMBEDDED_PY_WORKER: &str = include_str!("../../../workers/pex-py-worker/worker.py");

static PY_WORKER_TMP_ID: AtomicU64 = AtomicU64::new(0);

async fn build_python_worker_command(engine: EngineKind) -> Result<Command> {
    let worker_dir = PexConfig::workers_dir();
    tokio::fs::create_dir_all(&worker_dir).await?;
    let script_path = worker_dir.join("worker.py");
    let needs_write = tokio::fs::read_to_string(&script_path)
        .await
        .map(|cur| cur != EMBEDDED_PY_WORKER)
        .unwrap_or(true);
    if needs_write {
        // Write to a sibling temp file and rename atomically so concurrent
        // processes cannot observe a truncated worker.py.
        let id = PY_WORKER_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let tmp_path = worker_dir.join(format!("worker.py.tmp-{}-{id}", std::process::id()));
        if let Err(err) = tokio::fs::write(&tmp_path, EMBEDDED_PY_WORKER).await {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(err.into());
        }
        if let Err(err) = tokio::fs::rename(&tmp_path, &script_path).await {
            let _ = tokio::fs::remove_file(&tmp_path).await;
            return Err(err.into());
        }
    }

    let engine_slug = engine.worker_slug().unwrap_or("default");
    let venv_python = PexConfig::venvs_dir()
        .join(engine_slug)
        .join("bin")
        .join("python");

    if venv_python.is_file() {
        let mut cmd = Command::new(venv_python);
        cmd.arg(script_path);
        return Ok(cmd);
    }

    let mut cmd = Command::new("python3");
    cmd.arg(script_path);
    Ok(cmd)
}

impl ModelBackendLifecycle for WorkerProcessBackend {
    fn load_model<'a>(
        &'a self,
        model_id: &'a str,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Option<u32>>> + Send + 'a>> {
        Box::pin(async move {
            let config = self.config_snapshot().await;
            let spec =
                find_model(model_id).ok_or_else(|| PexError::UnknownModel(model_id.into()))?;
            let synthetic =
                self.test_synth || std::env::var("PEX_WORKER_TEST_SYNTH").as_deref() == Ok("1");
            let use_gpu = if synthetic {
                false
            } else {
                let detected = HardwareProfile::detect();
                match detected.check_model_fit(
                    spec.estimated_ram_mb,
                    spec.estimated_vram_mb,
                    config.unified_memory_floor_mb,
                ) {
                    LoadFitDecision::InsufficientMemory {
                        needed_mb,
                        available_mb,
                    } => {
                        return Err(PexError::InsufficientMemory {
                            needed_mb,
                            available_mb,
                        });
                    }
                    LoadFitDecision::FallbackCpu { .. } => false,
                    LoadFitDecision::FitsGpu => true,
                }
            };
            let model_dir = if synthetic {
                "__test__".to_owned()
            } else {
                let models_dir = PexConfig::models_dir();
                if !spec.is_installed(&models_dir) {
                    return Err(PexError::ModelNotInstalled(model_id.into()));
                }
                spec.model_dir(&models_dir).to_string_lossy().into_owned()
            };

            // Protect against a stale worker left by an earlier failed call.
            self.stop_worker().await?;
            let mut command = match spec.runtime {
                RuntimeKind::NativeOnnx => Command::new(Self::worker_path()),
                RuntimeKind::PythonUvWorker => build_python_worker_command(spec.engine).await?,
            };
            command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                // Worker diagnostics (engine load failures, tracing) go to
                // this daemon's stderr (journal/terminal/log file) rather
                // than being discarded; stdout stays the protocol channel.
                .stderr(Stdio::inherit())
                .kill_on_drop(true);
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                command.as_std_mut().process_group(0);
            }
            let mut child = command.spawn().map_err(|e| {
                PexError::Worker(format!(
                    "failed to spawn worker: {e} (set PEX_WORKER_BIN to override)"
                ))
            })?;
            let pid = child.id();
            let stdin = child
                .stdin
                .take()
                .ok_or_else(|| PexError::Worker("worker stdin unavailable".into()))?;
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| PexError::Worker("worker stdout unavailable".into()))?;
            let mut handle = WorkerHandle {
                child,
                stdin,
                stdout: BufReader::new(stdout),
                supports_native_speed: spec.supports_native_speed,
            };
            if let Err(error) = write_json_frame(
                &mut handle.stdin,
                &WorkerRequest::LoadModel {
                    model_id: model_id.to_owned(),
                    model_dir,
                    use_gpu,
                    threads: self
                        .hardware
                        .recommended_cpu_threads(config.max_cpu_threads),
                },
            )
            .await
            .map_err(Self::map_worker_io)
            {
                signal_process_group(handle.child.id(), libc::SIGKILL);
                let _ = handle.child.start_kill();
                let _ = handle.child.wait().await;
                return Err(error);
            }
            let response_result =
                tokio::time::timeout(WORKER_LOAD_TIMEOUT, read_json_frame(&mut handle.stdout))
                    .await
                    .map_err(|_| {
                        PexError::Worker(format!(
                            "worker timed out after {}s while loading model",
                            WORKER_LOAD_TIMEOUT.as_secs()
                        ))
                    })
                    .and_then(|result| result.map_err(Self::map_worker_io))
                    .and_then(|option| {
                        option.ok_or_else(|| {
                            PexError::Worker("worker exited while loading model".into())
                        })
                    });
            let response: WorkerResponse = match response_result {
                Ok(response) => response,
                Err(error) => {
                    signal_process_group(handle.child.id(), libc::SIGKILL);
                    let _ = handle.child.start_kill();
                    let _ = handle.child.wait().await;
                    return Err(error);
                }
            };
            match response {
                WorkerResponse::Loaded { .. } => {
                    *self.worker.lock().await = Some(handle);
                    Ok(pid)
                }
                WorkerResponse::Error { message } => {
                    signal_process_group(handle.child.id(), libc::SIGKILL);
                    let _ = handle.child.start_kill();
                    let _ = handle.child.wait().await;
                    Err(PexError::Worker(message))
                }
                other => {
                    signal_process_group(handle.child.id(), libc::SIGKILL);
                    let _ = handle.child.start_kill();
                    let _ = handle.child.wait().await;
                    Err(PexError::Worker(format!(
                        "unexpected load response: {other:?}"
                    )))
                }
            }
        })
    }

    fn unload_model<'a>(
        &'a self,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move { self.stop_worker().await })
    }
}

impl Drop for WorkerProcessBackend {
    fn drop(&mut self) {
        if let Some(mut worker) = self.worker.get_mut().take() {
            signal_process_group(worker.child.id(), libc::SIGKILL);
            let _ = worker.child.start_kill();
            let _ = worker.child.try_wait();
        }
    }
}

struct ActiveSpeech {
    handle: JoinHandle<()>,
    model_id: String,
}

/// How many characters of the active text the status preview keeps.
const PREVIEW_CHARS: usize = 80;

/// Collapse whitespace and keep the first ~[`PREVIEW_CHARS`] characters of `text`.
fn preview_of(text: &str) -> Option<String> {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return None;
    }
    let mut preview = String::with_capacity(PREVIEW_CHARS + 1);
    for (index, ch) in normalized.chars().enumerate() {
        if index >= PREVIEW_CHARS {
            preview.push('…');
            break;
        }
        preview.push(ch);
    }
    Some(preview)
}

fn chunk_position_message(prefix: &str, audio: &AudioSnapshot, chunk_base: usize) -> String {
    format!(
        "{prefix} {}/{}",
        chunk_base + audio.current_chunk.min(audio.total_chunks),
        chunk_base + audio.total_chunks
    )
}

/// Phase bookkeeping that cannot be derived from the model/audio state alone.
#[derive(Debug, Default)]
struct PhaseTracker {
    /// Phase that outranks the derived one: capture in progress, or a sticky error.
    explicit: Option<DaemonPhase>,
    preview_text: Option<String>,
    /// 1-based chunk currently being synthesized; 0 when nothing is queued.
    synth_chunk: usize,
    synth_total: usize,
    /// Number of chunks skipped before the queued ones (1-based `start_chunk - 1`),
    /// so status chunk counters stay aligned with the full chapter plan.
    chunk_base: usize,
}

impl PhaseTracker {
    fn reset(&mut self) {
        self.explicit = None;
        self.preview_text = None;
        self.synth_chunk = 0;
        self.synth_total = 0;
        self.chunk_base = 0;
    }
}

/// What a `Speak` request did: queued audio, skipped by the hook, or nothing readable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpeakDisposition {
    Queued,
    Skipped,
    Empty,
}

impl SpeakDisposition {
    fn message(self) -> &'static str {
        match self {
            Self::Queued => "speech queued",
            Self::Skipped => "skipped by before-speak hook",
            Self::Empty => "nothing to speak after cleaning",
        }
    }
}

const PTT_MAX_DURATION: Duration = Duration::from_secs(120);

fn map_inject_preference(mode: DictationInjectMode) -> InjectPreference {
    match mode {
        DictationInjectMode::Auto => InjectPreference::Auto,
        DictationInjectMode::Wtype => InjectPreference::Wtype,
        DictationInjectMode::Clipboard => InjectPreference::Clipboard,
        DictationInjectMode::Ydotool => InjectPreference::Ydotool,
        DictationInjectMode::Xdotool => InjectPreference::Xdotool,
        DictationInjectMode::ClipboardOnly => InjectPreference::ClipboardOnly,
    }
}

fn parse_paste_shortcut(value: &str) -> Option<PasteShortcut> {
    match value.trim().to_ascii_lowercase().as_str() {
        "ctrl+v" => Some(PasteShortcut::CtrlV),
        "ctrl+shift+v" => Some(PasteShortcut::CtrlShiftV),
        "shift+insert" => Some(PasteShortcut::ShiftInsert),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DictationOverrides {
    preference: InjectPreference,
    shortcut: Option<PasteShortcut>,
    submit: bool,
    trailing_space: bool,
    restore_clipboard: bool,
}

fn is_supported_stt_engine(e: EngineKind) -> bool {
    matches!(
        e,
        EngineKind::MoonshineOnnx
            | EngineKind::ParakeetOnnx
            | EngineKind::CohereOnnx
            | EngineKind::SenseVoiceOnnx
            | EngineKind::ParaformerOnnx
            | EngineKind::DolphinOnnx
            | EngineKind::OmnilingualOnnx
            | EngineKind::WhisperOnnx
    )
}

fn select_stt_model<'a>(
    stt_models: &'a [pex_core::catalog::ModelSpec],
    preferred_id: Option<&str>,
) -> Option<&'a pex_core::catalog::ModelSpec> {
    preferred_id
        .and_then(|id| stt_models.iter().find(|m| m.id == id))
        .filter(|m| is_supported_stt_engine(m.engine))
        .or_else(|| {
            stt_models
                .iter()
                .find(|m| is_supported_stt_engine(m.engine))
        })
}

fn resolve_agent_profile<'a>(
    config: &'a PexConfig,
    app_id: Option<&str>,
) -> Option<&'a AgentProfile> {
    let raw = app_id?.trim();
    if raw.is_empty() {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    let label = default_agent_label(raw).to_ascii_lowercase();
    config
        .agent_profiles
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(raw))
        .or_else(|| {
            config.agent_profiles.iter().find(|(key, _)| {
                let key_label = default_agent_label(key).to_ascii_lowercase();
                key.to_ascii_lowercase() == lower || key_label == label
            })
        })
        .map(|(_, profile)| profile)
}

fn resolve_dictation_overrides(
    config: &PexConfig,
    rules: &RulesConfig,
    target_app_id: Option<&str>,
    req_mode: Option<DictationInjectMode>,
    req_submit: Option<bool>,
    req_trailing_space: Option<bool>,
) -> DictationOverrides {
    let matched_rule = target_app_id.and_then(|app_id| {
        let lower = app_id.to_ascii_lowercase();
        rules.app_rules.iter().find(|rule| {
            !rule.app_id_contains.is_empty()
                && lower.contains(&rule.app_id_contains.to_ascii_lowercase())
        })
    });
    let rule_mode = matched_rule
        .and_then(|r| r.inject_mode.as_deref())
        .and_then(|s| DictationInjectMode::from_str(s).ok());
    let mode = req_mode
        .or(rule_mode)
        .unwrap_or(config.dictation_inject_mode);
    let shortcut = matched_rule
        .and_then(|r| r.paste_shortcut.as_deref())
        .and_then(parse_paste_shortcut);
    let submit = req_submit
        .or_else(|| matched_rule.and_then(|r| r.auto_submit))
        .unwrap_or(config.dictation_auto_submit);
    let trailing_space = req_trailing_space
        .or_else(|| matched_rule.and_then(|r| r.trailing_space))
        .unwrap_or(config.dictation_trailing_space);
    DictationOverrides {
        preference: map_inject_preference(mode),
        shortcut,
        submit,
        trailing_space,
        restore_clipboard: config.dictation_restore_clipboard,
    }
}

fn format_inject_status(
    target_app: Option<&str>,
    method: InjectMethod,
    fallback_clipboard_only: bool,
) -> String {
    if fallback_clipboard_only {
        if let Some(app) = target_app {
            format!("Copied to clipboard for {app} (direct typing unavailable)")
        } else {
            "Copied to clipboard (direct typing unavailable)".into()
        }
    } else if method == InjectMethod::ClipboardOnly {
        "Copied to clipboard".into()
    } else if let Some(app) = target_app {
        format!("Inserted into {app}")
    } else {
        format!("Inserted ({method})")
    }
}

struct PttSession {
    stop: Arc<AtomicBool>,
    notify: Arc<Notify>,
    submit: Option<bool>,
    inject_mode: Option<DictationInjectMode>,
    trailing_space: Option<bool>,
    app_id: Option<String>,
    handle: JoinHandle<Result<(String, Option<String>, u64)>>,
}

pub struct PexDaemon {
    config: PexConfig,
    active_speed: Mutex<f32>,
    audio: AudioPlayer,
    lifecycle: Arc<ModelLifecycleManager<WorkerProcessBackend>>,
    worker: Arc<WorkerProcessBackend>,
    speech: Mutex<Option<ActiveSpeech>>,
    phase: Mutex<PhaseTracker>,
    jobs: JobRegistry,
    /// Set while the user paused current playback. Guards pause-aware
    /// synthesis and the pause-unload timer.
    paused: AtomicBool,
    /// Serializes synthesis with forced pause-time unloads.
    synthesis_gate: Arc<Mutex<()>>,
    /// Serializes speak/cancel/stop pre-spawn transitions so concurrent calls
    /// cannot orphan tasks or drop a pause/stop issued before `speech` is set.
    speak_lock: Mutex<()>,
    /// Bumped whenever a pause timer should be abandoned (resume, stop, new speech).
    pause_generation: AtomicU64,
    pause_unload_timeout: Duration,
    voice_state: Mutex<VoiceSessionState>,
    mic_rms: Mutex<f32>,
    mic_muted: AtomicBool,
    last_transcript: Mutex<Option<String>>,
    last_target_app: Mutex<Option<String>>,
    inject_status: Mutex<Option<String>>,
    partial_transcript: Mutex<Option<String>>,
    active_agent: Mutex<Option<String>>,
    ptt_session: Mutex<Option<PttSession>>,
    ducked: AtomicBool,
    events_tx: broadcast::Sender<VoiceEvent>,
    stt_worker: Mutex<Option<SttWorkerHandle>>,
    test_synth: bool,
    shutdown_tx: watch::Sender<bool>,
    // Kept alive so `request_shutdown` still records the flag before the
    // serve loop subscribes.
    _shutdown_rx: watch::Receiver<bool>,
}

#[cfg(unix)]
fn ensure_private_socket_dir(dir: &Path) -> Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let meta = std::fs::symlink_metadata(dir)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(PexError::Config(format!(
            "refusing to use socket directory {}: must be a real directory, not a symlink",
            dir.display()
        )));
    }
    // SAFETY: geteuid(2) has no preconditions and cannot fail.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        return Err(PexError::Config(format!(
            "refusing to use socket directory {}: owned by uid {}, expected {euid}",
            dir.display(),
            meta.uid()
        )));
    }
    if meta.permissions().mode() & 0o077 != 0 {
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
        let updated = std::fs::symlink_metadata(dir)?;
        if updated.permissions().mode() & 0o077 != 0 {
            return Err(PexError::Config(format!(
                "socket directory {} is not private (mode {:o})",
                dir.display(),
                updated.permissions().mode() & 0o777
            )));
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn ensure_private_socket_dir(_dir: &Path) -> Result<()> {
    Ok(())
}

impl PexDaemon {
    pub fn new(
        config: PexConfig,
        hardware: HardwareProfile,
        headless_audio: bool,
        test_synth: bool,
    ) -> Arc<Self> {
        Self::new_with_pause_timeout(
            config,
            hardware,
            headless_audio,
            test_synth,
            PAUSE_UNLOAD_TIMEOUT,
        )
    }

    fn new_with_pause_timeout(
        config: PexConfig,
        hardware: HardwareProfile,
        headless_audio: bool,
        test_synth: bool,
        pause_unload_timeout: Duration,
    ) -> Arc<Self> {
        let worker = Arc::new(WorkerProcessBackend::new(
            config.clone(),
            hardware,
            test_synth,
        ));
        let lifecycle = ModelLifecycleManager::new(
            Arc::clone(&worker),
            Duration::from_secs(config.idle_unload_secs),
        );
        let audio = if headless_audio {
            AudioPlayer::new_headless(config.audio_drop_secs)
        } else {
            AudioPlayer::new(config.audio_drop_secs)
        };
        let default_speed = config.default_speed;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (events_tx, _) = broadcast::channel(64);
        Arc::new(Self {
            config,
            active_speed: Mutex::new(default_speed),
            audio,
            lifecycle,
            worker,
            speech: Mutex::new(None),
            phase: Mutex::new(PhaseTracker::default()),
            jobs: JobRegistry::new(),
            paused: AtomicBool::new(false),
            synthesis_gate: Arc::new(Mutex::new(())),
            speak_lock: Mutex::new(()),
            pause_generation: AtomicU64::new(0),
            pause_unload_timeout,
            voice_state: Mutex::new(VoiceSessionState::Idle),
            mic_rms: Mutex::new(0.0),
            mic_muted: AtomicBool::new(false),
            last_transcript: Mutex::new(None),
            last_target_app: Mutex::new(None),
            inject_status: Mutex::new(None),
            partial_transcript: Mutex::new(None),
            active_agent: Mutex::new(None),
            ptt_session: Mutex::new(None),
            ducked: AtomicBool::new(false),
            events_tx,
            stt_worker: Mutex::new(None),
            test_synth,
            shutdown_tx,
            _shutdown_rx: shutdown_rx,
        })
    }

    /// Subscribe to real-time conversational voice events emitted by the daemon.
    pub fn subscribe_events(&self) -> broadcast::Receiver<VoiceEvent> {
        self.events_tx.subscribe()
    }

    /// Emit a voice state transition event to all active subscribers.
    async fn set_voice_state(&self, state: VoiceSessionState, mic_rms: Option<f32>) {
        *self.voice_state.lock().await = state;
        let rms = if let Some(v) = mic_rms {
            let clean = if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            };
            *self.mic_rms.lock().await = clean;
            clean
        } else {
            *self.mic_rms.lock().await
        };
        let phase = self
            .phase
            .lock()
            .await
            .explicit
            .clone()
            .unwrap_or(DaemonPhase::Idle);
        let _ = self.events_tx.send(VoiceEvent::StateChanged {
            voice_state: state,
            phase,
            mic_rms: rms,
        });
    }

    async fn stop_stt_worker(&self) {
        let mut guard = self.stt_worker.lock().await;
        let Some(mut worker) = guard.take() else {
            return;
        };
        let deadline = tokio::time::Instant::now() + Duration::from_millis(1500);
        let _ = write_json_frame(&mut worker.stdin, &WorkerRequest::Shutdown).await;
        if tokio::time::timeout_at(
            deadline,
            read_json_frame::<_, WorkerResponse>(&mut worker.stdout),
        )
        .await
        .is_ok_and(|res| matches!(res, Ok(Some(WorkerResponse::Bye))))
        {
            let _ = tokio::time::timeout_at(deadline, worker.child.wait()).await;
        }
        if worker.child.try_wait().ok().flatten().is_none() {
            signal_process_group(worker.child.id(), libc::SIGTERM);
            if tokio::time::timeout(Duration::from_millis(500), worker.child.wait())
                .await
                .is_err()
            {
                signal_process_group(worker.child.id(), libc::SIGKILL);
                let _ = worker.child.wait().await;
            }
        }
    }

    async fn poison_stt_worker(guard: &mut Option<SttWorkerHandle>) {
        if let Some(mut worker) = guard.take() {
            signal_process_group(worker.child.id(), libc::SIGKILL);
            let _ = worker.child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(500), worker.child.wait()).await;
        }
    }

    async fn spawn_stt_worker(
        &self,
        model: &pex_core::catalog::ModelSpec,
        root: &Path,
    ) -> Result<SttWorkerHandle> {
        let worker_bin = WorkerProcessBackend::worker_path();
        if !is_executable_file(&worker_bin) {
            return Err(PexError::Worker(format!(
                "native worker binary not found at {}",
                worker_bin.display()
            )));
        }
        let mut cmd = Command::new(&worker_bin);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        let mut child = cmd
            .spawn()
            .map_err(|e| PexError::Worker(format!("failed to spawn STT worker: {e}")))?;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| PexError::Worker("STT worker missing stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| PexError::Worker("STT worker missing stdout".into()))?;
        let mut stdout = BufReader::new(stdout);
        let threads = self
            .config
            .max_cpu_threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get().min(4)));
        let req = WorkerRequest::LoadModel {
            model_id: model.id.clone(),
            model_dir: model.model_dir(root).to_string_lossy().into_owned(),
            use_gpu: false,
            threads,
        };
        if let Err(err) = write_json_frame(&mut stdin, &req)
            .await
            .map_err(WorkerProcessBackend::map_worker_io)
        {
            signal_process_group(child.id(), libc::SIGKILL);
            let _ = child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
            return Err(err);
        }
        let resp: WorkerResponse =
            match tokio::time::timeout(WORKER_LOAD_TIMEOUT, read_json_frame(&mut stdout))
                .await
                .map_err(|_| PexError::Worker("STT worker timed out while loading model".into()))
                .and_then(|r| r.map_err(WorkerProcessBackend::map_worker_io))
                .and_then(|opt| {
                    opt.ok_or_else(|| {
                        PexError::Worker("STT worker exited during model load".into())
                    })
                }) {
                Ok(resp) => resp,
                Err(err) => {
                    signal_process_group(child.id(), libc::SIGKILL);
                    let _ = child.start_kill();
                    let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
                    return Err(err);
                }
            };
        match resp {
            WorkerResponse::Loaded { .. } => Ok(SttWorkerHandle {
                model_id: model.id.clone(),
                child,
                stdin,
                stdout,
            }),
            WorkerResponse::Error { message } => {
                signal_process_group(child.id(), libc::SIGKILL);
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
                Err(PexError::Worker(message))
            }
            other => {
                signal_process_group(child.id(), libc::SIGKILL);
                let _ = child.start_kill();
                let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
                Err(PexError::Worker(format!(
                    "unexpected STT worker load response: {other:?}"
                )))
            }
        }
    }

    async fn score_silero_frame(
        worker: &mut SttWorkerHandle,
        frame: &[f32],
        reset: bool,
    ) -> Option<f32> {
        let bytes = f32_slice_to_le_bytes(frame);
        let req = WorkerRequest::ScoreVad {
            reset,
            pcm_f32_le_bytes: bytes.len(),
        };
        write_json_frame(&mut worker.stdin, &req).await.ok()?;
        write_raw_frame(&mut worker.stdin, &bytes).await.ok()?;
        let resp: WorkerResponse = tokio::time::timeout(
            Duration::from_millis(250),
            read_json_frame(&mut worker.stdout),
        )
        .await
        .ok()?
        .ok()??;
        match resp {
            WorkerResponse::VadScore { probability } => Some(probability),
            _ => None,
        }
    }

    /// Transcribe mono 16 kHz PCM on the STT worker without mutating
    /// `voice_state`, `last_transcript`, or emitting `VoiceEvent::Transcript`.
    /// Uses `try_lock()` so a rolling partial never blocks final decoding.
    async fn transcribe_partial_pcm(
        &self,
        samples: &[f32],
        language: Option<String>,
    ) -> Option<String> {
        if samples.is_empty() || self.test_synth {
            return None;
        }
        let root = PexConfig::models_dir();
        let stt_models =
            pex_core::catalog::installed_models_of_kind(&root, pex_core::catalog::ModelKind::Stt);
        if stt_models.is_empty() {
            return None;
        }
        let preferred_id = self.effective_config().default_stt_model;
        let model = select_stt_model(&stt_models, preferred_id.as_deref())?;
        let bytes = f32_slice_to_le_bytes(samples);
        if bytes.len() > MAX_FRAME_BYTES {
            return None;
        }
        let mut guard = self.stt_worker.try_lock().ok()?;
        if guard.as_ref().is_some_and(|w| w.model_id != model.id) {
            Self::poison_stt_worker(&mut guard).await;
        }
        if guard.is_none() {
            let worker = self.spawn_stt_worker(model, &root).await.ok()?;
            *guard = Some(worker);
        }
        struct SttPartialGuard<'a> {
            worker: &'a mut Option<SttWorkerHandle>,
            armed: bool,
        }
        impl Drop for SttPartialGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    drop(self.worker.take());
                }
            }
        }
        let mut in_flight = SttPartialGuard {
            worker: &mut guard,
            armed: false,
        };
        let req = WorkerRequest::Transcribe {
            sample_rate: 16_000,
            pcm_f32_le_bytes: bytes.len(),
            language,
        };
        let worker = in_flight.worker.as_mut()?;
        in_flight.armed = true;
        if write_json_frame(&mut worker.stdin, &req).await.is_err()
            || write_raw_frame(&mut worker.stdin, &bytes).await.is_err()
        {
            return None;
        }
        let resp: WorkerResponse =
            tokio::time::timeout(Duration::from_secs(5), read_json_frame(&mut worker.stdout))
                .await
                .ok()?
                .ok()??;
        in_flight.armed = false;
        match resp {
            WorkerResponse::Transcript { text, .. } if !text.trim().is_empty() => Some(text),
            WorkerResponse::Error { .. } => None,
            _ => {
                in_flight.armed = true;
                None
            }
        }
    }

    /// Transcribe mono f32 PCM samples using the configured local STT backend.
    /// In `test_synth` mode returns a deterministic transcript so the full
    /// voice-mode loop can be tested without external model weights.
    pub async fn transcribe_pcm(
        &self,
        sample_rate: u32,
        samples: &[f32],
        language: Option<String>,
    ) -> Result<(String, Option<String>, u64)> {
        if samples.is_empty() {
            return Err(PexError::Config("audio input must not be empty".into()));
        }
        let sr = sample_rate.max(1) as u64;
        let duration_ms = (samples.len() as u64).saturating_mul(1000) / sr;
        self.set_voice_state(VoiceSessionState::Transcribing, None)
            .await;
        if self.test_synth {
            let text = format!(
                "test transcript ({duration_ms}ms, {} samples)",
                samples.len()
            );
            let lang = language.or_else(|| Some("en".into()));
            *self.last_transcript.lock().await = Some(text.clone());
            let _ = self.events_tx.send(VoiceEvent::Transcript {
                text: text.clone(),
                duration_ms,
            });
            self.set_voice_state(VoiceSessionState::Idle, None).await;
            return Ok((text, lang, duration_ms));
        }
        let root = PexConfig::models_dir();
        let stt_models =
            pex_core::catalog::installed_models_of_kind(&root, pex_core::catalog::ModelKind::Stt);
        if stt_models.is_empty() {
            self.set_voice_state(VoiceSessionState::Idle, None).await;
            return Err(PexError::ModelNotInstalled(
                "no local STT model is installed — run `pex models pull moonshine-tiny-onnx` (fast EN, ~32 MB), `moonshine-base-onnx` (balanced EN, ~251 MB), `parakeet-tdt-0.6b-v3-int8` (EU+punct), or `dolphin-base` (40+ langs incl. hi/ar)".into(),
            ));
        }
        let preferred_id = self.effective_config().default_stt_model;
        let model = preferred_id
            .as_deref()
            .and_then(|id| stt_models.iter().find(|m| m.id == id))
            .or_else(|| {
                stt_models
                    .iter()
                    .find(|m| is_supported_stt_engine(m.engine))
            })
            .unwrap_or(&stt_models[0]);
        if !is_supported_stt_engine(model.engine) {
            self.set_voice_state(VoiceSessionState::Idle, None).await;
            return Err(PexError::Worker(format!(
                "local STT model '{}' ({}) is installed, but not yet supported by native worker execution",
                model.id, model.engine
            )));
        }

        let pcm_16k: std::borrow::Cow<'_, [f32]> = if sample_rate == 16_000 {
            std::borrow::Cow::Borrowed(samples)
        } else {
            let owned = samples.to_vec();
            let resampled = tokio::task::spawn_blocking(move || {
                pex_audio::resample_mono(&owned, sample_rate, 16_000)
            })
            .await
            .map_err(|e| PexError::Worker(format!("resample task failed: {e}")))?;
            std::borrow::Cow::Owned(resampled)
        };
        let bytes = f32_slice_to_le_bytes(&pcm_16k);
        if bytes.len() > MAX_FRAME_BYTES {
            self.set_voice_state(VoiceSessionState::Idle, None).await;
            return Err(PexError::Config(format!(
                "audio payload too large for local STT ({} bytes > {MAX_FRAME_BYTES} max)",
                bytes.len()
            )));
        }

        let mut guard = self.stt_worker.lock().await;
        if guard.as_ref().is_some_and(|w| w.model_id != model.id) {
            Self::poison_stt_worker(&mut guard).await;
        }
        if guard.is_none() {
            match self.spawn_stt_worker(model, &root).await {
                Ok(worker) => *guard = Some(worker),
                Err(err) => {
                    self.set_voice_state(VoiceSessionState::Idle, None).await;
                    return Err(err);
                }
            }
        }
        // Drop guard: if this future is cancelled mid-flight after writing
        // Transcribe, kill the STT worker synchronously so an unread transcript
        // can never leak into the next request.
        struct SttInFlightGuard<'a> {
            worker: &'a mut Option<SttWorkerHandle>,
            armed: bool,
        }
        impl Drop for SttInFlightGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    drop(self.worker.take());
                }
            }
        }
        let mut in_flight = SttInFlightGuard {
            worker: &mut guard,
            armed: false,
        };
        let req = WorkerRequest::Transcribe {
            sample_rate: 16_000,
            pcm_f32_le_bytes: bytes.len(),
            language: language.clone(),
        };
        let mut framed_error = false;
        let result: Result<(String, Option<String>, u64)> = async {
            let worker = in_flight
                .worker
                .as_mut()
                .ok_or_else(|| PexError::Worker("STT worker is not running".into()))?;
            in_flight.armed = true;
            write_json_frame(&mut worker.stdin, &req)
                .await
                .map_err(WorkerProcessBackend::map_worker_io)?;
            write_raw_frame(&mut worker.stdin, &bytes)
                .await
                .map_err(WorkerProcessBackend::map_worker_io)?;
            let resp: WorkerResponse = tokio::time::timeout(
                WORKER_TRANSCRIBE_TIMEOUT,
                read_json_frame(&mut worker.stdout),
            )
            .await
            .map_err(|_| PexError::Worker("STT worker timed out while transcribing".into()))?
            .map_err(WorkerProcessBackend::map_worker_io)?
            .ok_or_else(|| PexError::Worker("STT worker exited during transcription".into()))?;
            in_flight.armed = false;
            match resp {
                WorkerResponse::Transcript {
                    text,
                    language,
                    duration_ms,
                } => Ok((text, language, duration_ms)),
                WorkerResponse::Error { message } => {
                    framed_error = true;
                    Err(PexError::Worker(message))
                }
                other => {
                    in_flight.armed = true;
                    Err(PexError::Worker(format!(
                        "unexpected STT worker response: {other:?}"
                    )))
                }
            }
        }
        .await;
        if result.is_err() && !framed_error {
            in_flight.armed = false;
        }
        drop(in_flight);
        if result.is_err() && !framed_error {
            Self::poison_stt_worker(&mut guard).await;
        }
        drop(guard);
        self.set_voice_state(VoiceSessionState::Idle, None).await;
        if let Ok((ref text, _, ms)) = result {
            *self.last_transcript.lock().await = Some(text.clone());
            let _ = self.events_tx.send(VoiceEvent::Transcript {
                text: text.clone(),
                duration_ms: ms,
            });
        }
        result
    }

    fn maybe_play_earcon(&self, cue: Earcon) {
        if !self.test_synth && self.effective_config().earcons_enabled {
            play_earcon(cue);
        }
    }

    async fn set_partial_transcript(&self, text: Option<String>) {
        *self.partial_transcript.lock().await = text.clone();
        if let Some(t) = text
            && !t.trim().is_empty()
        {
            let _ = self
                .events_tx
                .send(VoiceEvent::PartialTranscript { text: t });
        }
    }

    async fn cancel_ptt(&self) {
        if let Some(session) = self.ptt_session.lock().await.take() {
            session.stop.store(true, Ordering::Release);
            session.notify.notify_waiters();
            session.handle.abort();
            let _ = tokio::time::timeout(Duration::from_secs(1), session.handle).await;
        }
    }

    /// Capture one live microphone utterance (VAD-segmented, echo-suppressed,
    /// dead-input guarded, duck-then-interrupt barge-in) and transcribe it.
    pub async fn listen_once(
        self: &Arc<Self>,
        timeout: Duration,
        language: Option<String>,
    ) -> Result<(String, Option<String>, u64)> {
        self.listen_once_with_stop(timeout, language, None, None)
            .await
    }

    async fn listen_once_with_stop(
        self: &Arc<Self>,
        timeout: Duration,
        language: Option<String>,
        stop: Option<Arc<AtomicBool>>,
        stop_notify: Option<Arc<Notify>>,
    ) -> Result<(String, Option<String>, u64)> {
        if self.mic_muted.load(Ordering::Acquire) {
            return Err(PexError::Config(
                "microphone is muted — unmute before listening".into(),
            ));
        }
        let cfg = self.effective_config();
        if self.test_synth {
            self.set_voice_state(VoiceSessionState::Listening, Some(0.15))
                .await;
            if let (Some(stop_flag), Some(notify)) = (stop.as_ref(), stop_notify.as_ref()) {
                let deadline = tokio::time::Instant::now() + timeout;
                while !stop_flag.load(Ordering::Acquire) {
                    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    let notified = notify.notified();
                    tokio::pin!(notified);
                    let _ = notified.as_mut().enable();
                    if stop_flag.load(Ordering::Acquire) {
                        break;
                    }
                    let _ = tokio::time::timeout(remaining, notified).await;
                }
            }
            let synth = vec![0.0f32; 16_000 / 2];
            let res = self.transcribe_pcm(16_000, &synth, language).await;
            self.set_voice_state(VoiceSessionState::Idle, Some(0.0))
                .await;
            return res;
        }

        let input = pex_audio::AudioInput::open_default().map_err(|e| {
            PexError::Audio(format!(
                "no microphone available ({e}); check your input device or run `pex doctor`"
            ))
        })?;
        let vad_cfg = pex_audio::VadConfig {
            hangover_ms: cfg.silence_timeout_ms.clamp(160, 5_000) as u32,
            ..pex_audio::VadConfig::default()
        };
        let frame_ms = vad_cfg.frame_ms;
        let frame_samples = vad_cfg.frame_samples();
        let mut vad = pex_audio::EnergyVad::new(vad_cfg);
        use pex_audio::VoiceActivityDetector as _;
        let mut dead_input = pex_audio::DeadInputDetector::new(cfg.dead_input_timeout_ms);
        let mut barge_in = pex_audio::BargeInTracker::new(cfg.barge_in_confirm_ms);
        let mut echo_guard = pex_audio::AdaptiveEchoGuard::new(
            vad_cfg.energy_threshold,
            vad_cfg.echo_ratio_threshold,
        );
        let root = PexConfig::models_dir();
        let vad_model =
            pex_core::catalog::installed_models_of_kind(&root, pex_core::catalog::ModelKind::Vad)
                .into_iter()
                .next();
        let mut silero_worker = match vad_model {
            Some(spec) => self.spawn_stt_worker(&spec, &root).await.ok(),
            None => None,
        };
        let mut silero_needs_reset = true;
        let ref_buf = self.reference_buffer();
        let mut pending = Vec::<f32>::new();
        const PARTIAL_WINDOW_SAMPLES: usize = 16_000 * 10;
        const PARTIAL_MIN_SAMPLES: usize = 16_000 / 2;
        const PARTIAL_THROTTLE: Duration = Duration::from_millis(850);
        let mut rolling_speech = Vec::<f32>::new();
        let mut last_partial_spawn = tokio::time::Instant::now() - PARTIAL_THROTTLE;
        let partial_in_flight = Arc::new(AtomicBool::new(false));
        let mut partial_task: Option<JoinHandle<()>> = None;
        let deadline = tokio::time::Instant::now() + timeout;
        let mut last_rms_emit = tokio::time::Instant::now() - Duration::from_secs(1);
        let mut we_ducked = false;

        self.set_voice_state(VoiceSessionState::Listening, Some(0.0))
            .await;

        let captured: Result<Vec<f32>> = loop {
            if self.mic_muted.load(Ordering::Acquire) {
                break Err(PexError::Config("listening cancelled: mic muted".into()));
            }
            if stop.as_ref().is_some_and(|s| s.load(Ordering::Acquire)) {
                if let Some(tail) = vad.flush() {
                    break Ok(tail);
                }
                break Err(PexError::Audio("no speech detected".into()));
            }
            if tokio::time::Instant::now() >= deadline {
                if let Some(tail) = vad.flush() {
                    break Ok(tail);
                }
                break Err(PexError::Audio("no speech detected before timeout".into()));
            }
            let _ = input.recover_if_needed();
            pending.extend(input.drain_16k_mono());

            let mut finished = None;
            while pending.len() >= frame_samples {
                let frame: Vec<f32> = pending.drain(..frame_samples).collect();
                if dead_input.process_frame(&frame, frame_ms) {
                    finished = Some(Err(PexError::Audio(
                        "no mic signal detected (exact digital silence) — check your mute switch or input device".into(),
                    )));
                    break;
                }
                let rms = pex_audio::frame_rms(&frame);
                if last_rms_emit.elapsed() >= Duration::from_millis(66) {
                    last_rms_emit = tokio::time::Instant::now();
                    self.set_voice_state(VoiceSessionState::Listening, Some(rms))
                        .await;
                }
                let playback_rms = ref_buf.recent_rms(frame_samples);
                echo_guard.observe_ambient(rms, playback_rms);
                let eff_threshold = echo_guard.effective_threshold(playback_rms);
                vad.set_energy_threshold(eff_threshold);
                let ev = if let Some(worker) = silero_worker.as_mut()
                    && frame.len() == 512
                {
                    let reset = std::mem::take(&mut silero_needs_reset);
                    match Self::score_silero_frame(worker, &frame, reset).await {
                        Some(prob) => {
                            let active = prob >= 0.5 && rms >= eff_threshold;
                            vad.process_frame_with_activity(&frame, active)
                        }
                        None => {
                            if let Some(mut dead) = silero_worker.take() {
                                signal_process_group(dead.child.id(), libc::SIGKILL);
                                let _ = dead.child.start_kill();
                                let _ = tokio::time::timeout(
                                    Duration::from_millis(500),
                                    dead.child.wait(),
                                )
                                .await;
                            }
                            vad.process_frame(&frame, playback_rms)
                        }
                    }
                } else {
                    vad.process_frame(&frame, playback_rms)
                };
                let is_speech = matches!(
                    ev,
                    pex_audio::VadEvent::SpeechStart | pex_audio::VadEvent::SpeechActive
                );
                if cfg.barge_in_enabled && self.speech_running().await {
                    match barge_in.on_frame(is_speech, frame_ms) {
                        pex_audio::BargeInAction::Duck => {
                            self.ducked.store(true, Ordering::SeqCst);
                            self.audio.set_gain(cfg.duck_gain);
                            we_ducked = true;
                        }
                        pex_audio::BargeInAction::Unduck => {
                            if we_ducked {
                                self.ducked.store(false, Ordering::SeqCst);
                                self.audio.set_gain(1.0);
                                we_ducked = false;
                                if let Some(hint) = echo_guard.record_false_barge_in() {
                                    let _ = self.events_tx.send(VoiceEvent::Error {
                                        message: hint.to_string(),
                                    });
                                }
                            }
                        }
                        pex_audio::BargeInAction::Interrupt => {
                            self.cancel_speech().await;
                            self.ducked.store(false, Ordering::SeqCst);
                            self.audio.set_gain(1.0);
                            we_ducked = false;
                            self.reset_phase().await;
                        }
                        pex_audio::BargeInAction::None => {}
                    }
                }
                if let pex_audio::VadEvent::SpeechEnd(utterance) = ev {
                    finished = Some(Ok(utterance));
                    break;
                }
                if cfg.streaming_partials {
                    if is_speech {
                        rolling_speech.extend_from_slice(&frame);
                        if rolling_speech.len() > PARTIAL_WINDOW_SAMPLES {
                            let excess = rolling_speech.len() - PARTIAL_WINDOW_SAMPLES;
                            rolling_speech.drain(..excess);
                        }
                        if rolling_speech.len() >= PARTIAL_MIN_SAMPLES
                            && last_partial_spawn.elapsed() >= PARTIAL_THROTTLE
                            && !partial_in_flight.swap(true, Ordering::AcqRel)
                        {
                            last_partial_spawn = tokio::time::Instant::now();
                            let snap = rolling_speech.clone();
                            let lang = language.clone();
                            let daemon_p = Arc::clone(self);
                            let flag = Arc::clone(&partial_in_flight);
                            partial_task = Some(tokio::spawn(async move {
                                struct FlagReset(Arc<AtomicBool>);
                                impl Drop for FlagReset {
                                    fn drop(&mut self) {
                                        self.0.store(false, Ordering::Release);
                                    }
                                }
                                let _reset = FlagReset(flag);
                                let res = daemon_p.transcribe_partial_pcm(&snap, lang).await;
                                if let Some(text) = res
                                    && *daemon_p.voice_state.lock().await
                                        == VoiceSessionState::Listening
                                {
                                    daemon_p.set_partial_transcript(Some(text)).await;
                                }
                            }));
                        }
                    } else if ev == pex_audio::VadEvent::Silence {
                        rolling_speech.clear();
                    }
                }
            }
            if let Some(res) = finished {
                break res;
            }
            if let Some(notify) = stop_notify.as_ref() {
                let notified = notify.notified();
                tokio::pin!(notified);
                let _ = notified.as_mut().enable();
                if stop.as_ref().is_some_and(|s| s.load(Ordering::Acquire)) {
                    continue;
                }
                let _ = tokio::time::timeout(Duration::from_millis(16), notified).await;
            } else {
                tokio::time::sleep(Duration::from_millis(16)).await;
            }
        };

        input.stop();
        if let Some(task) = partial_task.take() {
            task.abort();
            let _ = tokio::time::timeout(Duration::from_millis(50), task).await;
            partial_in_flight.store(false, Ordering::Release);
        }
        self.set_partial_transcript(None).await;
        if let Some(mut worker) = silero_worker.take() {
            let _ = write_json_frame(&mut worker.stdin, &WorkerRequest::Shutdown).await;
            let _ = tokio::time::timeout(Duration::from_millis(200), worker.child.wait()).await;
            signal_process_group(worker.child.id(), libc::SIGKILL);
            let _ = worker.child.start_kill();
            let _ = tokio::time::timeout(Duration::from_millis(500), worker.child.wait()).await;
        }
        if we_ducked {
            self.ducked.store(false, Ordering::SeqCst);
            self.audio.set_gain(1.0);
        }

        let utterance = match captured {
            Ok(samples) => samples,
            Err(err) => {
                self.set_voice_state(VoiceSessionState::Idle, Some(0.0))
                    .await;
                return Err(err);
            }
        };

        match self.transcribe_pcm(16_000, &utterance, language).await {
            Ok(ok) => Ok(ok),
            Err(err) => {
                if cfg.keep_failed_recordings
                    && let Ok(saved) = save_failed_recording(16_000, &utterance)
                {
                    return Err(PexError::Worker(format!(
                        "{err} (saved recording to {}; retry with `pex transcribe {}`)",
                        saved.display(),
                        saved.display()
                    )));
                }
                Err(err)
            }
        }
    }

    /// Reference playback buffer for echo-suppressed VAD comparison.
    pub fn reference_buffer(&self) -> Arc<pex_audio::RefRingBuffer> {
        self.audio.reference_buffer()
    }

    /// Cancellable download/export jobs registered by daemon callers.
    pub fn jobs(&self) -> &JobRegistry {
        &self.jobs
    }

    fn request_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    /// Resolves once `ShutdownDaemon` has been honored (subscribe point for
    /// other servers sharing this daemon, e.g. HTTP graceful shutdown).
    pub(crate) async fn wait_for_shutdown(&self) {
        let mut rx = self.shutdown_tx.subscribe();
        loop {
            if *rx.borrow() {
                return;
            }
            if rx.changed().await.is_err() {
                return;
            }
        }
    }

    async fn cancel_speech(&self) {
        self.paused.store(false, Ordering::SeqCst);
        self.pause_generation.fetch_add(1, Ordering::SeqCst);
        if let Some(active) = self.speech.lock().await.take() {
            active.handle.abort();
            let _ = tokio::time::timeout(Duration::from_secs(2), active.handle).await;
        }
        self.audio.stop().await;
    }

    async fn pause_speech(self: &Arc<Self>) {
        let _speak_guard = self.speak_lock.lock().await;
        let snapshot = self.audio.snapshot().await;
        let speech_running = self.speech_running().await;
        let has_speech = speech_running || snapshot.playback_state != PlaybackState::Idle;
        self.audio.pause().await;
        if !has_speech {
            return;
        }
        if !self.paused.swap(true, Ordering::SeqCst) {
            {
                let mut tracker = self.phase.lock().await;
                if !matches!(tracker.explicit, Some(DaemonPhase::Error(_))) {
                    tracker.explicit = Some(DaemonPhase::Paused);
                }
            }
            self.arm_pause_unload();
        }
    }

    fn arm_pause_unload(self: &Arc<Self>) {
        let generation = self
            .pause_generation
            .fetch_add(1, Ordering::SeqCst)
            .wrapping_add(1);
        let timeout = self.pause_unload_timeout;
        let daemon = Arc::clone(self);
        tokio::spawn(async move {
            tokio::time::sleep(timeout).await;
            let _synthesis_guard = daemon.synthesis_gate.lock().await;
            if daemon.pause_generation.load(Ordering::SeqCst) != generation {
                return;
            }
            if !daemon.paused.load(Ordering::SeqCst) {
                return;
            }
            if let Err(error) = daemon.lifecycle.force_unload().await {
                tracing::warn!("failed to unload model after pause timeout: {error}");
            }
        });
    }

    async fn resume_speech(self: &Arc<Self>) -> Result<()> {
        let _speak_guard = self.speak_lock.lock().await;
        let was_paused = self.paused.swap(false, Ordering::SeqCst);
        self.pause_generation.fetch_add(1, Ordering::SeqCst);
        if was_paused {
            let mut tracker = self.phase.lock().await;
            if tracker.explicit == Some(DaemonPhase::Paused) {
                tracker.explicit = None;
            }
        }
        self.audio.resume().await?;
        if was_paused {
            self.reload_model_if_needed().await;
        }
        Ok(())
    }

    /// After a long pause unloaded the model, reload it in the background so
    /// resume continues both buffered playback and remaining synthesis.
    async fn reload_model_if_needed(self: &Arc<Self>) {
        let Some(model_id) = self
            .speech
            .lock()
            .await
            .as_ref()
            .map(|speech| speech.model_id.clone())
        else {
            return;
        };
        if self.lifecycle.snapshot().await.loaded_model.is_some() {
            return;
        }
        let daemon = Arc::clone(self);
        tokio::spawn(async move {
            match daemon.lifecycle.acquire_lease(&model_id).await {
                Ok(lease) => drop(lease),
                Err(error) => {
                    tracing::warn!("failed to reload speech model after resume: {error}");
                    daemon
                        .note_error(format!(
                            "failed to reload speech model after resume: {error}"
                        ))
                        .await;
                }
            }
        });
    }

    async fn reset_phase(&self) {
        self.phase.lock().await.reset();
    }

    async fn note_error(&self, message: String) {
        self.phase.lock().await.explicit = Some(DaemonPhase::Error(message));
    }

    async fn speech_running(&self) -> bool {
        self.speech
            .lock()
            .await
            .as_ref()
            .is_some_and(|active| !active.handle.is_finished())
    }

    /// Best-effort phase for status reports. Purely observational: it never
    /// touches the idle-unload lease.
    async fn effective_phase(
        &self,
        model_state: &ModelState,
        playback: PlaybackState,
        speech_running: bool,
    ) -> DaemonPhase {
        let explicit = {
            let tracker = self.phase.lock().await;
            tracker.explicit.clone()
        };
        if let Some(phase) = explicit {
            return phase;
        }
        if matches!(model_state, ModelState::Loading) {
            return DaemonPhase::LoadingModel;
        }
        match playback {
            PlaybackState::Playing => DaemonPhase::Playing,
            PlaybackState::Paused => DaemonPhase::Paused,
            PlaybackState::Idle => {
                if speech_running {
                    DaemonPhase::Synthesizing
                } else {
                    DaemonPhase::Idle
                }
            }
        }
    }

    fn page_size_bytes() -> u64 {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: sysconf with a valid constant name has no preconditions.
            let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if size > 0 { size as u64 } else { 0 }
        }
        #[cfg(not(target_os = "linux"))]
        {
            4096
        }
    }

    /// Resident memory of a live process in MB, read from `/proc/<pid>/statm`.
    fn process_rss_mb(pid: u32) -> Option<u64> {
        let statm = std::fs::read_to_string(format!("/proc/{pid}/statm")).ok()?;
        let resident_pages = statm
            .split_whitespace()
            .nth(1)
            .and_then(|value| value.parse::<u64>().ok())?;
        let page_size = Self::page_size_bytes();
        if page_size == 0 {
            return None;
        }
        Some(resident_pages.saturating_mul(page_size) / (1024 * 1024))
    }

    fn status_rss_mb() -> u64 {
        Self::process_rss_mb(std::process::id()).unwrap_or(0)
    }

    fn effective_config(&self) -> PexConfig {
        if self.worker.test_synth || std::env::var("PEX_WORKER_TEST_SYNTH").as_deref() == Ok("1") {
            self.config.clone()
        } else {
            PexConfig::load_or_default().unwrap_or_else(|error| {
                tracing::warn!("loading config.toml failed ({error}); keeping startup config");
                self.config.clone()
            })
        }
    }

    /// Reload the effective config and push the runtime-tunable values into
    /// the lifecycle manager, audio player, and worker backend so edits to
    /// `config.toml` take effect without a daemon restart. In test-synth
    /// mode this keeps the startup config (see `effective_config`) and only
    /// re-applies those same values.
    async fn refresh_runtime_config(&self) -> PexConfig {
        let config = self.effective_config();
        self.lifecycle
            .set_idle_timeout(Duration::from_secs(config.idle_unload_secs));
        self.audio
            .set_drop_after(Duration::from_secs(config.audio_drop_secs));
        self.worker.set_config(config.clone()).await;
        config
    }

    async fn choose_model(&self, config: &PexConfig, explicit: Option<String>) -> String {
        if let Some(id) = explicit {
            return id;
        }
        let preferred = config.default_model.clone();
        let test_synth =
            self.worker.test_synth || std::env::var("PEX_WORKER_TEST_SYNTH").as_deref() == Ok("1");
        if test_synth {
            return preferred;
        }
        let models_root = PexConfig::models_dir();
        let installed = find_model(&preferred).is_some_and(|spec| spec.is_installed(&models_root));
        if installed {
            return preferred;
        }
        installed_models(&models_root)
            .first()
            .map(|model| model.id.clone())
            .unwrap_or(preferred)
    }

    async fn speak(
        self: &Arc<Self>,
        text: String,
        model_id: Option<String>,
        voice: Option<String>,
        speed: Option<f32>,
        app_id: Option<String>,
        start_chunk: Option<usize>,
    ) -> Result<SpeakDisposition> {
        let _speak_guard = self.speak_lock.lock().await;
        let config = self.refresh_runtime_config().await;
        self.cancel_speech().await;
        {
            let mut tracker = self.phase.lock().await;
            tracker.reset();
            tracker.explicit = Some(DaemonPhase::Capturing);
        }
        let active_speed = *self.active_speed.lock().await;
        let config_for_prep = config.clone();
        let app_id_for_prep = app_id.clone();
        let agent_profile = resolve_agent_profile(&config, app_id.as_deref());
        let model_id = model_id.or_else(|| agent_profile.and_then(|p| p.model.clone()));
        let voice = voice.or_else(|| agent_profile.and_then(|p| p.voice.clone()));
        let speed = speed.or_else(|| agent_profile.and_then(|p| p.speed));
        let (prepared, base_model_opt) = tokio::task::spawn_blocking(move || {
            let rules = RulesConfig::load_or_default().unwrap_or_else(|error| {
                tracing::warn!(
                    "loading rules.toml failed ({error}); speaking without pronunciation rules"
                );
                RulesConfig::default()
            });
            let prepared = prepare_speech(
                &text,
                app_id_for_prep.as_deref(),
                &config_for_prep.hygiene,
                &rules,
            );
            let m = model_id.or_else(|| prepared.model_id.clone());
            (prepared, m)
        })
        .await
        .map_err(|e| PexError::Worker(format!("text preparation task failed: {e}")))?;

        let base_model = self.choose_model(&config, base_model_opt).await;
        let base_voice = voice
            .or(prepared.voice)
            .unwrap_or_else(|| config.default_voice.clone());
        let base_speed = speed.or(prepared.speed).unwrap_or(active_speed);
        let hook_text = prepared.cleaned_text;
        let active_agent_id = app_id.clone();
        let hook_ctx = SpeakHookContext {
            app_id,
            source: "daemon".into(),
            voice: base_voice.clone(),
            model_id: base_model.clone(),
            speed: base_speed,
        };
        let hook =
            tokio::task::spawn_blocking(move || maybe_run_before_speak(&hook_text, &hook_ctx))
                .await
                .map_err(|e| PexError::Worker(format!("before-speak hook task failed: {e}")))?;
        if hook.skip {
            self.reset_phase().await;
            return Ok(SpeakDisposition::Skipped);
        }
        let cleaned = hook.text;
        let model_id = hook.model_id.unwrap_or(base_model);
        let voice = resolve_supported_voice(&model_id, hook.voice.unwrap_or(base_voice));
        let requested_speed = clamp_speed(hook.speed.unwrap_or(base_speed), active_speed);
        // Sync active_speed & audio bridge_speed with the utterance's initial speed.
        *self.active_speed.lock().await = requested_speed;
        self.audio.set_bridge_speed(requested_speed).await;
        let synthetic =
            self.worker.test_synth || std::env::var("PEX_WORKER_TEST_SYNTH").as_deref() == Ok("1");
        if !synthetic {
            let spec =
                find_model(&model_id).ok_or_else(|| PexError::UnknownModel(model_id.clone()))?;
            if spec.runtime == RuntimeKind::NativeOnnx
                && !spec.is_installed(&PexConfig::models_dir())
            {
                return Err(PexError::ModelNotInstalled(format!(
                    "{model_id} (run `pex setup` or `pex models pull {model_id}`)"
                )));
            }
        }
        let mut plan = plan_chunks_and_bursts(
            &cleaned,
            config.burst_short_max_chars,
            config.burst_long_window_chars,
        );
        let total_chunks: usize = plan.windows.iter().map(Vec::len).sum();
        if plan.windows.is_empty() {
            self.reset_phase().await;
            return Ok(SpeakDisposition::Empty);
        }
        // `start_chunk` is 1-based over the full plan. Reject out-of-range
        // values instead of silently clamping to the end.
        let chunk_base = match start_chunk {
            Some(0) => {
                self.reset_phase().await;
                return Err(PexError::Config("chunk numbers start at 1".to_string()));
            }
            Some(start) if start > total_chunks => {
                self.reset_phase().await;
                return Err(PexError::Config(format!(
                    "chunk {start} is out of range (1..={total_chunks})"
                )));
            }
            Some(start) => start - 1,
            None => 0,
        };
        if chunk_base > 0 {
            let mut to_skip = chunk_base;
            let mut trimmed = Vec::with_capacity(plan.windows.len());
            for window in plan.windows {
                if to_skip >= window.len() {
                    to_skip -= window.len();
                    continue;
                }
                let mut window = window;
                if to_skip > 0 {
                    window.drain(..to_skip);
                    to_skip = 0;
                }
                if !window.is_empty() {
                    trimmed.push(window);
                }
            }
            plan.windows = trimmed;
        }
        {
            let mut tracker = self.phase.lock().await;
            tracker.preview_text = preview_of(&cleaned);
            tracker.synth_total = total_chunks;
            tracker.chunk_base = chunk_base;
            tracker.explicit = None;
        }
        *self.active_agent.lock().await = active_agent_id.clone();
        let lifecycle = Arc::clone(&self.lifecycle);
        let worker = Arc::clone(&self.worker);
        let audio = self.audio.clone();
        let daemon = Arc::clone(self);
        let synthesis_gate = Arc::clone(&self.synthesis_gate);
        let speech_model = model_id.clone();
        let is_agent_reply = active_agent_id.is_some();
        let task = tokio::spawn(async move {
            let mut first_chunk = true;
            let mut chunk_index = 0usize;
            for window in plan.windows {
                let mut lease = None;
                for chunk in window {
                    chunk_index += 1;
                    daemon.phase.lock().await.synth_chunk = chunk_base + chunk_index;
                    // Pause-aware backpressure: while paused, release the model
                    // lease (so the pause timer can unload it) and wait before
                    // synthesizing the next chunk.
                    let synthesis_guard = loop {
                        if daemon.paused.load(Ordering::SeqCst) {
                            drop(lease.take());
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            continue;
                        }
                        if !first_chunk {
                            let snapshot = audio.snapshot().await;
                            let queued_ahead =
                                snapshot.total_chunks.saturating_sub(snapshot.current_chunk);
                            if queued_ahead >= MAX_QUEUED_AHEAD {
                                tokio::time::sleep(Duration::from_millis(50)).await;
                                continue;
                            }
                        }
                        let guard = synthesis_gate.lock().await;
                        if daemon.paused.load(Ordering::SeqCst) {
                            drop(guard);
                            continue;
                        }
                        break guard;
                    };
                    if lease.is_none() {
                        lease = Some(match lifecycle.acquire_lease(&model_id).await {
                            Ok(lease) => lease,
                            Err(error) => {
                                tracing::error!("speech model acquisition failed: {error}");
                                daemon
                                    .note_error(format!("speech model acquisition failed: {error}"))
                                    .await;
                                return;
                            }
                        });
                    }
                    if daemon.paused.load(Ordering::SeqCst) {
                        drop(synthesis_guard);
                        drop(lease.take());
                        continue;
                    }
                    // Read live speed for each chunk so SetSpeed mid-speech stays in sync.
                    let current_speed = *daemon.active_speed.lock().await;
                    let synthesis = worker.synthesize(&chunk.text, &voice, current_speed).await;
                    drop(synthesis_guard);
                    let (sample_rate, samples) = match synthesis {
                        Ok(audio) => audio,
                        Err(error) => {
                            tracing::error!("speech synthesis failed: {error}");
                            daemon
                                .note_error(format!("speech synthesis failed: {error}"))
                                .await;
                            return;
                        }
                    };
                    let segment = AudioSegment {
                        paragraph_index: chunk.paragraph_index,
                        sample_rate,
                        samples,
                    };
                    // Stream immediately — no artificial 6.0-second startup buffer!
                    let replace = first_chunk;
                    first_chunk = false;
                    if let Err(error) = audio.enqueue_segments(vec![segment], replace).await {
                        tracing::error!("audio enqueue failed: {error}");
                        daemon
                            .note_error(format!("audio enqueue failed: {error}"))
                            .await;
                        return;
                    }
                }
                drop(lease);
            }
            if is_agent_reply && !daemon.test_synth {
                loop {
                    if *daemon.shutdown_tx.borrow() {
                        return;
                    }
                    if matches!(
                        daemon.phase.lock().await.explicit,
                        Some(DaemonPhase::Error(_))
                    ) {
                        return;
                    }
                    match audio.snapshot().await.playback_state {
                        PlaybackState::Idle => {
                            daemon.maybe_play_earcon(Earcon::AgentDone);
                            break;
                        }
                        PlaybackState::Paused => return,
                        PlaybackState::Playing => {
                            tokio::time::sleep(Duration::from_millis(50)).await;
                        }
                    }
                }
            }
        });
        *self.speech.lock().await = Some(ActiveSpeech {
            handle: task,
            model_id: speech_model,
        });
        Ok(SpeakDisposition::Queued)
    }

    async fn inject_dictation_transcript(
        self: &Arc<Self>,
        transcript: Result<(String, Option<String>, u64)>,
        req_app_id: Option<String>,
        req_inject_mode: Option<DictationInjectMode>,
        req_submit: Option<bool>,
        req_trailing_space: Option<bool>,
    ) -> DaemonResponse {
        self.set_partial_transcript(None).await;
        let (text, _lang, duration_ms) = match transcript {
            Ok(ok) => ok,
            Err(err) => {
                *self.inject_status.lock().await = Some(format!("Capture failed: {err}"));
                self.maybe_play_earcon(Earcon::Error);
                self.set_voice_state(VoiceSessionState::Idle, Some(0.0))
                    .await;
                return DaemonResponse::Error {
                    message: err.to_string(),
                };
            }
        };
        if text.trim().is_empty() {
            self.maybe_play_earcon(Earcon::ListenStop);
            *self.inject_status.lock().await = Some("No speech captured".into());
            self.set_voice_state(VoiceSessionState::Idle, Some(0.0))
                .await;
            return DaemonResponse::DictationResult {
                text: String::new(),
                target_app: None,
                method: "none".into(),
                submitted: false,
                fallback_clipboard_only: false,
                duration_ms,
            };
        }
        let config = self.effective_config();
        let processed = process_dictation(
            &text,
            config.dictation_voice_commands,
            config.dictation_strip_fillers,
            &config.dictation_dictionary,
        );
        let detected_app = if req_app_id.is_none() && !self.test_synth {
            detect_active_app().await
        } else {
            None
        };
        let target_app_id = req_app_id
            .clone()
            .or_else(|| detected_app.as_ref().map(|a| a.app_id.clone()));
        if processed.command == DictationCommand::Cancel {
            self.maybe_play_earcon(Earcon::ListenStop);
            *self.inject_status.lock().await = Some("Dictation cancelled".into());
            self.set_voice_state(VoiceSessionState::Idle, Some(0.0))
                .await;
            return DaemonResponse::DictationResult {
                text: String::new(),
                target_app: target_app_id,
                method: "cancelled".into(),
                submitted: false,
                fallback_clipboard_only: false,
                duration_ms,
            };
        }
        let text = processed.text;
        if text.trim().is_empty() {
            self.maybe_play_earcon(Earcon::ListenStop);
            *self.inject_status.lock().await = Some("No speech captured".into());
            self.set_voice_state(VoiceSessionState::Idle, Some(0.0))
                .await;
            return DaemonResponse::DictationResult {
                text: String::new(),
                target_app: None,
                method: "none".into(),
                submitted: false,
                fallback_clipboard_only: false,
                duration_ms,
            };
        }
        let effective_submit = if processed.command == DictationCommand::Submit {
            Some(true)
        } else {
            req_submit
        };
        let rules = if self.test_synth {
            RulesConfig::default()
        } else {
            RulesConfig::load_or_default().unwrap_or_default()
        };
        let overrides = resolve_dictation_overrides(
            &config,
            &rules,
            target_app_id.as_deref(),
            req_inject_mode,
            effective_submit,
            req_trailing_space,
        );
        self.maybe_play_earcon(Earcon::ListenStop);
        self.set_voice_state(VoiceSessionState::Injecting, Some(0.0))
            .await;
        let outcome_res = if self.test_synth {
            let fallback = overrides.preference == InjectPreference::ClipboardOnly;
            let method = if fallback {
                InjectMethod::ClipboardOnly
            } else {
                InjectMethod::Wtype
            };
            Ok(InjectOutcome {
                method,
                target_app: target_app_id.as_ref().map(|id| ActiveAppInfo {
                    app_id: id.clone(),
                    title: id.clone(),
                    is_terminal: false,
                }),
                submitted: overrides.submit && !fallback,
                fallback_clipboard_only: fallback,
                note: None,
            })
        } else {
            let opts = InjectOptions {
                preference: overrides.preference,
                shortcut: overrides.shortcut,
                submit: overrides.submit,
                trailing_space: overrides.trailing_space,
                restore_clipboard: overrides.restore_clipboard,
                offer_settle_ms: config.inject_offer_settle_ms,
                restore_settle_ms: config.inject_restore_settle_ms,
                submit_settle_ms: config.inject_submit_settle_ms,
            };
            inject_text(&text, &opts).await
        };
        match outcome_res {
            Ok(outcome) => {
                let target_app = outcome
                    .target_app
                    .as_ref()
                    .map(|a| a.app_id.clone())
                    .or(target_app_id);
                let status_msg = format_inject_status(
                    target_app.as_deref(),
                    outcome.method,
                    outcome.fallback_clipboard_only,
                );
                *self.last_target_app.lock().await = target_app.clone();
                *self.inject_status.lock().await = Some(status_msg);
                let _ = self.events_tx.send(VoiceEvent::Injected {
                    text: text.clone(),
                    target_app: target_app.clone(),
                    method: outcome.method.as_str().to_string(),
                    fallback_clipboard_only: outcome.fallback_clipboard_only,
                });
                self.maybe_play_earcon(Earcon::Injected);
                self.set_voice_state(VoiceSessionState::Idle, Some(0.0))
                    .await;
                DaemonResponse::DictationResult {
                    text,
                    target_app,
                    method: outcome.method.as_str().to_string(),
                    submitted: outcome.submitted,
                    fallback_clipboard_only: outcome.fallback_clipboard_only,
                    duration_ms,
                }
            }
            Err(err) => {
                *self.inject_status.lock().await = Some(format!("Injection failed: {err}"));
                self.maybe_play_earcon(Earcon::Error);
                self.set_voice_state(VoiceSessionState::Idle, Some(0.0))
                    .await;
                DaemonResponse::Error {
                    message: err.to_string(),
                }
            }
        }
    }

    pub async fn handle_request(self: &Arc<Self>, req: DaemonRequest) -> DaemonResponse {
        match req {
            DaemonRequest::Speak {
                text,
                model_id,
                voice,
                speed,
                app_id,
                coalesce,
                start_chunk,
            } => {
                if coalesce {
                    // Wait briefly for any active turn to finish instead of clobbering it.
                    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
                    while tokio::time::Instant::now() < deadline {
                        if *self.shutdown_tx.borrow() {
                            return DaemonResponse::Error {
                                message: "daemon shutting down".into(),
                            };
                        }
                        let audio = self.audio.snapshot().await;
                        let running = self.speech_running().await;
                        if !running && audio.playback_state == PlaybackState::Idle {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                }
                match self
                    .speak(text, model_id, voice, speed, app_id, start_chunk)
                    .await
                {
                    Ok(disposition) => DaemonResponse::Ok {
                        message: disposition.message().into(),
                    },
                    Err(error) => {
                        let message = error.to_string();
                        self.note_error(message.clone()).await;
                        DaemonResponse::Error { message }
                    }
                }
            }
            DaemonRequest::Duck => {
                // Smooth gain ducking instead of hard-pausing keeps playback
                // responsive while the user speaks or dictates.
                let gain = self.effective_config().duck_gain;
                self.ducked.store(true, Ordering::SeqCst);
                self.audio.set_gain(gain);
                DaemonResponse::Ok {
                    message: "ducked".into(),
                }
            }
            DaemonRequest::Unduck => {
                self.ducked.store(false, Ordering::SeqCst);
                self.audio.set_gain(1.0);
                DaemonResponse::Ok {
                    message: "unducked".into(),
                }
            }
            DaemonRequest::Interrupt => {
                let _speak_guard = self.speak_lock.lock().await;
                self.cancel_ptt().await;
                self.set_voice_state(VoiceSessionState::Interrupting, None)
                    .await;
                self.cancel_speech().await;
                *self.active_agent.lock().await = None;
                self.ducked.store(false, Ordering::SeqCst);
                self.audio.set_gain(1.0);
                self.reset_phase().await;
                self.set_voice_state(VoiceSessionState::Listening, None)
                    .await;
                DaemonResponse::Ok {
                    message: "interrupted".into(),
                }
            }
            DaemonRequest::SetVoiceState { state, mic_rms } => {
                self.set_voice_state(state, mic_rms).await;
                DaemonResponse::Ok {
                    message: state.to_string(),
                }
            }
            DaemonRequest::SetMicMuted { muted } => {
                self.mic_muted.store(muted, Ordering::Release);
                if muted {
                    self.set_voice_state(VoiceSessionState::Idle, Some(0.0))
                        .await;
                }
                DaemonResponse::Ok {
                    message: if muted { "mic muted" } else { "mic unmuted" }.into(),
                }
            }
            DaemonRequest::Listen {
                timeout_ms,
                language,
            } => {
                let timeout =
                    Duration::from_millis(timeout_ms.unwrap_or(20_000).clamp(500, 60_000));
                match self.listen_once(timeout, language).await {
                    Ok((text, language, duration_ms)) => DaemonResponse::Transcript {
                        text,
                        language,
                        duration_ms,
                    },
                    Err(error) => DaemonResponse::Error {
                        message: error.to_string(),
                    },
                }
            }
            DaemonRequest::Dictate {
                timeout_ms,
                language,
                submit,
                inject_mode,
                trailing_space,
                app_id,
            } => {
                {
                    let mut guard = self.ptt_session.lock().await;
                    if let Some(existing) = guard.as_ref() {
                        if !existing.handle.is_finished() {
                            return DaemonResponse::Error {
                                message: "push-to-talk session is already active; stop it before dictating".into(),
                            };
                        }
                        let _ = guard.take();
                    }
                }
                let timeout =
                    Duration::from_millis(timeout_ms.unwrap_or(20_000).clamp(500, 120_000));
                self.maybe_play_earcon(Earcon::ListenStart);
                let transcript = self.listen_once(timeout, language).await;
                self.inject_dictation_transcript(
                    transcript,
                    app_id,
                    inject_mode,
                    submit,
                    trailing_space,
                )
                .await
            }
            DaemonRequest::StartPtt {
                language,
                submit,
                inject_mode,
                trailing_space,
                app_id,
            } => {
                let mut guard = self.ptt_session.lock().await;
                if let Some(existing) = guard.as_ref() {
                    if !existing.handle.is_finished() {
                        return DaemonResponse::Error {
                            message: "push-to-talk session is already active".into(),
                        };
                    }
                    let _ = guard.take();
                }
                if self.mic_muted.load(Ordering::Acquire) {
                    return DaemonResponse::Error {
                        message: "microphone is muted — unmute before starting push-to-talk".into(),
                    };
                }
                let stop = Arc::new(AtomicBool::new(false));
                let notify = Arc::new(Notify::new());
                let daemon = Arc::clone(self);
                let stop_task = Arc::clone(&stop);
                let notify_task = Arc::clone(&notify);
                self.maybe_play_earcon(Earcon::ListenStart);
                self.set_voice_state(VoiceSessionState::Listening, Some(0.0))
                    .await;
                let handle = tokio::spawn(async move {
                    daemon
                        .listen_once_with_stop(
                            PTT_MAX_DURATION,
                            language,
                            Some(stop_task),
                            Some(notify_task),
                        )
                        .await
                });
                *guard = Some(PttSession {
                    stop,
                    notify,
                    submit,
                    inject_mode,
                    trailing_space,
                    app_id,
                    handle,
                });
                DaemonResponse::Ok {
                    message: "ptt started".into(),
                }
            }
            DaemonRequest::StopPtt => {
                let session = self.ptt_session.lock().await.take();
                let Some(session) = session else {
                    return DaemonResponse::Error {
                        message: "no push-to-talk session is active".into(),
                    };
                };
                session.stop.store(true, Ordering::Release);
                session.notify.notify_waiters();
                let transcript =
                    match tokio::time::timeout(Duration::from_secs(60), session.handle).await {
                        Ok(Ok(res)) => res,
                        Ok(Err(join_err)) => Err(PexError::Worker(format!(
                            "push-to-talk task failed: {join_err}"
                        ))),
                        Err(_) => Err(PexError::Audio(
                            "timed out waiting for push-to-talk transcription".into(),
                        )),
                    };
                self.inject_dictation_transcript(
                    transcript,
                    session.app_id,
                    session.inject_mode,
                    session.submit,
                    session.trailing_space,
                )
                .await
            }
            DaemonRequest::Pause => {
                self.pause_speech().await;
                DaemonResponse::Ok {
                    message: "paused".into(),
                }
            }
            DaemonRequest::Resume => match self.resume_speech().await {
                Ok(()) => DaemonResponse::Ok {
                    message: "resumed".into(),
                },
                Err(error) => DaemonResponse::Error {
                    message: error.to_string(),
                },
            },
            DaemonRequest::Stop => {
                let _speak_guard = self.speak_lock.lock().await;
                self.cancel_ptt().await;
                self.cancel_speech().await;
                *self.active_agent.lock().await = None;
                self.ducked.store(false, Ordering::SeqCst);
                self.audio.set_gain(1.0);
                self.reset_phase().await;
                self.set_voice_state(VoiceSessionState::Idle, None).await;
                DaemonResponse::Ok {
                    message: "stopped".into(),
                }
            }
            DaemonRequest::NextSentence => {
                self.audio.next_paragraph().await;
                DaemonResponse::Ok {
                    message: "advanced to next paragraph".into(),
                }
            }
            DaemonRequest::PrevSentence => {
                self.audio.prev_paragraph().await;
                DaemonResponse::Ok {
                    message: "moved to previous paragraph".into(),
                }
            }
            DaemonRequest::NextChunk => {
                self.audio.next_paragraph().await;
                let audio = self.audio.snapshot().await;
                let base = if audio.total_chunks > 0 {
                    self.phase.lock().await.chunk_base
                } else {
                    0
                };
                DaemonResponse::Ok {
                    message: chunk_position_message("advanced to chunk", &audio, base),
                }
            }
            DaemonRequest::PrevChunk => {
                self.audio.prev_paragraph().await;
                let audio = self.audio.snapshot().await;
                let base = if audio.total_chunks > 0 {
                    self.phase.lock().await.chunk_base
                } else {
                    0
                };
                DaemonResponse::Ok {
                    message: chunk_position_message("moved to chunk", &audio, base),
                }
            }
            DaemonRequest::SeekChunk { index } => {
                let audio = self.audio.snapshot().await;
                if audio.total_chunks == 0 {
                    DaemonResponse::Error {
                        message: "no chunks are queued".into(),
                    }
                } else {
                    let base = self.phase.lock().await.chunk_base;
                    if index <= base {
                        DaemonResponse::Error {
                            message: format!(
                                "chunk {index} is before the current playback window; start again from that chunk"
                            ),
                        }
                    } else {
                        self.audio.seek_chunk(index - base).await;
                        let audio = self.audio.snapshot().await;
                        DaemonResponse::Ok {
                            message: chunk_position_message("seeked to chunk", &audio, base),
                        }
                    }
                }
            }
            DaemonRequest::SetSpeed { speed } => {
                let clamped = if speed.is_finite() {
                    speed.clamp(0.5, 3.0)
                } else {
                    1.0
                };
                *self.active_speed.lock().await = clamped;
                self.audio.set_bridge_speed(clamped).await;
                DaemonResponse::Ok {
                    message: format!("speed set to {clamped:.2}x"),
                }
            }
            DaemonRequest::UnloadModel => {
                let _speak_guard = self.speak_lock.lock().await;
                self.cancel_speech().await;
                *self.active_agent.lock().await = None;
                self.reset_phase().await;
                self.stop_stt_worker().await;
                match self.lifecycle.force_unload().await {
                    Ok(()) => DaemonResponse::Ok {
                        message: "model unloaded".into(),
                    },
                    Err(error) => DaemonResponse::Error {
                        message: error.to_string(),
                    },
                }
            }
            DaemonRequest::UnloadNow => {
                let _speak_guard = self.speak_lock.lock().await;
                self.cancel_speech().await;
                *self.active_agent.lock().await = None;
                self.reset_phase().await;
                self.stop_stt_worker().await;
                match self.lifecycle.unload_now().await {
                    Ok(()) => DaemonResponse::Ok {
                        message: "worker unloaded immediately".into(),
                    },
                    Err(error) => DaemonResponse::Error {
                        message: error.to_string(),
                    },
                }
            }
            DaemonRequest::CancelJob { job_id } => {
                let cancelled_job = self.jobs.cancel(&job_id);
                let is_speech_job = job_id == "speech" || job_id == "playback";
                if is_speech_job {
                    let _speak_guard = self.speak_lock.lock().await;
                    self.cancel_speech().await;
                    self.reset_phase().await;
                }
                if cancelled_job || is_speech_job {
                    DaemonResponse::Ok {
                        message: format!("cancelled job '{job_id}'"),
                    }
                } else {
                    DaemonResponse::Error {
                        message: format!("no active job '{job_id}'"),
                    }
                }
            }
            DaemonRequest::Status => {
                let lifecycle = self.lifecycle.snapshot().await;
                let audio = self.audio.snapshot().await;
                let speech_running = self.speech_running().await;
                let phase = self
                    .effective_phase(&lifecycle.state, audio.playback_state, speech_running)
                    .await;
                let (preview_text, synth_chunk, synth_total, chunk_base) = {
                    let mut tracker = self.phase.lock().await;
                    let keep_base = speech_running || audio.total_chunks > 0;
                    if !speech_running
                        && audio.playback_state == PlaybackState::Idle
                        && tracker.explicit.is_none()
                    {
                        tracker.preview_text = None;
                    }
                    (
                        tracker.preview_text.clone(),
                        if speech_running {
                            tracker.synth_chunk
                        } else {
                            0
                        },
                        if speech_running {
                            tracker.synth_total
                        } else {
                            0
                        },
                        if keep_base { tracker.chunk_base } else { 0 },
                    )
                };
                let total_chunks = (chunk_base + audio.total_chunks).max(synth_total);
                let current_chunk = if audio.total_chunks > 0 {
                    chunk_base + audio.current_chunk
                } else {
                    synth_chunk
                };
                let worker_rss_mb = lifecycle.worker_pid.and_then(Self::process_rss_mb);
                let unload_in_secs = lifecycle.unload_in_secs();
                let voice_state = *self.voice_state.lock().await;
                let mic_rms = *self.mic_rms.lock().await;
                let mic_muted = self.mic_muted.load(Ordering::Acquire);
                let last_transcript = self.last_transcript.lock().await.clone();
                let last_target_app = self.last_target_app.lock().await.clone();
                let inject_status = self.inject_status.lock().await.clone();
                let partial_transcript = self.partial_transcript.lock().await.clone();
                let active_agent = {
                    let mut agent = self.active_agent.lock().await;
                    if !speech_running && audio.playback_state == PlaybackState::Idle {
                        *agent = None;
                    }
                    agent.clone()
                };
                DaemonResponse::Status(Box::new(DaemonStatus {
                    pid: std::process::id(),
                    loaded_model: lifecycle.loaded_model,
                    worker_pid: lifecycle.worker_pid,
                    model_state: lifecycle.state.to_string(),
                    idle_remaining_secs: lifecycle.idle_remaining_secs,
                    playback_state: audio.playback_state.to_string(),
                    current_sentence: audio.current_paragraph,
                    total_sentences: audio.total_paragraphs,
                    audio_stream_active: audio.stream_active,
                    rss_mb: Self::status_rss_mb(),
                    phase,
                    preview_text,
                    current_chunk,
                    total_chunks,
                    unload_in_secs,
                    worker_rss_mb,
                    speed: *self.active_speed.lock().await,
                    voice_state,
                    mic_rms,
                    mic_muted,
                    last_transcript,
                    last_target_app,
                    inject_status,
                    partial_transcript,
                    active_agent,
                }))
            }
            DaemonRequest::ShutdownDaemon => {
                let _speak_guard = self.speak_lock.lock().await;
                self.cancel_ptt().await;
                self.cancel_speech().await;
                *self.active_agent.lock().await = None;
                self.reset_phase().await;
                self.stop_stt_worker().await;
                let _ = self.lifecycle.force_unload().await;
                DaemonResponse::Ok {
                    message: "daemon shutdown requested".into(),
                }
            }
        }
    }

    pub async fn synthesize_to_wav(
        self: &Arc<Self>,
        text: &str,
        model_id: Option<String>,
        voice: Option<String>,
        speed: Option<f32>,
        out_path: &Path,
    ) -> Result<()> {
        let chapters = vec![Chapter::new("Document".to_string(), text.to_string())];
        self.synthesize_chapters(&chapters, None, model_id, voice, speed, out_path)
            .await
    }

    pub async fn synthesize_buffer(
        self: &Arc<Self>,
        text: &str,
        model_id: Option<String>,
        voice: Option<String>,
        speed: Option<f32>,
    ) -> Result<(u32, Vec<f32>)> {
        let config = self.refresh_runtime_config().await;
        let active_speed = *self.active_speed.lock().await;
        let text_owned = text.to_owned();
        let config_for_prep = config.clone();
        let (prepared, model_opt) = tokio::task::spawn_blocking(move || {
            let rules = RulesConfig::load_or_default().unwrap_or_else(|error| {
                tracing::warn!(
                    "loading rules.toml failed ({error}); speaking without pronunciation rules"
                );
                RulesConfig::default()
            });
            let prepared = prepare_speech(&text_owned, None, &config_for_prep.hygiene, &rules);
            let m = model_id.or_else(|| prepared.model_id.clone());
            (prepared, m)
        })
        .await
        .map_err(|e| PexError::Worker(format!("text preparation task failed: {e}")))?;

        let chosen_model = self.choose_model(&config, model_opt).await;
        let chosen_voice = resolve_supported_voice(
            &chosen_model,
            voice
                .or(prepared.voice)
                .unwrap_or_else(|| config.default_voice.clone()),
        );
        let raw_speed = speed.or(prepared.speed).unwrap_or(active_speed);
        let chosen_speed = clamp_speed(raw_speed, active_speed);
        let plan = plan_chunks_and_bursts(
            &prepared.cleaned_text,
            config.burst_short_max_chars,
            config.burst_long_window_chars,
        );
        if plan.windows.is_empty() {
            return Ok((24_000, Vec::new()));
        }
        let mut samples = Vec::new();
        let mut sample_rate: Option<u32> = None;
        let _lease = self.lifecycle.acquire_lease(&chosen_model).await?;
        for window in plan.windows {
            for chunk in window {
                // Lock synthesis_gate per chunk so interactive speech can interleave.
                let _synthesis_guard = self.synthesis_gate.lock().await;
                let (rate, chunk_pcm) = self
                    .worker
                    .synthesize(&chunk.text, &chosen_voice, chosen_speed)
                    .await?;
                drop(_synthesis_guard);
                if let Some(expected) = sample_rate
                    && expected != rate
                {
                    return Err(PexError::Audio(format!(
                        "chunk synthesized at {rate} Hz but earlier chunks used {expected} Hz"
                    )));
                }
                sample_rate = Some(rate);
                samples.extend(chunk_pcm);
            }
        }
        Ok((sample_rate.unwrap_or(24_000), samples))
    }

    pub async fn synthesize_chapters(
        self: &Arc<Self>,
        chapters: &[Chapter],
        book_title: Option<&str>,
        model_id: Option<String>,
        voice: Option<String>,
        speed: Option<f32>,
        out_path: &Path,
    ) -> Result<()> {
        struct SpillGuard {
            spills: Vec<SpilledChapter>,
        }
        impl Drop for SpillGuard {
            fn drop(&mut self) {
                for spill in &self.spills {
                    let _ = std::fs::remove_file(&spill.path);
                }
            }
        }

        let mut guard = SpillGuard {
            spills: Vec::with_capacity(chapters.len()),
        };
        let mut sample_rate: Option<u32> = None;
        let mut result: Result<()> = Ok(());
        for chapter in chapters {
            let (rate, samples) = match self
                .synthesize_buffer(&chapter.text, model_id.clone(), voice.clone(), speed)
                .await
            {
                Ok(audio) => audio,
                Err(error) => {
                    result = Err(error);
                    break;
                }
            };
            if let Some(expected) = sample_rate.filter(|expected| *expected != rate) {
                result = Err(PexError::Audio(format!(
                    "chapter '{}' synthesized at {rate} Hz but earlier chapters used {expected} Hz; all chapters must share a sample rate",
                    chapter.title
                )));
                break;
            }
            sample_rate = Some(rate);
            let sample_count = samples.len();
            let spill_res = tokio::task::spawn_blocking(move || create_spill_wav(rate, &samples))
                .await
                .map_err(|e| PexError::Audio(format!("spill task failed: {e}")))
                .and_then(|r| r);
            match spill_res {
                Ok(path) => guard.spills.push(SpilledChapter {
                    title: chapter.title.clone(),
                    path,
                    sample_count,
                }),
                Err(error) => {
                    result = Err(error);
                    break;
                }
            }
        }
        if result.is_ok() {
            let out_owned = out_path.to_path_buf();
            let title_owned = book_title.map(str::to_owned);
            let rate = sample_rate.unwrap_or(24_000);
            let spills = guard.spills.clone();
            result = tokio::task::spawn_blocking(move || {
                export_spilled_chapters(&out_owned, rate, &spills, title_owned.as_deref())
            })
            .await
            .map_err(|e| PexError::Audio(format!("export task failed: {e}")))
            .and_then(|r| r);
        }
        result
    }

    pub async fn serve_unix_socket(self: Arc<Self>, socket_path: &Path) -> Result<()> {
        if let Some(parent) = socket_path.parent()
            && !parent.as_os_str().is_empty()
        {
            if parent != std::env::temp_dir().as_path() {
                // Reject pre-existing symlink before create_dir_all follows it.
                if let Ok(meta) = std::fs::symlink_metadata(parent)
                    && meta.file_type().is_symlink()
                {
                    return Err(PexError::Config(format!(
                        "refusing to use socket directory {}: must be a real directory, not a symlink",
                        parent.display()
                    )));
                }
                tokio::fs::create_dir_all(parent).await?;
                ensure_private_socket_dir(parent)?;
            } else {
                tokio::fs::create_dir_all(parent).await?;
            }
        }
        if std::fs::symlink_metadata(socket_path).is_ok() {
            if tokio::net::UnixStream::connect(socket_path).await.is_ok() {
                return Err(PexError::Worker(format!(
                    "daemon already running: socket {} is already in use",
                    socket_path.display()
                )));
            }
            match tokio::fs::remove_file(socket_path).await {
                Ok(()) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
        }
        let listener = UnixListener::bind(socket_path)?;
        chmod_best_effort(socket_path, 0o600);
        struct SocketGuard {
            path: PathBuf,
        }
        impl Drop for SocketGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.path);
            }
        }
        let _socket_guard = SocketGuard {
            path: socket_path.to_path_buf(),
        };

        let mpris_socket = socket_path.to_path_buf();
        tokio::spawn(async move {
            if let Err(err) = pex_platform::mpris::serve_mpris_at(&mpris_socket).await {
                tracing::debug!("MPRIS2 disabled: {err}");
            }
        });
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        loop {
            if *shutdown_rx.borrow() {
                return Ok(());
            }
            tokio::select! {
                changed = shutdown_rx.changed() => {
                    let _ = changed;
                    return Ok(());
                }
                accepted = listener.accept() => {
                    let (mut stream, _) = match accepted {
                        Ok(pair) => pair,
                        Err(err) => {
                            tracing::warn!("transient unix socket accept error: {err}");
                            tokio::time::sleep(Duration::from_millis(20)).await;
                            continue;
                        }
                    };
                    let daemon = Arc::clone(&self);
                    tokio::spawn(async move {
                        loop {
                            let request: Option<DaemonRequest> = match read_json_frame(&mut stream).await {
                                Ok(request) => request,
                                Err(error) => {
                                    tracing::debug!("daemon socket request failed: {error}");
                                    break;
                                }
                            };
                            let Some(request) = request else { break };
                            let is_shutdown =
                                matches!(request, DaemonRequest::ShutdownDaemon);
                            let response = daemon.handle_request(request).await;
                            if write_json_frame(&mut stream, &response).await.is_err() {
                                break;
                            }
                            if is_shutdown {
                                daemon.request_shutdown();
                                break;
                            }
                        }
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pex_core::{
        hardware::{GpuBackend, HardwareTier},
        ipc::{read_json_frame, write_json_frame},
    };
    use tokio::{net::UnixStream, time::timeout};

    fn test_hardware() -> HardwareProfile {
        HardwareProfile {
            cpu_cores: 4,
            total_ram_mb: 16_384,
            available_ram_mb: 8_192,
            unified_memory: false,
            gpu_backend: GpuBackend::None,
            total_vram_mb: None,
            free_vram_mb: None,
            tier: HardwareTier::Tier0Cpu,
        }
    }

    fn daemon() -> Arc<PexDaemon> {
        let config = PexConfig {
            idle_unload_secs: 60,
            ..Default::default()
        };
        PexDaemon::new(config, test_hardware(), true, true)
    }

    #[tokio::test]
    async fn status_reports_unloaded_and_audio_state() {
        let daemon = daemon();
        let response = daemon.handle_request(DaemonRequest::Status).await;
        let DaemonResponse::Status(status) = response else {
            panic!("expected status")
        };
        assert_eq!(status.pid, std::process::id());
        assert_eq!(status.model_state, "unloaded");
        assert_eq!(status.playback_state, "idle");
        assert!(status.rss_mb > 0);
        assert_eq!(status.phase, DaemonPhase::Idle);
        assert_eq!(status.preview_text, None);
        assert_eq!(status.current_chunk, 0);
        assert_eq!(status.total_chunks, 0);
        assert_eq!(status.unload_in_secs, None);
        assert_eq!(status.worker_rss_mb, None);
    }

    async fn status_of(daemon: &Arc<PexDaemon>) -> DaemonStatus {
        match daemon.handle_request(DaemonRequest::Status).await {
            DaemonResponse::Status(status) => *status,
            other => panic!("expected status, got {other:?}"),
        }
    }

    fn queued_segments(count: usize) -> Vec<AudioSegment> {
        (0..count)
            .map(|idx| AudioSegment {
                paragraph_index: idx,
                sample_rate: 24_000,
                samples: vec![0.0; 100],
            })
            .collect()
    }

    #[tokio::test]
    async fn chunk_navigation_moves_through_the_audio_queue() {
        let daemon = daemon();
        daemon
            .audio
            .enqueue_segments(queued_segments(3), true)
            .await
            .unwrap();

        let status = status_of(&daemon).await;
        assert_eq!(status.phase, DaemonPhase::Playing);
        assert_eq!(status.current_chunk, 1);
        assert_eq!(status.total_chunks, 3);

        assert!(matches!(
            daemon.handle_request(DaemonRequest::NextChunk).await,
            DaemonResponse::Ok { .. }
        ));
        assert_eq!(status_of(&daemon).await.current_chunk, 2);

        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::SeekChunk { index: 3 })
                .await,
            DaemonResponse::Ok { .. }
        ));
        assert_eq!(status_of(&daemon).await.current_chunk, 3);

        assert!(matches!(
            daemon.handle_request(DaemonRequest::PrevChunk).await,
            DaemonResponse::Ok { .. }
        ));
        assert_eq!(status_of(&daemon).await.current_chunk, 2);

        assert!(matches!(
            daemon.handle_request(DaemonRequest::Pause).await,
            DaemonResponse::Ok { .. }
        ));
        assert_eq!(status_of(&daemon).await.phase, DaemonPhase::Paused);

        assert!(matches!(
            daemon.handle_request(DaemonRequest::Stop).await,
            DaemonResponse::Ok { .. }
        ));
        let status = status_of(&daemon).await;
        assert_eq!(status.phase, DaemonPhase::Idle);
        assert_eq!(status.current_chunk, 0);
        assert_eq!(status.total_chunks, 0);
    }

    #[tokio::test]
    async fn seek_chunk_without_queued_audio_is_an_error() {
        let daemon = daemon();
        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::SeekChunk { index: 2 })
                .await,
            DaemonResponse::Error { .. }
        ));
    }

    #[tokio::test]
    async fn unload_now_drops_the_worker_without_waiting_for_the_countdown() {
        let daemon = daemon();
        let (rate, samples) = daemon
            .synthesize_buffer(
                "Testing immediate worker unload.",
                Some("f5-tts-fp16".into()),
                None,
                Some(1.0),
            )
            .await
            .unwrap();
        assert_eq!(rate, 24_000);
        assert!(!samples.is_empty());
        tokio::time::sleep(Duration::from_millis(20)).await;

        let status = status_of(&daemon).await;
        let worker_pid = status.worker_pid.expect("live worker pid");
        assert!(status.worker_rss_mb.is_some_and(|mb| mb > 0));
        assert!(status.unload_in_secs.is_some_and(|secs| secs <= 60));

        assert!(matches!(
            daemon.handle_request(DaemonRequest::UnloadNow).await,
            DaemonResponse::Ok { .. }
        ));
        let status = status_of(&daemon).await;
        assert_eq!(status.model_state, "unloaded");
        assert_eq!(status.worker_pid, None);
        assert_eq!(status.worker_rss_mb, None);
        assert_eq!(status.unload_in_secs, None);
        assert_eq!(status.phase, DaemonPhase::Idle);
        #[cfg(unix)]
        {
            let alive = unsafe { libc::kill(worker_pid as libc::pid_t, 0) } == 0;
            assert!(!alive, "worker process {worker_pid} should be gone");
        }
    }

    #[tokio::test]
    async fn cancel_job_cancels_registered_jobs_and_speech() {
        let daemon = daemon();
        let job = daemon.jobs().register("pull-kokoro");
        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::CancelJob {
                    job_id: "pull-kokoro".into(),
                })
                .await,
            DaemonResponse::Ok { .. }
        ));
        assert!(job.is_cancelled());

        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::CancelJob {
                    job_id: "missing-job".into(),
                })
                .await,
            DaemonResponse::Error { .. }
        ));

        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::CancelJob {
                    job_id: "speech".into(),
                })
                .await,
            DaemonResponse::Ok { .. }
        ));
    }

    #[test]
    fn clamp_speed_clamps_finite_and_falls_back_for_non_finite() {
        assert_eq!(clamp_speed(0.1, 1.0), 0.5);
        assert_eq!(clamp_speed(4.0, 1.0), 3.0);
        assert_eq!(clamp_speed(1.25, 1.0), 1.25);
        assert_eq!(clamp_speed(f32::NAN, 1.5), 1.5);
        assert_eq!(clamp_speed(f32::INFINITY, 0.25), 0.5);
        assert_eq!(clamp_speed(f32::NEG_INFINITY, f32::NAN), 1.0);
    }

    #[test]
    fn unsupported_voice_falls_back_unless_cloned() {
        // kokoro-82m-int8 now ships all 8 Kokoro voices.
        assert_eq!(
            fallback_unsupported_voice("kokoro-82m-int8", "bf_emma".into(), false),
            "bf_emma"
        );
        assert_eq!(
            fallback_unsupported_voice("kokoro-82m-int8", "nonexistent_voice".into(), false),
            "af_heart"
        );
        assert_eq!(
            fallback_unsupported_voice("kokoro-82m-int8", "af_heart".into(), false),
            "af_heart"
        );
        // A cloned profile always passes through, even off-catalog.
        assert_eq!(
            fallback_unsupported_voice("kokoro-82m-int8", "my-clone".into(), true),
            "my-clone"
        );
        // Unknown models are left alone (the unknown-model error follows).
        assert_eq!(
            fallback_unsupported_voice("no-such-model", "bf_emma".into(), false),
            "bf_emma"
        );
    }

    #[tokio::test]
    async fn refresh_runtime_config_pushes_values_into_runtime() {
        let daemon = daemon();
        let updated = PexConfig {
            idle_unload_secs: 7,
            audio_drop_secs: 9,
            max_cpu_threads: Some(3),
            ..Default::default()
        };
        daemon.worker.set_config(updated.clone()).await;
        // Test-synth mode keeps the startup config, so refresh re-applies
        // the daemon's own config rather than `updated`.
        let config = daemon.refresh_runtime_config().await;
        assert_eq!(config.idle_unload_secs, 60);
        assert_eq!(
            daemon.lifecycle.idle_timeout(),
            Duration::from_secs(config.idle_unload_secs)
        );
        assert_eq!(daemon.worker.config_snapshot().await.idle_unload_secs, 60);
    }

    #[tokio::test]
    async fn synthesize_chapters_writes_spilled_export_to_wav() {
        let daemon = daemon();
        let out_path = std::env::temp_dir().join(format!(
            "pex-daemon-chapters-{}-{}.wav",
            std::process::id(),
            SPILL_TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let chapters = vec![
            Chapter::new(
                "Opening".into(),
                "A first chapter for the spill export test.".into(),
            ),
            Chapter::new(
                "Second".into(),
                "A second chapter for the spill export test.".into(),
            ),
        ];
        daemon
            .synthesize_chapters(
                &chapters,
                Some("Test book"),
                Some("kokoro-82m-int8".into()),
                None,
                Some(1.0),
                &out_path,
            )
            .await
            .unwrap();
        let bytes = std::fs::read(&out_path).unwrap();
        assert!(bytes.starts_with(b"RIFF"), "expected WAV output");
        assert!(
            bytes.len() > 44,
            "expected audio frames, got {} bytes",
            bytes.len()
        );
        std::fs::remove_file(out_path).unwrap();
    }

    #[test]
    fn preview_text_is_whitespace_normalized_and_capped() {
        assert_eq!(preview_of("   "), None);
        assert_eq!(preview_of("hello   world\n"), Some("hello world".into()));
        let long = "word ".repeat(40);
        let preview = preview_of(&long).unwrap();
        assert_eq!(preview.chars().count(), PREVIEW_CHARS + 1);
        assert!(preview.ends_with('…'));
    }

    #[tokio::test]
    async fn status_reports_the_applied_speed() {
        let daemon = daemon();
        let status = status_of(&daemon).await;
        assert!(
            (status.speed - 1.0).abs() < f32::EPSILON,
            "starts at the configured 1.0x"
        );

        let response = daemon
            .handle_request(DaemonRequest::SetSpeed { speed: 1.5 })
            .await;
        assert!(matches!(response, DaemonResponse::Ok { .. }));
        let status = status_of(&daemon).await;
        assert!(
            (status.speed - 1.5).abs() < f32::EPSILON,
            "status echoes the applied speed"
        );

        // Out-of-range and non-finite speeds clamp into the accepted band.
        for (given, want) in [(99.0, 3.0), (0.1, 0.5), (f32::NAN, 1.0)] {
            daemon
                .handle_request(DaemonRequest::SetSpeed { speed: given })
                .await;
            let status = status_of(&daemon).await;
            assert!(
                (status.speed - want).abs() < f32::EPSILON,
                "{given} -> {}, want {want}",
                status.speed
            );
        }
    }

    #[tokio::test]
    async fn speak_start_chunk_skips_earlier_chunks_and_keeps_full_numbering() {
        let daemon = daemon();
        let text = "First paragraph of speech.\n\nSecond paragraph of speech.\n\nThird paragraph of speech.";
        let response = daemon
            .handle_request(DaemonRequest::Speak {
                text: text.into(),
                model_id: None,
                voice: None,
                speed: None,
                app_id: None,
                coalesce: false,
                start_chunk: Some(2),
            })
            .await;
        assert!(matches!(response, DaemonResponse::Ok { .. }));

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let status = loop {
            let audio = daemon.audio.snapshot().await;
            let status = status_of(&daemon).await;
            if audio.total_chunks > 0 && status.total_chunks >= 3 && status.current_chunk >= 2 {
                break status;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "chunk 2 never started"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        assert_eq!(status.total_chunks, 3, "full plan count stays visible");
        // Fast test synthesis can advance from chunk 2 to 3 between polls.
        assert!(
            (2..=3).contains(&status.current_chunk),
            "chunk numbers stay aligned to the chapter, got {}",
            status.current_chunk
        );

        // Seeking to a skipped chunk is refused instead of silently clamping.
        assert!(matches!(
            daemon.handle_request(DaemonRequest::SeekChunk { index: 1 }).await,
            DaemonResponse::Error { ref message } if message.contains("before the current playback window")
        ));

        // After stopping, seeking reports that nothing is queued (even for chunk 0).
        daemon.handle_request(DaemonRequest::Stop).await;
        assert!(matches!(
            daemon.handle_request(DaemonRequest::SeekChunk { index: 1 }).await,
            DaemonResponse::Error { ref message } if message.contains("no chunks are queued")
        ));
        assert!(matches!(
            daemon.handle_request(DaemonRequest::SeekChunk { index: 0 }).await,
            DaemonResponse::Error { ref message } if message.contains("no chunks are queued")
        ));

        // Out-of-range and zero chunk starts are rejected with a clear message.
        let too_high = daemon
            .handle_request(DaemonRequest::Speak {
                text: "Only one chunk here.".into(),
                model_id: None,
                voice: None,
                speed: None,
                app_id: None,
                coalesce: false,
                start_chunk: Some(9),
            })
            .await;
        assert!(
            matches!(too_high, DaemonResponse::Error { ref message } if message.contains("out of range"))
        );
        let zero = daemon
            .handle_request(DaemonRequest::Speak {
                text: "Only one chunk here.".into(),
                model_id: None,
                voice: None,
                speed: None,
                app_id: None,
                coalesce: false,
                start_chunk: Some(0),
            })
            .await;
        assert!(
            matches!(zero, DaemonResponse::Error { ref message } if message.contains("start at 1"))
        );
    }

    #[tokio::test]
    async fn long_pause_unloads_model_and_resume_reloads_it() {
        let config = PexConfig {
            idle_unload_secs: 60,
            ..Default::default()
        };
        let daemon = PexDaemon::new_with_pause_timeout(
            config,
            test_hardware(),
            true,
            true,
            Duration::from_millis(120),
        );
        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::Speak {
                    text: "A sentence that will be paused.".into(),
                    model_id: None,
                    voice: None,
                    speed: None,
                    app_id: None,
                    coalesce: false,
                    start_chunk: None,
                })
                .await,
            DaemonResponse::Ok { .. }
        ));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let status = status_of(&daemon).await;
            if status.loaded_model.is_some() {
                break;
            }
            assert!(tokio::time::Instant::now() < deadline, "model never loaded");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        assert!(matches!(
            daemon.handle_request(DaemonRequest::Pause).await,
            DaemonResponse::Ok { .. }
        ));
        assert_eq!(status_of(&daemon).await.phase, DaemonPhase::Paused);

        // The pause timer is shorter than the 60s idle timeout, so only the
        // paused speech path can have unloaded the model here.
        tokio::time::sleep(Duration::from_millis(300)).await;
        let paused = status_of(&daemon).await;
        assert_eq!(
            paused.loaded_model, None,
            "model should unload while paused"
        );
        assert_eq!(paused.model_state, "unloaded");
        assert_eq!(paused.phase, DaemonPhase::Paused);

        assert!(matches!(
            daemon.handle_request(DaemonRequest::Resume).await,
            DaemonResponse::Ok { .. }
        ));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let status = status_of(&daemon).await;
            if status.loaded_model.is_some() {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "resume never reloaded the model"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn pause_unload_waits_for_synthesis_to_finish() {
        let config = PexConfig {
            idle_unload_secs: 60,
            ..Default::default()
        };
        let daemon = PexDaemon::new_with_pause_timeout(
            config,
            test_hardware(),
            true,
            true,
            Duration::from_millis(100),
        );
        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::Speak {
                    text: "Synthesis must finish before unload.".into(),
                    model_id: None,
                    voice: None,
                    speed: None,
                    app_id: None,
                    coalesce: false,
                    start_chunk: None,
                })
                .await,
            DaemonResponse::Ok { .. }
        ));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            if status_of(&daemon).await.loaded_model.is_some() {
                break;
            }
            assert!(tokio::time::Instant::now() < deadline, "model never loaded");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let synthesis_guard = daemon.synthesis_gate.lock().await;
        assert!(matches!(
            daemon.handle_request(DaemonRequest::Pause).await,
            DaemonResponse::Ok { .. }
        ));
        tokio::time::sleep(Duration::from_millis(250)).await;
        assert!(
            status_of(&daemon).await.loaded_model.is_some(),
            "pause timeout unloaded the model while synthesis was in flight"
        );

        drop(synthesis_guard);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            if status_of(&daemon).await.loaded_model.is_none() {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "model did not unload after synthesis became quiescent"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn resume_before_pause_timeout_keeps_model_loaded() {
        let config = PexConfig {
            idle_unload_secs: 60,
            ..Default::default()
        };
        let daemon = PexDaemon::new_with_pause_timeout(
            config,
            test_hardware(),
            true,
            true,
            Duration::from_millis(150),
        );
        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::Speak {
                    text: "Short pause without unloading.".into(),
                    model_id: None,
                    voice: None,
                    speed: None,
                    app_id: None,
                    coalesce: false,
                    start_chunk: None,
                })
                .await,
            DaemonResponse::Ok { .. }
        ));
        tokio::time::sleep(Duration::from_millis(2)).await;
        let _ = daemon.handle_request(DaemonRequest::Pause).await;
        tokio::time::sleep(Duration::from_millis(40)).await;
        let _ = daemon.handle_request(DaemonRequest::Resume).await;
        tokio::time::sleep(Duration::from_millis(250)).await;
        let status = status_of(&daemon).await;
        // Either the speech task still holds a lease or the model sits in
        // its normal 60s idle countdown; the cancelled pause timer must not
        // have force-unloaded it.
        assert!(status.loaded_model.is_some(), "{status:?}");
    }

    #[tokio::test]
    async fn stop_cancels_speech_and_unload_is_idempotent() {
        let daemon = daemon();
        let response = daemon
            .handle_request(DaemonRequest::Speak {
                text: "A sentence that starts synthesis.".into(),
                model_id: None,
                voice: None,
                speed: None,
                app_id: None,
                coalesce: false,
                start_chunk: None,
            })
            .await;
        assert!(matches!(response, DaemonResponse::Ok { .. }));
        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::Speak {
                    text: "A replacement sentence.".into(),
                    model_id: None,
                    voice: None,
                    speed: None,
                    app_id: None,
                    coalesce: false,
                    start_chunk: None,
                })
                .await,
            DaemonResponse::Ok { .. }
        ));
        assert!(matches!(
            daemon.handle_request(DaemonRequest::Stop).await,
            DaemonResponse::Ok { .. }
        ));
        assert!(matches!(
            daemon.handle_request(DaemonRequest::UnloadModel).await,
            DaemonResponse::Ok { .. }
        ));
        let DaemonResponse::Status(status) = daemon.handle_request(DaemonRequest::Status).await
        else {
            panic!("expected status")
        };
        assert_eq!(status.model_state, "unloaded");
    }

    #[tokio::test]
    async fn unix_socket_round_trip() {
        let daemon = daemon();
        let path = std::env::temp_dir().join(format!(
            "pex-daemon-{}-{}.sock",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let serve_path = path.clone();
        let server = tokio::spawn(async move { daemon.serve_unix_socket(&serve_path).await });
        timeout(Duration::from_secs(2), async {
            while !path.exists() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let mut client = UnixStream::connect(&path).await.unwrap();
        write_json_frame(&mut client, &DaemonRequest::Status)
            .await
            .unwrap();
        let response: DaemonResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        assert!(matches!(response, DaemonResponse::Status(_)));
        server.abort();
        let _ = tokio::fs::remove_file(path).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_socket_is_private_single_instance_and_shutdown_ends_serve_loop() {
        use std::os::unix::fs::MetadataExt;
        let first_daemon = daemon();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("pex-daemon-test-{}-{nanos}", std::process::id()));
        let path = dir.join("pex.sock");
        let serve_path = path.clone();
        let server_daemon = Arc::clone(&first_daemon);
        let server =
            tokio::spawn(async move { server_daemon.serve_unix_socket(&serve_path).await });
        timeout(Duration::from_secs(2), async {
            loop {
                let socket_mode = std::fs::metadata(&path).ok().map(|m| m.mode() & 0o777);
                if socket_mode == Some(0o600) {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(
            std::fs::metadata(&dir).unwrap().mode() & 0o777,
            0o700,
            "runtime dir should be private"
        );
        assert_eq!(std::fs::metadata(&path).unwrap().mode() & 0o777, 0o600);

        // A second daemon must not steal a live socket.
        let second = daemon();
        let err = timeout(Duration::from_secs(2), second.serve_unix_socket(&path))
            .await
            .expect("second serve should fail fast, not hang")
            .unwrap_err();
        assert!(
            err.to_string().contains("daemon already running"),
            "unexpected error: {err}"
        );

        // Shutdown over the socket: the client must receive its Ok reply
        // before the serve loop exits.
        let mut client = UnixStream::connect(&path).await.unwrap();
        write_json_frame(&mut client, &DaemonRequest::ShutdownDaemon)
            .await
            .unwrap();
        let response: DaemonResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        assert!(matches!(response, DaemonResponse::Ok { .. }));
        let joined = timeout(Duration::from_secs(2), server)
            .await
            .expect("serve loop should end after shutdown");
        assert!(
            matches!(joined, Ok(Ok(()))),
            "serve loop result: {joined:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn python_worker_synthesizes_and_offloads_on_unload() {
        let daemon = daemon();
        let (rate, samples) = daemon
            .synthesize_buffer(
                "Testing Python sidecar voice cloning.",
                Some("f5-tts-fp16".into()),
                None,
                Some(1.0),
            )
            .await
            .unwrap();
        assert_eq!(rate, 24_000);
        assert!(!samples.is_empty());

        let DaemonResponse::Status(active) = daemon.handle_request(DaemonRequest::Status).await
        else {
            panic!("expected status")
        };
        assert_eq!(active.loaded_model.as_deref(), Some("f5-tts-fp16"));
        let worker_pid = active.worker_pid.expect("python worker pid");

        assert!(matches!(
            daemon.handle_request(DaemonRequest::UnloadModel).await,
            DaemonResponse::Ok { .. }
        ));
        let DaemonResponse::Status(after) = daemon.handle_request(DaemonRequest::Status).await
        else {
            panic!("expected status")
        };
        assert_eq!(after.model_state, "unloaded");
        assert_eq!(after.worker_pid, None);
        #[cfg(unix)]
        {
            let alive = unsafe { libc::kill(worker_pid as libc::pid_t, 0) } == 0;
            assert!(!alive, "python worker process {worker_pid} should be gone");
        }
    }

    #[tokio::test]
    async fn http_speech_endpoint_serves_wav_and_health() {
        use axum::http::StatusCode;
        let daemon = daemon();
        let app = crate::http::router(Arc::clone(&daemon));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let url = format!("http://{addr}/v1/audio/speech");
        let payload = serde_json::to_vec(&serde_json::json!({
            "model": "f5-tts-fp16",
            "input": "Hello OpenAI compatible speech.",
            "response_format": "wav"
        }))
        .unwrap();
        let resp = reqwest::Client::new()
            .post(url)
            .header("content-type", "application/json")
            .body(payload)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.bytes().await.unwrap();
        assert!(bytes.starts_with(b"RIFF"));
        let _ = daemon.handle_request(DaemonRequest::UnloadModel).await;
        srv.abort();
    }

    #[tokio::test]
    async fn http_speech_validates_before_synthesis_and_hides_synthesis_errors() {
        use axum::http::StatusCode;
        let daemon = daemon();
        let app = crate::http::router(Arc::clone(&daemon));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let url = format!("http://{addr}/v1/audio/speech");
        let client = reqwest::Client::new();

        // Unsupported format is rejected before synthesis, even with a bad model.
        let payload = serde_json::to_vec(&serde_json::json!({
            "model": "no-such-model",
            "input": "Hello.",
            "response_format": "ogg"
        }))
        .unwrap();
        let resp = client
            .post(&url)
            .header("content-type", "application/json")
            .body(payload)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert!(
            resp.text()
                .await
                .unwrap()
                .contains("unsupported response_format")
        );

        // A bad model is a client error with an actionable message, not an opaque 500.
        let payload = serde_json::to_vec(&serde_json::json!({
            "model": "no-such-model",
            "input": "Hello.",
            "response_format": "wav"
        }))
        .unwrap();
        let resp = client
            .post(&url)
            .header("content-type", "application/json")
            .body(payload)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let text = resp.text().await.unwrap();
        let body: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("unknown model id"),
            "body: {body}"
        );
        assert_eq!(body["error"]["code"], "model_not_found");
        srv.abort();
    }

    #[tokio::test]
    async fn voice_duck_interrupt_and_http_transcriptions() {
        use axum::http::StatusCode;
        let daemon = daemon();
        assert!(matches!(
            daemon.handle_request(DaemonRequest::Duck).await,
            DaemonResponse::Ok { .. }
        ));
        assert!((daemon.audio.gain() - 0.20).abs() < 1e-4);
        assert!(matches!(
            daemon.handle_request(DaemonRequest::Unduck).await,
            DaemonResponse::Ok { .. }
        ));
        assert!((daemon.audio.gain() - 1.0).abs() < 1e-4);

        assert!(matches!(
            daemon.handle_request(DaemonRequest::Interrupt).await,
            DaemonResponse::Ok { .. }
        ));
        let st = status_of(&daemon).await;
        assert_eq!(st.voice_state, VoiceSessionState::Listening);

        let app = crate::http::router(Arc::clone(&daemon));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();

        // Raw 16 kHz s16le PCM -> 100 ms = 1600 samples = 3200 bytes.
        let pcm = vec![0u8; 3200];
        let resp = client
            .post(format!("http://{addr}/v1/audio/transcriptions"))
            .header("content-type", "audio/pcm")
            .body(pcm)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let text = resp.text().await.unwrap();
        let body: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert!(
            body["text"].as_str().unwrap_or_default().contains("100ms"),
            "body: {body}"
        );

        let ev_resp = client
            .get(format!("http://{addr}/v1/voice/events"))
            .send()
            .await
            .unwrap();
        assert_eq!(ev_resp.status(), StatusCode::OK);
        let ev_text = ev_resp.text().await.unwrap();
        let ev_body: serde_json::Value = serde_json::from_str(&ev_text).unwrap();
        assert_eq!(ev_body["voice_state"], "idle");
        srv.abort();
    }

    #[tokio::test]
    async fn synthetic_voice_loop_vad_stt_tts_and_barge_in() {
        use pex_audio::{EnergyVad, VadConfig, VadEvent, VoiceActivityDetector};

        // 1. Segment a synthetic user utterance with EnergyVad.
        let cfg = VadConfig {
            frame_ms: 20,
            start_frames: 2,
            hangover_ms: 40,
            pre_roll_ms: 40,
            min_utterance_ms: 40,
            ..VadConfig::default()
        };
        let n = cfg.frame_samples();
        let mut vad = EnergyVad::new(cfg);
        let speech_frame: Vec<f32> = (0..n)
            .map(|i| 0.35 * (std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0).sin())
            .collect();
        let silence = vec![0.0f32; n];
        let mut utterance = None;
        for frame in [
            &silence,
            &speech_frame,
            &speech_frame,
            &speech_frame,
            &silence,
            &silence,
        ] {
            if let VadEvent::SpeechEnd(samples) = vad.process_frame(frame, 0.0) {
                utterance = Some(samples);
            }
        }
        let utterance = utterance.expect("VAD must emit SpeechEnd for synthetic utterance");
        assert!(utterance.len() >= 4 * n);

        // 2. Transcribe via daemon STT path (--test-synth mode).
        let daemon = daemon();
        let (transcript, lang, duration_ms) = daemon
            .transcribe_pcm(16_000, &utterance, None)
            .await
            .unwrap();
        assert!(transcript.contains("test transcript"), "{transcript}");
        assert_eq!(lang.as_deref(), Some("en"));
        assert!(duration_ms >= 80);

        // 3. Speak agent reply, then barge-in with Interrupt.
        let speak_resp = daemon
            .handle_request(DaemonRequest::Speak {
                text: "Here is a longer reply so we can interrupt it cleanly mid-utterance.".into(),
                model_id: Some("kokoro-82m-int8".into()),
                voice: Some("af_heart".into()),
                speed: Some(1.0),
                app_id: Some("voice-loop-test".into()),
                coalesce: false,
                start_chunk: None,
            })
            .await;
        assert!(
            matches!(speak_resp, DaemonResponse::Ok { .. }),
            "speak failed: {speak_resp:?}"
        );

        let interrupt_resp = daemon.handle_request(DaemonRequest::Interrupt).await;
        assert!(matches!(interrupt_resp, DaemonResponse::Ok { .. }));
        let st = status_of(&daemon).await;
        assert_eq!(st.voice_state, VoiceSessionState::Listening);
        assert_eq!(st.playback_state, "idle");
        assert_eq!(st.total_chunks, 0);
        assert!((daemon.audio.gain() - 1.0).abs() < 1e-4);
    }

    #[tokio::test]
    async fn listen_mute_and_failed_recording_pruning() {
        let daemon = daemon();
        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::SetMicMuted { muted: true })
                .await,
            DaemonResponse::Ok { .. }
        ));
        assert!(status_of(&daemon).await.mic_muted);
        let muted_resp = daemon
            .handle_request(DaemonRequest::Listen {
                timeout_ms: Some(1_000),
                language: None,
            })
            .await;
        assert!(matches!(muted_resp, DaemonResponse::Error { .. }));

        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::SetMicMuted { muted: false })
                .await,
            DaemonResponse::Ok { .. }
        ));
        let ok_resp = daemon
            .handle_request(DaemonRequest::Listen {
                timeout_ms: Some(1_000),
                language: Some("en".into()),
            })
            .await;
        assert!(matches!(ok_resp, DaemonResponse::Transcript { .. }));

        let tmp = std::env::temp_dir().join(format!("pex-prune-test-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        for i in 0..25u32 {
            let p = tmp.join(format!("f-{i:02}.wav"));
            std::fs::write(&p, b"wav").unwrap();
        }
        prune_failed_recordings(&tmp, 20);
        let left = std::fs::read_dir(&tmp).unwrap().count();
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(left, 20);
    }

    #[tokio::test]
    async fn http_transcriptions_accepts_over_2mib_and_rejects_over_16mib_as_json() {
        use axum::http::StatusCode;
        let daemon = daemon();
        let app = crate::http::router(Arc::clone(&daemon));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();

        // 3 MiB exceeds Axum's default 2 MiB body limit but fits within our 16 MiB cap.
        let pcm_3m = vec![0u8; 3 * 1024 * 1024];
        let resp = client
            .post(format!("http://{addr}/v1/audio/transcriptions"))
            .header("content-type", "audio/pcm")
            .body(pcm_3m)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // 16 MiB + 2 bytes must return OpenAI-formatted JSON 413.
        let pcm_too_big = vec![0u8; 16 * 1024 * 1024 + 2];
        let resp = client
            .post(format!("http://{addr}/v1/audio/transcriptions"))
            .header("content-type", "audio/pcm")
            .body(pcm_too_big)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let text = resp.text().await.unwrap();
        let body: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(body["error"]["code"], "audio_too_large");

        srv.abort();
    }

    #[test]
    fn decode_wav_sanitizes_non_finite_float_samples() {
        let mut cursor = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
        for s in [0.5f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.25] {
            writer.write_sample(s).unwrap();
        }
        writer.finalize().unwrap();
        let (rate, samples) = crate::http::decode_wav_to_mono_f32(&cursor.into_inner()).unwrap();
        assert_eq!(rate, 16_000);
        assert_eq!(samples, vec![0.5, 0.0, 0.0, 0.0, -0.25]);
    }

    #[cfg(unix)]
    #[test]
    fn ensure_private_socket_dir_enforces_mode_and_rejects_symlinks() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let base = std::env::temp_dir().join(format!("pex-sockdir-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let real = base.join("real");
        std::fs::create_dir(&real).unwrap();
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o755)).unwrap();
        ensure_private_socket_dir(&real).unwrap();
        assert_eq!(
            std::fs::symlink_metadata(&real).unwrap().mode() & 0o777,
            0o700
        );

        let link = base.join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let err = ensure_private_socket_dir(&link).unwrap_err();
        assert!(err.to_string().contains("symlink"), "{err}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn resolve_dictation_overrides_prefers_request_then_app_rule_then_config() {
        let cfg = PexConfig {
            dictation_inject_mode: DictationInjectMode::Auto,
            dictation_auto_submit: false,
            dictation_trailing_space: true,
            dictation_restore_clipboard: true,
            ..Default::default()
        };
        let rules = RulesConfig {
            pronunciations: vec![],
            app_rules: vec![pex_text::AppRule {
                app_id_contains: "kitty".into(),
                model_id: None,
                voice: None,
                speed: None,
                code_block_mode: None,
                strip_markdown: None,
                inject_mode: Some("clipboard".into()),
                paste_shortcut: Some("ctrl+shift+v".into()),
                auto_submit: Some(true),
                trailing_space: Some(false),
                spoken_mode: None,
            }],
        };

        // Explicit per-call request flags override AppRule (while keeping rule paste_shortcut).
        let kitty_explicit = resolve_dictation_overrides(
            &cfg,
            &rules,
            Some("org.kovidgoyal.kitty"),
            Some(DictationInjectMode::Wtype),
            Some(false),
            Some(true),
        );
        assert_eq!(kitty_explicit.preference, InjectPreference::Wtype);
        assert_eq!(kitty_explicit.shortcut, Some(PasteShortcut::CtrlShiftV));
        assert!(!kitty_explicit.submit);
        assert!(kitty_explicit.trailing_space);

        // When request omits overrides, matching AppRule overrides config defaults.
        let kitty_rule = resolve_dictation_overrides(
            &cfg,
            &rules,
            Some("org.kovidgoyal.kitty"),
            None,
            None,
            None,
        );
        assert_eq!(kitty_rule.preference, InjectPreference::Clipboard);
        assert_eq!(kitty_rule.shortcut, Some(PasteShortcut::CtrlShiftV));
        assert!(kitty_rule.submit);
        assert!(!kitty_rule.trailing_space);

        // Non-matching app falls back to request override, then config.
        let editor = resolve_dictation_overrides(
            &cfg,
            &rules,
            Some("firefox"),
            Some(DictationInjectMode::ClipboardOnly),
            None,
            None,
        );
        assert_eq!(editor.preference, InjectPreference::ClipboardOnly);
        assert_eq!(editor.shortcut, None);
        assert!(!editor.submit);
        assert!(editor.trailing_space);
    }

    #[tokio::test]
    async fn start_ptt_replaces_stale_finished_session_and_blocks_concurrent_dictate() {
        let daemon = daemon();
        let stop = Arc::new(AtomicBool::new(true));
        let notify = Arc::new(Notify::new());
        let finished_handle = tokio::spawn(async { Err(PexError::Audio("timed out".into())) });
        // Ensure handle reports is_finished().
        while !finished_handle.is_finished() {
            tokio::task::yield_now().await;
        }
        *daemon.ptt_session.lock().await = Some(PttSession {
            stop,
            notify,
            submit: None,
            inject_mode: None,
            trailing_space: None,
            app_id: None,
            handle: finished_handle,
        });

        // A stale finished PTT session must not block starting a new one.
        let start = daemon
            .handle_request(DaemonRequest::StartPtt {
                language: Some("en".into()),
                submit: None,
                inject_mode: Some(DictationInjectMode::ClipboardOnly),
                trailing_space: None,
                app_id: Some("kitty".into()),
            })
            .await;
        assert!(matches!(start, DaemonResponse::Ok { .. }), "{start:?}");

        // Concurrent Dictate while a live PTT session is running must fail cleanly.
        let dictate = daemon
            .handle_request(DaemonRequest::Dictate {
                timeout_ms: Some(1_000),
                language: None,
                submit: None,
                inject_mode: None,
                trailing_space: None,
                app_id: None,
            })
            .await;
        assert!(
            matches!(dictate, DaemonResponse::Error { ref message } if message.contains("already active")),
            "{dictate:?}"
        );
        let _ = daemon.handle_request(DaemonRequest::StopPtt).await;
    }

    #[tokio::test]
    async fn dictate_empty_and_fallback_status_and_ptt_lifecycle() {
        let daemon = daemon();

        // Empty transcript does not overwrite target app or claim injection.
        let empty = daemon
            .inject_dictation_transcript(
                Ok(("   ".into(), Some("en".into()), 100)),
                Some("kitty".into()),
                None,
                None,
                None,
            )
            .await;
        match empty {
            DaemonResponse::DictationResult {
                text,
                method,
                fallback_clipboard_only,
                ..
            } => {
                assert!(text.is_empty());
                assert_eq!(method, "none");
                assert!(!fallback_clipboard_only);
            }
            other => panic!("expected DictationResult, got {other:?}"),
        }

        // Clipboard-only fallback updates status and emits Injected event.
        let mut rx = daemon.subscribe_events();
        let dictate = daemon
            .handle_request(DaemonRequest::Dictate {
                timeout_ms: Some(1_000),
                language: Some("en".into()),
                submit: Some(true),
                inject_mode: Some(DictationInjectMode::ClipboardOnly),
                trailing_space: Some(false),
                app_id: Some("kitty".into()),
            })
            .await;
        match dictate {
            DaemonResponse::DictationResult {
                target_app,
                method,
                fallback_clipboard_only,
                submitted,
                ..
            } => {
                assert_eq!(target_app.as_deref(), Some("kitty"));
                assert_eq!(method, "clipboard_only");
                assert!(fallback_clipboard_only);
                assert!(!submitted);
            }
            other => panic!("expected DictationResult, got {other:?}"),
        }
        let st = status_of(&daemon).await;
        assert_eq!(st.last_target_app.as_deref(), Some("kitty"));
        assert!(
            st.inject_status
                .as_deref()
                .unwrap_or_default()
                .contains("Copied to clipboard"),
            "{:?}",
            st.inject_status
        );
        let mut saw_injected = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(
                ev,
                VoiceEvent::Injected {
                    fallback_clipboard_only: true,
                    ..
                }
            ) {
                saw_injected = true;
            }
        }
        assert!(saw_injected, "expected VoiceEvent::Injected");

        // StopPtt when idle errors cleanly.
        assert!(matches!(
            daemon.handle_request(DaemonRequest::StopPtt).await,
            DaemonResponse::Error { .. }
        ));

        // StartPtt -> double StartPtt error -> StopPtt completes cleanly.
        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::StartPtt {
                    language: Some("en".into()),
                    submit: None,
                    inject_mode: Some(DictationInjectMode::Wtype),
                    trailing_space: None,
                    app_id: Some("alacritty".into()),
                })
                .await,
            DaemonResponse::Ok { .. }
        ));
        assert!(matches!(
            daemon
                .handle_request(DaemonRequest::StartPtt {
                    language: None,
                    submit: None,
                    inject_mode: None,
                    trailing_space: None,
                    app_id: None,
                })
                .await,
            DaemonResponse::Error { .. }
        ));
        let stop_res = daemon.handle_request(DaemonRequest::StopPtt).await;
        assert!(
            matches!(
                stop_res,
                DaemonResponse::DictationResult {
                    target_app: Some(ref app),
                    ..
                } if app == "alacritty"
            ),
            "{stop_res:?}"
        );
        assert_eq!(
            status_of(&daemon).await.voice_state,
            VoiceSessionState::Idle
        );
    }

    #[tokio::test]
    async fn http_voice_events_forwards_partial_and_injected_events() {
        use axum::http::StatusCode;
        let daemon = daemon();
        let app = crate::http::router(Arc::clone(&daemon));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();

        let daemon_emit = Arc::clone(&daemon);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            daemon_emit
                .set_partial_transcript(Some("hello world".into()))
                .await;
        });
        let resp = client
            .get(format!("http://{addr}/v1/voice/events"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let text = resp.text().await.unwrap();
        let body: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(body["event"]["event"], "partial_transcript");
        assert_eq!(body["event"]["text"], "hello world");
        assert_eq!(body["partial_transcript"], "hello world");

        let daemon_inj = Arc::clone(&daemon);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            let _ = daemon_inj
                .handle_request(DaemonRequest::Dictate {
                    timeout_ms: Some(1_000),
                    language: None,
                    submit: None,
                    inject_mode: Some(DictationInjectMode::ClipboardOnly),
                    trailing_space: None,
                    app_id: Some("kitty".into()),
                })
                .await;
        });
        let resp2 = client
            .get(format!("http://{addr}/v1/voice/events"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp2.status(), StatusCode::OK);
        let text2 = resp2.text().await.unwrap();
        let body2: serde_json::Value = serde_json::from_str(&text2).unwrap();
        assert_eq!(body2["event"]["event"], "state_changed");
        srv.abort();
    }

    #[tokio::test]
    async fn dictation_commands_fillers_dictionary_and_partial_clear() {
        let mut cfg = PexConfig {
            idle_unload_secs: 60,
            dictation_voice_commands: true,
            dictation_strip_fillers: true,
            ..Default::default()
        };
        cfg.dictation_dictionary
            .insert("kube control".into(), "kubectl".into());
        let daemon = PexDaemon::new(cfg, test_hardware(), true, true);

        // Seed partial transcript; completion must clear it.
        daemon
            .set_partial_transcript(Some("in progress".into()))
            .await;
        assert_eq!(
            status_of(&daemon).await.partial_transcript.as_deref(),
            Some("in progress")
        );

        // Cancel voice command skips paste/clipboard and marks status cancelled.
        let cancel_res = daemon
            .inject_dictation_transcript(
                Ok(("um hello cancel dictation".into(), Some("en".into()), 250)),
                Some("kitty".into()),
                None,
                None,
                None,
            )
            .await;
        match cancel_res {
            DaemonResponse::DictationResult {
                text,
                method,
                submitted,
                fallback_clipboard_only,
                ..
            } => {
                assert!(text.is_empty());
                assert_eq!(method, "cancelled");
                assert!(!submitted);
                assert!(!fallback_clipboard_only);
            }
            other => panic!("expected cancelled DictationResult, got {other:?}"),
        }
        let st = status_of(&daemon).await;
        assert_eq!(st.inject_status.as_deref(), Some("Dictation cancelled"));
        assert_eq!(st.partial_transcript, None);

        // Filler-only transcript is treated cleanly as empty.
        let filler_only = daemon
            .inject_dictation_transcript(
                Ok(("um uh er".into(), Some("en".into()), 150)),
                Some("kitty".into()),
                None,
                None,
                None,
            )
            .await;
        assert!(matches!(
            filler_only,
            DaemonResponse::DictationResult { ref text, ref method, .. }
            if text.is_empty() && method == "none"
        ));

        // Dictionary replacement + trailing submit voice command.
        let submit_res = daemon
            .inject_dictation_transcript(
                Ok((
                    "um run kube control get pods send it".into(),
                    Some("en".into()),
                    400,
                )),
                Some("kitty".into()),
                None,
                Some(false),
                None,
            )
            .await;
        match submit_res {
            DaemonResponse::DictationResult {
                text,
                submitted,
                method,
                ..
            } => {
                assert_eq!(text, "run kubectl get pods");
                assert!(submitted);
                assert_eq!(method, "wtype");
            }
            other => panic!("expected submit DictationResult, got {other:?}"),
        }
    }

    #[test]
    fn resolve_agent_profile_matches_id_and_normalized_label() {
        let mut cfg = PexConfig::default();
        cfg.agent_profiles.insert(
            "claude".into(),
            AgentProfile {
                voice: Some("bm_george".into()),
                speed: Some(1.15),
                model: Some("kokoro-82m-int8".into()),
                spoken_mode: Some(pex_core::config::SpokenMode::Summary),
                announce_prefix: Some(true),
            },
        );
        cfg.agent_profiles.insert(
            "t3code".into(),
            AgentProfile {
                voice: Some("af_heart".into()),
                ..Default::default()
            },
        );
        assert_eq!(
            resolve_agent_profile(&cfg, Some("CLAUDE")).and_then(|p| p.voice.as_deref()),
            Some("bm_george")
        );
        assert_eq!(
            resolve_agent_profile(&cfg, Some("claude-code")).and_then(|p| p.speed),
            Some(1.15)
        );
        assert_eq!(
            resolve_agent_profile(&cfg, Some("t3-code")).and_then(|p| p.voice.as_deref()),
            Some("af_heart")
        );
        assert!(resolve_agent_profile(&cfg, Some("unknown-agent")).is_none());
        assert!(resolve_agent_profile(&cfg, None).is_none());
    }

    #[test]
    fn select_stt_model_skips_unsupported_engines() {
        let mut unsupported = pex_core::catalog::find_model("moonshine-tiny-onnx").unwrap();
        unsupported.id = "unsupported-stt".into();
        unsupported.engine = EngineKind::Piper;
        let supported = pex_core::catalog::find_model("moonshine-tiny-onnx").unwrap();

        let models = vec![unsupported.clone(), supported.clone()];
        assert_eq!(
            select_stt_model(&models, None).map(|m| m.id.as_str()),
            Some("moonshine-tiny-onnx")
        );
        assert_eq!(
            select_stt_model(&models, Some("unsupported-stt")).map(|m| m.id.as_str()),
            Some("moonshine-tiny-onnx")
        );
        assert!(select_stt_model(&[unsupported], None).is_none());
    }
}
