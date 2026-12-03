pub mod http;

use std::{
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};

use pex_audio::{AudioPlayer, AudioSegment, ExportChapter, export_chapters};
use pex_core::{
    PexError, Result,
    catalog::{EngineKind, RuntimeKind, find_model, installed_models},
    chunking::plan_chunks_and_bursts,
    config::PexConfig,
    hardware::{HardwareProfile, LoadFitDecision},
    ipc::{
        DaemonRequest, DaemonResponse, DaemonStatus, WorkerRequest, WorkerResponse,
        le_bytes_to_f32_vec, read_json_frame, read_raw_frame, write_json_frame,
    },
    lifecycle::{ModelBackendLifecycle, ModelLifecycleManager},
    voices::VoiceStore,
};
use pex_text::{
    Chapter, RulesConfig, prepare_speech,
    sandbox::{SpeakHookContext, maybe_run_before_speak},
};
use tokio::{
    io::BufReader,
    net::UnixListener,
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::Mutex,
    task::JoinHandle,
};

struct WorkerHandle {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

/// Owns the native worker process and its length-prefixed protocol streams.
pub struct WorkerProcessBackend {
    config: PexConfig,
    hardware: HardwareProfile,
    test_synth: bool,
    worker: Mutex<Option<WorkerHandle>>,
}

impl WorkerProcessBackend {
    fn new(config: PexConfig, hardware: HardwareProfile, test_synth: bool) -> Self {
        Self {
            config,
            hardware,
            test_synth,
            worker: Mutex::new(None),
        }
    }

    fn worker_path() -> PathBuf {
        if let Some(path) = std::env::var_os("PEX_WORKER_BIN") {
            return PathBuf::from(path);
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(parent) = exe.parent()
        {
            let sibling = parent.join("pex-worker-native");
            if sibling.is_file() {
                return sibling;
            }
        }
        PathBuf::from("pex-worker-native")
    }

    fn map_worker_io(error: std::io::Error) -> PexError {
        PexError::Worker(error.to_string())
    }

    async fn synthesize(&self, text: &str, voice: &str, speed: f32) -> Result<(u32, Vec<f32>)> {
        let profile = VoiceStore::load_or_default()
            .ok()
            .and_then(|store| store.get(voice).cloned());
        let (reference_audio, reference_text) = match profile {
            Some(p) => (
                Some(p.reference_audio.to_string_lossy().into_owned()),
                p.reference_text,
            ),
            None => (None, None),
        };
        let mut worker_guard = self.worker.lock().await;
        let worker = worker_guard
            .as_mut()
            .ok_or_else(|| PexError::Worker("worker is not running".into()))?;
        write_json_frame(
            &mut worker.stdin,
            &WorkerRequest::Synthesize {
                text: text.to_owned(),
                voice: voice.to_owned(),
                speed,
                reference_audio,
                reference_text,
            },
        )
        .await
        .map_err(Self::map_worker_io)?;
        let response: WorkerResponse = read_json_frame(&mut worker.stdout)
            .await
            .map_err(Self::map_worker_io)?
            .ok_or_else(|| PexError::Worker("worker exited while synthesizing".into()))?;
        match response {
            WorkerResponse::AudioChunk {
                sample_rate,
                pcm_f32_le_bytes,
            } => {
                let bytes = read_raw_frame(&mut worker.stdout)
                    .await
                    .map_err(Self::map_worker_io)?
                    .ok_or_else(|| PexError::Worker("worker omitted audio frame".into()))?;
                if bytes.len() != pcm_f32_le_bytes {
                    return Err(PexError::Worker(format!(
                        "worker announced {pcm_f32_le_bytes} audio bytes but sent {}",
                        bytes.len()
                    )));
                }
                Ok((sample_rate, le_bytes_to_f32_vec(&bytes)))
            }
            WorkerResponse::Error { message } => Err(PexError::Worker(message)),
            other => Err(PexError::Worker(format!(
                "unexpected worker response: {other:?}"
            ))),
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
            libc::kill(-(pid as libc::pid_t), signal);
        }
    }
}

#[cfg(not(unix))]
fn signal_process_group(pid: Option<u32>, _signal: i32) {
    let _ = pid;
}

const EMBEDDED_PY_WORKER: &str = include_str!("../../../workers/pex-py-worker/worker.py");

async fn build_python_worker_command(engine: EngineKind) -> Result<Command> {
    let worker_dir = PexConfig::workers_dir();
    tokio::fs::create_dir_all(&worker_dir).await?;
    let script_path = worker_dir.join("worker.py");
    let needs_write = tokio::fs::read_to_string(&script_path)
        .await
        .map(|cur| cur != EMBEDDED_PY_WORKER)
        .unwrap_or(true);
    if needs_write {
        tokio::fs::write(&script_path, EMBEDDED_PY_WORKER).await?;
    }

    let engine_slug = match engine {
        EngineKind::F5Tts => "f5-tts",
        EngineKind::Chatterbox => "chatterbox",
        EngineKind::Qwen3Tts => "qwen3",
        _ => "default",
    };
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
                    self.config.unified_memory_floor_mb,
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
                .stderr(Stdio::null())
                .kill_on_drop(true);
            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                command.as_std_mut().process_group(0);
            }
            let mut child = command.spawn().map_err(Self::map_worker_io)?;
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
            };
            write_json_frame(
                &mut handle.stdin,
                &WorkerRequest::LoadModel {
                    model_id: model_id.to_owned(),
                    model_dir,
                    use_gpu,
                    threads: self
                        .hardware
                        .recommended_cpu_threads(self.config.max_cpu_threads),
                },
            )
            .await
            .map_err(Self::map_worker_io)?;
            let response: WorkerResponse = read_json_frame(&mut handle.stdout)
                .await
                .map_err(Self::map_worker_io)?
                .ok_or_else(|| PexError::Worker("worker exited while loading model".into()))?;
            match response {
                WorkerResponse::Loaded { .. } => {
                    *self.worker.lock().await = Some(handle);
                    Ok(pid)
                }
                WorkerResponse::Error { message } => {
                    let _ = handle.child.start_kill();
                    let _ = handle.child.wait().await;
                    Err(PexError::Worker(message))
                }
                other => {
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
        }
    }
}

struct ActiveSpeech {
    handle: JoinHandle<()>,
}

pub struct PexDaemon {
    config: PexConfig,
    active_speed: Mutex<f32>,
    audio: AudioPlayer,
    lifecycle: Arc<ModelLifecycleManager<WorkerProcessBackend>>,
    worker: Arc<WorkerProcessBackend>,
    speech: Mutex<Option<ActiveSpeech>>,
}

impl PexDaemon {
    pub fn new(
        config: PexConfig,
        hardware: HardwareProfile,
        headless_audio: bool,
        test_synth: bool,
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
        Arc::new(Self {
            config,
            active_speed: Mutex::new(default_speed),
            audio,
            lifecycle,
            worker,
            speech: Mutex::new(None),
        })
    }

    async fn cancel_speech(&self) {
        if let Some(active) = self.speech.lock().await.take() {
            active.handle.abort();
        }
        self.audio.stop().await;
    }

    fn status_rss_mb() -> u64 {
        let Ok(statm) = std::fs::read_to_string("/proc/self/statm") else {
            return 0;
        };
        let Some(resident_pages) = statm
            .split_whitespace()
            .nth(1)
            .and_then(|v| v.parse::<u64>().ok())
        else {
            return 0;
        };
        #[cfg(target_os = "linux")]
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        #[cfg(not(target_os = "linux"))]
        let page_size = 4096;
        if page_size <= 0 {
            return 0;
        }
        resident_pages.saturating_mul(page_size as u64) / (1024 * 1024)
    }

    fn effective_config(&self) -> PexConfig {
        if self.worker.test_synth || std::env::var("PEX_WORKER_TEST_SYNTH").as_deref() == Ok("1") {
            self.config.clone()
        } else {
            PexConfig::load_or_default().unwrap_or_else(|_| self.config.clone())
        }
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
        &self,
        text: String,
        model_id: Option<String>,
        voice: Option<String>,
        speed: Option<f32>,
        app_id: Option<String>,
    ) -> Result<()> {
        self.cancel_speech().await;
        let config = self.effective_config();
        let rules = RulesConfig::load_or_default().unwrap_or_default();
        let prepared = prepare_speech(&text, app_id.as_deref(), &config.hygiene, &rules);
        let base_model = self
            .choose_model(&config, model_id.or(prepared.model_id))
            .await;
        let base_voice = voice
            .or(prepared.voice)
            .unwrap_or_else(|| config.default_voice.clone());
        let active_speed = *self.active_speed.lock().await;
        let base_speed = speed.or(prepared.speed).unwrap_or(active_speed);
        let hook = maybe_run_before_speak(
            &prepared.cleaned_text,
            &SpeakHookContext {
                app_id,
                source: "daemon".into(),
                voice: base_voice.clone(),
                model_id: base_model.clone(),
                speed: base_speed,
            },
        )?;
        if hook.skip {
            return Ok(());
        }
        let cleaned = hook.text;
        let model_id = hook.model_id.unwrap_or(base_model);
        let voice = hook.voice.unwrap_or(base_voice);
        let speed = hook.speed.unwrap_or(base_speed);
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
        let plan = plan_chunks_and_bursts(
            &cleaned,
            config.burst_short_max_chars,
            config.burst_long_window_chars,
        );
        if plan.windows.is_empty() {
            return Ok(());
        }
        let lifecycle = Arc::clone(&self.lifecycle);
        let worker = Arc::clone(&self.worker);
        let audio = self.audio.clone();
        let task = tokio::spawn(async move {
            let mut first_chunk = true;
            let mut startup_buffer = Vec::new();
            let mut startup_seconds = 0.0;
            for window in plan.windows {
                let lease = match lifecycle.acquire_lease(&model_id).await {
                    Ok(lease) => lease,
                    Err(error) => {
                        if first_chunk && !startup_buffer.is_empty() {
                            let _ = audio
                                .enqueue_segments(std::mem::take(&mut startup_buffer), true)
                                .await;
                        }
                        tracing::error!("speech model acquisition failed: {error}");
                        return;
                    }
                };
                for chunk in window {
                    let (sample_rate, samples) =
                        match worker.synthesize(&chunk.text, &voice, speed).await {
                            Ok(audio) => audio,
                            Err(error) => {
                                if first_chunk && !startup_buffer.is_empty() {
                                    let _ = audio
                                        .enqueue_segments(std::mem::take(&mut startup_buffer), true)
                                        .await;
                                }
                                tracing::error!("speech synthesis failed: {error}");
                                return;
                            }
                        };
                    let segment = AudioSegment {
                        paragraph_index: chunk.paragraph_index,
                        sample_rate,
                        samples,
                    };
                    if first_chunk {
                        startup_seconds +=
                            segment.samples.len() as f64 / f64::from(segment.sample_rate.max(1));
                        startup_buffer.push(segment);
                        if startup_seconds < 6.0 {
                            continue;
                        }
                        if let Err(error) = audio
                            .enqueue_segments(std::mem::take(&mut startup_buffer), true)
                            .await
                        {
                            tracing::error!("audio enqueue failed: {error}");
                            return;
                        }
                        first_chunk = false;
                        continue;
                    }
                    if let Err(error) = audio.enqueue_segments(vec![segment], false).await {
                        tracing::error!("audio enqueue failed: {error}");
                        return;
                    }
                }
                drop(lease);
            }
            if first_chunk && !startup_buffer.is_empty() {
                if let Err(error) = audio.enqueue_segments(startup_buffer, true).await {
                    tracing::error!("audio enqueue failed: {error}");
                }
            }
        });
        *self.speech.lock().await = Some(ActiveSpeech { handle: task });
        Ok(())
    }

    pub async fn handle_request(self: &Arc<Self>, req: DaemonRequest) -> DaemonResponse {
        match req {
            DaemonRequest::Speak {
                text,
                model_id,
                voice,
                speed,
                app_id,
                coalesce: _,
            } => match self.speak(text, model_id, voice, speed, app_id).await {
                Ok(()) => DaemonResponse::Ok {
                    message: "speech queued".into(),
                },
                Err(error) => DaemonResponse::Error {
                    message: error.to_string(),
                },
            },
            DaemonRequest::Duck => {
                self.audio.pause().await;
                DaemonResponse::Ok {
                    message: "ducked".into(),
                }
            }
            DaemonRequest::Pause => {
                self.audio.pause().await;
                DaemonResponse::Ok {
                    message: "paused".into(),
                }
            }
            DaemonRequest::Resume => match self.audio.resume().await {
                Ok(()) => DaemonResponse::Ok {
                    message: "resumed".into(),
                },
                Err(error) => DaemonResponse::Error {
                    message: error.to_string(),
                },
            },
            DaemonRequest::Stop => {
                self.cancel_speech().await;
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
                self.cancel_speech().await;
                match self.lifecycle.force_unload().await {
                    Ok(()) => DaemonResponse::Ok {
                        message: "model unloaded".into(),
                    },
                    Err(error) => DaemonResponse::Error {
                        message: error.to_string(),
                    },
                }
            }
            DaemonRequest::Status => {
                let lifecycle = self.lifecycle.snapshot().await;
                let audio = self.audio.snapshot().await;
                DaemonResponse::Status(DaemonStatus {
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
                })
            }
            DaemonRequest::ShutdownDaemon => {
                self.cancel_speech().await;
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
        let chapters = vec![Chapter {
            title: "Document".to_string(),
            text: text.to_string(),
        }];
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
        let config = self.effective_config();
        let rules = RulesConfig::load_or_default().unwrap_or_default();
        let prepared = prepare_speech(text, None, &config.hygiene, &rules);
        let chosen_model = self
            .choose_model(&config, model_id.or(prepared.model_id))
            .await;
        let chosen_voice = voice
            .or(prepared.voice)
            .unwrap_or_else(|| config.default_voice.clone());
        let chosen_speed = speed.or(prepared.speed).unwrap_or(config.default_speed);
        let plan = plan_chunks_and_bursts(
            &prepared.cleaned_text,
            config.burst_short_max_chars,
            config.burst_long_window_chars,
        );
        let mut samples = Vec::new();
        let mut sample_rate = 24_000;
        for window in plan.windows {
            let _lease = self.lifecycle.acquire_lease(&chosen_model).await?;
            for chunk in window {
                let (rate, chunk_pcm) = self
                    .worker
                    .synthesize(&chunk.text, &chosen_voice, chosen_speed)
                    .await?;
                sample_rate = rate;
                samples.extend(chunk_pcm);
            }
        }
        Ok((sample_rate, samples))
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
        let mut export_list = Vec::with_capacity(chapters.len());
        let mut sample_rate = 24_000;
        for chapter in chapters {
            let (rate, ch_samples) = self
                .synthesize_buffer(&chapter.text, model_id.clone(), voice.clone(), speed)
                .await?;
            sample_rate = rate;
            export_list.push(ExportChapter {
                title: chapter.title.clone(),
                samples: ch_samples,
            });
        }
        export_chapters(out_path, sample_rate, &export_list, book_title)
    }

    pub async fn serve_unix_socket(self: Arc<Self>, socket_path: &Path) -> Result<()> {
        if let Some(parent) = socket_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        if socket_path.exists() {
            tokio::fs::remove_file(socket_path).await?;
        }
        let listener = UnixListener::bind(socket_path)?;
        let mpris_socket = socket_path.to_path_buf();
        tokio::spawn(async move {
            if let Err(err) = pex_platform::mpris::serve_mpris_at(&mpris_socket).await {
                tracing::debug!("MPRIS2 disabled: {err}");
            }
        });
        loop {
            let (mut stream, _) = listener.accept().await?;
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
                    let response = daemon.handle_request(request).await;
                    if write_json_frame(&mut stream, &response).await.is_err() {
                        break;
                    }
                }
            });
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
        let mut config = PexConfig::default();
        config.idle_unload_secs = 60;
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
}
