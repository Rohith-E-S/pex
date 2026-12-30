#[cfg(feature = "onnx")]
mod fbank;
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
mod g2p;
#[cfg(feature = "onnx")]
mod stt;
#[cfg_attr(not(feature = "onnx"), allow(dead_code))]
mod tokenizer;

use pex_core::ipc::{
    MAX_FRAME_BYTES, WorkerRequest, WorkerResponse, f32_slice_to_le_bytes,
    le_bytes_to_f32_vec_checked, read_json_frame, read_raw_frame, write_json_frame,
    write_raw_frame,
};
use std::io;
#[cfg(feature = "onnx")]
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::io::{AsyncWrite, AsyncWriteExt, stdin, stdout};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Engine {
    Kokoro,
    Piper,
    WhisperOnnx,
    MoonshineOnnx,
    ParakeetOnnx,
    SenseVoiceOnnx,
    ParaformerOnnx,
    DolphinOnnx,
    OmnilingualOnnx,
    CohereOnnx,
    SileroVad,
}

#[derive(Debug)]
enum Backend {
    Test,
    #[cfg(feature = "onnx")]
    Onnx(Box<OnnxBackend>),
    #[cfg(feature = "onnx")]
    Moonshine(Box<MoonshineBackend>),
    #[cfg(feature = "onnx")]
    SherpaCtc(Box<SherpaCtcBackend>),
    #[cfg(feature = "onnx")]
    Whisper(Box<WhisperBackend>),
    #[cfg(feature = "parakeet")]
    Parakeet(Box<ParakeetBackend>),
    #[cfg(feature = "parakeet")]
    Cohere(Box<CohereBackend>),
    #[cfg(feature = "onnx")]
    SileroVad(Box<SileroVadBackend>),
}

#[cfg(feature = "onnx")]
#[derive(Debug)]
struct MoonshineBackend {
    _environment: ort::environment::Environment,
    stt: stt::MoonshineStt,
}

#[cfg(feature = "onnx")]
#[derive(Debug)]
struct SherpaCtcBackend {
    _environment: ort::environment::Environment,
    stt: stt::SherpaCtcStt,
}

#[cfg(feature = "onnx")]
#[derive(Debug)]
struct WhisperBackend {
    _environment: ort::environment::Environment,
    stt: stt::WhisperOnnxStt,
}

#[cfg(feature = "parakeet")]
#[derive(Debug)]
struct ParakeetBackend {
    _environment: ort::environment::Environment,
    stt: stt::ParakeetStt,
}

#[cfg(feature = "parakeet")]
#[derive(Debug)]
struct CohereBackend {
    _environment: ort::environment::Environment,
    stt: stt::CohereStt,
}

#[cfg(feature = "onnx")]
#[derive(Debug)]
struct SileroVadBackend {
    _environment: ort::environment::Environment,
    vad: stt::SileroVadOnnx,
}

#[derive(Debug)]
struct LoadedModel {
    id: String,
    #[cfg_attr(not(feature = "onnx"), allow(dead_code))]
    engine: Engine,
    sample_rate: u32,
    backend: Backend,
}

#[cfg(feature = "onnx")]
#[derive(Debug)]
struct OnnxBackend {
    _environment: ort::environment::Environment,
    session: ort::session::Session,
    /// What actually got used, e.g. "onnx-cpu", "onnx-cuda", or
    /// "onnx-cpu (cuda requested, unavailable: ...)".
    backend_label: String,
    voice_path: Option<PathBuf>,
    /// Decoded Kokoro voice tensors keyed by resolved path, so repeated
    /// chunks with the same voice do not re-read and re-convert the .bin.
    voice_cache: std::collections::HashMap<PathBuf, std::sync::Arc<Vec<f32>>>,
    piper_config: Option<serde_json::Value>,
    g2p: g2p::G2pBridge,
}

fn engine_for_id(model_id: &str) -> Result<Engine, String> {
    if model_id.starts_with("kokoro-") {
        Ok(Engine::Kokoro)
    } else if model_id.starts_with("piper-") {
        Ok(Engine::Piper)
    } else if model_id.starts_with("whisper-") {
        Ok(Engine::WhisperOnnx)
    } else if model_id.starts_with("moonshine-") {
        Ok(Engine::MoonshineOnnx)
    } else if model_id.starts_with("parakeet-") {
        Ok(Engine::ParakeetOnnx)
    } else if model_id.starts_with("sensevoice-") {
        Ok(Engine::SenseVoiceOnnx)
    } else if model_id.starts_with("paraformer-") {
        Ok(Engine::ParaformerOnnx)
    } else if model_id.starts_with("dolphin-") {
        Ok(Engine::DolphinOnnx)
    } else if model_id.starts_with("omnilingual-") {
        Ok(Engine::OmnilingualOnnx)
    } else if model_id.starts_with("cohere-") {
        Ok(Engine::CohereOnnx)
    } else if model_id.starts_with("silero-vad") {
        Ok(Engine::SileroVad)
    } else {
        Err(format!(
            "Unsupported native model id '{model_id}'; expected kokoro-*, piper-*, moonshine-*, parakeet-*, sensevoice-*, paraformer-*, dolphin-*, omnilingual-*, cohere-*, whisper-*, or silero-vad*"
        ))
    }
}

fn sample_rate(engine: Engine) -> u32 {
    match engine {
        Engine::Kokoro => 24_000,
        Engine::Piper => 22_050,
        Engine::WhisperOnnx
        | Engine::MoonshineOnnx
        | Engine::ParakeetOnnx
        | Engine::SenseVoiceOnnx
        | Engine::ParaformerOnnx
        | Engine::DolphinOnnx
        | Engine::OmnilingualOnnx
        | Engine::CohereOnnx
        | Engine::SileroVad => 16_000,
    }
}

fn test_mode(model_dir: &str) -> bool {
    model_dir == "__test__"
        || std::env::var("PEX_WORKER_TEST_SYNTH").is_ok_and(|value| value == "1")
}

fn load_model(
    model_id: String,
    model_dir: String,
    use_gpu: bool,
    threads: usize,
) -> Result<LoadedModel, String> {
    let engine = engine_for_id(&model_id)?;
    let rate = sample_rate(engine);
    if test_mode(&model_dir) {
        return Ok(LoadedModel {
            id: model_id,
            engine,
            sample_rate: rate,
            backend: Backend::Test,
        });
    }
    #[cfg(feature = "onnx")]
    {
        let dir = Path::new(&model_dir);
        if !dir.is_dir() {
            return Err(format!("Model directory does not exist: {}", dir.display()));
        }
        match engine {
            Engine::MoonshineOnnx => {
                let environment = ort::init()
                    .build()
                    .map_err(|e| format!("Cannot create ONNX environment: {e}"))?;
                let stt = stt::MoonshineStt::load(&environment, &model_id, dir, threads)?;
                return Ok(LoadedModel {
                    id: model_id,
                    engine,
                    sample_rate: 16_000,
                    backend: Backend::Moonshine(Box::new(MoonshineBackend {
                        _environment: environment,
                        stt,
                    })),
                });
            }
            #[cfg(feature = "parakeet")]
            Engine::ParakeetOnnx => {
                let environment = ort::init()
                    .build()
                    .map_err(|e| format!("Cannot create ONNX environment: {e}"))?;
                let stt = stt::ParakeetStt::load(&environment, dir, threads)?;
                return Ok(LoadedModel {
                    id: model_id,
                    engine,
                    sample_rate: 16_000,
                    backend: Backend::Parakeet(Box::new(ParakeetBackend {
                        _environment: environment,
                        stt,
                    })),
                });
            }
            #[cfg(feature = "parakeet")]
            Engine::CohereOnnx => {
                let environment = ort::init()
                    .build()
                    .map_err(|e| format!("Cannot create ONNX environment: {e}"))?;
                let stt = stt::CohereStt::load(&environment, dir, threads)?;
                return Ok(LoadedModel {
                    id: model_id,
                    engine,
                    sample_rate: 16_000,
                    backend: Backend::Cohere(Box::new(CohereBackend {
                        _environment: environment,
                        stt,
                    })),
                });
            }
            Engine::SileroVad => {
                let model_path = ["silero_vad.onnx", "model.onnx"]
                    .into_iter()
                    .map(|f| dir.join(f))
                    .find(|p| p.is_file())
                    .ok_or_else(|| {
                        format!(
                            "Silero VAD model missing in {} (expected silero_vad.onnx)",
                            dir.display()
                        )
                    })?;
                let environment = ort::init()
                    .build()
                    .map_err(|e| format!("Cannot create ONNX environment: {e}"))?;
                let vad = stt::SileroVadOnnx::load(&environment, &model_path, threads)?;
                return Ok(LoadedModel {
                    id: model_id,
                    engine,
                    sample_rate: 16_000,
                    backend: Backend::SileroVad(Box::new(SileroVadBackend {
                        _environment: environment,
                        vad,
                    })),
                });
            }
            #[cfg(not(feature = "parakeet"))]
            Engine::ParakeetOnnx | Engine::CohereOnnx => {
                return Err(format!(
                    "STT model '{model_id}' requires rebuilding pex-worker-native with `--features parakeet`"
                ));
            }
            Engine::SenseVoiceOnnx
            | Engine::ParaformerOnnx
            | Engine::DolphinOnnx
            | Engine::OmnilingualOnnx => {
                let environment = ort::init()
                    .build()
                    .map_err(|e| format!("Cannot create ONNX environment: {e}"))?;
                let use_lfr = matches!(engine, Engine::SenseVoiceOnnx | Engine::ParaformerOnnx);
                let stt = stt::SherpaCtcStt::load(&environment, &model_id, dir, threads, use_lfr)?;
                return Ok(LoadedModel {
                    id: model_id,
                    engine,
                    sample_rate: 16_000,
                    backend: Backend::SherpaCtc(Box::new(SherpaCtcBackend {
                        _environment: environment,
                        stt,
                    })),
                });
            }
            Engine::WhisperOnnx => {
                let environment = ort::init()
                    .build()
                    .map_err(|e| format!("Cannot create ONNX environment: {e}"))?;
                let stt = stt::WhisperOnnxStt::load(&environment, &model_id, dir, threads)?;
                return Ok(LoadedModel {
                    id: model_id,
                    engine,
                    sample_rate: 16_000,
                    backend: Backend::Whisper(Box::new(WhisperBackend {
                        _environment: environment,
                        stt,
                    })),
                });
            }
            Engine::Kokoro | Engine::Piper => {}
        }
        let (backend, resolved_rate) = load_onnx(&model_id, engine, dir, use_gpu, threads)?;
        Ok(LoadedModel {
            id: model_id,
            engine,
            sample_rate: resolved_rate.unwrap_or(rate),
            backend: Backend::Onnx(Box::new(backend)),
        })
    }
    #[cfg(not(feature = "onnx"))]
    {
        let _ = (use_gpu, threads);
        Err(format!(
            "Model '{model_id}' requires the worker's 'onnx' feature; rebuild with --features onnx"
        ))
    }
}

#[cfg(feature = "onnx")]
fn load_onnx(
    model_id: &str,
    engine: Engine,
    dir: &Path,
    use_gpu: bool,
    threads: usize,
) -> Result<(OnnxBackend, Option<u32>), String> {
    if !dir.is_dir() {
        return Err(format!("Model directory does not exist: {}", dir.display()));
    }
    // Validate model/voice/config files BEFORE spawning the Python G2P helper.
    let (model_path, voice_path, piper_config, resolved_rate) = match engine {
        Engine::Kokoro => {
            let preferred: &[&str] = if model_id.contains("int8") {
                &["model_quantized.onnx", "model_fp16.onnx", "model.onnx"]
            } else if model_id.contains("fp16") {
                &["model_fp16.onnx", "model.onnx", "model_quantized.onnx"]
            } else {
                &["model.onnx", "model_fp16.onnx", "model_quantized.onnx"]
            };
            let model = preferred
                .iter()
                .map(|name| dir.join(name))
                .find(|p| p.is_file())
                .ok_or_else(|| {
                    format!(
                        "Kokoro model missing: expected model.onnx, model_fp16.onnx, or model_quantized.onnx in {}",
                        dir.display()
                    )
                })?;
            let voice = [dir.join("voices/af_heart.bin"), dir.join("af_heart.bin")]
                .into_iter()
                .find(|p| p.is_file())
                .or_else(|| {
                    let mut bins: Vec<PathBuf> = std::fs::read_dir(dir.join("voices"))
                        .ok()?
                        .filter_map(Result::ok)
                        .map(|e| e.path())
                        .filter(|p| p.extension().is_some_and(|e| e == "bin"))
                        .collect();
                    bins.sort();
                    bins.into_iter().next()
                })
                .ok_or_else(|| {
                    format!(
                        "Kokoro voice file missing: expected voices/*.bin in {}",
                        dir.display()
                    )
                })?;
            (model, Some(voice), None, Some(24_000))
        }
        Engine::Piper => {
            let mut onnx_files: Vec<PathBuf> = std::fs::read_dir(dir)
                .map_err(|e| format!("Cannot read model directory {}: {e}", dir.display()))?
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "onnx"))
                .collect();
            onnx_files.sort();
            let model = onnx_files.into_iter().next().ok_or_else(|| {
                format!("Piper model missing: expected *.onnx in {}", dir.display())
            })?;
            let mut config_os = model.as_os_str().to_os_string();
            config_os.push(".json");
            let config_path = PathBuf::from(config_os);
            if !config_path.is_file() {
                return Err(format!(
                    "Piper config missing: expected {}",
                    config_path.display()
                ));
            }
            let data = std::fs::read(&config_path)
                .map_err(|e| format!("Cannot read {}: {e}", config_path.display()))?;
            let config: serde_json::Value = serde_json::from_slice(&data)
                .map_err(|e| format!("Invalid Piper config {}: {e}", config_path.display()))?;
            let rate = config
                .pointer("/audio/sample_rate")
                .and_then(serde_json::Value::as_u64)
                .and_then(|r| u32::try_from(r).ok())
                .filter(|&r| r > 0);
            (model, None, Some(config), rate)
        }
        _ => {
            return Err(format!("Model '{model_id}' is not a TTS ONNX model"));
        }
    };
    let pending_g2p = if matches!(engine, Engine::Kokoro | Engine::Piper) {
        g2p::G2pBridge::start_spawning()
    } else {
        None
    };
    let environment = ort::init()
        .build()
        .map_err(|e| format!("Cannot create ONNX environment: {e}"))?;
    let (session, backend_label) = build_onnx_session(&environment, &model_path, threads, use_gpu)?;
    Ok((
        OnnxBackend {
            _environment: environment,
            session,
            backend_label,
            voice_path,
            voice_cache: std::collections::HashMap::new(),
            piper_config,
            g2p: g2p::G2pBridge::finish_spawning(pending_g2p),
        },
        resolved_rate,
    ))
}

/// GPU execution providers compiled into this build, best-effort.
///
/// Providers are gated by this crate's `gpu-cuda` / `gpu-rocm` features
/// (forwarding `ort/cuda` / `ort/rocm` in ort 2.0.0-rc.15, whose
/// `SessionBuilder::with_execution_providers` takes
/// `ep::CUDA::default().build()` / `ep::ROCm::default().build()`).
/// Building with a GPU feature uses ort-sys' prebuilt ONNX Runtime
/// (`download-binaries`, or set `ORT_LIB_LOCATION` for a local build);
/// running it additionally needs the provider's runtime libraries on the
/// machine — CUDA 13 (`libcudart.so.13`, `libcublas.so.13`, ...) plus
/// cuDNN 9 and a compatible NVIDIA driver for CUDA, or the ROCm/HIP
/// runtime for ROCm. The default build has no GPU provider compiled in:
/// a GPU request then falls back to CPU (see [`build_onnx_session`]).
///
/// Returns (dispatches to try, provider names attempted, reasons any
/// attempted provider is unavailable).
#[cfg(feature = "onnx")]
#[allow(unused_mut, unused_imports)]
#[allow(clippy::vec_init_then_push)] // pushes are cfg(feature)-dependent
fn gpu_execution_providers() -> (
    Vec<ort::ep::ExecutionProviderDispatch>,
    Vec<&'static str>,
    Vec<String>,
) {
    use ort::ep::ExecutionProvider as _;
    let mut providers = Vec::new();
    let mut names: Vec<&'static str> = Vec::new();
    let mut unavailable: Vec<String> = Vec::new();
    #[cfg(feature = "gpu-cuda")]
    {
        names.push("cuda");
        match ort::ep::CUDA::is_available() {
            Ok(true) => providers.push(ort::ep::CUDA::default().build().error_on_failure()),
            Ok(false) => unavailable.push(
                "cuda execution provider not available in this ONNX Runtime build".to_string(),
            ),
            Err(e) => unavailable.push(format!("cuda availability check failed: {e}")),
        }
    }
    #[cfg(feature = "gpu-rocm")]
    {
        names.push("rocm");
        match ort::ep::ROCm::is_available() {
            Ok(true) => providers.push(ort::ep::ROCm::default().build().error_on_failure()),
            Ok(false) => unavailable.push(
                "rocm execution provider not available in this ONNX Runtime build".to_string(),
            ),
            Err(e) => unavailable.push(format!("rocm availability check failed: {e}")),
        }
    }
    #[cfg(not(any(feature = "gpu-cuda", feature = "gpu-rocm")))]
    unavailable.push(
        "no GPU execution-provider feature compiled in; rebuild with --features gpu-cuda and/or gpu-rocm"
            .to_string(),
    );
    (providers, names, unavailable)
}

#[cfg(feature = "onnx")]
fn build_onnx_session(
    environment: &ort::environment::Environment,
    model_path: &Path,
    threads: usize,
    use_gpu: bool,
) -> Result<(ort::session::Session, String), String> {
    use ort::session::Session;
    fn cpu_session(
        environment: &ort::environment::Environment,
        model_path: &Path,
        threads: usize,
    ) -> Result<ort::session::Session, String> {
        let builder = Session::builder(environment)
            .map_err(|e| format!("Cannot create ONNX session: {e}"))?;
        let mut builder = builder
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| format!("Cannot set ONNX optimization level: {e}"))?
            .with_intra_threads(threads.max(1))
            .map_err(|e| format!("Cannot set ONNX intra thread count: {e}"))?
            .with_inter_threads(1)
            .map_err(|e| format!("Cannot set ONNX inter thread count: {e}"))?;
        builder
            .commit_from_file(model_path)
            .map_err(|e| format!("Cannot load ONNX model {}: {e}", model_path.display()))
    }
    if !use_gpu {
        return Ok((
            cpu_session(environment, model_path, threads)?,
            "onnx-cpu".into(),
        ));
    }
    let (providers, names, unavailable) = gpu_execution_providers();
    if providers.is_empty() {
        let requested = if names.is_empty() {
            "cuda/rocm".to_string()
        } else {
            names.join("+")
        };
        let reason = if unavailable.is_empty() {
            "no GPU execution provider available".to_string()
        } else {
            unavailable.join("; ")
        };
        tracing::warn!(
            "GPU requested ({requested}) but unavailable: {reason}; falling back to CPU ONNX session"
        );
        return Ok((
            cpu_session(environment, model_path, threads)?,
            format!("onnx-cpu ({requested} requested, unavailable: {reason})"),
        ));
    }
    let attempted = names.join("+");
    let gpu_session = (|| -> Result<ort::session::Session, String> {
        let builder = Session::builder(environment)
            .map_err(|e| format!("Cannot create ONNX session: {e}"))?;
        let builder = builder
            .with_intra_threads(threads.max(1))
            .map_err(|e| format!("Cannot set ONNX thread count: {e}"))?;
        let mut builder = builder
            .with_execution_providers(providers)
            .map_err(|e| format!("Cannot register GPU execution providers: {e}"))?;
        builder
            .commit_from_file(model_path)
            .map_err(|e| format!("Cannot load ONNX model {}: {e}", model_path.display()))
    })();
    match gpu_session {
        Ok(session) => {
            tracing::info!("Loaded ONNX model with GPU execution provider(s): {attempted}");
            Ok((session, format!("onnx-{attempted}")))
        }
        Err(e) => {
            tracing::warn!(
                "GPU ONNX session ({attempted}) failed: {e}; falling back to CPU ONNX session"
            );
            Ok((
                cpu_session(environment, model_path, threads)?,
                format!("onnx-cpu ({attempted} requested, unavailable: {e})"),
            ))
        }
    }
}

fn synthesize_test(model: &LoadedModel, text: &str, speed: f32, voice: &str) -> Vec<f32> {
    let speed = if speed.is_finite() && speed > 0.0 {
        speed.clamp(0.25, 4.0)
    } else {
        1.0
    };
    let duration = (text.chars().count().max(1) as f32 * 0.075 / speed).max(0.04);
    let count = (duration * model.sample_rate as f32) as usize;
    let seed = text.bytes().chain(voice.bytes()).fold(0u32, |acc, byte| {
        acc.wrapping_mul(31).wrapping_add(byte as u32)
    });
    let frequency = 170.0 + (seed % 90) as f32;
    (0..count)
        .map(|i| {
            let t = i as f32 / model.sample_rate as f32;
            let envelope = (1.0 - (i as f32 / count.max(1) as f32)).min(1.0);
            (std::f32::consts::TAU * frequency * t).sin() * 0.15 * envelope
        })
        .collect()
}

#[cfg(feature = "onnx")]
fn resolve_kokoro_voice_path(default_voice: &Path, voice: &str) -> Result<PathBuf, String> {
    let trimmed = voice.trim();
    if trimmed.is_empty() || trimmed == "default" {
        return Ok(default_voice.to_path_buf());
    }
    if trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains('\0')
    {
        return Err(format!("Invalid Kokoro voice name: {voice:?}"));
    }
    if let Some(parent) = default_voice.parent() {
        let candidate = parent.join(format!("{trimmed}.bin"));
        if candidate.is_file() {
            return Ok(candidate);
        }
        return Err(format!(
            "Kokoro voice '{trimmed}' is not installed (expected {})",
            candidate.display()
        ));
    }
    Ok(default_voice.to_path_buf())
}

#[cfg(feature = "onnx")]
fn parse_kokoro_voice_blend(voice: &str) -> Result<Vec<(String, f32)>, String> {
    let trimmed = voice.trim();
    if trimmed.is_empty() || trimmed == "default" {
        return Ok(vec![("default".to_string(), 1.0)]);
    }
    let mut parts = Vec::new();
    for token in trimmed.split('+') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        let (name, weight) = match token.split_once(':') {
            Some((n, w)) => {
                let parsed: f32 = w
                    .trim()
                    .parse()
                    .map_err(|_| format!("Invalid Kokoro voice blend weight in '{token}'"))?;
                if !parsed.is_finite() || parsed <= 0.0 {
                    return Err(format!("Kokoro blend weight must be > 0 in '{token}'"));
                }
                (n.trim(), parsed)
            }
            None => (token, 1.0),
        };
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || name.contains("..")
            || name.contains('\0')
        {
            return Err(format!("Invalid Kokoro voice name: {voice:?}"));
        }
        parts.push((name.to_string(), weight));
    }
    if parts.is_empty() {
        return Ok(vec![("default".to_string(), 1.0)]);
    }
    let sum: f64 = parts.iter().map(|(_, w)| f64::from(*w)).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(format!("Invalid Kokoro voice blend weights in '{voice}'"));
    }
    for (_, w) in &mut parts {
        *w = (f64::from(*w) / sum) as f32;
    }
    Ok(parts)
}

#[cfg(feature = "onnx")]
fn natural_pause_ms(text: &str) -> u32 {
    let trimmed = text.trim_end();
    if trimmed.ends_with("...") || trimmed.ends_with('…') {
        320
    } else if trimmed.ends_with('?') || trimmed.ends_with('!') {
        230
    } else if trimmed.ends_with('.') {
        280
    } else if trimmed.ends_with(';') || trimmed.ends_with(':') {
        160
    } else if trimmed.ends_with('—') || trimmed.ends_with('-') {
        120
    } else if trimmed.ends_with(',') {
        110
    } else {
        180
    }
}

#[cfg(feature = "onnx")]
fn append_with_crossfade(dest: &mut Vec<f32>, next: Vec<f32>, sample_rate: u32) {
    append_with_pause(dest, next, sample_rate, 0);
}

#[cfg(feature = "onnx")]
fn append_with_pause(dest: &mut Vec<f32>, mut next: Vec<f32>, sample_rate: u32, pause_ms: u32) {
    next = trim_edge_silence(next, sample_rate);
    if next.is_empty() {
        return;
    }
    if dest.is_empty() {
        *dest = next;
        return;
    }
    if pause_ms > 0 {
        // Gentle 8 ms fade-out before the breath pause avoids hard clicks.
        let fade = ((sample_rate as usize) * 8 / 1000).min(dest.len());
        let len = dest.len();
        for i in 0..fade {
            dest[len - fade + i] *= 1.0 - (i as f32 / fade as f32);
        }
        let gap = (sample_rate as usize) * (pause_ms as usize) / 1000;
        dest.resize(len + gap, 0.0);
        let fade_in = ((sample_rate as usize) * 8 / 1000).min(next.len());
        for (i, sample) in next.iter_mut().take(fade_in).enumerate() {
            *sample *= i as f32 / fade_in as f32;
        }
        dest.extend(next);
        return;
    }
    let xfade = ((sample_rate as usize) * 15 / 1000)
        .min(dest.len())
        .min(next.len());
    if xfade > 0 {
        let start = dest.len() - xfade;
        let pi = std::f32::consts::PI;
        for (i, sample) in next.iter().take(xfade).enumerate() {
            let fade_in = 0.5 * (1.0 - (pi * (i + 1) as f32 / (xfade + 1) as f32).cos());
            dest[start + i] = dest[start + i] * (1.0 - fade_in) + *sample * fade_in;
        }
        dest.extend_from_slice(&next[xfade..]);
    } else {
        dest.extend(next);
    }
}

#[cfg(feature = "onnx")]
fn synthesize_onnx(
    model: &mut LoadedModel,
    text: &str,
    voice: &str,
    speed: f32,
    natural_pauses: bool,
) -> Result<Vec<f32>, String> {
    use ort::{inputs, value::Tensor};
    let Backend::Onnx(backend) = &mut model.backend else {
        return Err("ONNX backend is not loaded".to_string());
    };
    let speed = if speed.is_finite() && speed > 0.0 {
        speed.clamp(0.25, 4.0)
    } else {
        1.0
    };
    let piper_lang = backend
        .piper_config
        .as_ref()
        .and_then(|c| c.pointer("/espeak/voice"))
        .and_then(serde_json::Value::as_str);
    let ipa = backend
        .g2p
        .phonemize(model.engine == Engine::Kokoro, voice, piper_lang, text);
    let output = match model.engine {
        Engine::Kokoro => {
            let batches = tokenizer::kokoro_id_batches(&ipa, tokenizer::KOKORO_MAX_TOKENS);
            if batches.is_empty() {
                return Err("Text produced no Kokoro phoneme tokens".to_string());
            }
            let default_voice = backend
                .voice_path
                .as_ref()
                .ok_or("Kokoro voice file unavailable")?
                .clone();
            let blend = parse_kokoro_voice_blend(voice)?;
            let mut loaded_parts: Vec<(std::sync::Arc<Vec<f32>>, f32)> =
                Vec::with_capacity(blend.len());
            for (name, weight) in blend {
                let voice_file = resolve_kokoro_voice_path(&default_voice, &name)?;
                let floats = match backend.voice_cache.get(&voice_file) {
                    Some(cached) => cached.clone(),
                    None => {
                        let voice_data = std::fs::read(&voice_file)
                            .map_err(|e| format!("Cannot read voice data: {e}"))?;
                        if voice_data.len() % 4 != 0 || voice_data.len() < 256 * 4 {
                            return Err(
                                "Kokoro voice data size invalid; expected multiples of 256 f32s"
                                    .into(),
                            );
                        }
                        let decoded = pex_core::ipc::le_bytes_to_f32_vec(&voice_data);
                        let cached = std::sync::Arc::new(decoded);
                        backend.voice_cache.insert(voice_file, cached.clone());
                        cached
                    }
                };
                loaded_parts.push((floats, weight));
            }
            let min_slots = loaded_parts
                .iter()
                .map(|(f, _)| f.len() / 256)
                .min()
                .unwrap_or(1);
            let pause_ms = if natural_pauses {
                natural_pause_ms(text)
            } else {
                0
            };
            let mut samples = Vec::new();
            for tokens in batches {
                let slot = tokens
                    .len()
                    .saturating_sub(2)
                    .min(min_slots.saturating_sub(1));
                let mut style_vec = vec![0.0f32; 256];
                for (floats, weight) in &loaded_parts {
                    let slice = &floats[slot * 256..(slot + 1) * 256];
                    for (dst, &src) in style_vec.iter_mut().zip(slice.iter()) {
                        *dst += src * *weight;
                    }
                }
                let voice_tensor =
                    Tensor::from_array(([1, 256], style_vec)).map_err(|e| e.to_string())?;
                let token_tensor =
                    Tensor::from_array(([1, tokens.len()], tokens)).map_err(|e| e.to_string())?;
                let speed_tensor =
                    Tensor::from_array(([1], vec![speed])).map_err(|e| e.to_string())?;
                let outputs = backend
                    .session
                    .run(inputs!["input_ids" => token_tensor, "style" => voice_tensor, "speed" => speed_tensor])
                    .map_err(|e| format!("Kokoro inference failed: {e}"))?;
                let chunk = outputs
                    .values()
                    .next()
                    .ok_or("model produced no outputs")?
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?
                    .1
                    .to_vec();
                append_with_pause(&mut samples, chunk, model.sample_rate, pause_ms);
            }
            samples
        }
        Engine::Piper => {
            let config = backend
                .piper_config
                .as_ref()
                .ok_or("Piper config unavailable")?;
            let rate = config
                .pointer("/audio/sample_rate")
                .and_then(serde_json::Value::as_u64)
                .and_then(|r| u32::try_from(r).ok())
                .filter(|&r| r > 0)
                .unwrap_or(22_050);
            model.sample_rate = rate;
            let noise_scale = config
                .pointer("/inference/noise_scale")
                .and_then(serde_json::Value::as_f64)
                .map(|v| v as f32)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(0.667);
            let noise_w = config
                .pointer("/inference/noise_w")
                .and_then(serde_json::Value::as_f64)
                .map(|v| v as f32)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(0.8);
            let base_length_scale = config
                .pointer("/inference/length_scale")
                .and_then(serde_json::Value::as_f64)
                .map(|v| v as f32)
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(1.0);
            let length_scale = base_length_scale / speed;
            let num_speakers = config
                .pointer("/num_speakers")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1);
            let batches = tokenizer::piper_id_batches(
                &ipa,
                backend.piper_config.as_ref(),
                tokenizer::PIPER_MAX_IDS,
            );
            if batches.is_empty() {
                return Err("Text produced no phoneme tokens".to_string());
            }
            let mut samples = Vec::new();
            for batch in batches {
                let length = Tensor::from_array(([1], vec![batch.len() as i64]))
                    .map_err(|e| e.to_string())?;
                let ids_tensor =
                    Tensor::from_array(([1, batch.len()], batch)).map_err(|e| e.to_string())?;
                let scales_tensor =
                    Tensor::from_array(([3], vec![noise_scale, length_scale, noise_w]))
                        .map_err(|e| e.to_string())?;
                let outputs = if num_speakers > 1 {
                    let sid_val = voice
                        .parse::<i64>()
                        .ok()
                        .or_else(|| {
                            config
                                .get("speaker_id_map")
                                .and_then(|m| m.get(voice))
                                .and_then(serde_json::Value::as_i64)
                        })
                        .unwrap_or(0)
                        .clamp(0, num_speakers as i64 - 1);
                    let sid_tensor =
                        Tensor::from_array(([1], vec![sid_val])).map_err(|e| e.to_string())?;
                    backend
                        .session
                        .run(inputs!["input" => ids_tensor, "input_lengths" => length, "scales" => scales_tensor, "sid" => sid_tensor])
                        .map_err(|e| format!("Piper inference failed: {e}"))?
                } else {
                    backend
                        .session
                        .run(inputs!["input" => ids_tensor, "input_lengths" => length, "scales" => scales_tensor])
                        .map_err(|e| format!("Piper inference failed: {e}"))?
                };
                let chunk = outputs
                    .values()
                    .next()
                    .ok_or("model produced no outputs")?
                    .try_extract_tensor::<f32>()
                    .map_err(|e| e.to_string())?
                    .1
                    .to_vec();
                append_with_crossfade(&mut samples, chunk, model.sample_rate);
            }
            samples
        }
        Engine::WhisperOnnx
        | Engine::MoonshineOnnx
        | Engine::ParakeetOnnx
        | Engine::SenseVoiceOnnx
        | Engine::ParaformerOnnx
        | Engine::DolphinOnnx
        | Engine::OmnilingualOnnx
        | Engine::CohereOnnx
        | Engine::SileroVad => {
            return Err(format!(
                "Model '{}' is not a TTS model and cannot synthesize audio",
                model.id
            ));
        }
    };
    Ok(output)
}

#[cfg(feature = "onnx")]
fn trim_edge_silence(samples: Vec<f32>, sample_rate: u32) -> Vec<f32> {
    // Lower threshold (-54 dBFS) + 45 ms lead-in prevents clipping soft /s/, /f/, /h/ onsets.
    const THRESHOLD: f32 = 0.002;
    let Some(first) = samples.iter().position(|&s| s.abs() > THRESHOLD) else {
        return samples;
    };
    let Some(last) = samples.iter().rposition(|&s| s.abs() > THRESHOLD) else {
        return samples;
    };
    let lead_pad = (sample_rate as usize * 45) / 1000;
    let trail_pad = (sample_rate as usize * 120) / 1000;
    let start = first.saturating_sub(lead_pad);
    let end = (last + 1 + trail_pad).min(samples.len());
    let mut trimmed = samples[start..end].to_vec();
    let fade = ((sample_rate / 200) as usize).min(trimmed.len() / 2); // 5 ms edge fade
    for i in 0..fade {
        let gain = (i + 1) as f32 / (fade + 1) as f32;
        trimmed[i] *= gain;
        let tail_idx = trimmed.len() - 1 - i;
        trimmed[tail_idx] *= gain;
    }
    trimmed
}

fn transcribe_test(samples: &[f32], sample_rate: u32, language: Option<String>) -> WorkerResponse {
    let sr = sample_rate.max(1) as u64;
    let duration_ms = (samples.len() as u64).saturating_mul(1000) / sr;
    WorkerResponse::Transcript {
        text: format!(
            "test transcript ({duration_ms}ms, {} samples)",
            samples.len()
        ),
        language: language.or_else(|| Some("en".into())),
        duration_ms,
    }
}

struct InboundFrame {
    request: WorkerRequest,
    raw_pcm: Option<Vec<u8>>,
    cancel: Option<Arc<AtomicBool>>,
}

async fn handle_request<W>(
    frame: InboundFrame,
    loaded: &mut Option<LoadedModel>,
    writer: &mut W,
) -> io::Result<bool>
where
    W: AsyncWrite + Unpin,
{
    let InboundFrame {
        request,
        raw_pcm,
        cancel,
    } = frame;
    match request {
        WorkerRequest::LoadModel {
            model_id,
            model_dir,
            use_gpu,
            threads,
        } => {
            // A failed load must leave nothing loaded (mirrors the Python
            // worker): otherwise a later synthesize silently uses the
            // previous model. Dropping first also frees GPU memory before
            // a replacement model loads.
            *loaded = None;
            let load_result = tokio::task::spawn_blocking(move || {
                load_model(model_id, model_dir, use_gpu, threads)
            })
            .await
            .map_err(|e| io::Error::other(format!("load_model task failed: {e}")))?;
            match load_result {
                Ok(model) => {
                    let response = WorkerResponse::Loaded {
                        model_id: model.id.clone(),
                        sample_rate: model.sample_rate,
                        backend: match &model.backend {
                            Backend::Test => "test".into(),
                            #[cfg(feature = "onnx")]
                            Backend::Onnx(backend) => backend.backend_label.clone(),
                            #[cfg(feature = "onnx")]
                            Backend::Moonshine(backend) => backend.stt.backend_label.clone(),
                            #[cfg(feature = "onnx")]
                            Backend::SherpaCtc(backend) => backend.stt.backend_label.clone(),
                            #[cfg(feature = "onnx")]
                            Backend::Whisper(backend) => backend.stt.backend_label.clone(),
                            #[cfg(feature = "parakeet")]
                            Backend::Parakeet(backend) => backend.stt.backend_label.clone(),
                            #[cfg(feature = "parakeet")]
                            Backend::Cohere(backend) => backend.stt.backend_label.clone(),
                            #[cfg(feature = "onnx")]
                            Backend::SileroVad(backend) => backend.vad.backend_label.clone(),
                        },
                    };
                    *loaded = Some(model);
                    write_json_frame(writer, &response).await?;
                }
                Err(message) => {
                    write_json_frame(writer, &WorkerResponse::Error { message }).await?
                }
            }
        }
        WorkerRequest::Synthesize {
            text,
            voice,
            speed,
            reference_audio: _,
            reference_text: _,
            exaggeration: _,
            cfg_weight: _,
            temperature: _,
            instruct: _,
            natural_pauses,
        } => {
            #[cfg_attr(not(feature = "onnx"), allow(unused_mut))]
            let Some(mut model) = loaded.take() else {
                write_json_frame(
                    writer,
                    &WorkerResponse::Error {
                        message: "No model is loaded".into(),
                    },
                )
                .await?;
                return Ok(true);
            };
            let (model, audio_result) = match &model.backend {
                Backend::Test => {
                    let _ = natural_pauses;
                    let result = Ok(synthesize_test(&model, &text, speed, &voice));
                    (model, result)
                }
                #[cfg(feature = "onnx")]
                Backend::Onnx(_) => tokio::task::spawn_blocking(move || {
                    let result = synthesize_onnx(&mut model, &text, &voice, speed, natural_pauses);
                    (model, result)
                })
                .await
                .map_err(|e| io::Error::other(format!("synthesize task failed: {e}")))?,
                #[cfg(feature = "onnx")]
                Backend::Moonshine(_)
                | Backend::SherpaCtc(_)
                | Backend::Whisper(_)
                | Backend::SileroVad(_) => {
                    let err = format!(
                        "Model '{}' is not a TTS model and cannot synthesize audio",
                        model.id
                    );
                    (model, Err(err))
                }
                #[cfg(feature = "parakeet")]
                Backend::Parakeet(_) | Backend::Cohere(_) => {
                    let err = format!(
                        "Model '{}' is not a TTS model and cannot synthesize audio",
                        model.id
                    );
                    (model, Err(err))
                }
            };
            let sample_rate = model.sample_rate;
            *loaded = Some(model);
            match audio_result {
                Ok(samples) => {
                    let bytes = f32_slice_to_le_bytes(&samples);
                    if bytes.len() > MAX_FRAME_BYTES {
                        write_json_frame(
                            writer,
                            &WorkerResponse::Error {
                                message: format!(
                                    "synthesized PCM exceeds MAX_FRAME_BYTES ({} > {MAX_FRAME_BYTES})",
                                    bytes.len()
                                ),
                            },
                        )
                        .await?;
                        return Ok(true);
                    }
                    write_json_frame(
                        writer,
                        &WorkerResponse::AudioChunk {
                            sample_rate,
                            pcm_f32_le_bytes: bytes.len(),
                        },
                    )
                    .await?;
                    write_raw_frame(writer, &bytes).await?;
                }
                Err(message) => {
                    write_json_frame(writer, &WorkerResponse::Error { message }).await?
                }
            }
        }
        WorkerRequest::Transcribe {
            sample_rate,
            pcm_f32_le_bytes,
            language,
        } => {
            if pcm_f32_le_bytes > MAX_FRAME_BYTES {
                write_json_frame(
                    writer,
                    &WorkerResponse::Error {
                        message: format!(
                            "transcribe PCM exceeds MAX_FRAME_BYTES ({pcm_f32_le_bytes} > {MAX_FRAME_BYTES})"
                        ),
                    },
                )
                .await?;
                return Ok(true);
            }
            let Some(pcm) = raw_pcm else {
                return Ok(false);
            };
            if pcm.len() != pcm_f32_le_bytes {
                write_json_frame(
                    writer,
                    &WorkerResponse::Error {
                        message: format!(
                            "transcribe PCM byte mismatch: header={pcm_f32_le_bytes}, actual={}",
                            pcm.len()
                        ),
                    },
                )
                .await?;
                return Ok(true);
            }
            #[cfg_attr(not(feature = "onnx"), allow(unused_mut))]
            let Some(mut model) = loaded.take() else {
                write_json_frame(
                    writer,
                    &WorkerResponse::Error {
                        message: "No model is loaded".into(),
                    },
                )
                .await?;
                return Ok(true);
            };
            let samples = match le_bytes_to_f32_vec_checked(&pcm) {
                Ok(samples) => samples,
                Err(e) => {
                    *loaded = Some(model);
                    write_json_frame(
                        writer,
                        &WorkerResponse::Error {
                            message: format!("invalid transcribe PCM: {e}"),
                        },
                    )
                    .await?;
                    return Ok(true);
                }
            };
            let cancel_flag = cancel.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
            let (model, response) = match (&model.backend, model.engine) {
                (
                    Backend::Test,
                    Engine::WhisperOnnx
                    | Engine::MoonshineOnnx
                    | Engine::ParakeetOnnx
                    | Engine::SenseVoiceOnnx
                    | Engine::ParaformerOnnx
                    | Engine::DolphinOnnx
                    | Engine::OmnilingualOnnx
                    | Engine::CohereOnnx,
                ) => {
                    let resp = if cancel_flag.load(Ordering::Acquire) {
                        WorkerResponse::Error {
                            message: "transcription cancelled".into(),
                        }
                    } else {
                        transcribe_test(&samples, sample_rate, language)
                    };
                    (model, resp)
                }
                #[cfg(feature = "onnx")]
                (Backend::Moonshine(_), Engine::MoonshineOnnx)
                | (Backend::Whisper(_), Engine::WhisperOnnx) => {
                    if sample_rate != 16_000 {
                        let resp = WorkerResponse::Error {
                            message: format!(
                                "STT requires 16000 Hz mono PCM, got {sample_rate} Hz"
                            ),
                        };
                        (model, resp)
                    } else {
                        let duration_ms =
                            (samples.len() as u64).saturating_mul(1000) / u64::from(sample_rate);
                        let cancel = Arc::clone(&cancel_flag);
                        let (model, result) = tokio::task::spawn_blocking(move || {
                            let res = match &mut model.backend {
                                Backend::Moonshine(backend) => {
                                    backend.stt.transcribe(&samples, &cancel)
                                }
                                Backend::Whisper(backend) => {
                                    backend.stt.transcribe(&samples, &cancel)
                                }
                                _ => Err("STT backend unexpectedly missing".into()),
                            };
                            (model, res)
                        })
                        .await
                        .map_err(|e| io::Error::other(format!("transcribe task failed: {e}")))?;
                        let resp = match result {
                            Ok(text) => WorkerResponse::Transcript {
                                text,
                                language: language.or_else(|| Some("en".into())),
                                duration_ms,
                            },
                            Err(message) => WorkerResponse::Error { message },
                        };
                        (model, resp)
                    }
                }
                #[cfg(feature = "onnx")]
                (
                    Backend::SherpaCtc(_),
                    Engine::SenseVoiceOnnx
                    | Engine::ParaformerOnnx
                    | Engine::DolphinOnnx
                    | Engine::OmnilingualOnnx,
                ) => {
                    if sample_rate != 16_000 {
                        let resp = WorkerResponse::Error {
                            message: format!(
                                "STT requires 16000 Hz mono PCM, got {sample_rate} Hz"
                            ),
                        };
                        (model, resp)
                    } else {
                        let duration_ms =
                            (samples.len() as u64).saturating_mul(1000) / u64::from(sample_rate);
                        let lang_clone = language.clone();
                        let cancel = Arc::clone(&cancel_flag);
                        let (model, result) = tokio::task::spawn_blocking(move || {
                            let res = match &mut model.backend {
                                Backend::SherpaCtc(backend) => {
                                    backend
                                        .stt
                                        .transcribe(&samples, lang_clone.as_deref(), &cancel)
                                }
                                _ => Err("CTC backend unexpectedly missing".into()),
                            };
                            (model, res)
                        })
                        .await
                        .map_err(|e| io::Error::other(format!("transcribe task failed: {e}")))?;
                        let resp = match result {
                            Ok(text) => WorkerResponse::Transcript {
                                text,
                                language,
                                duration_ms,
                            },
                            Err(message) => WorkerResponse::Error { message },
                        };
                        (model, resp)
                    }
                }
                #[cfg(feature = "parakeet")]
                (Backend::Parakeet(_), Engine::ParakeetOnnx)
                | (Backend::Cohere(_), Engine::CohereOnnx) => {
                    if sample_rate != 16_000 {
                        let resp = WorkerResponse::Error {
                            message: format!(
                                "STT requires 16000 Hz mono PCM, got {sample_rate} Hz"
                            ),
                        };
                        (model, resp)
                    } else {
                        let duration_ms =
                            (samples.len() as u64).saturating_mul(1000) / u64::from(sample_rate);
                        let lang_clone = language.clone();
                        let cancel = Arc::clone(&cancel_flag);
                        let (model, result) = tokio::task::spawn_blocking(move || {
                            if cancel.load(Ordering::Acquire) {
                                return (model, Err("transcription cancelled".into()));
                            }
                            let res = match &mut model.backend {
                                Backend::Parakeet(backend) => backend.stt.transcribe(&samples),
                                Backend::Cohere(backend) => {
                                    backend.stt.transcribe(&samples, lang_clone.as_deref())
                                }
                                _ => Err("STT backend unexpectedly missing".into()),
                            };
                            (model, res)
                        })
                        .await
                        .map_err(|e| io::Error::other(format!("transcribe task failed: {e}")))?;
                        let resp = match result {
                            Ok(text) => WorkerResponse::Transcript {
                                text,
                                language,
                                duration_ms,
                            },
                            Err(message) => WorkerResponse::Error { message },
                        };
                        (model, resp)
                    }
                }
                _ => {
                    let resp = WorkerResponse::Error {
                        message: format!("Model '{}' is not an STT model", model.id),
                    };
                    (model, resp)
                }
            };
            *loaded = Some(model);
            write_json_frame(writer, &response).await?;
        }
        WorkerRequest::ScoreVad {
            reset,
            pcm_f32_le_bytes,
        } => {
            if pcm_f32_le_bytes > MAX_FRAME_BYTES {
                write_json_frame(
                    writer,
                    &WorkerResponse::Error {
                        message: format!(
                            "ScoreVad PCM exceeds MAX_FRAME_BYTES ({pcm_f32_le_bytes} > {MAX_FRAME_BYTES})"
                        ),
                    },
                )
                .await?;
                return Ok(true);
            }
            let Some(pcm) = raw_pcm else {
                return Ok(false);
            };
            if pcm.len() != pcm_f32_le_bytes {
                write_json_frame(
                    writer,
                    &WorkerResponse::Error {
                        message: format!(
                            "ScoreVad PCM byte mismatch: header={pcm_f32_le_bytes}, actual={}",
                            pcm.len()
                        ),
                    },
                )
                .await?;
                return Ok(true);
            }
            let Some(mut model) = loaded.take() else {
                write_json_frame(
                    writer,
                    &WorkerResponse::Error {
                        message: "No model is loaded".into(),
                    },
                )
                .await?;
                return Ok(true);
            };
            let samples = match le_bytes_to_f32_vec_checked(&pcm) {
                Ok(samples) => samples,
                Err(e) => {
                    *loaded = Some(model);
                    write_json_frame(
                        writer,
                        &WorkerResponse::Error {
                            message: format!("invalid ScoreVad PCM: {e}"),
                        },
                    )
                    .await?;
                    return Ok(true);
                }
            };
            let (model, response) = match (&mut model.backend, model.engine) {
                (Backend::Test, Engine::SileroVad) => {
                    let energy = if samples.is_empty() {
                        0.0
                    } else {
                        let sum_sq: f32 = samples
                            .iter()
                            .map(|&s| {
                                let clean = if s.is_finite() {
                                    s.clamp(-1.0, 1.0)
                                } else {
                                    0.0
                                };
                                clean * clean
                            })
                            .sum();
                        (sum_sq / samples.len() as f32).sqrt()
                    };
                    let probability = if energy.is_finite() {
                        (energy * 10.0).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    (model, WorkerResponse::VadScore { probability })
                }
                #[cfg(feature = "onnx")]
                (Backend::SileroVad(backend), Engine::SileroVad) => {
                    if reset {
                        backend.vad.reset();
                    }
                    let resp = match backend.vad.score_chunk(&samples) {
                        Ok(probability) => WorkerResponse::VadScore { probability },
                        Err(message) => WorkerResponse::Error { message },
                    };
                    (model, resp)
                }
                _ => {
                    let _ = reset;
                    let resp = WorkerResponse::Error {
                        message: format!("Loaded model '{}' does not support ScoreVad", model.id),
                    };
                    (model, resp)
                }
            };
            *loaded = Some(model);
            write_json_frame(writer, &response).await?;
        }
        WorkerRequest::Cancel => {
            write_json_frame(
                writer,
                &WorkerResponse::Error {
                    message: "cancelled".into(),
                },
            )
            .await?;
        }
        WorkerRequest::UnloadModel => {
            *loaded = None;
            write_json_frame(writer, &WorkerResponse::Unloaded).await?;
        }
        WorkerRequest::Shutdown => {
            *loaded = None;
            write_json_frame(writer, &WorkerResponse::Bye).await?;
            writer.flush().await?;
            return Ok(false);
        }
    }
    Ok(true)
}

async fn worker_loop<R, W>(mut reader: R, writer: &mut W) -> io::Result<()>
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin,
{
    let (tx, mut rx) = tokio::sync::mpsc::channel::<io::Result<InboundFrame>>(16);

    // Dedicated reader task keeps stdin drained even while a blocking ONNX
    // decode runs, attaching a per-request cancel flag to each `Transcribe` so
    // `Cancel` cancels only the preceding request without racing the next one.
    let reader_task = tokio::spawn(async move {
        let mut active_cancel: Option<Arc<AtomicBool>> = None;
        loop {
            let request = match read_json_frame::<_, WorkerRequest>(&mut reader).await {
                Ok(Some(req)) => req,
                Ok(None) => break,
                Err(err) => {
                    let _ = tx.send(Err(err)).await;
                    break;
                }
            };
            let cancel = match &request {
                WorkerRequest::Transcribe { .. } => {
                    let flag = Arc::new(AtomicBool::new(false));
                    active_cancel = Some(Arc::clone(&flag));
                    Some(flag)
                }
                WorkerRequest::Cancel | WorkerRequest::UnloadModel | WorkerRequest::Shutdown => {
                    if let Some(flag) = active_cancel.take() {
                        flag.store(true, Ordering::Release);
                    }
                    None
                }
                _ => None,
            };
            let needs_raw = matches!(
                request,
                WorkerRequest::Transcribe {
                    pcm_f32_le_bytes,
                    ..
                } if pcm_f32_le_bytes <= MAX_FRAME_BYTES
            ) || matches!(
                request,
                WorkerRequest::ScoreVad {
                    pcm_f32_le_bytes,
                    ..
                } if pcm_f32_le_bytes <= MAX_FRAME_BYTES
            );
            let raw_pcm = if needs_raw {
                match read_raw_frame(&mut reader).await {
                    Ok(pcm) => pcm,
                    Err(err) => {
                        let _ = tx.send(Err(err)).await;
                        break;
                    }
                }
            } else {
                None
            };
            let is_shutdown = matches!(request, WorkerRequest::Shutdown);
            if tx
                .send(Ok(InboundFrame {
                    request,
                    raw_pcm,
                    cancel,
                }))
                .await
                .is_err()
                || is_shutdown
            {
                break;
            }
        }
    });

    let mut loaded = None;
    while let Some(item) = rx.recv().await {
        let frame = item?;
        if !handle_request(frame, &mut loaded, writer).await? {
            drop(rx);
            let _ = reader_task.await;
            return Ok(());
        }
    }
    let _ = reader_task.await;
    drop(loaded);
    write_json_frame(writer, &WorkerResponse::Bye).await?;
    writer.flush().await
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let subscriber = tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .finish();
    let _ = tracing::subscriber::set_global_default(subscriber);
    worker_loop(stdin(), &mut stdout()).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::duplex;

    #[test]
    fn test_synth_is_repeatable_and_speed_scales_duration() {
        let model = load_model("kokoro-test".into(), "__test__".into(), false, 1).unwrap();
        let normal = synthesize_test(&model, "hello world", 1.0, "af_heart");
        let fast = synthesize_test(&model, "hello world", 2.0, "af_heart");
        assert!(fast.len() < normal.len());
        assert_eq!(
            normal,
            synthesize_test(&model, "hello world", 1.0, "af_heart")
        );
    }

    #[test]
    fn test_load_errors_for_unsupported_model() {
        assert!(
            load_model("qwen-model".into(), "__test__".into(), false, 1)
                .unwrap_err()
                .contains("Unsupported")
        );
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn trim_edge_silence_removes_long_kokoro_padding_without_clipping_speech() {
        let mut samples = vec![0.0; 12_000]; // 500 ms lead
        samples.extend(vec![0.35; 24_000]); // 1000 ms speech
        samples.extend(vec![0.0; 16_000]); // 667 ms trail
        let trimmed = trim_edge_silence(samples, 24_000);
        // 45 ms (1080) + 1000 ms (24000) + 120 ms (2880) = 27960 samples
        assert_eq!(trimmed.len(), 27_960);
    }

    #[tokio::test]
    async fn test_request_load_synthesize_and_shutdown_frames() {
        let (mut client, server) = duplex(1 << 20);
        let (worker_reader, mut worker_writer) = tokio::io::split(server);
        let task = tokio::spawn(async move {
            worker_loop(worker_reader, &mut worker_writer)
                .await
                .unwrap();
        });
        write_json_frame(
            &mut client,
            &WorkerRequest::LoadModel {
                model_id: "kokoro-test".into(),
                model_dir: "__test__".into(),
                use_gpu: false,
                threads: 1,
            },
        )
        .await
        .unwrap();
        let loaded: WorkerResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        assert!(matches!(
            loaded,
            WorkerResponse::Loaded {
                sample_rate: 24_000,
                ..
            }
        ));
        write_json_frame(
            &mut client,
            &WorkerRequest::Synthesize {
                text: "Hi".into(),
                voice: "af_heart".into(),
                speed: 1.0,
                reference_audio: None,
                reference_text: None,
                exaggeration: Some(0.65),
                cfg_weight: Some(0.4),
                temperature: Some(0.85),
                instruct: Some("Warm and natural".into()),
                natural_pauses: true,
            },
        )
        .await
        .unwrap();
        let audio: WorkerResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        let WorkerResponse::AudioChunk {
            pcm_f32_le_bytes, ..
        } = audio
        else {
            panic!("expected audio response")
        };
        let payload = read_raw_frame(&mut client).await.unwrap().unwrap();
        assert_eq!(payload.len(), pcm_f32_le_bytes);
        write_json_frame(&mut client, &WorkerRequest::Shutdown)
            .await
            .unwrap();
        assert!(matches!(
            read_json_frame::<_, WorkerResponse>(&mut client)
                .await
                .unwrap(),
            Some(WorkerResponse::Bye)
        ));
        task.await.unwrap();
    }

    #[tokio::test]
    async fn test_request_transcribe_and_unload_frames() {
        let (mut client, server) = duplex(1 << 20);
        let (worker_reader, mut worker_writer) = tokio::io::split(server);
        let task = tokio::spawn(async move {
            worker_loop(worker_reader, &mut worker_writer)
                .await
                .unwrap();
        });
        write_json_frame(
            &mut client,
            &WorkerRequest::LoadModel {
                model_id: "whisper-tiny-en-onnx".into(),
                model_dir: "__test__".into(),
                use_gpu: false,
                threads: 1,
            },
        )
        .await
        .unwrap();
        let loaded: WorkerResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        assert!(matches!(
            loaded,
            WorkerResponse::Loaded {
                sample_rate: 16_000,
                ..
            }
        ));
        let pcm = f32_slice_to_le_bytes(&vec![0.1f32; 1600]);
        write_json_frame(
            &mut client,
            &WorkerRequest::Transcribe {
                sample_rate: 16_000,
                pcm_f32_le_bytes: pcm.len(),
                language: Some("en".into()),
            },
        )
        .await
        .unwrap();
        write_raw_frame(&mut client, &pcm).await.unwrap();
        let transcript: WorkerResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        assert!(matches!(
            transcript,
            WorkerResponse::Transcript {
                duration_ms: 100,
                ..
            }
        ));
        write_json_frame(&mut client, &WorkerRequest::UnloadModel)
            .await
            .unwrap();
        assert!(matches!(
            read_json_frame::<_, WorkerResponse>(&mut client)
                .await
                .unwrap(),
            Some(WorkerResponse::Unloaded)
        ));
        write_json_frame(&mut client, &WorkerRequest::Shutdown)
            .await
            .unwrap();
        assert!(matches!(
            read_json_frame::<_, WorkerResponse>(&mut client)
                .await
                .unwrap(),
            Some(WorkerResponse::Bye)
        ));
        task.await.unwrap();
    }

    #[tokio::test]
    async fn worker_test_mode_scores_vad_frame() {
        let (mut client, server) = tokio::io::duplex(64 * 1024);
        let (read_half, mut write_half) = tokio::io::split(server);
        let task = tokio::spawn(async move {
            worker_loop(read_half, &mut write_half).await.unwrap();
        });
        write_json_frame(
            &mut client,
            &WorkerRequest::LoadModel {
                model_id: "silero-vad-v5".into(),
                model_dir: "__test__".into(),
                use_gpu: false,
                threads: 1,
            },
        )
        .await
        .unwrap();
        let loaded: WorkerResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        assert!(matches!(
            loaded,
            WorkerResponse::Loaded {
                sample_rate: 16_000,
                ..
            }
        ));
        let pcm = f32_slice_to_le_bytes(&vec![0.05f32; 512]);
        write_json_frame(
            &mut client,
            &WorkerRequest::ScoreVad {
                reset: true,
                pcm_f32_le_bytes: pcm.len(),
            },
        )
        .await
        .unwrap();
        write_raw_frame(&mut client, &pcm).await.unwrap();
        let score: WorkerResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        assert!(matches!(score, WorkerResponse::VadScore { probability } if probability > 0.1));
        write_json_frame(&mut client, &WorkerRequest::Cancel)
            .await
            .unwrap();
        let cancelled: WorkerResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        assert!(matches!(cancelled, WorkerResponse::Error { message } if message == "cancelled"));
        write_json_frame(&mut client, &WorkerRequest::Shutdown)
            .await
            .unwrap();
        assert!(matches!(
            read_json_frame::<_, WorkerResponse>(&mut client)
                .await
                .unwrap(),
            Some(WorkerResponse::Bye)
        ));
        task.await.unwrap();
    }

    #[tokio::test]
    async fn rapid_transcribe_cancel_transcribe_isolates_cancellation() {
        let (mut client, server) = tokio::io::duplex(64 * 1024);
        let (read_half, mut write_half) = tokio::io::split(server);
        let task = tokio::spawn(async move {
            worker_loop(read_half, &mut write_half).await.unwrap();
        });
        write_json_frame(
            &mut client,
            &WorkerRequest::LoadModel {
                model_id: "whisper-tiny-en-onnx".into(),
                model_dir: "__test__".into(),
                use_gpu: false,
                threads: 1,
            },
        )
        .await
        .unwrap();
        let _: WorkerResponse = read_json_frame(&mut client).await.unwrap().unwrap();

        let pcm = f32_slice_to_le_bytes(&vec![0.0f32; 800]); // 50 ms silence
        // Pipeline Transcribe #1, Cancel, and Transcribe #2 back-to-back before reading.
        write_json_frame(
            &mut client,
            &WorkerRequest::Transcribe {
                sample_rate: 16_000,
                pcm_f32_le_bytes: pcm.len(),
                language: Some("en".into()),
            },
        )
        .await
        .unwrap();
        write_raw_frame(&mut client, &pcm).await.unwrap();
        write_json_frame(&mut client, &WorkerRequest::Cancel)
            .await
            .unwrap();
        write_json_frame(
            &mut client,
            &WorkerRequest::Transcribe {
                sample_rate: 16_000,
                pcm_f32_le_bytes: pcm.len(),
                language: Some("en".into()),
            },
        )
        .await
        .unwrap();
        write_raw_frame(&mut client, &pcm).await.unwrap();

        let r1: WorkerResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        let r2: WorkerResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        let r3: WorkerResponse = read_json_frame(&mut client).await.unwrap().unwrap();
        assert!(
            matches!(r1, WorkerResponse::Error { ref message } if message == "transcription cancelled")
                || matches!(
                    r1,
                    WorkerResponse::Transcript {
                        duration_ms: 50,
                        ..
                    }
                ),
            "unexpected r1: {r1:?}"
        );
        assert!(
            matches!(r2, WorkerResponse::Error { ref message } if message == "cancelled"),
            "unexpected r2: {r2:?}"
        );
        assert!(
            matches!(
                r3,
                WorkerResponse::Transcript {
                    duration_ms: 50,
                    ..
                }
            ),
            "stale cancel must not abort Transcribe #2, got: {r3:?}"
        );

        write_json_frame(&mut client, &WorkerRequest::Shutdown)
            .await
            .unwrap();
        assert!(matches!(
            read_json_frame::<_, WorkerResponse>(&mut client)
                .await
                .unwrap(),
            Some(WorkerResponse::Bye)
        ));
        task.await.unwrap();
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn kokoro_voice_blend_and_natural_pauses() {
        let blend = parse_kokoro_voice_blend("af_heart:0.65+af_bella:0.35").unwrap();
        assert_eq!(blend.len(), 2);
        assert_eq!(blend[0].0, "af_heart");
        assert!((blend[0].1 - 0.65).abs() < 1e-5);
        assert!((blend[1].1 - 0.35).abs() < 1e-5);
        assert!(parse_kokoro_voice_blend("../evil").is_err());
        assert!(parse_kokoro_voice_blend("af_heart:0").is_err());
        assert!(parse_kokoro_voice_blend("af_heart\0bad").is_err());
        let big = parse_kokoro_voice_blend("af_heart:1e38+af_bella:1e38").unwrap();
        assert!((big[0].1 - 0.5).abs() < 1e-5);
        assert!((big[1].1 - 0.5).abs() < 1e-5);

        assert!(natural_pause_ms("Wait...") > natural_pause_ms("Hi."));
        assert!(natural_pause_ms("Hi.") > natural_pause_ms("Hi,"));

        let mut dest = vec![0.5f32; 400];
        let next = vec![0.5f32; 400];
        append_with_pause(&mut dest, next, 24_000, 100);
        // 400 + 2400 (100 ms silence @ 24 kHz) + 400 = 3200 samples.
        assert_eq!(dest.len(), 3200);
    }
}
