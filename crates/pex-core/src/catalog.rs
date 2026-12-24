use crate::hardware::HardwareTier;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeKind {
    NativeOnnx,
    PythonUvWorker,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineKind {
    Kokoro,
    Piper,
    F5Tts,
    Chatterbox,
    Qwen3Tts,
    SileroVad,
    WhisperOnnx,
    MoonshineOnnx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    #[default]
    Tts,
    Stt,
    Vad,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelArtifact {
    pub filename: String,
    pub url: String,
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    pub display_name: String,
    #[serde(default)]
    pub kind: ModelKind,
    pub engine: EngineKind,
    pub runtime: RuntimeKind,
    pub min_tier: HardwareTier,
    pub estimated_ram_mb: u64,
    pub estimated_vram_mb: Option<u64>,
    pub sample_rate: u32,
    pub supports_native_speed: bool,
    pub voices: Vec<String>,
    pub artifacts: Vec<ModelArtifact>,
}

impl ModelSpec {
    pub fn model_dir(&self, models_root: &Path) -> PathBuf {
        models_root.join(&self.id)
    }

    pub fn is_installed(&self, models_root: &Path) -> bool {
        let dir = self.model_dir(models_root);
        if self.artifacts.is_empty() {
            // Python sidecar engines require a real directory AND a provisioned
            // venv (not merely an empty folder or regular file).
            if !dir.is_dir() {
                return false;
            }
            if let Some(slug) = self.engine.worker_slug()
                && let Some(data_dir) = models_root.parent()
            {
                let venv_python = data_dir.join("venvs").join(slug).join("bin/python");
                return venv_python.is_file();
            }
            return dir.read_dir().is_ok_and(|mut it| it.next().is_some());
        }
        self.artifacts
            .iter()
            .all(|art| dir.join(&art.filename).is_file())
    }
}

impl EngineKind {
    /// Directory / CLI slug for Python sidecar engines; `None` for native ONNX engines.
    pub fn worker_slug(self) -> Option<&'static str> {
        match self {
            Self::F5Tts => Some("f5-tts"),
            Self::Chatterbox => Some("chatterbox"),
            Self::Qwen3Tts => Some("qwen3"),
            Self::Kokoro
            | Self::Piper
            | Self::SileroVad
            | Self::WhisperOnnx
            | Self::MoonshineOnnx => None,
        }
    }
}

impl std::fmt::Display for EngineKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Kokoro => "Kokoro",
            Self::Piper => "Piper",
            Self::F5Tts => "F5-TTS",
            Self::Chatterbox => "Chatterbox",
            Self::Qwen3Tts => "Qwen3-TTS",
            Self::SileroVad => "Silero VAD",
            Self::WhisperOnnx => "Whisper ONNX",
            Self::MoonshineOnnx => "Moonshine ONNX",
        })
    }
}

const KOKORO_VOICES: &[(&str, &str)] = &[
    (
        "af_heart",
        "d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b",
    ),
    (
        "af_bella",
        "e219f941ba4ee32d1882fa2a4470104a35fd78f3f1fd60ae6862263a20b37904",
    ),
    (
        "af_nova",
        "18778272caa0d0eebaea251c35fd635f038434f9eee5e691d02a174bd328414f",
    ),
    (
        "af_sky",
        "4435255c9744f3f31659e0d714ab7689bf65d9e77ec1cce060f083912614f0b9",
    ),
    (
        "am_michael",
        "c3cb357f5b6721e8510a736083912120e5fd4ab3d7a6fccb37453beff9e7d51e",
    ),
    (
        "am_adam",
        "162b035ed91cfc48b6046982184c645f72edcdd1b82843347f605d7bf7b15716",
    ),
    (
        "bf_emma",
        "669fe0647f9dd04fcab92f1439a40eeb4c8b4ab1f82e4996fe3d918ce4a63b73",
    ),
    (
        "bm_george",
        "b52ea778aac084afde71fd74f70219348c0008bbdeff727223af42d061454bc5",
    ),
];

const KOKORO_HF_BASE: &str = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231";

fn kokoro_voices() -> Vec<String> {
    KOKORO_VOICES
        .iter()
        .map(|(id, _)| (*id).to_string())
        .collect()
}

fn kokoro_artifacts(onnx_filename: &str, onnx_sha256: &str) -> Vec<ModelArtifact> {
    let mut artifacts = vec![ModelArtifact {
        filename: onnx_filename.to_string(),
        url: format!("{KOKORO_HF_BASE}/onnx/{onnx_filename}"),
        sha256: Some(onnx_sha256.to_string()),
    }];
    for (voice, sha) in KOKORO_VOICES {
        artifacts.push(ModelArtifact {
            filename: format!("voices/{voice}.bin"),
            url: format!("{KOKORO_HF_BASE}/voices/{voice}.bin"),
            sha256: Some((*sha).to_string()),
        });
    }
    artifacts
}

pub fn curated_catalog() -> Vec<ModelSpec> {
    vec![
        ModelSpec {
            id: "kokoro-82m-int8".to_string(),
            display_name: "Kokoro 82M (INT8 ONNX)".to_string(),
            kind: ModelKind::Tts,
            engine: EngineKind::Kokoro,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 380,
            estimated_vram_mb: None,
            sample_rate: 24000,
            supports_native_speed: true,
            voices: kokoro_voices(),
            artifacts: kokoro_artifacts(
                "model_quantized.onnx",
                "fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478",
            ),
        },
        ModelSpec {
            id: "kokoro-82m-fp16".to_string(),
            display_name: "Kokoro 82M (FP16 ONNX)".to_string(),
            kind: ModelKind::Tts,
            engine: EngineKind::Kokoro,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier1EntryGpu,
            estimated_ram_mb: 650,
            estimated_vram_mb: Some(750),
            sample_rate: 24000,
            supports_native_speed: true,
            voices: kokoro_voices(),
            artifacts: kokoro_artifacts(
                "model_fp16.onnx",
                "ba4527a874b42b21e35f468c10d326fdff3c7fc8cac1f85e9eb6c0dfc35c334a",
            ),
        },
        ModelSpec {
            id: "kokoro-82m-fp32".to_string(),
            display_name: "Kokoro 82M (FP32 Studio Quality)".to_string(),
            kind: ModelKind::Tts,
            engine: EngineKind::Kokoro,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 700,
            estimated_vram_mb: None,
            sample_rate: 24000,
            supports_native_speed: true,
            voices: kokoro_voices(),
            artifacts: kokoro_artifacts(
                "model.onnx",
                "8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb",
            ),
        },
        ModelSpec {
            id: "piper-en-us-lessac".to_string(),
            display_name: "Piper Lessac Medium (ONNX)".to_string(),
            kind: ModelKind::Tts,
            engine: EngineKind::Piper,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 180,
            estimated_vram_mb: None,
            sample_rate: 22050,
            supports_native_speed: true,
            voices: vec!["default".into()],
            artifacts: vec![
                ModelArtifact {
                    filename: "en_US-lessac-medium.onnx".into(),
                    url: "https://huggingface.co/rhasspy/piper-voices/resolve/0e65c26a78e9a841beb05f417d0240aca74d38cb/en/en_US/lessac/medium/en_US-lessac-medium.onnx".into(),
                    sha256: Some(
                        "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f".into(),
                    ),
                },
                ModelArtifact {
                    filename: "en_US-lessac-medium.onnx.json".into(),
                    url: "https://huggingface.co/rhasspy/piper-voices/resolve/0e65c26a78e9a841beb05f417d0240aca74d38cb/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json".into(),
                    // Not an LFS file in the HF repo, so the tree API exposes
                    // only a git blob id, not a sha256.
                    sha256: None,
                },
            ],
        },
        ModelSpec {
            id: "f5-tts-fp16".to_string(),
            display_name: "F5-TTS Flow Matching (Zero-Shot Cloning)".to_string(),
            kind: ModelKind::Tts,
            engine: EngineKind::F5Tts,
            runtime: RuntimeKind::PythonUvWorker,
            min_tier: HardwareTier::Tier2MidGpu,
            estimated_ram_mb: 2400,
            estimated_vram_mb: Some(2800),
            sample_rate: 24000,
            supports_native_speed: true,
            voices: vec!["reference".into()],
            artifacts: vec![],
        },
        ModelSpec {
            id: "chatterbox-turbo".to_string(),
            display_name: "Chatterbox Turbo (Expressive Cloning)".to_string(),
            kind: ModelKind::Tts,
            engine: EngineKind::Chatterbox,
            runtime: RuntimeKind::PythonUvWorker,
            min_tier: HardwareTier::Tier2MidGpu,
            estimated_ram_mb: 2800,
            estimated_vram_mb: Some(3400),
            sample_rate: 24000,
            supports_native_speed: false,
            voices: vec!["reference".into()],
            artifacts: vec![],
        },
        ModelSpec {
            id: "qwen3-tts-0.6b".to_string(),
            display_name: "Qwen3-TTS 0.6B (Streaming Multilingual)".to_string(),
            kind: ModelKind::Tts,
            engine: EngineKind::Qwen3Tts,
            runtime: RuntimeKind::PythonUvWorker,
            min_tier: HardwareTier::Tier2MidGpu,
            estimated_ram_mb: 2200,
            estimated_vram_mb: Some(2400),
            sample_rate: 24000,
            supports_native_speed: false,
            voices: vec!["default".into()],
            artifacts: vec![],
        },
        // --- Local ONNX STT & VAD (zero Python required) ---
        ModelSpec {
            id: "silero-vad-v5".to_string(),
            display_name: "Silero VAD v5 (ONNX)".to_string(),
            kind: ModelKind::Vad,
            engine: EngineKind::SileroVad,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 20,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![ModelArtifact {
                filename: "silero_vad.onnx".into(),
                url: "https://huggingface.co/onnx-community/silero-vad/resolve/main/onnx/model.onnx".into(),
                sha256: None,
            }],
        },
        ModelSpec {
            id: "moonshine-tiny-onnx".to_string(),
            display_name: "Moonshine Tiny (ONNX STT, English)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::MoonshineOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 160,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                ModelArtifact {
                    filename: "encoder_model_quantized.onnx".into(),
                    url: "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/main/onnx/encoder_model_quantized.onnx".into(),
                    sha256: None,
                },
                ModelArtifact {
                    filename: "decoder_model_merged_quantized.onnx".into(),
                    url: "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/main/onnx/decoder_model_merged_quantized.onnx".into(),
                    sha256: None,
                },
                ModelArtifact {
                    filename: "tokenizer.json".into(),
                    url: "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/main/tokenizer.json".into(),
                    sha256: None,
                },
            ],
        },
        ModelSpec {
            id: "whisper-tiny-en-onnx".to_string(),
            display_name: "Whisper Tiny.en (ONNX STT)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::WhisperOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 190,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                ModelArtifact {
                    filename: "encoder_model_quantized.onnx".into(),
                    url: "https://huggingface.co/onnx-community/whisper-tiny.en/resolve/main/onnx/encoder_model_quantized.onnx".into(),
                    sha256: None,
                },
                ModelArtifact {
                    filename: "decoder_model_merged_quantized.onnx".into(),
                    url: "https://huggingface.co/onnx-community/whisper-tiny.en/resolve/main/onnx/decoder_model_merged_quantized.onnx".into(),
                    sha256: None,
                },
                ModelArtifact {
                    filename: "tokenizer.json".into(),
                    url: "https://huggingface.co/onnx-community/whisper-tiny.en/resolve/main/tokenizer.json".into(),
                    sha256: None,
                },
            ],
        },
        ModelSpec {
            id: "whisper-base-en-onnx".to_string(),
            display_name: "Whisper Base.en (ONNX STT)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::WhisperOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 310,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                ModelArtifact {
                    filename: "encoder_model_quantized.onnx".into(),
                    url: "https://huggingface.co/onnx-community/whisper-base.en/resolve/main/onnx/encoder_model_quantized.onnx".into(),
                    sha256: None,
                },
                ModelArtifact {
                    filename: "decoder_model_merged_quantized.onnx".into(),
                    url: "https://huggingface.co/onnx-community/whisper-base.en/resolve/main/onnx/decoder_model_merged_quantized.onnx".into(),
                    sha256: None,
                },
                ModelArtifact {
                    filename: "tokenizer.json".into(),
                    url: "https://huggingface.co/onnx-community/whisper-base.en/resolve/main/tokenizer.json".into(),
                    sha256: None,
                },
            ],
        },
    ]
}

pub fn find_model(id: &str) -> Option<ModelSpec> {
    curated_catalog().into_iter().find(|m| m.id == id)
}

pub fn models_of_kind(kind: ModelKind) -> Vec<ModelSpec> {
    curated_catalog()
        .into_iter()
        .filter(|m| m.kind == kind)
        .collect()
}

/// Every model from the curated catalog whose files are complete on disk.
pub fn installed_models(models_root: &Path) -> Vec<ModelSpec> {
    curated_catalog()
        .into_iter()
        .filter(|model| model.is_installed(models_root))
        .collect()
}

/// Installed models matching `kind` (`Tts`, `Stt`, or `Vad`).
pub fn installed_models_of_kind(models_root: &Path, kind: ModelKind) -> Vec<ModelSpec> {
    installed_models(models_root)
        .into_iter()
        .filter(|m| m.kind == kind)
        .collect()
}

/// Pick a sensible default TTS model when the configured one is missing.
pub fn fallback_default_model(models_root: &Path, excluding: &str) -> Option<ModelSpec> {
    installed_models_of_kind(models_root, ModelKind::Tts)
        .into_iter()
        .find(|model| model.id != excluding)
}

pub fn recommended_models_for_tier(tier: HardwareTier) -> Vec<ModelSpec> {
    curated_catalog()
        .into_iter()
        .filter(|m| m.min_tier <= tier)
        .collect()
}
