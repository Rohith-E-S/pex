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
    ParakeetOnnx,
    SenseVoiceOnnx,
    ParaformerOnnx,
    DolphinOnnx,
    OmnilingualOnnx,
    CohereOnnx,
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
    #[serde(default)]
    pub expected_size: Option<u64>,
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
    /// ISO language codes or human summary (e.g., `["en"]`, `["zh", "en", "ja", "ko", "yue"]`).
    #[serde(default)]
    pub languages: Vec<String>,
    /// Short license label surfaced in pickers (e.g., `"MIT"`, `"Apache-2.0"`, `"Community (non-commercial)"`).
    #[serde(default)]
    pub license: Option<String>,
    /// True when the model emits punctuation and capitalization natively (e.g. Parakeet TDT, SenseVoice, Cohere).
    #[serde(default)]
    pub has_punctuation: bool,
    /// True when AMD MIGraphX 7.2 cannot compile the graph reliably; keep on CPU EP.
    #[serde(default)]
    pub amd_cpu_only: bool,
    /// True when the model ships cache-aware streaming artifacts (e.g., `tokenizer.model`).
    #[serde(default)]
    pub streaming_compatible: bool,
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
            | Self::MoonshineOnnx
            | Self::ParakeetOnnx
            | Self::SenseVoiceOnnx
            | Self::ParaformerOnnx
            | Self::DolphinOnnx
            | Self::OmnilingualOnnx
            | Self::CohereOnnx => None,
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
            Self::ParakeetOnnx => "Parakeet TDT ONNX",
            Self::SenseVoiceOnnx => "SenseVoice ONNX",
            Self::ParaformerOnnx => "Paraformer ONNX",
            Self::DolphinOnnx => "Dolphin ONNX",
            Self::OmnilingualOnnx => "Omnilingual ONNX",
            Self::CohereOnnx => "Cohere Transcribe ONNX",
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

fn art(
    filename: impl Into<String>,
    url: impl Into<String>,
    expected_size: Option<u64>,
    sha256: Option<&str>,
) -> ModelArtifact {
    ModelArtifact {
        filename: filename.into(),
        url: url.into(),
        sha256: sha256.map(str::to_string),
        expected_size,
    }
}

fn kokoro_artifacts(onnx_filename: &str, onnx_sha256: &str) -> Vec<ModelArtifact> {
    let mut artifacts = vec![ModelArtifact {
        filename: onnx_filename.to_string(),
        url: format!("{KOKORO_HF_BASE}/onnx/{onnx_filename}"),
        sha256: Some(onnx_sha256.to_string()),
        expected_size: None,
    }];
    for (voice, sha) in KOKORO_VOICES {
        artifacts.push(ModelArtifact {
            filename: format!("voices/{voice}.bin"),
            url: format!("{KOKORO_HF_BASE}/voices/{voice}.bin"),
            sha256: Some((*sha).to_string()),
            expected_size: None,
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
            languages: vec!["en".into()],
            license: Some("Apache-2.0".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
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
            languages: vec!["en".into()],
            license: Some("Apache-2.0".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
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
            languages: vec!["en".into()],
            license: Some("Apache-2.0".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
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
                    expected_size: None,
                },
                ModelArtifact {
                    filename: "en_US-lessac-medium.onnx.json".into(),
                    url: "https://huggingface.co/rhasspy/piper-voices/resolve/0e65c26a78e9a841beb05f417d0240aca74d38cb/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json".into(),
                    // Not an LFS file in the HF repo, so the tree API exposes
                    // only a git blob id, not a sha256.
                    sha256: None,
                    expected_size: None,
                },
            ],
            languages: vec!["en".into()],
            license: Some("MIT".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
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
            languages: vec!["en".into(), "zh".into()],
            license: Some("MIT".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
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
            languages: vec!["en".into()],
            license: Some("MIT".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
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
            languages: vec!["multilingual".into()],
            license: Some("Apache-2.0".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "chatterbox-expressive".to_string(),
            display_name: "Chatterbox Full (Emotion Exaggeration + Pacing Control)".to_string(),
            kind: ModelKind::Tts,
            engine: EngineKind::Chatterbox,
            runtime: RuntimeKind::PythonUvWorker,
            min_tier: HardwareTier::Tier2MidGpu,
            estimated_ram_mb: 3200,
            estimated_vram_mb: Some(4000),
            sample_rate: 24000,
            supports_native_speed: false,
            voices: vec!["reference".into()],
            artifacts: vec![],
            languages: vec!["en".into()],
            license: Some("MIT".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "chatterbox-multilingual".to_string(),
            display_name: "Chatterbox Multilingual (23 langs incl. hi, Expressive)".to_string(),
            kind: ModelKind::Tts,
            engine: EngineKind::Chatterbox,
            runtime: RuntimeKind::PythonUvWorker,
            min_tier: HardwareTier::Tier2MidGpu,
            estimated_ram_mb: 3400,
            estimated_vram_mb: Some(4400),
            sample_rate: 24000,
            supports_native_speed: false,
            voices: vec!["reference".into()],
            artifacts: vec![],
            languages: vec!["en".into(), "hi".into(), "23 langs".into()],
            license: Some("MIT".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "qwen3-tts-1.7b-customvoice".to_string(),
            display_name: "Qwen3-TTS 1.7B CustomVoice (Emotion Instruct, 10 langs)".to_string(),
            kind: ModelKind::Tts,
            engine: EngineKind::Qwen3Tts,
            runtime: RuntimeKind::PythonUvWorker,
            min_tier: HardwareTier::Tier2MidGpu,
            estimated_ram_mb: 3800,
            estimated_vram_mb: Some(4800),
            sample_rate: 24000,
            supports_native_speed: false,
            voices: vec!["Vivian".into(), "Serena".into(), "Ryan".into(), "Aiden".into()],
            artifacts: vec![],
            languages: vec!["en".into(), "zh".into(), "ja".into(), "ko".into(), "de".into(), "fr".into(), "es".into(), "it".into(), "pt".into(), "ru".into()],
            license: Some("Apache-2.0".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "qwen3-tts-1.7b-voicedesign".to_string(),
            display_name: "Qwen3-TTS 1.7B VoiceDesign (Describe Any Voice)".to_string(),
            kind: ModelKind::Tts,
            engine: EngineKind::Qwen3Tts,
            runtime: RuntimeKind::PythonUvWorker,
            min_tier: HardwareTier::Tier2MidGpu,
            estimated_ram_mb: 3800,
            estimated_vram_mb: Some(4800),
            sample_rate: 24000,
            supports_native_speed: false,
            voices: vec!["default".into()],
            artifacts: vec![],
            languages: vec!["en".into(), "zh".into(), "ja".into(), "ko".into(), "de".into(), "fr".into(), "es".into(), "it".into(), "pt".into(), "ru".into()],
            license: Some("Apache-2.0".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
        },
        // --- Local ONNX VAD & STT (Voxtype-aligned, pinned HF revisions) ---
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
            artifacts: vec![art(
                "silero_vad.onnx",
                "https://huggingface.co/onnx-community/silero-vad/resolve/e71cae966052b992a7eca6b17738916ce0eca4ec/onnx/model.onnx",
                Some(2_243_022),
                Some("a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808"),
            )],
            languages: vec!["any".into()],
            license: Some("MIT".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: true,
        },
        ModelSpec {
            id: "moonshine-tiny-onnx".to_string(),
            display_name: "Moonshine Tiny (ONNX STT, English, quantized)".to_string(),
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
                art(
                    "encoder_model_quantized.onnx",
                    "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/a6da1241cd305dcd64eab1edbd615f2bb9aabb95/onnx/encoder_model_quantized.onnx",
                    Some(7_937_661),
                    Some("c6fc4b7bc5af75c0591fd157a1f3829b533d18e9769a888fd95a62e470dd4f4a"),
                ),
                art(
                    "decoder_model_merged_quantized.onnx",
                    "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/a6da1241cd305dcd64eab1edbd615f2bb9aabb95/onnx/decoder_model_merged_quantized.onnx",
                    Some(20_243_286),
                    Some("eed87831c3a6103534aae7d47a5d485025c659a1323901513961c39fe8a1a367"),
                ),
                art(
                    "tokenizer.json",
                    "https://huggingface.co/onnx-community/moonshine-tiny-ONNX/resolve/a6da1241cd305dcd64eab1edbd615f2bb9aabb95/tokenizer.json",
                    Some(3_761_754),
                    None,
                ),
            ],
            languages: vec!["en".into()],
            license: Some("MIT".into()),
            has_punctuation: false,
            amd_cpu_only: true,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "moonshine-base-onnx".to_string(),
            display_name: "Moonshine Base (ONNX STT, English)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::MoonshineOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 320,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "encoder_model.onnx",
                    "https://huggingface.co/onnx-community/moonshine-base-ONNX/resolve/b1e9b6aae3c3c7298f10c3798393fdf38e8fbbad/onnx/encoder_model.onnx",
                    Some(80_818_781),
                    Some("153e128e7abd64a74ee47f2c3f585c3171c4d46cbb368b032827934c4e01e779"),
                ),
                art(
                    "decoder_model_merged.onnx",
                    "https://huggingface.co/onnx-community/moonshine-base-ONNX/resolve/b1e9b6aae3c3c7298f10c3798393fdf38e8fbbad/onnx/decoder_model_merged.onnx",
                    Some(166_211_345),
                    Some("58778763ca8438963190244d6b26572bdca2cedec56a4b91e828f3f2d69ef3c5"),
                ),
                art(
                    "tokenizer.json",
                    "https://huggingface.co/onnx-community/moonshine-base-ONNX/resolve/b1e9b6aae3c3c7298f10c3798393fdf38e8fbbad/tokenizer.json",
                    Some(3_761_754),
                    None,
                ),
            ],
            languages: vec!["en".into()],
            license: Some("MIT".into()),
            has_punctuation: false,
            amd_cpu_only: true,
            streaming_compatible: false,
        },
        // Note: moonshine-tiny-ja and moonshine-tiny-zh are deliberately omitted
        // because upstream lacks decoder_model_merged.onnx (see Voxtype #694).
        ModelSpec {
            id: "moonshine-base-ja-onnx".to_string(),
            display_name: "Moonshine Base JA (ONNX STT, Japanese)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::MoonshineOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 320,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "encoder_model.onnx",
                    "https://huggingface.co/onnx-community/moonshine-base-ja-ONNX/resolve/9938099e4236f69080f8c299ec12ddacf52d2c58/onnx/encoder_model.onnx",
                    Some(80_836_138),
                    Some("8f4a4ff66b9468e498468ab97138a3a3756bebbb079ef4976638a7a6d759c311"),
                ),
                art(
                    "decoder_model_merged.onnx",
                    "https://huggingface.co/onnx-community/moonshine-base-ja-ONNX/resolve/9938099e4236f69080f8c299ec12ddacf52d2c58/onnx/decoder_model_merged.onnx",
                    Some(166_254_817),
                    Some("8079a3b7cc33de04c05fe77af79f1df7b2e27c2b2c19fefaf6c3195b7dfcc7a7"),
                ),
                art(
                    "tokenizer.json",
                    "https://huggingface.co/onnx-community/moonshine-base-ja-ONNX/resolve/9938099e4236f69080f8c299ec12ddacf52d2c58/tokenizer.json",
                    Some(3_761_751),
                    None,
                ),
            ],
            languages: vec!["ja".into()],
            license: Some("Community (non-commercial)".into()),
            has_punctuation: false,
            amd_cpu_only: true,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "moonshine-base-zh-onnx".to_string(),
            display_name: "Moonshine Base ZH (ONNX STT, Mandarin)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::MoonshineOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 320,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "encoder_model.onnx",
                    "https://huggingface.co/onnx-community/moonshine-base-zh-ONNX/resolve/10d996e742f911aa1e7f3aab9a37dc5a8cc9b0c2/onnx/encoder_model.onnx",
                    Some(80_836_138),
                    Some("0e764cf5002a130c3fc0c64fb33a53e2a8c8c58710920143651f0965f5fc3f72"),
                ),
                art(
                    "decoder_model_merged.onnx",
                    "https://huggingface.co/onnx-community/moonshine-base-zh-ONNX/resolve/10d996e742f911aa1e7f3aab9a37dc5a8cc9b0c2/onnx/decoder_model_merged.onnx",
                    Some(166_254_817),
                    Some("4a339fa4fd946c8b9b6e04171c823ab04cf2435151fd3d48016e8911bbadb058"),
                ),
                art(
                    "tokenizer.json",
                    "https://huggingface.co/onnx-community/moonshine-base-zh-ONNX/resolve/10d996e742f911aa1e7f3aab9a37dc5a8cc9b0c2/tokenizer.json",
                    Some(3_761_751),
                    None,
                ),
            ],
            languages: vec!["zh".into()],
            license: Some("Community (non-commercial)".into()),
            has_punctuation: false,
            amd_cpu_only: true,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "moonshine-tiny-ko-onnx".to_string(),
            display_name: "Moonshine Tiny KO (ONNX STT, Korean)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::MoonshineOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 190,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "encoder_model.onnx",
                    "https://huggingface.co/onnx-community/moonshine-tiny-ko-ONNX/resolve/44c7077f359e1360d34cf288d69742b17135ce50/onnx/encoder_model.onnx",
                    Some(30_897_070),
                    Some("eca6d403468ff9a8749c1943acb0b642eea1cb3fe9f49d2c8081a1efe0ddde9d"),
                ),
                art(
                    "decoder_model_merged.onnx",
                    "https://huggingface.co/onnx-community/moonshine-tiny-ko-ONNX/resolve/44c7077f359e1360d34cf288d69742b17135ce50/onnx/decoder_model_merged.onnx",
                    Some(78_268_401),
                    Some("baf6393236a02585a924ce757958df4c9a988326f77588e82d42279459f9e7fb"),
                ),
                art(
                    "tokenizer.json",
                    "https://huggingface.co/onnx-community/moonshine-tiny-ko-ONNX/resolve/44c7077f359e1360d34cf288d69742b17135ce50/tokenizer.json",
                    Some(3_761_751),
                    None,
                ),
            ],
            languages: vec!["ko".into()],
            license: Some("Community (non-commercial)".into()),
            has_punctuation: false,
            amd_cpu_only: true,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "moonshine-tiny-ar-onnx".to_string(),
            display_name: "Moonshine Tiny AR (ONNX STT, Arabic)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::MoonshineOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 190,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "encoder_model.onnx",
                    "https://huggingface.co/onnx-community/moonshine-tiny-ar-ONNX/resolve/28d27f382a8cb0563379128606270a201ef67c38/onnx/encoder_model.onnx",
                    Some(30_897_070),
                    Some("e94511adddae22c94803971a927fbd7a6d51c0f06ab74bec9e07c7e097e53145"),
                ),
                art(
                    "decoder_model_merged.onnx",
                    "https://huggingface.co/onnx-community/moonshine-tiny-ar-ONNX/resolve/28d27f382a8cb0563379128606270a201ef67c38/onnx/decoder_model_merged.onnx",
                    Some(78_268_401),
                    Some("e8897c0b8c2a000b228bd8e0dc933d6d22082e3488633b8aad17867a4b302cf6"),
                ),
                art(
                    "tokenizer.json",
                    "https://huggingface.co/onnx-community/moonshine-tiny-ar-ONNX/resolve/28d27f382a8cb0563379128606270a201ef67c38/tokenizer.json",
                    Some(3_761_751),
                    None,
                ),
            ],
            languages: vec!["ar".into()],
            license: Some("Community (non-commercial)".into()),
            has_punctuation: false,
            amd_cpu_only: true,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "parakeet-tdt-0.6b-v2-int8".to_string(),
            display_name: "Parakeet TDT 0.6B v2 INT8 (English, punctuated)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::ParakeetOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 900,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "encoder-model.int8.onnx",
                    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45/encoder-model.int8.onnx",
                    Some(636_386_400),
                    Some("4aa078000b297e76b2620d1d07becfb1fd612971845fd3e27fcca35e9114d89d"),
                ),
                art(
                    "decoder_joint-model.int8.onnx",
                    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45/decoder_joint-model.int8.onnx",
                    Some(9_716_793),
                    Some("097d6c656ab40d266b8030c369a4d836934cb7f3aaea7b8827a37784a1b6ee19"),
                ),
                art(
                    "vocab.txt",
                    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45/vocab.txt",
                    Some(9_384),
                    None,
                ),
                art(
                    "config.json",
                    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45/config.json",
                    Some(221),
                    None,
                ),
            ],
            languages: vec!["en".into()],
            license: Some("CC-BY-4.0".into()),
            has_punctuation: true,
            amd_cpu_only: false,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "parakeet-tdt-0.6b-v3-int8".to_string(),
            display_name: "Parakeet TDT 0.6B v3 INT8 (25 European langs, punctuated)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::ParakeetOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 950,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "encoder-model.int8.onnx",
                    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/14bad591109f9512ad41f964d38c55b3c5d4a67e/encoder-model.int8.onnx",
                    Some(636_386_400),
                    Some("9aae7296cc0207f48dab8f983a8a359ec21cf7bdc224d0e70af1a817681cc441"),
                ),
                art(
                    "decoder_joint-model.int8.onnx",
                    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/14bad591109f9512ad41f964d38c55b3c5d4a67e/decoder_joint-model.int8.onnx",
                    Some(23_543_873),
                    Some("4a4a463225c6fb65618ce2d26b4a38e825a372a170b7dcbc1cd23a3e6d6dc5b0"),
                ),
                art(
                    "vocab.txt",
                    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/14bad591109f9512ad41f964d38c55b3c5d4a67e/vocab.txt",
                    Some(93_939),
                    None,
                ),
                art(
                    "config.json",
                    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/14bad591109f9512ad41f964d38c55b3c5d4a67e/config.json",
                    Some(221),
                    None,
                ),
            ],
            languages: vec!["en".into(), "de".into(), "fr".into(), "es".into(), "it".into(), "nl".into(), "pl".into(), "pt".into(), "25 EU langs".into()],
            license: Some("CC-BY-4.0".into()),
            has_punctuation: true,
            amd_cpu_only: false,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "sensevoice-small".to_string(),
            display_name: "SenseVoice Small INT8 (zh/en/ja/ko/yue, ITN)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::SenseVoiceOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 350,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "model.int8.onnx",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/2365baeacb507f821a0c8120fcee3d484dba7a07/model.int8.onnx",
                    Some(239_233_841),
                    Some("c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"),
                ),
                art(
                    "tokens.txt",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/2365baeacb507f821a0c8120fcee3d484dba7a07/tokens.txt",
                    Some(315_894),
                    None,
                ),
            ],
            languages: vec!["zh".into(), "en".into(), "ja".into(), "ko".into(), "yue".into()],
            license: Some("FunASR Model License".into()),
            has_punctuation: true,
            amd_cpu_only: true,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "paraformer-zh".to_string(),
            display_name: "Paraformer ZH INT8 (Mandarin + English)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::ParaformerOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 350,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "model.int8.onnx",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-paraformer-zh-2023-09-14/resolve/def027084691107096b5ebba69785756d63de6c5/model.int8.onnx",
                    Some(243_371_218),
                    Some("f36a0433bcf096bd6d6f11b80a3ac8bed110bdca632fe0d731df8d1a84475945"),
                ),
                art(
                    "tokens.txt",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-paraformer-zh-2023-09-14/resolve/def027084691107096b5ebba69785756d63de6c5/tokens.txt",
                    Some(75_756),
                    None,
                ),
            ],
            languages: vec!["zh".into(), "en".into()],
            license: Some("Apache-2.0".into()),
            has_punctuation: false,
            amd_cpu_only: true,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "paraformer-en".to_string(),
            display_name: "Paraformer EN INT8 (English)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::ParaformerOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 320,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "model.int8.onnx",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-paraformer-en-2024-03-09/resolve/a079ea4836725b361277beaf67aac4683d59c17e/model.int8.onnx",
                    Some(229_772_488),
                    Some("889e95b79b80c62851a091b52fea82eac1fd59ad2b1e28ebee6437838cdd76e3"),
                ),
                art(
                    "tokens.txt",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-paraformer-en-2024-03-09/resolve/a079ea4836725b361277beaf67aac4683d59c17e/tokens.txt",
                    Some(46_872),
                    None,
                ),
            ],
            languages: vec!["en".into()],
            license: Some("Apache-2.0".into()),
            has_punctuation: false,
            amd_cpu_only: true,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "dolphin-base".to_string(),
            display_name: "Dolphin Base INT8 (40+ langs incl. hi/ar/th/vi)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::DolphinOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 240,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "model.int8.onnx",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02/resolve/1f3a53d0ecf658f8b0974e2cfde368eee40732fa/model.int8.onnx",
                    Some(103_729_802),
                    Some("a3aa46c97f3f60f135ff949793cb05fabe7a0b3c484dc2e3cc699d354ee11b76"),
                ),
                art(
                    "tokens.txt",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-dolphin-base-ctc-multi-lang-int8-2025-04-02/resolve/1f3a53d0ecf658f8b0974e2cfde368eee40732fa/tokens.txt",
                    Some(504_662),
                    None,
                ),
            ],
            languages: vec!["en".into(), "zh".into(), "hi".into(), "ar".into(), "th".into(), "vi".into(), "40+ langs".into()],
            license: Some("Apache-2.0".into()),
            has_punctuation: false,
            amd_cpu_only: true,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "omnilingual-300m".to_string(),
            display_name: "Omnilingual 300M (1600+ languages CTC)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::OmnilingualOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier1EntryGpu,
            estimated_ram_mb: 1600,
            estimated_vram_mb: None,
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                art(
                    "model.onnx",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-2025-11-12/resolve/98ab94b2a45a0d13f852c80ae77c52766ac1ea25/model.onnx",
                    Some(1_302_628_362),
                    Some("25f6faecf3f541626e6d3b793103d9544c2f52b0f4f40373b4e2720ac3ff77d5"),
                ),
                art(
                    "tokens.txt",
                    "https://huggingface.co/csukuangfj/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-2025-11-12/resolve/98ab94b2a45a0d13f852c80ae77c52766ac1ea25/tokens.txt",
                    Some(86_423),
                    None,
                ),
            ],
            languages: vec!["1600+ langs".into()],
            license: Some("Apache-2.0".into()),
            has_punctuation: false,
            amd_cpu_only: true,
            streaming_compatible: false,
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
                art(
                    "encoder_model_quantized.onnx",
                    "https://huggingface.co/onnx-community/whisper-tiny.en/resolve/794207fec2761281fe63a23a94b7e9f53a4efbc1/onnx/encoder_model_quantized.onnx",
                    Some(10_124_993),
                    Some("e93ec822f16a8fd264e7de972ad17d615ea7334b75a52d54c50c2e18dd503a25"),
                ),
                art(
                    "decoder_model_merged_quantized.onnx",
                    "https://huggingface.co/onnx-community/whisper-tiny.en/resolve/794207fec2761281fe63a23a94b7e9f53a4efbc1/onnx/decoder_model_merged_quantized.onnx",
                    Some(30_718_858),
                    Some("c0592d0749413c960569e1c7fb806b060d5d18f3ebad4a95cbf9a77dc6e9be52"),
                ),
                art(
                    "tokenizer.json",
                    "https://huggingface.co/onnx-community/whisper-tiny.en/resolve/794207fec2761281fe63a23a94b7e9f53a4efbc1/tokenizer.json",
                    Some(2_405_679),
                    None,
                ),
            ],
            languages: vec!["en".into()],
            license: Some("MIT".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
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
                art(
                    "encoder_model_quantized.onnx",
                    "https://huggingface.co/onnx-community/whisper-base.en/resolve/51eefc0af78b103839eda9e7e4f4186acc6517fe/onnx/encoder_model_quantized.onnx",
                    Some(23_201_320),
                    Some("6e8001198c490bbae018c0044f630c2915efb826bad957006ce36152d0ab2a10"),
                ),
                art(
                    "decoder_model_merged_quantized.onnx",
                    "https://huggingface.co/onnx-community/whisper-base.en/resolve/51eefc0af78b103839eda9e7e4f4186acc6517fe/onnx/decoder_model_merged_quantized.onnx",
                    Some(53_692_803),
                    Some("dd4761a3f7add26afda3512abff4706920404c2517e85a9f2ff090b0c0987909"),
                ),
                art(
                    "tokenizer.json",
                    "https://huggingface.co/onnx-community/whisper-base.en/resolve/51eefc0af78b103839eda9e7e4f4186acc6517fe/tokenizer.json",
                    Some(2_405_679),
                    None,
                ),
            ],
            languages: vec!["en".into()],
            license: Some("MIT".into()),
            has_punctuation: false,
            amd_cpu_only: false,
            streaming_compatible: false,
        },
        ModelSpec {
            id: "cohere-transcribe-q4f16".to_string(),
            display_name: "Cohere Transcribe Q4F16 (14 langs, #1 ASR)".to_string(),
            kind: ModelKind::Stt,
            engine: EngineKind::CohereOnnx,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier1EntryGpu,
            estimated_ram_mb: 1900,
            estimated_vram_mb: Some(1800),
            sample_rate: 16000,
            supports_native_speed: false,
            voices: vec![],
            artifacts: vec![
                // Renamed locally to canonical names; keep .onnx_data shard names intact.
                art(
                    "encoder_model.onnx",
                    "https://huggingface.co/onnx-community/cohere-transcribe-03-2026-ONNX/resolve/31b1c6211c9000d76b077ddd23b74c9090badeba/onnx/encoder_model_q4f16.onnx",
                    Some(1_410_988),
                    Some("81c3369197348c87f28048fcd0cc3fa286b4f63cd950fa52c9756f2ea1c6eefa"),
                ),
                art(
                    "encoder_model_q4f16.onnx_data",
                    "https://huggingface.co/onnx-community/cohere-transcribe-03-2026-ONNX/resolve/31b1c6211c9000d76b077ddd23b74c9090badeba/onnx/encoder_model_q4f16.onnx_data",
                    Some(1_435_501_056),
                    Some("6b9972eaf442a13689096fe27722f493f279e71bd4c6ae15cb6b95364aa6b3d8"),
                ),
                art(
                    "decoder_model_merged.onnx",
                    "https://huggingface.co/onnx-community/cohere-transcribe-03-2026-ONNX/resolve/31b1c6211c9000d76b077ddd23b74c9090badeba/onnx/decoder_model_merged_q4f16.onnx",
                    Some(194_936),
                    Some("4c5c1a993dc715920fb3d46bfeb35350e6edf58ce474ecd6bb150ff58a8055c6"),
                ),
                art(
                    "decoder_model_merged_q4f16.onnx_data",
                    "https://huggingface.co/onnx-community/cohere-transcribe-03-2026-ONNX/resolve/31b1c6211c9000d76b077ddd23b74c9090badeba/onnx/decoder_model_merged_q4f16.onnx_data",
                    Some(97_951_744),
                    Some("d00de89d2b34d61393a0a3460bee1bf418eed2ca0d11be43d3db237e1250358f"),
                ),
                art(
                    "tokenizer.json",
                    "https://huggingface.co/onnx-community/cohere-transcribe-03-2026-ONNX/resolve/31b1c6211c9000d76b077ddd23b74c9090badeba/tokenizer.json",
                    Some(1_152_395),
                    None,
                ),
                art(
                    "tokenizer_config.json",
                    "https://huggingface.co/onnx-community/cohere-transcribe-03-2026-ONNX/resolve/31b1c6211c9000d76b077ddd23b74c9090badeba/tokenizer_config.json",
                    Some(4_549),
                    None,
                ),
                art(
                    "config.json",
                    "https://huggingface.co/onnx-community/cohere-transcribe-03-2026-ONNX/resolve/31b1c6211c9000d76b077ddd23b74c9090badeba/config.json",
                    Some(5_102),
                    None,
                ),
                art(
                    "generation_config.json",
                    "https://huggingface.co/onnx-community/cohere-transcribe-03-2026-ONNX/resolve/31b1c6211c9000d76b077ddd23b74c9090badeba/generation_config.json",
                    Some(233),
                    None,
                ),
                art(
                    "processor_config.json",
                    "https://huggingface.co/onnx-community/cohere-transcribe-03-2026-ONNX/resolve/31b1c6211c9000d76b077ddd23b74c9090badeba/processor_config.json",
                    Some(634),
                    None,
                ),
            ],
            languages: vec!["ar".into(), "de".into(), "el".into(), "en".into(), "es".into(), "fr".into(), "it".into(), "ja".into(), "ko".into(), "nl".into(), "pl".into(), "pt".into(), "vi".into(), "zh".into()],
            license: Some("Apache-2.0".into()),
            has_punctuation: true,
            amd_cpu_only: false,
            streaming_compatible: false,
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn catalog_manifests_are_valid_and_follow_voxtype_rules() {
        let catalog = curated_catalog();
        assert!(!catalog.is_empty());
        let mut seen = HashSet::new();
        for spec in &catalog {
            assert!(seen.insert(&spec.id), "duplicate model id: {}", spec.id);
            assert!(
                !matches!(spec.id.as_str(), "moonshine-tiny-ja" | "moonshine-tiny-zh"),
                "broken upstream export must not be cataloged: {}",
                spec.id
            );
            if spec.runtime == RuntimeKind::NativeOnnx {
                assert!(!spec.artifacts.is_empty(), "empty artifacts: {}", spec.id);
            }
            for art in &spec.artifacts {
                assert!(!art.filename.is_empty(), "empty filename in {}", spec.id);
                assert!(
                    art.url.starts_with("https://"),
                    "non-HTTPS url in {}: {}",
                    spec.id,
                    art.url
                );
                if let Some(sha) = &art.sha256 {
                    assert_eq!(
                        sha.len(),
                        64,
                        "sha256 must be 64 hex chars in {}/{}",
                        spec.id,
                        art.filename
                    );
                    assert!(
                        sha.bytes()
                            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                        "sha256 must be lowercase hex in {}/{}",
                        spec.id,
                        art.filename
                    );
                }
            }
            if spec.kind == ModelKind::Stt {
                assert!(!spec.languages.is_empty(), "missing languages: {}", spec.id);
                assert!(spec.license.is_some(), "missing license: {}", spec.id);
            }
            if matches!(
                spec.engine,
                EngineKind::MoonshineOnnx
                    | EngineKind::SenseVoiceOnnx
                    | EngineKind::ParaformerOnnx
                    | EngineKind::DolphinOnnx
                    | EngineKind::OmnilingualOnnx
            ) {
                assert!(
                    spec.amd_cpu_only,
                    "expected amd_cpu_only=true for {}",
                    spec.id
                );
            }
        }
    }
}
