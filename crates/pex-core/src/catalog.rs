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
            return dir.exists();
        }
        self.artifacts
            .iter()
            .all(|art| dir.join(&art.filename).is_file())
    }
}

pub fn curated_catalog() -> Vec<ModelSpec> {
    vec![
        ModelSpec {
            id: "kokoro-82m-int8".to_string(),
            display_name: "Kokoro 82M (INT8 ONNX)".to_string(),
            engine: EngineKind::Kokoro,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 380,
            estimated_vram_mb: None,
            sample_rate: 24000,
            supports_native_speed: true,
            voices: vec![
                "af_heart".into(),
                "af_bella".into(),
                "am_adam".into(),
                "bf_emma".into(),
            ],
            artifacts: vec![
                ModelArtifact {
                    filename: "model_quantized.onnx".into(),
                    url: "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/onnx/model_quantized.onnx".into(),
                    sha256: None,
                },
                ModelArtifact {
                    filename: "voices/af_heart.bin".into(),
                    url: "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/af_heart.bin".into(),
                    sha256: None,
                },
            ],
        },
        ModelSpec {
            id: "kokoro-82m-fp16".to_string(),
            display_name: "Kokoro 82M (FP16 ONNX)".to_string(),
            engine: EngineKind::Kokoro,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier1EntryGpu,
            estimated_ram_mb: 650,
            estimated_vram_mb: Some(750),
            sample_rate: 24000,
            supports_native_speed: true,
            voices: vec![
                "af_heart".into(),
                "af_bella".into(),
                "am_adam".into(),
                "bf_emma".into(),
            ],
            artifacts: vec![
                ModelArtifact {
                    filename: "model_fp16.onnx".into(),
                    url: "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/onnx/model_fp16.onnx".into(),
                    sha256: None,
                },
                ModelArtifact {
                    filename: "voices/af_heart.bin".into(),
                    url: "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/af_heart.bin".into(),
                    sha256: None,
                },
            ],
        },
        ModelSpec {
            id: "kokoro-82m-fp32".to_string(),
            display_name: "Kokoro 82M (FP32 Studio Quality)".to_string(),
            engine: EngineKind::Kokoro,
            runtime: RuntimeKind::NativeOnnx,
            min_tier: HardwareTier::Tier0Cpu,
            estimated_ram_mb: 700,
            estimated_vram_mb: None,
            sample_rate: 24000,
            supports_native_speed: true,
            voices: vec![
                "af_heart".into(),
                "af_bella".into(),
                "af_nova".into(),
                "af_sky".into(),
                "am_michael".into(),
                "am_adam".into(),
                "bf_emma".into(),
                "bm_george".into(),
            ],
            artifacts: [
                ("model.onnx", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/onnx/model.onnx"),
                ("voices/af_heart.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/af_heart.bin"),
                ("voices/af_bella.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/af_bella.bin"),
                ("voices/af_nova.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/af_nova.bin"),
                ("voices/af_sky.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/af_sky.bin"),
                ("voices/am_michael.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/am_michael.bin"),
                ("voices/am_adam.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/am_adam.bin"),
                ("voices/bf_emma.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/bf_emma.bin"),
                ("voices/bm_george.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/voices/bm_george.bin"),
            ]
            .into_iter()
            .map(|(filename, url)| ModelArtifact {
                filename: filename.to_string(),
                url: url.to_string(),
                sha256: None,
            })
            .collect(),
        },
        ModelSpec {
            id: "piper-en-us-lessac".to_string(),
            display_name: "Piper Lessac Medium (ONNX)".to_string(),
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
                    url: "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx".into(),
                    sha256: None,
                },
                ModelArtifact {
                    filename: "en_US-lessac-medium.onnx.json".into(),
                    url: "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json".into(),
                    sha256: None,
                },
            ],
        },
        ModelSpec {
            id: "f5-tts-fp16".to_string(),
            display_name: "F5-TTS Flow Matching (Zero-Shot Cloning)".to_string(),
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
    ]
}

pub fn find_model(id: &str) -> Option<ModelSpec> {
    curated_catalog().into_iter().find(|m| m.id == id)
}

/// Every model from the curated catalog whose files are complete on disk.
pub fn installed_models(models_root: &Path) -> Vec<ModelSpec> {
    curated_catalog()
        .into_iter()
        .filter(|model| model.is_installed(models_root))
        .collect()
}

/// Pick a sensible default model when the configured one is missing.
pub fn fallback_default_model(models_root: &Path, excluding: &str) -> Option<ModelSpec> {
    installed_models(models_root)
        .into_iter()
        .find(|model| model.id != excluding)
}

pub fn recommended_models_for_tier(tier: HardwareTier) -> Vec<ModelSpec> {
    curated_catalog()
        .into_iter()
        .filter(|m| m.min_tier <= tier)
        .collect()
}
