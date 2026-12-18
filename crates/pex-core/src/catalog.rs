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

impl EngineKind {
    /// Directory / CLI slug for Python sidecar engines; `None` for native ONNX engines.
    pub fn worker_slug(self) -> Option<&'static str> {
        match self {
            Self::F5Tts => Some("f5-tts"),
            Self::Chatterbox => Some("chatterbox"),
            Self::Qwen3Tts => Some("qwen3"),
            Self::Kokoro | Self::Piper => None,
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
        })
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
            voices: vec!["af_heart".into()],
            artifacts: vec![
                ModelArtifact {
                    filename: "model_quantized.onnx".into(),
                    url: "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/onnx/model_quantized.onnx".into(),
                    // LFS oid (= sha256 of the file bytes) from the HF tree API.
                    sha256: Some(
                        "fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478".into(),
                    ),
                },
                ModelArtifact {
                    filename: "voices/af_heart.bin".into(),
                    url: "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_heart.bin".into(),
                    sha256: Some(
                        "d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b".into(),
                    ),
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
            voices: vec!["af_heart".into()],
            artifacts: vec![
                ModelArtifact {
                    filename: "model_fp16.onnx".into(),
                    url: "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/onnx/model_fp16.onnx".into(),
                    sha256: Some(
                        "ba4527a874b42b21e35f468c10d326fdff3c7fc8cac1f85e9eb6c0dfc35c334a".into(),
                    ),
                },
                ModelArtifact {
                    filename: "voices/af_heart.bin".into(),
                    url: "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_heart.bin".into(),
                    sha256: Some(
                        "d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b".into(),
                    ),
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
                ("model.onnx", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/onnx/model.onnx", "8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb"),
                ("voices/af_heart.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_heart.bin", "d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b"),
                ("voices/af_bella.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_bella.bin", "e219f941ba4ee32d1882fa2a4470104a35fd78f3f1fd60ae6862263a20b37904"),
                ("voices/af_nova.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_nova.bin", "18778272caa0d0eebaea251c35fd635f038434f9eee5e691d02a174bd328414f"),
                ("voices/af_sky.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/af_sky.bin", "4435255c9744f3f31659e0d714ab7689bf65d9e77ec1cce060f083912614f0b9"),
                ("voices/am_michael.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/am_michael.bin", "c3cb357f5b6721e8510a736083912120e5fd4ab3d7a6fccb37453beff9e7d51e"),
                ("voices/am_adam.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/am_adam.bin", "162b035ed91cfc48b6046982184c645f72edcdd1b82843347f605d7bf7b15716"),
                ("voices/bf_emma.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/bf_emma.bin", "669fe0647f9dd04fcab92f1439a40eeb4c8b4ab1f82e4996fe3d918ce4a63b73"),
                ("voices/bm_george.bin", "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/voices/bm_george.bin", "b52ea778aac084afde71fd74f70219348c0008bbdeff727223af42d061454bc5"),
            ]
            .into_iter()
            .map(|(filename, url, sha256)| ModelArtifact {
                filename: filename.to_string(),
                url: url.to_string(),
                sha256: Some(sha256.to_string()),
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
