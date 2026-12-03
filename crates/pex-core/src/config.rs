use crate::{PexError, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeBlockMode {
    Skip,
    Summarize,
    Read,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HygieneConfig {
    pub strip_markdown: bool,
    pub collapse_urls: bool,
    pub code_block_mode: CodeBlockMode,
}

impl Default for HygieneConfig {
    fn default() -> Self {
        Self {
            strip_markdown: true,
            collapse_urls: true,
            code_block_mode: CodeBlockMode::Summarize,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PexConfig {
    pub default_short_model: String,
    pub default_long_model: String,
    pub default_voice: String,
    pub default_speed: f32,
    pub short_text_char_limit: usize,
    pub idle_unload_secs: u64,
    pub audio_drop_secs: u64,
    pub unified_memory_floor_mb: u64,
    pub burst_short_max_chars: usize,
    pub burst_long_window_chars: usize,
    pub chunk0_min_words: usize,
    pub max_cpu_threads: Option<usize>,
    pub hygiene: HygieneConfig,
}

impl Default for PexConfig {
    fn default() -> Self {
        Self {
            default_short_model: "kokoro-82m-int8".to_string(),
            default_long_model: "kokoro-82m-fp16".to_string(),
            default_voice: "af_heart".to_string(),
            default_speed: 1.0,
            short_text_char_limit: 500,
            idle_unload_secs: 60,
            audio_drop_secs: 5,
            unified_memory_floor_mb: 2560,
            burst_short_max_chars: 1800,
            burst_long_window_chars: 4500,
            chunk0_min_words: 18,
            max_cpu_threads: None,
            hygiene: HygieneConfig::default(),
        }
    }
}

impl PexConfig {
    pub fn config_dir() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("pex")
    }

    pub fn config_path() -> PathBuf {
        Self::config_dir().join("config.toml")
    }

    pub fn data_dir() -> PathBuf {
        dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("pex")
    }

    pub fn models_dir() -> PathBuf {
        Self::data_dir().join("models")
    }

    pub fn voices_dir() -> PathBuf {
        Self::data_dir().join("voices")
    }

    pub fn workers_dir() -> PathBuf {
        Self::data_dir().join("workers")
    }

    pub fn venvs_dir() -> PathBuf {
        Self::data_dir().join("venvs")
    }

    pub fn runtime_dir() -> PathBuf {
        dirs::runtime_dir()
            .or_else(|| std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join("pex")
    }

    pub fn socket_path() -> PathBuf {
        Self::runtime_dir().join("pex.sock")
    }

    pub fn load_or_default() -> Result<Self> {
        let path = Self::config_path();
        if !path.exists() {
            return Ok(Self::default());
        }
        Self::load_from(&path)
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        toml::from_str(&raw).map_err(|e| PexError::Config(e.to_string()))
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let raw = toml::to_string_pretty(self).map_err(|e| PexError::Config(e.to_string()))?;
        std::fs::write(path, raw)?;
        Ok(())
    }
}
