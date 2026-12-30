use crate::{PexError, Result};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeBlockMode {
    Skip,
    Summarize,
    Read,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VoiceMode {
    #[default]
    HandsFree,
    PushToTalk,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TtsStylePreset {
    Natural,
    #[default]
    Conversational,
    Expressive,
    Calm,
    Storyteller,
}

impl TtsStylePreset {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Natural => "natural",
            Self::Conversational => "conversational",
            Self::Expressive => "expressive",
            Self::Calm => "calm",
            Self::Storyteller => "storyteller",
        }
    }

    pub fn default_exaggeration(self) -> f32 {
        match self {
            Self::Natural => 0.50,
            Self::Conversational => 0.65,
            Self::Expressive => 0.85,
            Self::Calm => 0.35,
            Self::Storyteller => 0.75,
        }
    }

    pub fn default_cfg_weight(self) -> f32 {
        match self {
            Self::Natural => 0.50,
            Self::Conversational => 0.40,
            Self::Expressive => 0.30,
            Self::Calm => 0.55,
            Self::Storyteller => 0.35,
        }
    }

    pub fn default_temperature(self) -> f32 {
        match self {
            Self::Natural => 0.80,
            Self::Conversational => 0.85,
            Self::Expressive => 0.95,
            Self::Calm => 0.70,
            Self::Storyteller => 0.90,
        }
    }

    pub fn default_instruct(self) -> &'static str {
        match self {
            Self::Natural => "Speak clearly in a natural, relaxed human tone.",
            Self::Conversational => {
                "Speak warmly and naturally like a helpful friend in conversation, with gentle emphasis, varied pitch, and breathing pauses."
            }
            Self::Expressive => {
                "Speak with rich emotional warmth, lively intonation, dynamic pacing, and natural human pauses."
            }
            Self::Calm => {
                "Speak softly and calmly at a steady, reassuring pace with smooth phrasing."
            }
            Self::Storyteller => {
                "Speak like an engaging storyteller with expressive cadence, clear dramatic pauses, and warm intonation."
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DictationInjectMode {
    #[default]
    Auto,
    Wtype,
    Clipboard,
    Ydotool,
    Xdotool,
    ClipboardOnly,
}

impl DictationInjectMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Wtype => "wtype",
            Self::Clipboard => "clipboard",
            Self::Ydotool => "ydotool",
            Self::Xdotool => "xdotool",
            Self::ClipboardOnly => "clipboard_only",
        }
    }
}

impl std::fmt::Display for DictationInjectMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for DictationInjectMode {
    type Err = PexError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "wtype" => Ok(Self::Wtype),
            "clipboard" => Ok(Self::Clipboard),
            "ydotool" => Ok(Self::Ydotool),
            "xdotool" => Ok(Self::Xdotool),
            "clipboard_only" | "clipboard-only" => Ok(Self::ClipboardOnly),
            other => Err(PexError::Config(format!(
                "unknown dictation_inject_mode: {other:?}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SpokenMode {
    #[default]
    Full,
    Concise,
    Summary,
}

impl SpokenMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Concise => "concise",
            Self::Summary => "summary",
        }
    }
}

impl std::fmt::Display for SpokenMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for SpokenMode {
    type Err = PexError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" => Ok(Self::Full),
            "concise" => Ok(Self::Concise),
            "summary" => Ok(Self::Summary),
            other => Err(PexError::Config(format!("unknown spoken_mode: {other:?}"))),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AgentProfile {
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub speed: Option<f32>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub spoken_mode: Option<SpokenMode>,
    #[serde(default)]
    pub announce_prefix: Option<bool>,
}

/// Human-readable spoken label for a coding agent identifier.
pub fn default_agent_label(agent_id: &str) -> String {
    let trimmed = agent_id.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "claude" | "claude-code" | "claudecode" => "Claude".to_string(),
        "codex" => "Codex".to_string(),
        "antigravity" => "Antigravity".to_string(),
        "t3code" | "t3-code" | "t3" => "T3 Code".to_string(),
        other => {
            let mut words = Vec::new();
            for part in other.split(['-', '_', ' ', '.']) {
                let cleaned: String = part.chars().filter(|c| c.is_alphanumeric()).collect();
                if cleaned.is_empty() {
                    continue;
                }
                let mut chars = cleaned.chars();
                if let Some(first) = chars.next() {
                    let mut word = String::new();
                    for u in first.to_uppercase() {
                        word.push(u);
                    }
                    word.push_str(chars.as_str());
                    words.push(word);
                }
            }
            if words.is_empty() {
                "Agent".to_string()
            } else {
                words.join(" ")
            }
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_agent_reply_max_sentences() -> usize {
    3
}

fn default_inject_offer_settle_ms() -> u64 {
    30
}

fn default_inject_restore_settle_ms() -> u64 {
    150
}

fn default_inject_submit_settle_ms() -> u64 {
    60
}

fn default_barge_in_confirm_ms() -> u32 {
    300
}

fn default_duck_gain() -> f32 {
    0.20
}

fn default_dead_input_timeout_ms() -> u64 {
    5_000
}

fn default_silence_timeout_ms() -> u64 {
    600
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PexConfig {
    pub default_model: String,
    pub default_voice: String,
    pub default_speed: f32,
    pub idle_unload_secs: u64,
    pub audio_drop_secs: u64,
    pub unified_memory_floor_mb: u64,
    pub burst_short_max_chars: usize,
    pub burst_long_window_chars: usize,
    pub max_cpu_threads: Option<usize>,
    pub hygiene: HygieneConfig,
    /// Optional preferred local STT model id (`None` auto-selects installed supported model).
    #[serde(default)]
    pub default_stt_model: Option<String>,
    #[serde(default)]
    pub voice_mode: VoiceMode,
    #[serde(default = "default_true")]
    pub barge_in_enabled: bool,
    #[serde(default = "default_barge_in_confirm_ms")]
    pub barge_in_confirm_ms: u32,
    #[serde(default = "default_duck_gain")]
    pub duck_gain: f32,
    #[serde(default = "default_dead_input_timeout_ms")]
    pub dead_input_timeout_ms: u64,
    #[serde(default = "default_true")]
    pub keep_failed_recordings: bool,
    #[serde(default = "default_silence_timeout_ms")]
    pub silence_timeout_ms: u64,
    #[serde(default = "default_true")]
    pub show_transcript_captions: bool,
    #[serde(default)]
    pub streaming_partials: bool,
    /// Expressiveness preset driving Chatterbox/Qwen3-TTS defaults.
    #[serde(default)]
    pub tts_style_preset: TtsStylePreset,
    /// Optional Chatterbox exaggeration override (`0.25..=2.0`).
    #[serde(default)]
    pub tts_exaggeration: Option<f32>,
    /// Optional Chatterbox cfg_weight override (`0.0..=1.0`, lower = slower/more expressive).
    #[serde(default)]
    pub tts_cfg_weight: Option<f32>,
    /// Optional sampling temperature override (`0.05..=2.0`).
    #[serde(default)]
    pub tts_temperature: Option<f32>,
    /// Optional natural-language style/emotion prompt for Qwen3-TTS (`instruct`).
    #[serde(default)]
    pub tts_instruct: Option<String>,
    /// Insert natural punctuation-aware pauses between native TTS sentence batches.
    #[serde(default = "default_true")]
    pub natural_pauses: bool,
    /// Method used to inject dictated text into the focused application.
    #[serde(default)]
    pub dictation_inject_mode: DictationInjectMode,
    /// Press Enter automatically after injecting dictated text.
    #[serde(default)]
    pub dictation_auto_submit: bool,
    /// Append a trailing space after injected dictation when non-empty.
    #[serde(default = "default_true")]
    pub dictation_trailing_space: bool,
    /// Restore the previous clipboard contents after clipboard-based injection.
    #[serde(default = "default_true")]
    pub dictation_restore_clipboard: bool,
    /// Play subtle audio earcon cues for voice state transitions.
    #[serde(default = "default_true")]
    pub earcons_enabled: bool,
    /// Verbosity level used when speaking coding-agent replies aloud.
    #[serde(default)]
    pub spoken_mode: SpokenMode,
    /// Sentence cap for `SpokenMode::Concise` (`0` = unlimited).
    #[serde(default = "default_agent_reply_max_sentences")]
    pub agent_reply_max_sentences: usize,
    /// Recognize trailing voice commands (`scratch that`, `send it`, `submit`, etc.).
    #[serde(default = "default_true")]
    pub dictation_voice_commands: bool,
    /// Strip standalone hesitation fillers (`um`, `uh`, `er`, `erm`, `ah`) from dictation.
    #[serde(default = "default_true")]
    pub dictation_strip_fillers: bool,
    /// Case-insensitive word-boundary replacement map applied to dictated text.
    #[serde(default)]
    pub dictation_dictionary: std::collections::BTreeMap<String, String>,
    /// Prepend the agent's spoken label (`"Claude: ..."`) before agent replies.
    #[serde(default)]
    pub agent_announce_prefix: bool,
    /// Wait (ms) after writing clipboard before sending the paste chord.
    #[serde(default = "default_inject_offer_settle_ms")]
    pub inject_offer_settle_ms: u64,
    /// Wait (ms) after pasting before restoring the previous clipboard contents.
    #[serde(default = "default_inject_restore_settle_ms")]
    pub inject_restore_settle_ms: u64,
    /// Wait (ms) after pasting before sending Return on auto-submit.
    #[serde(default = "default_inject_submit_settle_ms")]
    pub inject_submit_settle_ms: u64,
    /// Per-agent voice/model/speed/verbosity overrides keyed by agent id.
    #[serde(default)]
    pub agent_profiles: std::collections::BTreeMap<String, AgentProfile>,
}

impl Default for PexConfig {
    fn default() -> Self {
        Self {
            default_model: "kokoro-82m-int8".to_string(),
            default_voice: "af_heart".to_string(),
            default_speed: 1.0,
            idle_unload_secs: 60,
            audio_drop_secs: 5,
            unified_memory_floor_mb: 2560,
            burst_short_max_chars: 1800,
            burst_long_window_chars: 4500,
            max_cpu_threads: None,
            hygiene: HygieneConfig::default(),
            default_stt_model: None,
            voice_mode: VoiceMode::HandsFree,
            barge_in_enabled: true,
            barge_in_confirm_ms: default_barge_in_confirm_ms(),
            duck_gain: default_duck_gain(),
            dead_input_timeout_ms: default_dead_input_timeout_ms(),
            keep_failed_recordings: true,
            silence_timeout_ms: default_silence_timeout_ms(),
            show_transcript_captions: true,
            streaming_partials: false,
            tts_style_preset: TtsStylePreset::Conversational,
            tts_exaggeration: None,
            tts_cfg_weight: None,
            tts_temperature: None,
            tts_instruct: None,
            natural_pauses: true,
            dictation_inject_mode: DictationInjectMode::Auto,
            dictation_auto_submit: false,
            dictation_trailing_space: true,
            dictation_restore_clipboard: true,
            earcons_enabled: true,
            spoken_mode: SpokenMode::Full,
            agent_reply_max_sentences: default_agent_reply_max_sentences(),
            dictation_voice_commands: true,
            dictation_strip_fillers: true,
            dictation_dictionary: std::collections::BTreeMap::new(),
            agent_announce_prefix: false,
            inject_offer_settle_ms: default_inject_offer_settle_ms(),
            inject_restore_settle_ms: default_inject_restore_settle_ms(),
            inject_submit_settle_ms: default_inject_submit_settle_ms(),
            agent_profiles: std::collections::BTreeMap::new(),
        }
    }
}

impl PexConfig {
    pub fn config_dir() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("pex")
    }

    pub fn config_path() -> PathBuf {
        Self::config_dir().join("config.toml")
    }

    pub fn data_dir() -> PathBuf {
        dirs::data_local_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("pex")
    }

    /// XDG user applications directory (`$XDG_DATA_HOME/applications`) where
    /// desktop entries are discovered. Errors instead of falling back to `.` or
    /// `/tmp` so launcher installation never writes into an unexpected tree.
    pub fn desktop_applications_dir() -> Result<PathBuf> {
        dirs::data_local_dir()
            .map(|dir| dir.join("applications"))
            .ok_or_else(|| {
                PexError::Config(
                    "cannot determine the local data dir (set XDG_DATA_HOME or HOME)".into(),
                )
            })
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
            .or_else(|| {
                std::env::var_os("XDG_RUNTIME_DIR")
                    .map(PathBuf::from)
                    .filter(|p| p.is_absolute())
            })
            .unwrap_or_else(|| {
                #[cfg(unix)]
                let suffix = {
                    // SAFETY: geteuid takes no arguments and cannot fail.
                    let uid = unsafe { libc::geteuid() };
                    format!("pex-{uid}")
                };
                #[cfg(not(unix))]
                let suffix = "pex".to_string();
                std::env::temp_dir().join(suffix)
            })
            .join("pex")
    }

    pub fn socket_path() -> PathBuf {
        Self::runtime_dir().join("pex.sock")
    }

    pub fn load_or_default() -> Result<Self> {
        match Self::load_from(&Self::config_path()) {
            Ok(config) => Ok(config),
            Err(PexError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e),
        }
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        let raw = read_capped_string(path, MAX_CONFIG_BYTES)?;
        let mut value: toml::Value =
            toml::from_str(&raw).map_err(|e| PexError::Config(e.to_string()))?;
        migrate_legacy_model_keys(&mut value);
        reject_unknown_config_keys(&value)?;
        let config: Self = value
            .try_into()
            .map_err(|e: toml::de::Error| PexError::Config(e.to_string()))?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        if self.default_model.trim().is_empty() {
            return Err(PexError::Config("default_model must not be empty".into()));
        }
        if !self.default_speed.is_finite() || self.default_speed <= 0.0 || self.default_speed > 4.0
        {
            return Err(PexError::Config(format!(
                "default_speed must be in (0.0, 4.0], got {}",
                self.default_speed
            )));
        }
        if self.idle_unload_secs == 0 {
            return Err(PexError::Config(
                "idle_unload_secs must be greater than 0".into(),
            ));
        }
        if self.audio_drop_secs == 0 {
            return Err(PexError::Config(
                "audio_drop_secs must be greater than 0".into(),
            ));
        }
        if self.burst_short_max_chars == 0
            || self.burst_long_window_chars < self.burst_short_max_chars
        {
            return Err(PexError::Config(
                "burst_short_max_chars must be > 0 and <= burst_long_window_chars".into(),
            ));
        }
        if self.max_cpu_threads == Some(0) {
            return Err(PexError::Config(
                "max_cpu_threads must be >= 1 when set".into(),
            ));
        }
        if !self.duck_gain.is_finite() || self.duck_gain <= 0.0 || self.duck_gain > 1.0 {
            return Err(PexError::Config(format!(
                "duck_gain must be in (0.0, 1.0], got {}",
                self.duck_gain
            )));
        }
        if let Some(ex) = self.tts_exaggeration
            && (!ex.is_finite() || !(0.25..=2.0).contains(&ex))
        {
            return Err(PexError::Config(format!(
                "tts_exaggeration must be in [0.25, 2.0], got {ex}"
            )));
        }
        if let Some(cfg) = self.tts_cfg_weight
            && (!cfg.is_finite() || !(0.0..=1.0).contains(&cfg))
        {
            return Err(PexError::Config(format!(
                "tts_cfg_weight must be in [0.0, 1.0], got {cfg}"
            )));
        }
        if let Some(temp) = self.tts_temperature
            && (!temp.is_finite() || !(0.05..=2.0).contains(&temp))
        {
            return Err(PexError::Config(format!(
                "tts_temperature must be in [0.05, 2.0], got {temp}"
            )));
        }
        for (name, ms) in [
            ("inject_offer_settle_ms", self.inject_offer_settle_ms),
            ("inject_restore_settle_ms", self.inject_restore_settle_ms),
            ("inject_submit_settle_ms", self.inject_submit_settle_ms),
        ] {
            if ms > 5_000 {
                return Err(PexError::Config(format!(
                    "{name} must be <= 5000 ms, got {ms}"
                )));
            }
        }
        for key in self.dictation_dictionary.keys() {
            if key.trim().is_empty() {
                return Err(PexError::Config(
                    "dictation_dictionary keys must not be empty".into(),
                ));
            }
        }
        for (agent_id, profile) in &self.agent_profiles {
            if agent_id.trim().is_empty() {
                return Err(PexError::Config(
                    "agent_profiles keys must not be empty".into(),
                ));
            }
            if let Some(speed) = profile.speed
                && (!speed.is_finite() || !(0.5..=3.0).contains(&speed))
            {
                return Err(PexError::Config(format!(
                    "agent_profiles.{agent_id}.speed must be in [0.5, 3.0], got {speed}"
                )));
            }
        }
        Ok(())
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let raw = toml::to_string_pretty(self).map_err(|e| PexError::Config(e.to_string()))?;
        atomic_write(path, raw.as_bytes())
    }
}

/// Cap for user config/store files read whole (config.toml, voices.json).
pub(crate) const MAX_CONFIG_BYTES: u64 = 4 * 1024 * 1024;

/// Read a whole text file with a hard size cap, refusing oversized input
/// instead of slurping it into memory. Missing files surface as
/// `PexError::Io(NotFound)` so callers can distinguish "absent" (defaults)
/// from "present but unreadable" (error).
pub(crate) fn read_capped_string(path: &Path, cap: u64) -> Result<String> {
    use std::io::Read as _;
    let mut file = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    (&mut file).take(cap + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > cap {
        return Err(PexError::Config(format!(
            "file too large: {} exceeds the {cap} byte limit",
            path.display()
        )));
    }
    String::from_utf8(bytes)
        .map_err(|e| PexError::Config(format!("{} is not valid UTF-8: {e}", path.display())))
}

/// Write `contents` to `path` atomically: a unique temp file in the same
/// directory (`create_new`, pid + counter suffix) renamed over the target,
/// so a crash mid-write can never corrupt the existing file.
pub fn atomic_write(path: &Path, contents: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "pex-data".to_string());
    loop {
        let counter = COUNTER.fetch_add(1, Ordering::SeqCst);
        let tmp = path.with_file_name(format!(".{file_name}.tmp-{pid}-{counter}"));
        let mut file = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        };
        let result = file.write_all(contents).and_then(|()| file.sync_all());
        drop(file);
        let result = result.and_then(|()| std::fs::rename(&tmp, path));
        if let Err(error) = result {
            let _ = std::fs::remove_file(&tmp);
            return Err(error.into());
        }
        return Ok(());
    }
}

/// Older configs stored two independent default models (`default_short_model` and
/// `default_long_model`), which let the Studio display more than one "Default".
/// Collapse those into the single `default_model` key, preferring the long-form
/// model because that is the one used for whole-document playback.
fn migrate_legacy_model_keys(value: &mut toml::Value) {
    let Some(table) = value.as_table_mut() else {
        return;
    };
    if !table.contains_key("default_model") {
        let legacy = table
            .get("default_long_model")
            .or_else(|| table.get("default_short_model"))
            .and_then(toml::Value::as_str)
            .map(str::to_string);
        if let Some(model) = legacy {
            table.insert("default_model".into(), toml::Value::String(model));
        }
    }
    table.remove("default_short_model");
    table.remove("default_long_model");
    // Dead keys from older versions: dropped silently so stale configs load.
    table.remove("short_text_char_limit");
}

/// Fail loudly on keys this version does not know: a typo'd key (`defualt_model`)
/// would otherwise be ignored and read as "my setting does nothing".
/// Known-removed legacy keys are stripped by [`migrate_legacy_model_keys`]
/// before this runs, so they never reach the rejection list.
fn reject_unknown_config_keys(value: &toml::Value) -> Result<()> {
    const TOP_LEVEL: &[&str] = &[
        "default_model",
        "default_voice",
        "default_speed",
        "idle_unload_secs",
        "audio_drop_secs",
        "unified_memory_floor_mb",
        "burst_short_max_chars",
        "burst_long_window_chars",
        "max_cpu_threads",
        "hygiene",
        "default_stt_model",
        "voice_mode",
        "barge_in_enabled",
        "barge_in_confirm_ms",
        "duck_gain",
        "dead_input_timeout_ms",
        "keep_failed_recordings",
        "silence_timeout_ms",
        "show_transcript_captions",
        "streaming_partials",
        "tts_style_preset",
        "tts_exaggeration",
        "tts_cfg_weight",
        "tts_temperature",
        "tts_instruct",
        "natural_pauses",
        "dictation_inject_mode",
        "dictation_auto_submit",
        "dictation_trailing_space",
        "dictation_restore_clipboard",
        "earcons_enabled",
        "spoken_mode",
        "agent_reply_max_sentences",
        "dictation_voice_commands",
        "dictation_strip_fillers",
        "dictation_dictionary",
        "agent_announce_prefix",
        "inject_offer_settle_ms",
        "inject_restore_settle_ms",
        "inject_submit_settle_ms",
        "agent_profiles",
    ];
    const HYGIENE: &[&str] = &["strip_markdown", "collapse_urls", "code_block_mode"];
    let Some(table) = value.as_table() else {
        return Ok(());
    };
    let mut unknown: Vec<String> = table
        .keys()
        .filter(|key| !TOP_LEVEL.contains(&key.as_str()))
        .cloned()
        .collect();
    if let Some(hygiene) = table.get("hygiene").and_then(toml::Value::as_table) {
        unknown.extend(
            hygiene
                .keys()
                .filter(|key| !HYGIENE.contains(&key.as_str()))
                .map(|key| format!("hygiene.{key}")),
        );
    }
    if unknown.is_empty() {
        Ok(())
    } else {
        Err(PexError::Config(format!(
            "unknown config key(s): {} (possible typo; remove or fix them)",
            unknown.join(", ")
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_short_and_long_defaults_collapse_to_one() {
        let dir = std::env::temp_dir().join(format!("pex-config-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        let legacy = toml::to_string_pretty(&PexConfig::default())
            .unwrap()
            .replace("default_model = \"kokoro-82m-int8\"\n", "")
            .replace(
                "[hygiene]",
                "default_short_model = \"kokoro-82m-int8\"\ndefault_long_model = \"kokoro-82m-fp16\"\n\n[hygiene]",
            );
        std::fs::write(&path, legacy).unwrap();
        let config = PexConfig::load_from(&path).unwrap();
        assert_eq!(config.default_model, "kokoro-82m-fp16");

        let saved = dir.join("roundtrip.toml");
        config.save_to(&saved).unwrap();
        let raw = std::fs::read_to_string(&saved).unwrap();
        assert!(raw.contains("default_model = \"kokoro-82m-fp16\""));
        assert!(!raw.contains("default_short_model"));
        assert!(!raw.contains("default_long_model"));
        assert_eq!(
            PexConfig::load_from(&saved).unwrap().default_model,
            config.default_model
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_with_removed_short_text_char_limit_still_loads() {
        // The key was removed as dead config; a stale config file that still
        // carries it must load (serde ignores unknown keys) and drop it on save.
        let dir = std::env::temp_dir().join(format!(
            "pex-config-removed-key-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        let stale = toml::to_string_pretty(&PexConfig::default())
            .unwrap()
            .replace("[hygiene]", "short_text_char_limit = 12345\n\n[hygiene]");
        assert!(stale.contains("short_text_char_limit = 12345"));
        std::fs::write(&path, stale).unwrap();
        let config = PexConfig::load_from(&path).unwrap();
        assert_eq!(config.default_model, "kokoro-82m-int8");
        let saved = dir.join("roundtrip.toml");
        config.save_to(&saved).unwrap();
        let raw = std::fs::read_to_string(&saved).unwrap();
        assert!(!raw.contains("short_text_char_limit"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_config_keys_are_rejected_as_typos() {
        let dir = std::env::temp_dir().join(format!("pex-config-typo-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        let typo = toml::to_string_pretty(&PexConfig::default())
            .unwrap()
            .replace("default_model =", "defualt_model =");
        std::fs::write(&path, typo).unwrap();
        let err = PexConfig::load_from(&path).unwrap_err();
        assert!(err.to_string().contains("defualt_model"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_config_has_a_single_default_model() {
        let config = PexConfig::default();
        assert_eq!(config.default_model, "kokoro-82m-int8");
    }

    #[test]
    fn save_to_replaces_atomically_without_leaving_temp_files() {
        let dir = std::env::temp_dir().join(format!("pex-atomic-test-{}", std::process::id()));
        let path = dir.join("config.toml");
        let mut config = PexConfig::default();
        config.save_to(&path).unwrap();
        config.default_model = "kokoro-82m-fp16".to_string();
        config.save_to(&path).unwrap();
        assert_eq!(
            PexConfig::load_from(&path).unwrap().default_model,
            "kokoro-82m-fp16"
        );
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains(".tmp-"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "temp files left behind: {leftovers:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dictation_and_spoken_enums_and_legacy_config_defaults() {
        assert_eq!(
            "clipboard_only".parse::<DictationInjectMode>().unwrap(),
            DictationInjectMode::ClipboardOnly
        );
        assert_eq!(
            "clipboard-only".parse::<DictationInjectMode>().unwrap(),
            DictationInjectMode::ClipboardOnly
        );
        assert!("bogus".parse::<DictationInjectMode>().is_err());
        assert_eq!(
            "summary".parse::<SpokenMode>().unwrap(),
            SpokenMode::Summary
        );
        assert!("bogus".parse::<SpokenMode>().is_err());

        let dir = std::env::temp_dir().join(format!("pex-config-dict-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        // Omit all 7 new fields to verify backward-compatible deserialization.
        let legacy = r#"
default_model = "kokoro-82m-int8"
default_voice = "af_heart"
default_speed = 1.0
idle_unload_secs = 60
audio_drop_secs = 5
unified_memory_floor_mb = 2560
burst_short_max_chars = 1800
burst_long_window_chars = 4500

[hygiene]
strip_markdown = true
collapse_urls = true
code_block_mode = "summarize"
"#;
        std::fs::write(&path, legacy).unwrap();
        let cfg = PexConfig::load_from(&path).unwrap();
        assert_eq!(cfg.dictation_inject_mode, DictationInjectMode::Auto);
        assert!(!cfg.dictation_auto_submit);
        assert!(cfg.dictation_trailing_space);
        assert!(cfg.dictation_restore_clipboard);
        assert!(cfg.earcons_enabled);
        assert_eq!(cfg.spoken_mode, SpokenMode::Full);
        assert_eq!(cfg.agent_reply_max_sentences, 3);
        assert!(cfg.dictation_voice_commands);
        assert!(cfg.dictation_strip_fillers);
        assert!(cfg.dictation_dictionary.is_empty());
        assert!(!cfg.agent_announce_prefix);
        assert_eq!(cfg.inject_offer_settle_ms, 30);
        assert_eq!(cfg.inject_restore_settle_ms, 150);
        assert_eq!(cfg.inject_submit_settle_ms, 60);
        assert!(cfg.agent_profiles.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn agent_profiles_settle_timings_dictionary_validation_and_labels() {
        assert_eq!(default_agent_label("claude"), "Claude");
        assert_eq!(default_agent_label("codex"), "Codex");
        assert_eq!(default_agent_label("antigravity"), "Antigravity");
        assert_eq!(default_agent_label("t3code"), "T3 Code");
        assert_eq!(default_agent_label("t3-code"), "T3 Code");
        assert_eq!(default_agent_label("t3"), "T3 Code");
        assert_eq!(default_agent_label("my_custom-bot"), "My Custom Bot");
        assert_eq!(default_agent_label("   "), "Agent");

        let mut cfg = PexConfig {
            inject_offer_settle_ms: 5_001,
            ..PexConfig::default()
        };
        assert!(cfg.validate().is_err());

        cfg.inject_offer_settle_ms = 50;
        cfg.dictation_dictionary.insert("  ".into(), "x".into());
        assert!(cfg.validate().is_err());

        cfg.dictation_dictionary.clear();
        cfg.agent_profiles.insert(
            "claude".into(),
            AgentProfile {
                speed: Some(0.25),
                ..AgentProfile::default()
            },
        );
        assert!(cfg.validate().is_err());

        cfg.agent_profiles.insert(
            "claude".into(),
            AgentProfile {
                voice: Some("af_bella".into()),
                speed: Some(1.15),
                model: Some("kokoro-82m-int8".into()),
                spoken_mode: Some(SpokenMode::Concise),
                announce_prefix: Some(true),
            },
        );
        cfg.validate().unwrap();
    }
}
