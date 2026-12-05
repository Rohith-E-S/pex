use pex_core::{
    chunking::apply_default_hygiene,
    config::{CodeBlockMode, HygieneConfig, PexConfig},
};
use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PronunciationRule {
    pub pattern: String,
    pub replacement: String,
    pub is_regex: bool,
    pub case_sensitive: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppRule {
    pub app_id_contains: String,
    pub model_id: Option<String>,
    pub voice: Option<String>,
    pub speed: Option<f32>,
    pub code_block_mode: Option<CodeBlockMode>,
    pub strip_markdown: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RulesConfig {
    pub pronunciations: Vec<PronunciationRule>,
    pub app_rules: Vec<AppRule>,
}

impl RulesConfig {
    /// A starter set of common technical pronunciations. The default config remains empty.
    pub fn default_examples() -> Self {
        let entries = [
            ("k8s", "Kubernetes"),
            ("kubectl", "kube control"),
            ("CLI", "C L I"),
            ("API", "A P I"),
            ("TTS", "T T S"),
        ];
        Self {
            pronunciations: entries
                .into_iter()
                .map(|(pattern, replacement)| PronunciationRule {
                    pattern: pattern.into(),
                    replacement: replacement.into(),
                    is_regex: false,
                    case_sensitive: false,
                })
                .collect(),
            app_rules: Vec::new(),
        }
    }

    pub fn path() -> PathBuf {
        PexConfig::config_dir().join("rules.toml")
    }

    pub fn load_or_default() -> pex_core::Result<Self> {
        let path = Self::path();
        if path.exists() {
            Self::load_from(&path)
        } else {
            Ok(Self::default())
        }
    }

    pub fn load_from(path: &Path) -> pex_core::Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        toml::from_str(&raw).map_err(|e| pex_core::PexError::Config(e.to_string()))
    }

    pub fn save_to(&self, path: &Path) -> pex_core::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let raw =
            toml::to_string_pretty(self).map_err(|e| pex_core::PexError::Config(e.to_string()))?;
        std::fs::write(path, raw)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreparedSpeech {
    pub cleaned_text: String,
    pub model_id: Option<String>,
    pub voice: Option<String>,
    pub speed: Option<f32>,
}

pub fn prepare_speech(
    raw: &str,
    app_id: Option<&str>,
    base_hygiene: &HygieneConfig,
    rules: &RulesConfig,
) -> PreparedSpeech {
    let matched = app_id
        .map(|id| {
            rules
                .app_rules
                .iter()
                .filter(|r| {
                    id.to_lowercase()
                        .contains(&r.app_id_contains.to_lowercase())
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let mut hygiene = base_hygiene.clone();
    let mut model_id = None;
    let mut voice = None;
    let mut speed = None;
    for rule in matched {
        if let Some(value) = &rule.model_id {
            model_id = Some(value.clone());
        }
        if let Some(value) = &rule.voice {
            voice = Some(value.clone());
        }
        if let Some(value) = rule.speed {
            speed = Some(value);
        }
        if let Some(value) = rule.code_block_mode {
            hygiene.code_block_mode = value;
        }
        if let Some(value) = rule.strip_markdown {
            hygiene.strip_markdown = value;
        }
    }
    let mut cleaned_text = apply_default_hygiene(raw, &hygiene);
    for rule in &rules.pronunciations {
        let pattern = if rule.is_regex {
            rule.pattern.clone()
        } else {
            format!(r"\b{}\b", regex::escape(&rule.pattern))
        };
        let compiled = RegexBuilder::new(&pattern)
            .case_insensitive(!rule.case_sensitive)
            .build();
        if let Ok(regex) = compiled {
            cleaned_text = regex
                .replace_all(&cleaned_text, rule.replacement.as_str())
                .into_owned();
        }
    }
    PreparedSpeech {
        cleaned_text,
        model_id,
        voice,
        speed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_and_regex_pronunciations_obey_boundaries_and_case() {
        let rules = RulesConfig {
            pronunciations: vec![
                PronunciationRule {
                    pattern: "api".into(),
                    replacement: "A P I".into(),
                    is_regex: false,
                    case_sensitive: false,
                },
                PronunciationRule {
                    pattern: r"v(\d+)".into(),
                    replacement: "version $1".into(),
                    is_regex: true,
                    case_sensitive: true,
                },
            ],
            app_rules: vec![],
        };
        let result = prepare_speech("API apis v2 V3", None, &HygieneConfig::default(), &rules);
        assert_eq!(result.cleaned_text, "A P I apis version 2 V3");
    }

    #[test]
    fn app_override_merges_speech_and_hygiene_settings() {
        let rules = RulesConfig {
            pronunciations: vec![],
            app_rules: vec![AppRule {
                app_id_contains: "editor".into(),
                model_id: Some("model-x".into()),
                voice: Some("voice-x".into()),
                speed: Some(1.2),
                code_block_mode: Some(CodeBlockMode::Read),
                strip_markdown: Some(false),
            }],
        };
        let result = prepare_speech(
            "# Hi",
            Some("org.Editor.app"),
            &HygieneConfig::default(),
            &rules,
        );
        assert_eq!(result.cleaned_text, "# Hi");
        assert_eq!(result.model_id.as_deref(), Some("model-x"));
        assert_eq!(result.voice.as_deref(), Some("voice-x"));
        assert_eq!(result.speed, Some(1.2));
    }
}
