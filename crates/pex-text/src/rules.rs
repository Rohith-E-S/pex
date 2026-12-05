use pex_core::{
    chunking::apply_default_hygiene,
    config::{CodeBlockMode, HygieneConfig, PexConfig},
};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    collections::HashMap,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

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

    /// Report pronunciation rules whose regex does not compile.
    /// Literal rules are escaped before compiling, so they are not reported.
    /// Invalid regexes are silently skipped by [`prepare_speech`], so callers
    /// that can show warnings (CLI `rules list`/`rules test`) should surface these.
    pub fn validate(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        for rule in &self.pronunciations {
            if !rule.is_regex {
                continue;
            }
            if let Err(err) = RegexBuilder::new(&rule.pattern)
                .case_insensitive(!rule.case_sensitive)
                .build()
            {
                warnings.push(format!("invalid regex pattern {:?}: {err}", rule.pattern));
            }
        }
        warnings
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
        let raw =
            toml::to_string_pretty(self).map_err(|e| pex_core::PexError::Config(e.to_string()))?;
        write_atomic(path, raw.as_bytes())
    }
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Write via a temp file in the same directory, then rename over `path`,
/// so a crash mid-write cannot leave a truncated rules file behind.
fn write_atomic(path: &Path, contents: &[u8]) -> pex_core::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp-{}-{counter}", std::process::id()));
    std::fs::write(&tmp, contents)?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreparedSpeech {
    pub cleaned_text: String,
    pub model_id: Option<String>,
    pub voice: Option<String>,
    pub speed: Option<f32>,
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Build the regex for a literal pattern, anchoring with `\b` only where the
/// pattern edge is a word character — `\bc\+\+\b` could never match "c++",
/// but `\bc\+\+` can.
fn literal_pattern(pattern: &str) -> String {
    let mut built = String::new();
    if pattern.chars().next().is_some_and(is_word_char) {
        built.push_str(r"\b");
    }
    built.push_str(&regex::escape(pattern));
    if pattern.chars().last().is_some_and(is_word_char) {
        built.push_str(r"\b");
    }
    built
}

thread_local! {
    static REGEX_CACHE: RefCell<HashMap<(String, bool), Option<Regex>>> =
        RefCell::new(HashMap::new());
}

/// Compile (or reuse) a pronunciation regex. Invalid patterns cache as `None`
/// and are skipped by callers; see [`RulesConfig::validate`].
fn compiled_regex(pattern: &str, case_sensitive: bool) -> Option<Regex> {
    REGEX_CACHE.with(|cache| {
        let key = (pattern.to_owned(), case_sensitive);
        if let Some(cached) = cache.borrow().get(&key) {
            return cached.clone();
        }
        let compiled = RegexBuilder::new(pattern)
            .case_insensitive(!case_sensitive)
            .build()
            .ok();
        let mut cache = cache.borrow_mut();
        if cache.len() >= 512 {
            cache.clear();
        }
        cache.insert(key, compiled.clone());
        compiled
    })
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
        if rule.pattern.is_empty() {
            continue;
        }
        let pattern = if rule.is_regex {
            rule.pattern.clone()
        } else {
            literal_pattern(&rule.pattern)
        };
        if let Some(compiled) = compiled_regex(&pattern, rule.case_sensitive) {
            cleaned_text = if rule.is_regex {
                compiled
                    .replace_all(&cleaned_text, rule.replacement.as_str())
                    .into_owned()
            } else {
                // Literal rules: `$` in the replacement is text, not a capture reference.
                compiled
                    .replace_all(&cleaned_text, regex::NoExpand(rule.replacement.as_str()))
                    .into_owned()
            };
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
    fn literal_replacement_dollar_is_not_expanded_and_non_word_edges_match() {
        let rules = RulesConfig {
            pronunciations: vec![
                PronunciationRule {
                    pattern: "price".into(),
                    replacement: "$5 each".into(),
                    is_regex: false,
                    case_sensitive: false,
                },
                PronunciationRule {
                    pattern: "c++".into(),
                    replacement: "C plus plus".into(),
                    is_regex: false,
                    case_sensitive: false,
                },
            ],
            app_rules: vec![],
        };
        let result = prepare_speech(
            "the price of c++ rises",
            None,
            &HygieneConfig::default(),
            &rules,
        );
        assert_eq!(result.cleaned_text, "the $5 each of C plus plus rises");
    }

    #[test]
    fn validate_reports_invalid_regex_but_not_literal_patterns() {
        let rules = RulesConfig {
            pronunciations: vec![
                PronunciationRule {
                    pattern: "(".into(),
                    replacement: "x".into(),
                    is_regex: true,
                    case_sensitive: true,
                },
                PronunciationRule {
                    pattern: "(".into(),
                    replacement: "x".into(),
                    is_regex: false,
                    case_sensitive: true,
                },
                PronunciationRule {
                    pattern: r"v\d+".into(),
                    replacement: "x".into(),
                    is_regex: true,
                    case_sensitive: true,
                },
            ],
            app_rules: vec![],
        };
        let warnings = rules.validate();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains('('), "{}", warnings[0]);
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
