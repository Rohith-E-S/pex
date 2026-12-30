use pex_core::{
    chunking::apply_default_hygiene,
    config::{CodeBlockMode, HygieneConfig, PexConfig, atomic_write},
};
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    collections::HashMap,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PronunciationRule {
    pub pattern: String,
    pub replacement: String,
    pub is_regex: bool,
    pub case_sensitive: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppRule {
    pub app_id_contains: String,
    pub model_id: Option<String>,
    pub voice: Option<String>,
    pub speed: Option<f32>,
    pub code_block_mode: Option<CodeBlockMode>,
    pub strip_markdown: Option<bool>,
    #[serde(default)]
    pub inject_mode: Option<String>,
    #[serde(default)]
    pub paste_shortcut: Option<String>,
    #[serde(default)]
    pub auto_submit: Option<bool>,
    #[serde(default)]
    pub trailing_space: Option<bool>,
    #[serde(default)]
    pub spoken_mode: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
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
            if rule.pattern.trim().is_empty() {
                warnings.push("pronunciation rule has an empty pattern".into());
                continue;
            }
            if !rule.is_regex {
                continue;
            }
            match RegexBuilder::new(&rule.pattern)
                .case_insensitive(!rule.case_sensitive)
                .size_limit(MAX_REGEX_BYTES)
                .dfa_size_limit(MAX_REGEX_BYTES)
                .build()
            {
                Err(err) => {
                    warnings.push(format!("invalid regex pattern {:?}: {err}", rule.pattern));
                }
                Ok(compiled) if matches_zero_width(&compiled) => {
                    warnings.push(format!(
                        "regex pattern {:?} matches empty positions and would blow up output size; it is skipped",
                        rule.pattern
                    ));
                }
                _ => {}
            }
        }
        for rule in &self.app_rules {
            if rule.app_id_contains.trim().is_empty() {
                // "" is contained in every app id: blank would silently
                // become a global override for all applications.
                warnings
                    .push("app rule has an empty app_id_contains and would match every app".into());
            }
            if rule
                .model_id
                .as_deref()
                .is_some_and(|v| v.trim().is_empty())
            {
                warnings.push("app rule has an empty model_id; it will be ignored".into());
            }
            if rule.voice.as_deref().is_some_and(|v| v.trim().is_empty()) {
                warnings.push("app rule has an empty voice; it will be ignored".into());
            }
            if let Some(speed) = rule.speed
                && (!speed.is_finite() || speed <= 0.0)
            {
                warnings.push(format!(
                    "app rule has invalid speed {speed}; it must be positive"
                ));
            }
            if let Some(mode) = rule.inject_mode.as_deref()
                && mode
                    .parse::<pex_core::config::DictationInjectMode>()
                    .is_err()
            {
                warnings.push(format!(
                    "app rule has invalid inject_mode {mode:?}; expected auto, wtype, clipboard, ydotool, xdotool, or clipboard_only"
                ));
            }
            if let Some(shortcut) = rule.paste_shortcut.as_deref()
                && !matches!(
                    shortcut.trim().to_ascii_lowercase().as_str(),
                    "ctrl+v" | "ctrl+shift+v" | "shift+insert"
                )
            {
                warnings.push(format!(
                    "app rule has invalid paste_shortcut {shortcut:?}; expected ctrl+v, ctrl+shift+v, or shift+insert"
                ));
            }
            if let Some(mode) = rule.spoken_mode.as_deref()
                && mode.parse::<pex_core::config::SpokenMode>().is_err()
            {
                warnings.push(format!(
                    "app rule has invalid spoken_mode {mode:?}; expected full, concise, or summary"
                ));
            }
        }
        warnings
    }

    pub fn path() -> PathBuf {
        PexConfig::config_dir().join("rules.toml")
    }

    pub fn load_or_default() -> pex_core::Result<Self> {
        let path = Self::path();
        match Self::load_from(&path) {
            Ok(config) => Ok(config),
            Err(pex_core::PexError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                Ok(Self::default())
            }
            Err(e) => Err(e),
        }
    }

    pub fn load_from(path: &Path) -> pex_core::Result<Self> {
        let raw = crate::ingest::read_capped_file(path, crate::ingest::MAX_CONFIG_BYTES)?;
        toml::from_str(&raw).map_err(|e| pex_core::PexError::Config(e.to_string()))
    }

    pub fn save_to(&self, path: &Path) -> pex_core::Result<()> {
        let raw =
            toml::to_string_pretty(self).map_err(|e| pex_core::PexError::Config(e.to_string()))?;
        atomic_write(path, raw.as_bytes())
    }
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

fn matches_zero_width(regex: &Regex) -> bool {
    if regex.shortest_match("") == Some(0) {
        return true;
    }
    // Catch assertions such as `\b`, `^`, `$` that return None on `""`
    // yet match 0-length positions inside real text.
    regex.find_iter("a b 1").any(|m| m.is_empty())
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

const MAX_REGEX_BYTES: usize = 2 * 1024 * 1024;
const MAX_RULE_CACHE_ENTRIES: usize = 128;

/// Compile (or reuse) a pronunciation regex with bounded compiled size.
fn compiled_regex(pattern: &str, case_sensitive: bool) -> Option<Regex> {
    REGEX_CACHE.with(|cache| {
        let key = (pattern.to_owned(), case_sensitive);
        if let Some(cached) = cache.borrow().get(&key) {
            return cached.clone();
        }
        let compiled = RegexBuilder::new(pattern)
            .case_insensitive(!case_sensitive)
            .size_limit(MAX_REGEX_BYTES)
            .dfa_size_limit(MAX_REGEX_BYTES)
            .build()
            .ok();
        let mut cache = cache.borrow_mut();
        if cache.len() >= MAX_RULE_CACHE_ENTRIES {
            cache.clear();
        }
        cache.insert(key, compiled.clone());
        compiled
    })
}

fn replace_all_capped(
    compiled: &Regex,
    input: &str,
    replacement: &str,
    is_regex: bool,
    max_output_bytes: usize,
) -> Option<String> {
    if is_regex && matches_zero_width(compiled) {
        return None;
    }
    let mut out = String::with_capacity(input.len());
    let mut last_end = 0;
    for caps in compiled.captures_iter(input) {
        let m = caps.get(0)?;
        if is_regex && m.is_empty() {
            return None;
        }
        out.push_str(&input[last_end..m.start()]);
        let mut expanded = String::new();
        if is_regex {
            caps.expand(replacement, &mut expanded);
        } else {
            expanded.push_str(replacement);
        }
        if out.len().saturating_add(expanded.len()) > max_output_bytes {
            return None;
        }
        out.push_str(&expanded);
        last_end = m.end();
    }
    let tail = &input[last_end..];
    if out.len().saturating_add(tail.len()) > max_output_bytes {
        return None;
    }
    out.push_str(tail);
    Some(out)
}

pub fn prepare_speech(
    raw: &str,
    app_id: Option<&str>,
    base_hygiene: &HygieneConfig,
    rules: &RulesConfig,
) -> PreparedSpeech {
    let matched: Vec<&AppRule> = app_id
        .map(|id| {
            let id = id.to_lowercase();
            rules
                .app_rules
                .iter()
                .filter(|r| {
                    let needle = r.app_id_contains.trim().to_lowercase();
                    !needle.is_empty() && id.contains(&needle)
                })
                .collect()
        })
        .unwrap_or_default();
    let mut hygiene = base_hygiene.clone();
    let mut model_id = None;
    let mut voice = None;
    let mut speed = None;
    for rule in matched {
        if let Some(value) = &rule.model_id
            && !value.trim().is_empty()
        {
            model_id = Some(value.clone());
        }
        if let Some(value) = &rule.voice
            && !value.trim().is_empty()
        {
            voice = Some(value.clone());
        }
        if let Some(value) = rule.speed
            && value.is_finite()
            && value > 0.0
        {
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
    // Guard against cascading exponential expansion across sequential rules
    // without clamping below the input's own size (which would skip all rules
    // on documents larger than 16 MiB).
    let base_len = cleaned_text.len();
    let max_output_bytes = base_len
        .saturating_add(base_len.saturating_mul(15).min(16 * 1024 * 1024))
        .max(64 * 1024);
    for rule in &rules.pronunciations {
        if rule.pattern.trim().is_empty() {
            continue;
        }
        let pattern = if rule.is_regex {
            rule.pattern.clone()
        } else {
            literal_pattern(&rule.pattern)
        };
        if let Some(compiled) = compiled_regex(&pattern, rule.case_sensitive)
            && let Some(replaced) = replace_all_capped(
                &compiled,
                &cleaned_text,
                rule.replacement.as_str(),
                rule.is_regex,
                max_output_bytes,
            )
        {
            cleaned_text = replaced;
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
                inject_mode: Some("clipboard".into()),
                paste_shortcut: Some("ctrl+v".into()),
                auto_submit: Some(false),
                trailing_space: Some(true),
                spoken_mode: Some("concise".into()),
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

    #[test]
    fn empty_app_match_and_empty_values_never_apply() {
        let rules = RulesConfig {
            pronunciations: vec![PronunciationRule {
                pattern: "x*".into(),
                replacement: "BLOWUP".into(),
                is_regex: true,
                case_sensitive: true,
            }],
            app_rules: vec![
                AppRule {
                    app_id_contains: "editor".into(),
                    model_id: Some("model-x".into()),
                    voice: Some("voice-x".into()),
                    speed: None,
                    code_block_mode: None,
                    strip_markdown: None,
                    inject_mode: None,
                    paste_shortcut: None,
                    auto_submit: None,
                    trailing_space: None,
                    spoken_mode: None,
                },
                AppRule {
                    // Blank matcher must not become a global override, and
                    // blank values must not clobber the earlier real ones.
                    app_id_contains: "".into(),
                    model_id: Some("".into()),
                    voice: Some("  ".into()),
                    speed: Some(2.0),
                    code_block_mode: None,
                    strip_markdown: None,
                    inject_mode: Some("bogus_mode".into()),
                    paste_shortcut: Some("alt+x".into()),
                    auto_submit: None,
                    trailing_space: None,
                    spoken_mode: Some("verbose".into()),
                },
            ],
        };
        let result = prepare_speech(
            "hello",
            Some("org.Editor.app"),
            &HygieneConfig::default(),
            &rules,
        );
        assert_eq!(result.cleaned_text, "hello");
        assert_eq!(result.model_id.as_deref(), Some("model-x"));
        assert_eq!(result.voice.as_deref(), Some("voice-x"));
        assert_eq!(result.speed, None);
        let warnings = rules.validate();
        assert!(
            warnings.iter().any(|w| w.contains("empty app_id_contains")),
            "{warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| w.contains("matches empty")),
            "{warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| w.contains("invalid inject_mode")),
            "{warnings:?}"
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("invalid paste_shortcut")),
            "{warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| w.contains("invalid spoken_mode")),
            "{warnings:?}"
        );
    }

    #[test]
    fn pronunciation_rules_still_apply_above_16mb() {
        let mut big = "hello ".repeat((17 * 1024 * 1024) / 6);
        big.push_str("k8s");
        let rules = RulesConfig {
            pronunciations: vec![PronunciationRule {
                pattern: "k8s".into(),
                replacement: "Kubernetes".into(),
                is_regex: false,
                case_sensitive: false,
            }],
            app_rules: vec![],
        };
        let result = prepare_speech(&big, None, &HygieneConfig::default(), &rules);
        assert!(result.cleaned_text.ends_with("Kubernetes"));
    }
}
