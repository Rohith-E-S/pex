use crate::config::CodeBlockMode;
use crate::config::HygieneConfig;
use serde::{Deserialize, Serialize};
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechChunk {
    pub index: usize,
    pub sentence_index: usize,
    pub is_clause0: bool,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum BurstStrategy {
    /// Text fits in < ~2 min audio: synthesize everything in one lease and offload immediately.
    SingleBurst,
    /// Long-form text: synthesize in 3-5 min bursts so GPU stays unloaded between windows.
    Windowed { window_count: usize },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BurstPlan {
    pub strategy: BurstStrategy,
    pub windows: Vec<Vec<SpeechChunk>>,
}

/// Zero-config text hygiene before custom rules: strips Markdown, collapses URLs, handles code fences.
pub fn apply_default_hygiene(input: &str, cfg: &HygieneConfig) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_code_fence = false;
    let mut fence_lang = String::new();

    for line in input.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if !in_code_fence {
                in_code_fence = true;
                fence_lang = rest.trim().to_string();
            } else {
                in_code_fence = false;
                match cfg.code_block_mode {
                    CodeBlockMode::Skip => {}
                    CodeBlockMode::Summarize => {
                        if fence_lang.is_empty() {
                            out.push_str("Code block skipped.\n");
                        } else {
                            out.push_str(&format!("{fence_lang} code block skipped.\n"));
                        }
                    }
                    CodeBlockMode::Read => {}
                }
                fence_lang.clear();
            }
            continue;
        }

        if in_code_fence && cfg.code_block_mode != CodeBlockMode::Read {
            continue;
        }

        let mut cleaned = line.to_string();
        if cfg.strip_markdown {
            cleaned = strip_markdown_inline(&cleaned);
        }
        if cfg.collapse_urls {
            cleaned = collapse_urls(&cleaned);
        }

        if !cleaned.trim().is_empty() {
            out.push_str(cleaned.trim());
            out.push('\n');
        }
    }

    out.trim().to_string()
}

fn strip_markdown_inline(line: &str) -> String {
    let mut s = line.trim_start();
    // Strip ATX heading hashes
    while s.starts_with('#') {
        s = s.trim_start_matches('#').trim_start();
    }
    // Strip blockquote marker
    if let Some(rest) = s.strip_prefix("> ") {
        s = rest;
    }
    // Strip bullet prefixes
    if let Some(rest) = s.strip_prefix("- ").or_else(|| s.strip_prefix("* ")) {
        s = rest;
    }

    // Replace Markdown links [label](url) -> label
    let mut result = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '[' {
            if let Some(close_bracket) = chars[i + 1..].iter().position(|&c| c == ']') {
                let label_end = i + 1 + close_bracket;
                if label_end + 1 < chars.len() && chars[label_end + 1] == '(' {
                    if let Some(close_paren) = chars[label_end + 2..].iter().position(|&c| c == ')')
                    {
                        let label: String = chars[i + 1..label_end].iter().collect();
                        result.push_str(&label);
                        i = label_end + 2 + close_paren + 1;
                        continue;
                    }
                }
            }
        }
        if chars[i] != '`' && chars[i] != '*' && chars[i] != '_' {
            result.push(chars[i]);
        }
        i += 1;
    }
    result
}

fn collapse_urls(line: &str) -> String {
    line.split_whitespace()
        .map(|tok| {
            if let Some(rest) = tok
                .strip_prefix("https://")
                .or_else(|| tok.strip_prefix("http://"))
            {
                let trailing_punct: String = tok
                    .chars()
                    .rev()
                    .take_while(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':'))
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                let host = rest.split('/').next().unwrap_or(rest);
                let host_clean = host.trim_end_matches(|c: char| {
                    matches!(c, '.' | ',' | ')' | ']' | ';' | '!' | '?')
                });
                if host_clean.is_empty() {
                    format!("link{trailing_punct}")
                } else {
                    format!("link to {host_clean}{trailing_punct}")
                }
            } else {
                tok.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Splits text into Clause-0 (for sub-200ms TTFA) plus full-sentence Chunks 1+, then groups into adaptive bursts.
pub fn plan_chunks_and_bursts(
    cleaned_text: &str,
    chunk0_min_words: usize,
    short_max_chars: usize,
    long_window_chars: usize,
) -> BurstPlan {
    let sentences: Vec<String> = cleaned_text
        .unicode_sentences()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    if sentences.is_empty() {
        return BurstPlan {
            strategy: BurstStrategy::SingleBurst,
            windows: vec![],
        };
    }

    let mut chunks = Vec::new();
    let first = &sentences[0];
    if let Some((clause0, rest)) = split_first_clause(first, chunk0_min_words) {
        chunks.push(SpeechChunk {
            index: 0,
            sentence_index: 0,
            is_clause0: true,
            text: clause0,
        });
        if !rest.is_empty() {
            chunks.push(SpeechChunk {
                index: 1,
                sentence_index: 0,
                is_clause0: false,
                text: rest,
            });
        }
    } else {
        chunks.push(SpeechChunk {
            index: 0,
            sentence_index: 0,
            is_clause0: false,
            text: first.clone(),
        });
    }

    for (sent_idx, sent) in sentences.iter().enumerate().skip(1) {
        chunks.push(SpeechChunk {
            index: chunks.len(),
            sentence_index: sent_idx,
            is_clause0: false,
            text: sent.clone(),
        });
    }

    let total_chars: usize = chunks.iter().map(|c| c.text.len()).sum();
    if total_chars <= short_max_chars {
        return BurstPlan {
            strategy: BurstStrategy::SingleBurst,
            windows: vec![chunks],
        };
    }

    let mut windows = Vec::new();
    let mut current = Vec::new();
    let mut current_chars = 0;
    for chunk in chunks {
        let len = chunk.text.len();
        if !current.is_empty() && current_chars + len > long_window_chars {
            windows.push(current);
            current = Vec::new();
            current_chars = 0;
        }
        current_chars += len;
        current.push(chunk);
    }
    if !current.is_empty() {
        windows.push(current);
    }

    BurstPlan {
        strategy: BurstStrategy::Windowed {
            window_count: windows.len(),
        },
        windows,
    }
}

fn split_first_clause(sentence: &str, min_words: usize) -> Option<(String, String)> {
    let mut word_count = 0usize;
    let mut in_word = false;

    for (byte_idx, ch) in sentence.char_indices() {
        if ch.is_whitespace() {
            in_word = false;
        } else if !in_word {
            in_word = true;
            word_count += 1;
        }

        if word_count >= min_words && matches!(ch, ',' | ':' | ';' | '—') {
            let split_at = byte_idx + ch.len_utf8();
            let head = sentence[..split_at].trim().to_string();
            let tail = sentence[split_at..].trim().to_string();
            if !tail.is_empty() {
                return Some((head, tail));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hygiene_strips_markdown_collapses_urls_and_skips_code() {
        let cfg = HygieneConfig::default();
        let src = "# Title\nCheck [Hex](https://anoma.ly/hex/) and https://github.com/anomalyco/rune.\n```rust\nfn main() {}\n```\nDone.";
        let cleaned = apply_default_hygiene(src, &cfg);
        assert!(cleaned.contains("Title"));
        assert!(cleaned.contains("Check Hex and link to github.com."));
        assert!(cleaned.contains("rust code block skipped."));
        assert!(!cleaned.contains("fn main"));
    }

    #[test]
    fn clause0_splits_long_opening_sentence_for_low_ttfa() {
        let txt = "When building local voice pipelines on Linux, choosing strict idle offloading keeps memory free. Second sentence stays intact.";
        let plan = plan_chunks_and_bursts(txt, 5, 1800, 4500);
        assert_eq!(plan.strategy, BurstStrategy::SingleBurst);
        let chunks = &plan.windows[0];
        assert!(chunks[0].is_clause0);
        assert_eq!(
            chunks[0].text,
            "When building local voice pipelines on Linux,"
        );
        assert_eq!(
            chunks[1].text,
            "choosing strict idle offloading keeps memory free."
        );
        assert_eq!(chunks[2].text, "Second sentence stays intact.");
        assert_eq!(chunks[2].sentence_index, 1);
    }
}
