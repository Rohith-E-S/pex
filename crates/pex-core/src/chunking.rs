use crate::config::CodeBlockMode;
use crate::config::HygieneConfig;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechChunk {
    pub index: usize,
    pub paragraph_index: usize,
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
    // The fence character that opened the current block (` or ~), if any:
    // only a fence of the same character closes it.
    let mut fence_char: Option<char> = None;
    let mut fence_lang = String::new();

    for line in input.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !out.is_empty() && !out.ends_with("\n\n") {
                out.push('\n');
            }
            continue;
        }
        let fence_marker = trimmed
            .strip_prefix("```")
            .map(|rest| ('`', rest.to_string()))
            .or_else(|| {
                trimmed
                    .strip_prefix("~~~")
                    .map(|rest| ('~', rest.to_string()))
            });
        if let Some((marker, rest)) = fence_marker
            && fence_char.is_none_or(|open| open == marker)
        {
            if fence_char.is_none() {
                fence_char = Some(marker);
                fence_lang = rest.trim().to_string();
            } else {
                fence_char = None;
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

        if fence_char.is_some() && cfg.code_block_mode != CodeBlockMode::Read {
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
        if chars[i] == '['
            && let Some(close_bracket) = chars[i + 1..].iter().position(|&c| c == ']')
        {
            let label_end = i + 1 + close_bracket;
            if label_end + 1 < chars.len()
                && chars[label_end + 1] == '('
                && let Some(close_paren) = chars[label_end + 2..].iter().position(|&c| c == ')')
            {
                let label: String = chars[i + 1..label_end].iter().collect();
                result.push_str(&label);
                i = label_end + 2 + close_paren + 1;
                continue;
            }
        }
        // Strip emphasis markers, but keep `_` inside identifiers
        // (snake_case) where it separates words the TTS should hear.
        let underscore_in_word = chars[i] == '_'
            && i > 0
            && chars[i - 1].is_alphanumeric()
            && chars.get(i + 1).is_some_and(|c| c.is_alphanumeric());
        if chars[i] != '`' && chars[i] != '*' && (chars[i] != '_' || underscore_in_word) {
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

/// Paragraphs longer than this are split before synthesis bursts are formed.
pub const MAX_CHUNK_CHARS: usize = 1200;

/// Split a paragraph longer than `max_chars` at sentence boundaries
/// (`.`, `!`, `?` followed by whitespace/end), falling back to word
/// boundaries. Pieces are trimmed and in order; every piece is at most
/// `max_chars` unless it is a single word longer than the limit.
fn split_long_paragraph(text: &str, max_chars: usize) -> Vec<String> {
    if text.len() <= max_chars {
        return vec![text.to_string()];
    }
    let mut pieces = Vec::new();
    let mut rest = text;
    while !rest.trim().is_empty() {
        rest = rest.trim_start();
        if rest.len() <= max_chars {
            pieces.push(rest.trim_end().to_string());
            break;
        }
        // Largest char boundary at or below the limit.
        let mut window_end = max_chars.min(rest.len());
        while window_end > 0 && !rest.is_char_boundary(window_end) {
            window_end -= 1;
        }
        let window = &rest[..window_end];
        // Last sentence boundary inside the window: punctuation at `i`
        // whose following byte is whitespace (or the window end, which is
        // only a sentence end when it is the end of `rest` -- excluded
        // here since `rest` is longer than the window -- so require
        // whitespace or a following char in `rest`).
        let mut cut: Option<usize> = None;
        for (i, ch) in window.char_indices() {
            if matches!(ch, '.' | '!' | '?') {
                let after = i + ch.len_utf8();
                let is_boundary = rest[after..]
                    .chars()
                    .next()
                    .is_some_and(|next| next.is_whitespace());
                if is_boundary {
                    cut = Some(after);
                }
            }
        }
        if cut.is_none() {
            // Fall back to the last whitespace inside the window.
            cut = window
                .char_indices()
                .filter(|(_, ch)| ch.is_whitespace())
                .map(|(i, _)| i)
                .next_back();
        }
        let cut = match cut {
            Some(cut) if cut > 0 => cut,
            _ => {
                // A single word longer than the limit (or no boundary in
                // the window): take everything up to the next whitespace
                // after the window, or the whole remainder.
                match rest[window_end..].find(|ch: char| ch.is_whitespace()) {
                    Some(offset) => window_end + offset,
                    None => rest.len(),
                }
            }
        };
        let piece = rest[..cut].trim();
        if !piece.is_empty() {
            pieces.push(piece.to_string());
        }
        rest = &rest[cut..];
    }
    if pieces.is_empty() {
        vec![text.to_string()]
    } else {
        pieces
    }
}

/// Keeps paragraphs intact for synthesis, then groups them into adaptive bursts.
pub fn plan_chunks_and_bursts(
    cleaned_text: &str,
    short_max_chars: usize,
    long_window_chars: usize,
) -> BurstPlan {
    let paragraphs: Vec<String> = cleaned_text
        .split("\n\n")
        .map(str::trim)
        .map(str::to_string)
        .filter(|s| !s.is_empty())
        .collect();

    if paragraphs.is_empty() {
        return BurstPlan {
            strategy: BurstStrategy::SingleBurst,
            windows: vec![],
        };
    }

    let mut chunks: Vec<SpeechChunk> = Vec::new();
    for (paragraph_index, text) in paragraphs.into_iter().enumerate() {
        for piece in split_long_paragraph(&text, MAX_CHUNK_CHARS) {
            let index = chunks.len();
            chunks.push(SpeechChunk {
                index,
                paragraph_index,
                text: piece,
            });
        }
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
    fn keeps_all_sentences_in_their_paragraph() {
        let txt = "When building local voice pipelines on Linux, choosing strict idle offloading keeps memory free. Second sentence stays intact.\n\nA new paragraph follows.";
        let plan = plan_chunks_and_bursts(txt, 1800, 4500);
        assert_eq!(plan.strategy, BurstStrategy::SingleBurst);
        let chunks = &plan.windows[0];
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].paragraph_index, 0);
        assert_eq!(
            chunks[0].text,
            "When building local voice pipelines on Linux, choosing strict idle offloading keeps memory free. Second sentence stays intact."
        );
        assert_eq!(chunks[1].paragraph_index, 1);
        assert_eq!(chunks[1].text, "A new paragraph follows.");
    }

    #[test]
    fn long_paragraph_splits_at_sentence_boundaries_in_order() {
        // 30 sentences of 99 chars each ("Sentence NN ... end." + space).
        let sentences: Vec<String> = (0..30)
            .map(|i| {
                format!("Sentence {i:02} filler words make this a reasonably long sentence here.")
            })
            .collect();
        for sentence in &sentences {
            assert!(sentence.len() < 120);
        }
        let paragraph = sentences.join(" ");
        assert!(paragraph.len() > MAX_CHUNK_CHARS);
        let second = "Short second paragraph.";
        let txt = format!("{paragraph}\n\n{second}");
        let plan = plan_chunks_and_bursts(&txt, 100_000, 100_000);
        let chunks: Vec<&SpeechChunk> = plan.windows.iter().flatten().collect();
        // Never leaves the first paragraph, and pieces are in order.
        assert!(chunks.len() > 2);
        assert!(
            chunks
                .iter()
                .take(chunks.len() - 1)
                .all(|c| c.paragraph_index == 0)
        );
        assert_eq!(chunks.last().unwrap().paragraph_index, 1);
        assert_eq!(chunks.last().unwrap().text, second);
        for chunk in &chunks {
            assert!(chunk.text.len() <= MAX_CHUNK_CHARS, "{}", chunk.text.len());
        }
        // Concatenation with single spaces reproduces the paragraph;
        // indexes are sequential.
        let joined = chunks[..chunks.len() - 1]
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(joined, paragraph);
        for (expected, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.index, expected);
        }
        // No piece is cut mid-sentence here: each piece ends a sentence.
        assert!(
            chunks[..chunks.len() - 1]
                .iter()
                .all(|c| c.text.ends_with('.'))
        );
    }

    #[test]
    fn long_paragraph_without_sentence_boundaries_splits_at_words() {
        let words: Vec<&str> = (0..2000).map(|_| "word").collect();
        let paragraph = words.join(" ");
        assert!(paragraph.len() > MAX_CHUNK_CHARS);
        let plan = plan_chunks_and_bursts(&paragraph, 100_000, 100_000);
        let chunks: Vec<&SpeechChunk> = plan.windows.iter().flatten().collect();
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|c| c.paragraph_index == 0));
        assert!(chunks.iter().all(|c| c.text.len() <= MAX_CHUNK_CHARS));
        let rejoined: Vec<&str> = chunks
            .iter()
            .flat_map(|c| c.text.split_whitespace())
            .collect();
        assert_eq!(rejoined, words);
    }

    #[test]
    fn single_word_longer_than_limit_stays_intact() {
        let word = "x".repeat(MAX_CHUNK_CHARS + 100);
        let txt = format!("Hello {word} tail words follow here.");
        let plan = plan_chunks_and_bursts(&txt, 100_000, 100_000);
        let chunks: Vec<&SpeechChunk> = plan.windows.iter().flatten().collect();
        assert!(
            chunks.iter().any(|c| c.text == word),
            "{:?}",
            chunks.iter().map(|c| c.text.len()).collect::<Vec<_>>()
        );
        // Every other piece respects the limit.
        for chunk in &chunks {
            if chunk.text != word {
                assert!(chunk.text.len() <= MAX_CHUNK_CHARS);
            }
        }
        let joined: Vec<&str> = chunks
            .iter()
            .flat_map(|c| c.text.split_whitespace())
            .collect();
        assert_eq!(joined.join(" "), txt);
    }

    #[test]
    fn short_paragraphs_are_unchanged() {
        // Exactly at the limit and just below it stay one piece, verbatim.
        let at_limit = format!("{}.", "a".repeat(MAX_CHUNK_CHARS - 1));
        assert_eq!(at_limit.len(), MAX_CHUNK_CHARS);
        let txt = format!("{at_limit}\n\nShort one.");
        let plan = plan_chunks_and_bursts(&txt, 100_000, 100_000);
        let chunks = &plan.windows[0];
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].text, at_limit);
        assert_eq!(chunks[0].paragraph_index, 0);
        assert_eq!(chunks[0].index, 0);
        assert_eq!(chunks[1].text, "Short one.");
        assert_eq!(chunks[1].paragraph_index, 1);
        assert_eq!(chunks[1].index, 1);
    }
}
