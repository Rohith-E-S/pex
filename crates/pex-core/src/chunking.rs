use crate::config::CodeBlockMode;
use crate::config::HygieneConfig;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChunkProfile {
    #[default]
    Document,
    /// Low-latency conversational voice mode: cuts the first utterance early
    /// (40-160 chars) so TTS starts speaking within the first clause/sentence.
    Conversational,
}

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

fn parse_fence(trimmed: &str) -> Option<(char, usize, &str)> {
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == first).count();
    if count >= 3 {
        let rest = &trimmed[count * first.len_utf8()..];
        if first == '`' && rest.contains('`') {
            return None;
        }
        Some((first, count, rest))
    } else {
        None
    }
}

/// Zero-config text hygiene before custom rules: strips Markdown, collapses URLs, handles code fences.
pub fn apply_default_hygiene(input: &str, cfg: &HygieneConfig) -> String {
    let mut out = String::with_capacity(input.len());
    // Track opening fence char and length so nested shorter fences don't close early.
    let mut open_fence: Option<(char, usize)> = None;
    let mut fence_lang = String::new();

    for line in input.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if open_fence.is_some() && cfg.code_block_mode != CodeBlockMode::Read {
                continue;
            }
            if !out.is_empty() && !out.ends_with("\n\n") {
                out.push('\n');
            }
            continue;
        }
        if let Some((marker, len, rest)) = parse_fence(trimmed) {
            match open_fence {
                None => {
                    open_fence = Some((marker, len));
                    fence_lang = rest.trim().to_string();
                    continue;
                }
                Some((open_char, open_len))
                    if marker == open_char && len >= open_len && rest.trim().is_empty() =>
                {
                    open_fence = None;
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
                    continue;
                }
                Some(_) => {}
            }
        }

        if open_fence.is_some() {
            if cfg.code_block_mode == CodeBlockMode::Read {
                out.push_str(trimmed);
                out.push('\n');
            }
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

fn find_matching_paren(chars: &[char], open_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (offset, &ch) in chars[open_idx..].iter().enumerate() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(open_idx + offset);
                }
            }
            _ => {}
        }
    }
    None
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

    // Replace Markdown images ![alt](url) -> alt and links [label](url) -> label (supports nested parens).
    let mut result = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let is_image = chars[i] == '!' && chars.get(i + 1) == Some(&'[');
        let bracket_start = if is_image { i + 1 } else { i };
        if (is_image || chars[i] == '[')
            && let Some(close_rel) = chars[bracket_start + 1..].iter().position(|&c| c == ']')
        {
            let label_end = bracket_start + 1 + close_rel;
            if label_end + 1 < chars.len()
                && chars[label_end + 1] == '('
                && let Some(close_paren) = find_matching_paren(&chars, label_end + 1)
            {
                let label: String = chars[bracket_start + 1..label_end].iter().collect();
                if !label.trim().is_empty() {
                    result.push_str(&label);
                }
                i = close_paren + 1;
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
                let host = rest.split(['/', '?', '#']).next().unwrap_or(rest);
                let host_clean = host.trim_end_matches(|c: char| {
                    matches!(c, '.' | ',' | ')' | ']' | ';' | ':' | '!' | '?')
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
/// Conversational voice-mode limits for snappy time-to-first-audio.
pub const CONVERSATIONAL_FIRST_CHUNK_MIN: usize = 20;
pub const CONVERSATIONAL_FIRST_CHUNK_MAX: usize = 160;
pub const CONVERSATIONAL_CHUNK_MAX: usize = 320;

const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "no", "fig",
    "al", "inc", "ltd",
];

fn ends_with_abbreviation(before_dot: &str) -> bool {
    let token = before_dot
        .split_whitespace()
        .next_back()
        .unwrap_or("")
        .trim_start_matches(['(', '[', '"', '\'', '“', '‘']);
    let lower = token.to_ascii_lowercase();
    ABBREVIATIONS.contains(&lower.as_str())
}

fn char_to_byte_limit(s: &str, max_chars: usize) -> usize {
    s.char_indices()
        .nth(max_chars)
        .map_or(s.len(), |(idx, _)| idx)
}

fn advance_closing_punct(s: &str, mut byte_idx: usize) -> usize {
    while let Some(ch) = s[byte_idx..].chars().next() {
        if matches!(ch, '"' | '\'' | '”' | '’' | ')' | ']') {
            byte_idx += ch.len_utf8();
        } else {
            break;
        }
    }
    byte_idx
}

/// Split a paragraph longer than `max_chars` (Unicode scalar count) at sentence
/// boundaries (respecting abbreviations and trailing quotes/parens), falling
/// back to word boundaries.
fn split_long_paragraph(text: &str, max_chars: usize) -> Vec<String> {
    if text.chars().count() <= max_chars {
        return vec![text.to_string()];
    }
    let mut pieces = Vec::new();
    let mut rest = text;
    while !rest.trim().is_empty() {
        rest = rest.trim_start();
        if rest.chars().count() <= max_chars {
            pieces.push(rest.trim_end().to_string());
            break;
        }
        let window_end = char_to_byte_limit(rest, max_chars);
        let window = &rest[..window_end];
        let mut cut: Option<usize> = None;
        for (i, ch) in window.char_indices() {
            if matches!(ch, '.' | '!' | '?') {
                if ch == '.' && ends_with_abbreviation(&rest[..i]) {
                    continue;
                }
                let after_punct = advance_closing_punct(rest, i + ch.len_utf8());
                if after_punct > window_end {
                    continue;
                }
                let is_boundary = rest[after_punct..]
                    .chars()
                    .next()
                    .is_some_and(char::is_whitespace);
                if is_boundary {
                    cut = Some(after_punct);
                }
            }
        }
        if cut.is_none() {
            cut = window
                .char_indices()
                .filter(|(_, ch)| ch.is_whitespace())
                .map(|(i, _)| i)
                .next_back();
        }
        let cut = match cut {
            Some(cut) if cut > 0 => cut,
            _ => match rest[window_end..].find(char::is_whitespace) {
                Some(offset) => window_end + offset,
                None => rest.len(),
            },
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

fn split_conversational_first(text: &str) -> Vec<String> {
    let total = text.chars().count();
    if total <= CONVERSATIONAL_FIRST_CHUNK_MAX {
        return vec![text.to_string()];
    }
    let window_end = char_to_byte_limit(text, CONVERSATIONAL_FIRST_CHUNK_MAX);
    let window = &text[..window_end];
    let mut first_sentence: Option<usize> = None;
    let mut first_clause: Option<usize> = None;
    for (i, ch) in window.char_indices() {
        let chars_so_far = window[..i].chars().count() + 1;
        if chars_so_far < CONVERSATIONAL_FIRST_CHUNK_MIN {
            continue;
        }
        if matches!(ch, '.' | '!' | '?') {
            if ch == '.' && ends_with_abbreviation(&text[..i]) {
                continue;
            }
            let after = advance_closing_punct(text, i + ch.len_utf8());
            if text[after..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
            {
                first_sentence = Some(after);
                break;
            }
        } else if first_clause.is_none()
            && matches!(ch, ';' | ':' | ',' | '—')
            && text[i + ch.len_utf8()..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
        {
            first_clause = Some(i + ch.len_utf8());
        }
    }
    let cut = first_sentence.or(first_clause);
    if let Some(idx) = cut {
        let head = text[..idx].trim();
        let tail = text[idx..].trim();
        if !head.is_empty() && !tail.is_empty() {
            let mut out = vec![head.to_string()];
            out.extend(split_long_paragraph(tail, CONVERSATIONAL_CHUNK_MAX));
            return out;
        }
    }
    split_long_paragraph(text, CONVERSATIONAL_CHUNK_MAX)
}

/// Keeps paragraphs intact for synthesis, then groups them into adaptive bursts.
pub fn plan_chunks_and_bursts(
    cleaned_text: &str,
    short_max_chars: usize,
    long_window_chars: usize,
) -> BurstPlan {
    plan_chunks_with_profile(
        cleaned_text,
        ChunkProfile::Document,
        short_max_chars,
        long_window_chars,
    )
}

pub fn plan_chunks_with_profile(
    cleaned_text: &str,
    profile: ChunkProfile,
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
        let pieces = match profile {
            ChunkProfile::Document => split_long_paragraph(&text, MAX_CHUNK_CHARS),
            ChunkProfile::Conversational if chunks.is_empty() => split_conversational_first(&text),
            ChunkProfile::Conversational => split_long_paragraph(&text, CONVERSATIONAL_CHUNK_MAX),
        };
        for piece in pieces {
            let index = chunks.len();
            chunks.push(SpeechChunk {
                index,
                paragraph_index,
                text: piece,
            });
        }
    }

    let total_chars: usize = chunks.iter().map(|c| c.text.chars().count()).sum();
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
        let len = chunk.text.chars().count();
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

    #[test]
    fn conversational_profile_splits_first_chunk_early_for_low_ttfa() {
        let text = "Okay, let's check the logs right now. After that we can isolate the slow step in the worker loop and make sure audio playback stays smooth without any underruns or pauses during normal conversation.";
        let plan = plan_chunks_with_profile(text, ChunkProfile::Conversational, 1800, 4500);
        let chunks = &plan.windows[0];
        assert!(chunks.len() >= 2);
        let first_len = chunks[0].text.chars().count();
        assert!(
            (CONVERSATIONAL_FIRST_CHUNK_MIN..=CONVERSATIONAL_FIRST_CHUNK_MAX).contains(&first_len),
            "unexpected first chunk length: {first_len} ({:?})",
            chunks[0].text
        );
    }

    #[test]
    fn hygiene_handles_images_nested_parens_and_exact_fence_lengths() {
        let cfg = HygieneConfig::default();
        let src = "See ![logo](https://example.com/a_(b).png) and [docs](https://en.wikipedia.org/wiki/Rust_(programming_language)).\n````md\n```rust\nfn nested() {}\n```\n````\nAfter.";
        let cleaned = apply_default_hygiene(src, &cfg);
        assert!(cleaned.contains("See logo and docs."));
        assert!(!cleaned.contains("nested()"));
        assert!(cleaned.contains("md code block skipped."));
        assert!(cleaned.contains("After."));
    }

    #[test]
    fn hygiene_ignores_inline_triple_backticks_and_strips_query_and_fragment() {
        let cfg = HygieneConfig::default();
        let src = "Use ```inline``` here.\nNext paragraph with https://example.com?a=1&b=2 and https://example.org#top and https://example.net:";
        let cleaned = apply_default_hygiene(src, &cfg);
        assert!(cleaned.contains("Next paragraph"));
        assert!(
            cleaned
                .contains("link to example.com and link to example.org and link to example.net:")
        );
        assert!(!cleaned.contains("?a=1"));
        assert!(!cleaned.contains("#top"));
        assert!(!cleaned.contains("net::"));
    }

    #[test]
    fn hygiene_does_not_emit_extra_blank_lines_inside_skipped_code_block() {
        let cfg = HygieneConfig {
            code_block_mode: CodeBlockMode::Skip,
            ..HygieneConfig::default()
        };
        let src = "Before.\n```rust\nline1\n\nline2\n```\nAfter.";
        let cleaned = apply_default_hygiene(src, &cfg);
        assert_eq!(cleaned, "Before.\nAfter.");
    }
}
