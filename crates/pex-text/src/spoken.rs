//! Speech formatter for coding-agent replies (Claude Code, Codex, Antigravity, T3 Code).
//!
//! Strips terminal escapes, code fences, diff hunks, tables, raw JSON blobs,
//! file URLs / long absolute paths, and git commit SHAs so replies read
//! naturally aloud without spelling out raw syntax.

use pex_core::config::SpokenMode;
use regex::Regex;
use std::sync::OnceLock;

#[derive(Default)]
struct ArtifactCounts {
    code_blocks: usize,
    diff_hunks: usize,
    tables: usize,
    json_blocks: usize,
}

impl ArtifactCounts {
    fn any(&self) -> bool {
        self.code_blocks > 0 || self.diff_hunks > 0 || self.tables > 0 || self.json_blocks > 0
    }

    fn summary_phrases(&self) -> Vec<&'static str> {
        let mut parts = Vec::new();
        if self.code_blocks > 0 {
            parts.push("code changes");
        }
        if self.diff_hunks > 0 {
            parts.push("diffs");
        }
        if self.tables > 0 {
            parts.push(if self.tables == 1 {
                "a table"
            } else {
                "tables"
            });
        }
        if self.json_blocks > 0 {
            parts.push("structured data");
        }
        parts
    }
}

fn ansi_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
            .expect("static ANSI regex is valid")
    })
}

fn file_url_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"file://[^\s)\]>]+").expect("static file URL regex is valid"))
}

fn abs_path_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Match absolute paths with at least two segments so short ratios/flags aren't touched.
        Regex::new(r"(?:^|[\s(\['])(/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+(?::\d+(?::\d+)?)?(?:#L?\d+(?:-L?\d+)?)?)")
            .expect("static abs path regex is valid")
    })
}

fn http_url_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"https?://[^\s)\]>]+").expect("static http URL regex is valid"))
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

fn is_table_separator(trimmed: &str) -> bool {
    if !trimmed.contains('|') {
        return false;
    }
    let inner = trimmed.trim_matches('|').trim();
    if inner.is_empty() {
        return false;
    }
    inner.split('|').all(|cell| {
        let c = cell.trim();
        !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':' || ch == ' ') && c.contains('-')
    })
}

fn is_table_row(trimmed: &str) -> bool {
    trimmed.starts_with('|') && trimmed.ends_with('|') && trimmed.len() >= 3
}

fn is_diff_start(trimmed: &str) -> bool {
    trimmed.starts_with("diff --git ")
        || trimmed.starts_with("@@ ")
        || trimmed.starts_with("--- a/")
        || trimmed.starts_with("+++ b/")
        || trimmed.starts_with("--- /dev/null")
        || trimmed.starts_with("+++ /dev/null")
}

fn is_diff_header(trimmed: &str) -> bool {
    trimmed.starts_with("diff --git ")
        || trimmed.starts_with("index ")
        || trimmed.starts_with("new file mode ")
        || trimmed.starts_with("deleted file mode ")
        || trimmed.starts_with("rename from ")
        || trimmed.starts_with("rename to ")
        || trimmed.starts_with("similarity index ")
        || trimmed.starts_with("--- ")
        || trimmed.starts_with("+++ ")
}

/// Parse unified-diff hunk line counts from `@@ -old[,count] +new[,count] @@`.
fn parse_hunk_remaining(trimmed: &str) -> Option<(usize, usize)> {
    let rest = trimmed.strip_prefix("@@ ")?;
    let header_end = rest.find(" @@")?;
    let mut parts = rest[..header_end].split_whitespace();
    let old_part = parts.next()?.strip_prefix('-')?;
    let new_part = parts.next()?.strip_prefix('+')?;
    let parse_count = |s: &str| -> Option<usize> {
        match s.split_once(',') {
            Some((_, count)) => count.parse::<usize>().ok(),
            None => Some(1),
        }
    };
    Some((parse_count(old_part)?, parse_count(new_part)?))
}

fn looks_like_json_blob(candidate: &str) -> bool {
    let t = candidate.trim();
    if t.len() < 20 && !t.contains('\n') {
        return false;
    }
    let bounded =
        (t.starts_with('{') && t.ends_with('}')) || (t.starts_with('[') && t.ends_with(']'));
    bounded && serde_json::from_str::<serde_json::Value>(t).is_ok()
}

fn path_basename(raw: &str) -> &str {
    let without_scheme = raw.strip_prefix("file://").unwrap_or(raw);
    let without_frag = without_scheme.split('#').next().unwrap_or(without_scheme);
    let without_line = without_frag.split(':').next().unwrap_or(without_frag);
    let trimmed = without_line.trim_end_matches('/');
    trimmed.rsplit('/').next().unwrap_or(trimmed)
}

fn replace_abs_paths(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut last = 0;
    for caps in abs_path_regex().captures_iter(line) {
        let full = caps.get(0).expect("full match");
        let path_m = caps.get(1).expect("path group");
        out.push_str(&line[last..path_m.start()]);
        let base = path_basename(path_m.as_str());
        if base.is_empty() {
            out.push_str(path_m.as_str());
        } else {
            out.push_str(base);
        }
        last = full.end();
    }
    out.push_str(&line[last..]);
    out
}

fn replace_file_urls(line: &str) -> String {
    file_url_regex()
        .replace_all(line, |caps: &regex::Captures<'_>| {
            let base = path_basename(&caps[0]);
            if base.is_empty() {
                "file".to_string()
            } else {
                base.to_string()
            }
        })
        .into_owned()
}

fn replace_http_urls(line: &str) -> String {
    http_url_regex()
        .replace_all(line, |caps: &regex::Captures<'_>| {
            let url = &caps[0];
            let trailing: String = url
                .chars()
                .rev()
                .take_while(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':'))
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            let rest = url
                .strip_prefix("https://")
                .or_else(|| url.strip_prefix("http://"))
                .unwrap_or(url);
            let host = rest
                .split(['/', '?', '#'])
                .next()
                .unwrap_or(rest)
                .trim_end_matches(['.', ',', ';', ':', '!', '?']);
            if host.is_empty() {
                format!("link{trailing}")
            } else {
                format!("link to {host}{trailing}")
            }
        })
        .into_owned()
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
    // ATX headings
    let hashes = s.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) && s[hashes..].starts_with(char::is_whitespace) {
        s = s[hashes..].trim_start();
    }
    // Blockquotes
    while let Some(rest) = s.strip_prefix("> ") {
        s = rest.trim_start();
    }
    // Bullet markers
    if let Some(rest) = s
        .strip_prefix("- ")
        .or_else(|| s.strip_prefix("* "))
        .or_else(|| s.strip_prefix("+ "))
    {
        s = rest.trim_start();
    } else if let Some(dot_pos) = s.find(". ")
        && dot_pos > 0
        && dot_pos <= 4
        && s[..dot_pos].bytes().all(|b| b.is_ascii_digit())
    {
        s = s[dot_pos + 2..].trim_start();
    }

    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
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
                let label = label.trim();
                if !label.is_empty() {
                    if label.starts_with("file://") {
                        out.push_str(path_basename(label));
                    } else {
                        out.push_str(label);
                    }
                }
                i = close_paren + 1;
                continue;
            }
        }
        let ch = chars[i];
        let underscore_in_word = ch == '_'
            && i > 0
            && chars[i - 1].is_alphanumeric()
            && chars.get(i + 1).is_some_and(|c| c.is_alphanumeric());
        if ch != '`' && ch != '*' && (ch != '_' || underscore_in_word) {
            out.push(ch);
        }
        i += 1;
    }
    out
}

fn is_git_sha(token: &str) -> bool {
    let trimmed = token.trim_matches(|c: char| {
        matches!(
            c,
            '(' | ')' | '[' | ']' | ',' | '.' | ';' | ':' | '`' | '\'' | '"'
        )
    });
    let len = trimmed.len();
    if !(7..=40).contains(&len) {
        return false;
    }
    if !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    let has_digit = trimmed.bytes().any(|b| b.is_ascii_digit());
    let has_alpha = trimmed.bytes().any(|b| b.is_ascii_alphabetic());
    has_digit && (has_alpha || len >= 12)
}

fn strip_git_shas(line: &str) -> String {
    let mut kept: Vec<String> = Vec::new();
    for tok in line.split_whitespace() {
        if is_git_sha(tok) {
            // Preserve sentence-ending punctuation if attached to the SHA.
            if let Some(last) = tok.chars().last()
                && matches!(last, '.' | ',' | '!' | '?' | ';' | ':')
                && let Some(prev) = kept.last_mut()
                && !prev.ends_with(['.', ',', '!', '?', ';', ':'])
            {
                prev.push(last);
            }
            continue;
        }
        kept.push(tok.to_string());
    }
    kept.join(" ")
}

fn clean_prose_line(line: &str) -> String {
    let step1 = strip_markdown_inline(line);
    let step2 = replace_file_urls(&step1);
    let step3 = replace_abs_paths(&step2);
    let step4 = replace_http_urls(&step3);
    let step5 = strip_git_shas(&step4);
    step5
        .replace("()", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn ends_with_abbreviation(before_dot: &str) -> bool {
    const ABBREVS: &[&str] = &[
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "no", "fig",
        "al", "inc", "ltd",
    ];
    let token = before_dot
        .split_whitespace()
        .next_back()
        .unwrap_or("")
        .trim_start_matches(['(', '[', '"', '\'', '“', '‘']);
    ABBREVS.contains(&token.to_ascii_lowercase().as_str())
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut i = 0;
    while i < chars.len() {
        let (byte_idx, ch) = chars[i];
        if matches!(ch, '.' | '!' | '?') {
            if ch == '.' && ends_with_abbreviation(&text[..byte_idx]) {
                i += 1;
                continue;
            }
            let mut end = byte_idx + ch.len_utf8();
            let mut j = i + 1;
            while j < chars.len() && matches!(chars[j].1, '"' | '\'' | '”' | '’' | ')' | ']') {
                end = chars[j].0 + chars[j].1.len_utf8();
                j += 1;
            }
            let at_end = j >= chars.len();
            let before_space = !at_end && chars[j].1.is_whitespace();
            if at_end || before_space {
                let sentence = text[start..end].trim();
                if !sentence.is_empty() {
                    out.push(sentence.to_string());
                }
                start = end;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

fn join_natural_list(items: &[&str]) -> String {
    match items {
        [] => String::new(),
        [a] => (*a).to_string(),
        [a, b] => format!("{a} and {b}"),
        [rest @ .., last] => format!("{}, and {last}", rest.join(", ")),
    }
}

fn detect_test_cue(raw_lower: &str, prose_lower: &str) -> Option<&'static str> {
    if prose_lower.contains("tests pass") || prose_lower.contains("all tests") {
        return None;
    }
    if raw_lower.contains("test result: ok") || raw_lower.contains("0 failed") {
        Some("tests passed")
    } else if raw_lower.contains("test result: failed") {
        Some("some tests failed")
    } else {
        None
    }
}

fn ensure_terminal_punct(s: &mut String) {
    if let Some(last) = s.chars().last()
        && !matches!(last, '.' | '!' | '?')
    {
        s.push('.');
    }
}

/// Format a coding-agent reply for natural speech according to `mode` and `max_sentences`.
///
/// `max_sentences` applies to [`SpokenMode::Concise`] (`0` means unlimited).
pub fn format_agent_reply(text: &str, mode: SpokenMode, max_sentences: usize) -> String {
    if text.trim().is_empty() {
        return String::new();
    }

    let stripped = ansi_regex().replace_all(text, "");
    let raw_lower = stripped.to_ascii_lowercase();
    let lines: Vec<&str> = stripped.lines().collect();

    let mut artifacts = ArtifactCounts::default();
    let mut prose_parts: Vec<String> = Vec::new();
    let mut open_fence: Option<(char, usize)> = None;
    let mut in_diff = false;
    let mut diff_hunk_remaining: Option<(usize, usize)> = None;
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        // Fenced code blocks.
        if let Some((marker, len, rest)) = parse_fence(trimmed) {
            match open_fence {
                None => {
                    open_fence = Some((marker, len));
                    artifacts.code_blocks += 1;
                    in_diff = false;
                    i += 1;
                    continue;
                }
                Some((open_char, open_len))
                    if marker == open_char && len >= open_len && rest.trim().is_empty() =>
                {
                    open_fence = None;
                    i += 1;
                    continue;
                }
                Some(_) => {}
            }
        }
        if open_fence.is_some() {
            i += 1;
            continue;
        }

        // Diff hunks.
        if in_diff {
            if trimmed.is_empty() {
                in_diff = false;
                diff_hunk_remaining = None;
                i += 1;
                continue;
            }
            if let Some(counts) = parse_hunk_remaining(trimmed) {
                diff_hunk_remaining = Some(counts);
                i += 1;
                continue;
            }
            if is_diff_header(trimmed) {
                if trimmed.starts_with("diff --git ") {
                    diff_hunk_remaining = None;
                }
                i += 1;
                continue;
            }
            if trimmed.starts_with(r"\ No newline") {
                i += 1;
                continue;
            }
            if let Some((old_rem, new_rem)) = diff_hunk_remaining {
                let next_counts = if line.starts_with('+') && new_rem > 0 {
                    Some((old_rem, new_rem - 1))
                } else if line.starts_with('-') && old_rem > 0 {
                    Some((old_rem - 1, new_rem))
                } else if line.starts_with(' ') && old_rem > 0 && new_rem > 0 {
                    Some((old_rem - 1, new_rem - 1))
                } else {
                    None
                };
                if let Some(updated) = next_counts {
                    if updated == (0, 0) {
                        in_diff = false;
                        diff_hunk_remaining = None;
                    } else {
                        diff_hunk_remaining = Some(updated);
                    }
                    i += 1;
                    continue;
                }
                in_diff = false;
                diff_hunk_remaining = None;
            } else if line.starts_with('+') || line.starts_with('-') {
                i += 1;
                continue;
            } else {
                in_diff = false;
            }
        }
        if is_diff_start(trimmed) {
            artifacts.diff_hunks += 1;
            in_diff = true;
            diff_hunk_remaining = parse_hunk_remaining(trimmed);
            i += 1;
            continue;
        }

        // Markdown tables (header + separator, or contiguous |...| rows).
        if is_table_row(trimmed)
            || (trimmed.contains('|')
                && i + 1 < lines.len()
                && is_table_separator(lines[i + 1].trim()))
        {
            artifacts.tables += 1;
            i += 1;
            while i < lines.len() {
                let row = lines[i].trim();
                if is_table_row(row) || is_table_separator(row) {
                    i += 1;
                } else {
                    break;
                }
            }
            continue;
        }

        // Raw JSON blobs (single-line or multi-line).
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            if looks_like_json_blob(trimmed) {
                artifacts.json_blocks += 1;
                i += 1;
                continue;
            }
            let open_ch = trimmed.chars().next().unwrap_or('{');
            let close_ch = if open_ch == '{' { '}' } else { ']' };
            let mut depth = 0isize;
            let mut end_idx = None;
            let mut buf = String::new();
            for (offset, candidate) in lines[i..].iter().enumerate().take(200) {
                if offset > 0 {
                    buf.push('\n');
                }
                buf.push_str(candidate);
                let mut in_str = false;
                let mut esc = false;
                for ch in candidate.chars() {
                    if in_str {
                        if esc {
                            esc = false;
                        } else if ch == '\\' {
                            esc = true;
                        } else if ch == '"' {
                            in_str = false;
                        }
                        continue;
                    }
                    match ch {
                        '"' => in_str = true,
                        c if c == open_ch => depth += 1,
                        c if c == close_ch => {
                            depth -= 1;
                            if depth == 0 {
                                end_idx = Some(i + offset);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                if end_idx.is_some() {
                    break;
                }
            }
            if let Some(end) = end_idx
                && looks_like_json_blob(&buf)
            {
                artifacts.json_blocks += 1;
                i = end + 1;
                continue;
            }
        }

        if trimmed.is_empty() {
            i += 1;
            continue;
        }

        let cleaned = clean_prose_line(line);
        if !cleaned.is_empty() {
            prose_parts.push(cleaned);
        }
        i += 1;
    }

    let mut combined = String::new();
    for part in prose_parts {
        if !combined.is_empty() {
            if !combined.ends_with(['.', '!', '?', ':']) {
                combined.push('.');
            }
            combined.push(' ');
        }
        combined.push_str(&part);
    }

    let sentences = split_sentences(&combined);
    let prose_lower = combined.to_ascii_lowercase();
    let mut cues = artifacts.summary_phrases();
    if let Some(test_cue) = detect_test_cue(&raw_lower, &prose_lower) {
        cues.push(test_cue);
    }

    match mode {
        SpokenMode::Full => {
            if sentences.is_empty() {
                return if artifacts.any() {
                    let list = join_natural_list(&cues);
                    format!("Included {list}.")
                } else {
                    String::new()
                };
            }
            sentences.join(" ")
        }
        SpokenMode::Concise => {
            let selected: Vec<&str> = if max_sentences == 0 {
                sentences.iter().map(String::as_str).collect()
            } else {
                sentences
                    .iter()
                    .take(max_sentences)
                    .map(String::as_str)
                    .collect()
            };
            if selected.is_empty() {
                return if artifacts.any() {
                    let list = join_natural_list(&cues);
                    format!("Included {list}.")
                } else {
                    String::new()
                };
            }
            let mut out = selected.join(" ");
            if !cues.is_empty() {
                ensure_terminal_punct(&mut out);
                let list = join_natural_list(&cues);
                out.push_str(&format!(" Plus {list}."));
            }
            out
        }
        SpokenMode::Summary => {
            let selected: Vec<&str> = sentences.iter().take(2).map(String::as_str).collect();
            if selected.is_empty() {
                return if !cues.is_empty() {
                    let list = join_natural_list(&cues);
                    format!("Summary: {list}.")
                } else {
                    String::new()
                };
            }
            let mut out = selected.join(" ");
            if !cues.is_empty() {
                ensure_terminal_punct(&mut out);
                let list = join_natural_list(&cues);
                out.push_str(&format!(" Included {list}."));
            }
            out
        }
    }
}

/// Format a coding-agent reply for speech, optionally prepending `"{prefix}: "`
/// when the formatted text is non-empty and does not already begin with `prefix`.
pub fn format_agent_reply_with_prefix(
    text: &str,
    mode: SpokenMode,
    max_sentences: usize,
    prefix: Option<&str>,
) -> String {
    let formatted = format_agent_reply(text, mode, max_sentences);
    if formatted.is_empty() {
        return formatted;
    }
    let Some(prefix) = prefix.map(str::trim).filter(|p| !p.is_empty()) else {
        return formatted;
    };
    let lower_fmt = formatted.to_lowercase();
    let lower_prefix = prefix.to_lowercase();
    if let Some(rest) = lower_fmt.strip_prefix(&lower_prefix)
        && (rest.is_empty() || rest.starts_with([':', ',', '-', ' ', '\u{2014}', '\u{2013}']))
    {
        return formatted;
    }
    format!("{prefix}: {formatted}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_whitespace_inputs_return_empty() {
        for mode in [SpokenMode::Full, SpokenMode::Concise, SpokenMode::Summary] {
            assert_eq!(format_agent_reply("", mode, 3), "");
            assert_eq!(format_agent_reply("   \n\t\n", mode, 3), "");
        }
    }

    #[test]
    fn strips_ansi_markdown_file_urls_paths_and_git_shas() {
        let raw = "\x1b[32m## Summary\x1b[0m\nUpdated [lib.rs](file:///home/u/repo/crates/pex-core/src/lib.rs#L12) and /home/u/repo/src/main.rs:42:5 in commit 1a2b3c4d5e6f.\nAlso see **bold text** and `my_func`.";
        let full = format_agent_reply(raw, SpokenMode::Full, 3);
        assert!(!full.contains("\x1b["));
        assert!(!full.contains("##"));
        assert!(!full.contains("file://"));
        assert!(!full.contains("/home/u/repo"));
        assert!(!full.contains("1a2b3c4d5e6f"));
        assert!(!full.contains("**"));
        assert!(full.contains("lib.rs"));
        assert!(full.contains("main.rs"));
        assert!(full.contains("bold text"));
        assert!(full.contains("my_func"));
    }

    #[test]
    fn strips_code_fences_diffs_tables_and_json_and_summarizes_in_concise_and_summary() {
        let reply = r#"I fixed the cancellation race in lifecycle management. The reaper now checks the active generation before unloading. Extra detail sentence three. Fourth sentence here.

```rust
fn example() { println!("hi"); }
```

diff --git a/src/lib.rs b/src/lib.rs
index 1234567..89abcde 100644
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1,3 +1,4 @@
-old
+new

| Crate | Status |
| --- | --- |
| pex-core | ok |

{
  "ok": true,
  "passed": 50,
  "failed": 0
}
"#;
        let full = format_agent_reply(reply, SpokenMode::Full, 2);
        assert!(!full.contains("println!"));
        assert!(!full.contains("diff --git"));
        assert!(!full.contains("@@"));
        assert!(!full.contains("| Crate |"));
        assert!(!full.contains("\"passed\""));
        assert!(full.contains("Fourth sentence here."));

        let concise = format_agent_reply(reply, SpokenMode::Concise, 2);
        assert!(concise.contains("I fixed the cancellation race"));
        assert!(concise.contains("The reaper now checks"));
        assert!(!concise.contains("Extra detail sentence three"));
        assert!(concise.contains("Plus code changes, diffs, a table, and structured data."));

        let unlimited = format_agent_reply(reply, SpokenMode::Concise, 0);
        assert!(unlimited.contains("Fourth sentence here."));
        assert!(unlimited.contains("Plus code changes"));

        let summary = format_agent_reply(reply, SpokenMode::Summary, 1);
        assert!(summary.contains("I fixed the cancellation race"));
        assert!(summary.contains("The reaper now checks"));
        assert!(!summary.contains("Extra detail sentence three"));
        assert!(summary.contains("Included code changes, diffs, a table, and structured data."));
    }

    #[test]
    fn handles_artifact_only_replies_and_unicode() {
        let code_only = "```python\nprint('héllo')\n```";
        assert_eq!(
            format_agent_reply(code_only, SpokenMode::Concise, 2),
            "Included code changes."
        );
        let unicode = "Café updated — naïve check passed! Всё отлично.";
        let out = format_agent_reply(unicode, SpokenMode::Full, 3);
        assert!(out.contains("Café updated"));
        assert!(out.contains("Всё отлично."));
    }

    #[test]
    fn does_not_strip_normal_words_or_short_dates_as_shas() {
        let text = "A decade ago in 20261230 we kept the facade intact for commit deadbeef.";
        let out = format_agent_reply(text, SpokenMode::Full, 3);
        assert!(out.contains("decade"));
        assert!(out.contains("20261230"));
        assert!(out.contains("facade"));
        assert!(out.contains("deadbeef"));
    }

    #[test]
    fn preserves_indented_prose_immediately_after_diff_hunk() {
        let reply = "Updated the parser.\n@@ -1,2 +1,2 @@\n context\n-old\n+new\n  Indented summary sentence right after the diff.";
        let out = format_agent_reply(reply, SpokenMode::Full, 3);
        assert!(!out.contains("context"));
        assert!(!out.contains("-old"));
        assert!(!out.contains("+new"));
        assert!(out.contains("Updated the parser."));
        assert!(out.contains("Indented summary sentence right after the diff."));
    }

    #[test]
    fn format_agent_reply_with_prefix_prepends_only_when_needed() {
        assert_eq!(
            format_agent_reply_with_prefix("Tests passed.", SpokenMode::Full, 3, Some("Claude")),
            "Claude: Tests passed."
        );
        assert_eq!(
            format_agent_reply_with_prefix(
                "claude: Tests passed.",
                SpokenMode::Full,
                3,
                Some("Claude")
            ),
            "claude: Tests passed."
        );
        assert_eq!(
            format_agent_reply_with_prefix("   ", SpokenMode::Full, 3, Some("Claude")),
            ""
        );
        assert_eq!(
            format_agent_reply_with_prefix("Tests passed.", SpokenMode::Full, 3, Some("  ")),
            "Tests passed."
        );
        assert_eq!(
            format_agent_reply_with_prefix("Tests passed.", SpokenMode::Full, 3, None),
            "Tests passed."
        );
    }
}
