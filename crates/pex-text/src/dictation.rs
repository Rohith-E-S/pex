//! Post-STT dictation cleanup: trailing voice commands, filler stripping, and
//! single-pass custom developer-term dictionary replacements.

use std::collections::BTreeMap;

/// Terminal voice action detected at the end of a dictated utterance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictationCommand {
    None,
    Submit,
    Cancel,
}

/// Output of [`process_dictation`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessedDictation {
    pub text: String,
    pub command: DictationCommand,
    pub fillers_removed: usize,
    pub replacements_applied: usize,
}

const CANCEL_COMMANDS: &[&str] = &[
    "cancel dictation",
    "scratch that",
    "discard that",
    "never mind",
];

const SUBMIT_COMMANDS: &[&str] = &[
    "submit that",
    "press enter",
    "hit enter",
    "send it",
    "submit",
];

const FILLERS: &[&str] = &["um", "umm", "uh", "uhh", "er", "erm", "ah"];

fn is_cmd_separator(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '.' | ',' | '!' | '?' | ';' | ':' | '—' | '–')
}

fn is_filler_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '\'' || ch == '_'
}

fn is_dict_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn normalize_whitespace(raw: &str) -> String {
    let lines: Vec<String> = raw
        .split('\n')
        .map(|line| {
            line.trim_end_matches('\r')
                .split([' ', '\t'])
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    let start = lines.iter().position(|l| !l.is_empty());
    let end = lines.iter().rposition(|l| !l.is_empty());
    match (start, end) {
        (Some(s), Some(e)) => lines[s..=e].join("\n"),
        _ => String::new(),
    }
}

fn strip_trailing_command(text: &str) -> (DictationCommand, String) {
    let trimmed_end = text.trim_end_matches(|c: char| is_cmd_separator(c));
    if trimmed_end.is_empty() {
        return (DictationCommand::None, text.to_string());
    }
    let lower_end = trimmed_end.to_lowercase();

    for cmd in CANCEL_COMMANDS {
        if let Some(byte_prefix_len) = match_trailing_phrase(trimmed_end, &lower_end, cmd) {
            let _ = byte_prefix_len;
            return (DictationCommand::Cancel, String::new());
        }
    }

    for cmd in SUBMIT_COMMANDS {
        if let Some(byte_prefix_len) = match_trailing_phrase(trimmed_end, &lower_end, cmd) {
            let remaining = trimmed_end[..byte_prefix_len]
                .trim_end_matches(|c: char| is_cmd_separator(c))
                .to_string();
            return (DictationCommand::Submit, remaining);
        }
    }

    (DictationCommand::None, text.to_string())
}

/// If `phrase` matches the end of `trimmed_end` on a valid boundary, return the
/// byte index in `trimmed_end` where `phrase` starts.
fn match_trailing_phrase(trimmed_end: &str, lower_end: &str, phrase: &str) -> Option<usize> {
    if !lower_end.ends_with(phrase) {
        return None;
    }
    // Map lowercase character count back to `trimmed_end` byte index so
    // non-ASCII case folding cannot cause byte-boundary mismatches.
    let phrase_chars = phrase.chars().count();
    let lower_chars = lower_end.chars().count();
    if phrase_chars > lower_chars {
        return None;
    }
    let start_char_idx = lower_chars - phrase_chars;
    let orig_start = if start_char_idx == 0 {
        0
    } else {
        let mut iter = trimmed_end.char_indices();
        let mut seen_lower = 0usize;
        let mut found = None;
        for (idx, ch) in &mut iter {
            if seen_lower == start_char_idx {
                found = Some(idx);
                break;
            }
            seen_lower += ch.to_lowercase().count();
        }
        found?
    };
    let prev_ok = trimmed_end[..orig_start]
        .chars()
        .next_back()
        .is_none_or(is_cmd_separator);
    prev_ok.then_some(orig_start)
}

fn strip_fillers_from_line(line: &str) -> (String, usize) {
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let mut out = String::with_capacity(line.len());
    let mut removed = 0usize;
    let mut i = 0;

    while i < chars.len() {
        let (byte_start, ch) = chars[i];
        if is_filler_word_char(ch) {
            let mut j = i + 1;
            while j < chars.len() && is_filler_word_char(chars[j].1) {
                j += 1;
            }
            let byte_end = if j < chars.len() {
                chars[j].0
            } else {
                line.len()
            };
            let word = &line[byte_start..byte_end];
            let prev_is_hyphen =
                i > 0 && chars[i - 1].1 == '-' && i >= 2 && chars[i - 2].1.is_alphanumeric();
            let next_is_hyphen = j < chars.len()
                && chars[j].1 == '-'
                && j + 1 < chars.len()
                && chars[j + 1].1.is_alphanumeric();
            if !prev_is_hyphen
                && !next_is_hyphen
                && FILLERS.contains(&word.to_ascii_lowercase().as_str())
            {
                removed += 1;
                // Drop a comma/semicolon directly attached to the removed filler
                // (e.g. "um, let's go" -> "let's go", "go, uh, now" -> "go now").
                if j < chars.len() && matches!(chars[j].1, ',' | ';') {
                    j += 1;
                }
                i = j;
                continue;
            }
            out.push_str(word);
            i = j;
            continue;
        }
        out.push(ch);
        i += 1;
    }

    if removed == 0 {
        return (line.to_string(), 0);
    }

    // Tidy orphaned punctuation spacing left after filler removal.
    let collapsed = out
        .split([' ', '\t'])
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let mut cleaned = String::with_capacity(collapsed.len());
    for ch in collapsed.chars() {
        if matches!(ch, ',' | ';' | '.' | '!' | '?') && cleaned.ends_with(' ') {
            cleaned.pop();
        }
        if matches!(ch, '.' | '!' | '?') {
            while cleaned.ends_with([',', ';']) {
                cleaned.pop();
            }
        }
        if ch == ',' && (cleaned.is_empty() || cleaned.ends_with([',', ';'])) {
            continue;
        }
        cleaned.push(ch);
    }
    let final_line = cleaned
        .trim_start_matches(|c: char| c.is_whitespace() || matches!(c, ',' | ';'))
        .trim_end()
        .to_string();
    (final_line, removed)
}

/// Match `needle` (already lowercased) against `haystack` starting at byte index 0,
/// case-insensitively and char-by-char. Returns the matched byte length in `haystack`.
fn match_prefix_case_insensitive(haystack: &str, needle_lower: &str) -> Option<usize> {
    let mut needle_chars = needle_lower.chars().peekable();
    let mut byte_len = 0usize;
    for ch in haystack.chars() {
        if needle_chars.peek().is_none() {
            return Some(byte_len);
        }
        for lc in ch.to_lowercase() {
            if needle_chars.next() != Some(lc) {
                return None;
            }
        }
        byte_len += ch.len_utf8();
    }
    needle_chars.peek().is_none().then_some(byte_len)
}

fn apply_dictionary(text: &str, dictionary: &BTreeMap<String, String>) -> (String, usize) {
    if dictionary.is_empty() || text.is_empty() {
        return (text.to_string(), 0);
    }
    let mut entries: Vec<(String, &str)> = dictionary
        .iter()
        .filter_map(|(k, v)| {
            let kt = k.trim();
            (!kt.is_empty()).then(|| (kt.to_lowercase(), v.as_str()))
        })
        .collect();
    // Longest key first so multi-word / more-specific phrases win over prefixes.
    entries.sort_by(|(a, _), (b, _)| {
        b.chars()
            .count()
            .cmp(&a.chars().count())
            .then_with(|| a.cmp(b))
    });

    let mut out = String::with_capacity(text.len());
    let mut replacements = 0usize;
    let mut pos = 0usize;

    while pos < text.len() {
        let prev_is_word = text[..pos]
            .chars()
            .next_back()
            .is_some_and(is_dict_word_char);
        if !prev_is_word {
            let rest = &text[pos..];
            let mut matched: Option<(usize, &str)> = None;
            for (needle_lower, replacement) in &entries {
                if let Some(m_len) = match_prefix_case_insensitive(rest, needle_lower) {
                    let next_is_word = rest[m_len..].chars().next().is_some_and(is_dict_word_char);
                    if !next_is_word {
                        matched = Some((m_len, *replacement));
                        break;
                    }
                }
            }
            if let Some((m_len, replacement)) = matched {
                out.push_str(replacement);
                replacements += 1;
                pos += m_len;
                continue;
            }
        }
        let ch = text[pos..].chars().next().expect("pos < text.len()");
        out.push(ch);
        pos += ch.len_utf8();
    }

    (out, replacements)
}

/// Process a raw STT transcript into injectable dictation text.
pub fn process_dictation(
    raw: &str,
    voice_commands: bool,
    strip_fillers: bool,
    dictionary: &BTreeMap<String, String>,
) -> ProcessedDictation {
    let mut text = normalize_whitespace(raw);
    if text.is_empty() {
        return ProcessedDictation {
            text,
            command: DictationCommand::None,
            fillers_removed: 0,
            replacements_applied: 0,
        };
    }

    let command = if voice_commands {
        let (cmd, stripped) = strip_trailing_command(&text);
        text = stripped;
        if cmd == DictationCommand::Cancel {
            return ProcessedDictation {
                text: String::new(),
                command: DictationCommand::Cancel,
                fillers_removed: 0,
                replacements_applied: 0,
            };
        }
        cmd
    } else {
        DictationCommand::None
    };

    let mut fillers_removed = 0usize;
    if strip_fillers && !text.is_empty() {
        let mut lines = Vec::new();
        for line in text.split('\n') {
            let (cleaned, count) = strip_fillers_from_line(line);
            fillers_removed += count;
            if !cleaned.is_empty() {
                lines.push(cleaned);
            }
        }
        text = lines.join("\n");
    }

    let (replaced, replacements_applied) = apply_dictionary(&text, dictionary);
    text = normalize_whitespace(&replaced);

    ProcessedDictation {
        text,
        command,
        fillers_removed,
        replacements_applied,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_whitespace_inputs() {
        let dict = BTreeMap::new();
        let res = process_dictation("   \t\n  ", true, true, &dict);
        assert_eq!(res.text, "");
        assert_eq!(res.command, DictationCommand::None);
        assert_eq!(res.fillers_removed, 0);
        assert_eq!(res.replacements_applied, 0);
    }

    #[test]
    fn cancel_commands_clear_text() {
        let dict = BTreeMap::new();
        for input in [
            "scratch that",
            "please update the file, scratch that.",
            "Cancel Dictation!",
            "never mind",
            "send it discard that",
        ] {
            let res = process_dictation(input, true, true, &dict);
            assert_eq!(res.command, DictationCommand::Cancel, "{input}");
            assert_eq!(res.text, "", "{input}");
        }
        // Disabled voice commands preserve text verbatim.
        let kept = process_dictation("scratch that", false, true, &dict);
        assert_eq!(kept.command, DictationCommand::None);
        assert_eq!(kept.text, "scratch that");
    }

    #[test]
    fn submit_commands_strip_trailing_phrase_without_breaking_mid_sentence() {
        let dict = BTreeMap::new();
        let res = process_dictation("fix the build, send it.", true, true, &dict);
        assert_eq!(res.command, DictationCommand::Submit);
        assert_eq!(res.text, "fix the build");

        let standalone = process_dictation("submit!", true, true, &dict);
        assert_eq!(standalone.command, DictationCommand::Submit);
        assert_eq!(standalone.text, "");

        let press = process_dictation("run cargo test press enter", true, true, &dict);
        assert_eq!(press.command, DictationCommand::Submit);
        assert_eq!(press.text, "run cargo test");

        // Mid-sentence "submit" must remain ordinary prose.
        let mid = process_dictation("please submit a PR today", true, true, &dict);
        assert_eq!(mid.command, DictationCommand::None);
        assert_eq!(mid.text, "please submit a PR today");
    }

    #[test]
    fn strips_standalone_fillers_without_damaging_real_words() {
        let dict = BTreeMap::new();
        let res = process_dictation(
            "Um, uh let's fix the error in umbrella and erase ahoy, erm, there uhh.",
            true,
            true,
            &dict,
        );
        assert_eq!(
            res.text,
            "let's fix the error in umbrella and erase ahoy, there."
        );
        assert_eq!(res.fillers_removed, 4);

        let hyphen = process_dictation("uh-huh that works", true, true, &dict);
        assert_eq!(hyphen.text, "uh-huh that works");
        assert_eq!(hyphen.fillers_removed, 0);

        let kept = process_dictation("um hello uh world", true, false, &dict);
        assert_eq!(kept.text, "um hello uh world");
        assert_eq!(kept.fillers_removed, 0);

        let between = process_dictation("hello, um. world; uh! okay, er?", true, true, &dict);
        assert_eq!(between.text, "hello. world! okay?");
        assert_eq!(between.fillers_removed, 3);
    }

    #[test]
    fn dictionary_applies_longest_first_word_boundary_single_pass() {
        let mut dict = BTreeMap::new();
        dict.insert("pex".into(), "Pex CLI".into());
        dict.insert("t three code".into(), "T3 Code".into());
        dict.insert("t three".into(), "T3".into());
        // Recursive bait: replacement contains another key.
        dict.insert("cli".into(), "command line interface".into());
        dict.insert("café".into(), "Café".into());

        let res = process_dictation(
            "Open t three code and run pex at the apex café.",
            true,
            true,
            &dict,
        );
        // "pex" -> "Pex CLI" must NOT be re-scanned to expand "CLI";
        // "apex" must NOT be touched; "t three code" wins over "t three".
        assert_eq!(res.text, "Open T3 Code and run Pex CLI at the apex Café.");
        assert_eq!(res.replacements_applied, 3);
    }

    #[test]
    fn preserves_intentional_newlines_and_collapses_tabs() {
        let dict = BTreeMap::new();
        let res = process_dictation("first\t\tline  \n  um, second   line\n", true, true, &dict);
        assert_eq!(res.text, "first line\nsecond line");
        assert_eq!(res.fillers_removed, 1);
    }
}
