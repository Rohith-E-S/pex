//! Pure-Rust English G2P and model tokenizers (Kokoro-82M v1.0 & Piper VITS).
//! Uses an embedded common-word pronunciation lexicon + rule-based fallback
//! so English speech sounds natural without GPL dependencies.

use serde_json::Value;
use std::collections::HashMap;
use std::sync::LazyLock;

/// Exact character-to-ID map from `onnx-community/Kokoro-82M-v1.0-ONNX/tokenizer.json`.
pub fn kokoro_char_id(ch: char) -> Option<i64> {
    let id = match ch {
        '$' => 0,
        ';' => 1,
        ':' => 2,
        ',' => 3,
        '.' => 4,
        '!' => 5,
        '?' => 6,
        '—' => 9,
        '…' => 10,
        '"' => 11,
        '(' => 12,
        ')' => 13,
        '“' => 14,
        '”' => 15,
        ' ' => 16,
        '\u{0303}' => 17,
        'ʣ' => 18,
        'ʥ' => 19,
        'ʦ' => 20,
        'ʨ' => 21,
        'ᵝ' => 22,
        'ꭧ' => 23,
        'A' => 24,
        'I' => 25,
        'O' => 31,
        'Q' => 33,
        'S' => 35,
        'T' => 36,
        'W' => 39,
        'Y' => 41,
        'ᵊ' => 42,
        'a' => 43,
        'b' => 44,
        'c' => 45,
        'd' => 46,
        'e' => 47,
        'f' => 48,
        'h' => 50,
        'i' => 51,
        'j' => 52,
        'k' => 53,
        'l' => 54,
        'm' => 55,
        'n' => 56,
        'o' => 57,
        'p' => 58,
        'q' => 59,
        'r' => 60,
        's' => 61,
        't' => 62,
        'u' => 63,
        'v' => 64,
        'w' => 65,
        'x' => 66,
        'y' => 67,
        'z' => 68,
        'ɑ' => 69,
        'ɐ' => 70,
        'ɒ' => 71,
        'æ' => 72,
        'β' => 75,
        'ɔ' => 76,
        'ɕ' => 77,
        'ç' => 78,
        'ɖ' => 80,
        'ð' => 81,
        'ʤ' => 82,
        'ə' => 83,
        'ɚ' => 85,
        'ɛ' => 86,
        'ɜ' => 87,
        'ɟ' => 90,
        'ɡ' => 92,
        'ɥ' => 99,
        'ɨ' => 101,
        'ɪ' => 102,
        'ʝ' => 103,
        'ɯ' => 110,
        'ɰ' => 111,
        'ŋ' => 112,
        'ɳ' => 113,
        'ɲ' => 114,
        'ɴ' => 115,
        'ø' => 116,
        'ɸ' => 118,
        'θ' => 119,
        'œ' => 120,
        'ɹ' => 123,
        'ɾ' => 125,
        'ɻ' => 126,
        'ʁ' => 128,
        'ɽ' => 129,
        'ʂ' => 130,
        'ʃ' => 131,
        'ʈ' => 132,
        'ʧ' => 133,
        'ʊ' => 135,
        'ʋ' => 136,
        'ʌ' => 138,
        'ɣ' => 139,
        'ɤ' => 140,
        'χ' => 142,
        'ʎ' => 143,
        'ʒ' => 147,
        'ʔ' => 148,
        'ˈ' => 156,
        'ˌ' => 157,
        'ː' => 158,
        'ʰ' => 162,
        'ʲ' => 164,
        '↓' => 169,
        '→' => 171,
        '↗' => 172,
        '↘' => 173,
        'ᵻ' => 177,
        _ => return None,
    };
    Some(id)
}

/// Converts English text into an IPA string compatible with Kokoro (`use_misaki_shorthands = true`)
/// or Piper (`use_misaki_shorthands = false`).
pub fn phonemize_english_ipa(text: &str, kokoro_mode: bool) -> String {
    let lex = common_english_lexicon();
    let mut out = String::with_capacity(text.len() * 2);
    let mut word = String::new();

    let flush_word = |w: &str, out: &mut String| {
        if w.is_empty() {
            return;
        }
        let lower = w.to_ascii_lowercase();
        let ipa = if let Some(entry) = lex.get(lower.as_str()) {
            (*entry).to_string()
        } else {
            g2p_word(&lower)
        };
        if kokoro_mode {
            out.push_str(&ipa);
        } else {
            // Piper expects standard single IPA symbols without Kokoro diphthong shorthands.
            let expanded = ipa
                .replace('A', "eɪ")
                .replace('I', "aɪ")
                .replace('O', "oʊ")
                .replace('W', "aʊ")
                .replace('Y', "ɔɪ")
                .replace('ʧ', "tʃ")
                .replace('ʤ', "dʒ");
            out.push_str(&expanded);
        }
    };

    let mut digits = String::new();

    for ch in text.chars() {
        if ch.is_ascii_alphabetic() || (ch == '\'' && !word.is_empty()) {
            if !digits.is_empty() {
                for part in number_words(&digits) {
                    flush_word(&part, &mut out);
                    out.push(' ');
                }
                digits.clear();
            }
            word.push(ch);
        } else if ch.is_ascii_digit() {
            flush_word(&word, &mut out);
            word.clear();
            digits.push(ch);
        } else {
            flush_word(&word, &mut out);
            word.clear();
            if !digits.is_empty() {
                for part in number_words(&digits) {
                    flush_word(&part, &mut out);
                    out.push(' ');
                }
                digits.clear();
            }
            if ch.is_whitespace() {
                if !out.ends_with(' ') && !out.is_empty() {
                    out.push(' ');
                }
            } else if matches!(
                ch,
                '.' | ',' | '!' | '?' | ':' | ';' | '—' | '…' | '(' | ')'
            ) {
                out.push(ch);
            } else if ch == '-' {
                out.push(' ');
            }
        }
    }
    flush_word(&word, &mut out);
    if !digits.is_empty() {
        for part in number_words(&digits) {
            flush_word(&part, &mut out);
            out.push(' ');
        }
    }
    out.trim().to_string()
}

fn number_words(raw: &str) -> Vec<String> {
    let Ok(n) = raw.parse::<u64>() else {
        return raw.chars().map(|c| digit_word(c).to_string()).collect();
    };
    if n > 999_999 {
        return raw.chars().map(|c| digit_word(c).to_string()).collect();
    }
    let mut words = Vec::new();
    push_under_million(n as u32, &mut words);
    words
}

fn push_under_million(n: u32, out: &mut Vec<String>) {
    const ONES: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    if n < 20 {
        out.push(ONES[n as usize].to_string());
    } else if n < 100 {
        out.push(TENS[(n / 10) as usize].to_string());
        if !n.is_multiple_of(10) {
            out.push(ONES[(n % 10) as usize].to_string());
        }
    } else if n < 1000 {
        out.push(ONES[(n / 100) as usize].to_string());
        out.push("hundred".to_string());
        if !n.is_multiple_of(100) {
            push_under_million(n % 100, out);
        }
    } else {
        push_under_million(n / 1000, out);
        out.push("thousand".to_string());
        if !n.is_multiple_of(1000) {
            push_under_million(n % 1000, out);
        }
    }
}

#[cfg(test)]
pub fn kokoro_ids_from_phonemes(ipa: &str) -> Vec<i64> {
    let mut ids = Vec::with_capacity(ipa.len() + 2);
    ids.push(0); // Kokoro BOS '$'
    for ch in ipa.chars() {
        if let Some(id) = kokoro_char_id(ch) {
            if ids.len() >= KOKORO_MAX_TOKENS {
                break;
            }
            ids.push(id);
        }
    }
    ids.push(0); // Kokoro EOS '$'
    ids
}

/// Maximum token count Kokoro-82M can synthesize in one pass (including BOS/EOS).
pub const KOKORO_MAX_TOKENS: usize = 510;

/// Split IPA into word-aligned Kokoro token batches, so long text is synthesized in
/// several passes instead of being silently truncated at the model's 510-token window.
/// A single word longer than the window is split internally rather than overflowing it.
pub fn kokoro_id_batches(ipa: &str, max_tokens: usize) -> Vec<Vec<i64>> {
    let budget = max_tokens.saturating_sub(2).max(1);
    let separator = kokoro_char_id(' ').unwrap_or(16);
    // (starts a new word, token ids): oversized words contribute several continuation
    // segments so every batch stays inside the model window.
    let mut segments: Vec<(bool, Vec<i64>)> = Vec::new();
    for word in ipa.split_whitespace() {
        let ids: Vec<i64> = word.chars().filter_map(kokoro_char_id).collect();
        for (index, piece) in ids.chunks(budget).enumerate() {
            segments.push((index == 0, piece.to_vec()));
        }
    }

    let mut batches: Vec<Vec<i64>> = Vec::new();
    let mut current: Vec<i64> = Vec::new();
    for (starts_word, ids) in segments {
        let lead = usize::from(starts_word && !current.is_empty());
        if !current.is_empty() && current.len() + lead + ids.len() > budget {
            batches.push(std::mem::take(&mut current));
        }
        if starts_word && !current.is_empty() {
            current.push(separator);
        }
        current.extend(ids);
    }
    if !current.is_empty() {
        batches.push(current);
    }
    for batch in &mut batches {
        batch.insert(0, 0); // Kokoro BOS '$'
        batch.push(0); // Kokoro EOS '$'
    }
    batches
}

#[cfg(test)]
pub fn kokoro_ids(text: &str) -> Vec<i64> {
    let ipa = phonemize_english_ipa(text, true);
    kokoro_ids_from_phonemes(&ipa)
}

#[cfg(test)]
pub fn piper_ids_from_phonemes(ipa: &str, config: Option<&Value>) -> Vec<i64> {
    let Some(map) = config.and_then(|value| value.pointer("/phoneme_id_map")) else {
        return Vec::new();
    };
    let mut output = Vec::with_capacity(ipa.len() * 2 + 4);
    let pad = map
        .get("_")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_i64)
        .unwrap_or(0);
    if let Some(bos) = map.get("^").and_then(Value::as_array) {
        output.extend(bos.iter().filter_map(Value::as_i64));
        output.push(pad);
    }
    let mut key = [0u8; 4];
    for ch in ipa.chars() {
        let s = ch.encode_utf8(&mut key);
        if let Some(ids) = map.get(&*s).and_then(Value::as_array) {
            for id in ids.iter().filter_map(Value::as_i64) {
                output.push(id);
                output.push(pad);
            }
        }
    }
    if let Some(eos) = map.get("$").and_then(Value::as_array) {
        output.extend(eos.iter().filter_map(Value::as_i64));
    }
    output
}

/// Maximum phoneme-id count (including BOS/EOS wrap and the pad token
/// interleaved after every id) sent to Piper in one inference pass.
pub const PIPER_MAX_IDS: usize = 600;

/// Split IPA into word-aligned Piper token batches of at most `max_ids`
/// ids (including padding), mirroring [`kokoro_id_batches`]: each batch is
/// its own VITS utterance wrapped in the config's BOS/EOS sequences, so
/// long text is synthesized in several bounded passes instead of one
/// unbounded inference. A single word longer than the budget is split
/// internally rather than overflowing it.
pub fn piper_id_batches(ipa: &str, config: Option<&Value>, max_ids: usize) -> Vec<Vec<i64>> {
    let Some(map) = config.and_then(|value| value.pointer("/phoneme_id_map")) else {
        return Vec::new();
    };
    let pad = map
        .get("_")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let mut bos: Vec<i64> = map
        .get("^")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default();
    if !bos.is_empty() {
        bos.push(pad);
    }
    let eos: Vec<i64> = map
        .get("$")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default();
    let expand = |text: &str| -> Vec<i64> {
        let mut ids = Vec::new();
        let mut key = [0u8; 4];
        for ch in text.chars() {
            let s = ch.encode_utf8(&mut key);
            if let Some(mapped) = map.get(&*s).and_then(Value::as_array) {
                for id in mapped.iter().filter_map(Value::as_i64) {
                    ids.push(id);
                    ids.push(pad);
                }
            }
        }
        ids
    };
    let budget = max_ids.saturating_sub(bos.len() + eos.len()).max(1);
    let space_ids = expand(" ");
    // A separator wider than the whole budget cannot be honoured; drop it
    // rather than overflowing every batch.
    let separator = if space_ids.len() <= budget {
        space_ids
    } else {
        Vec::new()
    };
    // (starts a new word, token ids)
    let mut segments: Vec<(bool, Vec<i64>)> = Vec::new();
    for word in ipa.split_whitespace() {
        let ids = expand(word);
        for (index, piece) in ids.chunks(budget).enumerate() {
            segments.push((index == 0, piece.to_vec()));
        }
    }
    let mut batches: Vec<Vec<i64>> = Vec::new();
    let mut current: Vec<i64> = Vec::new();
    for (starts_word, ids) in segments {
        let lead = if starts_word && !current.is_empty() {
            separator.len()
        } else {
            0
        };
        if !current.is_empty() && current.len() + lead + ids.len() > budget {
            batches.push(std::mem::take(&mut current));
        }
        if starts_word && !current.is_empty() {
            current.extend_from_slice(&separator);
        }
        current.extend(ids);
    }
    if !current.is_empty() {
        batches.push(current);
    }
    for batch in &mut batches {
        let mut wrapped = bos.clone();
        wrapped.append(batch);
        wrapped.extend_from_slice(&eos);
        *batch = wrapped;
    }
    batches
}

#[cfg(test)]
pub fn piper_ids(text: &str, config: Option<&Value>) -> Vec<i64> {
    let ipa = phonemize_english_ipa(text, false);
    piper_ids_from_phonemes(&ipa, config)
}

fn digit_word(ch: char) -> &'static str {
    match ch {
        '0' => "zero",
        '1' => "one",
        '2' => "two",
        '3' => "three",
        '4' => "four",
        '5' => "five",
        '6' => "six",
        '7' => "seven",
        '8' => "eight",
        '9' => "nine",
        _ => "",
    }
}

fn g2p_word(word: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    let len = chars.len();
    let silent_e = len >= 3 && chars[len - 1] == 'e' && !is_vowel(chars[len - 2]);
    let mut out = String::with_capacity(len * 2);
    let mut i = 0;

    while i < len {
        // Common suffixes (index by chars so non-ASCII input can never panic).
        if i + 4 == len && chars[i..] == ['t', 'i', 'o', 'n'] {
            out.push_str("ʃən");
            break;
        }
        if i + 4 == len && chars[i..] == ['s', 'i', 'o', 'n'] {
            out.push_str("ʒən");
            break;
        }
        if i + 3 == len && chars[i..] == ['i', 'n', 'g'] {
            out.push_str("ɪŋ");
            break;
        }
        if i == 0 && len >= 3 && matches!((chars[0], chars[1]), ('k', 'n') | ('g', 'n')) {
            out.push('n');
            i += 2;
            continue;
        }
        if i == 0 && len >= 3 && chars[0] == 'w' && chars[1] == 'r' {
            out.push('ɹ');
            i += 2;
            continue;
        }
        if silent_e && i + 1 == len {
            break;
        }

        let c = chars[i];
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();

        if let Some((sym, advance)) = match (c, next) {
            ('t', Some('h')) => Some((if i == 0 && len <= 4 { "ð" } else { "θ" }, 2)),
            ('s', Some('h')) => Some(("ʃ", 2)),
            ('c', Some('h')) => Some(("ʧ", 2)),
            ('p', Some('h')) => Some(("f", 2)),
            ('w', Some('h')) => Some(("w", 2)),
            ('n', Some('g')) => Some(("ŋ", 2)),
            ('c', Some('k')) => Some(("k", 2)),
            ('q', Some('u')) => Some(("kw", 2)),
            ('e', Some('e')) | ('e', Some('a')) => Some(("iː", 2)),
            ('o', Some('o')) => Some(("uː", 2)),
            ('a', Some('i')) | ('a', Some('y')) => Some(("A", 2)),
            ('o', Some('w')) | ('o', Some('u')) => Some(("W", 2)),
            ('o', Some('i')) | ('o', Some('y')) => Some(("Y", 2)),
            ('o', Some('a')) => Some(("O", 2)),
            ('e', Some('r')) if i + 2 == len => Some(("ɚ", 2)),
            ('a', Some('r')) => Some(("ɑɹ", 2)),
            ('o', Some('r')) => Some(("ɔɹ", 2)),
            _ => None,
        } {
            out.push_str(sym);
            i += advance;
            continue;
        }

        // Skip doubled consonant
        if next == Some(c) && !is_vowel(c) {
            i += 1;
            continue;
        }

        let long_vowel = silent_e && i + 2 == len - 1 && is_vowel(c);
        let sym = match c {
            'a' => {
                if long_vowel {
                    "A"
                } else {
                    "æ"
                }
            }
            'e' => {
                if long_vowel {
                    "iː"
                } else {
                    "ɛ"
                }
            }
            'i' => {
                if long_vowel {
                    "I"
                } else {
                    "ɪ"
                }
            }
            'o' => {
                if long_vowel {
                    "O"
                } else if next == Some('l') {
                    "ɔ"
                } else {
                    "ɑ"
                }
            }
            'u' => {
                if long_vowel {
                    "juː"
                } else {
                    "ʌ"
                }
            }
            'b' => "b",
            'c' => {
                if matches!(next, Some('e' | 'i' | 'y')) {
                    "s"
                } else {
                    "k"
                }
            }
            'd' => "d",
            'f' => "f",
            'g' => {
                if matches!(next, Some('e' | 'i' | 'y')) && next2.is_some() {
                    "ʤ"
                } else {
                    "ɡ"
                }
            }
            'h' => "h",
            'j' => "ʤ",
            'k' => "k",
            'l' => "l",
            'm' => "m",
            'n' => "n",
            'p' => "p",
            'q' => "k",
            'r' => "ɹ",
            's' => {
                if i + 1 == len && i > 0 && is_vowel(chars[i - 1]) {
                    "z"
                } else {
                    "s"
                }
            }
            't' => "t",
            'v' => "v",
            'w' => "w",
            'x' => "ks",
            'y' => {
                if i == 0 {
                    "j"
                } else {
                    "i"
                }
            }
            'z' => "z",
            '\'' => "",
            _ => "",
        };
        out.push_str(sym);
        i += 1;
    }
    out
}

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

fn common_english_lexicon() -> &'static HashMap<&'static str, &'static str> {
    static LEXICON: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
        HashMap::from([
            ("a", "ə"),
            ("an", "æn"),
            ("the", "ðə"),
            ("and", "ænd"),
            ("or", "ɔɹ"),
            ("but", "bʌt"),
            ("if", "ɪf"),
            ("in", "ɪn"),
            ("on", "ɑn"),
            ("at", "æt"),
            ("to", "tuː"),
            ("for", "fɔɹ"),
            ("of", "ʌv"),
            ("from", "fɹʌm"),
            ("with", "wɪð"),
            ("by", "bI"),
            ("as", "æz"),
            ("is", "ɪz"),
            ("are", "ɑɹ"),
            ("was", "wʌz"),
            ("were", "wɜːɹ"),
            ("be", "biː"),
            ("been", "bɪn"),
            ("being", "ˈbiːɪŋ"),
            ("have", "hæv"),
            ("has", "hæz"),
            ("had", "hæd"),
            ("do", "duː"),
            ("does", "dʌz"),
            ("did", "dɪd"),
            ("will", "wɪl"),
            ("would", "wʊd"),
            ("can", "kæn"),
            ("could", "kʊd"),
            ("should", "ʃʊd"),
            ("may", "mA"),
            ("might", "mIt"),
            ("must", "mʌst"),
            ("this", "ðɪs"),
            ("that", "ðæt"),
            ("these", "ðiːz"),
            ("those", "ðOz"),
            ("it", "ɪt"),
            ("its", "ɪts"),
            ("he", "hiː"),
            ("she", "ʃiː"),
            ("we", "wiː"),
            ("they", "ðA"),
            ("you", "juː"),
            ("your", "jɔɹ"),
            ("my", "mI"),
            ("our", "Wɚ"),
            ("i", "I"),
            ("hello", "həˈlO"),
            ("hi", "hI"),
            ("welcome", "ˈwɛlkəm"),
            ("pex", "ˈpɛks"),
            ("hex", "ˈhɛks"),
            ("rune", "ˈɹuːn"),
            ("linux", "ˈlɪnəks"),
            ("hyprland", "ˈhIpɚlænd"),
            ("wayland", "ˈwAlənd"),
            ("local", "ˈlOkəl"),
            ("speech", "ˈspiːʧ"),
            ("text", "ˈtɛkst"),
            ("voice", "ˈvYs"),
            ("voices", "ˈvYsɪz"),
            ("audio", "ˈɔdiO"),
            ("model", "ˈmɑdəl"),
            ("models", "ˈmɑdəlz"),
            ("kokoro", "kOˈkOɹO"),
            ("piper", "ˈpIpɚ"),
            ("onnx", "ˈɑnɪks"),
            ("running", "ˈɹʌnɪŋ"),
            ("live", "ˈlIv"),
            ("ready", "ˈɹɛdi"),
            ("idle", "ˈIdəl"),
            ("offload", "ˈɔflOd"),
            ("unload", "ʌnˈlOd"),
            ("automatically", "ˌɔtəˈmætɪkli"),
            ("when", "wɛn"),
            ("what", "wʌt"),
            ("where", "wɛɹ"),
            ("which", "wɪʧ"),
            ("who", "huː"),
            ("how", "hW"),
            ("now", "nW"),
            ("not", "nɑt"),
            ("no", "nO"),
            ("yes", "jɛs"),
            ("all", "ɔl"),
            ("one", "wʌn"),
            ("two", "tuː"),
            ("three", "θɹiː"),
            ("four", "fɔɹ"),
            ("five", "fIv"),
            ("six", "sɪks"),
            ("seven", "ˈsɛvən"),
            ("eight", "At"),
            ("nine", "nIn"),
            ("zero", "ˈzɪɹO"),
            ("real", "ˈɹiːəl"),
            ("desktop", "ˈdɛsktɑp"),
            ("preview", "ˈpɹiːvjuː"),
            ("selected", "səˈlɛktɪd"),
            ("chapter", "ˈʧæptɚ"),
            ("sentence", "ˈsɛntəns"),
            ("reading", "ˈɹiːdɪŋ"),
            ("system", "ˈsɪstəm"),
            ("fast", "fæst"),
            ("speed", "spiːd"),
            ("studio", "ˈstuːdiO"),
            ("complete", "kəmˈpliːt"),
            ("working", "ˈwɜːɹkɪŋ"),
            ("memory", "ˈmɛmɚi"),
        ])
    });
    &LEXICON
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kokoro_ids_use_exact_tokenizer_json_mapping_and_eos_bos() {
        let ids = kokoro_ids("Hello Pex!");
        assert_eq!(ids.first().copied(), Some(0));
        assert_eq!(ids.last().copied(), Some(0));
        // Must contain real Kokoro space ID (16) and exclamation (5), not old guessed IDs.
        assert!(ids.contains(&16));
        assert!(ids.contains(&5));
        assert!(ids.len() > 4);
    }

    #[test]
    fn piper_ids_wrap_bos_eos_and_interleave_pad() {
        let cfg: Value = serde_json::from_str(
            r#"{"phoneme_id_map":{"_":[0],"^":[1],"$":[2],"h":[20],"a":[21],"ɪ":[22]}}"#,
        )
        .unwrap();
        let ids = piper_ids("hi", Some(&cfg));
        assert_eq!(ids, [1, 0, 20, 0, 21, 0, 22, 0, 2]);
    }

    #[test]
    fn piper_batches_are_bounded_and_wrap_each_batch() {
        let cfg: Value = serde_json::from_str(
            r#"{"phoneme_id_map":{"_":[0],"^" :[1],"$":[2]," ":[9],"h":[20],"a":[21],"ɪ":[22]}}"#,
        )
        .unwrap();
        let ipa = "h a ɪ h a ɪ h a ɪ";
        let single = piper_id_batches(ipa, Some(&cfg), PIPER_MAX_IDS);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0], piper_ids_from_phonemes(ipa, Some(&cfg)));

        // Small budget (BOS+pad+eos = 3 ids of overhead): every batch must
        // stay within it and carry its own BOS/EOS wrap.
        let batches = piper_id_batches(ipa, Some(&cfg), 9);
        assert!(batches.len() > 1);
        for batch in &batches {
            assert!(batch.len() <= 9, "batch exceeds budget: {batch:?}");
            assert_eq!(batch.first().copied(), Some(1));
            assert_eq!(batch.last().copied(), Some(2));
        }
        // Content (dropping BOS/EOS wrap, space separators, and pads) is preserved.
        let content = |ids: &[i64]| -> Vec<i64> {
            ids.iter()
                .copied()
                .filter(|id| *id != 9 && *id != 0)
                .collect()
        };
        let joined: Vec<i64> = batches
            .iter()
            .flat_map(|b| content(&b[2..b.len() - 1]))
            .collect();
        assert_eq!(joined, content(&single[0][2..single[0].len() - 1]));
    }

    #[test]
    fn misaki_phonemes_and_multidigit_numbers_map_cleanly() {
        let misaki_ids = kokoro_ids_from_phonemes("fˈɔɹTi");
        assert!(misaki_ids.contains(&36)); // 'T' alveolar tap
        assert_eq!(
            phonemize_english_ipa("42", true),
            phonemize_english_ipa("forty two", true)
        );
    }

    #[test]
    fn kokoro_batches_split_long_text_without_dropping_words() {
        let ipa = "wˈʌn tˈu θɹˈi fˈɔɹ fˈaɪv sˈɪks";
        let single = kokoro_id_batches(ipa, KOKORO_MAX_TOKENS);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0], kokoro_ids_from_phonemes(ipa));

        let batches = kokoro_id_batches(ipa, 8);
        assert!(batches.len() > 1);
        for batch in &batches {
            assert!(
                batch.len() <= 8,
                "batch exceeds the model window: {batch:?}"
            );
            assert_eq!(batch.first().copied(), Some(0));
            assert_eq!(batch.last().copied(), Some(0));
        }
        // Word separators are model padding, so compare content with them collapsed.
        let content =
            |ids: &[i64]| -> Vec<i64> { ids.iter().copied().filter(|id| *id != 16).collect() };
        let joined: Vec<i64> = batches
            .iter()
            .flat_map(|b| b[1..b.len() - 1].to_vec())
            .collect();
        assert_eq!(
            content(&joined),
            content(&single[0][1..single[0].len() - 1])
        );
    }

    #[test]
    fn kokoro_batches_bound_words_longer_than_the_window() {
        // No spaces: one very long "word" that alone exceeds the batch budget.
        let ipa = format!("wˈʌn{}", "ˈæ".repeat(40));
        let batches = kokoro_id_batches(&ipa, 12);
        assert!(batches.len() > 1);
        for batch in &batches {
            assert!(
                batch.len() <= 12,
                "batch overflows the model window: {}",
                batch.len()
            );
            assert_eq!(batch.first().copied(), Some(0));
            assert_eq!(batch.last().copied(), Some(0));
        }
        let joined: Vec<i64> = batches
            .iter()
            .flat_map(|b| b[1..b.len() - 1].to_vec())
            .collect();
        let expected = kokoro_ids_from_phonemes(&ipa);
        assert_eq!(joined, expected[1..expected.len() - 1]);
    }
}
