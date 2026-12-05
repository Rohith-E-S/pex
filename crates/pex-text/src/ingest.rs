use pex_core::{PexError, Result};
use regex::Regex;
use std::{io::Read, path::Path, sync::OnceLock, time::Duration};

/// Hard cap for a fetched HTTP body; larger responses are rejected, not read whole.
pub const MAX_HTTP_BYTES: usize = 20 * 1024 * 1024;
/// Hard cap for local text/HTML files read by ingest (EPUB/PDF go through their libraries unchanged).
pub const MAX_LOCAL_BYTES: usize = 100 * 1024 * 1024;
const HTTP_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chapter {
    pub title: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Document {
    pub title: String,
    pub source: String,
    pub chapters: Vec<Chapter>,
}

fn regex(pattern: &'static str) -> &'static Regex {
    static CACHE: OnceLock<std::collections::HashMap<&'static str, Regex>> = OnceLock::new();
    CACHE.get_or_init(|| {
        [r"(?is)<(?:script|style|nav|footer|noscript|title)\b[^>]*>.*?</(?:script|style|nav|footer|noscript|title)\s*>", r"(?is)<title\b[^>]*>(.*?)</title\s*>", r"(?i)<br\s*/?>|</?(?:h[1-6]|p|li|div|section|article|tr|blockquote)\b[^>]*>", r"(?s)<[^>]+>"]
            .into_iter().map(|p| (p, Regex::new(p).expect("static regex is valid"))).collect()
    }).get(pattern).expect("known regex")
}

/// Extracts a readable title and text from a modest HTML document.
pub fn extract_html_text(html: &str) -> (Option<String>, String) {
    let title = regex(r"(?is)<title\b[^>]*>(.*?)</title\s*>")
        .captures(html)
        .map(|c| decode_entities(&regex(r"(?s)<[^>]+>").replace_all(&c[1], " ")))
        .map(|s| collapse_whitespace(&s))
        .filter(|s| !s.is_empty());
    let without_noise = regex(r"(?is)<(?:script|style|nav|footer|noscript|title)\b[^>]*>.*?</(?:script|style|nav|footer|noscript|title)\s*>").replace_all(html, " ");
    let blocks =
        regex(r"(?i)<br\s*/?>|</?(?:h[1-6]|p|li|div|section|article|tr|blockquote)\b[^>]*>")
            .replace_all(&without_noise, "\n");
    let no_tags = regex(r"(?s)<[^>]+>").replace_all(&blocks, " ");
    let decoded = decode_entities(&no_tags);
    let text = decoded
        .lines()
        .map(collapse_whitespace)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    (title, text)
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_entities(input: &str) -> String {
    let mut result = String::with_capacity(input.len());
    let mut tail = input;
    while let Some(start) = tail.find('&') {
        result.push_str(&tail[..start]);
        let after = &tail[start + 1..];
        if let Some(end) = after.find(';') {
            let entity = &after[..end];
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" | "#39" => Some('\''),
                "nbsp" => Some(' '),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => {
                    entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                }
                _ => None,
            };
            if let Some(ch) = decoded {
                result.push(ch);
                tail = &after[end + 1..];
            } else {
                result.push('&');
                tail = after;
            }
        } else {
            result.push('&');
            tail = after;
        }
    }
    result.push_str(tail);
    result
}

pub fn ingest_markdown(title: &str, source: &str, markdown: &str) -> Document {
    let mut chapters = Vec::new();
    let mut current_title = String::new();
    let mut current: Vec<String> = Vec::new();
    let mut has_heading = false;
    let flush = |title: &mut String, lines: &mut Vec<String>, chapters: &mut Vec<Chapter>| {
        let text = lines.join("\n").trim().to_string();
        if !text.is_empty() {
            let chapter_title = if title.trim().is_empty() {
                "Introduction".to_string()
            } else {
                title.trim().to_string()
            };
            chapters.push(Chapter {
                title: chapter_title,
                text,
            });
        }
        title.clear();
        lines.clear();
    };
    for line in markdown.lines() {
        if let Some(heading) = line.strip_prefix("# ").or_else(|| line.strip_prefix("## ")) {
            if has_heading || current.iter().any(|line| !line.trim().is_empty()) {
                flush(&mut current_title, &mut current, &mut chapters);
            }
            current_title = heading.trim().to_string();
            has_heading = true;
        } else {
            current.push(line.to_string());
        }
    }
    if has_heading || current.iter().any(|line| !line.trim().is_empty()) {
        flush(&mut current_title, &mut current, &mut chapters);
    }
    if chapters.is_empty() && !markdown.trim().is_empty() {
        chapters.push(Chapter {
            title: title.to_string(),
            text: markdown.trim().to_string(),
        });
    }
    Document {
        title: title.to_string(),
        source: source.to_string(),
        chapters,
    }
}

fn read_capped<R: Read>(mut reader: R, cap: usize, label: &str) -> Result<String> {
    let mut bytes = Vec::new();
    // Read one byte past the cap so an oversized input is detected, not truncated silently.
    reader
        .by_ref()
        .take(cap as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| PexError::Config(format!("reading {label} failed: {e}")))?;
    if bytes.len() > cap {
        return Err(PexError::Config(format!(
            "file too large: {label} exceeds the {cap} byte limit"
        )));
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn read_capped_text(path: &Path) -> Result<String> {
    // Reject oversized files from metadata alone when possible; the capped
    // reader still guards against a file growing after this check.
    if std::fs::metadata(path)?.len() > MAX_LOCAL_BYTES as u64 {
        return Err(PexError::Config(format!(
            "file too large: {} exceeds the {MAX_LOCAL_BYTES} byte limit",
            path.display()
        )));
    }
    let file = std::fs::File::open(path)?;
    read_capped(file, MAX_LOCAL_BYTES, &path.display().to_string())
}

async fn fetch_http_text(target: &str) -> Result<String> {
    let client = reqwest::Client::builder()
        .timeout(HTTP_TIMEOUT)
        .connect_timeout(Duration::from_secs(10))
        .build()
        .map_err(|e| PexError::Config(format!("building HTTP client failed: {e}")))?;
    let mut response = client
        .get(target)
        .send()
        .await
        .map_err(|e| PexError::Config(format!("fetch failed: {e}")))?;
    let status = response.status();
    if !status.is_success() {
        return Err(PexError::Config(format!("fetch failed with HTTP {status}")));
    }
    if let Some(len) = response.content_length() {
        if len > MAX_HTTP_BYTES as u64 {
            return Err(PexError::Config(format!(
                "response too large: {len} bytes exceeds the {MAX_HTTP_BYTES} byte limit"
            )));
        }
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| PexError::Config(format!("reading response failed: {e}")))?
    {
        if bytes.len() + chunk.len() > MAX_HTTP_BYTES {
            return Err(PexError::Config(format!(
                "response too large: exceeds the {MAX_HTTP_BYTES} byte limit"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

pub async fn ingest_target(target: &str) -> Result<Document> {
    if target.starts_with("http://") || target.starts_with("https://") {
        let html = fetch_http_text(target).await?;
        let (found_title, text) = extract_html_text(&html);
        let title = found_title.unwrap_or_else(|| target.to_string());
        return Ok(Document {
            title: title.clone(),
            source: target.to_string(),
            chapters: if text.is_empty() {
                vec![]
            } else {
                vec![Chapter { title, text }]
            },
        });
    }
    let path = Path::new(target);
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match extension.as_str() {
        "epub" => ingest_epub(path, target),
        "pdf" => ingest_pdf(path, target),
        "html" | "htm" => {
            let html = read_capped_text(path)?;
            let (found_title, text) = extract_html_text(&html);
            let title = found_title.unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(target)
                    .to_string()
            });
            Ok(Document {
                title: title.clone(),
                source: target.to_string(),
                chapters: if text.is_empty() {
                    vec![]
                } else {
                    vec![Chapter { title, text }]
                },
            })
        }
        "md" | "txt" | _ => {
            let text = read_capped_text(path)?;
            let title = path.file_stem().and_then(|s| s.to_str()).unwrap_or(target);
            Ok(ingest_markdown(title, target, &text))
        }
    }
}

fn ingest_pdf(path: &Path, source: &str) -> Result<Document> {
    let text = pdf_extract::extract_text(path)
        .map_err(|e| PexError::Config(format!("PDF extraction failed: {e}")))?;
    let title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(source)
        .to_string();
    let chapters = split_paragraphs(&text, 6000)
        .into_iter()
        .enumerate()
        .map(|(i, text)| Chapter {
            title: format!(
                "{}{}",
                title,
                if i == 0 {
                    String::new()
                } else {
                    format!(" ({})", i + 1)
                }
            ),
            text,
        })
        .collect();
    Ok(Document {
        title,
        source: source.to_string(),
        chapters,
    })
}

fn split_paragraphs(text: &str, limit: usize) -> Vec<String> {
    let mut result = Vec::new();
    let mut current = String::new();
    for paragraph in text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
        if !current.is_empty() && current.len() + paragraph.len() + 2 > limit {
            result.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push_str("\n\n");
        }
        current.push_str(paragraph);
        if current.len() >= limit {
            result.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        result.push(current);
    }
    result
}

fn ingest_epub(path: &Path, source: &str) -> Result<Document> {
    let mut book = epub::doc::EpubDoc::new(path)
        .map_err(|e| PexError::Config(format!("EPUB open failed: {e}")))?;
    let title = book
        .mdata("title")
        .map(|m| m.value.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(source)
                .to_string()
        });
    let mut chapters = Vec::new();
    // The spine is ordered by reading sequence; each resource is XHTML and is passed through HTML cleanup.
    let spine_ids = book
        .spine
        .iter()
        .map(|item| item.idref.clone())
        .collect::<Vec<_>>();
    for (idx, idref) in spine_ids.iter().enumerate() {
        if let Some((content, _mime)) = book.get_resource_str(&idref) {
            let (chapter_title, text) = extract_html_text(&content);
            if !text.is_empty() {
                chapters.push(Chapter {
                    title: chapter_title.unwrap_or_else(|| format!("Chapter {}", idx + 1)),
                    text,
                });
            }
        }
    }
    Ok(Document {
        title,
        source: source.to_string(),
        chapters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_chapters_keep_intro_and_heading_titles() {
        let doc = ingest_markdown("book", "x.md", "Intro.\n\n# One\nFirst.\n## Two\nSecond.");
        assert_eq!(doc.chapters.len(), 3);
        assert_eq!(doc.chapters[0].title, "Introduction");
        assert_eq!(doc.chapters[1].title, "One");
        assert_eq!(doc.chapters[2].title, "Two");
    }

    #[test]
    fn capped_reader_rejects_oversized_input() {
        use std::io::Cursor;
        assert_eq!(read_capped(Cursor::new(b"abc"), 3, "test").unwrap(), "abc");
        let err = read_capped(Cursor::new(b"abcd"), 3, "test").unwrap_err();
        assert!(err.to_string().contains("too large"), "{err}");
    }

    #[test]
    fn html_removes_scripts_and_decodes_entities() {
        let (title, text) = extract_html_text(
            "<html><title>A &amp; B</title><nav>Menu</nav><p>Hello &lt;world&gt; &amp; friends.</p><script>bad()</script></html>",
        );
        assert_eq!(title.as_deref(), Some("A & B"));
        assert_eq!(text, "Hello <world> & friends.");
        assert!(!text.contains("bad"));
    }
}
