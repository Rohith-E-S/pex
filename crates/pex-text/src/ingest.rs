use pex_core::{PexError, Result};
use regex::Regex;
use std::{io::Read, path::Path, sync::OnceLock, time::Duration};

/// Hard cap for a fetched HTTP body; larger responses are rejected, not read whole.
pub const MAX_HTTP_BYTES: usize = 20 * 1024 * 1024;
/// Hard cap for local text/HTML files read by ingest.
pub const MAX_LOCAL_BYTES: usize = 100 * 1024 * 1024;
/// Cumulative cap on text extracted from an EPUB or PDF archive. The
/// compressed file can be far smaller than its decompression (zip/PDF
/// bombs), so the extracted total is capped separately from file size.
pub const MAX_EXTRACTED_BYTES: usize = 100 * 1024 * 1024;
/// Cap on chapters produced from a single EPUB/PDF.
pub const MAX_CHAPTERS: usize = 10_000;
const HTTP_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chapter {
    pub title: String,
    pub text: String,
    /// Whitespace-separated word count, computed once at construction so
    /// readers never recount the whole document on every frame.
    pub word_count: usize,
}

impl Chapter {
    pub fn new(title: String, text: String) -> Self {
        let word_count = text.split_whitespace().count();
        Self {
            title,
            text,
            word_count,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Document {
    pub title: String,
    pub source: String,
    pub chapters: Vec<Chapter>,
}

fn comment_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<!--.*?-->").expect("static comment regex is valid"))
}

fn title_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)<title\b[^>]*>(.*?)</title\s*>").expect("static title regex is valid")
    })
}

fn block_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)<br\s*/?>|</?(?:h[1-6]|p|li|div|section|article|tr|blockquote)\b[^>]*>")
            .expect("static block regex is valid")
    })
}

fn any_tag_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<[^>]+>").expect("static tag regex is valid"))
}

fn noise_open_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)<(script|style|nav|footer|noscript|iframe|svg|form|title)\b[^>]*>")
            .expect("static noise-open regex is valid")
    })
}

/// Extracts a readable title and text from a modest HTML document.
pub fn extract_html_text(html: &str) -> (Option<String>, String) {
    let title = title_regex()
        .captures(html)
        .map(|c| decode_entities(&any_tag_regex().replace_all(&c[1], " ")))
        .map(|s| collapse_whitespace(&s))
        .filter(|s| !s.is_empty());
    let without_comments = comment_regex().replace_all(html, " ");
    let without_noise = strip_noise_elements(&without_comments);
    let blocks = block_regex().replace_all(&without_noise, "\n");
    let no_tags = any_tag_regex().replace_all(&blocks, " ");
    let decoded = decode_entities(&no_tags);
    let text = decoded
        .lines()
        .map(collapse_whitespace)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    (title, text)
}

/// Remove noise elements (`<script>`, `<style>`, `<nav>`, `<footer>`,
/// `<noscript>`, `<iframe>`, `<svg>`, `<form>`, `<title>`) by matching each
/// opening tag to its own closing tag name, skipping self-closing `<tag .../>`,
/// and truncating at any unclosed non-self-closing noise tag.
fn strip_noise_elements(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::with_capacity(html.len());
    let mut pos = 0usize;

    while let Some(caps) = noise_open_regex().captures(&html[pos..]) {
        let m = caps.get(0).expect("full match");
        let open_start = pos + m.start();
        let open_end = pos + m.end();
        out.push_str(&html[pos..open_start]);

        // Self-closing XHTML/SVG tags (`<svg .../>`, `<script .../>`) have no
        // closing tag and must not consume subsequent content.
        if m.as_str()
            .strip_suffix('>')
            .is_some_and(|s| s.trim_end().ends_with('/'))
        {
            out.push(' ');
            pos = open_end;
            continue;
        }

        let tag = caps[1].to_ascii_lowercase();
        let close_prefix = format!("</{tag}");
        let mut search = open_end;
        let mut closed_end = None;
        while let Some(rel) = lower[search..].find(&close_prefix) {
            let after_name = search + rel + close_prefix.len();
            let rest = &lower[after_name..];
            if let Some(gt_rel) = rest.find('>') {
                let between = &rest[..gt_rel];
                if between.chars().all(char::is_whitespace) {
                    closed_end = Some(after_name + gt_rel + 1);
                    break;
                }
            }
            search = after_name;
        }
        match closed_end {
            Some(end) => {
                out.push(' ');
                pos = end;
            }
            None => {
                // Unclosed noise element: everything after it belongs inside it.
                return out;
            }
        }
    }
    out.push_str(&html[pos..]);
    out
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Numeric character references to C0 controls (e.g. `&#0;`) would inject
/// unpronounceable bytes into speech; speak them as a space instead.
fn speakable_char(c: char) -> char {
    if c.is_control() { ' ' } else { c }
}

fn decode_entities(input: &str) -> String {
    let mut result = String::with_capacity(input.len());
    let mut tail = input;
    while let Some(start) = tail.find('&') {
        result.push_str(&tail[..start]);
        let after = &tail[start + 1..];
        // Only look for `;` within a bounded window: the longest legitimate
        // entity is a few dozen bytes, and scanning to a distant `;` for
        // every `&` makes adversarial input quadratic.
        let semi = after
            .char_indices()
            .take(33)
            .find_map(|(i, c)| (c == ';').then_some(i));
        if let Some(end) = semi {
            let entity = &after[..end];
            let decoded = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" | "#39" => Some('\''),
                "nbsp" => Some(' '),
                "mdash" => Some('\u{2014}'),
                "ndash" => Some('\u{2013}'),
                "hellip" => Some('\u{2026}'),
                "copy" => Some('\u{00A9}'),
                "reg" => Some('\u{00AE}'),
                "trade" => Some('\u{2122}'),
                "deg" => Some('\u{00B0}'),
                "middot" => Some('\u{00B7}'),
                "bull" => Some('\u{2022}'),
                "laquo" => Some('\u{00AB}'),
                "raquo" => Some('\u{00BB}'),
                "lsaquo" => Some('\u{2039}'),
                "rsaquo" => Some('\u{203A}'),
                "ldquo" => Some('\u{201C}'),
                "rdquo" => Some('\u{201D}'),
                "lsquo" => Some('\u{2018}'),
                "rsquo" => Some('\u{2019}'),
                "euro" => Some('\u{20AC}'),
                "pound" => Some('\u{00A3}'),
                "yen" => Some('\u{00A5}'),
                "cent" => Some('\u{00A2}'),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                        .map(speakable_char)
                }
                _ if entity.starts_with('#') => entity[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32)
                    .map(speakable_char),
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
            chapters.push(Chapter::new(chapter_title, text));
        }
        title.clear();
        lines.clear();
    };
    let mut fence: Option<(char, usize)> = None;
    for line in markdown.lines() {
        let trimmed = line.trim_start();
        let parsed_fence = trimmed.chars().next().and_then(|marker| {
            if marker != '`' && marker != '~' {
                return None;
            }
            let len = trimmed.chars().take_while(|&c| c == marker).count();
            if len < 3 {
                return None;
            }
            let rest = &trimmed[len * marker.len_utf8()..];
            if marker == '`' && rest.contains('`') {
                return None;
            }
            Some((marker, len, rest))
        });
        if let Some((marker, len, rest)) = parsed_fence {
            // Fence lines are content; only a closing fence of the same
            // character and at least the opening length closes an open block.
            current.push(line.to_string());
            match fence {
                None => fence = Some((marker, len)),
                Some((open_char, open_len))
                    if marker == open_char && len >= open_len && rest.trim().is_empty() =>
                {
                    fence = None;
                }
                Some(_) => {}
            }
            continue;
        }
        let heading = if fence.is_none() {
            markdown_heading(line)
        } else {
            None
        };
        if let Some(heading) = heading {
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
        chapters.push(Chapter::new(title.to_string(), markdown.trim().to_string()));
    }
    Document {
        title: title.to_string(),
        source: source.to_string(),
        chapters,
    }
}

/// ATX heading text for `# Title` .. `###### Title` at column 0, else None.
fn markdown_heading(line: &str) -> Option<&str> {
    let hashes = line.bytes().take_while(|b| *b == b'#').count();
    if (1..=6).contains(&hashes) && line[hashes..].starts_with(char::is_whitespace) {
        Some(line[hashes..].trim())
    } else {
        None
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
    if bytes.contains(&0) {
        // Text formats never contain NUL; this stops binary files from
        // being lossy-decoded into garbage chapters via the text path.
        return Err(PexError::Config(format!(
            "{label} looks like binary data, not text"
        )));
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn check_local_size(path: &Path) -> Result<()> {
    // Reject oversized files from metadata alone when possible; capped
    // readers/extraction caps still guard against growth during reading.
    if std::fs::metadata(path)?.len() > MAX_LOCAL_BYTES as u64 {
        return Err(PexError::Config(format!(
            "file too large: {} exceeds the {MAX_LOCAL_BYTES} byte limit",
            path.display()
        )));
    }
    Ok(())
}

/// Cap for user config/hook files read whole (rules, bookmarks, hooks).
pub(crate) const MAX_CONFIG_BYTES: usize = 4 * 1024 * 1024;

/// Read a whole file with the same oversize/binary guards as text ingest.
pub(crate) fn read_capped_file(path: &Path, cap: usize) -> Result<String> {
    let file = std::fs::File::open(path)?;
    read_capped(file, cap, &path.display().to_string())
}

fn read_capped_text(path: &Path) -> Result<String> {
    check_local_size(path)?;
    read_capped_file(path, MAX_LOCAL_BYTES)
}

fn is_blocked_ipv4(v4: std::net::Ipv4Addr) -> bool {
    let octets = v4.octets();
    let is_cgnat = octets[0] == 100 && (64..=127).contains(&octets[1]);
    let is_this_net = octets[0] == 0;
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
        || is_cgnat
        || is_this_net
}

fn is_blocked_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => is_blocked_ipv4(v4),
        std::net::IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                is_blocked_ipv4(mapped)
            } else {
                v6.is_loopback()
                    || v6.is_unique_local()
                    || v6.is_unicast_link_local()
                    || v6.is_unspecified()
                    || v6.is_multicast()
            }
        }
    }
}

fn validate_resolved_addrs(url: &reqwest::Url, addrs: &[std::net::SocketAddr]) -> Result<()> {
    if addrs.is_empty() {
        return Err(PexError::Config(format!(
            "DNS resolution returned no addresses for {url}"
        )));
    }
    for addr in addrs {
        if is_blocked_ip(addr.ip()) {
            return Err(PexError::Config(format!(
                "refusing to fetch host resolving to local/private address ({}): {url}",
                addr.ip()
            )));
        }
    }
    Ok(())
}

/// Reject literal-IP targets in loopback/private/link-local/CGNAT/unspecified
/// ranges (including IPv4-mapped IPv6) and `localhost` hostnames (with or
/// without trailing dot). Covers the initial URL and every redirect.
fn validate_http_url(url: &reqwest::Url) -> Result<()> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(PexError::Config(format!(
            "refusing unsupported URL scheme: {url}"
        )));
    }
    let host = url.host_str().unwrap_or_default().trim_end_matches('.');
    if host.eq_ignore_ascii_case("localhost") || host.to_ascii_lowercase().ends_with(".localhost") {
        return Err(PexError::Config(format!(
            "refusing to fetch local address: {url}"
        )));
    }
    if let Ok(ip) = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .parse::<std::net::IpAddr>()
        && is_blocked_ip(ip)
    {
        return Err(PexError::Config(format!(
            "refusing to fetch local address: {url}"
        )));
    }
    Ok(())
}

async fn fetch_http_text(target: &str) -> Result<String> {
    let mut current_url = reqwest::Url::parse(target)
        .map_err(|e| PexError::Config(format!("invalid URL {target}: {e}")))?;
    let mut response = {
        const MAX_REDIRECTS: usize = 5;
        let mut hops = 0usize;
        loop {
            validate_http_url(&current_url)?;
            let host_raw = current_url
                .host_str()
                .ok_or_else(|| PexError::Config(format!("URL has no host: {current_url}")))?
                .trim_end_matches('.')
                .to_string();
            let host_bare = host_raw.trim_start_matches('[').trim_end_matches(']');
            let mut builder = reqwest::Client::builder()
                .timeout(HTTP_TIMEOUT)
                .connect_timeout(Duration::from_secs(10))
                .redirect(reqwest::redirect::Policy::none());
            if host_bare.parse::<std::net::IpAddr>().is_err() {
                let port = current_url.port_or_known_default().unwrap_or(80);
                let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host_bare, port))
                    .await
                    .map_err(|e| {
                        PexError::Config(format!("DNS lookup failed for {host_bare}: {e}"))
                    })?
                    .collect();
                validate_resolved_addrs(&current_url, &addrs)?;
                // Pin validated addresses so DNS rebinding between check and connect cannot bypass SSRF guards.
                builder = builder.resolve_to_addrs(host_bare, &addrs);
            }
            let client = builder
                .build()
                .map_err(|e| PexError::Config(format!("building HTTP client failed: {e}")))?;
            let resp = client
                .get(current_url.clone())
                .send()
                .await
                .map_err(|e| PexError::Config(format!("fetch failed: {e}")))?;
            if resp.status().is_redirection()
                && let Some(location) = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
            {
                if hops >= MAX_REDIRECTS {
                    return Err(PexError::Config("fetch failed: too many redirects".into()));
                }
                current_url = current_url
                    .join(location)
                    .map_err(|e| PexError::Config(format!("invalid redirect URL: {e}")))?;
                hops += 1;
                continue;
            }
            break resp;
        }
    };
    let status = response.status();
    if !status.is_success() {
        return Err(PexError::Config(format!("fetch failed with HTTP {status}")));
    }
    if let Some(content_type) = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
    {
        let media = content_type
            .split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if !media.starts_with("text/")
            && media != "application/xhtml+xml"
            && media != "application/xml"
        {
            return Err(PexError::Config(format!(
                "refusing non-text response (Content-Type: {content_type})"
            )));
        }
    }
    if let Some(len) = response.content_length()
        && len > MAX_HTTP_BYTES as u64
    {
        return Err(PexError::Config(format!(
            "response too large: {len} bytes exceeds the {MAX_HTTP_BYTES} byte limit"
        )));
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

fn is_http_target(target: &str) -> bool {
    let lower = target.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

pub async fn ingest_target(target: &str) -> Result<Document> {
    if is_http_target(target) {
        let html = fetch_http_text(target).await?;
        let (found_title, text) = extract_html_text(&html);
        let title = found_title.unwrap_or_else(|| target.to_string());
        if text.is_empty() {
            return Err(PexError::Config(format!(
                "no readable text found at {target}"
            )));
        }
        return Ok(Document {
            title: title.clone(),
            source: target.to_string(),
            chapters: vec![Chapter::new(title, text)],
        });
    }
    let target_owned = target.to_string();
    tokio::task::spawn_blocking(move || ingest_local_sync(&target_owned))
        .await
        .map_err(|e| PexError::Config(format!("document ingest task failed: {e}")))?
}

fn ingest_local_sync(target: &str) -> Result<Document> {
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
            if text.is_empty() {
                return Err(PexError::Config(format!(
                    "no readable text found in {}",
                    path.display()
                )));
            }
            Ok(Document {
                title: title.clone(),
                source: target.to_string(),
                chapters: vec![Chapter::new(title, text)],
            })
        }
        _ => {
            let text = read_capped_text(path)?;
            if text.trim().is_empty() {
                return Err(PexError::Config(format!(
                    "no readable text found in {}",
                    path.display()
                )));
            }
            let title = path.file_stem().and_then(|s| s.to_str()).unwrap_or(target);
            Ok(ingest_markdown(title, target, &text))
        }
    }
}

fn ingest_pdf(path: &Path, source: &str) -> Result<Document> {
    check_local_size(path)?;
    let pages = pdf_extract::extract_text_by_pages(path)
        .map_err(|e| PexError::Config(format!("PDF extraction failed: {e}")))?;
    if pages.len() > MAX_CHAPTERS {
        return Err(PexError::Config(format!(
            "PDF too large: {} pages exceeds the {MAX_CHAPTERS} page limit",
            pages.len()
        )));
    }
    let mut total = 0usize;
    for page in &pages {
        total += page.len();
        if total > MAX_EXTRACTED_BYTES {
            return Err(PexError::Config(format!(
                "PDF extraction too large: exceeds the {MAX_EXTRACTED_BYTES} byte limit"
            )));
        }
    }
    let text = pages.join("\n\n");
    if text.trim().is_empty() {
        return Err(PexError::Config(format!(
            "no readable text found in {}",
            path.display()
        )));
    }
    let title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(source)
        .to_string();
    let chapters = split_paragraphs(&text, 6000)
        .into_iter()
        .enumerate()
        .map(|(i, text)| {
            Chapter::new(
                format!(
                    "{}{}",
                    title,
                    if i == 0 {
                        String::new()
                    } else {
                        format!(" ({})", i + 1)
                    }
                ),
                text,
            )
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
        // A single paragraph larger than the limit must be chunked, not
        // emitted whole (which defeats the limit for downstream sizing).
        for piece in split_oversized(paragraph, limit) {
            if !current.is_empty() && current.len() + piece.len() + 2 > limit {
                result.push(std::mem::take(&mut current));
            }
            if !current.is_empty() {
                current.push_str("\n\n");
            }
            current.push_str(piece);
            if current.len() >= limit {
                result.push(std::mem::take(&mut current));
            }
        }
    }
    if !current.is_empty() {
        result.push(current);
    }
    result
}

/// Split `text` into pieces of at most `limit` bytes, preferring the last
/// whitespace boundary inside the limit and falling back to a char boundary.
fn split_oversized(text: &str, limit: usize) -> Vec<&str> {
    if limit == 0 {
        return if text.trim().is_empty() {
            Vec::new()
        } else {
            vec![text.trim()]
        };
    }
    let mut pieces = Vec::new();
    let mut rest = text;
    while rest.len() > limit {
        let mut end = limit;
        while end > 0 && !rest.is_char_boundary(end) {
            end -= 1;
        }
        if end == 0 {
            end = rest.chars().next().map_or(rest.len(), char::len_utf8);
        }
        let window = &rest[..end];
        let boundary = window
            .rfind(char::is_whitespace)
            .filter(|&i| i > 0)
            .unwrap_or(end);
        let (piece, tail) = rest.split_at(boundary);
        let piece = piece.trim();
        if !piece.is_empty() {
            pieces.push(piece);
        }
        rest = tail.trim_start();
    }
    if !rest.is_empty() {
        pieces.push(rest);
    }
    pieces
}

fn ingest_epub(path: &Path, source: &str) -> Result<Document> {
    check_local_size(path)?;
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
    let mut extracted_bytes = 0usize;
    // The spine is ordered by reading sequence; each resource is XHTML and is passed through HTML cleanup.
    let spine_ids = book
        .spine
        .iter()
        .map(|item| item.idref.clone())
        .collect::<Vec<_>>();
    for (idx, idref) in spine_ids.iter().enumerate() {
        if let Some((content, _mime)) = book.get_resource_str(idref) {
            extracted_bytes += content.len();
            if extracted_bytes > MAX_EXTRACTED_BYTES {
                return Err(PexError::Config(format!(
                    "EPUB extraction too large: exceeds the {MAX_EXTRACTED_BYTES} byte limit"
                )));
            }
            let (chapter_title, text) = extract_html_text(&content);
            if !text.is_empty() {
                if chapters.len() >= MAX_CHAPTERS {
                    return Err(PexError::Config(format!(
                        "EPUB too large: exceeds the {MAX_CHAPTERS} chapter limit"
                    )));
                }
                chapters.push(Chapter::new(
                    chapter_title.unwrap_or_else(|| format!("Chapter {}", idx + 1)),
                    text,
                ));
            }
        }
    }
    if chapters.is_empty() {
        return Err(PexError::Config(format!(
            "no readable text found in {}",
            path.display()
        )));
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

    #[test]
    fn html_drops_unclosed_noise_and_decodes_named_entities() {
        let (_, text) =
            extract_html_text("<p>keep &mdash; this</p><script>never closed boilerplate");
        assert_eq!(text, "keep \u{2014} this");
        let (_, text) = extract_html_text("<p>a&#0;b</p><!-- hidden --><p>c</p>");
        assert_eq!(text, "a b\n\nc");
    }

    #[test]
    fn html_keeps_content_after_self_closing_noise_and_closed_scripts() {
        let (_, text) = extract_html_text(
            r#"<p>Before</p><svg class="icon" /><script src="app.js"/><p>After</p>"#,
        );
        assert_eq!(text, "Before\n\nAfter");

        let (_, text) =
            extract_html_text(r#"<script>const x = "<nav>menu";</script><p>Real article</p>"#);
        assert_eq!(text, "Real article");

        let (_, text) = extract_html_text(
            r#"<svg class="icon" /><p>Middle content</p><script>x()</script><p>After</p>"#,
        );
        assert_eq!(text, "Middle content\n\nAfter");
    }

    #[test]
    fn markdown_inline_backticks_and_nested_fences_preserve_headings() {
        let doc = ingest_markdown(
            "book",
            "x.md",
            "# One\nUse ```inline``` here.\n# Two\n````md\n```sh\n# comment\n```\n````\n# Three\nend",
        );
        let titles: Vec<&str> = doc.chapters.iter().map(|c| c.title.as_str()).collect();
        assert_eq!(titles, ["One", "Two", "Three"]);
    }

    #[test]
    fn decode_entities_is_bounded_and_safe_on_adversarial_input() {
        let hostile = format!("{}{}", "&".repeat(10_000), ";");
        let decoded = decode_entities(&hostile);
        assert!(decoded.starts_with('&'));
        assert!(decoded.len() < hostile.len() || decoded == hostile);
    }

    #[test]
    fn capped_reader_rejects_binary_input() {
        use std::io::Cursor;
        let err = read_capped(Cursor::new(b"a\0b"), 3, "test").unwrap_err();
        assert!(err.to_string().contains("binary"), "{err}");
    }

    #[test]
    fn markdown_headings_inside_fences_do_not_split_chapters() {
        let doc = ingest_markdown(
            "book",
            "x.md",
            "# Real\n```\n# not a heading\n```\nbody\n### Sub\nmore",
        );
        let titles: Vec<&str> = doc.chapters.iter().map(|c| c.title.as_str()).collect();
        assert_eq!(titles, ["Real", "Sub"]);
        assert!(doc.chapters[0].text.contains("# not a heading"));
    }

    #[test]
    fn oversized_paragraphs_are_chunked_to_the_limit() {
        let paragraph = "word ".repeat(100);
        let chunks = split_paragraphs(&paragraph, 60);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|c| c.len() <= 60), "{chunks:?}");
        assert_eq!(chunks.join(" ").split_whitespace().count(), 100);
    }

    #[test]
    fn http_url_validation_rejects_local_targets() {
        for target in [
            "http://127.0.0.1/",
            "http://[::1]/",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/",
            "http://192.168.1.1/",
            "http://localhost:8765/",
            "http://foo.localhost/",
        ] {
            let url = reqwest::Url::parse(target).unwrap();
            assert!(
                validate_http_url(&url).is_err(),
                "{target} must be rejected"
            );
        }
        let public = reqwest::Url::parse("https://example.com/post").unwrap();
        assert!(validate_http_url(&public).is_ok());
    }

    #[test]
    fn resolved_dns_validation_rejects_private_and_empty_addrs() {
        let url = reqwest::Url::parse("https://rebind.example/doc").unwrap();
        assert!(validate_resolved_addrs(&url, &[]).is_err());
        for ip in [
            "127.0.0.1:443",
            "10.1.2.3:443",
            "172.16.0.1:443",
            "192.168.1.5:443",
            "169.254.169.254:80",
            "100.64.0.1:443",
            "0.0.0.0:80",
            "[::1]:443",
            "[::ffff:127.0.0.1]:443",
            "[fc00::1]:443",
            "[fe80::1]:443",
        ] {
            let addr: std::net::SocketAddr = ip.parse().unwrap();
            assert!(
                validate_resolved_addrs(&url, &[addr]).is_err(),
                "{ip} must be rejected"
            );
        }
        let pub_v4: std::net::SocketAddr = "93.184.216.34:443".parse().unwrap();
        let pub_v6: std::net::SocketAddr =
            "[2606:2800:220:1:248:1893:25c8:1946]:443".parse().unwrap();
        assert!(validate_resolved_addrs(&url, &[pub_v4, pub_v6]).is_ok());
        // Mixed public + private must still be rejected.
        let priv_v4: std::net::SocketAddr = "127.0.0.1:443".parse().unwrap();
        assert!(validate_resolved_addrs(&url, &[pub_v4, priv_v4]).is_err());
    }
}
