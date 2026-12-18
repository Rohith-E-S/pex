//! Grab the user's current selection through the platform portal, with a clipboard fallback.

/// Trimmed capture text, or `None` when the capture is whitespace only.
///
/// Without this a stray newline in the clipboard would be spoken as an empty request.
pub fn usable_text(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// Returns the captured text and, when known, the app it came from.
pub fn capture_selected_text() -> Result<Option<(String, Option<String>)>, String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    let captured = rt
        .block_on(pex_platform::capture_selected_text())
        .map_err(|e| e.to_string())?;
    if let Some(c) = captured
        && let Some(text) = usable_text(&c.text)
    {
        return Ok(Some((text, c.app.map(|a| a.app_id))));
    }
    if let Some(text) = wl_paste_fallback() {
        return Ok(Some((text, None)));
    }
    Ok(None)
}

/// `wl-paste` with a deadline: a hung clipboard helper must not hang the
/// capture thread. Output is drained on a reader thread so a large
/// selection cannot deadlock against a full pipe buffer.
fn wl_paste_fallback() -> Option<String> {
    use std::io::Read as _;
    let mut child = std::process::Command::new("wl-paste")
        .arg("--no-newline")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = stdout.read_to_end(&mut bytes);
        bytes
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                break None;
            }
        }
    }?;
    if !status.success() {
        return None;
    }
    let bytes = reader.join().ok()?;
    usable_text(&String::from_utf8_lossy(&bytes))
}

#[cfg(test)]
mod tests {
    use super::usable_text;

    #[test]
    fn whitespace_only_captures_are_rejected() {
        assert_eq!(usable_text("hello"), Some("hello".into()));
        assert_eq!(usable_text("  hello\nworld  "), Some("hello\nworld".into()));
        assert_eq!(usable_text(""), None);
        assert_eq!(usable_text(" \n\t "), None);
    }
}
