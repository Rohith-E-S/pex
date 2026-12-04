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
    if let Ok(out) = std::process::Command::new("wl-paste")
        .arg("--no-newline")
        .output()
        && out.status.success()
        && let Some(txt) = usable_text(&String::from_utf8_lossy(&out.stdout))
    {
        return Ok(Some((txt, None)));
    }
    Ok(None)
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
