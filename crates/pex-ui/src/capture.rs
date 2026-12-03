//! Grab the user's current selection through the platform portal, with a clipboard fallback.

/// Returns the captured text and, when known, the app it came from.
pub fn capture_selected_text() -> Result<Option<(String, Option<String>)>, String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    let captured = rt
        .block_on(pex_platform::capture_selected_text())
        .map_err(|e| e.to_string())?;
    if let Some(c) = captured {
        return Ok(Some((c.text, c.app.map(|a| a.app_id))));
    }
    if let Ok(out) = std::process::Command::new("wl-paste")
        .arg("--no-newline")
        .output()
        && out.status.success()
    {
        let txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !txt.is_empty() {
            return Ok(Some((txt, None)));
        }
    }
    Ok(None)
}
