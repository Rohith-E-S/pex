//! Render one chapter to an audio file by shelling out to `pex synth`.

use std::path::PathBuf;

use crate::daemon::find_pex_binary;

pub fn export_chapter(title: &str, text: &str, format: &str) -> Result<PathBuf, String> {
    let pex = find_pex_binary().ok_or_else(|| "pex executable not found".to_string())?;
    let slug = title
        .to_lowercase()
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("-");
    let slug = if slug.is_empty() { "chapter" } else { &slug };
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let input = std::env::temp_dir().join(format!("pex-export-{}-{nonce}.md", std::process::id()));
    std::fs::write(&input, text).map_err(|error| error.to_string())?;
    let output_dir = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Music");
    let output_dir = if std::fs::create_dir_all(&output_dir).is_ok() {
        output_dir
    } else {
        std::env::temp_dir()
    };
    let output = output_dir.join(format!("pex-{slug}.{format}"));
    let result = std::process::Command::new(pex)
        .arg("synth")
        .arg("--input")
        .arg(&input)
        .arg("--output")
        .arg(&output)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .output()
        .map_err(|error| error.to_string())?;
    let _ = std::fs::remove_file(&input);
    if result.status.success() {
        Ok(output)
    } else {
        Err(String::from_utf8_lossy(&result.stderr).trim().to_string())
    }
}
