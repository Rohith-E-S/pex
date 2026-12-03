//! Render one chapter to an audio file by shelling out to `pex synth`.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use pex_core::jobs::CancelToken;

use crate::daemon::find_pex_binary;

/// Speech settings passed explicitly to `pex synth`.
///
/// Studio edits config in memory until Save, so the child process must not fall
/// back to the saved `config.toml` for model, voice, or speed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SynthSettings {
    pub model_id: Option<String>,
    pub voice: Option<String>,
    pub speed: Option<f32>,
}

/// Coarse progress for a chapter export.
///
/// The CLI does not report synthesis progress, so the UI shows elapsed time and
/// an indeterminate bar rather than a fake percentage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExportProgress {
    pub elapsed_secs: u64,
}

pub fn export_chapter_with_progress(
    title: &str,
    text: &str,
    format: &str,
    settings: &SynthSettings,
    cancel: &CancelToken,
    on_progress: impl Fn(ExportProgress),
) -> Result<PathBuf, String> {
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
    run_pex_synth(text, &output, settings, cancel, on_progress).map_err(|error| {
        if error == "Cancelled" {
            "Export cancelled".to_string()
        } else {
            error
        }
    })
}

/// Render `text` to `output` by running `pex synth`, honouring `cancel`.
///
/// The temp input file and any partial output are removed on failure or cancel.
pub fn run_pex_synth(
    text: &str,
    output: &Path,
    settings: &SynthSettings,
    cancel: &CancelToken,
    on_progress: impl Fn(ExportProgress),
) -> Result<PathBuf, String> {
    let pex = find_pex_binary().ok_or_else(|| "pex executable not found".to_string())?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let input = std::env::temp_dir().join(format!("pex-synth-{}-{nonce}.md", std::process::id()));
    std::fs::write(&input, text).map_err(|error| error.to_string())?;
    if let Some(parent) = output.parent()
        && let Err(error) = std::fs::create_dir_all(parent)
    {
        let _ = std::fs::remove_file(&input);
        return Err(error.to_string());
    }

    let mut command = std::process::Command::new(pex);
    command
        .arg("synth")
        .arg("--input")
        .arg(&input)
        .arg("--output")
        .arg(output);
    if let Some(model_id) = &settings.model_id {
        command.arg("--model").arg(model_id);
    }
    if let Some(voice) = &settings.voice {
        command.arg("--voice").arg(voice);
    }
    if let Some(speed) = settings.speed {
        command.arg("--speed").arg(format!("{speed}"));
    }
    let mut child = match command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(error) => {
            let _ = std::fs::remove_file(&input);
            return Err(error.to_string());
        }
    };

    // Drain stderr concurrently so a chatty child cannot block on a full pipe.
    let stderr = child.stderr.take();
    let stderr_reader = stderr.map(|mut stderr| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = stderr.read_to_end(&mut bytes);
            String::from_utf8_lossy(&bytes).into_owned()
        })
    });

    let started = Instant::now();
    let mut next_emit = Duration::ZERO;
    loop {
        if cancel.is_cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_file(&input);
            let _ = std::fs::remove_file(output);
            if let Some(reader) = stderr_reader {
                let _ = reader.join();
            }
            return Err("Cancelled".into());
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                let _ = std::fs::remove_file(&input);
                let stderr_text = stderr_reader
                    .map(|reader| reader.join().unwrap_or_default())
                    .unwrap_or_default();
                if status.success() {
                    return Ok(output.to_path_buf());
                }
                // Do not leave a half-written audio file behind.
                let _ = std::fs::remove_file(output);
                return Err(stderr_text.trim().to_string());
            }
            Ok(None) => {}
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_file(&input);
                let _ = std::fs::remove_file(output);
                if let Some(reader) = stderr_reader {
                    let _ = reader.join();
                }
                return Err(error.to_string());
            }
        }
        if started.elapsed() >= next_emit {
            next_emit += Duration::from_millis(500);
            on_progress(ExportProgress {
                elapsed_secs: started.elapsed().as_secs(),
            });
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}
