//! Every Studio callback: transport, document loading, model management, and settings.
//!
//! These are free functions (not closures) because `on_press_tx` takes a `fn` pointer.

use std::path::{Path, PathBuf};

use pex_core::config::{CodeBlockMode, PexConfig};
use pex_core::ipc::DaemonRequest;
use pex_core::voices::VoiceStore;
use pex_text::ingest;
use pex_text::rules::RulesConfig;

use crate::capture::capture_selected_text;

use super::jobs::StudioJob;
use super::{StudioState, StudioTab, cached_catalog};

// ---------------------------------------------------------------- voices

pub fn reload_voices(state: &mut StudioState, _: &mut rune::Tx) {
    match VoiceStore::load_or_default() {
        Ok(store) => {
            state.cloned_voices = store.voices;
            state.message = format!("Loaded {} saved voice profiles", state.cloned_voices.len());
        }
        Err(error) => state.message = format!("Could not reload voices: {error}"),
    }
}

pub fn preview_voice(state: &mut StudioState, _: &mut rune::Tx) {
    let model = cached_catalog()
        .iter()
        .find(|model| model.id == state.config.default_model);
    // Speaking an uninstalled model silently fails in the daemon; say why instead.
    if let Some(model) = &model
        && !model.is_installed(&PexConfig::models_dir())
    {
        state.message = format!(
            "{} is not installed — install it in Models & Setup",
            model.display_name
        );
        return;
    }
    state.send(DaemonRequest::Speak {
        text: "Hello, this is a preview of the selected voice.".into(),
        model_id: Some(state.config.default_model.clone()),
        voice: Some(state.config.default_voice.clone()),
        speed: Some(state.status.speed),
        app_id: Some("pex-studio".into()),
        coalesce: false,
        start_chunk: None,
    });
    state.message = format!(
        "Previewing {} on {}",
        state.config.default_voice, state.config.default_model
    );
}

// ------------------------------------------------------------- documents

/// Install captured selection text as the document and speak it. Shared by
/// the background capture job and the no-worker sync fallback so the two
/// paths cannot drift apart.
pub(super) fn apply_captured_selection(
    state: &mut StudioState,
    txt: String,
    app_id: Option<String>,
) {
    state.document = ingest::ingest_markdown("Selected text", "Browser / Selection", &txt);
    state.selected_chapter = 0;
    state.active_chunk_override = None;
    state.target.text = txt.clone();
    state.send(DaemonRequest::Speak {
        text: txt,
        model_id: None,
        voice: Some(state.config.default_voice.clone()),
        speed: Some(state.status.speed),
        app_id,
        coalesce: false,
        start_chunk: None,
    });
    state.message = "Speaking captured selection".into();
}

pub fn read_selection_into_studio(state: &mut StudioState, tx: &mut rune::Tx) {
    // The portal capture and its fallback subprocess can take seconds; run them off the UI thread.
    if let Some(job_tx) = &state.job_tx {
        if job_tx.send(StudioJob::CaptureSelection).is_err() {
            state.message = "Capture is unavailable (worker stopped)".into();
        } else {
            state.message = "Capturing selection...".into();
        }
        tx.animated();
        return;
    }
    match capture_selected_text() {
        Ok(Some((txt, app_id))) => apply_captured_selection(state, txt, app_id),
        Ok(None) => {
            state.message = "No selected or copied text found".into();
        }
        Err(err) => {
            state.message = format!("Capture failed: {err}");
        }
    }
}

/// Expand a leading `~/` against `$HOME` (ingest does not expand it).
fn expand_home(target: &str) -> String {
    if let Some(rest) = target.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home)
            .join(rest)
            .to_string_lossy()
            .into_owned();
    }
    target.to_string()
}

/// Whether the load field holds a file/URL source rather than pasted text.
/// A path-like string (contains `/`, or ends in a known document extension)
/// counts as a source even when the file does not exist, so a typo'd path
/// surfaces a load error instead of being read aloud as pasted text.
fn looks_like_source(target: &str) -> bool {
    if target.starts_with("http://") || target.starts_with("https://") {
        return true;
    }
    if Path::new(target).exists() {
        return true;
    }
    if target.chars().any(char::is_whitespace) {
        return false;
    }
    if target.contains('/') {
        return true;
    }
    let lower = target.to_ascii_lowercase();
    [".md", ".markdown", ".txt", ".epub", ".pdf", ".html", ".htm"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

pub fn load_document(state: &mut StudioState, tx: &mut rune::Tx) {
    let target = expand_home(state.target.text.trim());
    if target.is_empty() {
        state.message = "Enter a source path, URL, or paste text".into();
        return;
    }
    let is_source = looks_like_source(&target);
    // Fetching a file or URL blocks on I/O and the network; hand it to the job worker.
    if is_source && let Some(job_tx) = &state.job_tx {
        if job_tx.send(StudioJob::LoadDocument(target)).is_err() {
            state.message = "Loading is unavailable (worker stopped)".into();
        } else {
            state.message = "Loading source...".into();
        }
        tx.animated();
        return;
    }
    let result = if is_source {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|e| e.to_string())
            .and_then(|runtime| {
                runtime
                    .block_on(ingest::ingest_target(&target))
                    .map_err(|e| e.to_string())
            })
    } else {
        Ok(ingest::ingest_markdown(
            "Pasted text",
            "Pasted text",
            &target,
        ))
    };
    match result {
        Ok(doc) if !doc.chapters.is_empty() => {
            state.message = format!("Loaded {}", doc.source);
            state.document = doc;
            state.selected_chapter = 0;
            state.active_chunk_override = None;
        }
        Ok(_) => state.message = "No readable text found".into(),
        Err(err) => state.message = format!("Could not load source: {err}"),
    }
}

pub fn select_chapter(state: &mut StudioState, index: usize) {
    state.selected_chapter = index;
    state.active_chunk_override = None;
}

/// Consume the Mini-Player handoff payload (`studio_handoff.json`) when Studio boots.
pub fn apply_studio_handoff(state: &mut StudioState) {
    let path = PexConfig::config_dir().join("studio_handoff.json");
    apply_handoff_from(state, &path);
}

pub(crate) fn apply_handoff_from(state: &mut StudioState, path: &Path) {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return;
    };
    let Ok(payload) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return;
    };
    // Consume the handoff only once it parsed successfully, so a corrupt or
    // half-written file is not silently destroyed.
    let _ = std::fs::remove_file(path);
    let text = payload
        .get("text")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .unwrap_or_default()
        .to_string();
    let chunk_index = payload
        .get("chunk_index")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    if text.is_empty() {
        return;
    }
    state.tab = StudioTab::Reader;
    state.document = ingest::ingest_markdown("Captured text", "Mini-Player Handoff", &text);
    state.selected_chapter = 0;
    state.target.text = text;
    state.active_chunk_override = (chunk_index > 0).then_some(chunk_index);
    state.message = if chunk_index > 0 {
        format!("Opened from Mini-Player at chunk {chunk_index}")
    } else {
        "Opened from Mini-Player".into()
    };
}

// -------------------------------------------------------------- playback

pub fn speak_chapter(state: &mut StudioState, _: &mut rune::Tx) {
    if let Some(chapter) = state.document.chapters.get(state.selected_chapter) {
        state.send(DaemonRequest::Speak {
            text: chapter.text.clone(),
            model_id: None,
            voice: Some(state.config.default_voice.clone()),
            speed: Some(state.status.speed),
            app_id: Some("pex-studio".into()),
            coalesce: false,
            start_chunk: None,
        });
        state.message = format!("Speaking {}", chapter.title);
    }
}

pub fn pause_resume(state: &mut StudioState, _: &mut rune::Tx) {
    use pex_core::ipc::TransportAction;
    match pex_core::ipc::transport_action(&state.status) {
        TransportAction::Pause => state.send(DaemonRequest::Pause),
        TransportAction::Resume | TransportAction::Idle => state.send(DaemonRequest::Resume),
    }
}

pub fn stop_playback(state: &mut StudioState, _: &mut rune::Tx) {
    state.send(DaemonRequest::Stop);
}

pub fn unload_model(state: &mut StudioState, _: &mut rune::Tx) {
    state.send(DaemonRequest::UnloadModel);
}

// ---------------------------------------------------------------- export

pub fn export_audio(state: &mut StudioState, format: &'static str) {
    if let Some(tx) = &state.job_tx {
        if let Some(chapter) = state.document.chapters.get(state.selected_chapter) {
            if tx
                .send(StudioJob::Export {
                    format,
                    title: chapter.title.clone(),
                    text: chapter.text.clone(),
                })
                .is_err()
            {
                state.message = "Export is unavailable (worker stopped)".into();
            } else {
                state.message = "Exporting...".into();
            }
        } else {
            state.message = "There is no chapter to export".into();
        }
    } else {
        state.message = "Export is unavailable in this window".into();
    }
}

pub fn export_m4b(state: &mut StudioState, _: &mut rune::Tx) {
    export_audio(state, "m4b");
}

pub fn export_wav(state: &mut StudioState, _: &mut rune::Tx) {
    export_audio(state, "wav");
}

// ---------------------------------------------------------------- models

pub fn install_model(state: &mut StudioState, id: &str) {
    if let Some(tx) = &state.job_tx {
        if tx.send(StudioJob::Install(id.to_string())).is_err() {
            state.message = "Install is unavailable (worker stopped)".into();
        } else {
            state.message = format!("Installing {id}...");
        }
    } else {
        state.message = "Install is unavailable in this window".into();
    }
}

pub fn set_default_model(state: &mut StudioState, id: &str) {
    state.config.default_model = id.to_string();
    // Keep the selected voice valid for the new model, so switching models never leaves a
    // voice that belongs to another engine highlighted (or nothing highlighted at all).
    if let Some(model) = cached_catalog().iter().find(|model| model.id == id) {
        let curated = model.voices.contains(&state.config.default_voice);
        let cloned = state.cloned_voices.iter().any(|profile| {
            profile.id == state.config.default_voice && profile.engine == model.engine
        });
        if !curated && !cloned && !model.voices.is_empty() {
            state.config.default_voice = model.voices[0].clone();
        }
    }
    state.message = match state.config.save_to(&PexConfig::config_path()) {
        Ok(()) => format!("Default model set to {id}"),
        Err(error) => format!("Could not save default model: {error}"),
    };
}

pub fn install_launcher(state: &mut StudioState, _: &mut rune::Tx) {
    // Same destination as the CLI installer (`$XDG_DATA_HOME/applications`),
    // never `PexConfig::data_dir()` (`.../pex/applications`) or `.`.
    let result = (|| -> Result<PathBuf, String> {
        let path = PexConfig::desktop_applications_dir()
            .map_err(|e| e.to_string())?
            .join("pex.desktop");
        pex_core::config::atomic_write(
            &path,
            include_str!("../../../../packaging/pex.desktop").as_bytes(),
        )
        .map_err(|e| e.to_string())?;
        Ok(path)
    })();
    state.message = match result {
        Ok(path) => format!("Installed launcher at {}", path.display()),
        Err(error) => format!("Could not install launcher: {error}"),
    };
}

/// Persist the in-memory config now, reporting failure in the status line.
/// Speed/offload use this (like model/voice changes already did) so closing
/// the window right after clicking a pill cannot silently lose the change.
fn persist_config(state: &mut StudioState, what: &str) {
    if let Err(error) = state.config.save_to(&PexConfig::config_path()) {
        state.message = format!("Could not save {what}: {error}");
    }
}

/// Store a new default speed, persist it immediately, and apply it to the
/// daemon live (previously the Models pills only changed the saved default,
/// so clicking one during playback appeared to do nothing).
pub fn set_speed(state: &mut StudioState, speed: f32) {
    state.config.default_speed = speed;
    state.status.speed = speed;
    state.send(DaemonRequest::SetSpeed { speed });
    // Fresh-load persist (not a whole-config save): if the overlay changed
    // speed since Studio opened, saving this window's stale in-memory
    // config would silently revert it.
    if let Err(error) = crate::daemon::persist_default_speed(speed) {
        state.message = format!("Could not save speed: {error}");
    }
}

/// Store a new idle-offload timeout and persist it immediately (the daemon
/// hot-reloads config, so no restart is needed for it to take effect).
pub fn set_idle_offload(state: &mut StudioState, seconds: u64) {
    state.config.idle_unload_secs = seconds;
    persist_config(state, "idle offload");
}

// fn-pointer adapters, since the value to set cannot be captured.
pub fn speed_08(s: &mut StudioState, _: &mut rune::Tx) {
    set_speed(s, 0.8);
}
pub fn speed_10(s: &mut StudioState, _: &mut rune::Tx) {
    set_speed(s, 1.0);
}
pub fn speed_125(s: &mut StudioState, _: &mut rune::Tx) {
    set_speed(s, 1.25);
}
pub fn speed_15(s: &mut StudioState, _: &mut rune::Tx) {
    set_speed(s, 1.5);
}
pub fn speed_20(s: &mut StudioState, _: &mut rune::Tx) {
    set_speed(s, 2.0);
}
pub fn offload_30(s: &mut StudioState, _: &mut rune::Tx) {
    set_idle_offload(s, 30);
}
pub fn offload_60(s: &mut StudioState, _: &mut rune::Tx) {
    set_idle_offload(s, 60);
}
pub fn offload_120(s: &mut StudioState, _: &mut rune::Tx) {
    set_idle_offload(s, 120);
}
/// Ask for confirmation before deleting a downloaded model.
pub fn confirm_remove(state: &mut StudioState, id: &str) {
    state.confirm_remove = Some(id.to_string());
    state.message = format!("Delete {id} from disk? Click Confirm delete.");
}

pub fn cancel_remove(state: &mut StudioState, _: &mut rune::Tx) {
    state.confirm_remove = None;
    state.message = "Delete cancelled".into();
}

/// Delete a downloaded model after the user confirms.
pub fn remove_model(state: &mut StudioState, id: &str) {
    if let Some(tx) = &state.job_tx {
        state.confirm_remove = None;
        let _ = tx.send(StudioJob::Uninstall(id.to_string()));
        state.message = format!("Removing {id}...");
    } else {
        state.message = "Delete is unavailable in this window".into();
    }
}

// -------------------------------------------------------------- settings

pub fn toggle_strip_markdown(state: &mut StudioState, _: &mut rune::Tx) {
    state.config.hygiene.strip_markdown = !state.config.hygiene.strip_markdown;
}

pub fn toggle_collapse_urls(state: &mut StudioState, _: &mut rune::Tx) {
    state.config.hygiene.collapse_urls = !state.config.hygiene.collapse_urls;
}

pub fn cycle_code_mode(state: &mut StudioState, _: &mut rune::Tx) {
    state.config.hygiene.code_block_mode = match state.config.hygiene.code_block_mode {
        CodeBlockMode::Skip => CodeBlockMode::Summarize,
        CodeBlockMode::Summarize => CodeBlockMode::Read,
        CodeBlockMode::Read => CodeBlockMode::Skip,
    };
}

pub fn load_default_rules(state: &mut StudioState, _: &mut rune::Tx) {
    state.rules = RulesConfig::default_examples();
    state.message = "Loaded example rules".into();
}

pub fn save_configs(state: &mut StudioState, _: &mut rune::Tx) {
    // Attempt both saves and report each: chaining with `and_then` would
    // hide a rules failure behind a config that was already persisted (and
    // report a bare "Save failed" after a partial success).
    let config_result = state.config.save_to(&PexConfig::config_path());
    let rules_result = state.rules.save_to(&RulesConfig::path());
    state.message = match (config_result, rules_result) {
        (Ok(()), Ok(())) => "Saved config.toml and rules.toml".into(),
        (Ok(()), Err(e)) => format!("Saved config.toml; rules save failed: {e}"),
        (Err(e), Ok(())) => format!("Saved rules.toml; config save failed: {e}"),
        (Err(a), Err(b)) => format!("Save failed: config: {a}; rules: {b}"),
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_field_distinguishes_paths_from_pasted_text() {
        // Pasted prose stays paste (even with sentence periods).
        assert!(!looks_like_source("Hello world. This is a paste."));
        assert!(!looks_like_source("Read ./notes about text files")); // whitespace wins
        // Path-like strings are sources even when the file is missing, so a
        // typo surfaces a load error instead of being read aloud.
        assert!(looks_like_source("/home/u/books/dune.epub"));
        assert!(looks_like_source("/tmp/missing-article"));
        assert!(looks_like_source("books/dune.epub"));
        assert!(looks_like_source("notes/chapter1"));
        assert!(looks_like_source("dune.epub"));
        assert!(looks_like_source("~/books/dune.pdf"));
        assert!(looks_like_source("./chapter1.md"));
        assert!(looks_like_source("https://example.com/post"));
        if let Some(home) = std::env::var_os("HOME") {
            let expanded = expand_home("~/notes");
            assert_eq!(
                expanded,
                PathBuf::from(home).join("notes").to_string_lossy()
            );
            assert!(looks_like_source(&expanded));
        }
    }

    #[test]
    fn studio_consumes_mini_player_handoff_once() {
        let dir = std::env::temp_dir().join(format!("pex-studio-handoff-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("studio_handoff.json");
        std::fs::write(
            &path,
            r#"{"text":"First sentence. Second sentence.","chunk_index":2}"#,
        )
        .unwrap();

        let mut state = StudioState {
            tab: StudioTab::Models,
            ..Default::default()
        };
        apply_handoff_from(&mut state, &path);

        assert_eq!(state.tab, StudioTab::Reader);
        assert_eq!(state.document.source, "Mini-Player Handoff");
        assert_eq!(state.target.text, "First sentence. Second sentence.");
        assert_eq!(state.active_chunk_override, Some(2));
        assert!(
            !path.exists(),
            "handoff file should be removed after consumption"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
