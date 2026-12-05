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
        speed: Some(state.config.default_speed),
        app_id: Some("pex-studio".into()),
        coalesce: false,
    });
    state.message = format!(
        "Previewing {} on {}",
        state.config.default_voice, state.config.default_model
    );
}

// ------------------------------------------------------------- documents

pub fn read_selection_into_studio(state: &mut StudioState, tx: &mut rune::Tx) {
    // The portal capture and its fallback subprocess can take seconds; run them off the UI thread.
    if let Some(job_tx) = &state.job_tx {
        let _ = job_tx.send(StudioJob::CaptureSelection);
        state.message = "Capturing selection...".into();
        tx.animated();
        return;
    }
    match capture_selected_text() {
        Ok(Some((txt, app_id))) => {
            state.document = ingest::ingest_markdown("Selected text", "Browser / Selection", &txt);
            state.selected_chapter = 0;
            state.active_chunk_override = None;
            state.target.text = txt.clone();
            state.send(DaemonRequest::Speak {
                text: txt,
                model_id: None,
                voice: Some(state.config.default_voice.clone()),
                speed: Some(state.config.default_speed),
                app_id,
                coalesce: false,
            });
            state.message = "Speaking captured selection".into();
        }
        Ok(None) => {
            state.message = "No selected or copied text found".into();
        }
        Err(err) => {
            state.message = format!("Capture failed: {err}");
        }
    }
}

pub fn load_document(state: &mut StudioState, tx: &mut rune::Tx) {
    let target = state.target.text.trim().to_string();
    if target.is_empty() {
        state.message = "Enter a source path, URL, or paste text".into();
        return;
    }
    let is_source = Path::new(&target).exists()
        || target.starts_with("http://")
        || target.starts_with("https://");
    // Fetching a file or URL blocks on I/O and the network; hand it to the job worker.
    if is_source && let Some(job_tx) = &state.job_tx {
        let _ = job_tx.send(StudioJob::LoadDocument(target));
        state.message = "Loading source...".into();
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
    let _ = std::fs::remove_file(path);
    let Ok(payload) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return;
    };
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
            speed: Some(state.config.default_speed),
            app_id: Some("pex-studio".into()),
            coalesce: false,
        });
        state.message = format!("Speaking {}", chapter.title);
    }
}

pub fn pause_resume(state: &mut StudioState, _: &mut rune::Tx) {
    if state.status.playback_state.eq_ignore_ascii_case("playing") {
        state.send(DaemonRequest::Pause);
    } else {
        state.send(DaemonRequest::Resume);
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
            let _ = tx.send(StudioJob::Export {
                format,
                title: chapter.title.clone(),
                text: chapter.text.clone(),
            });
            state.message = "Exporting...".into();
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
        let _ = tx.send(StudioJob::Install(id.to_string()));
        state.message = format!("Installing {id}...");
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
    let result = (|| -> std::io::Result<PathBuf> {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let path = home.join(".local/share/applications/pex.desktop");
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, include_str!("../../../../packaging/pex.desktop"))?;
        Ok(path)
    })();
    state.message = match result {
        Ok(path) => format!("Installed launcher at {}", path.display()),
        Err(error) => format!("Could not install launcher: {error}"),
    };
}

/// Store a new default speed in the in-memory config (persisted by "Save").
pub fn set_speed(state: &mut StudioState, speed: f32) {
    state.config.default_speed = speed;
}

/// Store a new idle-offload timeout in the in-memory config (persisted by "Save").
pub fn set_idle_offload(state: &mut StudioState, seconds: u64) {
    state.config.idle_unload_secs = seconds;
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
    let result = state
        .config
        .save_to(&PexConfig::config_path())
        .and_then(|_| state.rules.save_to(&RulesConfig::path()));
    state.message = match result {
        Ok(()) => "Saved config.toml and rules.toml".into(),
        Err(e) => format!("Save failed: {e}"),
    };
}

#[cfg(test)]
mod tests {
    use super::*;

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
