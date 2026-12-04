//! Every Studio callback: transport, document loading, model management, and settings.
//!
//! These are free functions (not closures) because `on_press_tx` takes a `fn` pointer.

use std::path::{Path, PathBuf};

use pex_core::catalog::{curated_catalog, find_model};
use pex_core::config::{CodeBlockMode, PexConfig};
use pex_core::ipc::{DaemonRequest, SpeechPhase};
use pex_core::jobs::global;
use pex_core::voices::VoiceStore;
use pex_text::ingest;
use pex_text::rules::RulesConfig;

use crate::capture::capture_selected_text;
use crate::export::SynthSettings;

use super::StudioState;
use super::jobs::{StudioJob, preview_cache_path};
use super::{JobKind, new_job_id};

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
    let Some(tx) = state.job_tx.clone() else {
        state.message = "Voice preview is unavailable in this window".into();
        return;
    };
    let voice = state.config.default_voice.clone();
    // Preview the voice that is actually selected. If it belongs to a different
    // curated model, use that model instead of silently previewing another voice.
    let model_id = find_model(&state.config.default_model)
        .filter(|model| model.voices.contains(&voice))
        .map(|model| model.id)
        .or_else(|| {
            curated_catalog()
                .into_iter()
                .find(|model| model.voices.contains(&voice))
                .map(|model| model.id)
        })
        .unwrap_or_else(|| state.config.default_model.clone());
    let cache = preview_cache_path(&model_id, &voice, state.config.default_speed);

    let job_id = new_job_id("preview");
    let cancel = global().register(job_id.clone());
    state.job_started(
        job_id.clone(),
        format!("Previewing {voice}"),
        JobKind::Preview,
    );
    let _ = tx.send(StudioJob::Preview {
        job_id,
        cancel,
        model_id,
        voice: voice.clone(),
        speed: state.config.default_speed,
    });
    state.message = if cache.is_file() {
        format!("Playing cached preview of {voice}")
    } else {
        format!("Rendering preview of {voice}…")
    };
}

// ------------------------------------------------------------- documents

pub fn read_selection_into_studio(state: &mut StudioState, _: &mut rune::Tx) {
    match capture_selected_text() {
        Ok(Some((txt, app_id))) => {
            state.document = ingest::ingest_markdown("Selected text", "Browser / Selection", &txt);
            state.selected_chapter = 0;
            state.selected_chunk = 0;
            state.last_auto_scroll_chunk = None;
            state.target.text = txt.clone();
            state.send(DaemonRequest::Speak {
                text: txt,
                model_id: None,
                voice: Some(state.config.default_voice.clone()),
                speed: Some(state.config.default_speed),
                app_id,
                coalesce: false,
                start_chunk: None,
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

pub fn load_document(state: &mut StudioState, _: &mut rune::Tx) {
    let target = state.target.text.trim().to_string();
    if target.is_empty() {
        state.message = "Enter a source path, URL, or paste text".into();
        return;
    }
    let result = if Path::new(&target).exists()
        || target.starts_with("http://")
        || target.starts_with("https://")
    {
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
            let source = doc.source.clone();
            let restored = state.bookmarks.get(&source).cloned();
            state.document = doc;
            state.selected_chapter = 0;
            state.selected_chunk = 0;
            if let Some(bookmark) = restored
                && bookmark.chapter_index < state.document.chapters.len()
            {
                state.selected_chapter = bookmark.chapter_index;
                let chunk_count = state
                    .document
                    .chapters
                    .get(bookmark.chapter_index)
                    .map(|chapter| super::reader::chapter_chunks(state, chapter).len())
                    .unwrap_or(0);
                if chunk_count > 0 {
                    state.selected_chunk = bookmark.sentence_index.min(chunk_count - 1);
                }
            }
            state.last_auto_scroll_chunk = None;
        }
        Ok(_) => state.message = "No readable text found".into(),
        Err(err) => state.message = format!("Could not load source: {err}"),
    }
}

pub fn select_chapter(state: &mut StudioState, index: usize) {
    state.selected_chapter = index;
    state.selected_chunk = 0;
    state.last_auto_scroll_chunk = None;
}

/// Jump to a paragraph chunk, remember it, and ask the daemon to seek there.
pub fn select_chunk(state: &mut StudioState, index: usize) {
    state.selected_chunk = index;
    state.bookmark_current();
    if state.status.phase.is_active() {
        state.send(DaemonRequest::SeekChunk { index });
    }
    state.message = format!("Paragraph {} selected", index + 1);
}

pub fn toggle_auto_scroll(state: &mut StudioState, _: &mut rune::Tx) {
    state.auto_scroll = !state.auto_scroll;
    state.message = if state.auto_scroll {
        "Reader follows playback".into()
    } else {
        "Reader auto-scroll off".into()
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
            // The daemon skips synthesis before this paragraph, so playback
            // begins exactly here without racing a separate seek.
            start_chunk: Some(state.selected_chunk),
        });
        state.last_auto_scroll_chunk = None;
        state.message = if state.selected_chunk > 0 {
            format!(
                "Speaking {} · starting at paragraph {}",
                chapter.title,
                state.selected_chunk + 1
            )
        } else {
            format!("Speaking {}", chapter.title)
        };
    }
}

pub fn bar_play_pause(state: &mut StudioState, tx: &mut rune::Tx) {
    if state.is_playing() {
        state.send(DaemonRequest::Pause);
        state.message = "Paused".into();
    } else if state.status.total_chunks > 0 || state.status.phase == SpeechPhase::Paused {
        // There is still audio queued (paused or mid-chunk): resume it.
        state.send(DaemonRequest::Resume);
        state.message = "Resumed".into();
    } else {
        // Idle or stopped: start the selected chapter from the selected paragraph.
        speak_chapter(state, tx);
    }
}

pub fn stop_playback(state: &mut StudioState, _: &mut rune::Tx) {
    state.send(DaemonRequest::Stop);
    state.message = "Stopped".into();
}

pub fn prev_chunk(state: &mut StudioState, _: &mut rune::Tx) {
    state.send(DaemonRequest::PrevChunk);
}

pub fn next_chunk(state: &mut StudioState, _: &mut rune::Tx) {
    state.send(DaemonRequest::NextChunk);
}

/// The lifecycle pill's explicit click: release leases and unload immediately.
pub fn unload_now(state: &mut StudioState, _: &mut rune::Tx) {
    state.send(DaemonRequest::UnloadNow);
    state.message = "Unloading model now".into();
}

// ---------------------------------------------------------------- export

pub fn export_audio(state: &mut StudioState, format: &'static str) {
    let Some(tx) = state.job_tx.clone() else {
        state.message = "Export is unavailable in this window".into();
        return;
    };
    let Some(chapter) = state.document.chapters.get(state.selected_chapter) else {
        state.message = "There is no chapter to export".into();
        return;
    };
    let title = chapter.title.clone();
    let text = chapter.text.clone();
    let settings = SynthSettings {
        model_id: Some(state.config.default_model.clone()),
        voice: Some(state.config.default_voice.clone()),
        speed: Some(state.config.default_speed),
    };
    let job_id = new_job_id("export");
    let cancel = global().register(job_id.clone());
    state.job_started(
        job_id.clone(),
        format!("Exporting {title} to .{format}"),
        JobKind::Export,
    );
    let _ = tx.send(StudioJob::Export {
        job_id,
        cancel,
        format,
        title,
        text,
        settings,
    });
    state.message = "Exporting...".into();
}

pub fn export_m4b(state: &mut StudioState, _: &mut rune::Tx) {
    export_audio(state, "m4b");
}

pub fn export_wav(state: &mut StudioState, _: &mut rune::Tx) {
    export_audio(state, "wav");
}

// ---------------------------------------------------------------- models

pub fn install_model(state: &mut StudioState, id: &str) {
    let Some(tx) = state.job_tx.clone() else {
        state.message = "Install is unavailable in this window".into();
        return;
    };
    let job_id = new_job_id("install");
    let cancel = global().register(job_id.clone());
    state.job_started(
        job_id.clone(),
        format!("Installing {id}"),
        JobKind::Download,
    );
    let _ = tx.send(StudioJob::Install {
        id: id.to_string(),
        job_id,
        cancel,
    });
    state.message = format!("Installing {id}...");
}

pub fn set_default_model(state: &mut StudioState, id: &str) {
    state.config.default_model = id.to_string();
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
        std::fs::write(
            &path,
            "[Desktop Entry]\nType=Application\nName=Pex Studio\nExec=pex ui --studio\nTerminal=false\nCategories=AudioVideo;Utility;\nActions=ReadSelection;OpenStudio;StopPlayback;\n\n[Desktop Action ReadSelection]\nName=Read Selection Aloud\nExec=pex trigger read-selection\n\n[Desktop Action OpenStudio]\nName=Open Pex Studio\nExec=pex ui --studio\n\n[Desktop Action StopPlayback]\nName=Stop Playback\nExec=pex stop\n",
        )?;
        Ok(path)
    })();
    state.message = match result {
        Ok(path) => format!("Installed launcher at {}", path.display()),
        Err(error) => format!("Could not install launcher: {error}"),
    };
}

/// Cycle the playback speed through the same presets as the Models tab.
pub fn cycle_speed(state: &mut StudioState, _: &mut rune::Tx) {
    const SPEEDS: [f32; 5] = [0.8, 1.0, 1.25, 1.5, 2.0];
    let current = state.config.default_speed;
    let index = SPEEDS
        .iter()
        .position(|speed| (speed - current).abs() < 0.001)
        .unwrap_or_else(|| {
            SPEEDS
                .iter()
                .position(|speed| *speed > current)
                .unwrap_or(0)
        });
    let next = SPEEDS[(index + 1) % SPEEDS.len()];
    state.config.default_speed = next;
    state.send(DaemonRequest::SetSpeed { speed: next });
    state.message = format!("Speed {next:.2}×");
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

/// Persist the current rules, then speak the tester text through the daemon so
/// the result matches what real documents would sound like.
pub fn speak_rule_test(state: &mut StudioState, _: &mut rune::Tx) {
    let text = state.rule_test_text.text.trim().to_string();
    if text.is_empty() {
        state.message = "Enter text to test the rules".into();
        return;
    }
    if let Err(error) = state
        .config
        .save_to(&PexConfig::config_path())
        .and_then(|_| state.rules.save_to(&RulesConfig::path()))
    {
        state.message = format!("Could not save rules: {error}");
        return;
    }
    state.send(DaemonRequest::Speak {
        text,
        model_id: Some(state.config.default_model.clone()),
        voice: Some(state.config.default_voice.clone()),
        speed: Some(state.config.default_speed),
        app_id: Some("pex-studio-test".into()),
        coalesce: false,
        start_chunk: None,
    });
    state.message = "Speaking rule test".into();
}

pub fn toggle_advanced_models(state: &mut StudioState, _: &mut rune::Tx) {
    state.show_advanced_models = !state.show_advanced_models;
    state.message = if state.show_advanced_models {
        "Showing advanced Python-worker models".into()
    } else {
        "Hiding advanced Python-worker models".into()
    };
}
