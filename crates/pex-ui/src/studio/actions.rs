//! Every Studio callback: transport, document loading, model management, and settings.
//!
//! These are free functions (not closures) because `on_press_tx` takes a `fn` pointer.

use std::path::{Path, PathBuf};

use pex_core::catalog::EngineKind;
use pex_core::config::{CodeBlockMode, DictationInjectMode, PexConfig, SpokenMode};
use pex_core::ipc::DaemonRequest;
use pex_core::voices::{VoiceStore, build_cloned_profile};
use pex_text::bookmarks::{Bookmark, BookmarkStore};
use pex_text::ingest;
use pex_text::rules::{AppRule, PronunciationRule, RulesConfig};
use rune::{FileDialogOptions, Tx};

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
    state.paste_text.text = txt.clone();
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

// ------------------------------------------------------------- bookmarks

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn chapter_chunk_count(state: &StudioState) -> usize {
    super::reader::chapter_chunks(state).len().max(1)
}

const PASTED_SOURCE: &str = "Pasted text";

fn is_bookmarkable(source: &str) -> bool {
    source != PASTED_SOURCE
}

fn bookmark_for(state: &StudioState) -> Result<Option<Bookmark>, String> {
    if !is_bookmarkable(&state.document.source) {
        return Ok(None);
    }
    let path = BookmarkStore::path();
    match BookmarkStore::load_from(&path) {
        Ok(store) => Ok(store.get(&state.document.source).cloned()),
        Err(error) if path.exists() => Err(error.to_string()),
        Err(_) => Ok(None),
    }
}

/// Save the current source's chapter + 1-based chunk position.
pub(super) fn save_bookmark(state: &StudioState, chunk_one_based: usize) -> Result<(), String> {
    if !is_bookmarkable(&state.document.source) {
        return Ok(());
    }
    let path = BookmarkStore::path();
    let mut store = match BookmarkStore::load_from(&path) {
        Ok(store) => store,
        Err(error) if path.exists() => return Err(error.to_string()),
        Err(_) => BookmarkStore::default(),
    };
    store.upsert(Bookmark {
        source: state.document.source.clone(),
        chapter_index: state.selected_chapter,
        sentence_index: chunk_one_based.saturating_sub(1),
        updated_unix_secs: unix_now(),
    });
    store.save_to(&path).map_err(|error| error.to_string())
}

fn bookmark_resume_message(state: &StudioState, chunk: usize) -> String {
    format!(
        "Resumed {} · chapter {} · chunk {}",
        state.document.title,
        state.selected_chapter + 1,
        chunk
    )
}

/// Replace the current document and restore its saved chapter/chunk position.
pub(super) fn apply_loaded_document(state: &mut StudioState, doc: ingest::Document) -> String {
    let source = doc.source.clone();
    state.document = doc;
    state.selected_chapter = 0;
    state.active_chunk_override = None;
    match bookmark_for(state) {
        Ok(Some(bookmark)) if bookmark.chapter_index < state.document.chapters.len() => {
            state.selected_chapter = bookmark.chapter_index;
            let chunk = bookmark
                .sentence_index
                .saturating_add(1)
                .clamp(1, chapter_chunk_count(state));
            state.active_chunk_override = Some(chunk);
            bookmark_resume_message(state, chunk)
        }
        Ok(_) => format!("Loaded {source}"),
        Err(error) => format!("Loaded {source} · bookmark not restored: {error}"),
    }
}

pub fn load_document(state: &mut StudioState, tx: &mut rune::Tx) {
    let target = expand_home(state.target.text.trim());
    if target.is_empty() {
        state.message = "Enter a source path or URL, or paste text below".into();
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
            if !is_source {
                state.paste_text.text = target;
                state.load_seq = super::jobs::next_load_seq();
            }
            state.message = apply_loaded_document(state, doc);
        }
        Ok(_) => state.message = "No readable text found".into(),
        Err(err) => state.message = format!("Could not load source: {err}"),
    }
}

/// Open the native file picker and load the chosen document.
pub fn browse_document(_state: &mut StudioState, tx: &mut Tx) {
    let options = FileDialogOptions {
        title: "Open document".into(),
        ..Default::default()
    }
    .filter(
        "Documents",
        &["md", "markdown", "txt", "epub", "pdf", "html", "htm"],
    );
    tx.open_file(options, |s: &mut StudioState, result, tx| match result {
        Ok(Some(path)) => {
            s.target.text = path.display().to_string();
            load_document(s, tx);
        }
        Ok(None) => {}
        Err(error) => {
            s.message =
                format!("File dialog unavailable ({error}); type a path or drop a file here");
        }
    });
}

/// Load the multi-line paste area as a document.
pub fn load_pasted(state: &mut StudioState, _: &mut Tx) {
    let text = state.paste_text.text.clone();
    if text.trim().is_empty() {
        state.message = "Paste or type some text to read".into();
        return;
    }
    state.load_seq = super::jobs::next_load_seq();
    let doc = ingest::ingest_markdown("Pasted text", "Pasted text", &text);
    state.message = apply_loaded_document(state, doc);
}

pub fn select_chapter(state: &mut StudioState, index: usize) {
    state.selected_chapter = index;
    state.active_chunk_override = None;
    if let Ok(Some(bookmark)) = bookmark_for(state)
        && bookmark.chapter_index == index
        && index < state.document.chapters.len()
    {
        let chunk = bookmark
            .sentence_index
            .saturating_add(1)
            .clamp(1, chapter_chunk_count(state));
        state.active_chunk_override = Some(chunk);
        state.message = bookmark_resume_message(state, chunk);
    }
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
    state.target.text = text.clone();
    state.paste_text.text = text;
    state.active_chunk_override = (chunk_index > 0).then_some(chunk_index);
    state.message = if chunk_index > 0 {
        format!("Opened from Mini-Player at chunk {chunk_index}")
    } else {
        "Opened from Mini-Player".into()
    };
}

// -------------------------------------------------------------- playback

/// Play a chapter from `start_chunk` (1-based); shared by chapter Play and
/// clicking a chunk so both use the same daemon request and bookmark write.
fn speak_from_chunk(state: &mut StudioState, start_chunk: usize) {
    let Some(chapter) = state.document.chapters.get(state.selected_chapter).cloned() else {
        return;
    };
    let start = start_chunk.clamp(1, chapter_chunk_count(state));
    state.active_chunk_override = Some(start);
    state.send(DaemonRequest::Speak {
        text: chapter.text.clone(),
        model_id: None,
        voice: Some(state.config.default_voice.clone()),
        speed: Some(state.status.speed),
        app_id: Some("pex-studio".into()),
        coalesce: false,
        start_chunk: Some(start),
    });
    let saved = save_bookmark(state, start);
    let base = if start > 1 {
        format!("Playing {} from chunk {start}", chapter.title)
    } else {
        format!("Speaking {}", chapter.title)
    };
    state.message = match saved {
        Ok(()) if is_bookmarkable(&state.document.source) => format!("{base} · bookmarked"),
        Ok(()) => base,
        Err(error) => format!("{base} · bookmark not saved: {error}"),
    };
}

pub fn speak_chapter(state: &mut StudioState, _: &mut rune::Tx) {
    let start = state.active_chunk_override.unwrap_or(1);
    speak_from_chunk(state, start);
}

/// Clicking a chunk plays from there (starting speech when idle), not just seeks.
pub(super) fn play_chunk(state: &mut StudioState, one_based: usize) {
    speak_from_chunk(state, one_based);
}

// ---------------------------------------------------------------- export

fn start_export_job(
    state: &mut StudioState,
    format: &'static str,
    title: String,
    text: String,
    output: PathBuf,
) {
    if let Some(tx) = &state.job_tx {
        if tx
            .send(StudioJob::Export {
                format,
                title,
                text,
                output: Some(output.clone()),
            })
            .is_err()
        {
            state.message = "Export is unavailable (worker stopped)".into();
        } else {
            state.message = format!("Exporting to {}...", output.display());
        }
    } else {
        state.message = "Export is unavailable in this window".into();
    }
}

/// Export the selected chapter, asking for a destination first so it never
/// silently replaces an earlier file. Falls back to a unique path when no
/// native dialog is available.
pub fn export_audio(state: &mut StudioState, format: &'static str, tx: &mut Tx) {
    let Some(chapter) = state.document.chapters.get(state.selected_chapter).cloned() else {
        state.message = "There is no chapter to export".into();
        return;
    };
    if state.job_tx.is_none() {
        state.message = "Export is unavailable in this window".into();
        return;
    }
    let export_title = if state.document.title == chapter.title {
        chapter.title.clone()
    } else {
        format!("{} - {}", state.document.title, chapter.title)
    };
    let text = chapter.text.clone();
    let default_path = crate::export::suggested_output_path(&export_title, format);
    let filter_name = if format == "m4b" {
        "M4B audio"
    } else {
        "WAV audio"
    };
    let options = FileDialogOptions {
        title: format!("Export chapter as .{format}"),
        directory: default_path.parent().map(Path::to_path_buf),
        file_name: default_path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned()),
        ..Default::default()
    }
    .filter(filter_name, &[format]);
    tx.save_file(
        options,
        move |s: &mut StudioState, result, _| match result {
            Ok(Some(path)) => {
                let path = crate::export::ensure_extension(path, format);
                start_export_job(s, format, export_title.clone(), text.clone(), path);
            }
            Ok(None) => s.message = "Export cancelled".into(),
            Err(error) => {
                let path = crate::export::unique_output_path(&export_title, format);
                start_export_job(s, format, export_title.clone(), text.clone(), path.clone());
                s.message = format!(
                    "Save dialog unavailable ({error}); exporting to {}",
                    path.display()
                );
            }
        },
    );
}

pub fn export_m4b(state: &mut StudioState, tx: &mut rune::Tx) {
    export_audio(state, "m4b", tx);
}

pub fn export_wav(state: &mut StudioState, tx: &mut rune::Tx) {
    export_audio(state, "wav", tx);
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
    if config_save_blocked(state, "default model") {
        return;
    }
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
    // Shared with `pex setup`: resolves the real pex executable and uses it
    // for both Exec= and TryExec=, so the launcher works off PATH too.
    let result = (|| -> Result<PathBuf, String> {
        let pex = crate::daemon::find_pex_binary()
            .ok_or_else(|| "pex executable not found beside pex-ui or on PATH".to_string())?;
        pex_core::desktop::install_desktop_launcher(&pex).map_err(|e| e.to_string())
    })();
    state.message = match result {
        Ok(path) => format!("Installed launcher at {}", path.display()),
        Err(error) => format!("Could not install launcher: {error}"),
    };
}

/// Refuse to write a config Studio could not parse, so a corrupt-but-recoverable
/// config.toml is never silently replaced with defaults.
pub(super) fn config_save_blocked(state: &mut StudioState, what: &str) -> bool {
    if state.config_corrupt {
        state.message = format!(
            "config.toml could not be loaded; refusing to overwrite it ({what} not saved). Fix or remove the file first."
        );
        true
    } else {
        false
    }
}

/// Persist the in-memory config now, reporting failure in the status line.
/// Speed/offload use this (like model/voice changes already did) so closing
/// the window right after clicking a pill cannot silently lose the change.
fn persist_config(state: &mut StudioState, what: &str) {
    if config_save_blocked(state, what) {
        return;
    }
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
    if state.config_corrupt {
        state.message = format!(
            "Speed set to {speed}x live; not saved because config.toml could not be loaded"
        );
        return;
    }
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

pub fn cycle_dictation_inject_mode(state: &mut StudioState, _: &mut rune::Tx) {
    let next = match state.config.dictation_inject_mode {
        DictationInjectMode::Auto => DictationInjectMode::Wtype,
        DictationInjectMode::Wtype => DictationInjectMode::Clipboard,
        DictationInjectMode::Clipboard => DictationInjectMode::Ydotool,
        DictationInjectMode::Ydotool => DictationInjectMode::Xdotool,
        DictationInjectMode::Xdotool => DictationInjectMode::ClipboardOnly,
        DictationInjectMode::ClipboardOnly => DictationInjectMode::Auto,
    };
    state.config.dictation_inject_mode = next;
    state.message = format!("Dictation inject mode set to {next}");
    persist_config(state, "dictation inject mode");
}

pub fn toggle_dictation_auto_submit(state: &mut StudioState, _: &mut rune::Tx) {
    state.config.dictation_auto_submit = !state.config.dictation_auto_submit;
    let label = if state.config.dictation_auto_submit {
        "ON"
    } else {
        "OFF"
    };
    state.message = format!("Dictation auto-submit {label}");
    persist_config(state, "dictation auto-submit");
}

pub fn toggle_earcons_enabled(state: &mut StudioState, _: &mut rune::Tx) {
    state.config.earcons_enabled = !state.config.earcons_enabled;
    let label = if state.config.earcons_enabled {
        "ON"
    } else {
        "OFF"
    };
    state.message = format!("Earcons {label}");
    persist_config(state, "earcons");
}

pub fn cycle_spoken_mode(state: &mut StudioState, _: &mut rune::Tx) {
    let next = match state.config.spoken_mode {
        SpokenMode::Full => SpokenMode::Concise,
        SpokenMode::Concise => SpokenMode::Summary,
        SpokenMode::Summary => SpokenMode::Full,
    };
    state.config.spoken_mode = next;
    state.message = format!("Agent reply mode set to {next}");
    persist_config(state, "spoken mode");
}

pub fn toggle_dictation_voice_commands(state: &mut StudioState, _: &mut rune::Tx) {
    state.config.dictation_voice_commands = !state.config.dictation_voice_commands;
    let label = if state.config.dictation_voice_commands {
        "ON"
    } else {
        "OFF"
    };
    state.message = format!("Dictation voice commands {label}");
    persist_config(state, "dictation voice commands");
}

pub fn toggle_dictation_strip_fillers(state: &mut StudioState, _: &mut rune::Tx) {
    state.config.dictation_strip_fillers = !state.config.dictation_strip_fillers;
    let label = if state.config.dictation_strip_fillers {
        "ON"
    } else {
        "OFF"
    };
    state.message = format!("Dictation filler stripping {label}");
    persist_config(state, "dictation filler stripping");
}

pub fn toggle_agent_announce_prefix(state: &mut StudioState, _: &mut rune::Tx) {
    state.config.agent_announce_prefix = !state.config.agent_announce_prefix;
    let label = if state.config.agent_announce_prefix {
        "ON"
    } else {
        "OFF"
    };
    state.message = format!("Agent announce prefix {label}");
    persist_config(state, "agent announce prefix");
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
        if tx.send(StudioJob::Uninstall(id.to_string())).is_err() {
            state.message = "Delete is unavailable (worker stopped)".into();
        } else {
            state.message = format!("Removing {id}...");
        }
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
    let config_result: Result<(), String> = if state.config_corrupt {
        Err("config.toml could not be loaded; left unchanged".into())
    } else {
        state
            .config
            .save_to(&PexConfig::config_path())
            .map_err(|error| error.to_string())
    };
    let rules_result: Result<(), String> = if state.rules_corrupt {
        Err("rules.toml could not be loaded; left unchanged".into())
    } else {
        state
            .rules
            .save_to(&RulesConfig::path())
            .map_err(|error| error.to_string())
    };
    state.message = match (config_result, rules_result) {
        (Ok(()), Ok(())) => "Saved config.toml and rules.toml".into(),
        (Ok(()), Err(e)) => format!("Saved config.toml; rules save failed: {e}"),
        (Err(e), Ok(())) => format!("Saved rules.toml; config not saved: {e}"),
        (Err(a), Err(b)) => format!("Save failed: config: {a}; rules: {b}"),
    };
}

// --------------------------------------------------------------- rule edits

pub fn add_pronunciation(state: &mut StudioState, _: &mut rune::Tx) {
    let pattern = state.rule_pattern.text.trim().to_string();
    let replacement = state.rule_replacement.text.trim().to_string();
    if pattern.is_empty() {
        state.message = "Enter a word or phrase to pronounce".into();
        return;
    }
    if replacement.is_empty() {
        state.message = "Enter how it should be spoken".into();
        return;
    }
    state.rules.pronunciations.push(PronunciationRule {
        pattern: pattern.clone(),
        replacement,
        is_regex: false,
        case_sensitive: false,
    });
    state.rule_pattern.text.clear();
    state.rule_replacement.text.clear();
    state.message = format!("Added '{pattern}' — Save Config to persist it");
}

pub fn remove_pronunciation(state: &mut StudioState, index: usize) {
    if index < state.rules.pronunciations.len() {
        let removed = state.rules.pronunciations.remove(index);
        state.message = format!("Removed '{}' — Save Config to persist it", removed.pattern);
    }
}

pub fn add_app_rule(state: &mut StudioState, _: &mut rune::Tx) {
    let app_id = state.rule_app_id.text.trim().to_string();
    if app_id.is_empty() {
        state.message = "Enter an app name or app id fragment".into();
        return;
    }
    let optional = |text: &str| {
        let trimmed = text.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    };
    let model_id = optional(&state.rule_model.text);
    let voice = optional(&state.rule_voice.text);
    state.rules.app_rules.push(AppRule {
        app_id_contains: app_id.clone(),
        model_id,
        voice,
        speed: None,
        code_block_mode: None,
        strip_markdown: None,
        inject_mode: None,
        paste_shortcut: None,
        auto_submit: None,
        trailing_space: None,
        spoken_mode: None,
    });
    state.rule_app_id.text.clear();
    state.rule_model.text.clear();
    state.rule_voice.text.clear();
    state.message = format!("Added app rule for '{app_id}' — Save Config to persist it");
}

pub fn remove_app_rule(state: &mut StudioState, index: usize) {
    if index < state.rules.app_rules.len() {
        let removed = state.rules.app_rules.remove(index);
        state.message = format!(
            "Removed app rule for '{}' — Save Config to persist it",
            removed.app_id_contains
        );
    }
}

// ------------------------------------------------------------- clone edits

pub fn browse_voice_sample(_state: &mut StudioState, tx: &mut rune::Tx) {
    let options = FileDialogOptions {
        title: "Choose reference audio".into(),
        ..Default::default()
    }
    .filter("Audio", &["wav", "mp3", "flac", "ogg", "m4a"]);
    tx.open_file(options, |s: &mut StudioState, result, _| match result {
        Ok(Some(path)) => s.new_voice_ref.text = path.display().to_string(),
        Ok(None) => {}
        Err(error) => s.message = format!("File dialog unavailable: {error}"),
    });
}

pub fn cycle_new_voice_engine(state: &mut StudioState, _: &mut rune::Tx) {
    state.new_voice_engine = match state.new_voice_engine {
        EngineKind::F5Tts => EngineKind::Chatterbox,
        EngineKind::Chatterbox => EngineKind::Qwen3Tts,
        _ => EngineKind::F5Tts,
    };
}

pub fn add_cloned_voice(state: &mut StudioState, _: &mut rune::Tx) {
    let reference_audio = expand_home(state.new_voice_ref.text.trim());
    let mut store = match VoiceStore::load_or_default() {
        Ok(store) => store,
        Err(error) => {
            state.message =
                format!("voices.json could not be loaded ({error}); refusing to overwrite it");
            return;
        }
    };
    let profile = match build_cloned_profile(
        &store,
        &state.new_voice_name.text,
        Path::new(&reference_audio),
        Some(state.new_voice_transcript.text.clone()),
        state.new_voice_engine,
        unix_now(),
    ) {
        Ok(profile) => profile,
        Err(error) => {
            state.message = error.to_string();
            return;
        }
    };
    let name = profile.name.clone();
    store.upsert(profile);
    match store.save_to(&VoiceStore::path()) {
        Ok(()) => {
            state.cloned_voices = store.voices;
            state.new_voice_name.text.clear();
            state.new_voice_ref.text.clear();
            state.new_voice_transcript.text.clear();
            state.message = match state.new_voice_engine.worker_slug() {
                Some(slug) if !PexConfig::venvs_dir().join(slug).exists() => format!(
                    "Saved cloned voice '{name}' — run `pex models setup-worker {slug}` before speaking"
                ),
                _ => format!("Saved cloned voice '{name}'"),
            };
        }
        Err(error) => state.message = format!("Could not save voices.json: {error}"),
    }
}

pub fn confirm_remove_voice(state: &mut StudioState, id: &str) {
    state.confirm_remove_voice = Some(id.to_string());
    state.message = format!("Remove cloned voice '{id}'? Click Confirm remove.");
}

pub fn cancel_remove_voice(state: &mut StudioState, _: &mut rune::Tx) {
    state.confirm_remove_voice = None;
    state.message = "Remove cancelled".into();
}

/// Whether deleting a cloned voice should reset `default_voice` for `model`.
/// Matches `voices::cloned_owns_selection`: a clone sharing a curated id (like
/// `"default"`) only owns the selection on its own engine.
fn should_reset_default_voice(
    default_voice: &str,
    removed_id: &str,
    removed_engine: Option<EngineKind>,
    model: &pex_core::catalog::ModelSpec,
) -> bool {
    default_voice == removed_id
        && (!model.voices.iter().any(|voice| voice == removed_id)
            || removed_engine == Some(model.engine))
}

pub fn remove_cloned_voice(state: &mut StudioState, id: &str) {
    state.confirm_remove_voice = None;
    let mut store = match VoiceStore::load_or_default() {
        Ok(store) => store,
        Err(error) => {
            state.message =
                format!("voices.json could not be loaded ({error}); refusing to overwrite it");
            return;
        }
    };
    let removed_engine = store
        .voices
        .iter()
        .find(|voice| voice.id == id)
        .map(|voice| voice.engine);
    if !store.remove(id) {
        state.message = format!("Cloned voice '{id}' was not found");
        return;
    }
    match store.save_to(&VoiceStore::path()) {
        Ok(()) => {
            state.cloned_voices = store.voices;
            if !state.config_corrupt
                && let Some(model) = cached_catalog()
                    .iter()
                    .find(|model| model.id == state.config.default_model)
                && should_reset_default_voice(
                    &state.config.default_voice,
                    id,
                    removed_engine,
                    model,
                )
                && let Some(first) = model.voices.first()
            {
                state.config.default_voice = first.clone();
                if let Err(error) = state.config.save_to(&PexConfig::config_path()) {
                    state.message = format!(
                        "Removed cloned voice '{id}'; could not update default voice: {error}"
                    );
                    return;
                }
            }
            state.message = format!("Removed cloned voice '{id}'");
        }
        Err(error) => state.message = format!("Could not save voices.json: {error}"),
    }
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
    fn loaded_document_restores_saved_chapter_and_chunk() {
        let _lock = crate::studio::BOOKMARKS_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _guard = super::super::reader::tests::BookmarksGuard::new();
        let markdown = "# One\n\nFirst paragraph.\n\nSecond paragraph.\n\n# Two\n\nThird paragraph.\n\nFourth paragraph.\n";
        let document = ingest::ingest_markdown("Book", "restore-test.md", markdown);
        let mut first = StudioState::with_config(PexConfig::default());
        first.document = document.clone();
        first.selected_chapter = 1;
        save_bookmark(&first, 2).expect("bookmark saved");

        let mut reopened = StudioState::with_config(PexConfig::default());
        let message = apply_loaded_document(&mut reopened, document);
        assert_eq!(reopened.selected_chapter, 1);
        assert_eq!(reopened.active_chunk_override, Some(2));
        assert!(message.contains("Resumed"), "{message}");
    }

    #[test]
    fn corrupt_config_blocks_studio_from_overwriting_it() {
        let mut state = StudioState::with_config(PexConfig::default());
        state.config_corrupt = true;
        assert!(config_save_blocked(&mut state, "default model"));
        assert!(
            state.message.contains("refusing to overwrite"),
            "{}",
            state.message
        );
        // The action path also refuses before touching the config.
        state.message.clear();
        set_default_model(&mut state, "piper-en-us-lessac");
        assert!(!state.message.is_empty());
        assert_eq!(state.config.default_model, "kokoro-82m-int8");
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

    #[test]
    fn remove_cloned_voice_respects_curated_voice_id_collision() {
        let piper = cached_catalog()
            .iter()
            .find(|m| m.id == "piper-en-us-lessac")
            .unwrap();
        let f5 = cached_catalog()
            .iter()
            .find(|m| m.id == "f5-tts-fp16")
            .unwrap();
        // Deleting an F5 clone named "default" must not reset Piper's curated "default".
        assert!(!should_reset_default_voice(
            "default",
            "default",
            Some(EngineKind::F5Tts),
            piper
        ));
        // Deleting an F5 clone while F5 is selected does reset.
        assert!(should_reset_default_voice(
            "my-clone",
            "my-clone",
            Some(EngineKind::F5Tts),
            f5
        ));
    }

    #[test]
    fn remove_model_reports_stopped_worker() {
        let (tx, rx) = std::sync::mpsc::channel();
        drop(rx);
        let mut state = StudioState::with_config(PexConfig::default());
        state.job_tx = Some(tx);
        state.confirm_remove = Some("kokoro-82m-int8".into());
        remove_model(&mut state, "kokoro-82m-int8");
        assert!(state.confirm_remove.is_none());
        assert!(
            state.message.contains("worker stopped"),
            "{}",
            state.message
        );
    }
}
