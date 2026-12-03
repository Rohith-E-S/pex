//! Background work for Studio: model downloads, chapter export, voice previews.

use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;

use pex_core::catalog::{curated_catalog, fallback_default_model};
use pex_core::config::PexConfig;
use pex_core::download::uninstall_model;
use pex_core::ipc::DaemonRequest;
use pex_core::jobs::{CancelToken, global};
use rune::AppHandle;

use crate::export::{ExportProgress, SynthSettings, export_chapter_with_progress, run_pex_synth};

use super::StudioState;

const PREVIEW_TEXT: &str =
    "Hello, this is a preview of the selected voice. The quick brown fox jumps over the lazy dog.";

#[derive(Clone)]
pub enum StudioJob {
    Install {
        id: String,
        job_id: String,
        cancel: CancelToken,
    },
    Uninstall(String),
    Export {
        job_id: String,
        cancel: CancelToken,
        format: &'static str,
        title: String,
        text: String,
        settings: SynthSettings,
    },
    Preview {
        job_id: String,
        cancel: CancelToken,
        model_id: String,
        voice: String,
        speed: f32,
    },
}

/// Drain queued jobs, reporting progress back into the Studio window.
pub fn spawn_worker(jobs: Receiver<StudioJob>, handle: AppHandle<StudioState>) {
    std::thread::spawn(move || {
        while let Ok(job) = jobs.recv() {
            match job {
                StudioJob::Install { id, job_id, cancel } => {
                    install_model(id, job_id, cancel, &handle)
                }
                StudioJob::Uninstall(id) => remove_model(id, &handle),
                StudioJob::Export {
                    job_id,
                    cancel,
                    format,
                    title,
                    text,
                    settings,
                } => export_chapter(job_id, cancel, format, title, text, settings, &handle),
                StudioJob::Preview {
                    job_id,
                    cancel,
                    model_id,
                    voice,
                    speed,
                } => preview_voice(job_id, cancel, model_id, voice, speed, &handle),
            }
        }
    });
}

fn install_model(id: String, job_id: String, token: CancelToken, handle: &AppHandle<StudioState>) {
    let progress_handle = handle.clone();
    let progress_id = job_id.clone();
    let install_id = id.clone();
    let result = std::thread::spawn(move || {
        let spec = curated_catalog()
            .into_iter()
            .find(|model| model.id == install_id)
            .ok_or_else(|| "Unknown model".to_string())?;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|error| error.to_string())?;
        runtime
            .block_on(pex_core::download::install_model_with_progress(
                &spec,
                &PexConfig::models_dir(),
                &token,
                |progress| {
                    let progress = progress.clone();
                    let progress_id = progress_id.clone();
                    progress_handle
                        .update(move |s, _| s.job_download_progress(&progress_id, &progress));
                },
            ))
            .map_err(|error| error.to_string())
    })
    .join()
    .unwrap_or_else(|_| Err("model installer panicked".into()));

    global().finish(&job_id);
    let message = match result {
        Ok(()) => format!("Installed {id}"),
        Err(error) if error == pex_core::PexError::Cancelled.to_string() => {
            format!("Cancelled install of {id}")
        }
        Err(error) => format!("Could not install {id}: {error}"),
    };
    let finished_id = job_id.clone();
    handle.update(move |s, _| {
        s.job_finished(&finished_id);
        s.message = message;
    });
}

fn remove_model(id: String, handle: &AppHandle<StudioState>) {
    let started = id.clone();
    handle.update(move |s, _| s.message = format!("Removing {started}..."));
    let remove_id = id.clone();
    let result = std::thread::spawn(move || {
        let spec = curated_catalog()
            .into_iter()
            .find(|model| model.id == remove_id)
            .ok_or_else(|| "Unknown model".to_string())?;
        uninstall_model(&spec, &PexConfig::models_dir()).map_err(|error| error.to_string())
    })
    .join()
    .unwrap_or_else(|_| Err("model removal panicked".into()));
    handle.update(move |s, tx| {
        match result {
            Err(error) => {
                s.message = format!("Could not remove {id}: {error}");
                return;
            }
            Ok(()) => {
                s.message = format!("Removed {id}");
            }
        }
        // Free a worker that still holds the deleted model.
        if s.status.loaded_model.as_deref() == Some(id.as_str()) {
            s.send(DaemonRequest::UnloadModel);
        }
        // Keep exactly one default: move it to an installed model.
        if s.config.default_model == id {
            match fallback_default_model(&PexConfig::models_dir(), &id) {
                Some(next) => {
                    s.config.default_model = next.id.clone();
                    match s.config.save_to(&PexConfig::config_path()) {
                        Ok(()) => s.message = format!("Removed {id}; default is now {}", next.id),
                        Err(error) => {
                            s.message = format!("Removed {id}; could not save new default: {error}")
                        }
                    }
                }
                None => {
                    s.message = format!("Removed {id}; no models installed — install one below");
                }
            }
        }
        let _ = tx;
    });
}

fn export_chapter(
    job_id: String,
    token: CancelToken,
    format: &'static str,
    title: String,
    text: String,
    settings: SynthSettings,
    handle: &AppHandle<StudioState>,
) {
    let progress_handle = handle.clone();
    let progress_id = job_id.clone();
    let result = std::thread::spawn(move || {
        export_chapter_with_progress(&title, &text, format, &settings, &token, |progress| {
            let ExportProgress { elapsed_secs } = progress;
            let progress_id = progress_id.clone();
            progress_handle.update(move |s, _| s.job_export_progress(&progress_id, elapsed_secs));
        })
        .map_err(|error| error.to_string())
    })
    .join()
    .unwrap_or_else(|_| Err("export worker panicked".into()));

    global().finish(&job_id);
    let message = match result {
        Ok(path) => format!("Saved {}", path.display()),
        Err(error) if error == "Export cancelled" => "Export cancelled".into(),
        Err(error) => format!("Export failed: {error}"),
    };
    let finished_id = job_id.clone();
    handle.update(move |s, _| {
        s.job_finished(&finished_id);
        s.message = message;
    });
}

fn preview_voice(
    job_id: String,
    token: CancelToken,
    model_id: String,
    voice: String,
    speed: f32,
    handle: &AppHandle<StudioState>,
) {
    let cache = preview_cache_path(&model_id, &voice);
    let settings = SynthSettings {
        model_id: Some(model_id),
        voice: Some(voice.clone()),
        speed: Some(speed),
    };
    let progress_handle = handle.clone();
    let progress_id = job_id.clone();
    let result = std::thread::spawn(move || -> Result<String, String> {
        if token.is_cancelled() {
            return Err("Cancelled".into());
        }
        if cache.is_file() && play_cached(&cache, &token).is_ok() {
            return Ok("Played cached preview".into());
        }
        // A corrupt cache entry should not wedge future previews.
        let _ = std::fs::remove_file(&cache);
        if token.is_cancelled() {
            return Err("Cancelled".into());
        }

        let partial = cache.with_extension("part.wav");
        let synth = run_pex_synth(PREVIEW_TEXT, &partial, &settings, &token, |progress| {
            let progress_id = progress_id.clone();
            progress_handle
                .update(move |s, _| s.job_export_progress(&progress_id, progress.elapsed_secs));
        });
        let rendered = synth?;
        if token.is_cancelled() {
            let _ = std::fs::remove_file(&rendered);
            return Err("Cancelled".into());
        }
        if let Some(parent) = cache.parent() {
            std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        std::fs::rename(&rendered, &cache).map_err(|error| error.to_string())?;
        play_cached(&cache, &token)?;
        Ok("Played preview".into())
    })
    .join()
    .unwrap_or_else(|_| Err("preview worker panicked".into()));

    global().finish(&job_id);
    let message = match result {
        Ok(detail) => format!("{detail} · {voice}"),
        Err(error) if error == "Cancelled" => format!("Cancelled preview of {voice}"),
        Err(error) => format!("Preview failed: {error}"),
    };
    let finished_id = job_id.clone();
    handle.update(move |s, _| {
        s.job_finished(&finished_id);
        s.message = message;
    });
}

pub(super) fn preview_cache_path(model_id: &str, voice: &str) -> PathBuf {
    PexConfig::voice_previews_dir().join(format!("{}_{}.wav", sanitize(model_id), sanitize(voice)))
}

fn sanitize(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

/// Play a cached preview on the default output device, bypassing the daemon so
/// the idle-unload lease is never touched.
fn play_cached(path: &Path, token: &CancelToken) -> Result<(), String> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| error.to_string())?;
    runtime
        .block_on(pex_audio::play_wav_file_cancellable(path, || {
            token.is_cancelled()
        }))
        .map_err(|error| error.to_string())
}
