//! Background work for Studio: model downloads and chapter export.

use std::sync::mpsc::Receiver;

use pex_core::catalog::{curated_catalog, fallback_default_model};
use pex_core::config::PexConfig;
use pex_core::download::uninstall_model;
use pex_core::ipc::DaemonRequest;
use rune::AppHandle;

use crate::export::export_chapter;

use super::StudioState;

#[derive(Clone, Debug)]
pub enum StudioJob {
    Install(String),
    Uninstall(String),
    Export {
        format: &'static str,
        title: String,
        text: String,
    },
}

/// Drain queued jobs, reporting progress back into the Studio window.
pub fn spawn_worker(jobs: Receiver<StudioJob>, handle: AppHandle<StudioState>) {
    std::thread::spawn(move || {
        while let Ok(job) = jobs.recv() {
            match job {
                StudioJob::Install(id) => {
                    let started = id.clone();
                    handle.update(move |s, _| s.message = format!("Installing {started}..."));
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
                            .block_on(pex_core::download::install_model(
                                &spec,
                                &PexConfig::models_dir(),
                            ))
                            .map_err(|error| error.to_string())
                    })
                    .join()
                    .unwrap_or_else(|_| Err("model installer panicked".into()));
                    let message = match result {
                        Ok(()) => format!("Installed {id}"),
                        Err(error) => format!("Could not install {id}: {error}"),
                    };
                    handle.update(move |s, _| s.message = message);
                }
                StudioJob::Uninstall(id) => {
                    let started = id.clone();
                    handle.update(move |s, _| s.message = format!("Removing {started}..."));
                    let remove_id = id.clone();
                    let result = std::thread::spawn(move || {
                        let spec = curated_catalog()
                            .into_iter()
                            .find(|model| model.id == remove_id)
                            .ok_or_else(|| "Unknown model".to_string())?;
                        uninstall_model(&spec, &PexConfig::models_dir())
                            .map_err(|error| error.to_string())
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
                                        Ok(()) => {
                                            s.message =
                                                format!("Removed {id}; default is now {}", next.id)
                                        }
                                        Err(error) => {
                                            s.message = format!(
                                                "Removed {id}; could not save new default: {error}"
                                            )
                                        }
                                    }
                                }
                                None => {
                                    s.message = format!(
                                        "Removed {id}; no models installed — install one below"
                                    );
                                }
                            }
                        }
                        let _ = tx;
                    });
                }
                StudioJob::Export {
                    format,
                    title,
                    text,
                } => {
                    let message = match export_chapter(&title, &text, format) {
                        Ok(path) => format!("Saved {}", path.display()),
                        Err(error) => format!("Export failed: {error}"),
                    };
                    handle.update(move |s, _| s.message = message);
                }
            }
        }
    });
}
