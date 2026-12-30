//! Boot the Studio window, wiring daemon actions, background jobs, and status polling.

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use pex_core::ipc::{DaemonRequest, DaemonResponse};
use rune::{App, RunOptions, WindowSpec};

use crate::daemon::{send_sync_request, start_daemon_if_needed};

use super::jobs::{StudioJob, spawn_worker};
use super::{StudioState, studio_spec};

/// Plain debug window used by rune's `--snap`/`--tree` flags.
pub fn run_headless(socket: PathBuf, args: Vec<String>) {
    rune::run_windows_with_args(RunOptions::default(), args, move |_| {
        let (action_tx, action_rx) = mpsc::channel::<DaemonRequest>();
        let init_state = StudioState {
            action_tx: Some(action_tx),
            ..StudioState::load()
        };
        let app = App::new(studio_spec()).init(move || init_state);
        let actions_socket = socket.clone();
        std::thread::spawn(move || {
            while let Ok(req) = action_rx.recv() {
                let _ = send_sync_request(&actions_socket, &req);
            }
        });
        vec![WindowSpec::from_app("Pex Studio", app)]
    });
}

/// Interactive Studio: actions, install/export jobs, and a 2 Hz status poll.
pub fn run(socket: PathBuf, args: Vec<String>) {
    start_daemon_if_needed(&socket);
    let socket_for_poll = socket.clone();
    let socket_for_actions = socket.clone();
    rune::run_windows_with_args(RunOptions::default(), args, move |_| {
        let (action_tx, action_rx) = mpsc::channel::<DaemonRequest>();
        let (job_tx, job_rx) = mpsc::channel::<StudioJob>();
        let mut init_state = StudioState {
            action_tx: Some(action_tx),
            job_tx: Some(job_tx),
            ..StudioState::load()
        };
        super::actions::apply_studio_handoff(&mut init_state);
        let app = App::new(studio_spec()).init(move || init_state);
        let handle = app.handle();

        spawn_worker(job_rx, handle.clone());

        std::thread::spawn(move || {
            while let Ok(req) = action_rx.recv() {
                match send_sync_request(&socket_for_actions, &req) {
                    Ok(DaemonResponse::Error { message }) => {
                        handle.update_if(move |s, tx| {
                            if s.message == message {
                                return false;
                            }
                            s.message = message;
                            tx.animated();
                            true
                        });
                    }
                    Ok(DaemonResponse::Ok { message }) => {
                        handle.update_if(move |s, tx| {
                            if s.message == message {
                                return false;
                            }
                            s.message = message;
                            tx.animated();
                            true
                        });
                    }
                    Ok(DaemonResponse::Status(status)) => {
                        handle.update_if(move |s, tx| {
                            let speed_valid = status.speed.is_finite() && status.speed > 0.0;
                            let speed_changed = speed_valid
                                && (s.config.default_speed - status.speed).abs() > f32::EPSILON;
                            if s.status == *status && !speed_changed {
                                return false;
                            }
                            s.status = *status;
                            if speed_valid {
                                s.config.default_speed = s.status.speed;
                            }
                            tx.animated();
                            true
                        });
                    }
                    Ok(DaemonResponse::Transcript { text, .. }) => {
                        handle.update(move |s, tx| {
                            s.message = text;
                            tx.animated();
                        });
                    }
                    Ok(DaemonResponse::DictationResult {
                        text,
                        target_app,
                        method,
                        submitted,
                        fallback_clipboard_only,
                        ..
                    }) => {
                        let message = if text.trim().is_empty() {
                            "No speech captured".to_string()
                        } else if fallback_clipboard_only {
                            format!("Copied to clipboard ({method} fallback)")
                        } else {
                            let suffix = if submitted { " + Enter" } else { "" };
                            match target_app.as_deref().filter(|a| !a.trim().is_empty()) {
                                Some(app) => format!("Inserted into {app} via {method}{suffix}"),
                                None => format!("Inserted via {method}{suffix}"),
                            }
                        };
                        handle.update_if(move |s, tx| {
                            if s.message == message {
                                return false;
                            }
                            s.message = message;
                            tx.animated();
                            true
                        });
                    }
                    Err(err) => {
                        let message = format!("Daemon unavailable: {err}");
                        handle.update_if(move |s, tx| {
                            if s.message == message {
                                return false;
                            }
                            s.message = message;
                            tx.animated();
                            true
                        });
                    }
                }
            }
        });

        let poll_handle = app.handle();
        std::thread::spawn(move || {
            // Consecutive poll failures: a dead daemon must not leave stale
            // status on screen when no action happens to surface the error.
            const UNREACHABLE_PREFIX: &str = "Daemon unavailable";
            let mut failures = 0u32;
            loop {
                match send_sync_request(&socket_for_poll, &DaemonRequest::Status) {
                    Ok(DaemonResponse::Status(status)) => {
                        failures = 0;
                        poll_handle.update_if(move |s, tx| {
                            let recovered = s.message.starts_with(UNREACHABLE_PREFIX);
                            let speed_valid = status.speed.is_finite() && status.speed > 0.0;
                            let speed_changed = speed_valid
                                && (s.config.default_speed - status.speed).abs() > f32::EPSILON;
                            if s.status == *status && !recovered && !speed_changed {
                                return false;
                            }
                            s.status = *status;
                            if speed_valid {
                                s.config.default_speed = s.status.speed;
                            }
                            if recovered {
                                s.message = "Ready".into();
                            }
                            tx.animated();
                            true
                        });
                    }
                    _ => {
                        failures += 1;
                        if failures >= 3 {
                            poll_handle.update_if(move |s, tx| {
                                if s.message.starts_with(UNREACHABLE_PREFIX) {
                                    return false;
                                }
                                s.message =
                                    "Daemon unavailable \u{2014} is `pex daemon` running?".into();
                                tx.animated();
                                true
                            });
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        });

        vec![WindowSpec::from_app("Pex Studio", app)]
    });
}
