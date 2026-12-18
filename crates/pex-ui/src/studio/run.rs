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
            ..Default::default()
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
            ..Default::default()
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
                            if s.status == *status {
                                return false;
                            }
                            s.status = *status;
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
            loop {
                if let Ok(DaemonResponse::Status(status)) =
                    send_sync_request(&socket_for_poll, &DaemonRequest::Status)
                {
                    poll_handle.update_if(move |s, tx| {
                        if s.status == *status {
                            return false;
                        }
                        s.status = *status;
                        tx.animated();
                        true
                    });
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        });

        vec![WindowSpec::from_app("Pex Studio", app)]
    });
}
