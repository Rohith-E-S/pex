//! Boot the mini-player: as a desktop overlay, or as a plain debug window.

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use pex_core::ipc::{DaemonRequest, DaemonResponse};
use rune::{
    Align, App, DisplayTarget, OverlayInput, OverlayLevel, OverlayOptions, OverlayPlacement,
    OverlaySpec, RendererKind, RunOptions, ScreenEdge, WindowOptions, WindowSpec,
};

use crate::capture::capture_selected_text;
use crate::daemon::{send_sync_request, start_daemon_if_needed};
use crate::player::{MINI_SIZE, UiState, app_spec, view};

/// Debug window used by `--snap`, `--tree`, and other rune flags.
pub fn run_headless(socket: PathBuf, loading_model: Option<String>, args: Vec<String>) {
    rune::run_windows_with_args(RunOptions::default(), args, move |_| {
        let mut init_state = UiState {
            loading_model: loading_model.clone(),
            socket: socket.clone(),
            ..Default::default()
        };
        if loading_model.is_some() {
            init_state.status.model_state = "loading".into();
        }
        let app = App::new(app_spec()).init(move || init_state);
        vec![
            WindowSpec::from_app("pex-mini-player", app).options(WindowOptions {
                transparent: true,
                ..Default::default()
            }),
        ]
    });
}

/// Bottom-edge overlay pill with background status polling.
pub fn run_overlay(socket: PathBuf, loading_model: Option<String>, args: Vec<String>) {
    start_daemon_if_needed(&socket);
    let socket_for_poll = socket.clone();
    let socket_for_actions = socket;

    rune::run_windows_with_args(RunOptions { accessory: true }, args, move |_| {
        let (action_tx, action_rx) = mpsc::channel::<DaemonRequest>();
        let (read_sel_tx, read_sel_rx) = mpsc::channel::<()>();
        let (quit_tx, quit_rx) = mpsc::channel::<()>();
        let mut init_state = UiState {
            loading_model: loading_model.clone(),
            action_tx: Some(action_tx),
            read_sel_tx: Some(read_sel_tx),
            quit_tx: Some(quit_tx),
            socket: socket_for_poll.clone(),
            ..Default::default()
        };
        if loading_model.is_some() {
            init_state.status.model_state = "loading".into();
        }

        let mut app = App::new(app_spec()).windowless();
        let pill = app.overlay(
            OverlaySpec::new("Pex Mini-Player", MINI_SIZE, view)
                .options(OverlayOptions {
                    display: DisplayTarget::Primary,
                    placement: Some(OverlayPlacement::Edge {
                        edge: ScreenEdge::Bottom,
                        margin: 24.0,
                        align: Align::Center,
                        inset: 0.0,
                    }),
                    level: OverlayLevel::AboveOverlays,
                    keys: rune::KeyPolicy::None,
                    input: OverlayInput::Regions,
                    ..Default::default()
                })
                .renderer(RendererKind::Cpu),
            init_state,
        );
        pill.show();

        let pill_quit = pill.clone();
        let app_quit = app.handle();
        std::thread::spawn(move || {
            if quit_rx.recv().is_ok() {
                pill_quit.hide();
                app_quit.quit();
            }
        });

        let pill_actions = pill.clone();
        std::thread::spawn(move || {
            while let Ok(req) = action_rx.recv() {
                match send_sync_request(&socket_for_actions, &req) {
                    Ok(DaemonResponse::Error { message }) => {
                        pill_actions.update(move |s, _| s.error = Some(message));
                    }
                    Err(err) => {
                        pill_actions.update(move |s, _| s.error = Some(err));
                    }
                    Ok(_) => {}
                }
            }
        });

        let pill_read = pill.clone();
        let socket_for_read = socket_for_poll.clone();
        std::thread::spawn(move || {
            while read_sel_rx.recv().is_ok() {
                match capture_selected_text() {
                    Ok(Some((text, app_id))) => {
                        let req = DaemonRequest::Speak {
                            text,
                            model_id: None,
                            voice: None,
                            speed: None,
                            app_id,
                            coalesce: false,
                        };
                        match send_sync_request(&socket_for_read, &req) {
                            Ok(DaemonResponse::Error { message }) => {
                                pill_read.update(move |s, _| {
                                    s.loading_model = None;
                                    s.error = Some(message);
                                });
                            }
                            Err(err) => {
                                pill_read.update(move |s, _| {
                                    s.loading_model = None;
                                    s.error = Some(err);
                                });
                            }
                            Ok(DaemonResponse::Ok { .. }) => {
                                pill_read.update(|s, _| {
                                    if s.loading_model.as_deref() == Some("selection") {
                                        s.loading_model = Some("model".into());
                                    }
                                });
                            }
                            Ok(_) => {}
                        }
                    }
                    Ok(None) => {
                        pill_read.update(|s, _| {
                            s.loading_model = None;
                            s.error = Some("No highlighted text or clipboard found".into());
                        });
                    }
                    Err(err) => {
                        pill_read.update(move |s, _| {
                            s.loading_model = None;
                            s.error = Some(err);
                        });
                    }
                }
            }
        });

        let pill_poll = pill.clone();
        std::thread::spawn(move || {
            loop {
                match send_sync_request(&socket_for_poll, &DaemonRequest::Status) {
                    Ok(DaemonResponse::Status(status)) => {
                        pill_poll.update(move |s, _| {
                            s.status = status;
                            if s.status.model_state == "loading"
                                || s.status.playback_state.eq_ignore_ascii_case("playing")
                            {
                                s.error = None;
                            }
                            if s.status.loaded_model.is_some()
                                || (s.loading_model.as_deref() != Some("selection")
                                    && s.status.model_state == "unloaded")
                            {
                                s.loading_model = None;
                            }
                        });
                    }
                    Ok(DaemonResponse::Error { message }) => {
                        pill_poll.update(move |s, _| s.error = Some(message));
                    }
                    Ok(DaemonResponse::Ok { .. }) => {}
                    Err(_) => {
                        // Daemon not up yet or shut down; keep last status until connected.
                    }
                }
                std::thread::sleep(Duration::from_millis(250));
            }
        });

        vec![
            WindowSpec::from_app("pex-mini-player", app).options(WindowOptions {
                transparent: true,
                ..Default::default()
            }),
        ]
    });
}
