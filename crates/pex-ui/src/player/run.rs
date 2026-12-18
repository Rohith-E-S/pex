//! Boot the mini-player: as a desktop overlay, or as a plain debug window.
//!
//! Overlay behaviour, and what this `rune` rev (675da8c) supports natively:
//!
//! - Wayland `zwlr_layer_shell_v1` **is** supported: `ConfiguredOverlay::wayland_layer`,
//!   `exclusive_zone` and `span_edge` configure a real layer surface (no XWayland/toplevel
//!   fallback needed on Hyprland, Sway, KDE, ...). We sit on `WaylandLayer::Overlay` so the pill
//!   stays above fullscreen windows, with `ExclusiveZone::None` so it reserves no space and stays
//!   clear of bars/docks, and `span_edge(false)` so it keeps the pill's own width.
//! - `KeyPolicy::None` + `OverlayInput::Regions`: showing or clicking the pill never takes
//!   keyboard focus from the user's app; only elements marked `.hit()` receive pointer input.
//!   Shortcuts therefore ride on `AppSpec::on_key` / `UiState::on_key`, which the debug window
//!   (`--snap`, `--tree`, ...) and headless tests deliver; the overlay surface itself would only
//!   see keys after an explicit `OverlayHandle::request_keys`, which this app never calls.
//! - `RunOptions { accessory: true }` keeps macOS from activating the app at launch (ignored on
//!   Linux).

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use pex_core::ipc::{DaemonPhase, DaemonRequest, DaemonResponse};
use rune::{
    Align, App, DisplayTarget, ExclusiveZone, OverlayInput, OverlayLevel, OverlayOptions,
    OverlayPlacement, OverlaySpec, RendererKind, RunOptions, ScreenEdge, WaylandLayer,
    WindowOptions, WindowSpec,
};

use crate::capture::capture_selected_text;
use crate::daemon::{send_sync_request, start_daemon_if_needed};
use crate::player::{MINI_SIZE, UiState, app_spec, on_key, view};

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
            init_state.status.phase = DaemonPhase::LoadingModel;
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
    // Start the daemon off the boot path so the overlay is on screen immediately.
    let socket_for_daemon = socket.clone();
    std::thread::spawn(move || start_daemon_if_needed(&socket_for_daemon));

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
            init_state.status.phase = DaemonPhase::LoadingModel;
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
                .renderer(RendererKind::Cpu)
                .wayland_layer(WaylandLayer::Overlay)
                .exclusive_zone(ExclusiveZone::None)
                .span_edge(false)
                .on_key(on_key),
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
                        pill_actions.update(move |s, tx| {
                            s.error = Some(message);
                            tx.animated();
                        });
                    }
                    Err(err) => {
                        pill_actions.update(move |s, tx| {
                            s.error = Some(err);
                            tx.animated();
                        });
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
                        let full_text = text.clone();
                        // Show the capture and the loading phase before the blocking round trip,
                        // so the overlay never looks stalled while the daemon queues the job.
                        pill_read.update(move |s, tx| {
                            s.last_text = Some(full_text);
                            s.error = None;
                            s.loading_model = Some("model".into());
                            s.status.phase = DaemonPhase::LoadingModel;
                            tx.animated();
                        });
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
                                pill_read.update(move |s, tx| {
                                    s.loading_model = None;
                                    s.status.phase = DaemonPhase::Idle;
                                    s.error = Some(message);
                                    tx.animated();
                                });
                            }
                            Err(err) => {
                                pill_read.update(move |s, tx| {
                                    s.loading_model = None;
                                    s.status.phase = DaemonPhase::Idle;
                                    s.error = Some(err);
                                    tx.animated();
                                });
                            }
                            Ok(DaemonResponse::Ok { .. }) => {
                                pill_read.update(|s, tx| {
                                    if s.loading_model.as_deref() == Some("selection") {
                                        s.loading_model = Some("model".into());
                                        tx.animated();
                                    }
                                });
                            }
                            Ok(_) => {}
                        }
                    }
                    Ok(None) => {
                        pill_read.update(|s, tx| {
                            s.loading_model = None;
                            s.status.phase = DaemonPhase::Idle;
                            s.error = Some("No highlighted text or clipboard found".into());
                            tx.animated();
                        });
                    }
                    Err(err) => {
                        pill_read.update(move |s, tx| {
                            s.loading_model = None;
                            s.status.phase = DaemonPhase::Idle;
                            s.error = Some(err);
                            tx.animated();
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
                        // Only redraw when something the view reads actually changed: a 250 ms
                        // poll must not drive frames or restart the overlay's motion each tick.
                        pill_poll.update_if(move |s, tx| {
                            let next_error = if status.model_state == "loading"
                                || status.playback_state.eq_ignore_ascii_case("playing")
                            {
                                None
                            } else {
                                s.error.clone()
                            };
                            // Keep the immediate capture feedback until the daemon reports a
                            // model, but drop the local loading state once it does.
                            let next_loading_model = if status.loaded_model.is_some()
                                || (s.loading_model.as_deref() != Some("selection")
                                    && status.model_state == "unloaded")
                            {
                                None
                            } else {
                                s.loading_model.clone()
                            };
                            if s.status == *status
                                && s.error == next_error
                                && s.loading_model == next_loading_model
                            {
                                return false;
                            }
                            s.status = *status;
                            s.error = next_error;
                            s.loading_model = next_loading_model;
                            tx.animated();
                            true
                        });
                    }
                    Ok(DaemonResponse::Error { message }) => {
                        pill_poll.update_if(move |s, tx| {
                            if s.error.as_deref() == Some(message.as_str()) {
                                return false;
                            }
                            s.error = Some(message);
                            tx.animated();
                            true
                        });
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
