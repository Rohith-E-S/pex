//! Always-available mini-player overlay: status, transport, speed, Studio launcher.

use std::sync::mpsc::Sender;

use pex_core::config::PexConfig;
use pex_core::ipc::{DaemonRequest, DaemonStatus};
use rune::{AppSpec, Cx, El, TextStyle, Tx, col, el, row, text};

use crate::theme::{hex, stitch_theme};

pub mod run;

pub const MINI_SIZE: (f32, f32) = (560.0, 108.0);

#[derive(Clone)]
pub struct UiState {
    pub status: DaemonStatus,
    pub loading_model: Option<String>,
    pub error: Option<String>,
    pub action_tx: Option<Sender<DaemonRequest>>,
    pub read_sel_tx: Option<Sender<()>>,
    pub quit_tx: Option<Sender<()>>,
    pub socket: std::path::PathBuf,
    pub speed_index: usize,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            status: DaemonStatus {
                pid: 0,
                loaded_model: None,
                worker_pid: None,
                model_state: "unloaded".into(),
                idle_remaining_secs: None,
                playback_state: "idle".into(),
                current_sentence: 0,
                total_sentences: 0,
                audio_stream_active: false,
                rss_mb: 0,
            },
            loading_model: None,
            error: None,
            action_tx: None,
            read_sel_tx: None,
            quit_tx: None,
            socket: PexConfig::socket_path(),
            speed_index: 0,
        }
    }
}

impl UiState {
    fn send_action(&self, req: DaemonRequest) {
        if let Some(tx) = &self.action_tx {
            let _ = tx.send(req);
        }
    }
}

fn chip_button(
    key: &'static str,
    label_txt: &str,
    accent: bool,
    on_click: fn(&mut UiState, &mut Tx),
) -> El {
    let (bg, border_color, fg, radius) = if accent {
        (
            hex(0xffffff, 0.94),
            hex(0xffffff, 1.0),
            hex(0x000000, 1.0),
            9999.0,
        )
    } else {
        (
            hex(0xffffff, 0.08),
            hex(0xffffff, 0.16),
            hex(0xffffff, 0.92),
            8.0,
        )
    };
    el().key(key)
        .role("button")
        .label(label_txt)
        .hit()
        .px(11.0)
        .py(5.0)
        .radius(radius)
        .fill(bg)
        .border(1.0, border_color)
        .on_press_tx(on_click)
        .child(text(label_txt).font(TextStyle::new(12.0, 500.0)).color(fg))
}

fn launch_studio(s: &mut UiState, _: &mut Tx) {
    let result = std::env::current_exe()
        .map_err(|e| e.to_string())
        .and_then(|exe| {
            std::process::Command::new(exe)
                .arg("--studio")
                .arg("--socket")
                .arg(&s.socket)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .map(|mut child| {
                    std::thread::spawn(move || {
                        let _ = child.wait();
                    });
                })
                .map_err(|e| e.to_string())
        });
    if let Err(err) = result {
        s.error = Some(format!("Could not open Studio: {err}"));
    }
}

fn view(s: &UiState, _: &mut Cx<UiState>) -> El {
    let st = stitch_theme();

    let state_label = if let Some(err) = &s.error {
        format!("Error: {err}")
    } else if s.status.model_state == "loading" {
        let model = s
            .status
            .loaded_model
            .as_deref()
            .or(s.loading_model.as_deref())
            .unwrap_or("model");
        format!("Loading · {model}...")
    } else if s.status.playback_state.eq_ignore_ascii_case("playing") {
        format!(
            "Speaking · {}",
            s.status.loaded_model.as_deref().unwrap_or("model")
        )
    } else if s.status.playback_state.eq_ignore_ascii_case("paused") {
        format!(
            "Paused · {}",
            s.status.loaded_model.as_deref().unwrap_or("model")
        )
    } else if let Some(model) = &s.loading_model {
        format!("Loading · {model}...")
    } else if let Some(model) = &s.status.loaded_model {
        format!("Idle · {model}")
    } else {
        "Idle · Highlight text to read".to_string()
    };

    let paragraph_txt = if s.status.total_sentences > 0 {
        format!(
            "Paragraph {} / {}",
            (s.status.current_sentence + 1).min(s.status.total_sentences),
            s.status.total_sentences
        )
    } else {
        "Idle".to_string()
    };

    let play_label = if s.status.playback_state.eq_ignore_ascii_case("playing") {
        "Pause"
    } else {
        "Play"
    };

    let header = row()
        .w_full()
        .center_y()
        .gap(10.0)
        .child({
            let dot = el().w(8.0).h(8.0).radius(9999.0);
            if s.error.is_some() {
                dot.fill(hex(0x000000, 0.0))
                    .border(1.5, hex(0xffffff, 0.85))
            } else {
                dot.fill(hex(0xffffff, 1.0))
            }
        })
        .child(
            text(state_label)
                .key("state-label")
                .grow(1.0)
                .truncate()
                .font(TextStyle::new(14.0, 600.0))
                .color(hex(0xffffff, 0.96)),
        )
        .child(
            el().key("close")
                .role("button")
                .label("Close overlay")
                .hit()
                .w(24.0)
                .h(24.0)
                .radius(9999.0)
                .center()
                .fill(hex(0xffffff, 0.08))
                .on_press_tx(|s: &mut UiState, tx: &mut Tx| {
                    if let Some(quit_tx) = &s.quit_tx {
                        let _ = quit_tx.send(());
                    }
                    tx.quit();
                })
                .child(
                    text("×")
                        .font(TextStyle::new(14.0, 500.0))
                        .color(hex(0xffffff, 0.72)),
                ),
        );

    let controls = row()
        .w_full()
        .center_y()
        .gap(8.0)
        .child(
            text(paragraph_txt)
                .key("paragraph-label")
                .grow(1.0)
                .truncate()
                .font(TextStyle::new(12.0, 400.0))
                .color(hex(0xffffff, 0.62)),
        )
        .child(chip_button("read-sel", "Read", true, |s, _| {
            s.error = None;
            s.loading_model = Some("selection".into());
            if let Some(tx) = &s.read_sel_tx {
                let _ = tx.send(());
            }
        }))
        .child(chip_button("toggle", play_label, false, |s, _| {
            let req = if s.status.playback_state.eq_ignore_ascii_case("playing") {
                DaemonRequest::Pause
            } else {
                DaemonRequest::Resume
            };
            s.send_action(req);
        }))
        .child(chip_button(
            "speed",
            &["1.0x", "1.25x", "1.5x", "2.0x", "0.8x"][s.speed_index % 5],
            false,
            |s, _| {
                const SPEEDS: [f32; 5] = [1.0, 1.25, 1.5, 2.0, 0.8];
                s.speed_index = (s.speed_index + 1) % SPEEDS.len();
                s.send_action(DaemonRequest::SetSpeed {
                    speed: SPEEDS[s.speed_index],
                });
            },
        ))
        .child(chip_button("studio", "Studio", false, launch_studio));

    col()
        .key("mini-player")
        .w_full()
        .h_full()
        .px(20.0)
        .py(14.0)
        .gap(12.0)
        .radius(16.0)
        .fill(st.overlay_bg)
        .border(1.0, st.border_subtle)
        .child(header)
        .child(controls)
}

pub fn app_spec() -> AppSpec<UiState> {
    AppSpec {
        scenes: &[
            ("idle", |_| {}),
            ("loading", |s| {
                s.status.model_state = "loading".into();
                s.status.loaded_model = Some("kokoro-82m-int8".into());
            }),
            ("playing", |s| {
                s.status.loaded_model = Some("kokoro-82m-int8".into());
                s.status.model_state = "idle_countdown".into();
                s.status.idle_remaining_secs = Some(52);
                s.status.playback_state = "playing".into();
                s.status.current_sentence = 1;
                s.status.total_sentences = 5;
            }),
            ("paused", |s| {
                s.status.loaded_model = None;
                s.status.model_state = "unloaded".into();
                s.status.playback_state = "paused".into();
                s.status.current_sentence = 2;
                s.status.total_sentences = 5;
            }),
        ],
        ..AppSpec::new("Pex Mini-Player", MINI_SIZE, UiState::default, view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};
    use std::sync::mpsc;

    #[test]
    fn mini_player_buttons_dispatch_daemon_actions() {
        let (tx, rx) = mpsc::channel();
        let state = UiState {
            status: DaemonStatus {
                pid: 1,
                loaded_model: Some("kokoro-82m-int8".into()),
                worker_pid: Some(99),
                model_state: "idle_countdown".into(),
                idle_remaining_secs: Some(45),
                playback_state: "playing".into(),
                current_sentence: 1,
                total_sentences: 4,
                audio_stream_active: true,
                rss_mb: 10,
            },
            loading_model: None,
            error: None,
            action_tx: Some(tx),
            read_sel_tx: None,
            quit_tx: None,
            socket: PexConfig::socket_path(),
            speed_index: 0,
        };
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state, view, MINI_SIZE, env);
        rt.frame(0.0);

        let (tx, ty) = rt.find("toggle").unwrap();
        rt.pointer_down(tx, ty);
        rt.pointer_up(tx, ty);
        rt.frame(1.0 / 60.0);
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::Pause)));

        let (sx, sy) = rt.find("speed").unwrap();
        rt.pointer_down(sx, sy);
        rt.pointer_up(sx, sy);
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.25).abs() < f32::EPSILON)
        );
    }

    #[test]
    fn mini_player_read_sel_triggers_capture_channel() {
        let (sel_tx, sel_rx) = mpsc::channel();
        let state = UiState {
            read_sel_tx: Some(sel_tx),
            ..Default::default()
        };
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state, view, MINI_SIZE, env);
        rt.frame(0.0);
        let (rx, ry) = rt.find("read-sel").unwrap();
        rt.pointer_down(rx, ry);
        rt.pointer_up(rx, ry);
        rt.frame(1.0 / 60.0);
        assert!(sel_rx.try_recv().is_ok());
    }

    #[test]
    fn mini_player_close_button_triggers_quit_channel() {
        let (quit_tx, quit_rx) = mpsc::channel();
        let state = UiState {
            quit_tx: Some(quit_tx),
            ..Default::default()
        };
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state, view, MINI_SIZE, env);
        rt.frame(0.0);
        let (cx, cy) = rt.find("close").unwrap();
        assert!((0.0..=MINI_SIZE.0).contains(&cx));
        assert!((0.0..=MINI_SIZE.1).contains(&cy));
        rt.pointer_down(cx, cy);
        rt.pointer_up(cx, cy);
        rt.frame(1.0 / 60.0);
        assert!(quit_rx.try_recv().is_ok());
    }

    #[test]
    fn mini_player_speed_button_dispatches_set_speed() {
        let (tx, rx) = mpsc::channel();
        let state = UiState {
            action_tx: Some(tx),
            ..Default::default()
        };
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state.clone(), view, MINI_SIZE, env);
        rt.frame(0.0);
        let (x, y) = rt.find("speed").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.25).abs() < f32::EPSILON)
        );
    }
}
