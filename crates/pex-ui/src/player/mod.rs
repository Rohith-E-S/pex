//! Always-available mini-player overlay: status, chunk navigation, preview, Studio launcher.

use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;

use crate::theme::{hex, stitch_theme};
use pex_core::config::PexConfig;
use pex_core::ipc::{DaemonPhase, DaemonRequest, DaemonStatus};
use rune::{
    AppSpec, Curve, Cx, Easing, El, Key, KeyEvent, LoopSpec, Spring, TextStyle, Tx, col, el, row,
    text,
};

pub mod run;

pub const MINI_SIZE: (f32, f32) = (560.0, 126.0);
/// Characters kept in the one-line captured-text preview.
pub const PREVIEW_CHARS: usize = 60;

#[derive(Clone)]
pub struct UiState {
    pub status: DaemonStatus,
    pub loading_model: Option<String>,
    pub error: Option<String>,
    /// Full text of the last capture/spoken request, kept for the Studio handoff.
    pub last_text: Option<String>,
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
                model_state: "unloaded".into(),
                playback_state: "idle".into(),
                ..DaemonStatus::default()
            },
            loading_model: None,
            error: None,
            last_text: None,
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

/// Collapse all whitespace and cut to [`PREVIEW_CHARS`] characters with an ellipsis.
///
/// Stale clipboard captures are otherwise indistinguishable from a fresh selection, so the
/// overlay always shows this one line.
pub(crate) fn truncate_preview(text: &str) -> String {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.chars().count() <= PREVIEW_CHARS {
        return normalized;
    }
    let mut cut: String = normalized.chars().take(PREVIEW_CHARS).collect();
    // Cut on a word boundary without dropping to an empty preview for one long word.
    if let Some(space) = cut.rfind(' ') {
        cut.truncate(space);
    }
    let end = cut.trim_end().len();
    cut.truncate(end);
    cut.push_str("...");
    cut
}

/// Borrowed [`active_text`], so the view can render the preview without cloning it.
pub(crate) fn active_text_ref(s: &UiState) -> Option<&str> {
    s.last_text
        .as_deref()
        .filter(|t| !t.trim().is_empty())
        .or_else(|| {
            s.status
                .preview_text
                .as_deref()
                .filter(|t| !t.trim().is_empty())
        })
}

/// What the mini-player currently reads as: the last capture/spoken text, else the daemon's
/// preview of what it is speaking.
pub(crate) fn active_text(s: &UiState) -> Option<String> {
    active_text_ref(s).map(str::to_owned)
}

/// Phase label plus a determinate fraction where one exists (`None` means indeterminate).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PhaseProgress {
    pub label: String,
    pub fraction: Option<f32>,
}

/// Coarse progress for the overlay bar/fraction, driven only by the last reported status and
/// local loading state — polling it never touches the daemon's worker or idle lease.
pub(crate) fn phase_progress(s: &UiState) -> PhaseProgress {
    let fraction = chunk_fraction(s);
    let label = |label: String| PhaseProgress {
        label,
        fraction: None,
    };

    if let Some(err) = s.error.as_deref() {
        return label(format!("Error · {err}"));
    }
    if let Some(model) = s.loading_model.as_deref() {
        return match model {
            "selection" => label("Capturing selection...".into()),
            "model" => label("Loading model...".into()),
            other => label(format!("Loading · {other}...")),
        };
    }
    match &s.status.phase {
        DaemonPhase::Capturing => label("Capturing selection...".into()),
        DaemonPhase::LoadingModel => label("Loading model...".into()),
        // A legacy status without `phase` still reports the model as loading.
        DaemonPhase::Idle if s.status.model_state == "loading" => label("Loading model...".into()),
        DaemonPhase::Synthesizing => PhaseProgress {
            label: "Synthesizing...".into(),
            fraction,
        },
        DaemonPhase::Playing => PhaseProgress {
            label: "Speaking...".into(),
            fraction,
        },
        DaemonPhase::Paused => PhaseProgress {
            label: "Paused".into(),
            fraction,
        },
        DaemonPhase::Error(message) => label(format!("Error · {message}")),
        DaemonPhase::Idle => label("Idle".into()),
    }
}

fn chunk_fraction(s: &UiState) -> Option<f32> {
    let (done, total) = if s.status.total_chunks > 0 {
        (s.status.current_chunk, s.status.total_chunks)
    } else if s.status.total_sentences > 0 {
        (s.status.current_sentence + 1, s.status.total_sentences)
    } else {
        return None;
    };
    Some((done as f32 / total as f32).clamp(0.0, 1.0))
}

fn state_label(s: &UiState, phase_label: &str) -> String {
    if s.error.is_some()
        || s.loading_model.is_some()
        || s.status.model_state == "loading"
        || matches!(
            s.status.phase,
            DaemonPhase::Capturing | DaemonPhase::LoadingModel | DaemonPhase::Error(_)
        )
    {
        return phase_label.to_string();
    }
    let model = s.status.loaded_model.as_deref().unwrap_or("model");
    if s.status.playback_state.eq_ignore_ascii_case("playing") {
        format!("Speaking · {model}")
    } else if s.status.playback_state.eq_ignore_ascii_case("paused") {
        format!("Paused · {model}")
    } else if s.status.loaded_model.is_some() {
        format!("Idle · {model}")
    } else {
        "Idle · Highlight text to read".to_string()
    }
}

fn chapter_label(s: &UiState) -> String {
    if s.status.total_chunks > 0 {
        format!(
            "Chunk {} / {}",
            s.status.current_chunk.max(1).min(s.status.total_chunks),
            s.status.total_chunks
        )
    } else if s.status.total_sentences > 0 {
        format!(
            "Paragraph {} / {}",
            (s.status.current_sentence + 1).min(s.status.total_sentences),
            s.status.total_sentences
        )
    } else {
        "No speech queued".to_string()
    }
}

/// Whether the daemon is visibly working, so an unknown fraction needs a moving pill.
fn phase_animating(s: &UiState) -> bool {
    s.loading_model.is_some()
        || s.status.model_state == "loading"
        || matches!(
            s.status.phase,
            DaemonPhase::Capturing | DaemonPhase::LoadingModel | DaemonPhase::Synthesizing
        )
}

/// Smooth bar: a determinate fill glides to `fraction`, or a sliding pill marks unknown progress.
/// Laid out and animated by the renderer's display clock, so it costs no poll-driven frames.
fn progress_bar(fraction: Option<f32>, animating: bool) -> El {
    let track = row()
        .key("progress-bar")
        .w_full()
        .h(3.0)
        .radius(9999.0)
        .clip_rounded(9999.0)
        .fill(hex(0xffffff, 0.14));
    if let Some(f) = fraction {
        return track.child(
            el().key("progress-fill")
                .w_frac(f.clamp(0.0, 1.0))
                .h_full()
                .radius(9999.0)
                .fill(hex(0xffffff, 0.88))
                .frame_motion(Curve::tween(0.24, Easing::EASE_OUT)),
        );
    }
    if animating {
        return track.child(
            el().key("progress-indeterminate")
                .w_frac(0.28)
                .h_full()
                .radius(9999.0)
                .fill(hex(0xffffff, 0.88))
                .looping(
                    LoopSpec::slide(1.35, [-1.0, 0.0], [3.6, 0.0]).easing(Easing::EASE_IN_OUT),
                ),
        );
    }
    // Idle, paused or errored with nothing queued: leave the track calm.
    track
}

fn chip(
    key: &'static str,
    glyph: &str,
    aria: &str,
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
        .label(aria)
        .hit()
        .motion(Spring::SNAPPY)
        .px(11.0)
        .py(5.0)
        .radius(radius)
        .fill(bg)
        .border(1.0, border_color)
        .on_press_tx(on_click)
        .child(text(glyph).font(TextStyle::new(12.0, 500.0)).color(fg))
}

fn chip_button(
    key: &'static str,
    label_txt: &str,
    accent: bool,
    on_click: fn(&mut UiState, &mut Tx),
) -> El {
    chip(key, label_txt, label_txt, accent, on_click)
}

fn launch_studio(s: &mut UiState, _: &mut Tx) {
    // Process spawn blocks on I/O; keep it off the UI thread so a slow fork can't drop a frame.
    let socket = s.socket.clone();
    std::thread::spawn(move || {
        if let Err(err) = spawn_studio(&socket) {
            eprintln!("pex mini-player: could not open Studio: {err}");
        }
    });
}

/// Write the Studio handoff payload (full text plus the active chunk) beside the config.
pub(crate) fn handoff_path() -> PathBuf {
    PexConfig::config_dir().join("studio_handoff.json")
}

pub(crate) fn write_handoff(path: &Path, text: &str, chunk_index: usize) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let payload = serde_json::json!({ "text": text, "chunk_index": chunk_index });
    let raw = serde_json::to_vec_pretty(&payload).map_err(|e| e.to_string())?;
    std::fs::write(path, raw).map_err(|e| e.to_string())
}

fn spawn_studio(socket: &Path) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    std::process::Command::new(exe)
        .arg("--studio")
        .arg("--socket")
        .arg(socket)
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
}

/// Hand the active text to Studio before opening it, so Studio can pick it up on boot.
///
/// The handoff write and process spawn both hit the filesystem, so they run off the UI thread.
fn open_in_studio(s: &mut UiState, _: &mut Tx) {
    let text = active_text(s).unwrap_or_default();
    let chunk_index = s.status.current_chunk;
    let socket = s.socket.clone();
    std::thread::spawn(move || {
        if let Err(err) = write_handoff(&handoff_path(), &text, chunk_index) {
            eprintln!("pex mini-player: could not write Studio handoff: {err}");
            return;
        }
        if let Err(err) = spawn_studio(&socket) {
            eprintln!("pex mini-player: could not open Studio: {err}");
        }
    });
}

fn toggle_playback(s: &UiState) {
    let req = if s.status.playback_state.eq_ignore_ascii_case("playing") {
        DaemonRequest::Pause
    } else {
        DaemonRequest::Resume
    };
    s.send_action(req);
}

fn close_overlay(s: &mut UiState, tx: &mut Tx) {
    if let Some(quit_tx) = &s.quit_tx {
        let _ = quit_tx.send(());
    }
    tx.quit();
}

/// App-level keys: they arrive while nothing has focus, and never steal focus themselves.
///
/// Left/`p` previous chunk, Right/`n` next chunk, Space play/pause, Escape/`q` close.
pub(crate) fn on_key(s: &mut UiState, ev: &KeyEvent, tx: &mut Tx) -> bool {
    if ev.mods.cmd || ev.mods.ctrl || ev.mods.alt {
        return false;
    }
    match &ev.key {
        Key::Left => {
            s.send_action(DaemonRequest::PrevChunk);
            true
        }
        Key::Right => {
            s.send_action(DaemonRequest::NextChunk);
            true
        }
        Key::Escape => {
            close_overlay(s, tx);
            true
        }
        Key::Text(typed) => match typed.as_str() {
            "p" => {
                s.send_action(DaemonRequest::PrevChunk);
                true
            }
            "n" => {
                s.send_action(DaemonRequest::NextChunk);
                true
            }
            " " => {
                toggle_playback(s);
                true
            }
            "q" => {
                close_overlay(s, tx);
                true
            }
            _ => false,
        },
        _ => false,
    }
}

fn view(s: &UiState, _: &mut Cx<UiState>) -> El {
    let st = stitch_theme();
    let phase = phase_progress(s);
    let preview = active_text_ref(s).map(truncate_preview).unwrap_or_default();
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
            text(state_label(s, &phase.label))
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
                .on_press_tx(close_overlay)
                .child(
                    text("×")
                        .font(TextStyle::new(14.0, 500.0))
                        .color(hex(0xffffff, 0.72)),
                ),
        );

    let preview_line = text(if preview.is_empty() {
        "No captured text yet".to_string()
    } else {
        preview
    })
    .key("preview-text")
    .w_full()
    .truncate()
    .font(TextStyle::new(12.0, 400.0))
    .color(hex(0xffffff, if s.error.is_some() { 0.55 } else { 0.74 }));

    let controls = row()
        .w_full()
        .center_y()
        .gap(6.0)
        .child(
            text(chapter_label(s))
                .key("paragraph-label")
                .grow(1.0)
                .truncate()
                .font(TextStyle::new(12.0, 400.0))
                .color(hex(0xffffff, 0.62)),
        )
        .child(chip(
            "prev-chunk",
            "Prev",
            "Previous chunk",
            false,
            |s, _| {
                s.error = None;
                s.send_action(DaemonRequest::PrevChunk);
            },
        ))
        .child(chip_button("toggle", play_label, false, |s, _| {
            toggle_playback(s);
        }))
        .child(chip("next-chunk", "Next", "Next chunk", false, |s, _| {
            s.error = None;
            s.send_action(DaemonRequest::NextChunk);
        }))
        .child(chip_button("read-sel", "Read", true, |s, _| {
            // Show capture feedback right away; the capture runs on a background thread.
            s.error = None;
            s.status.phase = DaemonPhase::Capturing;
            s.loading_model = Some("selection".into());
            if let Some(tx) = &s.read_sel_tx {
                let _ = tx.send(());
            }
        }))
        .child(chip_button(
            "speed",
            ["1.0x", "1.25x", "1.5x", "2.0x", "0.8x"][s.speed_index % 5],
            false,
            |s, _| {
                const SPEEDS: [f32; 5] = [1.0, 1.25, 1.5, 2.0, 0.8];
                s.speed_index = (s.speed_index + 1) % SPEEDS.len();
                s.send_action(DaemonRequest::SetSpeed {
                    speed: SPEEDS[s.speed_index],
                });
            },
        ))
        .child(chip_button("studio", "Studio", false, launch_studio))
        .child(chip_button(
            "mini-open-studio",
            "Open",
            false,
            open_in_studio,
        ));

    col()
        .key("mini-player")
        .w_full()
        .h_full()
        .px(18.0)
        .py(12.0)
        .gap(8.0)
        .radius(16.0)
        .fill(st.overlay_bg)
        .border(1.0, st.border_subtle)
        .child(header)
        .child(preview_line)
        .child(progress_bar(phase.fraction, phase_animating(s)))
        .child(controls)
}

pub fn app_spec() -> AppSpec<UiState> {
    AppSpec {
        scenes: &[
            ("idle", |_| {}),
            ("loading", |s| {
                s.status.model_state = "loading".into();
                s.status.loaded_model = Some("kokoro-82m-int8".into());
                s.status.phase = DaemonPhase::LoadingModel;
            }),
            ("capturing", |s| {
                s.status.phase = DaemonPhase::Capturing;
                s.loading_model = Some("selection".into());
                s.status.preview_text = Some(
                    "The quick brown fox jumps over the lazy dog, which is exactly the stale clipboard text this preview is meant to expose to the reader."
                        .into(),
                );
            }),
            ("playing", |s| {
                s.status.loaded_model = Some("kokoro-82m-int8".into());
                s.status.model_state = "idle_countdown".into();
                s.status.idle_remaining_secs = Some(52);
                s.status.playback_state = "playing".into();
                s.status.phase = DaemonPhase::Playing;
                s.status.current_sentence = 1;
                s.status.total_sentences = 5;
                s.status.current_chunk = 2;
                s.status.total_chunks = 6;
                s.status.preview_text = Some("The quick brown fox jumps over the lazy dog".into());
            }),
            ("paused", |s| {
                s.status.loaded_model = None;
                s.status.model_state = "unloaded".into();
                s.status.playback_state = "paused".into();
                s.status.phase = DaemonPhase::Paused;
                s.status.current_sentence = 2;
                s.status.total_sentences = 5;
            }),
        ],
        on_key: Some(on_key),
        ..AppSpec::new("Pex Mini-Player", MINI_SIZE, UiState::default, view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Mods, Runtime};
    use std::sync::mpsc;

    fn test_state() -> UiState {
        UiState {
            status: DaemonStatus {
                loaded_model: Some("kokoro-82m-int8".into()),
                worker_pid: Some(99),
                model_state: "idle_countdown".into(),
                idle_remaining_secs: Some(45),
                playback_state: "playing".into(),
                current_sentence: 1,
                total_sentences: 4,
                audio_stream_active: true,
                rss_mb: 10,
                pid: 1,
                phase: DaemonPhase::Playing,
                preview_text: Some("The quick brown fox".into()),
                current_chunk: 1,
                total_chunks: 4,
                unload_in_secs: None,
                worker_rss_mb: Some(88),
                speed: 1.0,
            },
            ..Default::default()
        }
    }

    fn runtime(state: UiState) -> Runtime<UiState> {
        Runtime::new(
            state,
            view,
            MINI_SIZE,
            Env {
                system_dark: true,
                scale: 2.0,
            },
        )
    }

    #[test]
    fn mini_player_buttons_dispatch_daemon_actions() {
        let (tx, rx) = mpsc::channel();
        let state = UiState {
            action_tx: Some(tx),
            ..test_state()
        };
        let mut rt = runtime(state);
        rt.frame(0.0);

        let (tx_, ty) = rt.find("toggle").unwrap();
        rt.pointer_down(tx_, ty);
        rt.pointer_up(tx_, ty);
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
            status: DaemonStatus {
                playback_state: "idle".into(),
                ..DaemonStatus::default()
            },
            ..Default::default()
        };
        let mut rt = runtime(state);
        rt.frame(0.0);
        let (rx, ry) = rt.find("read-sel").unwrap();
        rt.pointer_down(rx, ry);
        rt.pointer_up(rx, ry);
        rt.frame(1.0 / 60.0);
        assert!(sel_rx.try_recv().is_ok());
        assert_eq!(rt.state.status.phase, DaemonPhase::Capturing);
        assert_eq!(rt.state.loading_model.as_deref(), Some("selection"));
    }

    #[test]
    fn mini_player_close_button_triggers_quit_channel() {
        let (quit_tx, quit_rx) = mpsc::channel();
        let state = UiState {
            quit_tx: Some(quit_tx),
            ..Default::default()
        };
        let mut rt = runtime(state);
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
        let mut rt = runtime(state);
        rt.frame(0.0);
        let (x, y) = rt.find("speed").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.25).abs() < f32::EPSILON)
        );
    }

    #[test]
    fn chunk_buttons_dispatch_prev_and_next_chunk() {
        let (tx, rx) = mpsc::channel();
        let state = UiState {
            action_tx: Some(tx),
            ..test_state()
        };
        let mut rt = runtime(state);
        rt.frame(0.0);

        for (key, expected) in [
            ("prev-chunk", DaemonRequest::PrevChunk),
            ("next-chunk", DaemonRequest::NextChunk),
        ] {
            let (x, y) = rt.find(key).unwrap();
            assert!((0.0..=MINI_SIZE.0).contains(&x), "{key} inside width");
            assert!((0.0..=MINI_SIZE.1).contains(&y), "{key} inside height");
            rt.pointer_down(x, y);
            rt.pointer_up(x, y);
            rt.frame(1.0 / 60.0);
            let got = rx.try_recv().expect("chunk request");
            assert_eq!(
                std::mem::discriminant(&got),
                std::mem::discriminant(&expected),
                "{key} dispatched {got:?}"
            );
        }
    }

    #[test]
    fn keyboard_shortcuts_navigate_chunks_toggle_and_close() {
        let (tx, rx) = mpsc::channel();
        let (quit_tx, quit_rx) = mpsc::channel();
        let state = UiState {
            action_tx: Some(tx),
            quit_tx: Some(quit_tx),
            ..test_state()
        };
        let mut rt = runtime(state);
        rt.on_key = Some(on_key);
        rt.frame(0.0);

        for key in [Key::Right, Key::Text("n".into())] {
            rt.key(KeyEvent {
                key,
                mods: Mods::default(),
            });
            rt.frame(1.0 / 60.0);
            assert!(matches!(rx.try_recv(), Ok(DaemonRequest::NextChunk)));
        }
        for key in [Key::Left, Key::Text("p".into())] {
            rt.key(KeyEvent {
                key,
                mods: Mods::default(),
            });
            rt.frame(1.0 / 60.0);
            assert!(matches!(rx.try_recv(), Ok(DaemonRequest::PrevChunk)));
        }
        rt.key(KeyEvent {
            key: Key::Text(" ".into()),
            mods: Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::Pause)));

        rt.key(KeyEvent {
            key: Key::Escape,
            mods: Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(quit_rx.try_recv().is_ok());
    }

    #[test]
    fn preview_truncates_to_one_line() {
        let wrapped = "  The   quick\n brown\tfox \n jumps over the lazy dog and then keeps going \
                      past sixty characters so the preview has to be cut down somewhere.";
        let preview = truncate_preview(wrapped);
        assert!(preview.starts_with("The quick brown fox"), "{preview}");
        assert!(preview.ends_with("..."), "{preview}");
        assert!(
            !preview.contains('\n') && !preview.contains("  "),
            "{preview}"
        );
        assert!(preview.chars().count() <= PREVIEW_CHARS + 3, "{preview}");

        assert_eq!(truncate_preview("  short\n text "), "short text");
        assert_eq!(truncate_preview("   "), "");
    }

    #[test]
    fn preview_text_falls_back_to_daemon_status() {
        let mut s = UiState::default();
        assert_eq!(active_text(&s), None);
        s.status.preview_text = Some("from status".into());
        assert_eq!(active_text(&s).as_deref(), Some("from status"));
        s.last_text = Some("last captured".into());
        assert_eq!(active_text(&s).as_deref(), Some("last captured"));
    }

    #[test]
    fn studio_handoff_writes_text_and_chunk_index() {
        let dir = std::env::temp_dir().join(format!("pex-handoff-{}", std::process::id()));
        let path = dir.join("studio_handoff.json");
        write_handoff(&path, "Hello handoff", 3).unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["text"], "Hello handoff");
        assert_eq!(parsed["chunk_index"], 3);
        assert!(handoff_path().ends_with("studio_handoff.json"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_in_studio_button_is_present() {
        let mut rt = runtime(test_state());
        rt.frame(0.0);
        assert!(rt.find("mini-open-studio").is_some());
    }

    #[test]
    fn phase_progress_prefers_immediate_capture_feedback() {
        let mut s = UiState {
            loading_model: Some("selection".into()),
            ..Default::default()
        };
        s.status.phase = DaemonPhase::Idle;
        assert_eq!(phase_progress(&s).label, "Capturing selection...");
        assert!(phase_progress(&s).fraction.is_none());

        s.loading_model = None;
        s.status.phase = DaemonPhase::Capturing;
        assert_eq!(phase_progress(&s).label, "Capturing selection...");

        s.status.phase = DaemonPhase::LoadingModel;
        assert_eq!(phase_progress(&s).label, "Loading model...");

        s.status.phase = DaemonPhase::Synthesizing;
        s.status.current_chunk = 2;
        s.status.total_chunks = 4;
        let progress = phase_progress(&s);
        assert_eq!(progress.label, "Synthesizing...");
        assert_eq!(progress.fraction, Some(0.5));

        s.error = Some("no selection".into());
        assert!(phase_progress(&s).label.contains("no selection"));
    }

    #[test]
    fn progress_bar_uses_sliding_pill_when_active_and_fill_when_determinate() {
        let mut rt = runtime(UiState::default());
        rt.frame(0.0);
        assert!(rt.find("progress-bar").is_some());
        assert!(rt.find("progress-fill").is_none());
        assert!(rt.find("progress-indeterminate").is_none());

        rt.update(|s, _| {
            s.status.phase = DaemonPhase::LoadingModel;
        });
        rt.frame(1.0 / 60.0);
        assert!(rt.find("progress-indeterminate").is_some());
        assert!(rt.find("progress-fill").is_none());

        rt.update(|s, _| {
            s.status.phase = DaemonPhase::Playing;
            s.status.current_chunk = 1;
            s.status.total_chunks = 4;
        });
        rt.frame(1.0 / 60.0);
        assert!(rt.find("progress-fill").is_some());
        assert!(rt.find("progress-indeterminate").is_none());
    }
}
