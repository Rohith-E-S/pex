//! Always-available mini-player overlay: status, preview, transport, speed, Studio handoff.

use std::path::PathBuf;
use std::sync::mpsc::Sender;
use std::time::Duration;

use pex_core::config::PexConfig;
use pex_core::ipc::{DaemonRequest, DaemonStatus, SpeechPhase};
use rune::{AppSpec, Cx, El, Key, KeyEvent, TextStyle, Tx, col, el, row, text};

use crate::theme::{hex, stitch_theme};

pub mod run;

pub const MINI_SIZE: (f32, f32) = (620.0, 150.0);

const PREVIEW_CHARS: usize = 60;
const PENDING_TICKS: u8 = 8;
const SPEEDS: [f32; 5] = [0.8, 1.0, 1.25, 1.5, 2.0];
const PULSE_STEP_SECS: f64 = 0.12;
const PULSE_SEGMENT: f32 = 0.30;

#[derive(Clone)]
pub struct UiState {
    pub status: DaemonStatus,
    pub loading_model: Option<String>,
    pub error: Option<String>,
    pub action_tx: Option<Sender<DaemonRequest>>,
    pub read_sel_tx: Option<Sender<()>>,
    pub quit_tx: Option<Sender<()>>,
    pub socket: PathBuf,
    pub speed_index: usize,
    /// Full captured selection, kept for the Studio handoff.
    pub last_text: Option<String>,
    /// Label shown while a locally started pipeline has not reached the daemon yet.
    pub pending_label: Option<String>,
    /// Polls (250 ms each) the local label may survive an `Idle` daemon snapshot.
    pub pending_ticks: u8,
    /// Horizontal position (0..1) of the indeterminate progress segment.
    pub pulse: f32,
    /// Last virtual clock value the pulse advanced at.
    pub last_pulse_secs: f64,
    /// Test override for the handoff file; `None` uses `runtime_dir()/handoff.txt`.
    pub handoff_path: Option<PathBuf>,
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
                phase: SpeechPhase::Idle,
                preview_text: None,
                current_chunk: 0,
                total_chunks: 0,
                unload_in_secs: None,
                worker_rss_mb: None,
            },
            loading_model: None,
            error: None,
            action_tx: None,
            read_sel_tx: None,
            quit_tx: None,
            socket: PexConfig::socket_path(),
            speed_index: 1,
            last_text: None,
            pending_label: None,
            pending_ticks: 0,
            pulse: 0.0,
            last_pulse_secs: 0.0,
            handoff_path: None,
        }
    }
}

impl UiState {
    fn send_action(&self, req: DaemonRequest) {
        if let Some(tx) = &self.action_tx {
            let _ = tx.send(req);
        }
    }

    /// Records a locally started phase so the next frame is never blank while the
    /// daemon snapshot still says `Idle`.
    pub(crate) fn begin_local_phase(&mut self, phase: SpeechPhase) {
        self.pending_label = Some(phase_label(self, &phase));
        self.pending_ticks = PENDING_TICKS;
        self.status.phase = phase;
    }
}

fn phase_label(s: &UiState, phase: &SpeechPhase) -> String {
    match phase {
        SpeechPhase::Idle => {
            if let Some(model) = &s.status.loaded_model {
                match s.status.unload_in_secs.or(s.status.idle_remaining_secs) {
                    Some(secs) => format!("Idle · Unloads in {secs}s"),
                    None => format!("Idle · {model}"),
                }
            } else {
                "Idle · Highlight text to read".into()
            }
        }
        SpeechPhase::Capturing => "Capturing selection…".into(),
        SpeechPhase::LoadingModel => format!("Loading {}…", model_name(s)),
        SpeechPhase::Synthesizing => "Synthesizing…".into(),
        SpeechPhase::Playing => format!("Speaking · {}", model_name(s)),
        SpeechPhase::Paused => format!("Paused · {}", model_name(s)),
        SpeechPhase::Error(message) => format!("Error: {}", truncate_preview(message, 80)),
    }
}

fn model_name(s: &UiState) -> &str {
    s.status
        .loaded_model
        .as_deref()
        .or(s.loading_model.as_deref())
        .unwrap_or("model")
}

/// The live phase, falling back to the older model/playback fields when a daemon
/// predates `SpeechPhase`.
fn effective_phase(s: &UiState) -> SpeechPhase {
    match &s.status.phase {
        SpeechPhase::Idle => {
            if s.loading_model.is_some() || s.status.model_state == "loading" {
                SpeechPhase::LoadingModel
            } else if s.status.playback_state.eq_ignore_ascii_case("playing") {
                SpeechPhase::Playing
            } else if s.status.playback_state.eq_ignore_ascii_case("paused") {
                SpeechPhase::Paused
            } else {
                SpeechPhase::Idle
            }
        }
        phase => phase.clone(),
    }
}

fn state_label(s: &UiState) -> String {
    if let Some(err) = &s.error {
        return format!("Error: {}", truncate_preview(err, 80));
    }
    if let Some(label) = &s.pending_label {
        return label.clone();
    }
    phase_label(s, &effective_phase(s))
}

fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// One-line preview: collapsed whitespace, at most `max_chars` Unicode scalar
/// values counting the trailing ellipsis.
fn truncate_preview(text: &str, max_chars: usize) -> String {
    let normalized = normalize_whitespace(text);
    if normalized.chars().count() <= max_chars || max_chars == 0 {
        return normalized;
    }
    let mut out: String = normalized.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

pub(crate) fn preview_line(text: &str) -> String {
    truncate_preview(text, PREVIEW_CHARS)
}

fn preview_for(s: &UiState) -> Option<String> {
    if let Some(text) = &s.status.preview_text
        && !text.trim().is_empty()
    {
        return Some(preview_line(text));
    }
    s.last_text.as_deref().map(preview_line)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ProgressKind {
    Track,
    Indeterminate,
    Fraction(f32),
    Error,
}

fn progress_kind(s: &UiState) -> ProgressKind {
    let phase = effective_phase(s);
    if s.error.is_some() || matches!(phase, SpeechPhase::Error(_)) {
        return ProgressKind::Error;
    }
    let total = s.status.total_chunks;
    match phase {
        SpeechPhase::Capturing | SpeechPhase::LoadingModel | SpeechPhase::Synthesizing => {
            if total == 0 {
                ProgressKind::Indeterminate
            } else {
                ProgressKind::Fraction(chunk_fraction(s))
            }
        }
        SpeechPhase::Playing | SpeechPhase::Paused => {
            if total > 0 {
                ProgressKind::Fraction(chunk_fraction(s))
            } else {
                ProgressKind::Track
            }
        }
        _ => ProgressKind::Track,
    }
}

fn chunk_fraction(s: &UiState) -> f32 {
    let total = s.status.total_chunks;
    if total == 0 {
        return 0.0;
    }
    ((s.status.current_chunk.saturating_add(1)) as f32 / total as f32).clamp(0.0, 1.0)
}

fn dot_color(s: &UiState) -> rune::Color {
    let phase = effective_phase(s);
    if s.error.is_some() || matches!(phase, SpeechPhase::Error(_)) {
        return hex(0xff7b72, 1.0);
    }
    match phase {
        SpeechPhase::Playing => hex(0xb8e986, 1.0),
        SpeechPhase::Paused => hex(0xb8e986, 0.55),
        SpeechPhase::Capturing | SpeechPhase::LoadingModel | SpeechPhase::Synthesizing => {
            hex(0xffcc66, 0.95)
        }
        SpeechPhase::Idle => {
            if s.status.loaded_model.is_some() {
                hex(0xb8e986, 0.7)
            } else {
                hex(0xffffff, 0.32)
            }
        }
        SpeechPhase::Error(_) => hex(0xff7b72, 1.0),
    }
}

fn is_playing(s: &UiState) -> bool {
    matches!(effective_phase(s), SpeechPhase::Playing)
        || s.status.playback_state.eq_ignore_ascii_case("playing")
}

fn chip_button(
    key: &'static str,
    label_txt: &str,
    accent: bool,
    on_click: fn(&mut UiState, &mut Tx),
) -> El {
    chip_button_a11y(key, label_txt, label_txt, accent, on_click)
}

fn chip_button_a11y(
    key: &'static str,
    label_txt: &str,
    accessible: &str,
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
        .label(accessible)
        .hit()
        .px(11.0)
        .py(5.0)
        .radius(radius)
        .fill(bg)
        .border(1.0, border_color)
        .on_press_tx(on_click)
        .child(text(label_txt).font(TextStyle::new(12.0, 500.0)).color(fg))
}

fn read_selection(s: &mut UiState, _: &mut Tx) {
    s.error = None;
    s.last_text = None;
    s.status.preview_text = None;
    s.begin_local_phase(SpeechPhase::Capturing);
    if let Some(tx) = &s.read_sel_tx {
        let _ = tx.send(());
    }
}

fn toggle_playback(s: &mut UiState, _: &mut Tx) {
    let req = if is_playing(s) {
        DaemonRequest::Pause
    } else {
        DaemonRequest::Resume
    };
    s.send_action(req);
}

fn change_speed(s: &mut UiState, _: &mut Tx) {
    s.speed_index = (s.speed_index + 1) % SPEEDS.len();
    s.send_action(DaemonRequest::SetSpeed {
        speed: SPEEDS[s.speed_index],
    });
}

fn prev_chunk(s: &mut UiState, _: &mut Tx) {
    s.send_action(DaemonRequest::PrevChunk);
}

fn next_chunk(s: &mut UiState, _: &mut Tx) {
    s.send_action(DaemonRequest::NextChunk);
}

fn handoff_file(s: &UiState) -> PathBuf {
    s.handoff_path
        .clone()
        .unwrap_or_else(|| PexConfig::runtime_dir().join("handoff.txt"))
}

fn write_handoff(s: &UiState) -> Result<(), String> {
    // Only hand off the full captured text; the daemon preview is truncated.
    let Some(text) = s.last_text.as_deref() else {
        return Ok(());
    };
    let path = handoff_file(s);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, text).map_err(|e| e.to_string())
}

fn launch_studio(s: &mut UiState, _: &mut Tx) {
    if let Err(err) = write_handoff(s) {
        s.error = Some(format!("Could not hand off to Studio: {err}"));
        return;
    }
    s.error = None;
    // An injected handoff path is a test hook: write the handoff without launching
    // this same test binary again.
    if s.handoff_path.is_some() {
        return;
    }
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

/// Overlay keys are handled only when this surface has the keyboard (on-demand
/// layer-shell interactivity); they never activate the app by themselves.
fn handle_key(s: &mut UiState, ev: &KeyEvent, tx: &mut Tx) -> bool {
    if ev.mods.cmd || ev.mods.ctrl || ev.mods.alt || ev.mods.logo {
        return false;
    }
    let prev = matches!(&ev.key, Key::Left)
        || matches!(&ev.key, Key::Text(t) if t.eq_ignore_ascii_case("h"));
    let next = matches!(&ev.key, Key::Right)
        || matches!(&ev.key, Key::Text(t) if t.eq_ignore_ascii_case("l"));
    if prev {
        s.send_action(DaemonRequest::PrevChunk);
        return true;
    }
    if next {
        s.send_action(DaemonRequest::NextChunk);
        return true;
    }
    match &ev.key {
        Key::Text(t) if t == " " => {
            toggle_playback(s, tx);
            true
        }
        Key::Enter => {
            s.send_action(DaemonRequest::Resume);
            true
        }
        Key::Escape => {
            if let Some(quit_tx) = &s.quit_tx {
                let _ = quit_tx.send(());
            }
            tx.quit();
            true
        }
        _ => false,
    }
}

/// Steps the indeterminate strip and schedules its next wake. Resets safely when
/// the pipeline moves on or the clock goes backwards.
fn poll(s: &mut UiState, secs: f64, tx: &mut Tx) -> bool {
    if !matches!(progress_kind(s), ProgressKind::Indeterminate) {
        if s.pulse != 0.0 {
            s.pulse = 0.0;
            s.last_pulse_secs = secs;
            return true;
        }
        return false;
    }
    if secs < s.last_pulse_secs {
        s.last_pulse_secs = secs;
    }
    let elapsed = secs - s.last_pulse_secs;
    if elapsed < PULSE_STEP_SECS {
        tx.wake_after(Duration::from_secs_f64(
            (PULSE_STEP_SECS - elapsed).max(0.001),
        ));
        return false;
    }
    s.last_pulse_secs = secs;
    s.pulse = (s.pulse + 0.08) % 1.0;
    tx.wake_after(Duration::from_secs_f64(PULSE_STEP_SECS));
    true
}

fn progress_strip(s: &UiState) -> El {
    let st = stitch_theme();
    let track = el()
        .key("progress")
        .w_full()
        .h(3.0)
        .radius(2.0)
        .fill(hex(0xffffff, 0.08))
        .clip_rounded(2.0);
    match progress_kind(s) {
        ProgressKind::Error => track.child(el().w_full().h_full().fill(hex(0xff7b72, 0.35))),
        ProgressKind::Indeterminate => {
            let left = s.pulse.clamp(0.0, 1.0) * (1.0 - PULSE_SEGMENT);
            track.child(
                row()
                    .w_full()
                    .h_full()
                    .child(el().w_frac(left).h_full())
                    .child(
                        el().w_frac(PULSE_SEGMENT)
                            .h_full()
                            .radius(2.0)
                            .fill(st.accent),
                    ),
            )
        }
        ProgressKind::Fraction(fraction) => {
            track.child(el().w_frac(fraction).h_full().radius(2.0).fill(st.accent))
        }
        ProgressKind::Track => track,
    }
}

fn view(s: &UiState, _: &mut Cx<UiState>) -> El {
    let st = stitch_theme();

    let paragraph_txt = if s.status.total_chunks > 0 {
        format!(
            "Chunk {} / {}",
            (s.status.current_chunk + 1).min(s.status.total_chunks),
            s.status.total_chunks
        )
    } else if s.status.total_sentences > 0 {
        format!(
            "Paragraph {} / {}",
            (s.status.current_sentence + 1).min(s.status.total_sentences),
            s.status.total_sentences
        )
    } else {
        "Idle".to_string()
    };

    let play_label = if is_playing(s) { "Pause" } else { "Play" };

    let header = row()
        .w_full()
        .center_y()
        .gap(10.0)
        .child(el().w(8.0).h(8.0).radius(9999.0).fill(dot_color(s)))
        .child(
            text(state_label(s))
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

    let preview = text(preview_for(s).unwrap_or_default())
        .key("preview")
        .w_full()
        .truncate()
        .font(TextStyle::new(12.0, 400.0))
        .color(hex(0xffffff, 0.55));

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
        .child(chip_button("read-sel", "Read", true, read_selection))
        .child(chip_button_a11y(
            "prev-chunk",
            "‹",
            "Previous chunk",
            false,
            prev_chunk,
        ))
        .child(chip_button("toggle", play_label, false, toggle_playback))
        .child(chip_button_a11y(
            "next-chunk",
            "›",
            "Next chunk",
            false,
            next_chunk,
        ))
        .child(chip_button(
            "speed",
            ["0.8x", "1.0x", "1.25x", "1.5x", "2.0x"][s.speed_index % SPEEDS.len()],
            false,
            change_speed,
        ))
        .child(chip_button_a11y(
            "open-studio",
            "Studio",
            "Open in Studio",
            false,
            launch_studio,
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
        .on_key(handle_key)
        .child(header)
        .child(progress_strip(s))
        .child(preview)
        .child(controls)
}

pub fn app_spec() -> AppSpec<UiState> {
    AppSpec {
        scenes: &[
            ("idle", |_| {}),
            ("loading", |s| {
                s.status.model_state = "loading".into();
                s.status.loaded_model = Some("kokoro-82m-int8".into());
                s.status.phase = SpeechPhase::LoadingModel;
            }),
            ("playing", |s| {
                s.status.loaded_model = Some("kokoro-82m-int8".into());
                s.status.model_state = "idle_countdown".into();
                s.status.idle_remaining_secs = Some(52);
                s.status.playback_state = "playing".into();
                s.status.current_sentence = 1;
                s.status.total_sentences = 5;
                s.status.phase = SpeechPhase::Playing;
                s.status.preview_text = Some("Local speech preview".into());
                s.status.current_chunk = 1;
                s.status.total_chunks = 5;
                s.status.unload_in_secs = Some(52);
            }),
            ("paused", |s| {
                s.status.loaded_model = None;
                s.status.model_state = "unloaded".into();
                s.status.playback_state = "paused".into();
                s.status.current_sentence = 2;
                s.status.total_sentences = 5;
                s.status.phase = SpeechPhase::Paused;
                s.status.current_chunk = 2;
                s.status.total_chunks = 5;
            }),
        ],
        poll: Some(poll),
        on_key: Some(handle_key),
        ..AppSpec::new("Pex Mini-Player", MINI_SIZE, UiState::default, view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};
    use std::sync::mpsc;

    fn runtime(state: UiState) -> Runtime<UiState> {
        let mut rt = Runtime::new(
            state,
            view,
            MINI_SIZE,
            Env {
                system_dark: true,
                scale: 2.0,
            },
        );
        rt.poll = Some(poll);
        rt.on_key = Some(handle_key);
        rt
    }

    fn click(rt: &mut Runtime<UiState>, key: &str) {
        let (x, y) = rt.find(key).unwrap_or_else(|| panic!("missing {key}"));
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
    }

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
                phase: SpeechPhase::Playing,
                preview_text: Some("Local speech preview".into()),
                current_chunk: 1,
                total_chunks: 4,
                unload_in_secs: Some(45),
                worker_rss_mb: Some(12),
            },
            action_tx: Some(tx),
            ..Default::default()
        };
        let mut rt = runtime(state);
        rt.frame(0.0);

        click(&mut rt, "toggle");
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::Pause)));

        click(&mut rt, "speed");
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.25).abs() < f32::EPSILON)
        );
    }

    #[test]
    fn mini_player_prev_next_dispatch_chunk_requests() {
        let (tx, rx) = mpsc::channel();
        let state = UiState {
            action_tx: Some(tx),
            ..Default::default()
        };
        let mut rt = runtime(state);
        rt.frame(0.0);

        click(&mut rt, "prev-chunk");
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::PrevChunk)));
        click(&mut rt, "next-chunk");
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::NextChunk)));
    }

    #[test]
    fn mini_player_keyboard_navigates_and_quits() {
        let (tx, rx) = mpsc::channel();
        let (quit_tx, quit_rx) = mpsc::channel();
        let state = UiState {
            action_tx: Some(tx),
            quit_tx: Some(quit_tx),
            ..Default::default()
        };
        let mut rt = runtime(state);
        rt.frame(0.0);

        rt.key(KeyEvent {
            key: Key::Left,
            mods: Default::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::PrevChunk)));

        rt.key(KeyEvent {
            key: Key::Text("l".into()),
            mods: Default::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::NextChunk)));

        rt.key(KeyEvent {
            key: Key::Escape,
            mods: Default::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(quit_rx.try_recv().is_ok());
    }

    #[test]
    fn mini_player_read_sel_triggers_capture_channel_and_shows_phase() {
        let (sel_tx, sel_rx) = mpsc::channel();
        let state = UiState {
            read_sel_tx: Some(sel_tx),
            ..Default::default()
        };
        let mut rt = runtime(state);
        rt.frame(0.0);
        click(&mut rt, "read-sel");
        assert!(sel_rx.try_recv().is_ok());
        assert_eq!(state_label(&rt.state), "Capturing selection…");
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
    fn mini_player_labels_follow_phase_and_legacy_fallback() {
        let mut state = UiState::default();
        state.status.phase = SpeechPhase::Capturing;
        assert_eq!(state_label(&state), "Capturing selection…");

        state.status.phase = SpeechPhase::LoadingModel;
        state.status.loaded_model = Some("kokoro-82m-int8".into());
        assert_eq!(state_label(&state), "Loading kokoro-82m-int8…");

        state.status.phase = SpeechPhase::Playing;
        assert_eq!(state_label(&state), "Speaking · kokoro-82m-int8");

        state.status.phase = SpeechPhase::Idle;
        state.status.unload_in_secs = Some(12);
        assert_eq!(state_label(&state), "Idle · Unloads in 12s");

        // Older daemons omit `phase`, so playback state still drives the label.
        state.status.phase = SpeechPhase::Idle;
        state.status.model_state = "active".into();
        state.status.playback_state = "playing".into();
        state.status.unload_in_secs = None;
        assert_eq!(state_label(&state), "Speaking · kokoro-82m-int8");

        state.status.loaded_model = None;
        state.status.playback_state = "idle".into();
        state.status.model_state = "unloaded".into();
        assert_eq!(state_label(&state), "Idle · Highlight text to read");
    }

    #[test]
    fn mini_player_preview_normalizes_and_truncates_unicode() {
        assert_eq!(
            truncate_preview("  hello\n\tworld  ", PREVIEW_CHARS),
            "hello world"
        );
        let long = "é".repeat(PREVIEW_CHARS + 10);
        let out = truncate_preview(&long, PREVIEW_CHARS);
        assert_eq!(out.chars().count(), PREVIEW_CHARS);
        assert!(out.ends_with('…'));
    }

    #[test]
    fn mini_player_open_studio_writes_handoff() {
        let path = std::env::temp_dir().join(format!(
            "pex-handoff-{}-{}.txt",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let state = UiState {
            last_text: Some("  full captured\n text  ".into()),
            handoff_path: Some(path.clone()),
            ..Default::default()
        };
        let mut rt = runtime(state);
        rt.frame(0.0);
        click(&mut rt, "open-studio");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "  full captured\n text  "
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn mini_player_indeterminate_progress_pulses() {
        let mut state = UiState::default();
        state.status.phase = SpeechPhase::Capturing;
        let mut rt = runtime(state);
        rt.frame(0.0);
        let before = rt.state.pulse;
        rt.frame(PULSE_STEP_SECS + 0.01);
        assert_ne!(rt.state.pulse, before);
    }
}
