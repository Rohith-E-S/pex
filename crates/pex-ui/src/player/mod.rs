//! Always-available mini-player overlay: status, chunk navigation, preview, Studio launcher.

use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;

use crate::theme::{dark_theme, hex};
use pex_core::config::PexConfig;
use pex_core::ipc::{DaemonPhase, DaemonRequest, DaemonStatus};
use rune::{
    AppSpec, Curve, Cx, Easing, El, Key, KeyEvent, LoopSpec, Spring, TextStyle, Tx, col, el, row,
    text,
};

pub mod run;

pub const MINI_SIZE: (f32, f32) = (620.0, 126.0);
/// Characters kept in the one-line captured-text preview.
pub const PREVIEW_CHARS: usize = 60;

#[derive(Clone)]
pub struct UiState {
    pub status: DaemonStatus,
    pub loading_model: Option<String>,
    pub error: Option<String>,
    /// Full text of the last capture/spoken request, kept for the Studio handoff.
    pub last_text: Option<String>,
    /// Most recent user STT transcript caption (`"You: ..."`).
    pub last_transcript: Option<String>,
    /// Transient speed feedback label after pressing `[` or `]`.
    pub speed_toast: Option<String>,
    /// When [`speed_toast`](Self::speed_toast) should automatically clear.
    pub speed_toast_until: Option<std::time::Instant>,
    pub action_tx: Option<Sender<DaemonRequest>>,
    pub read_sel_tx: Option<Sender<()>>,
    pub quit_tx: Option<Sender<()>>,
    pub socket: std::path::PathBuf,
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
            last_transcript: None,
            speed_toast: None,
            speed_toast_until: None,
            action_tx: None,
            read_sel_tx: None,
            quit_tx: None,
            socket: PexConfig::socket_path(),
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
        (
            s.status.current_sentence.saturating_add(1),
            s.status.total_sentences,
        )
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
    if s.status.mic_muted
        && matches!(
            s.status.voice_state,
            pex_core::ipc::VoiceSessionState::Idle | pex_core::ipc::VoiceSessionState::Listening
        )
        && !s.status.playback_state.eq_ignore_ascii_case("playing")
    {
        return "Mic muted · Press m to unmute".to_string();
    }
    match s.status.voice_state {
        pex_core::ipc::VoiceSessionState::Listening => {
            if s.status.mic_rms > 0.001 {
                let pct = (s.status.mic_rms * 100.0).min(100.0).round() as u32;
                return format!("Listening · mic {pct}%");
            }
            return "Listening...".to_string();
        }
        pex_core::ipc::VoiceSessionState::Transcribing => {
            return "Transcribing...".to_string();
        }
        pex_core::ipc::VoiceSessionState::WaitingForAgent => {
            return "Thinking...".to_string();
        }
        pex_core::ipc::VoiceSessionState::Interrupting => {
            return "Interrupting...".to_string();
        }
        pex_core::ipc::VoiceSessionState::Injecting => {
            if let Some(note) = inject_status_note(s) {
                return note;
            }
            return match s
                .status
                .last_target_app
                .as_deref()
                .filter(|t| !t.trim().is_empty())
            {
                Some(app) => format!("Inserting into {app}\u{2026}"),
                None => "Inserting text\u{2026}".to_string(),
            };
        }
        pex_core::ipc::VoiceSessionState::Speaking | pex_core::ipc::VoiceSessionState::Idle => {}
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

/// Concise dictation injection status when present, keeping clipboard-only
/// fallback visually distinct from direct insertion.
fn inject_status_note(s: &UiState) -> Option<String> {
    let raw = s.status.inject_status.as_deref()?.trim();
    if raw.is_empty() {
        return None;
    }
    Some(raw.to_string())
}

/// True when the latest dictation status reports cancellation rather than insertion.
fn dictation_cancelled(s: &UiState) -> bool {
    inject_status_note(s).is_some_and(|note| note.to_ascii_lowercase().contains("cancel"))
}

fn chapter_label(s: &UiState) -> String {
    if let Some(toast) = s.speed_toast.as_deref() {
        return toast.to_string();
    }
    let nothing_queued = s.status.total_chunks == 0 && s.status.total_sentences == 0;
    if (s.status.voice_state == pex_core::ipc::VoiceSessionState::Injecting || nothing_queued)
        && let Some(note) = inject_status_note(s)
    {
        return note;
    }
    if s.status.total_chunks > 0 {
        format!(
            "Chunk {} / {}",
            s.status.current_chunk.max(1).min(s.status.total_chunks),
            s.status.total_chunks
        )
    } else if s.status.total_sentences > 0 {
        format!(
            "Paragraph {} / {}",
            (s.status.current_sentence.saturating_add(1)).min(s.status.total_sentences),
            s.status.total_sentences
        )
    } else {
        "No speech queued".to_string()
    }
}

/// Whether the daemon is visibly working, so an unknown fraction needs a moving pill.
fn phase_animating(s: &UiState) -> bool {
    if s.error.is_some() {
        return false;
    }
    s.loading_model.is_some()
        || s.status.model_state == "loading"
        || matches!(
            s.status.phase,
            DaemonPhase::Capturing | DaemonPhase::LoadingModel | DaemonPhase::Synthesizing
        )
        || matches!(
            s.status.voice_state,
            pex_core::ipc::VoiceSessionState::Transcribing
                | pex_core::ipc::VoiceSessionState::WaitingForAgent
                | pex_core::ipc::VoiceSessionState::Injecting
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
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "studio_handoff.json".into());
    let tmp = path.with_file_name(format!(".{file_name}.tmp-{}-{nonce}", std::process::id()));
    std::fs::write(&tmp, raw).map_err(|e| e.to_string())?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.to_string());
    }
    Ok(())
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
    use pex_core::ipc::{DaemonPhase, TransportAction};
    // Playing pauses; paused resumes. When idle with nothing queued (e.g.
    // after Stop cleared the queue), Play re-speaks the last captured text
    // instead of sending a Resume that would do nothing.
    let req = match pex_core::ipc::transport_action(&s.status) {
        TransportAction::Pause => DaemonRequest::Pause,
        TransportAction::Resume => DaemonRequest::Resume,
        TransportAction::Idle => {
            let nothing_queued = s.status.total_chunks == 0 && s.status.total_sentences == 0;
            if s.status.phase == DaemonPhase::Idle
                && nothing_queued
                && let Some(text) = s.last_text.clone()
                && !text.trim().is_empty()
            {
                DaemonRequest::Speak {
                    text,
                    model_id: None,
                    voice: None,
                    speed: None,
                    app_id: None,
                    coalesce: false,
                    start_chunk: None,
                }
            } else {
                DaemonRequest::Resume
            }
        }
    };
    s.send_action(req);
}

/// Cycle playback speed from the daemon-reported current speed and persist
/// it as the configured default, so overlay, Studio, and the next daemon
/// session all agree. Takes `&mut UiState` for error reporting only.
fn cycle_speed(s: &mut UiState) {
    let next = crate::daemon::next_speed(s.status.speed);
    s.status.speed = next;
    s.send_action(DaemonRequest::SetSpeed { speed: next });
    match crate::daemon::persist_default_speed(next) {
        Ok(()) => s.error = None,
        Err(error) => s.error = Some(format!("Speed is {next}x but could not be saved: {error}")),
    }
}

/// Toggle microphone mute state optimistically and notify the daemon.
fn toggle_mute(s: &mut UiState) {
    let muted = !s.status.mic_muted;
    s.status.mic_muted = muted;
    s.send_action(DaemonRequest::SetMicMuted { muted });
}

/// Step playback speed by `delta` (clamped to 0.5–2.5×, rounded to 0.1×),
/// showing a transient speed toast and persisting the default.
fn step_speed(s: &mut UiState, delta: f32) {
    let current = if s.status.speed.is_finite() && s.status.speed > 0.0 {
        s.status.speed
    } else {
        1.0
    };
    let next = ((current + delta).clamp(0.5, 2.5) * 10.0).round() / 10.0;
    s.status.speed = next;
    s.speed_toast = Some(format!("Speed {next:.1}×"));
    s.speed_toast_until = Some(std::time::Instant::now() + std::time::Duration::from_secs(2));
    s.send_action(DaemonRequest::SetSpeed { speed: next });
    match crate::daemon::persist_default_speed(next) {
        Ok(()) => s.error = None,
        Err(error) => {
            s.error = Some(format!(
                "Speed is {next:.1}x but could not be saved: {error}"
            ))
        }
    }
}

/// Stop current speech (the synthesis task is aborted and queued audio
/// dropped by the daemon) while keeping the overlay open for another read.
fn stop_playback(s: &mut UiState) {
    s.error = None;
    s.send_action(DaemonRequest::Stop);
}

fn close_overlay(s: &mut UiState, tx: &mut Tx) {
    // Closing the floating HUD only dismisses the UI; playback keeps running
    // unless the user explicitly presses Stop (`s`), Interrupt, or tray Stop.
    if let Some(quit_tx) = &s.quit_tx {
        let _ = quit_tx.send(());
    }
    tx.quit();
}

/// App-level keys: they arrive while nothing has focus, and never steal focus themselves.
///
/// Space play/pause, `s` stop, `i` interrupt (barge-in), `m` mute/unmute mic,
/// `[`/`]` speed ±0.1×, Escape/`q` close overlay.
pub(crate) fn on_key(s: &mut UiState, ev: &KeyEvent, tx: &mut Tx) -> bool {
    if ev.mods.cmd || ev.mods.ctrl || ev.mods.alt {
        return false;
    }
    match &ev.key {
        Key::Escape => {
            close_overlay(s, tx);
            true
        }
        Key::Text(typed) => match typed.as_str() {
            " " => {
                toggle_playback(s);
                true
            }
            "s" => {
                stop_playback(s);
                true
            }
            "i" => {
                s.error = None;
                s.send_action(DaemonRequest::Interrupt);
                true
            }
            "m" => {
                toggle_mute(s);
                true
            }
            "[" => {
                step_speed(s, -0.1);
                true
            }
            "]" => {
                step_speed(s, 0.1);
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

fn preview_line_text(s: &UiState) -> String {
    if let Some(error) = s.error.as_deref() {
        return truncate_preview(error);
    }
    if s.status.voice_state == pex_core::ipc::VoiceSessionState::Injecting
        && let Some(note) = inject_status_note(s)
    {
        return truncate_preview(&note);
    }
    if s.status.voice_state == pex_core::ipc::VoiceSessionState::Listening
        && let Some(partial) = s
            .status
            .partial_transcript
            .as_deref()
            .filter(|t| !t.trim().is_empty())
    {
        return format!("You: {}", truncate_preview(partial));
    }
    if matches!(
        s.status.voice_state,
        pex_core::ipc::VoiceSessionState::Listening
            | pex_core::ipc::VoiceSessionState::Transcribing
            | pex_core::ipc::VoiceSessionState::WaitingForAgent
            | pex_core::ipc::VoiceSessionState::Injecting
    ) && let Some(transcript) = s
        .last_transcript
        .as_deref()
        .or(s.status.last_transcript.as_deref())
        .filter(|t| !t.trim().is_empty())
    {
        return format!("You: {}", truncate_preview(transcript));
    }
    if let Some(note) = inject_status_note(s)
        && (note.to_ascii_lowercase().contains("clipboard")
            || note.to_ascii_lowercase().contains("cancel"))
    {
        return truncate_preview(&note);
    }
    let preview = active_text_ref(s).map(truncate_preview).unwrap_or_default();
    if preview.is_empty() {
        "No captured text yet".to_string()
    } else {
        preview
    }
}

fn bar_fraction(s: &UiState, phase: &PhaseProgress) -> Option<f32> {
    if s.error.is_some() {
        return None;
    }
    if s.status.voice_state == pex_core::ipc::VoiceSessionState::Listening
        && !s.status.mic_muted
        && s.status.mic_rms.is_finite()
    {
        return Some(s.status.mic_rms.clamp(0.0, 1.0));
    }
    phase.fraction
}

fn view(s: &UiState, _: &mut Cx<UiState>) -> El {
    let st = dark_theme();
    let phase = phase_progress(s);
    let preview = preview_line_text(s);
    let play_label =
        if pex_core::ipc::transport_action(&s.status) == pex_core::ipc::TransportAction::Pause {
            "Pause"
        } else {
            "Play"
        };
    let mute_label = if s.status.mic_muted { "Unmute" } else { "Mute" };
    let mute_aria = if s.status.mic_muted {
        "Unmute microphone"
    } else {
        "Mute microphone"
    };

    let cancelled = dictation_cancelled(s);
    let amber = hex(0xf59e0b, 0.92);
    let mut header = row()
        .w_full()
        .center_y()
        .gap(10.0)
        .child({
            let dot = el().key("status-dot").w(8.0).h(8.0).radius(9999.0);
            if s.error.is_some() {
                dot.fill(hex(0x000000, 0.0))
                    .border(1.5, hex(0xffffff, 0.85))
            } else if cancelled {
                dot.fill(amber)
            } else if s.status.voice_state == pex_core::ipc::VoiceSessionState::Injecting {
                dot.fill(st.green)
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
        );
    if let Some(agent) = s
        .status
        .active_agent
        .as_deref()
        .filter(|a| !a.trim().is_empty())
    {
        header = header.child(
            el().key("active-agent-badge")
                .px(8.0)
                .py(2.0)
                .radius(9999.0)
                .fill(st.green_tint)
                .border(1.0, st.green_border)
                .child(
                    text(agent)
                        .font(TextStyle::new(10.5, 600.0))
                        .color(st.green),
                ),
        );
    }
    let header = header.child(
        el().key("close")
            .role("button")
            .label("Close overlay")
            .hit()
            .w(32.0)
            .h(32.0)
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

    let preview_line = text(preview)
        .key("preview-text")
        .w_full()
        .truncate()
        .font(TextStyle::new(12.0, 400.0))
        .color(if s.error.is_some() {
            hex(0xffffff, 0.55)
        } else if cancelled {
            amber
        } else {
            hex(0xffffff, 0.74)
        });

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
                .color(if cancelled && s.speed_toast.is_none() {
                    amber
                } else {
                    hex(0xffffff, 0.62)
                }),
        )
        // No Prev/Next chunk buttons: chunks are internal synthesis units
        // (~1200 chars), so stepping between them is unpredictable and
        // pointless here. Meaningful navigation lives in Studio (chapter
        // and chunk lists) and the CLI (`pex next`/`pex prev`).
        .child(chip_button("toggle", play_label, false, |s, _| {
            toggle_playback(s);
        }))
        .child(chip("stop", "Stop", "Stop playback", false, |s, _| {
            stop_playback(s);
        }))
        .child(chip("mute", mute_label, mute_aria, false, |s, _| {
            toggle_mute(s);
        }))
        .child(chip(
            "interrupt",
            "Mic",
            "Interrupt and listen",
            false,
            |s, _| {
                s.error = None;
                s.send_action(DaemonRequest::Interrupt);
            },
        ))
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
            // Displayed speed is the daemon's actual speed (status poll),
            // never a local guess that resets every time the overlay opens.
            &crate::daemon::speed_label(s.status.speed),
            false,
            |s, _| cycle_speed(s),
        ))
        // One Studio button, and it always writes the handoff first so
        // captured text/chunk context is never silently dropped.
        .child(chip_button(
            "mini-open-studio",
            "Studio",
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
        .child(progress_bar(bar_fraction(s, &phase), phase_animating(s)))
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
                ..DaemonStatus::default()
            },
            ..Default::default()
        }
    }

    type SpeedConfigGuard = crate::tests::ConfigGuard;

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
        let _config = SpeedConfigGuard::new();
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
    fn stop_button_key_and_close_all_dispatch_stop() {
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

        // Stop button halts speech but keeps the overlay open.
        let (x, y) = rt.find("stop").expect("stop button");
        assert!((0.0..=MINI_SIZE.0).contains(&x), "stop inside width");
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::Stop)),
            "stop button"
        );
        assert!(
            quit_rx.try_recv().is_err(),
            "stop must not quit the overlay"
        );

        // The `s` shortcut does the same.
        rt.key(KeyEvent {
            key: Key::Text("s".into()),
            mods: Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::Stop)), "s key");

        // Close quits the overlay WITHOUT stopping daemon speech.
        let (cx, cy) = rt.find("close").unwrap();
        rt.pointer_down(cx, cy);
        rt.pointer_up(cx, cy);
        rt.frame(1.0 / 60.0);
        assert!(rx.try_recv().is_err(), "close must not send Stop");
        assert!(quit_rx.try_recv().is_ok(), "close quits overlay");

        // Mic/Interrupt button sends Interrupt (barge-in) without quitting.
        let (mx, my) = rt.find("interrupt").expect("interrupt button");
        rt.pointer_down(mx, my);
        rt.pointer_up(mx, my);
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::Interrupt)),
            "interrupt button"
        );
        assert!(quit_rx.try_recv().is_err(), "interrupt must not quit");
    }

    #[test]
    fn play_after_stop_replays_last_text_and_idle_without_text_resumes() {
        let (tx, rx) = mpsc::channel();
        // Idle, nothing queued, but a previous capture exists: Play re-speaks it.
        let state = UiState {
            action_tx: Some(tx.clone()),
            last_text: Some("Hello again".into()),
            ..Default::default()
        };
        let mut rt = runtime(state);
        rt.frame(0.0);
        let (x, y) = rt.find("toggle").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::Speak { text, .. }) if text == "Hello again"),
            "idle Play must re-speak the last text"
        );

        // Idle with nothing ever read: Play falls back to Resume (no-op in
        // the daemon, but harmless and keeps the gesture consistent).
        let state = UiState {
            action_tx: Some(tx),
            ..Default::default()
        };
        let mut rt = runtime(state);
        rt.frame(0.0);
        let (x, y) = rt.find("toggle").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::Resume)));
    }

    #[test]
    fn mini_player_speed_button_dispatches_set_speed() {
        let _config = SpeedConfigGuard::new();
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
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.25).abs() < f32::EPSILON),
            "cycles from the daemon-reported 1.0x"
        );
        // After the daemon echoes the new speed in its status, the next
        // click cycles from THERE (not from a local counter that resets
        // every time the overlay opens).
        rt.update(|s, _| s.status.speed = 1.25);
        rt.frame(0.0);
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.5).abs() < f32::EPSILON),
            "cycles from the daemon-reported 1.25x"
        );
        // And the choice was persisted for the next session.
        let saved =
            pex_core::config::PexConfig::load_from(&pex_core::config::PexConfig::config_path())
                .expect("config saved by speed click");
        assert!((saved.default_speed - 1.5).abs() < f32::EPSILON);

        // A rapid second click before the next status poll advances from
        // the optimistic speed (1.5 -> 2.0) instead of repeating 1.5.
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 2.0).abs() < f32::EPSILON),
            "rapid click must advance optimistically"
        );
    }

    #[test]
    fn overlay_has_no_prev_next_chunk_controls() {
        // Chunk stepping was removed from the overlay: chunks are internal
        // synthesis units, so the buttons only skipped a few unpredictable
        // seconds. Navigation lives in Studio and the CLI.
        let state = UiState { ..test_state() };
        let mut rt = runtime(state);
        rt.frame(0.0);
        assert!(rt.find("prev-chunk").is_none());
        assert!(rt.find("next-chunk").is_none());
        assert!(rt.find("toggle").is_some());
        assert!(rt.find("stop").is_some());
    }

    #[test]
    fn keyboard_shortcuts_toggle_and_close_without_chunk_navigation() {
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

        // Chunk-navigation keys were removed with the Prev/Next buttons:
        // they must dispatch nothing now.
        for key in [
            Key::Right,
            Key::Left,
            Key::Text("n".into()),
            Key::Text("p".into()),
        ] {
            rt.key(KeyEvent {
                key,
                mods: Mods::default(),
            });
            rt.frame(1.0 / 60.0);
            assert!(rx.try_recv().is_err(), "nav key must be inert");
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
        // Escape closes the overlay without stopping daemon speech.
        assert!(rx.try_recv().is_err());
        assert!(quit_rx.try_recv().is_ok());

        // `i` shortcut triggers barge-in Interrupt.
        rt.key(KeyEvent {
            key: Key::Text("i".into()),
            mods: Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::Interrupt)));
    }

    #[test]
    fn state_label_surfaces_voice_mode_states() {
        let mut s = test_state();
        s.status.phase = DaemonPhase::Idle;
        s.status.playback_state = "idle".into();
        s.status.voice_state = pex_core::ipc::VoiceSessionState::Listening;
        s.status.mic_rms = 0.25;
        assert_eq!(state_label(&s, "Idle"), "Listening · mic 25%");
        s.status.mic_muted = true;
        assert_eq!(state_label(&s, "Idle"), "Mic muted · Press m to unmute");
        s.status.mic_muted = false;
        s.status.voice_state = pex_core::ipc::VoiceSessionState::Transcribing;
        assert_eq!(state_label(&s, "Idle"), "Transcribing...");
    }

    #[test]
    fn voice_hud_mute_speed_captions_and_mic_meter() {
        let _config = SpeedConfigGuard::new();
        let (tx, rx) = mpsc::channel();
        let mut state = test_state();
        state.action_tx = Some(tx);
        state.status.phase = DaemonPhase::Idle;
        state.status.playback_state = "idle".into();
        state.status.voice_state = pex_core::ipc::VoiceSessionState::Listening;
        state.status.mic_rms = 0.42;
        state.status.last_transcript = Some("hello local agent".into());

        assert_eq!(preview_line_text(&state), "You: hello local agent");
        let phase = phase_progress(&state);
        assert_eq!(bar_fraction(&state, &phase), Some(0.42));

        let mut rt = runtime(state);
        rt.on_key = Some(on_key);
        rt.frame(0.0);

        // `m` toggles mute optimistically and dispatches SetMicMuted.
        rt.key(KeyEvent {
            key: Key::Text("m".into()),
            mods: Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(rt.state.status.mic_muted);
        assert!(matches!(
            rx.try_recv(),
            Ok(DaemonRequest::SetMicMuted { muted: true })
        ));
        let muted_phase = phase_progress(&rt.state);
        assert_eq!(bar_fraction(&rt.state, &muted_phase), None);

        // Mute chip click unmutes back.
        let (mx, my) = rt.find("mute").expect("mute chip");
        rt.pointer_down(mx, my);
        rt.pointer_up(mx, my);
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.status.mic_muted);
        assert!(matches!(
            rx.try_recv(),
            Ok(DaemonRequest::SetMicMuted { muted: false })
        ));

        // `[` and `]` step speed by 0.1 and set speed_toast.
        rt.key(KeyEvent {
            key: Key::Text("]".into()),
            mods: Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.1).abs() < 1e-4)
        );
        assert_eq!(rt.state.speed_toast.as_deref(), Some("Speed 1.1×"));
        assert_eq!(chapter_label(&rt.state), "Speed 1.1×");

        rt.key(KeyEvent {
            key: Key::Text("[".into()),
            mods: Mods::default(),
        });
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.0).abs() < 1e-4)
        );
        assert_eq!(rt.state.speed_toast.as_deref(), Some("Speed 1.0×"));
        assert!(rt.state.speed_toast_until.is_some());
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

    #[test]
    fn step_speed_guards_non_finite_and_error_suppresses_stale_bar_and_animation() {
        let _config = SpeedConfigGuard::new();
        let (tx, rx) = mpsc::channel();
        let mut s = test_state();
        s.action_tx = Some(tx);
        s.status.speed = f32::NAN;
        step_speed(&mut s, 0.1);
        assert!((s.status.speed - 1.1).abs() < 1e-4, "{}", s.status.speed);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.1).abs() < 1e-4)
        );

        s.status.speed = 0.0;
        step_speed(&mut s, -0.1);
        assert!((s.status.speed - 0.9).abs() < 1e-4, "{}", s.status.speed);
        assert!(rx.try_recv().is_ok());

        s.status.phase = DaemonPhase::LoadingModel;
        s.status.voice_state = pex_core::ipc::VoiceSessionState::Listening;
        s.status.mic_rms = f32::NAN;
        let phase = phase_progress(&s);
        assert_eq!(bar_fraction(&s, &phase), None);
        assert!(phase_animating(&s));

        s.status.mic_rms = 0.5;
        s.error = Some("daemon down".into());
        let err_phase = phase_progress(&s);
        assert_eq!(bar_fraction(&s, &err_phase), None);
        assert!(!phase_animating(&s));
    }

    #[test]
    fn voice_hud_injecting_partial_caption_agent_badge_and_clipboard_fallback() {
        let mut s = test_state();
        s.status.phase = DaemonPhase::Idle;
        s.status.playback_state = "idle".into();
        s.status.total_chunks = 0;
        s.status.total_sentences = 0;
        s.status.voice_state = pex_core::ipc::VoiceSessionState::Injecting;
        s.status.last_target_app = Some("kitty".into());
        s.status.active_agent = Some("claude".into());
        assert_eq!(state_label(&s, "Idle"), "Inserting into kitty\u{2026}");
        assert!(phase_animating(&s));

        // Partial transcript overrides idle/final transcript while listening.
        s.status.voice_state = pex_core::ipc::VoiceSessionState::Listening;
        s.status.last_transcript = Some("old final".into());
        s.status.partial_transcript = Some("live partial words".into());
        assert_eq!(preview_line_text(&s), "You: live partial words");

        // Clipboard-only fallback is surfaced unmistakably in both chapter and preview lines.
        s.status.voice_state = pex_core::ipc::VoiceSessionState::Idle;
        s.status.partial_transcript = None;
        s.status.inject_status = Some("Copied to clipboard (wtype unavailable)".into());
        assert_eq!(chapter_label(&s), "Copied to clipboard (wtype unavailable)");
        assert_eq!(
            preview_line_text(&s),
            "Copied to clipboard (wtype unavailable)"
        );

        let mut rt = runtime(s);
        rt.frame(0.0);
        assert!(rt.find("active-agent-badge").is_some());
        let texts: Vec<_> = rt
            .elements()
            .into_iter()
            .filter(|e| !e.exiting)
            .filter_map(|e| e.text)
            .collect();
        assert!(texts.iter().any(|t| t == "claude"), "{texts:?}");
    }

    #[test]
    fn voice_hud_cancelled_dictation_tone_and_long_partial_truncation() {
        let mut s = test_state();
        s.status.phase = DaemonPhase::Idle;
        s.status.playback_state = "idle".into();
        s.status.total_chunks = 0;
        s.status.total_sentences = 0;

        // Long live partial transcripts truncate cleanly with ellipsis.
        s.status.voice_state = pex_core::ipc::VoiceSessionState::Listening;
        s.status.partial_transcript = Some(
            "this is a very long live rolling partial transcript that definitely exceeds the mini player caption width limit"
                .into(),
        );
        let partial_line = preview_line_text(&s);
        assert!(partial_line.starts_with("You: "), "{partial_line}");
        assert!(partial_line.ends_with("..."), "{partial_line}");
        assert!(
            partial_line.chars().count() <= "You: ".len() + PREVIEW_CHARS + 3,
            "{partial_line}"
        );

        // Single huge word still truncates cleanly instead of overflowing.
        s.status.partial_transcript = Some("x".repeat(120));
        let word_line = preview_line_text(&s);
        assert!(word_line.ends_with("..."), "{word_line}");
        assert_eq!(word_line.chars().count(), "You: ".len() + PREVIEW_CHARS + 3);

        // Cancelled dictation uses amber/neutral status instead of green insertion tone.
        s.status.partial_transcript = None;
        s.status.voice_state = pex_core::ipc::VoiceSessionState::Idle;
        s.status.inject_status = Some("Dictation cancelled".into());
        assert!(dictation_cancelled(&s));
        assert_eq!(chapter_label(&s), "Dictation cancelled");
        assert_eq!(preview_line_text(&s), "Dictation cancelled");

        let mut rt = runtime(s);
        rt.frame(0.0);
        assert!(rt.find("status-dot").is_some());

        // Normal insertion status is not flagged as cancelled.
        rt.update(|st, _| {
            st.status.voice_state = pex_core::ipc::VoiceSessionState::Injecting;
            st.status.inject_status = Some("Inserted into kitty".into());
        });
        assert!(!dictation_cancelled(&rt.state));
        assert_eq!(state_label(&rt.state, "Idle"), "Inserted into kitty");
    }
}
