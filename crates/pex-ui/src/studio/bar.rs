//! Persistent bottom playback bar: transport, speed, chunk counter.
//!
//! Pinned to the bottom of the Studio window on every tab, so playback stays one click away
//! while the user is in Rules, Voices, or Models & Setup.

use pex_core::ipc::{DaemonPhase, DaemonRequest};
use rune::{El, TextStyle, Tx, el, row, text};

use crate::theme::StitchTheme;

use super::StudioState;
use super::actions::speak_chapter;

/// Speeds the pill cycles through, slowest first.
const SPEEDS: [f32; 5] = [0.8, 1.0, 1.25, 1.5, 2.0];

// ------------------------------------------------------------------ formatting

pub(super) fn speed_label(speed: f32) -> String {
    if (speed - speed.round()).abs() < 0.001 {
        format!("{speed:.1}x")
    } else {
        format!("{speed}x")
    }
}

pub(super) fn chunk_label(current_chunk: usize, total_chunks: usize) -> String {
    if total_chunks == 0 {
        "Ready".to_string()
    } else {
        format!("{} / {}", current_chunk.min(total_chunks), total_chunks)
    }
}

fn is_playing(s: &StudioState) -> bool {
    s.status.phase == DaemonPhase::Playing
        || s.status.playback_state.eq_ignore_ascii_case("playing")
}

fn is_paused(s: &StudioState) -> bool {
    s.status.phase == DaemonPhase::Paused || s.status.playback_state.eq_ignore_ascii_case("paused")
}

// ------------------------------------------------------------------ callbacks

fn toggle_play(state: &mut StudioState, tx: &mut Tx) {
    if is_playing(state) {
        state.send(DaemonRequest::Pause);
        state.message = "Paused".into();
    } else if is_paused(state) {
        state.send(DaemonRequest::Resume);
        state.message = "Resuming".into();
    } else {
        // Nothing loaded or paused: start the selected chapter.
        speak_chapter(state, tx);
    }
}

fn stop_playback(state: &mut StudioState, _: &mut Tx) {
    state.send(DaemonRequest::Stop);
    state.message = "Stopped".into();
}

fn previous_chunk(state: &mut StudioState, _: &mut Tx) {
    state.send(DaemonRequest::PrevChunk);
    state.message = "Previous chunk".into();
}

fn next_chunk(state: &mut StudioState, _: &mut Tx) {
    state.send(DaemonRequest::NextChunk);
    state.message = "Next chunk".into();
}

/// Cycle `0.8 -> 1.0 -> 1.25 -> 1.5 -> 2.0 -> 0.8`, applied live.
fn cycle_speed(state: &mut StudioState, _: &mut Tx) {
    let current = state.config.default_speed;
    let next = SPEEDS
        .iter()
        .copied()
        .find(|speed| *speed > current + 0.001)
        .unwrap_or(SPEEDS[0]);
    state.config.default_speed = next;
    state.send(DaemonRequest::SetSpeed { speed: next });
    state.message = format!("Speed set to {}", speed_label(next));
}

// -------------------------------------------------------------------- widgets

fn chip(
    st: &StitchTheme,
    key: &str,
    label_txt: &str,
    accent: bool,
    on_click: impl Fn(&mut StudioState, &mut Tx) + 'static,
) -> El {
    let (bg, border_color, fg) = if accent {
        (st.green_fill, st.green_fill, st.dark_text)
    } else {
        (st.btn_bg, st.border, st.text)
    };
    el().key(key)
        .role("button")
        .label(label_txt)
        .hit()
        .px(10.0)
        .py(4.0)
        .radius(9999.0)
        .fill(bg)
        .border(1.0, border_color)
        .on_press_tx(on_click)
        .child(text(label_txt).font(TextStyle::new(11.5, 600.0)).color(fg))
}

// ----------------------------------------------------------------------- view

pub(super) fn view(s: &StudioState, st: &StitchTheme) -> El {
    let play_label = if is_playing(s) { "Pause" } else { "▶ Play" };

    row()
        .key("studio-bar")
        .w_full()
        .center_y()
        .pt(8.0)
        .gap(8.0)
        .border_sides([1.0, 0.0, 0.0, 0.0], st.border)
        .child(chip(st, "bar-play", play_label, true, toggle_play))
        .child(chip(st, "bar-stop", "Stop", false, stop_playback))
        .child(chip(st, "bar-prev", "Prev", false, previous_chunk))
        .child(chip(st, "bar-next", "Next", false, next_chunk))
        .child(chip(
            st,
            "bar-speed",
            &speed_label(s.config.default_speed),
            false,
            cycle_speed,
        ))
        .child(
            text(chunk_label(s.status.current_chunk, s.status.total_chunks))
                .key("bar-chunk")
                .px(8.0)
                .font(TextStyle::new(11.0, 500.0))
                .color(st.text_muted),
        )
        .child(el().grow(1.0))
        .child(
            text("Pex Studio · Local TTS")
                .font(TextStyle::new(11.0, 400.0))
                .color(st.text_muted),
        )
        .child(
            text(concat!("v", env!("CARGO_PKG_VERSION")))
                .font(TextStyle::new(11.0, 400.0))
                .color(st.text_muted),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_label_keeps_one_decimal_for_whole_values() {
        assert_eq!(speed_label(0.8), "0.8x");
        assert_eq!(speed_label(1.0), "1.0x");
        assert_eq!(speed_label(1.25), "1.25x");
        assert_eq!(speed_label(1.5), "1.5x");
        assert_eq!(speed_label(2.0), "2.0x");
    }

    #[test]
    fn chunk_label_is_ready_until_chunks_are_queued() {
        assert_eq!(chunk_label(0, 0), "Ready");
        assert_eq!(chunk_label(3, 24), "3 / 24");
        // A stale chunk index never reports past the queue.
        assert_eq!(chunk_label(9, 4), "4 / 4");
    }
}
