//! Studio header: title bar, tab navigation, daemon status, and the worker lifecycle pill.
//!
//! The lifecycle pill is display-only until it is clicked: polling the status never loads a
//! model and never extends the idle-unload lease.

use pex_core::ipc::{DaemonPhase, DaemonRequest, DaemonStatus};
use rune::{El, TextStyle, Tx, col, el, row, text};

use crate::theme::StitchTheme;

use super::StudioState;
use super::StudioTab;
use super::widgets::studio_tab_button;

// ------------------------------------------------------------- tab switching

pub(super) fn studio_tab(state: &mut StudioState, tab: StudioTab) {
    state.tab = tab;
}

fn studio_reader(state: &mut StudioState, _: &mut Tx) {
    studio_tab(state, StudioTab::Reader);
}

fn studio_rules(state: &mut StudioState, _: &mut Tx) {
    studio_tab(state, StudioTab::Rules);
}

fn studio_voices(state: &mut StudioState, _: &mut Tx) {
    studio_tab(state, StudioTab::Voices);
}

fn studio_models(state: &mut StudioState, _: &mut Tx) {
    studio_tab(state, StudioTab::Models);
}

// ---------------------------------------------------------- lifecycle pill

/// Short, human label for the current activity.
fn phase_label(phase: &DaemonPhase) -> String {
    match phase {
        DaemonPhase::Idle => "Idle",
        DaemonPhase::Capturing => "Capturing",
        DaemonPhase::LoadingModel => "Loading",
        DaemonPhase::Synthesizing => "Synthesizing",
        DaemonPhase::Playing => "Playing",
        DaemonPhase::Paused => "Paused",
        DaemonPhase::Error(_) => "Error",
    }
    .to_string()
}

/// What the lifecycle pill says: no worker at all, a warm worker, or the live activity.
///
/// Reads only the reported [`DaemonStatus`]; nothing here asks the daemon to load anything.
pub(super) fn lifecycle_label(status: &DaemonStatus) -> String {
    let rss = status.worker_rss_mb.unwrap_or(0);
    if status.phase.is_idle()
        && rss == 0
        && status.unload_in_secs.is_none()
        && status.loaded_model.is_none()
    {
        return "Idle · 0 MB".to_string();
    }
    let mut label = if status.phase.is_idle() {
        "Warm".to_string()
    } else {
        phase_label(&status.phase)
    };
    if rss > 0 {
        label.push_str(&format!(" · {rss} MB"));
    }
    if let Some(seconds) = status.unload_in_secs {
        label.push_str(&format!(" · Unloads in {seconds}s"));
    }
    label
}

/// Drop the worker immediately; the only way this pill changes daemon state.
fn unload_now(state: &mut StudioState, _: &mut Tx) {
    let live = state.status.worker_rss_mb.unwrap_or(0) > 0 || state.status.loaded_model.is_some();
    if !live {
        state.message = "Nothing loaded".into();
        return;
    }
    state.send(DaemonRequest::UnloadNow);
    state.message = "Unloading worker...".into();
}

fn lifecycle_pill(s: &StudioState, st: &StitchTheme) -> El {
    let label = lifecycle_label(&s.status);
    let live = s.status.worker_rss_mb.unwrap_or(0) > 0 || s.status.loaded_model.is_some();
    el().key("lifecycle-pill")
        .role("button")
        .label(if live {
            format!("Worker lifecycle: {label}. Click to unload now.")
        } else {
            format!("Worker lifecycle: {label}.")
        })
        .hit()
        .px(9.0)
        .py(6.0)
        .radius(9999.0)
        .center_y()
        .gap(6.0)
        .fill(st.card_nested)
        .border(1.0, st.border)
        .on_press_tx(unload_now)
        .child(
            el().w(5.0)
                .h(5.0)
                .radius(9999.0)
                .fill(if live { st.green } else { st.text_muted }),
        )
        .child(
            text(label)
                .key("lifecycle-pill-label")
                .font(TextStyle::new(11.0, 500.0))
                .color(if live { st.text } else { st.text_muted }),
        )
}

// -------------------------------------------------------------------- header

pub(super) fn view(s: &StudioState, st: &StitchTheme) -> El {
    let idle_badge = match (s.status.model_state.as_str(), s.status.idle_remaining_secs) {
        ("unloaded", _) => "VRAM 0 (unloaded)".to_string(),
        (_, Some(seconds)) => format!("Offload in {seconds}s"),
        _ => s.status.model_state.clone(),
    };

    let title_row = row()
        .w_full()
        .center_y()
        .gap(8.0)
        .child(
            text("Pex Studio")
                .font(TextStyle::new(15.0, 700.0))
                .color(st.text)
                .grow(1.0),
        )
        .child(el().w(6.0).h(6.0).radius(9999.0).fill(st.green))
        .child(
            text(s.message.clone())
                .key("studio-message")
                .truncate()
                .font(TextStyle::new(12.0, 400.0))
                .color(st.text_muted),
        )
        .child(lifecycle_pill(s, st));

    let tabs = row()
        .w_full()
        .center_y()
        .gap(6.0)
        .child(studio_tab_button(
            "tab-reader",
            "Reader",
            s.tab == StudioTab::Reader,
            studio_reader,
        ))
        .child(studio_tab_button(
            "tab-rules",
            "Rules",
            s.tab == StudioTab::Rules,
            studio_rules,
        ))
        .child(studio_tab_button(
            "tab-voices",
            "Voices",
            s.tab == StudioTab::Voices,
            studio_voices,
        ))
        .child(studio_tab_button(
            "tab-models",
            "Models & Setup",
            s.tab == StudioTab::Models,
            studio_models,
        ))
        .child(el().grow(1.0))
        .child(
            text(format!(
                "Daemon · {} · {}",
                s.status.playback_state, idle_badge
            ))
            .key("daemon-status")
            .font(TextStyle::new(11.0, 400.0))
            .color(st.text_muted),
        );

    col().w_full().gap(10.0).child(title_row).child(tabs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn warm() -> DaemonStatus {
        DaemonStatus {
            loaded_model: Some("kokoro-82m-fp32".into()),
            worker_rss_mb: Some(88),
            unload_in_secs: Some(52),
            ..DaemonStatus::default()
        }
    }

    #[test]
    fn lifecycle_label_describes_idle_warm_and_active_workers() {
        // No model, no worker, no lease: nothing is loaded.
        assert_eq!(lifecycle_label(&DaemonStatus::default()), "Idle · 0 MB");
        // A warm worker counting down to an idle unload.
        assert_eq!(lifecycle_label(&warm()), "Warm · 88 MB · Unloads in 52s");
        // A loaded worker with no countdown reports only its memory.
        assert_eq!(
            lifecycle_label(&DaemonStatus {
                unload_in_secs: None,
                ..warm()
            }),
            "Warm · 88 MB"
        );
        // An active worker names what it is doing.
        for (phase, expected) in [
            (DaemonPhase::Playing, "Playing · 88 MB · Unloads in 52s"),
            (
                DaemonPhase::Synthesizing,
                "Synthesizing · 88 MB · Unloads in 52s",
            ),
            (
                DaemonPhase::LoadingModel,
                "Loading · 88 MB · Unloads in 52s",
            ),
            (DaemonPhase::Paused, "Paused · 88 MB · Unloads in 52s"),
        ] {
            assert_eq!(lifecycle_label(&DaemonStatus { phase, ..warm() }), expected);
        }
        // A worker with no reported memory still names the countdown.
        assert_eq!(
            lifecycle_label(&DaemonStatus {
                worker_rss_mb: None,
                ..warm()
            }),
            "Warm · Unloads in 52s"
        );
    }
}
