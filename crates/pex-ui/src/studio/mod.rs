//! Pex Studio window: document reader, speech rules, voices, and model setup.

use std::sync::mpsc::Sender;

use pex_core::catalog::curated_catalog;
use pex_core::config::PexConfig;
use pex_core::ipc::{DaemonRequest, DaemonStatus};
use pex_core::voices::{VoiceProfile, VoiceStore};
use pex_text::ingest::{self, Document};
use pex_text::rules::RulesConfig;
use rune::{AppSpec, Cx, El, TextEdit, TextStyle, Tx, col, el, row, text};

use crate::theme::stitch_theme;

mod actions;
pub mod jobs;
mod models;
mod reader;
mod rules;
pub mod run;
mod voices;
mod widgets;

pub use jobs::StudioJob;

#[derive(Clone)]
pub struct StudioState {
    pub tab: StudioTab,
    pub status: DaemonStatus,
    pub document: Document,
    pub selected_chapter: usize,
    pub target: TextEdit,
    pub rules: RulesConfig,
    pub config: PexConfig,
    pub cloned_voices: Vec<VoiceProfile>,
    pub message: String,
    /// Model id awaiting a second click before its files are deleted.
    pub confirm_remove: Option<String>,
    pub action_tx: Option<Sender<DaemonRequest>>,
    pub job_tx: Option<Sender<StudioJob>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StudioTab {
    Reader,
    Rules,
    Voices,
    Models,
}

impl Default for StudioState {
    fn default() -> Self {
        let config = PexConfig::load_or_default().unwrap_or_default();
        let has_installed_model = curated_catalog()
            .iter()
            .any(|model| model.is_installed(&PexConfig::models_dir()));
        Self {
            tab: if has_installed_model {
                StudioTab::Reader
            } else {
                StudioTab::Models
            },
            status: crate::player::UiState::default().status,
            document: ingest::ingest_markdown(
                "Welcome to Pex",
                "Sample text",
                "# Welcome to Pex\n\nThis sample chapter is ready to read. Paste text or enter a local file path above to load another document.\n\n## About Pex\n\nPex turns text into speech and can apply your pronunciation and reading rules.",
            ),
            selected_chapter: 0,
            target: TextEdit::default(),
            rules: RulesConfig::load_or_default().unwrap_or_default(),
            config,
            cloned_voices: VoiceStore::load_or_default()
                .map(|store| store.voices)
                .unwrap_or_default(),
            message: "Ready".into(),
            confirm_remove: None,
            action_tx: None,
            job_tx: None,
        }
    }
}

impl StudioState {
    fn send(&self, req: DaemonRequest) {
        if let Some(tx) = &self.action_tx {
            let _ = tx.send(req);
        }
    }
}

// ------------------------------------------------------------- tab switching

fn studio_tab(state: &mut StudioState, tab: StudioTab) {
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

// -------------------------------------------------------------------- window

fn studio_view(s: &StudioState, _: &mut Cx<StudioState>) -> El {
    let st = stitch_theme();
    let idle_badge = match (s.status.model_state.as_str(), s.status.idle_remaining_secs) {
        ("unloaded", _) => "VRAM 0 (unloaded)".to_string(),
        (_, Some(seconds)) => format!("Offload in {seconds}s"),
        _ => s.status.model_state.clone(),
    };
    let tabs = row()
        .w_full()
        .center_y()
        .gap(6.0)
        .child(widgets::studio_tab_button(
            "tab-reader",
            "Reader",
            s.tab == StudioTab::Reader,
            studio_reader,
        ))
        .child(widgets::studio_tab_button(
            "tab-rules",
            "Rules",
            s.tab == StudioTab::Rules,
            studio_rules,
        ))
        .child(widgets::studio_tab_button(
            "tab-voices",
            "Voices",
            s.tab == StudioTab::Voices,
            studio_voices,
        ))
        .child(widgets::studio_tab_button(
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

    let content = match s.tab {
        StudioTab::Reader => reader::view(s, &st),
        StudioTab::Rules => rules::view(s, &st),
        StudioTab::Voices => voices::view(s, &st),
        StudioTab::Models => models::view(s, &st),
    };

    col()
        .key("studio-window")
        .w_full()
        .h_full()
        .px(20.0)
        .py(14.0)
        .gap(10.0)
        .fill(st.bg)
        .child(
            row()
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
                        .font(TextStyle::new(12.0, 400.0))
                        .color(st.text_muted),
                ),
        )
        .child(tabs)
        .child(content)
        .child(
            row()
                .w_full()
                .center_y()
                .pt(6.0)
                .child(
                    text("Pex Studio · Local TTS")
                        .grow(1.0)
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                )
                .child(
                    text("v1.0.0")
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                ),
        )
}

pub fn studio_spec() -> AppSpec<StudioState> {
    AppSpec {
        scenes: &[
            ("studio-reader", |s| s.tab = StudioTab::Reader),
            ("studio-rules", |s| s.tab = StudioTab::Rules),
            ("studio-voices", |s| s.tab = StudioTab::Voices),
            ("studio-models", |s| s.tab = StudioTab::Models),
        ],
        ..AppSpec::new(
            "Pex Studio",
            (860.0, 560.0),
            StudioState::default,
            studio_view,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pex_text::rules::prepare_speech;
    use rune::{Env, Runtime};
    use std::cell::{Cell, RefCell};

    fn click(rt: &mut Runtime<StudioState>, key: &str) {
        let (x, y) = rt.find(key).unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
    }

    #[test]
    fn studio_tabs_switch_between_reader_and_rules() {
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(StudioState::default(), studio_view, (860.0, 560.0), env);
        rt.frame(0.0);
        let tab = Cell::new(StudioTab::Reader);
        rt.update(|s, _| tab.set(s.tab));
        assert_eq!(tab.get(), StudioTab::Reader);
        click(&mut rt, "tab-rules");
        rt.update(|s, _| tab.set(s.tab));
        assert_eq!(tab.get(), StudioTab::Rules);
        click(&mut rt, "tab-reader");
        rt.update(|s, _| tab.set(s.tab));
        assert_eq!(tab.get(), StudioTab::Reader);
    }

    #[test]
    fn studio_models_tab_changes_speed_and_offload() {
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(
            StudioState {
                tab: StudioTab::Models,
                ..Default::default()
            },
            studio_view,
            (860.0, 560.0),
            env,
        );
        rt.frame(0.0);
        click(&mut rt, "speed-1-25x");
        click(&mut rt, "offload-120");
        let speed = Cell::new(0.0);
        let offload = Cell::new(0_u64);
        rt.update(|s, _| {
            speed.set(s.config.default_speed);
            offload.set(s.config.idle_unload_secs);
        });
        assert!((speed.get() - 1.25).abs() < f32::EPSILON);
        assert_eq!(offload.get(), 120);
    }

    #[test]
    fn studio_voices_tab_selects_voice_in_config() {
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(StudioState::default(), studio_view, (860.0, 560.0), env);
        rt.frame(0.0);
        click(&mut rt, "tab-voices");
        let tab = Cell::new(StudioTab::Reader);
        rt.update(|s, _| tab.set(s.tab));
        assert_eq!(tab.get(), StudioTab::Voices);

        click(&mut rt, "curated-voice-kokoro-82m-int8-af_bella");
        let selected_voice = RefCell::new(String::new());
        rt.update(|s, _| *selected_voice.borrow_mut() = s.config.default_voice.clone());
        assert_eq!(*selected_voice.borrow(), "af_bella");
    }

    #[test]
    fn strip_markdown_toggle_updates_live_preview() {
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(
            StudioState {
                tab: StudioTab::Rules,
                ..Default::default()
            },
            studio_view,
            (860.0, 560.0),
            env,
        );
        rt.frame(0.0);
        let before = RefCell::new(String::new());
        rt.update(|s, _| {
            *before.borrow_mut() = prepare_speech(
                "# Example heading\nVisit https://example.com and read `cargo test` with k8s.",
                Some("pex-studio"),
                &s.config.hygiene,
                &s.rules,
            )
            .cleaned_text
        });
        click(&mut rt, "strip-markdown");
        let after = RefCell::new(String::new());
        let strip = Cell::new(true);
        rt.update(|s, _| {
            strip.set(s.config.hygiene.strip_markdown);
            *after.borrow_mut() = prepare_speech(
                "# Example heading\nVisit https://example.com and read `cargo test` with k8s.",
                Some("pex-studio"),
                &s.config.hygiene,
                &s.rules,
            )
            .cleaned_text;
        });
        assert!(!strip.get());
        assert_ne!(*before.borrow(), *after.borrow());
    }

    #[test]
    fn studio_models_tab_selects_a_single_default() {
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(
            StudioState {
                tab: StudioTab::Models,
                ..Default::default()
            },
            studio_view,
            (860.0, 560.0),
            env,
        );
        rt.frame(0.0);
        if rt.find("default-kokoro-82m-fp32").is_none() {
            return;
        }
        let previous = RefCell::new(String::new());
        rt.update(|s, _| *previous.borrow_mut() = s.config.default_model.clone());
        click(&mut rt, "default-kokoro-82m-fp32");
        let selected = RefCell::new(String::new());
        rt.update(|s, _| {
            *selected.borrow_mut() = s.config.default_model.clone();
            // Restore the user's config on disk so tests don't mutate it.
            s.config.default_model = previous.borrow().clone();
            let _ = s.config.save_to(&PexConfig::config_path());
        });
        assert_eq!(*selected.borrow(), "kokoro-82m-fp32");
    }
}
