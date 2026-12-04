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
    use super::actions::preview_voice;
    use super::*;
    use pex_core::catalog::EngineKind;
    use pex_text::rules::prepare_speech;
    use rune::{Env, Runtime};
    use std::cell::{Cell, RefCell};

    fn click(rt: &mut Runtime<StudioState>, key: &str) {
        let (x, y) = rt.find(key).unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
    }

    /// Click a row, scrolling the built-in voice list until the row is inside its viewport.
    fn click_voice(rt: &mut Runtime<StudioState>, key: &str) {
        let (sx, sy) = {
            let [x, y, w, h] = rt.presented("voices-scroll").expect("voices-scroll").0;
            (x + w * 0.5, y + h * 0.5)
        };
        rt.set_wheel_glide(false);
        for _ in 0..40 {
            let [_, top, _, height] = rt.presented(key).expect("the voice row").0;
            let [_, scroll_top, _, scroll_height] =
                rt.presented("voices-scroll").expect("voices-scroll").0;
            if top >= scroll_top - 0.5 && top + height <= scroll_top + scroll_height + 0.5 {
                break;
            }
            // A negative delta scrolls the list down (toward later rows).
            rt.wheel(sx, sy, if top > scroll_top { -40.0 } else { 40.0 });
            rt.frame(1.0 / 60.0);
        }
        click(rt, key);
    }

    /// Restores the user's real config file on disk when the test ends, even on panic.
    ///
    /// Tests run in parallel on one machine with one real config file, so the whole
    /// read-modify-restore sequence holds [`CONFIG_LOCK`]: without it one test's restore can
    /// land in the middle of another test's write.
    static CONFIG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct ConfigGuard {
        path: std::path::PathBuf,
        previous: Option<Vec<u8>>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl ConfigGuard {
        fn new() -> Self {
            let lock = CONFIG_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let path = PexConfig::config_path();
            let previous = std::fs::read(&path).ok();
            Self {
                path,
                previous,
                _lock: lock,
            }
        }
    }

    impl Drop for ConfigGuard {
        fn drop(&mut self) {
            match &self.previous {
                Some(bytes) => {
                    if let Some(parent) = self.path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let _ = std::fs::write(&self.path, bytes);
                }
                None => {
                    let _ = std::fs::remove_file(&self.path);
                }
            }
        }
    }

    /// Every built-in voice row that renders with the selected `"✓  "` prefix.
    fn selected_builtin_rows(rt: &Runtime<StudioState>) -> Vec<String> {
        rt.elements()
            .into_iter()
            .filter(|element| !element.exiting && element.role == "text")
            .filter_map(|element| element.text)
            .filter(|text| text.starts_with("✓  "))
            .collect()
    }

    /// Every text element in the tree, used to count the check marks of cloned rows.
    fn texts(rt: &Runtime<StudioState>) -> Vec<String> {
        rt.elements()
            .into_iter()
            .filter(|element| !element.exiting && element.role == "text")
            .filter_map(|element| element.text)
            .collect()
    }

    /// The text shown by the element keyed `key`, such as the selected-voice metadata card.
    fn text_of(rt: &Runtime<StudioState>, key: &str) -> String {
        rt.elements()
            .into_iter()
            .find(|element| !element.exiting && element.key.as_deref() == Some(key))
            .and_then(|element| element.text)
            .unwrap_or_default()
    }

    fn cloned_profile(id: &str, name: &str, engine: EngineKind) -> pex_core::voices::VoiceProfile {
        pex_core::voices::VoiceProfile {
            id: id.to_string(),
            name: name.to_string(),
            engine,
            reference_audio: std::path::PathBuf::from("/tmp/pex-reference.wav"),
            reference_text: Some("reference transcript".into()),
            created_unix_secs: 0,
        }
    }

    /// A Voices tab runtime showing exactly one saved clone.
    fn voices_with_clone(
        profile: pex_core::voices::VoiceProfile,
        model: &str,
        voice: &str,
    ) -> Runtime<StudioState> {
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(
            StudioState {
                tab: StudioTab::Voices,
                cloned_voices: vec![profile],
                ..Default::default()
            },
            studio_view,
            (1440.0, 900.0),
            env,
        );
        rt.update(|s, _| {
            s.config.default_model = model.to_string();
            s.config.default_voice = voice.to_string();
        });
        rt.frame(0.0);
        rt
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
        let _config = ConfigGuard::new();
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

        let selection = RefCell::new((String::new(), String::new()));
        let selected = |rt: &mut Runtime<StudioState>| {
            rt.update(|s, _| {
                *selection.borrow_mut() = (
                    s.config.default_model.clone(),
                    s.config.default_voice.clone(),
                );
            });
            selection.borrow().clone()
        };

        click_voice(&mut rt, "curated-voice-kokoro-82m-fp32-bf_emma");
        assert_eq!(
            selected(&mut rt),
            ("kokoro-82m-fp32".to_string(), "bf_emma".to_string())
        );

        click_voice(&mut rt, "curated-voice-qwen3-tts-0.6b-default");
        assert_eq!(
            selected(&mut rt),
            ("qwen3-tts-0.6b".to_string(), "default".to_string())
        );
    }

    #[test]
    fn studio_voices_tab_highlights_exactly_one_builtin_row() {
        for (model, voice) in [
            ("kokoro-82m-fp32", "bf_emma"),
            ("kokoro-82m-int8", "bf_emma"),
            ("kokoro-82m-int8", "af_heart"),
            ("piper-en-us-lessac", "default"),
            ("qwen3-tts-0.6b", "default"),
            ("f5-tts-fp16", "reference"),
            ("chatterbox-turbo", "reference"),
        ] {
            let env = Env {
                system_dark: true,
                scale: 1.0,
            };
            let mut rt = Runtime::new(
                StudioState {
                    tab: StudioTab::Voices,
                    ..Default::default()
                },
                studio_view,
                (1440.0, 900.0),
                env,
            );
            rt.update(|s, _| {
                s.config.default_model = model.to_string();
                s.config.default_voice = voice.to_string();
                s.cloned_voices.clear();
            });
            rt.frame(0.0);
            let selected = selected_builtin_rows(&rt);
            assert_eq!(
                selected.len(),
                1,
                "{model} / {voice} highlighted {} rows: {selected:?}",
                selected.len()
            );
            assert!(
                selected[0].ends_with(&format!(" · {voice}")),
                "{model} / {voice} highlighted {:?}",
                selected[0]
            );
        }
    }

    #[test]
    fn cloned_profile_named_default_does_not_steal_a_builtin_voice() {
        let _config = ConfigGuard::new();
        let mut rt = voices_with_clone(
            cloned_profile("default", "Default Clone", EngineKind::F5Tts),
            "piper-en-us-lessac",
            "default",
        );

        // Piper ships a curated voice called "default", so only its row is highlighted and the
        // metadata describes Piper, not the F5 clone that happens to reuse the same id.
        let builtin = selected_builtin_rows(&rt);
        assert_eq!(
            builtin,
            vec!["✓  Piper Lessac Medium (ONNX) · default".to_string()]
        );
        let metadata = text_of(&rt, "selected-voice-metadata");
        assert!(
            metadata.contains("Piper Lessac Medium (ONNX)"),
            "metadata describes {metadata:?} instead of the selected Piper voice"
        );
        assert!(
            !metadata.contains("Default Clone"),
            "metadata describes the unselected clone: {metadata:?}"
        );
        assert_eq!(
            texts(&rt).iter().filter(|text| *text == "✓").count(),
            0,
            "the clone row must not be highlighted while Piper owns the selection"
        );

        click(&mut rt, "cloned-voice-default");
        let selection = RefCell::new((String::new(), String::new()));
        rt.update(|s, _| {
            *selection.borrow_mut() = (
                s.config.default_model.clone(),
                s.config.default_voice.clone(),
            );
        });
        assert_eq!(
            *selection.borrow(),
            ("f5-tts-fp16".to_string(), "default".to_string()),
            "clicking the clone must select the clone's engine model"
        );
        assert!(
            selected_builtin_rows(&rt).is_empty(),
            "built-in rows still highlighted: {:?}",
            selected_builtin_rows(&rt)
        );
        assert_eq!(
            texts(&rt).iter().filter(|text| *text == "✓").count(),
            1,
            "only the clicked clone row should be highlighted"
        );
        let metadata = text_of(&rt, "selected-voice-metadata");
        assert!(
            metadata.contains("Default Clone") && metadata.contains("engine F5Tts"),
            "metadata describes {metadata:?} instead of the selected clone"
        );
    }

    #[test]
    fn clicking_a_cloned_kokoro_profile_keeps_the_configured_kokoro_model() {
        let _config = ConfigGuard::new();
        let mut rt = voices_with_clone(
            cloned_profile("my-kokoro-clone", "My Kokoro Clone", EngineKind::Kokoro),
            "kokoro-82m-fp32",
            "my-kokoro-clone",
        );
        assert_eq!(
            texts(&rt).iter().filter(|text| *text == "✓").count(),
            1,
            "the clone owns the selection"
        );

        click(&mut rt, "cloned-voice-my-kokoro-clone");
        let selection = RefCell::new(String::new());
        rt.update(|s, _| *selection.borrow_mut() = s.config.default_model.clone());
        assert_eq!(
            *selection.borrow(),
            "kokoro-82m-fp32",
            "clicking a Kokoro clone must not downgrade FP32 to kokoro-82m-int8"
        );
    }

    #[test]
    fn selecting_an_uninstalled_voice_does_not_overwrite_the_saved_config() {
        let _config = ConfigGuard::new();
        let Some(uninstalled) = curated_catalog().into_iter().find(|model| {
            !model.is_installed(&PexConfig::models_dir()) && !model.voices.is_empty()
        }) else {
            return;
        };

        // A sentinel on disk: the click must select in memory without replacing it.
        let sentinel = PexConfig {
            default_model: "sentinel-model-not-in-catalog".to_string(),
            ..PexConfig::default()
        };
        sentinel.save_to(&PexConfig::config_path()).unwrap();

        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(
            StudioState {
                tab: StudioTab::Voices,
                ..Default::default()
            },
            studio_view,
            (1440.0, 900.0),
            env,
        );
        rt.update(|s, _| {
            s.config = sentinel.clone();
            s.cloned_voices.clear();
        });
        rt.frame(0.0);

        click_voice(
            &mut rt,
            &format!("curated-voice-{}-{}", uninstalled.id, uninstalled.voices[0]),
        );

        let selected = RefCell::new((String::new(), String::new(), String::new()));
        rt.update(|s, _| {
            *selected.borrow_mut() = (
                s.config.default_model.clone(),
                s.config.default_voice.clone(),
                s.message.clone(),
            );
        });
        assert_eq!(
            (selected.borrow().0.as_str(), selected.borrow().1.as_str()),
            (uninstalled.id.as_str(), uninstalled.voices[0].as_str()),
            "an uninstalled voice must still be selected in memory"
        );
        assert!(
            selected.borrow().2.contains("install")
                && selected.borrow().2.contains(&uninstalled.display_name),
            "message {:?} should tell the user to install {}",
            selected.borrow().2,
            uninstalled.display_name
        );
        let on_disk = PexConfig::load_from(&PexConfig::config_path()).unwrap();
        assert_eq!(
            (
                on_disk.default_model.as_str(),
                on_disk.default_voice.as_str()
            ),
            ("sentinel-model-not-in-catalog", "af_heart"),
            "config.toml must not be rewritten with an uninstalled model"
        );
    }

    #[test]
    fn preview_voice_refuses_an_uninstalled_model() {
        let Some(uninstalled) = curated_catalog()
            .into_iter()
            .find(|model| !model.is_installed(&PexConfig::models_dir()))
        else {
            return;
        };
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(
            StudioState {
                tab: StudioTab::Voices,
                ..Default::default()
            },
            studio_view,
            (860.0, 560.0),
            env,
        );
        let (tx, rx) = std::sync::mpsc::channel();
        let message = RefCell::new(String::new());
        rt.update(|s, rune_tx| {
            s.action_tx = Some(tx.clone());
            s.config.default_model = uninstalled.id.clone();
            preview_voice(s, rune_tx);
            *message.borrow_mut() = s.message.clone();
        });
        assert!(
            rx.try_recv().is_err(),
            "preview must not ask the daemon to speak an uninstalled model"
        );
        assert!(
            message.borrow().contains("not installed")
                && message.borrow().contains(&uninstalled.display_name),
            "message {:?} should name {}",
            message.borrow(),
            uninstalled.display_name
        );
    }

    /// Layout rects `[x, y, w, h]` of the Voices sidebar card and its scroll viewport.
    fn voices_layout(size: (f32, f32)) -> ([f32; 4], [f32; 4], [f32; 4]) {
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(
            StudioState {
                tab: StudioTab::Voices,
                ..Default::default()
            },
            studio_view,
            size,
            env,
        );
        rt.frame(0.0);
        let card = rt
            .presented("voices-left")
            .expect("voices-left has a layout")
            .0;
        let scroll = rt
            .presented("voices-scroll")
            .expect("voices-scroll has a layout")
            .0;
        let seventh = rt
            .presented("curated-voice-kokoro-82m-fp16-am_adam")
            .expect("the 7th curated voice has a layout")
            .0;
        (card, scroll, seventh)
    }

    #[test]
    fn voices_scroll_fills_left_card_height() {
        for size in [(1440.0, 900.0), (860.0, 560.0)] {
            let (card, scroll, seventh) = voices_layout(size);
            let card_bottom = card[1] + card[3];
            let scroll_bottom = scroll[1] + scroll[3];
            // Card padding is 14 horizontally and 12 vertically, so the scroll viewport is inset
            // by exactly that and reaches the card's bottom padding instead of stopping at 240.
            assert!(
                (scroll[0] - (card[0] + 14.0)).abs() < 0.6,
                "{size:?}: voices-scroll x {} should be card x {} + 14",
                scroll[0],
                card[0]
            );
            assert!(
                (scroll[2] - (card[2] - 28.0)).abs() < 0.6,
                "{size:?}: voices-scroll width {} should be card width {} - 28",
                scroll[2],
                card[2]
            );
            assert!(
                (scroll_bottom - (card_bottom - 12.0)).abs() < 0.6,
                "{size:?}: voices-scroll bottom {scroll_bottom} should sit flush with the card's bottom padding ({} - 12)",
                card_bottom
            );
            assert!(
                scroll[3] > 240.0,
                "{size:?}: voices-scroll height {} should fill the card, not stay pinned at 240",
                scroll[3]
            );
            // The row that used to be cut in half must fit inside the viewport.
            assert!(
                seventh[1] + seventh[3] <= scroll_bottom + 0.6,
                "{size:?}: 7th curated voice bottom {} should be inside the voices-scroll viewport bottom {scroll_bottom}",
                seventh[1] + seventh[3]
            );
        }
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
        let _config = ConfigGuard::new();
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
        click(&mut rt, "default-kokoro-82m-fp32");
        let selected = RefCell::new((String::new(), String::new()));
        rt.update(|s, _| {
            *selected.borrow_mut() = (
                s.config.default_model.clone(),
                s.config.default_voice.clone(),
            );
        });
        assert_eq!(selected.borrow().0, "kokoro-82m-fp32");
        // The voice follows the model, so a single (model, voice) pair stays selected.
        assert!(
            curated_catalog()
                .iter()
                .find(|m| m.id == "kokoro-82m-fp32")
                .is_some_and(|m| m.voices.contains(&selected.borrow().1)),
            "voice {:?} is not a curated voice of kokoro-82m-fp32",
            selected.borrow().1
        );
    }
}
