//! Pex Studio window: document reader, speech rules, voices, and model setup.

use std::sync::{OnceLock, mpsc::Sender};

use pex_core::catalog::{EngineKind, ModelSpec, curated_catalog};
use pex_core::config::PexConfig;
use pex_core::ipc::{DaemonRequest, DaemonStatus};
use pex_core::voices::{VoiceProfile, VoiceStore};
use pex_text::ingest::{self, Document};
use pex_text::rules::RulesConfig;
use rune::{AppSpec, Cx, El, TextEdit, col};

use crate::theme::stitch_theme;

mod actions;
mod bar;
mod header;
pub mod jobs;
mod models;
mod reader;
mod rules;
pub mod run;
mod voices;
mod widgets;

pub use jobs::StudioJob;

/// Serializes tests that write the real bookmarks file (clicking chunks and
/// restoring positions) so they cannot clobber each other's saved state.
#[cfg(test)]
pub(super) static BOOKMARKS_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Process-wide cache of the curated model catalog so Studio views and actions never
/// re-allocate dozens of `ModelSpec` strings per rebuild.
pub(super) fn cached_catalog() -> &'static [ModelSpec] {
    static CATALOG: OnceLock<Vec<ModelSpec>> = OnceLock::new();
    CATALOG.get_or_init(curated_catalog)
}

#[derive(Clone)]
pub struct StudioState {
    pub tab: StudioTab,
    pub status: DaemonStatus,
    pub document: Document,
    pub selected_chapter: usize,
    /// Single-line source path / URL field.
    pub target: TextEdit,
    /// Multi-line area for pasting text to read.
    pub paste_text: TextEdit,
    /// Which input mode Reader shows: false = file/URL, true = paste text.
    pub source_paste_mode: bool,
    pub rule_test: TextEdit,
    /// Inline editor inputs for adding pronunciation and app rules.
    pub rule_pattern: TextEdit,
    pub rule_replacement: TextEdit,
    pub rule_app_id: TextEdit,
    pub rule_model: TextEdit,
    pub rule_voice: TextEdit,
    /// Inline form for registering a cloned voice profile.
    pub new_voice_name: TextEdit,
    pub new_voice_ref: TextEdit,
    pub new_voice_transcript: TextEdit,
    pub new_voice_engine: EngineKind,
    pub confirm_remove_voice: Option<String>,
    pub voices_show_all: bool,
    pub show_all_models: bool,
    pub active_chunk_override: Option<usize>,
    pub rules: RulesConfig,
    pub config: PexConfig,
    /// True when config.toml exists but could not be parsed: the file is
    /// preserved and Studio refuses to overwrite it until the user fixes it.
    pub config_corrupt: bool,
    /// True when rules.toml exists but could not be parsed: preserved until fixed.
    pub rules_corrupt: bool,
    pub cloned_voices: Vec<VoiceProfile>,
    /// True while a file drag is hovering over Studio (drop affordance).
    pub drop_hover: bool,
    pub message: String,
    /// Model id awaiting a second click before its files are deleted.
    pub confirm_remove: Option<String>,
    /// Sequence stamps for async load/capture results: only the completion
    /// of the most recently issued request may replace the document.
    pub load_seq: u64,
    pub capture_seq: u64,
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
        Self::with_config(PexConfig::default())
    }
}

impl StudioState {
    /// Load Studio's on-disk config/rules/voices, surfacing (not swallowing)
    /// every parse error: Studio can save over all three files, so the user
    /// must know a file is being treated as empty before they overwrite it.
    pub fn load() -> Self {
        match PexConfig::load_or_default() {
            Ok(config) => Self::build(config, false, Vec::new()),
            Err(error) => Self::build(
                PexConfig::default(),
                true,
                vec![format!("config.toml could not be loaded ({error})")],
            ),
        }
    }

    /// Build the initial state from an already-loaded config, so tests can pass
    /// `PexConfig::default()` instead of reading the developer's on-disk config.
    pub fn with_config(config: PexConfig) -> Self {
        Self::build(config, false, Vec::new())
    }

    fn build(
        config_override: PexConfig,
        config_corrupt: bool,
        mut load_warnings: Vec<String>,
    ) -> Self {
        let mut rules_corrupt = false;
        let rules = RulesConfig::load_or_default().unwrap_or_else(|error| {
            rules_corrupt = true;
            load_warnings.push(format!("rules.toml could not be loaded ({error})"));
            RulesConfig::default()
        });
        let cloned_voices = VoiceStore::load_or_default()
            .map(|store| store.voices)
            .unwrap_or_else(|error| {
                load_warnings.push(format!("voices.json could not be loaded ({error})"));
                Vec::new()
            });
        let has_installed_model = curated_catalog()
            .iter()
            .any(|model| model.is_installed(&PexConfig::models_dir()));
        let mut status = crate::player::UiState::default().status;
        if config_override.default_speed.is_finite() && config_override.default_speed > 0.0 {
            status.speed = config_override.default_speed;
        }
        Self {
            tab: if has_installed_model {
                StudioTab::Reader
            } else {
                StudioTab::Models
            },
            status,
            document: ingest::ingest_markdown(
                "Welcome to Pex",
                "Sample text",
                "# Welcome to Pex\n\nThis sample chapter is ready to read. Paste text or enter a local file path above to load another document.\n\n## About Pex\n\nPex turns text into speech and can apply your pronunciation and reading rules.",
            ),
            selected_chapter: 0,
            target: TextEdit::default(),
            paste_text: TextEdit::default(),
            source_paste_mode: false,
            rule_test: TextEdit::default(),
            rule_pattern: TextEdit::default(),
            rule_replacement: TextEdit::default(),
            rule_app_id: TextEdit::default(),
            rule_model: TextEdit::default(),
            rule_voice: TextEdit::default(),
            new_voice_name: TextEdit::default(),
            new_voice_ref: TextEdit::default(),
            new_voice_transcript: TextEdit::default(),
            new_voice_engine: EngineKind::F5Tts,
            confirm_remove_voice: None,
            voices_show_all: false,
            show_all_models: false,
            active_chunk_override: None,
            rules,
            config: config_override,
            config_corrupt,
            rules_corrupt,
            cloned_voices,
            drop_hover: false,
            message: if load_warnings.is_empty() {
                "Ready".into()
            } else {
                format!(
                    "Warning: {}; fix the file before saving — it is preserved until then",
                    load_warnings.join("; ")
                )
            },
            confirm_remove: None,
            load_seq: 0,
            capture_seq: 0,
            action_tx: None,
            job_tx: None,
        }
    }

    fn send(&self, req: DaemonRequest) {
        if let Some(tx) = &self.action_tx {
            let _ = tx.send(req);
        }
    }
}

// -------------------------------------------------------------------- window

fn studio_view(s: &StudioState, cx: &mut Cx<StudioState>) -> El {
    crate::theme::set_system_dark(cx.system_dark());
    let st = stitch_theme();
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
        .on_drop_files(
            |s: &mut StudioState, files: &[std::path::PathBuf], tx: &mut rune::Tx| {
                let Some(path) = files.first() else { return };
                s.tab = StudioTab::Reader;
                s.target.text = path.display().to_string();
                s.message = format!("Loading {}...", path.display());
                actions::load_document(s, tx);
            },
        )
        .on_drop_hover(|s: &mut StudioState, over: bool, _: &mut rune::Tx| {
            s.drop_hover = over;
            if over {
                s.message = "Drop a document to load it".into();
            }
        })
        .accepts_extensions(&["md", "markdown", "txt", "epub", "pdf", "html", "htm"])
        .on_drop_rejected(
            |s: &mut StudioState, files: &[std::path::PathBuf], _: &mut rune::Tx| {
                if let Some(path) = files.first() {
                    s.message = format!(
                        "Can't read {} — drop a .md, .txt, .epub, .pdf, or .html file",
                        path.display()
                    );
                }
            },
        )
        .child(header::view(s, &st))
        .child(content)
        .child(bar::view(s, &st))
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
    use pex_core::ipc::DaemonPhase;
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
    pub(super) static CONFIG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
        // with_config keeps the test off the developer's disk config; the
        // initial tab still depends on whether a model is installed on the
        // host, so set it explicitly (this test is about tab switching).
        let mut state = StudioState::with_config(PexConfig::default());
        state.tab = StudioTab::Reader;
        let mut rt = Runtime::new(state, studio_view, (860.0, 560.0), env);
        rt.frame(0.0);
        let tab = Cell::new(StudioTab::Models);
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
        // Speed/offload pills persist immediately, so this click writes the
        // real config file; hold the guard (which serializes config tests).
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
            ("kokoro-82m-fp16", "af_heart"),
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
            metadata.contains("Default Clone") && metadata.contains("engine F5-TTS"),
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
            .presented("curated-voice-kokoro-82m-fp32-am_michael")
            .expect("the 7th curated voice has a layout")
            .0;
        (card, scroll, seventh)
    }

    /// A warm worker: a model is loaded, its RSS is known, and the idle lease is counting down.
    fn warm_status() -> DaemonStatus {
        DaemonStatus {
            pid: 7,
            loaded_model: Some("kokoro-82m-fp32".into()),
            worker_pid: Some(99),
            model_state: "idle_countdown".into(),
            idle_remaining_secs: Some(52),
            playback_state: "idle".into(),
            phase: DaemonPhase::Idle,
            unload_in_secs: Some(52),
            worker_rss_mb: Some(88),
            ..DaemonStatus::default()
        }
    }

    fn studio_runtime(
        state: StudioState,
    ) -> (
        Runtime<StudioState>,
        std::sync::mpsc::Receiver<DaemonRequest>,
    ) {
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let mut rt = Runtime::new(state, studio_view, (860.0, 560.0), env);
        rt.update(|s, _| s.action_tx = Some(tx));
        rt.frame(0.0);
        (rt, rx)
    }

    #[test]
    fn lifecycle_pill_reports_status_without_touching_the_daemon() {
        let (rt, rx) = studio_runtime(StudioState {
            status: warm_status(),
            ..Default::default()
        });
        assert_eq!(
            text_of(&rt, "lifecycle-pill-label"),
            "Warm · 88 MB · Unloads in 52s"
        );
        assert!(
            rx.try_recv().is_err(),
            "rendering the status must never ask the daemon for anything"
        );

        let (rt, _rx) = studio_runtime(StudioState::with_config(PexConfig::default()));
        assert_eq!(text_of(&rt, "lifecycle-pill-label"), "Idle · 0 MB");

        // A long message truncates instead of pushing the pill out of the window.
        let (rt, _rx) = studio_runtime(StudioState {
            status: warm_status(),
            message: "Loading a very long model name that would otherwise overflow the header \
                      and hide the lifecycle pill entirely"
                .into(),
            ..Default::default()
        });
        let [px, py, pw, ph] = rt.presented("lifecycle-pill").expect("lifecycle-pill").0;
        // Bound accounts for the pill's >=24px hit target (py(6)); the
        // point of the test is that a long message truncates instead of
        // pushing the pill out of the window width.
        assert!(
            px + pw <= 840.0 && py + ph <= 41.0,
            "lifecycle pill {px}+{pw} x {py}+{ph} escaped the header"
        );
    }

    #[test]
    fn lifecycle_pill_click_drops_the_worker() {
        let (mut rt, rx) = studio_runtime(StudioState {
            status: warm_status(),
            ..Default::default()
        });
        click(&mut rt, "lifecycle-pill");
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::UnloadNow)),
            "clicking the pill must unload the worker now"
        );
        let message = RefCell::new(String::new());
        rt.update(|s, _| *message.borrow_mut() = s.message.clone());
        assert_eq!(*message.borrow(), "Unloading worker...");
    }

    #[test]
    fn bottom_bar_transport_persists_on_every_tab() {
        let (mut rt, rx) = studio_runtime(StudioState::with_config(PexConfig::default()));
        for tab in ["tab-rules", "tab-voices", "tab-models", "tab-reader"] {
            click(&mut rt, tab);
            for key in ["bar-play", "bar-stop", "bar-prev", "bar-next", "bar-speed"] {
                assert!(rt.find(key).is_some(), "{tab}: {key} is missing");
            }
            click(&mut rt, "bar-next");
            assert!(
                matches!(rx.try_recv(), Ok(DaemonRequest::NextChunk)),
                "{tab}: Next must ask for the next chunk"
            );
            click(&mut rt, "bar-prev");
            assert!(
                matches!(rx.try_recv(), Ok(DaemonRequest::PrevChunk)),
                "{tab}: Prev must ask for the previous chunk"
            );
        }
        click(&mut rt, "bar-stop");
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::Stop)));

        // The bar sits inside the window padding instead of overflowing it.
        let [bx, by, bw, bh] = rt.presented("studio-bar").expect("studio-bar").0;
        assert!(
            (bx - 20.0).abs() < 0.6,
            "bar x {bx} should be the window padding"
        );
        assert!(
            (bx + bw - 840.0).abs() < 0.6,
            "bar right {} should respect the window padding",
            bx + bw
        );
        assert!(
            by + bh <= 546.6,
            "bar bottom {} should stay above the window's bottom padding",
            by + bh
        );
    }

    #[test]
    fn bottom_bar_play_pauses_resumes_or_speaks_the_chapter() {
        // Idle: nothing loaded, so Play starts the selected chapter.
        let (mut rt, rx) = studio_runtime(StudioState::with_config(PexConfig::default()));
        click(&mut rt, "bar-play");
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::Speak { .. })),
            "Play on an idle daemon must speak the selected chapter"
        );

        // Playing: Play becomes Pause.
        let (mut rt, rx) = studio_runtime(StudioState {
            status: DaemonStatus {
                playback_state: "playing".into(),
                phase: DaemonPhase::Playing,
                ..warm_status()
            },
            ..Default::default()
        });
        click(&mut rt, "bar-play");
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::Pause)),
            "Play while playing must pause"
        );

        // Paused: Play resumes.
        rt.update(|s, _| {
            s.status.phase = DaemonPhase::Paused;
            s.status.playback_state = "paused".into();
        });
        rt.frame(0.0);
        click(&mut rt, "bar-play");
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::Resume)),
            "Play while paused must resume"
        );
    }

    #[test]
    fn bottom_bar_speed_cycles_and_applies_live() {
        let _config = ConfigGuard::new();
        let (mut rt, rx) = studio_runtime(StudioState::with_config(PexConfig::default()));
        let mut speeds = Vec::new();
        for _ in 0..5 {
            click(&mut rt, "bar-speed");
            let sent = Cell::new(0.0_f32);
            match rx.try_recv() {
                Ok(DaemonRequest::SetSpeed { speed }) => sent.set(speed),
                other => panic!("expected SetSpeed, got {other:?}"),
            }
            let configured = Cell::new(0.0_f32);
            rt.update(|s, _| {
                configured.set(s.config.default_speed);
                // Simulate the daemon echoing the new speed in its next
                // status poll (the cycle reads from status.speed now).
                s.status.speed = sent.get();
            });
            assert!(
                (configured.get() - sent.get()).abs() < f32::EPSILON,
                "config speed {} disagrees with the request {}",
                configured.get(),
                sent.get()
            );
            speeds.push(sent.get());
        }
        // 1.0 is the default, so the cycle runs 1.25 -> 1.5 -> 2.0 -> 0.8 -> 1.0.
        for (got, want) in speeds.iter().zip([1.25, 1.5, 2.0, 0.8, 1.0]) {
            assert!(
                (got - want).abs() < f32::EPSILON,
                "cycled to {got}, want {want}"
            );
        }
    }

    #[test]
    fn studio_with_config_seeds_status_speed_and_desktop_dir_is_xdg_apps() {
        let cfg = PexConfig {
            default_speed: 1.5,
            ..PexConfig::default()
        };
        let state = StudioState::with_config(cfg);
        assert!((state.status.speed - 1.5).abs() < f32::EPSILON);

        if let Ok(apps) = PexConfig::desktop_applications_dir() {
            assert_eq!(
                apps.file_name().and_then(|n| n.to_str()),
                Some("applications")
            );
            assert_ne!(
                apps.parent()
                    .and_then(|n| n.file_name())
                    .and_then(|n| n.to_str()),
                Some("pex"),
                "desktop applications dir must not nest under data_dir()/pex: {apps:?}"
            );
        }
    }

    #[test]
    fn bottom_bar_chunk_counter_uses_reported_chunks() {
        let (rt, _rx) = studio_runtime(StudioState::with_config(PexConfig::default()));
        assert_eq!(text_of(&rt, "bar-chunk"), "Ready");

        let (rt, _rx) = studio_runtime(StudioState {
            status: DaemonStatus {
                current_chunk: 3,
                total_chunks: 24,
                ..warm_status()
            },
            ..Default::default()
        });
        assert_eq!(text_of(&rt, "bar-chunk"), "3 / 24");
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
