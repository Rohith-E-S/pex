//! Rules tab: hygiene toggles, a live `prepare_speech` preview, and an inline rule tester.

use std::sync::{Mutex, PoisonError};

use pex_core::config::{CodeBlockMode, HygieneConfig};
use pex_core::ipc::DaemonRequest;
use pex_text::rules::{PreparedSpeech, RulesConfig, prepare_speech};
use rune::tok::type_;
use rune::{El, TextStyle, Tx, col, el, row, text, text_input};

use crate::theme::StitchTheme;

use super::StudioState;
use super::actions::{
    cycle_code_mode, load_default_rules, save_configs, toggle_collapse_urls, toggle_strip_markdown,
};
use super::widgets::{studio_button, studio_card, studio_green_button};

/// The built-in phrase the preview falls back to while the test field is empty.
const SAMPLE_PHRASE: &str =
    "# Example heading\nVisit https://example.com and read `cargo test` with k8s.";

/// Everything [`rule_previews`] derived its results from, plus those results.
///
/// `prepare_speech` compiles a fresh `Regex` per pronunciation rule, and the tab rebuilds on
/// every hover and status tick; keeping the last pair means an unrelated rebuild compiles none.
struct CachedRulePreviews {
    test_text: String,
    hygiene: HygieneConfig,
    rules: RulesConfig,
    preview: PreparedSpeech,
    test: PreparedSpeech,
}

static RULE_PREVIEWS: Mutex<Option<CachedRulePreviews>> = Mutex::new(None);

/// The sample and tester previews, recomputed only when the rules or the typed phrase changed.
fn rule_previews(s: &StudioState) -> (PreparedSpeech, PreparedSpeech) {
    let hygiene = &s.config.hygiene;
    let mut cache = RULE_PREVIEWS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(cached) = cache.as_ref()
        && cached.test_text == s.rule_test.text
        && cached.hygiene == *hygiene
        && cached.rules == s.rules
    {
        return (cached.preview.clone(), cached.test.clone());
    }
    let preview = prepare_speech(SAMPLE_PHRASE, Some("pex-studio"), hygiene, &s.rules);
    let test = prepare_speech(test_phrase(s), Some("pex-studio"), hygiene, &s.rules);
    *cache = Some(CachedRulePreviews {
        test_text: s.rule_test.text.clone(),
        hygiene: hygiene.clone(),
        rules: s.rules.clone(),
        preview: preview.clone(),
        test: test.clone(),
    });
    (preview, test)
}

/// The phrase the inline tester runs: the typed one, else the built-in sample.
fn test_phrase(s: &StudioState) -> &str {
    let typed = s.rule_test.text.trim();
    if typed.is_empty() {
        SAMPLE_PHRASE
    } else {
        s.rule_test.text.as_str()
    }
}

/// Speak exactly what the tester shows, so a rule can be heard without loading a document.
fn speak_test_phrase(state: &mut StudioState, _: &mut Tx) {
    let text = test_phrase(state).to_string();
    // model/voice stay None so the daemon's per-app rule resolution applies,
    // exactly as the live preview implies; explicit defaults would bypass it.
    state.send(DaemonRequest::Speak {
        text,
        model_id: None,
        voice: None,
        speed: Some(state.status.speed),
        app_id: Some("pex-studio".into()),
        coalesce: false,
        start_chunk: None,
    });
    state.message = "Speaking the test phrase".into();
}

pub fn view(s: &StudioState, st: &StitchTheme) -> El {
    let (preview, test) = rule_previews(s);
    let test_words = test.cleaned_text.split_whitespace().count();
    let test_chars = test.cleaned_text.chars().count();
    let code_mode = match s.config.hygiene.code_block_mode {
        CodeBlockMode::Skip => "Skip",
        CodeBlockMode::Summarize => "Summarize",
        CodeBlockMode::Read => "Read",
    };
    let pronunciations = s
        .rules
        .pronunciations
        .iter()
        .map(|rule| format!("{} → {}", rule.pattern, rule.replacement))
        .collect::<Vec<_>>()
        .join("\n");
    let app_rules = s
        .rules
        .app_rules
        .iter()
        .map(|rule| {
            format!(
                "{} · model {:?} · voice {:?}",
                rule.app_id_contains, rule.model_id, rule.voice
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let active_rules_count =
        usize::from(s.config.hygiene.strip_markdown) + usize::from(s.config.hygiene.collapse_urls);
    let preview_words = preview.cleaned_text.split_whitespace().count();
    let preview_chars = preview.cleaned_text.chars().count();

    let toggle_row = |key: &'static str,
                      label_txt: &str,
                      badge_txt: &str,
                      active: bool,
                      on_click: fn(&mut StudioState, &mut Tx)| {
        el().key(key)
            .role("button")
            .label(label_txt)
            .hit()
            .w_full()
            .px(12.0)
            .py(8.0)
            .radius(9999.0)
            .fill(st.card_nested)
            .border(1.0, st.border)
            .on_press_tx(on_click)
            .child(
                row()
                    .w_full()
                    .center_y()
                    .gap(8.0)
                    .child(
                        text(label_txt.to_string())
                            .grow(1.0)
                            .font(TextStyle::new(12.0, 500.0))
                            .color(st.text),
                    )
                    .child(
                        text(badge_txt.to_string())
                            .font(TextStyle::new(11.0, 600.0))
                            .color(if active { st.green } else { st.text_muted }),
                    ),
            )
    };

    let left_col = col()
        .w(360.0)
        .gap(8.0)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text("Speech rules")
                        .grow(1.0)
                        .font(TextStyle::new(14.0, 600.0))
                        .color(st.text),
                )
                .child(
                    el().px(8.0)
                        .py(2.0)
                        .radius(9999.0)
                        .fill(st.card)
                        .border(1.0, st.border)
                        .child(
                            text("rules.toml")
                                .font(TextStyle::new(11.0, 400.0))
                                .color(st.text_muted),
                        ),
                ),
        )
        .child(toggle_row(
            "strip-markdown",
            if s.config.hygiene.strip_markdown {
                "✓ Strip Markdown"
            } else {
                "Strip Markdown"
            },
            if s.config.hygiene.strip_markdown {
                "ON"
            } else {
                "OFF"
            },
            s.config.hygiene.strip_markdown,
            toggle_strip_markdown,
        ))
        .child(toggle_row(
            "collapse-urls",
            if s.config.hygiene.collapse_urls {
                "✓ Collapse URLs"
            } else {
                "Collapse URLs"
            },
            if s.config.hygiene.collapse_urls {
                "ON"
            } else {
                "OFF"
            },
            s.config.hygiene.collapse_urls,
            toggle_collapse_urls,
        ))
        .child(toggle_row(
            "code-block-mode",
            &format!("Code blocks · {code_mode} (cycle)"),
            "↻",
            false,
            cycle_code_mode,
        ))
        .child(
            studio_card(st)
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .child(
                            text("Pronunciations")
                                .grow(1.0)
                                .font(TextStyle::new(12.0, 600.0))
                                .color(st.text),
                        )
                        .child(
                            text(format!("{} active", s.rules.pronunciations.len()))
                                .font(TextStyle::new(11.0, 500.0))
                                .color(if s.rules.pronunciations.is_empty() {
                                    st.text_muted
                                } else {
                                    st.green
                                }),
                        ),
                )
                .child(
                    text(if pronunciations.is_empty() {
                        "No pronunciation rules in rules.toml".into()
                    } else {
                        pronunciations
                    })
                    .font(TextStyle::new(11.0, 400.0))
                    .color(st.text_muted),
                ),
        )
        .child(
            studio_card(st)
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .child(
                            text("App rules")
                                .grow(1.0)
                                .font(TextStyle::new(12.0, 600.0))
                                .color(st.text),
                        )
                        .child(
                            text(format!("{} active", s.rules.app_rules.len()))
                                .font(TextStyle::new(11.0, 500.0))
                                .color(st.text_muted),
                        ),
                )
                .child(
                    text(if app_rules.is_empty() {
                        "No app rules in rules.toml".into()
                    } else {
                        app_rules
                    })
                    .font(TextStyle::new(11.0, 400.0))
                    .color(st.text_muted),
                ),
        );

    let right_col = col()
        .grow(1.4)
        .gap(10.0)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text("Live prepare_speech preview")
                        .grow(1.0)
                        .font(TextStyle::new(12.0, 500.0))
                        .color(st.text_muted),
                )
                .child(
                    text("● Synced")
                        .font(TextStyle::new(11.0, 500.0))
                        .color(st.green),
                ),
        )
        .child(
            // The inline tester: type a phrase, watch the rules rewrite it, hear the result.
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(
                    text_input(&s.rule_test, type_::BODY)
                        .key("rule-test-input")
                        .label("Test phrase")
                        .placeholder(
                            "Enter a test phrase (e.g. Visit https://example.com with k8s)...",
                            st.text_muted,
                        )
                        .color(st.text)
                        .grow(1.0)
                        .h(38.0)
                        .padding(9.0)
                        .radius(8.0)
                        .fill(st.bg)
                        .border(1.0, st.border)
                        .on_edit(|state: &mut StudioState| &mut state.rule_test),
                )
                .child(studio_green_button(
                    "speak-rule-test",
                    "Speak test",
                    speak_test_phrase,
                )),
        )
        .child(
            studio_card(st)
                .grow(1.0)
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .px(10.0)
                        .py(6.0)
                        .radius(8.0)
                        .fill(st.card_nested)
                        .border(1.0, st.border)
                        .child(
                            text("Pipeline")
                                .grow(1.0)
                                .font(TextStyle::new(11.0, 500.0))
                                .color(st.text_muted),
                        )
                        .child(
                            text(format!("{active_rules_count} rules active"))
                                .font(TextStyle::new(11.0, 400.0))
                                .color(st.text_muted),
                        ),
                )
                .child(
                    text(preview.cleaned_text)
                        .key("speech-preview")
                        .w_full()
                        .grow(1.0)
                        .padding(10.0)
                        .font(TextStyle::new(13.0, 400.0))
                        .color(st.text),
                )
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .child(
                            text(format!("{preview_words} words · {preview_chars} chars"))
                                .grow(1.0)
                                .font(TextStyle::new(11.0, 400.0))
                                .color(st.text_muted),
                        )
                        .child(
                            text("prepare_speech()")
                                .font(TextStyle::new(11.0, 400.0))
                                .color(st.text_muted),
                        ),
                ),
        )
        .child(
            // What the typed phrase turns into: `prepare_speech` on the test input, live.
            studio_card(st)
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .child(
                            text(if s.rule_test.text.trim().is_empty() {
                                "Test phrase output · sample"
                            } else {
                                "Test phrase output"
                            })
                            .key("rule-test-label")
                            .grow(1.0)
                            .font(TextStyle::new(12.0, 600.0))
                            .color(st.text),
                        )
                        .child(
                            text(format!("{test_words} words · {test_chars} chars"))
                                .font(TextStyle::new(11.0, 400.0))
                                .color(st.text_muted),
                        ),
                )
                .child(
                    text(test.cleaned_text)
                        .key("rule-test-output")
                        .wrap()
                        .w_full()
                        .padding(10.0)
                        .radius(8.0)
                        .fill(st.card_nested)
                        .border(1.0, st.border)
                        .font(TextStyle::new(13.0, 400.0))
                        .color(st.text),
                ),
        )
        .child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(el().grow(1.0))
                .child(studio_button(
                    "load-default-rules",
                    "Load Defaults",
                    false,
                    load_default_rules,
                ))
                .child(studio_green_button(
                    "save-config",
                    "Save Config",
                    save_configs,
                )),
        );

    row()
        .w_full()
        .grow(1.0)
        .gap(14.0)
        .child(left_col)
        .child(right_col)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio::StudioTab;
    use pex_core::config::{HygieneConfig, PexConfig};
    use rune::{Cx, Env, Runtime};
    use std::sync::mpsc::{Receiver, channel};

    fn rules_view(s: &StudioState, _: &mut Cx<StudioState>) -> El {
        view(s, &crate::theme::stitch_theme())
    }

    /// A rules tab with the built-in examples and stock hygiene, so transforms are deterministic.
    fn rules_tab() -> (Runtime<StudioState>, Receiver<DaemonRequest>) {
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let (tx, rx) = channel();
        let mut rt = Runtime::new(
            StudioState {
                tab: StudioTab::Rules,
                rules: pex_text::rules::RulesConfig::default_examples(),
                config: PexConfig {
                    hygiene: HygieneConfig::default(),
                    ..Default::default()
                },
                ..Default::default()
            },
            rules_view,
            (1200.0, 900.0),
            env,
        );
        rt.update(|s, _| s.action_tx = Some(tx));
        rt.frame(0.0);
        (rt, rx)
    }

    fn click(rt: &mut Runtime<StudioState>, key: &str) {
        let (x, y) = rt
            .find(key)
            .unwrap_or_else(|| panic!("{key} is not on screen"));
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
    }

    fn text_of(rt: &Runtime<StudioState>, key: &str) -> String {
        rt.elements()
            .into_iter()
            .find(|element| !element.exiting && element.key.as_deref() == Some(key))
            .and_then(|element| element.text)
            .unwrap_or_default()
    }

    #[test]
    fn inline_rule_tester_transforms_the_typed_phrase_live() {
        let (mut rt, rx) = rules_tab();

        // An empty field falls back to the built-in sample, already transformed by the rules.
        let sample = text_of(&rt, "rule-test-output");
        let expected_sample = prepare_speech(
            SAMPLE_PHRASE,
            Some("pex-studio"),
            &rt.state.config.hygiene,
            &rt.state.rules,
        )
        .cleaned_text;
        assert_eq!(sample, expected_sample);
        assert!(
            !sample.contains("https://"),
            "the sample shows cleaned speech: {sample:?}"
        );
        assert_eq!(
            text_of(&rt, "rule-test-label"),
            "Test phrase output · sample"
        );

        rt.update(|s, _| s.rule_test.text = "Deploy k8s with kubectl".into());
        rt.frame(0.0);
        let typed = text_of(&rt, "rule-test-output");
        assert_eq!(
            typed, "Deploy Kubernetes with kube control",
            "the tester must run the same prepare_speech as the daemon"
        );
        assert_eq!(text_of(&rt, "rule-test-label"), "Test phrase output");
        assert!(
            rx.try_recv().is_err(),
            "editing a rule test phrase must never talk to the daemon"
        );

        // Typing in the field edits the test text and re-runs the preview through `on_edit`.
        rt.update(|s, _| s.rule_test.text.clear());
        rt.frame(0.0);
        click(&mut rt, "rule-test-input");
        rt.paste("Visit https://example.com with k8s");
        rt.frame(0.0);
        assert_eq!(
            rt.state.rule_test.text,
            "Visit https://example.com with k8s"
        );
        let pasted = text_of(&rt, "rule-test-output");
        assert!(
            pasted.contains("Kubernetes"),
            "pasted phrase not transformed: {pasted:?}"
        );
        assert!(
            !pasted.contains("https://"),
            "the URL scheme is not collapsed: {pasted:?}"
        );
    }

    #[test]
    fn existing_rule_toggles_and_save_buttons_survive_the_tester() {
        let (rt, _rx) = rules_tab();
        for key in [
            "strip-markdown",
            "save-config",
            "load-default-rules",
            "speech-preview",
            "rule-test-input",
            "rule-test-output",
            "speak-rule-test",
        ] {
            assert!(
                rt.find(key).is_some(),
                "{key} is missing from the rules tab"
            );
        }
    }

    #[test]
    fn speak_test_speaks_the_effective_phrase_with_studio_defaults() {
        let (mut rt, rx) = rules_tab();
        assert!(
            rx.try_recv().is_err(),
            "rendering the rules tab must not trigger synthesis"
        );

        rt.update(|s, _| s.rule_test.text = "Read k8s aloud".into());
        rt.frame(0.0);
        click(&mut rt, "speak-rule-test");
        match rx.try_recv() {
            Ok(DaemonRequest::Speak {
                text,
                model_id,
                voice,
                speed,
                app_id,
                coalesce,
                ..
            }) => {
                assert_eq!(text, "Read k8s aloud");
                let state = &rt.state;
                // None model/voice: the daemon applies per-app rules/defaults,
                // matching what the preview shows.
                assert_eq!(model_id, None);
                assert_eq!(voice, None);
                assert_eq!(speed, Some(state.config.default_speed));
                assert_eq!(app_id.as_deref(), Some("pex-studio"));
                assert!(!coalesce, "an explicit Speak must not be coalesced");
            }
            other => panic!("Speak test must ask the daemon to speak, got {other:?}"),
        }
        assert!(rx.try_recv().is_err());

        // With the field empty the tester speaks the built-in sample instead.
        rt.update(|s, _| s.rule_test.text.clear());
        rt.frame(0.0);
        click(&mut rt, "speak-rule-test");
        match rx.try_recv() {
            Ok(DaemonRequest::Speak { text, .. }) => assert_eq!(text, SAMPLE_PHRASE),
            other => panic!("Speak test must speak the sample, got {other:?}"),
        }
    }
}
