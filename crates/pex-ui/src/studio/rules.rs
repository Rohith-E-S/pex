//! Rules tab: hygiene toggles and a live `prepare_speech` preview.

use pex_core::config::CodeBlockMode;
use pex_text::rules::prepare_speech;
use rune::tok::type_;
use rune::{El, TextStyle, Tx, col, el, row, text, text_input};

use crate::theme::StitchTheme;

use super::StudioState;
use super::actions::{
    cycle_code_mode, load_default_rules, save_configs, speak_rule_test, toggle_collapse_urls,
    toggle_strip_markdown,
};
use super::widgets::{studio_button, studio_card, studio_green_button};

pub fn view(s: &StudioState, st: &StitchTheme) -> El {
    let preview_source = if s.rule_test_text.text.trim().is_empty() {
        "# Example heading\nVisit https://example.com and read `cargo test` with k8s."
    } else {
        s.rule_test_text.text.as_str()
    };
    let preview = prepare_speech(
        preview_source,
        Some("pex-studio"),
        &s.config.hygiene,
        &s.rules,
    );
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
            text_input(&s.rule_test_text, type_::BODY)
                .key("rule-test-input")
                .label("Text to test")
                .placeholder("Type or paste text to hear with these rules", st.text_dim)
                .color(st.text)
                .w_full()
                .h(52.0)
                .padding(8.0)
                .radius(8.0)
                .fill(st.base)
                .border(1.0, st.border)
                .on_edit(|state: &mut StudioState| &mut state.rule_test_text),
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
                .child(studio_button(
                    "speak-rule-test",
                    "Speak Test",
                    false,
                    speak_rule_test,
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
