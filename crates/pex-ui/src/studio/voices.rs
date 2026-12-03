//! Voices tab: curated voices, saved cloned profiles, audition controls.

use pex_core::catalog::curated_catalog;
use rune::{El, TextStyle, col, el, row, text};

use crate::theme::StitchTheme;

use super::StudioState;
use super::actions::{preview_voice, reload_voices};
use super::widgets::studio_button;

pub fn view(s: &StudioState, st: &StitchTheme) -> El {
    let catalog = curated_catalog();
    let mut voice_rows = col().w(374.0).gap(6.0);
    for model in &catalog {
        for voice in &model.voices {
            let selected = s.config.default_voice == *voice;
            let label = format!("{} · {}", model.display_name, voice);
            let voice_name = voice.clone();
            voice_rows = voice_rows.child(
                el().key(format!("curated-voice-{}-{voice}", model.id))
                    .role("button")
                    .label(&label)
                    .hit()
                    .px(12.0)
                    .py(8.0)
                    .radius(10.0)
                    .fill(if selected {
                        st.green_tint
                    } else {
                        st.card_nested
                    })
                    .border(1.0, if selected { st.green_border } else { st.border })
                    .on_press_tx(move |state: &mut StudioState, _| {
                        state.config.default_voice = voice_name.clone();
                    })
                    .child(
                        text(if selected {
                            format!("✓  {label}")
                        } else {
                            label
                        })
                        .truncate()
                        .font(TextStyle::new(12.0, if selected { 600.0 } else { 400.0 }))
                        .color(if selected { st.green } else { st.text }),
                    ),
            );
        }
    }
    let mut cloned_rows = col().w_full().gap(6.0);
    for profile in &s.cloned_voices {
        let selected = s.config.default_voice == profile.id;
        let label = format!("{} · {:?}", profile.name, profile.engine);
        let voice_id = profile.id.clone();
        cloned_rows = cloned_rows.child(
            el().key(format!("cloned-voice-{}", profile.id))
                .role("button")
                .label(&label)
                .hit()
                .px(12.0)
                .py(8.0)
                .radius(10.0)
                .fill(if selected {
                    st.green_tint
                } else {
                    st.card_nested
                })
                .border(1.0, if selected { st.green_border } else { st.border })
                .on_press_tx(move |state: &mut StudioState, _| {
                    state.config.default_voice = voice_id.clone();
                })
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .gap(8.0)
                        .child(
                            text(label)
                                .grow(1.0)
                                .truncate()
                                .font(TextStyle::new(12.0, if selected { 600.0 } else { 400.0 }))
                                .color(st.text),
                        )
                        .child(
                            text(if selected { "✓" } else { "" })
                                .font(TextStyle::new(12.0, 600.0))
                                .color(st.green),
                        ),
                ),
        );
    }
    let selected_profile = s
        .cloned_voices
        .iter()
        .find(|profile| profile.id == s.config.default_voice);
    let metadata = selected_profile.map_or_else(
        || format!("Selected voice · {}", s.config.default_voice),
        |profile| {
            format!(
                "{} · engine {:?}\nReference audio · {}\nReference text · {}",
                profile.name,
                profile.engine,
                profile.reference_audio.display(),
                profile.reference_text.as_deref().unwrap_or("Not set")
            )
        },
    );

    let left_card = col()
        .key("voices-left")
        .w(404.0)
        .px(14.0)
        .py(12.0)
        .gap(10.0)
        .radius(12.0)
        .fill(st.card)
        .border(1.0, st.border)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text("Built-in voices")
                        .grow(1.0)
                        .font(TextStyle::new(13.0, 600.0))
                        .color(st.text),
                )
                .child(
                    el().px(8.0)
                        .py(2.0)
                        .radius(9999.0)
                        .fill(st.card_nested)
                        .border(1.0, st.border)
                        .child(
                            text(format!("{} models", catalog.len()))
                                .font(TextStyle::new(11.0, 500.0))
                                .color(st.text_muted),
                        ),
                ),
        )
        .child(
            col()
                .key("voices-scroll")
                .w_full()
                .h(240.0)
                .scroll(rune::ScrollSpec::default())
                .child(voice_rows),
        );

    let right_card = col()
        .grow(1.0)
        .px(14.0)
        .py(12.0)
        .gap(10.0)
        .radius(12.0)
        .fill(st.card)
        .border(1.0, st.border)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text("Saved cloned voices")
                        .grow(1.0)
                        .font(TextStyle::new(13.0, 600.0))
                        .color(st.text),
                )
                .child(
                    text(format!("{} saved", s.cloned_voices.len()))
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                ),
        )
        .child(
            row()
                .w_full()
                .center_y()
                .px(10.0)
                .py(8.0)
                .radius(8.0)
                .fill(st.card_nested)
                .border(1.0, st.border)
                .gap(8.0)
                .child(
                    text(
                        if s.cloned_voices.is_empty() && selected_profile.is_none() {
                            metadata
                        } else {
                            metadata
                        },
                    )
                    .key("selected-voice-metadata")
                    .grow(1.0)
                    .font(TextStyle::new(11.0, 400.0))
                    .color(st.text_muted),
                )
                .child(el().w(6.0).h(6.0).radius(9999.0).fill(st.green)),
        )
        .child(
            col()
                .w_full()
                .grow(1.0)
                .scroll(rune::ScrollSpec::default())
                .child(if s.cloned_voices.is_empty() {
                    col().child(
                        text("No saved cloned voices")
                            .font(TextStyle::new(12.0, 400.0))
                            .color(st.text_muted),
                    )
                } else {
                    cloned_rows
                }),
        )
        .child(
            row()
                .w_full()
                .center_y()
                .px(10.0)
                .py(7.0)
                .radius(8.0)
                .fill(st.card_nested)
                .border(1.0, st.border)
                .child(
                    text("Idle · Ready to audition")
                        .grow(1.0)
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                ),
        );

    let bottom_bar = row()
        .w_full()
        .center_y()
        .px(14.0)
        .py(10.0)
        .radius(12.0)
        .fill(st.card)
        .border(1.0, st.border)
        .gap(8.0)
        .child(
            text("Audition sample: \"The quick brown fox jumps over the lazy dog.\"")
                .grow(1.0)
                .truncate()
                .font(TextStyle::new(11.0, 400.0))
                .color(st.text_muted),
        )
        .child(studio_button(
            "reload-voices",
            "Reload Voices",
            false,
            reload_voices,
        ))
        .child(studio_button(
            "preview-voice",
            "▶ Preview Voice",
            true,
            preview_voice,
        ));

    col()
        .w_full()
        .grow(1.0)
        .gap(10.0)
        .child(
            row()
                .w_full()
                .grow(1.0)
                .gap(12.0)
                .child(left_card)
                .child(right_card),
        )
        .child(bottom_bar)
}
