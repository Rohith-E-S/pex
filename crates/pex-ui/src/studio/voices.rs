//! Voices tab: curated voices, saved cloned profiles, audition controls.

use pex_core::catalog::{ModelSpec, curated_catalog};
use pex_core::config::PexConfig;
use pex_core::voices::VoiceProfile;
use rune::{El, TextStyle, col, el, row, text};

use crate::theme::StitchTheme;

use super::StudioState;
use super::actions::{preview_voice, reload_voices};
use super::widgets::studio_button;

pub fn view(s: &StudioState, st: &StitchTheme) -> El {
    let catalog = curated_catalog();
    let selected_clone = selected_cloned_profile(&catalog, &s.cloned_voices, &s.config);
    let mut voice_rows = col().w_full().gap(6.0);
    for model in &catalog {
        for voice in &model.voices {
            let selected = s.config.default_model == model.id
                && s.config.default_voice == *voice
                && selected_clone.is_none();
            let label = format!("{} · {}", model.display_name, voice);
            let model_id = model.id.clone();
            let voice_name = voice.clone();
            let row_label = label.clone();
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
                        select_voice(state, &model_id, &voice_name, &row_label);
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
        let selected = selected_clone.is_some_and(|selected| selected.id == profile.id);
        let matched_model_id = cloned_profile_model(&catalog, &s.config, profile);
        let label = format!("{} · {:?}", profile.name, profile.engine);
        let voice_id = profile.id.clone();
        let voice_label = label.clone();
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
                    let model_id = matched_model_id
                        .clone()
                        .unwrap_or_else(|| state.config.default_model.clone());
                    select_voice(state, &model_id, &voice_id, &voice_label);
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
    let metadata = selected_clone.map_or_else(
        || {
            let model_display = catalog
                .iter()
                .find(|model| model.id == s.config.default_model)
                .map_or_else(
                    || s.config.default_model.clone(),
                    |model| model.display_name.clone(),
                );
            format!(
                "Selected voice · {model_display} · {}",
                s.config.default_voice
            )
        },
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
        .min_h(0.0)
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
                .grow(1.0)
                .min_h(0.0)
                .scroll(rune::ScrollSpec::default())
                .child(voice_rows),
        );

    let right_card = col()
        .grow(1.0)
        .min_h(0.0)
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
                    text(metadata)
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
                .min_h(0.0)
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
        .min_h(0.0)
        .gap(10.0)
        .child(
            row()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .gap(12.0)
                .child(left_card)
                .child(right_card),
        )
        .child(bottom_bar)
}

// ------------------------------------------------------------------ selection

/// Whether a saved clone owns the current selection on its engine.
///
/// A clone competes with a built-in voice only when it shares the configured model's engine;
/// when the configured model does not ship the configured voice at all, nothing built in
/// competes and the clone is the selection.
fn cloned_owns_selection(
    catalog: &[ModelSpec],
    config: &PexConfig,
    profile: &VoiceProfile,
) -> bool {
    catalog
        .iter()
        .find(|model| model.id == config.default_model)
        .is_none_or(|model| {
            model.engine == profile.engine
                || !model
                    .voices
                    .iter()
                    .any(|voice| voice == &config.default_voice)
        })
}

/// The saved clone that owns the current selection, if any. Built-in rows, cloned rows, and the
/// selected-voice metadata all resolve the selection through this one function, so they can
/// never disagree about which profile is selected.
fn selected_cloned_profile<'a>(
    catalog: &[ModelSpec],
    cloned: &'a [VoiceProfile],
    config: &PexConfig,
) -> Option<&'a VoiceProfile> {
    cloned.iter().find(|profile| {
        profile.id == config.default_voice && cloned_owns_selection(catalog, config, profile)
    })
}

/// The model a cloned profile selects when clicked: keep the configured model when it already
/// runs the clone's engine (so clicking a clone never downgrades e.g. Kokoro FP32 to INT8),
/// otherwise prefer an installed model of that engine over the first one in the catalog.
fn cloned_profile_model(
    catalog: &[ModelSpec],
    config: &PexConfig,
    profile: &VoiceProfile,
) -> Option<String> {
    if catalog
        .iter()
        .any(|model| model.id == config.default_model && model.engine == profile.engine)
    {
        return Some(config.default_model.clone());
    }
    let models_dir = PexConfig::models_dir();
    let mut same_engine = catalog
        .iter()
        .filter(|model| model.engine == profile.engine);
    same_engine
        .clone()
        .find(|model| model.is_installed(&models_dir))
        .or_else(|| same_engine.next())
        .map(|model| model.id.clone())
}

/// Apply a (model, voice) click. The in-memory config always changes so the UI highlights what
/// was clicked, but an uninstalled model is never written to `config.toml`: the daemon would
/// start with a model it has no files for.
fn select_voice(state: &mut StudioState, model_id: &str, voice: &str, label: &str) {
    state.config.default_model = model_id.to_string();
    state.config.default_voice = voice.to_string();
    let model = curated_catalog()
        .into_iter()
        .find(|model| model.id == model_id);
    let installed = model
        .as_ref()
        .is_some_and(|model| model.is_installed(&PexConfig::models_dir()));
    if installed {
        state.message = match state.config.save_to(&PexConfig::config_path()) {
            Ok(()) => format!("Default voice set to {label}"),
            Err(error) => format!("Could not save default voice: {error}"),
        };
    } else {
        let display_name = model
            .as_ref()
            .map_or(model_id, |model| model.display_name.as_str());
        state.message =
            format!("Selected {label} (install {display_name} in Models & Setup to use)");
    }
}
