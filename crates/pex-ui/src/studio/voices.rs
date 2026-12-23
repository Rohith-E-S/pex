//! Voices tab: curated voices, saved cloned profiles, audition controls.

use pex_core::catalog::ModelSpec;
use pex_core::config::PexConfig;
use pex_core::voices::VoiceProfile;
use rune::tok::type_;
use rune::{El, TextStyle, col, el, row, text, text_input};

use crate::theme::StitchTheme;

use super::actions::{
    add_cloned_voice, browse_voice_sample, cancel_remove_voice, config_save_blocked,
    confirm_remove_voice, cycle_new_voice_engine, preview_voice, reload_voices,
    remove_cloned_voice,
};
use super::widgets::{studio_button, studio_danger_button, studio_green_button};
use super::{StudioState, cached_catalog};

pub fn view(s: &StudioState, st: &StitchTheme) -> El {
    let catalog = cached_catalog();
    let selected_clone = selected_cloned_profile(catalog, &s.cloned_voices, &s.config);
    let installed = super::models::installed_model_ids();
    let tts_models: Vec<&ModelSpec> = catalog
        .iter()
        .filter(|model| model.kind == pex_core::catalog::ModelKind::Tts)
        .collect();
    // Show only voices this machine can use by default; uninstalled models
    // are one toggle away so the list never starts as a wall of dead choices.
    // Ignore installed STT/VAD models so installing voice input never empties
    // the Voices tab.
    let has_installed_tts = tts_models.iter().any(|model| installed.contains(&model.id));
    let show_all = s.voices_show_all || !has_installed_tts;
    let shown_models: Vec<&ModelSpec> = tts_models
        .iter()
        .copied()
        .filter(|model| show_all || installed.contains(&model.id))
        .collect();
    let hidden_models = tts_models.len().saturating_sub(shown_models.len());

    let mut voice_rows = col().w_full().gap(6.0);
    for model in &shown_models {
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
        let matched_model_id = cloned_profile_model(catalog, &s.config, profile);
        let label = format!("{} · {}", profile.name, profile.engine);
        let voice_id = profile.id.clone();
        let voice_label = label.clone();
        let mut row_el = row().w_full().center_y().gap(6.0).child(
            el().key(format!("cloned-voice-{}", profile.id))
                .role("button")
                .label(&label)
                .hit()
                .grow(1.0)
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
                            text(label.clone())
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
        if s.confirm_remove_voice.as_deref() == Some(profile.id.as_str()) {
            let remove_id = profile.id.clone();
            row_el = row_el
                .child(studio_danger_button(
                    &format!("confirm-remove-voice-{}", profile.id),
                    "Confirm",
                    move |state: &mut StudioState, _: &mut rune::Tx| {
                        remove_cloned_voice(state, &remove_id)
                    },
                ))
                .child(studio_button(
                    &format!("cancel-remove-voice-{}", profile.id),
                    "Cancel",
                    false,
                    cancel_remove_voice,
                ));
        } else {
            let ask_id = profile.id.clone();
            row_el = row_el.child(studio_button(
                &format!("remove-voice-{}", profile.id),
                "Remove",
                false,
                move |state: &mut StudioState, _: &mut rune::Tx| {
                    confirm_remove_voice(state, &ask_id)
                },
            ));
        }
        cloned_rows = cloned_rows.child(row_el);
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
                "{} · engine {}\nReference audio · {}\nReference text · {}",
                profile.name,
                profile.engine,
                profile.reference_audio.display(),
                profile.reference_text.as_deref().unwrap_or("Not set")
            )
        },
    );

    let mut left_card = col()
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
                .gap(6.0)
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
                            text(format!("{} shown", shown_models.len()))
                                .font(TextStyle::new(11.0, 500.0))
                                .color(st.text_muted),
                        ),
                )
                .child(studio_button(
                    "toggle-voice-models",
                    if show_all {
                        "Installed only"
                    } else {
                        "Show all"
                    },
                    s.voices_show_all,
                    |state: &mut StudioState, _: &mut rune::Tx| {
                        state.voices_show_all = !state.voices_show_all
                    },
                )),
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
    if hidden_models > 0 {
        left_card = left_card.child(
            text(format!(
                "{hidden_models} models on other engines are hidden — click Show all to browse them."
            ))
            .font(TextStyle::new(11.0, 400.0))
            .color(st.text_muted),
        );
    }

    let right_card = col()
        .grow(1.0)
        .min_h(0.0)
        .px(14.0)
        .py(10.0)
        .gap(6.0)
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
                        text("No saved cloned voices yet — add one below")
                            .font(TextStyle::new(12.0, 400.0))
                            .color(st.text_muted),
                    )
                } else {
                    cloned_rows
                }),
        )
        .child(
            col()
                .w_full()
                .gap(4.0)
                .px(10.0)
                .py(6.0)
                .radius(8.0)
                .fill(st.card_nested)
                .border(1.0, st.border)
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .gap(6.0)
                        .child(
                            text_input(&s.new_voice_name, type_::BODY)
                                .key("new-voice-name")
                                .label("Cloned voice name")
                                .placeholder("Voice name", st.text_muted)
                                .color(st.text)
                                .grow(1.0)
                                .h(28.0)
                                .padding(7.0)
                                .radius(6.0)
                                .fill(st.bg)
                                .border(1.0, st.border)
                                .on_edit(|state: &mut StudioState| &mut state.new_voice_name),
                        )
                        .child(studio_button(
                            "new-voice-engine",
                            &format!("Engine: {}", s.new_voice_engine),
                            false,
                            cycle_new_voice_engine,
                        )),
                )
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .gap(6.0)
                        .child(
                            text_input(&s.new_voice_ref, type_::BODY)
                                .key("new-voice-ref")
                                .label("Reference audio path")
                                .placeholder("Reference audio path", st.text_muted)
                                .color(st.text)
                                .grow(1.0)
                                .h(28.0)
                                .padding(7.0)
                                .radius(6.0)
                                .fill(st.bg)
                                .border(1.0, st.border)
                                .on_edit(|state: &mut StudioState| &mut state.new_voice_ref),
                        )
                        .child(studio_button(
                            "browse-voice-ref",
                            "Browse…",
                            false,
                            browse_voice_sample,
                        )),
                )
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .gap(6.0)
                        .child(
                            text_input(&s.new_voice_transcript, type_::BODY)
                                .key("new-voice-transcript")
                                .label("Reference transcript")
                                .placeholder("Reference transcript (optional)", st.text_muted)
                                .color(st.text)
                                .grow(1.0)
                                .h(28.0)
                                .padding(7.0)
                                .radius(6.0)
                                .fill(st.bg)
                                .border(1.0, st.border)
                                .on_edit(|state: &mut StudioState| &mut state.new_voice_transcript),
                        )
                        .child(studio_green_button(
                            "add-cloned-voice",
                            "Add",
                            add_cloned_voice,
                        )),
                ),
        );

    let audition_label = match pex_core::ipc::transport_action(&s.status) {
        pex_core::ipc::TransportAction::Pause => "Playing",
        pex_core::ipc::TransportAction::Resume => "Paused",
        pex_core::ipc::TransportAction::Idle => "Idle",
    };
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
            text(format!(
                "Audition sample: \"The quick brown fox jumps over the lazy dog.\" · {audition_label}"
            ))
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
    // Cached installed-set: this runs per cloned profile per frame.
    let installed_ids = super::models::installed_model_ids();
    let mut same_engine = catalog
        .iter()
        .filter(|model| model.engine == profile.engine);
    same_engine
        .clone()
        .find(|model| installed_ids.contains(&model.id))
        .or_else(|| same_engine.next())
        .map(|model| model.id.clone())
}

/// Apply a (model, voice) click. The in-memory config always changes so the UI highlights what
/// was clicked, but an uninstalled model is never written to `config.toml`: the daemon would
/// start with a model it has no files for.
fn select_voice(state: &mut StudioState, model_id: &str, voice: &str, label: &str) {
    let model = cached_catalog().iter().find(|model| model.id == model_id);
    let installed = model.is_some_and(|model| model.is_installed(&PexConfig::models_dir()));
    if installed {
        if config_save_blocked(state, "default voice") {
            return;
        }
        state.config.default_model = model_id.to_string();
        state.config.default_voice = voice.to_string();
        state.message = match state.config.save_to(&PexConfig::config_path()) {
            Ok(()) => format!("Default voice set to {label}"),
            Err(error) => format!("Could not save default voice: {error}"),
        };
    } else {
        state.config.default_model = model_id.to_string();
        state.config.default_voice = voice.to_string();
        let display_name = model.map_or(model_id, |model| model.display_name.as_str());
        state.message =
            format!("Selected {label} (install {display_name} in Models & Setup to use)");
    }
}
