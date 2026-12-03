//! Reader tab: document source, chapter list, transport, export.

use rune::tok::type_;
use rune::{Color, El, TextStyle, col, el, row, text, text_input};

use crate::theme::StitchTheme;

use super::StudioState;
use super::actions::{
    export_m4b, export_wav, load_document, pause_resume, read_selection_into_studio,
    select_chapter, speak_chapter, stop_playback, unload_model,
};
use super::widgets::{studio_button, studio_card};

pub fn view(s: &StudioState, st: &StitchTheme) -> El {
    let mut chapters = col().w_full().gap(4.0);
    let total_words: usize = s
        .document
        .chapters
        .iter()
        .map(|c| c.text.split_whitespace().count())
        .sum();
    for (i, chapter) in s.document.chapters.iter().enumerate() {
        let selected = i == s.selected_chapter;
        let label = format!("{}{}", if selected { "● " } else { "  " }, chapter.title);
        let words = chapter.text.split_whitespace().count();
        chapters = chapters.child(
            el().key(format!("chapter-{i}"))
                .role("button")
                .label(&label)
                .hit()
                .px(12.0)
                .py(8.0)
                .radius(8.0)
                .fill(if selected {
                    st.pill_active
                } else {
                    st.card_nested
                })
                .border(
                    1.0,
                    if selected {
                        st.pill_border
                    } else {
                        Color::TRANSPARENT
                    },
                )
                .on_press_tx(move |state: &mut StudioState, _| select_chapter(state, i))
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .gap(8.0)
                        .child(el().w(6.0).h(6.0).radius(9999.0).fill(if selected {
                            st.green
                        } else {
                            Color::TRANSPARENT
                        }))
                        .child(
                            text(chapter.title.clone())
                                .grow(1.0)
                                .truncate()
                                .font(TextStyle::new(12.0, if selected { 600.0 } else { 400.0 }))
                                .color(if selected { st.text } else { st.text_muted }),
                        )
                        .child(
                            text(format!("{words} words"))
                                .font(TextStyle::new(11.0, 400.0))
                                .color(st.text_muted),
                        ),
                ),
        );
    }

    let source_card = studio_card(&st)
        .child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(
                    text(format!("{} · {}", s.document.title, s.document.source))
                        .key("document-source")
                        .grow(1.0)
                        .truncate()
                        .font(TextStyle::new(12.0, 500.0))
                        .color(st.text_muted),
                )
                .child(
                    el().px(8.0)
                        .py(3.0)
                        .radius(9999.0)
                        .fill(st.card_nested)
                        .border(1.0, st.border)
                        .child(
                            text(format!(
                                "{} chapters · {} words",
                                s.document.chapters.len(),
                                total_words
                            ))
                            .font(TextStyle::new(11.0, 500.0))
                            .color(st.text_muted),
                        ),
                ),
        )
        .child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(
                    text_input(&s.target, type_::BODY)
                        .key("source-input")
                        .label("Source path, URL, or pasted text")
                        .placeholder("Enter a path, URL, or paste text", st.text_muted)
                        .color(st.text)
                        .grow(1.0)
                        .h(38.0)
                        .padding(9.0)
                        .radius(8.0)
                        .fill(st.bg)
                        .border(1.0, st.border)
                        .on_edit(|state: &mut StudioState| &mut state.target),
                )
                .child(studio_button("load-document", "Load", false, load_document))
                .child(studio_button(
                    "read-selection",
                    "Read Selection",
                    false,
                    read_selection_into_studio,
                )),
        );

    let chapters_card = studio_card(&st)
        .grow(1.0)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text("Chapters")
                        .grow(1.0)
                        .font(TextStyle::new(13.0, 600.0))
                        .color(st.text),
                )
                .child(
                    text("Select a chapter to synthesize")
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                ),
        )
        .child(
            col()
                .w_full()
                .grow(1.0)
                .scroll(rune::ScrollSpec::default())
                .child(chapters),
        );

    let paragraph_progress = if s.status.total_sentences > 0 {
        format!(
            "Paragraph {} / {}",
            (s.status.current_sentence + 1).min(s.status.total_sentences),
            s.status.total_sentences
        )
    } else {
        "00:00".to_string()
    };
    let controls_card = studio_card(&st)
        .child(
            row()
                .w_full()
                .center_y()
                .gap(10.0)
                .child(
                    text(paragraph_progress)
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                )
                .child(el().grow(1.0).h(4.0).radius(9999.0).fill(st.border)),
        )
        .child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(studio_button(
                    "speak-chapter",
                    "▶ Speak Chapter",
                    true,
                    speak_chapter,
                ))
                .child(studio_button(
                    "pause-resume",
                    if s.status.playback_state.eq_ignore_ascii_case("playing") {
                        "Pause"
                    } else {
                        "Resume"
                    },
                    false,
                    pause_resume,
                ))
                .child(studio_button("stop-playback", "Stop", false, stop_playback))
                .child(studio_button(
                    "unload-model",
                    "Unload Model",
                    false,
                    unload_model,
                ))
                .child(el().grow(1.0))
                .child(studio_button(
                    "export-m4b",
                    "Export .m4b",
                    false,
                    export_m4b,
                ))
                .child(studio_button(
                    "export-wav",
                    "Export .wav",
                    false,
                    export_wav,
                )),
        );

    col()
        .w_full()
        .grow(1.0)
        .gap(10.0)
        .child(source_card)
        .child(chapters_card)
        .child(controls_card)
}
