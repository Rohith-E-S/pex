//! Reader tab: document source, chapter list, paragraph chunks, transport, export.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

use pex_core::ipc::DaemonStatus;
use pex_text::ingest::Chapter;
use pex_text::rules::prepare_speech;
use rune::tok::type_;
use rune::{Color, El, ScrollSpec, TextStyle, col, el, row, text, text_input};

use crate::theme::StitchTheme;

use super::StudioState;
use super::actions::{
    export_m4b, export_wav, load_document, read_selection_into_studio, select_chapter,
    select_chunk, speak_chapter, toggle_auto_scroll,
};
use super::widgets::{studio_button, studio_card};

/// Split chapter text into the same paragraph chunks the daemon speaks.
pub(super) fn chunk_paragraphs(text: &str) -> Vec<String> {
    text.replace("\r\n", "\n")
        .split("\n\n")
        .map(str::trim)
        .filter(|paragraph| !paragraph.is_empty())
        .map(str::to_string)
        .collect()
}

/// True while `index` is the chunk the daemon is currently speaking.
pub(super) fn is_chunk_active(status: &DaemonStatus, index: usize) -> bool {
    status.phase.is_active() && status.total_chunks > 0 && status.current_chunk == index
}

/// Prepared chunk cache for [`chapter_chunks`], keyed by chapter content and
/// the hygiene/rules config `prepare_speech` applies.
type ChunksCache = Mutex<Option<(u64, Vec<String>)>>;

fn chunks_cache() -> &'static ChunksCache {
    static CACHE: OnceLock<ChunksCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn chunks_cache_key(state: &StudioState, chapter: &Chapter) -> u64 {
    let mut hasher = DefaultHasher::new();
    chapter.title.hash(&mut hasher);
    chapter.text.hash(&mut hasher);
    format!("{:?}", state.config.hygiene).hash(&mut hasher);
    format!("{:?}", state.rules).hash(&mut hasher);
    hasher.finish()
}

/// Apply the same hygiene/rules pass the daemon runs before planning chunks.
pub(super) fn chapter_chunks(state: &StudioState, chapter: &Chapter) -> Vec<String> {
    let key = chunks_cache_key(state, chapter);
    let cache = chunks_cache();
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((cached_key, chunks)) = guard.as_ref() && *cached_key == key {
        return chunks.clone();
    }
    let prepared = prepare_speech(
        &chapter.text,
        Some("pex-studio"),
        &state.config.hygiene,
        &state.rules,
    );
    let chunks = chunk_paragraphs(&prepared.cleaned_text);
    *guard = Some((key, chunks.clone()));
    chunks
}

fn preview_text(text: &str, limit: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = collapsed.chars();
    let preview: String = chars.by_ref().take(limit).collect();
    if chars.next().is_some() {
        format!("{preview}…")
    } else {
        preview
    }
}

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
                .px(8.0)
                .py(6.0)
                .radius(8.0)
                .fill(if selected {
                    st.panel_raised
                } else {
                    Color::TRANSPARENT
                })
                .border(
                    1.0,
                    if selected {
                        st.hairline_strong
                    } else {
                        Color::TRANSPARENT
                    },
                )
                .on_press_tx(move |state: &mut StudioState, _| select_chapter(state, i))
                .child(
                    row()
                        .w_full()
                        .center_y()
                        .gap(6.0)
                        .child(el().w(5.0).h(5.0).radius(9999.0).fill(if selected {
                            st.accent
                        } else {
                            Color::TRANSPARENT
                        }))
                        .child(
                            text(chapter.title.clone())
                                .grow(1.0)
                                .truncate()
                                .font(TextStyle::new(11.0, if selected { 600.0 } else { 400.0 }))
                                .color(if selected { st.text } else { st.text_dim }),
                        ),
                )
                .child(
                    text(format!("{words} words"))
                        .font(TextStyle::new(10.0, 400.0))
                        .color(st.text_dim),
                ),
        );
    }

    let source_card = studio_card(st)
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
                        .color(st.text_dim),
                )
                .child(
                    el().px(8.0)
                        .py(3.0)
                        .radius(9999.0)
                        .fill(st.panel_raised)
                        .border(1.0, st.hairline)
                        .child(
                            text(format!(
                                "{} chapters · {} words",
                                s.document.chapters.len(),
                                total_words
                            ))
                            .font(TextStyle::new(11.0, 500.0))
                            .color(st.text_dim),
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
                        .placeholder("Enter a path, URL, or paste text", st.text_dim)
                        .color(st.text)
                        .grow(1.0)
                        .h(34.0)
                        .padding(8.0)
                        .radius(8.0)
                        .fill(st.base)
                        .border(1.0, st.hairline)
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

    let chapters_card = col()
        .w(220.0)
        .px(12.0)
        .py(10.0)
        .gap(8.0)
        .radius(12.0)
        .fill(st.panel)
        .border(1.0, st.hairline)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text("Chapters")
                        .grow(1.0)
                        .font(TextStyle::new(12.0, 600.0))
                        .color(st.text),
                )
                .child(
                    text(format!("{}", s.document.chapters.len()))
                        .font(TextStyle::new(10.0, 400.0))
                        .color(st.text_dim),
                ),
        )
        .child(
            col()
                .key("reader-chapters")
                .w_full()
                .grow(1.0)
                .scroll(ScrollSpec::default())
                .child(chapters),
        );

    let chapter = s.document.chapters.get(s.selected_chapter);
    let chunks = chapter
        .map(|chapter| chapter_chunks(s, chapter))
        .unwrap_or_default();
    let mut chunk_rows = col().w_full().gap(3.0);
    for (i, chunk) in chunks.iter().enumerate() {
        let active = is_chunk_active(&s.status, i);
        let selected = s.selected_chunk == i;
        let preview = preview_text(chunk, 180);
        let (fill, border, fg) = if active {
            (st.accent_muted, st.accent, st.text)
        } else if selected {
            (st.panel_raised, st.hairline_strong, st.text)
        } else {
            (Color::TRANSPARENT, Color::TRANSPARENT, st.text_dim)
        };
        chunk_rows = chunk_rows.child(
            el().key(format!("reader-chunk-{i}"))
                .role("button")
                .label(&preview)
                .hit()
                .w_full()
                .px(9.0)
                .py(6.0)
                .radius(8.0)
                .fill(fill)
                .border(1.0, border)
                .on_press_tx(move |state: &mut StudioState, _| select_chunk(state, i))
                .child(
                    row()
                        .w_full()
                        .gap(8.0)
                        .child(
                            text(format!("{}", i + 1))
                                .font(TextStyle::new(10.0, 600.0))
                                .color(if active { st.accent } else { st.text_dim }),
                        )
                        .child(
                            text(preview)
                                .w_full()
                                .max_lines(2)
                                .font(TextStyle::new(11.0, 400.0))
                                .color(fg),
                        ),
                ),
        );
    }
    if chunks.is_empty() {
        chunk_rows = chunk_rows.child(
            text("This chapter has no paragraphs")
                .font(TextStyle::new(11.0, 400.0))
                .color(st.text_dim),
        );
    }

    let chunks_card = col()
        .grow(1.0)
        .min_w(0.0)
        .px(12.0)
        .py(10.0)
        .gap(6.0)
        .radius(12.0)
        .fill(st.panel)
        .border(1.0, st.hairline)
        .child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(
                    text("Paragraphs")
                        .grow(1.0)
                        .font(TextStyle::new(12.0, 600.0))
                        .color(st.text),
                )
                .child(
                    text(format!("{} chunks", chunks.len()))
                        .font(TextStyle::new(10.0, 400.0))
                        .color(st.text_dim),
                )
                .child(studio_button(
                    "auto-scroll",
                    if s.auto_scroll {
                        "Auto-scroll On"
                    } else {
                        "Auto-scroll Off"
                    },
                    s.auto_scroll,
                    toggle_auto_scroll,
                )),
        )
        .child(
            col()
                .key("reader-chunks")
                .w_full()
                .grow(1.0)
                .scroll(ScrollSpec::default())
                .child(chunk_rows),
        );

    let controls_card = studio_card(st).child(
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
        .gap(8.0)
        .child(source_card)
        .child(
            row()
                .w_full()
                .grow(1.0)
                .gap(8.0)
                .child(chapters_card)
                .child(chunks_card),
        )
        .child(controls_card)
}
