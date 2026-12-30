//! Reader tab: document source, chapter list, chunked reader, transport, export.
//!
//! The chunk list mirrors what the daemon synthesizes: `prepare_speech` cleans the chapter text,
//! the user's `onBeforeSpeak` hook rewrites it, and `plan_chunks_and_bursts` splits the result
//! into the same paragraphs, so a chunk rendered here is the chunk
//! `DaemonStatus::current_chunk` / `DaemonRequest::SeekChunk` count.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use pex_core::chunking::plan_chunks_and_bursts;
use pex_core::config::HygieneConfig;
use pex_text::rules::{RulesConfig, prepare_speech};
use pex_text::sandbox::SpeakHookContext;
use rune::tok::type_;
use rune::{Color, Curve, Easing, El, ScrollSpec, TextStyle, Tx, col, el, row, text, text_input};

use crate::theme::StitchTheme;

use super::StudioState;
use super::actions::{
    browse_document, export_m4b, export_wav, load_document, load_pasted, play_chunk,
    read_selection_into_studio, select_chapter,
};
use super::widgets::{studio_button, studio_card};

/// Key of the chunk list viewport, used by the auto-scroll reveal.
const CHUNKS_VIEWPORT: &str = "reader-chunks";

/// Everything [`chapter_chunks`] derived its result from, plus that result.
///
/// `prepare_speech` compiles a fresh `Regex` per pronunciation rule and
/// `plan_chunks_and_bursts` re-splits the whole chapter, so the reader keeps the last result and
/// only recomputes when one of these inputs actually changes. `source_text` is the exact chapter
/// text, which makes the key collision-free and catches a chapter switch with identical text.
struct CachedChunks {
    chapter_index: usize,
    source_text: String,
    hygiene: HygieneConfig,
    rules: RulesConfig,
    burst_short_max_chars: usize,
    burst_long_window_chars: usize,
    default_voice: String,
    default_model: String,
    default_speed_bits: u32,
    hook_path: PathBuf,
    /// Stamp of the `onBeforeSpeak` hook file the chunks were planned from:
    /// (exists, modified, len) of the resolved hook path, or the zero stamp
    /// `(false, UNIX_EPOCH, 0)` when it is missing. A changed stamp (the user
    /// edited, added, or removed their hook) must recompute the chunks.
    hook_stamp: (bool, SystemTime, u64),
    chunks: Arc<Vec<String>>,
}

impl CachedChunks {
    fn matches(
        &self,
        s: &StudioState,
        source_text: &str,
        hook_path: &Path,
        hook_stamp: (bool, SystemTime, u64),
    ) -> bool {
        self.chapter_index == s.selected_chapter
            && self.source_text == source_text
            && self.hygiene == s.config.hygiene
            && self.rules == s.rules
            && self.burst_short_max_chars == s.config.burst_short_max_chars
            && self.burst_long_window_chars == s.config.burst_long_window_chars
            && self.default_voice == s.config.default_voice
            && self.default_model == s.config.default_model
            && self.default_speed_bits == s.config.default_speed.to_bits()
            && self.hook_path == hook_path
            && self.hook_stamp == hook_stamp
    }
}

static CHUNK_CACHE: Mutex<Option<CachedChunks>> = Mutex::new(None);

/// The hook file the daemon would run: the preferred `.ts` config if it
/// exists, else its `.js` sibling (same resolution as
/// `pex_text::sandbox::maybe_run_before_speak`).
fn resolved_hook_path() -> PathBuf {
    let ts_path = pex_text::sandbox::config_ts_path();
    if ts_path.exists() {
        ts_path
    } else {
        ts_path.with_extension("js")
    }
}

/// `(exists, modified, len)` of `path`, or the zero stamp when it is missing.
fn hook_stamp(path: &Path) -> (bool, SystemTime, u64) {
    match std::fs::metadata(path) {
        Ok(metadata) => (
            true,
            metadata.modified().unwrap_or(UNIX_EPOCH),
            metadata.len(),
        ),
        Err(_) => (false, UNIX_EPOCH, 0),
    }
}

/// The daemon's view of a chapter: cleaned text split into the chunks it will synthesize.
pub fn chapter_chunks(s: &StudioState) -> Arc<Vec<String>> {
    chapter_chunks_with_hook(s, &resolved_hook_path())
}

/// [`chapter_chunks`] with an explicit hook path, so tests can point at a
/// temporary hook file instead of the user's real `pex.config.ts`/`.js`.
fn chapter_chunks_with_hook(s: &StudioState, hook_path: &Path) -> Arc<Vec<String>> {
    let Some(chapter) = s.document.chapters.get(s.selected_chapter) else {
        return Arc::new(Vec::new());
    };
    let hygiene = &s.config.hygiene;
    // Computed before locking the cache, so a hook edit landing while another
    // thread holds the lock cannot be folded into this call's stamp.
    let hook_stamp = hook_stamp(hook_path);
    // Fast path under the lock; the (potentially slow, hook-running) compute
    // below happens OUTSIDE it so other cache callers are never blocked
    // behind a hook execution.
    {
        let cache = CHUNK_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(cached) = cache.as_ref()
            && cached.matches(s, &chapter.text, hook_path, hook_stamp)
        {
            return Arc::clone(&cached.chunks);
        }
    }
    let prepared = prepare_speech(&chapter.text, Some("pex-studio"), hygiene, &s.rules);
    // Mirror the daemon exactly: the `onBeforeSpeak` hook rewrites (or skips)
    // the cleaned text before chunk planning, so the reader's chunk
    // count/indexes stay in step with what the daemon synthesizes even when a
    // hook rewrites the chapter.
    let outcome = pex_text::sandbox::maybe_run_from(
        hook_path,
        &prepared.cleaned_text,
        &SpeakHookContext {
            app_id: Some("pex-studio".into()),
            source: "pex-studio".into(),
            voice: s.config.default_voice.clone(),
            model_id: s.config.default_model.clone(),
            speed: s.config.default_speed,
        },
    );
    let chunks = if outcome.skip {
        Vec::new()
    } else {
        let plan = plan_chunks_and_bursts(
            &outcome.text,
            s.config.burst_short_max_chars,
            s.config.burst_long_window_chars,
        );
        plan.windows
            .into_iter()
            .flatten()
            .map(|chunk| chunk.text)
            .collect::<Vec<String>>()
    };
    let chunks = Arc::new(chunks);
    // Double-checked insert: another caller may have computed and stored the
    // same entry while we worked; overwriting with an identical-key entry is
    // harmless, so a plain store under the lock suffices.
    let mut cache = CHUNK_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    *cache = Some(CachedChunks {
        chapter_index: s.selected_chapter,
        source_text: chapter.text.clone(),
        hygiene: hygiene.clone(),
        rules: s.rules.clone(),
        burst_short_max_chars: s.config.burst_short_max_chars,
        burst_long_window_chars: s.config.burst_long_window_chars,
        default_voice: s.config.default_voice.clone(),
        default_model: s.config.default_model.clone(),
        default_speed_bits: s.config.default_speed.to_bits(),
        hook_path: hook_path.to_path_buf(),
        hook_stamp,
        chunks: Arc::clone(&chunks),
    });
    chunks
}

/// The 1-based chunk to highlight: what the daemon reports, else the last clicked chunk.
pub fn active_chunk_index(s: &StudioState) -> Option<usize> {
    if s.status.current_chunk > 0 {
        Some(s.status.current_chunk)
    } else {
        s.active_chunk_override
    }
}

fn chunk_row(st: &StitchTheme, one_based: usize, text_of_chunk: &str, is_active: bool) -> El {
    let key = format!("reader-chunk-{one_based}");
    let mut row_el = el()
        .key(key)
        .role("button")
        .label(format!("Chunk {one_based}"))
        .hit()
        .w_full()
        .px(10.0)
        .py(8.0)
        .radius(8.0)
        .fill(if is_active {
            st.green_tint
        } else {
            st.card_nested
        })
        .border(
            1.0,
            if is_active {
                st.green_border
            } else {
                Color::TRANSPARENT
            },
        )
        .on_press_tx(move |state: &mut StudioState, tx: &mut Tx| {
            play_chunk(state, one_based);
            tx.scroll_center_in(CHUNKS_VIEWPORT, format!("reader-chunk-{one_based}"));
        })
        .child(
            row()
                .w_full()
                .gap(8.0)
                .child(
                    el().px(6.0)
                        .py(2.0)
                        .radius(9999.0)
                        .fill(if is_active { st.green_fill } else { st.border })
                        .child(
                            text(one_based.to_string())
                                .font(TextStyle::new(10.0, 600.0))
                                .color(if is_active {
                                    st.dark_text
                                } else {
                                    st.text_muted
                                }),
                        ),
                )
                .child(
                    text(text_of_chunk.to_string())
                        .wrap()
                        .grow(1.0)
                        .font(TextStyle::new(12.0, if is_active { 500.0 } else { 400.0 }))
                        .color(if is_active { st.text } else { st.text_muted }),
                ),
        );
    if is_active {
        // This marker only exists for the active chunk, so it mounts on every chunk advance
        // (and on the first one). Rune has no "follow this key" viewport spec, so the mount
        // hook asks the viewport to glide the row to its centre: `Tx::scroll_center_in` runs
        // the same spring a `scroll_into_view` does, and it only fires on a chunk change, so
        // the reader can still scroll away on its own.
        let target = format!("reader-chunk-{one_based}");
        row_el = row_el.child(
            el().key(format!("reader-chunk-{one_based}-active"))
                .on_mount(move |_: &mut StudioState, tx: &mut Tx| {
                    tx.scroll_center_in(CHUNKS_VIEWPORT, target.clone());
                }),
        );
    }
    row_el
}

pub fn view(s: &StudioState, st: &StitchTheme) -> El {
    let mut chapters = col().w_full().gap(4.0);
    let total_words: usize = s.document.chapters.iter().map(|c| c.word_count).sum();
    for (i, chapter) in s.document.chapters.iter().enumerate() {
        let selected = i == s.selected_chapter;
        let label = format!("{}{}", if selected { "● " } else { "  " }, chapter.title);
        let words = chapter.word_count;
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

    let source_card = studio_card(st)
        .border(
            1.0,
            if s.drop_hover {
                st.green_border
            } else {
                st.border
            },
        )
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
                    text("drop a document here")
                        .font(TextStyle::new(10.0, 400.0))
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
        );
    let mode_toggle = studio_button(
        "source-mode-toggle",
        if s.source_paste_mode {
            "File / URL"
        } else {
            "Paste text"
        },
        s.source_paste_mode,
        |state: &mut StudioState, _: &mut Tx| {
            state.source_paste_mode = !state.source_paste_mode;
        },
    );
    let source_card = if s.source_paste_mode {
        source_card.child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(mode_toggle)
                .child(
                    text_input(&s.paste_text, type_::BODY)
                        .key("paste-input")
                        .label("Paste text to read")
                        .placeholder("Paste text here to read it (multi-line)…", st.text_muted)
                        .color(st.text)
                        .grow(1.0)
                        .h(56.0)
                        .padding(9.0)
                        .radius(8.0)
                        .fill(st.bg)
                        .border(1.0, st.border)
                        .on_edit(|state: &mut StudioState| &mut state.paste_text),
                )
                .child(studio_button(
                    "load-pasted",
                    "Read Pasted Text",
                    false,
                    load_pasted,
                )),
        )
    } else {
        source_card.child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(mode_toggle)
                .child(
                    text_input(&s.target, type_::BODY)
                        .key("source-input")
                        .label("File path or URL")
                        .placeholder("Enter a file path or URL", st.text_muted)
                        .color(st.text)
                        .grow(1.0)
                        .h(38.0)
                        .padding(9.0)
                        .radius(8.0)
                        .fill(st.bg)
                        .border(1.0, st.border)
                        .on_edit(|state: &mut StudioState| &mut state.target),
                )
                .child(studio_button(
                    "browse-document",
                    "Browse…",
                    false,
                    browse_document,
                ))
                .child(studio_button("load-document", "Load", false, load_document))
                .child(studio_button(
                    "read-selection",
                    "Read Selection",
                    false,
                    read_selection_into_studio,
                )),
        )
    };

    let chunks = chapter_chunks(s);
    let active = active_chunk_index(s);
    let mut chunk_rows = col().w_full().gap(6.0);
    for (offset, chunk_text) in chunks.iter().enumerate() {
        let one_based = offset + 1;
        chunk_rows = chunk_rows.child(chunk_row(
            st,
            one_based,
            chunk_text,
            active == Some(one_based),
        ));
    }
    let chunk_count = chunks.len();
    if chunk_count == 0 {
        chunk_rows = chunk_rows.child(
            text("Load a chapter to read it chunk by chunk")
                .font(TextStyle::new(12.0, 400.0))
                .color(st.text_muted),
        );
    }
    let chapter_words = s
        .document
        .chapters
        .get(s.selected_chapter)
        .map(|c| c.word_count)
        .unwrap_or(0);

    let chapters_card = studio_card(st)
        .grow(1.0)
        .min_h(0.0)
        .child(
            row()
                .w_full()
                .center_y()
                .child(
                    text("Chapters & chunks")
                        .grow(1.0)
                        .font(TextStyle::new(13.0, 600.0))
                        .color(st.text),
                )
                .child(
                    text(format!("{chunk_count} chunks · {chapter_words} words"))
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                ),
        )
        .child(
            row()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .gap(12.0)
                .child(
                    col()
                        .w(220.0)
                        .min_h(0.0)
                        .gap(4.0)
                        .scroll(ScrollSpec::default())
                        .child(chapters),
                )
                .child(
                    col()
                        .grow(1.0)
                        .min_h(0.0)
                        .gap(6.0)
                        .child(
                            row()
                                .w_full()
                                .center_y()
                                .child(
                                    text("Click a chunk to play from there")
                                        .grow(1.0)
                                        .font(TextStyle::new(11.0, 400.0))
                                        .color(st.text_muted),
                                )
                                .child(
                                    text(match active {
                                        Some(index) => format!("chunk {index} / {chunk_count}"),
                                        None => format!("0 / {chunk_count}"),
                                    })
                                    .font(TextStyle::new(11.0, 500.0))
                                    .color(st.text_muted),
                                ),
                        )
                        .child(
                            col()
                                .key(CHUNKS_VIEWPORT)
                                .w_full()
                                .grow(1.0)
                                .min_h(0.0)
                                .gap(6.0)
                                .scroll(ScrollSpec::default())
                                .child(chunk_rows),
                        ),
                ),
        );

    let paragraph_progress = if s.status.total_sentences > 0 {
        format!(
            "Paragraph {} / {}",
            (s.status.current_sentence.saturating_add(1)).min(s.status.total_sentences),
            s.status.total_sentences
        )
    } else {
        "\u{2014}".to_string()
    };
    // How far playback is through the chapter: the daemon's chunk counters when it has a plan,
    // else its sentence counters. `None` while nothing is playing, which keeps the track empty.
    let progress_frac = if s.status.total_chunks > 0 {
        Some(s.status.current_chunk as f32 / s.status.total_chunks as f32)
    } else if s.status.total_sentences > 0 {
        Some(s.status.current_sentence.saturating_add(1) as f32 / s.status.total_sentences as f32)
    } else {
        None
    };
    let mut progress_track = row()
        .key("reader-progress-track")
        .grow(1.0)
        .h(4.0)
        .radius(9999.0)
        .clip_rounded(9999.0)
        .fill(st.border);
    if let Some(frac) = progress_frac {
        progress_track = progress_track.child(
            el().key("reader-progress-fill")
                .w_frac(frac.clamp(0.0, 1.0))
                .h_full()
                .radius(9999.0)
                .fill(st.green_fill)
                .frame_motion(Curve::tween(0.22, Easing::EASE_OUT)),
        );
    }
    let controls_card = studio_card(st)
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
                .child(progress_track),
        )
        .child(
            row()
                .w_full()
                .center_y()
                .gap(8.0)
                .child(
                    text("Export selected chapter")
                        .grow(1.0)
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                )
                .child(studio_button(
                    "export-m4b",
                    "Export chapter .m4b",
                    false,
                    export_m4b,
                ))
                .child(studio_button(
                    "export-wav",
                    "Export chapter .wav",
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

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::studio::StudioTab;
    use pex_core::ipc::DaemonRequest;
    use pex_text::bookmarks::BookmarkStore;
    use pex_text::ingest;
    use rune::{Cx, Env, Runtime};
    use std::cell::RefCell;
    use std::path::PathBuf;
    use std::sync::mpsc::{Receiver, channel};

    fn reader_view(s: &StudioState, _: &mut Cx<StudioState>) -> El {
        view(s, &crate::theme::stitch_theme())
    }

    fn book(markdown: &str) -> ingest::Document {
        ingest::ingest_markdown("Test book", "test-book.md", markdown)
    }

    fn reader(markdown: &str, size: (f32, f32)) -> (Runtime<StudioState>, Receiver<DaemonRequest>) {
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let (tx, rx) = channel();
        let mut rt = Runtime::new(
            StudioState {
                tab: StudioTab::Reader,
                document: book(markdown),
                ..Default::default()
            },
            reader_view,
            size,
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

    /// Restores the user's real bookmarks file when a test that clicks a chunk ends.
    pub(in crate::studio) struct BookmarksGuard {
        path: PathBuf,
        previous: Option<Vec<u8>>,
    }

    impl BookmarksGuard {
        pub(in crate::studio) fn new() -> Self {
            let path = BookmarkStore::path();
            let previous = std::fs::read(&path).ok();
            Self { path, previous }
        }
    }

    impl Drop for BookmarksGuard {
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

    const THREE_PARAGRAPHS: &str = "# One\n\nFirst paragraph of the chapter.\n\nSecond paragraph of the chapter.\n\nThird paragraph of the chapter.\n";

    #[test]
    fn reader_renders_one_row_per_chunk_of_the_daemon_plan() {
        let (mut rt, rx) = reader(THREE_PARAGRAPHS, (1200.0, 900.0));

        // One paragraph per chunk, exactly what the daemon synthesizes for this chapter.
        for one_based in 1..=3 {
            assert!(
                rt.find(&format!("reader-chunk-{one_based}")).is_some(),
                "reader-chunk-{one_based} is not rendered"
            );
        }
        assert!(
            rt.find("reader-chunk-4").is_none(),
            "a chapter with 3 paragraphs must not render a 4th chunk"
        );
        assert!(
            text_of(&rt, "reader-chunk-2").is_empty(),
            "the chunk text belongs to a child, not the row itself"
        );
        let texts = rt
            .elements()
            .into_iter()
            .filter(|element| !element.exiting)
            .filter_map(|element| element.text)
            .collect::<Vec<_>>();
        assert!(
            texts.contains(&"Second paragraph of the chapter.".to_string()),
            "the second chunk's text is missing from {texts:?}"
        );

        // Existing reader controls keep working alongside the chunk list.
        for key in [
            "document-source",
            "source-input",
            "browse-document",
            "load-document",
            "source-mode-toggle",
            "read-selection",
            "export-m4b",
            "export-wav",
            "chapter-0",
        ] {
            assert!(rt.find(key).is_some(), "{key} disappeared from the reader");
        }
        // Switching to paste mode swaps the source row for a multi-line editor.
        click(&mut rt, "source-mode-toggle");
        for key in ["paste-input", "load-pasted"] {
            assert!(rt.find(key).is_some(), "{key} missing in paste mode");
        }
        click(&mut rt, "source-mode-toggle");

        assert!(
            rx.try_recv().is_err(),
            "rendering the reader must never talk to the daemon"
        );
    }

    #[test]
    fn reader_windowed_plan_still_lists_every_chunk_in_order() {
        // A tiny burst budget forces several synth windows; the reader shows one row per chunk.
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(
            StudioState {
                tab: StudioTab::Reader,
                document: book(THREE_PARAGRAPHS),
                ..Default::default()
            },
            reader_view,
            (1200.0, 900.0),
            env,
        );
        rt.update(|s, _| {
            s.config.burst_short_max_chars = 10;
            s.config.burst_long_window_chars = 20;
        });
        rt.frame(0.0);

        let chapter = &rt.state.document.chapters[0];
        let prepared = prepare_speech(
            &chapter.text,
            Some("pex-studio"),
            &rt.state.config.hygiene,
            &rt.state.rules,
        );
        let plan = plan_chunks_and_bursts(
            &prepared.cleaned_text,
            rt.state.config.burst_short_max_chars,
            rt.state.config.burst_long_window_chars,
        );
        let planned = plan.windows.iter().map(Vec::len).sum::<usize>();
        assert!(planned > 1, "the tiny burst budget should window the plan");
        assert_eq!(chapter_chunks(&rt.state).len(), planned);
        for one_based in 1..=planned {
            assert!(rt.find(&format!("reader-chunk-{one_based}")).is_some());
        }
        assert!(rt.find(&format!("reader-chunk-{}", planned + 1)).is_none());
    }

    #[test]
    fn chapter_chunks_applies_before_speak_hook_like_the_daemon() {
        // Unique marker/hook path: the chunk cache is a process-wide static,
        // so this test must not share its key (or hook stamp) with other tests
        // running in parallel.
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let marker = format!("probe{unique}");
        let state = StudioState {
            tab: StudioTab::Reader,
            document: book(&format!("# Hook parity\n\nHello {marker} stands here.\n")),
            ..Default::default()
        };
        let hook_path = std::env::temp_dir().join(format!("pex-reader-hook-{unique}.ts"));

        // No hook file yet: the single original chunk (also warms the cache
        // with the zero hook stamp).
        assert_eq!(
            *chapter_chunks_with_hook(&state, &hook_path),
            vec![format!("Hello {marker} stands here.")]
        );

        // The hook rewrites "Hello" into two paragraphs, so the daemon would
        // synthesize two chunks where the unhooked text has one. The reader
        // must plan the same two chunks; the stamp change from the newly
        // written hook file must defeat the warm cache above.
        std::fs::write(
            &hook_path,
            r#"export default { onBeforeSpeak(text) { return { text: text.replace("Hello", "One. Two three.\n\nFour five six.") }; } };"#,
        )
        .unwrap();
        let hooked = chapter_chunks_with_hook(&state, &hook_path);
        let _ = std::fs::remove_file(&hook_path);
        assert_eq!(
            *hooked,
            vec![
                "One. Two three.".to_string(),
                format!("Four five six. {marker} stands here."),
            ]
        );
    }

    #[test]
    fn chunk_cache_key_includes_hook_path_and_hook_context_fields() {
        let mut state = StudioState::with_config(pex_core::config::PexConfig::default());
        state.document = book("# Cache key\n\nHello world.");
        let source = state.document.chapters[0].text.clone();
        let hook_a = PathBuf::from("/tmp/pex-hook-a.ts");
        let hook_b = PathBuf::from("/tmp/pex-hook-b.ts");
        let stamp = (false, UNIX_EPOCH, 0);
        let cached = CachedChunks {
            chapter_index: state.selected_chapter,
            source_text: source.clone(),
            hygiene: state.config.hygiene.clone(),
            rules: state.rules.clone(),
            burst_short_max_chars: state.config.burst_short_max_chars,
            burst_long_window_chars: state.config.burst_long_window_chars,
            default_voice: state.config.default_voice.clone(),
            default_model: state.config.default_model.clone(),
            default_speed_bits: state.config.default_speed.to_bits(),
            hook_path: hook_a.clone(),
            hook_stamp: stamp,
            chunks: Arc::new(vec!["Hello world.".into()]),
        };
        assert!(cached.matches(&state, &source, &hook_a, stamp));
        assert!(!cached.matches(&state, &source, &hook_b, stamp));

        state.config.default_voice = "bf_emma".into();
        assert!(!cached.matches(&state, &source, &hook_a, stamp));
    }

    #[test]
    fn clicking_a_chunk_plays_from_it_and_bookmarks_the_spot() {
        let _lock = crate::studio::BOOKMARKS_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _bookmarks = BookmarksGuard::new();
        let (mut rt, rx) = reader(THREE_PARAGRAPHS, (1200.0, 900.0));
        assert!(rx.try_recv().is_err(), "idle rendering must stay silent");

        click(&mut rt, "reader-chunk-2");

        match rx.try_recv() {
            Ok(DaemonRequest::Speak {
                text, start_chunk, ..
            }) => {
                assert_eq!(start_chunk, Some(2));
                assert!(text.contains("First paragraph"));
            }
            other => panic!("clicking a chunk must start speech from it, got {other:?}"),
        }
        assert!(rx.try_recv().is_err());

        let state = RefCell::new((None, String::new()));
        rt.update(|s, _| {
            *state.borrow_mut() = (s.active_chunk_override, s.message.clone());
        });
        let (override_index, message) = state.borrow().clone();
        assert_eq!(override_index, Some(2));
        assert!(
            message.contains("chunk 2"),
            "message {message:?} should confirm the chunk"
        );

        let store = BookmarkStore::load_from(&BookmarkStore::path()).expect("bookmarks saved");
        let bookmark = store
            .get(&rt.state.document.source)
            .expect("bookmark saved");
        assert_eq!(bookmark.chapter_index, 0);
        assert_eq!(bookmark.sentence_index, 1);

        // The clicked chunk is the highlighted one.
        assert!(rt.find("reader-chunk-2-active").is_some());
        assert!(rt.find("reader-chunk-1-active").is_none());
    }

    #[test]
    fn active_chunk_follows_the_daemon_and_glides_into_view() {
        let markdown = format!(
            "# Chapter\n\n{}",
            (1..=30)
                .map(|i| format!("Paragraph number {i} of the long chapter."))
                .collect::<Vec<_>>()
                .join("\n\n")
        );
        let (mut rt, rx) = reader(&markdown, (1200.0, 720.0));
        assert!(
            rt.find("reader-chunk-1-active").is_none(),
            "nothing is highlighted while the daemon is idle"
        );

        rt.update(|s, _| s.status.current_chunk = 25);
        let [_, vy, _, vh] = rt.presented(CHUNKS_VIEWPORT).expect("chunk viewport").0;
        let [_, start_y, _, _] = rt.presented("reader-chunk-25").expect("chunk 25").0;
        assert!(
            start_y > vy + vh,
            "chunk 25 ({start_y}) must start outside the viewport ({vy}..{}) so the glide is exercised",
            vy + vh
        );

        for _ in 0..150 {
            rt.frame(1.0 / 60.0);
        }
        assert!(
            rx.try_recv().is_err(),
            "following the reported chunk must never ask the daemon for anything"
        );
        assert!(
            rt.find("reader-chunk-25-active").is_some(),
            "the reported chunk must be the highlighted one"
        );

        let [vx, vy, vw, vh] = rt.presented(CHUNKS_VIEWPORT).expect("chunk viewport").0;
        let [cx, cy, cw, ch] = rt.presented("reader-chunk-25").expect("chunk 25").0;
        assert!(
            cx >= vx - 0.5 && cx + cw <= vx + vw + 0.5,
            "chunk 25 x {cx}+{cw} escaped the viewport {vx}+{vw}"
        );
        assert!(
            cy >= vy - 0.5 && cy + ch <= vy + vh + 0.5,
            "the auto-scroll must bring chunk 25 ({cy}..{}) inside the viewport ({vy}..{})",
            cy + ch,
            vy + vh
        );

        // A later chunk keeps gliding into view, and the old one drops its highlight.
        rt.update(|s, _| s.status.current_chunk = 30);
        for _ in 0..150 {
            rt.frame(1.0 / 60.0);
        }
        assert!(rt.find("reader-chunk-30-active").is_some());
        assert!(rt.find("reader-chunk-25-active").is_none());
        let [_, last_y, _, last_h] = rt.presented("reader-chunk-30").expect("chunk 30").0;
        assert!(
            last_y >= vy - 0.5 && last_y + last_h <= vy + vh + 0.5,
            "chunk 30 ({last_y}..{}) is not inside the viewport ({vy}..{})",
            last_y + last_h,
            vy + vh
        );
    }
}
