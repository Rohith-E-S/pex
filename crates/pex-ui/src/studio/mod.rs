//! Pex Studio window: document reader, speech rules, voices, and model setup.

use std::path::PathBuf;
use std::sync::mpsc::Sender;
use std::time::{SystemTime, UNIX_EPOCH};

use pex_core::catalog::curated_catalog;
use pex_core::config::PexConfig;
use pex_core::download::DownloadProgress;
use pex_core::ipc::{DaemonRequest, DaemonStatus, SpeechPhase};
use pex_core::voices::{VoiceProfile, VoiceStore};
use pex_text::ingest::{self, Document};
use pex_text::rules::RulesConfig;
use pex_text::{Bookmark, BookmarkStore};
use rune::{AppSpec, Color, Cx, El, TextEdit, TextStyle, Tx, col, el, row, text};

use crate::theme::{StitchTheme, stitch_theme};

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
    /// Paragraph chunk selected in the Reader tab (zero-based within the chapter).
    pub selected_chunk: usize,
    /// Follow the daemon's current chunk in the Reader tab.
    pub auto_scroll: bool,
    /// Last chunk the Reader auto-scrolled to, so polling never scrolls every frame.
    pub last_auto_scroll_chunk: Option<usize>,
    pub bookmarks: BookmarkStore,
    /// Override used by tests so clicking a chunk never touches the real bookmark store.
    pub bookmark_path: Option<PathBuf>,
    pub target: TextEdit,
    pub rules: RulesConfig,
    pub config: PexConfig,
    pub cloned_voices: Vec<VoiceProfile>,
    pub message: String,
    /// Model id awaiting a second click before its files are deleted.
    pub confirm_remove: Option<String>,
    pub action_tx: Option<Sender<DaemonRequest>>,
    pub job_tx: Option<Sender<StudioJob>>,
    /// Active and queued background work, shown above the playback bar.
    pub jobs: Vec<ActiveJob>,
    /// Reveal Python/uv models in the Models tab.
    pub show_advanced_models: bool,
    /// Sample text for the inline rule tester.
    pub rule_test_text: TextEdit,
}

/// A background job surfaced in Studio's job queue.
#[derive(Clone, Debug)]
pub struct ActiveJob {
    pub id: String,
    pub label: String,
    pub kind: JobKind,
    pub percent: Option<f32>,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub bytes_per_sec: f64,
    pub eta_secs: Option<u64>,
    pub elapsed_secs: u64,
    pub detail: String,
    pub cancellable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobKind {
    Download,
    Export,
    Preview,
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
        let mut rule_test_text = TextEdit::default();
        rule_test_text.text = "The quick brown fox jumps over the lazy dog.".into();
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
            selected_chunk: 0,
            auto_scroll: true,
            last_auto_scroll_chunk: None,
            bookmarks: BookmarkStore::load_or_default().unwrap_or_default(),
            bookmark_path: None,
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
            jobs: Vec::new(),
            show_advanced_models: false,
            rule_test_text,
        }
    }
}

impl StudioState {
    /// State for the real Studio window: `Default` stays side-effect free for tests, while
    /// this constructor also picks up a mini-player handoff queued on disk.
    pub fn with_handoff() -> Self {
        let mut state = Self::default();
        state.apply_handoff();
        state
    }

    fn apply_handoff(&mut self) {
        let path = PexConfig::runtime_dir().join("handoff.txt");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        let _ = std::fs::remove_file(&path);
        if text.trim().is_empty() {
            return;
        }
        self.document = ingest::ingest_markdown("Handoff from mini-player", "Mini-player", &text);
        self.tab = StudioTab::Reader;
        self.selected_chapter = 0;
        self.selected_chunk = 0;
        let bookmark = self.bookmarks.get("Mini-player").cloned();
        if let Some(bookmark) = bookmark
            && bookmark.chapter_index < self.document.chapters.len()
        {
            self.selected_chapter = bookmark.chapter_index;
            self.selected_chunk = bookmark.sentence_index;
        }
        let chunk_count = self
            .document
            .chapters
            .get(self.selected_chapter)
            .map(|chapter| reader::chapter_chunks(self, chapter).len())
            .unwrap_or(0);
        if chunk_count > 0 {
            self.selected_chunk = self.selected_chunk.min(chunk_count - 1);
        }
        self.last_auto_scroll_chunk = None;
        self.message = "Loaded handoff from mini-player".into();
    }

    fn send(&self, req: DaemonRequest) {
        if let Some(tx) = &self.action_tx {
            let _ = tx.send(req);
        }
    }

    pub fn is_playing(&self) -> bool {
        self.status.playback_state.eq_ignore_ascii_case("playing")
            || matches!(self.status.phase, SpeechPhase::Playing)
    }

    /// Upsert a bookmark for the current chapter/chunk and persist it best-effort.
    pub(super) fn bookmark_current(&mut self) {
        self.bookmarks.upsert(Bookmark {
            source: self.document.source.clone(),
            chapter_index: self.selected_chapter,
            sentence_index: self.selected_chunk,
            updated_unix_secs: unix_secs_now(),
        });
        let path = self
            .bookmark_path
            .clone()
            .unwrap_or_else(BookmarkStore::path);
        let _ = self.bookmarks.save_to(&path);
    }

    // ------------------------------------------------------------- job queue

    pub(super) fn job_started(&mut self, id: String, label: String, kind: JobKind) {
        self.jobs.push(ActiveJob {
            id,
            label,
            kind,
            percent: None,
            downloaded_bytes: 0,
            total_bytes: None,
            bytes_per_sec: 0.0,
            eta_secs: None,
            elapsed_secs: 0,
            detail: String::new(),
            cancellable: true,
        });
    }

    pub(super) fn job_download_progress(&mut self, id: &str, progress: &DownloadProgress) {
        let Some(job) = self.jobs.iter_mut().find(|job| job.id == id) else {
            return;
        };
        let artifact_fraction = progress.percent.unwrap_or(0.0).clamp(0.0, 100.0) / 100.0;
        let count = progress.artifact_count.max(1) as f32;
        job.percent = Some(
            ((progress.artifact_index as f32 + artifact_fraction) / count * 100.0)
                .clamp(0.0, 100.0),
        );
        job.downloaded_bytes = progress.downloaded_bytes;
        job.total_bytes = progress.total_bytes;
        job.bytes_per_sec = progress.bytes_per_sec;
        job.eta_secs = progress.eta_secs;
        job.detail = job_detail(job);
    }

    pub(super) fn job_export_progress(&mut self, id: &str, elapsed_secs: u64) {
        let Some(job) = self.jobs.iter_mut().find(|job| job.id == id) else {
            return;
        };
        job.elapsed_secs = elapsed_secs;
        job.detail = job_detail(job);
    }

    pub(super) fn job_finished(&mut self, id: &str) {
        self.jobs.retain(|job| job.id != id);
    }

    pub(super) fn cancel_job(&mut self, id: &str) {
        if let Some(job) = self.jobs.iter_mut().find(|job| job.id == id) {
            job.detail = "Cancelling…".into();
            job.cancellable = false;
        }
        // Studio jobs live in this process, so cancel the token directly to take
        // effect immediately. Only ask the daemon when the job is not ours (for
        // example a future daemon-owned download).
        if !pex_core::jobs::global().cancel(id) {
            self.send(DaemonRequest::CancelJob { id: id.to_string() });
        }
    }
}

/// Stable, filesystem- and key-safe id for one background job.
pub fn new_job_id(kind: &str) -> String {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{kind}-{nonce}")
}

/// Compact second line under a job's label.
fn job_detail(job: &ActiveJob) -> String {
    match job.kind {
        JobKind::Download => {
            let mut parts = Vec::new();
            if job.total_bytes.unwrap_or(0) > 0 {
                parts.push(format!(
                    "{:.1} / {:.1} MB",
                    job.downloaded_bytes as f64 / 1_000_000.0,
                    job.total_bytes.unwrap_or(0) as f64 / 1_000_000.0
                ));
            }
            if job.bytes_per_sec > 0.0 {
                parts.push(format!("{:.1} MB/s", job.bytes_per_sec / 1_000_000.0));
            }
            if let Some(eta) = job.eta_secs {
                parts.push(format!("ETA {eta}s"));
            }
            if let Some(percent) = job.percent {
                parts.push(format!("{percent:.0}%"));
            }
            if parts.is_empty() {
                "Starting download…".into()
            } else {
                parts.join(" · ")
            }
        }
        JobKind::Export => format!("{}s elapsed", job.elapsed_secs),
        JobKind::Preview => {
            if job.detail.is_empty() {
                format!("{}s elapsed", job.elapsed_secs)
            } else {
                job.detail.clone()
            }
        }
    }
}

fn unix_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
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

// ------------------------------------------------------------ playback bar

/// Human-readable lifecycle pill text, shared by the bar and its tests.
fn lifecycle_label(status: &DaemonStatus) -> String {
    match &status.phase {
        SpeechPhase::Error(message) => {
            let short: String = message.trim().chars().take(32).collect();
            if short.is_empty() {
                "Error".into()
            } else {
                format!("Error · {short}")
            }
        }
        SpeechPhase::Capturing => "Capturing…".into(),
        SpeechPhase::LoadingModel => "Loading…".into(),
        SpeechPhase::Synthesizing => "Synthesizing…".into(),
        SpeechPhase::Playing => "Speaking".into(),
        SpeechPhase::Paused => "Paused".into(),
        SpeechPhase::Idle => {
            if status.loaded_model.is_some() {
                let seconds = status
                    .unload_in_secs
                    .or(status.idle_remaining_secs)
                    .unwrap_or(0);
                let mut label = format!("Warm · Unloads in {seconds}s");
                if let Some(rss) = status.worker_rss_mb {
                    label.push_str(&format!(" · {rss} MB"));
                }
                label
            } else {
                "Idle · 0 MB".into()
            }
        }
    }
}

fn lifecycle_colors(status: &DaemonStatus, st: &StitchTheme) -> (Color, Color, Color) {
    match &status.phase {
        SpeechPhase::Error(_) => (st.danger_tint, st.danger_border, st.danger),
        SpeechPhase::Idle if status.loaded_model.is_none() => {
            (Color::TRANSPARENT, st.hairline, st.text_dim)
        }
        SpeechPhase::Idle => (st.panel_raised, st.accent, st.accent),
        _ => (st.panel_raised, st.hairline_strong, st.text),
    }
}

fn playback_progress(status: &DaemonStatus) -> (String, f32) {
    if status.total_chunks > 0 {
        let total = status.total_chunks;
        let current = (status.current_chunk + 1).min(total);
        (
            format!("{current} / {total}"),
            current as f32 / total as f32,
        )
    } else if status.total_sentences > 0 {
        let total = status.total_sentences;
        let current = (status.current_sentence + 1).min(total);
        (
            format!("{current} / {total}"),
            current as f32 / total as f32,
        )
    } else {
        ("—".into(), 0.0)
    }
}

fn speed_label(speed: f32) -> String {
    let mut label = format!("{speed:.2}");
    while label.ends_with('0') {
        label.pop();
    }
    if label.ends_with('.') {
        label.push('0');
    }
    format!("{label}×")
}

fn playback_bar(s: &StudioState, st: &StitchTheme) -> El {
    let (progress, fraction) = playback_progress(&s.status);
    let (pill_fill, pill_border, pill_fg) = lifecycle_colors(&s.status, st);
    let play_label = if s.is_playing() { "Pause" } else { "Play" };
    let track_width = 180.0;
    row()
        .key("playback-bar")
        .w_full()
        .h(44.0)
        .center_y()
        .gap(8.0)
        .px(10.0)
        .radius(10.0)
        .fill(st.panel)
        .border(1.0, st.hairline)
        .child(widgets::studio_button(
            "bar-prev-chunk",
            "Prev",
            false,
            actions::prev_chunk,
        ))
        .child(widgets::studio_button(
            "bar-play-pause",
            play_label,
            s.is_playing(),
            actions::bar_play_pause,
        ))
        .child(widgets::studio_button(
            "bar-stop",
            "Stop",
            false,
            actions::stop_playback,
        ))
        .child(widgets::studio_button(
            "bar-next-chunk",
            "Next",
            false,
            actions::next_chunk,
        ))
        .child(widgets::studio_button(
            "bar-speed",
            &speed_label(s.config.default_speed),
            false,
            actions::cycle_speed,
        ))
        .child(
            row()
                .grow(1.0)
                .center_y()
                .gap(8.0)
                .child(
                    text(progress)
                        .key("bar-progress")
                        .font(TextStyle::new(11.0, 500.0))
                        .color(st.text_dim),
                )
                .child(
                    row()
                        .w(track_width)
                        .h(4.0)
                        .radius(9999.0)
                        .fill(st.hairline)
                        .child(
                            el().w(track_width * fraction.clamp(0.0, 1.0))
                                .h(4.0)
                                .radius(9999.0)
                                .fill(st.accent),
                        ),
                ),
        )
        .child(
            el().key("lifecycle-pill")
                .role("button")
                .label("Unload model now")
                .help("Unload model now")
                .hit()
                .max_w(240.0)
                .px(10.0)
                .py(5.0)
                .radius(9999.0)
                .fill(pill_fill)
                .border(1.0, pill_border)
                .on_press_tx(actions::unload_now)
                .child(
                    text(lifecycle_label(&s.status))
                        .truncate()
                        .font(TextStyle::new(11.0, 600.0))
                        .color(pill_fg),
                ),
        )
}

// ------------------------------------------------------------------ job queue

fn jobs_panel(s: &StudioState, st: &StitchTheme) -> El {
    let mut rows = col().w_full().gap(4.0);
    for job in &s.jobs {
        let percent = job.percent.unwrap_or(0.0).clamp(0.0, 100.0);
        let detail = if job.detail.is_empty() {
            job_detail(job)
        } else {
            job.detail.clone()
        };
        let mut job_row = row()
            .w_full()
            .center_y()
            .gap(8.0)
            .child(
                col()
                    .grow(1.0)
                    .gap(1.0)
                    .child(
                        text(job.label.clone())
                            .truncate()
                            .font(TextStyle::new(11.0, 600.0))
                            .color(st.text),
                    )
                    .child(
                        text(detail)
                            .key(format!("job-detail-{}", job.id))
                            .truncate()
                            .font(TextStyle::new(10.0, 400.0))
                            .color(st.text_dim),
                    ),
            )
            .child(
                row()
                    .w(100.0)
                    .h(4.0)
                    .radius(9999.0)
                    .fill(st.hairline)
                    .child(el().w(100.0 * percent / 100.0).h(4.0).radius(9999.0).fill(
                        if job.kind == JobKind::Export {
                            st.text_dim
                        } else {
                            st.accent
                        },
                    )),
            )
            .child(
                text(if job.percent.is_some() {
                    format!("{percent:.0}%")
                } else if job.kind == JobKind::Export {
                    format!("{}s", job.elapsed_secs)
                } else {
                    "—".into()
                })
                .w(34.0)
                .font(TextStyle::new(10.0, 500.0))
                .color(st.text_dim),
            );
        if job.cancellable {
            let id = job.id.clone();
            job_row = job_row.child(widgets::studio_btn_styled(
                &format!("cancel-job-{}", job.id),
                "Cancel",
                st.btn_bg,
                st.hairline_strong,
                st.text_dim,
                9999.0,
                move |s: &mut StudioState, _: &mut rune::Tx| s.cancel_job(&id),
            ));
        }
        rows = rows.child(job_row);
    }

    col()
        .key("job-queue")
        .w_full()
        .gap(4.0)
        .px(10.0)
        .py(6.0)
        .radius(10.0)
        .fill(st.panel)
        .border(1.0, st.hairline)
        .child(
            text(format!("Background jobs · {} active", s.jobs.len()))
                .font(TextStyle::new(10.0, 500.0))
                .color(st.text_dim),
        )
        .child(
            col()
                .w_full()
                .max_h(96.0)
                .scroll(rune::ScrollSpec::default())
                .child(rows),
        )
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

    let mut window = col()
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
        .child(content);
    if !s.jobs.is_empty() {
        window = window.child(jobs_panel(s, &st));
    }
    window.child(playback_bar(s, &st)).child(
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

/// Per-frame Studio poll: auto-scroll the reader while speech is active.
pub fn studio_poll(s: &mut StudioState, _: f64, tx: &mut Tx) -> bool {
    let mut changed = false;

    if s.tab == StudioTab::Reader
        && s.auto_scroll
        && s.status.phase.is_active()
        && s.status.total_chunks > 0
    {
        let chunk = s.status.current_chunk;
        if s.last_auto_scroll_chunk != Some(chunk) {
            s.last_auto_scroll_chunk = Some(chunk);
            tx.scroll_into_view_in("reader-chunks", format!("reader-chunk-{chunk}"));
            changed = true;
        }
    }

    changed
}

pub fn studio_spec() -> AppSpec<StudioState> {
    AppSpec {
        poll: Some(studio_poll),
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
    use super::*;
    use pex_text::rules::prepare_speech;
    use rune::{Env, Runtime};
    use std::cell::{Cell, RefCell};
    use std::sync::mpsc;

    fn temp_bookmark_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "pex-studio-bookmarks-{}-{tag}-{}.json",
            std::process::id(),
            unix_secs_now()
        ))
    }

    fn click(rt: &mut Runtime<StudioState>, key: &str) {
        let (x, y) = rt.find(key).unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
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

        click(&mut rt, "curated-voice-kokoro-82m-int8-af_bella");
        let selected_voice = RefCell::new(String::new());
        rt.update(|s, _| *selected_voice.borrow_mut() = s.config.default_voice.clone());
        assert_eq!(*selected_voice.borrow(), "af_bella");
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
        let previous = RefCell::new(String::new());
        rt.update(|s, _| *previous.borrow_mut() = s.config.default_model.clone());
        click(&mut rt, "default-kokoro-82m-fp32");
        let selected = RefCell::new(String::new());
        rt.update(|s, _| {
            *selected.borrow_mut() = s.config.default_model.clone();
            // Restore the user's config on disk so tests don't mutate it.
            s.config.default_model = previous.borrow().clone();
            let _ = s.config.save_to(&PexConfig::config_path());
        });
        assert_eq!(*selected.borrow(), "kokoro-82m-fp32");
    }

    #[test]
    fn lifecycle_pill_labels_idle_warm_and_active_phases() {
        let mut status = crate::player::UiState::default().status;
        assert_eq!(lifecycle_label(&status), "Idle · 0 MB");

        status.loaded_model = Some("kokoro-82m-int8".into());
        status.unload_in_secs = Some(45);
        status.worker_rss_mb = Some(210);
        assert_eq!(lifecycle_label(&status), "Warm · Unloads in 45s · 210 MB");

        for (phase, label) in [
            (SpeechPhase::Capturing, "Capturing…"),
            (SpeechPhase::LoadingModel, "Loading…"),
            (SpeechPhase::Synthesizing, "Synthesizing…"),
            (SpeechPhase::Playing, "Speaking"),
            (SpeechPhase::Paused, "Paused"),
        ] {
            status.phase = phase;
            assert_eq!(lifecycle_label(&status), label);
        }

        status.phase = SpeechPhase::Error("model failed to load".into());
        assert!(lifecycle_label(&status).starts_with("Error"));
    }

    #[test]
    fn studio_playback_bar_dispatches_transport_requests() {
        let (tx, rx) = mpsc::channel();
        let mut status = crate::player::UiState::default().status;
        status.playback_state = "playing".into();
        status.phase = SpeechPhase::Playing;
        status.total_chunks = 3;
        status.current_chunk = 0;
        let mut state = StudioState {
            tab: StudioTab::Reader,
            status,
            document: ingest::ingest_markdown(
                "Test",
                "Test source",
                "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.",
            ),
            action_tx: Some(tx),
            ..Default::default()
        };
        state.config.default_speed = 1.0;
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(state, studio_view, (860.0, 560.0), env);
        rt.frame(0.0);

        click(&mut rt, "bar-play-pause");
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::Pause)));

        click(&mut rt, "bar-stop");
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::Stop)));

        click(&mut rt, "bar-prev-chunk");
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::PrevChunk)));

        click(&mut rt, "bar-next-chunk");
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::NextChunk)));

        click(&mut rt, "bar-speed");
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.25).abs() < f32::EPSILON)
        );

        click(&mut rt, "lifecycle-pill");
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::UnloadNow)));
    }

    #[test]
    fn is_chunk_active_ignores_idle_chunk_zero() {
        let mut status = crate::player::UiState::default().status;
        status.phase = SpeechPhase::Idle;
        status.current_chunk = 0;
        status.total_chunks = 0;
        assert!(!reader::is_chunk_active(&status, 0));

        status.phase = SpeechPhase::Playing;
        status.total_chunks = 3;
        status.current_chunk = 1;
        assert!(!reader::is_chunk_active(&status, 0));
        assert!(reader::is_chunk_active(&status, 1));

        status.current_chunk = 0;
        assert!(reader::is_chunk_active(&status, 0));
    }

    #[test]
    fn reader_chunks_match_daemon_paragraph_chunking() {
        let text = "First paragraph stays whole. It has two sentences.\n\nSecond paragraph.\n\nThird paragraph ends the chapter.";
        let ours = reader::chunk_paragraphs(text);
        let plan = pex_core::chunking::plan_chunks_and_bursts(text, 10_000, 10_000);
        let daemon: Vec<String> = plan
            .windows
            .into_iter()
            .flatten()
            .map(|chunk| chunk.text)
            .collect();
        assert_eq!(ours.len(), 3);
        assert_eq!(ours, daemon);
    }

    #[test]
    fn clicking_reader_chunk_selects_it_and_upserts_a_bookmark() {
        let (tx, rx) = mpsc::channel();
        let bookmark_path = temp_bookmark_path("select-chunk");
        let mut status = crate::player::UiState::default().status;
        status.total_chunks = 3;
        status.current_chunk = 0;
        status.phase = pex_core::ipc::SpeechPhase::Playing;
        let mut state = StudioState {
            tab: StudioTab::Reader,
            status,
            document: ingest::ingest_markdown(
                "Test",
                "Test source",
                "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.",
            ),
            action_tx: Some(tx),
            bookmark_path: Some(bookmark_path.clone()),
            ..Default::default()
        };
        state.bookmarks = BookmarkStore::default();
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(state, studio_view, (860.0, 560.0), env);
        rt.frame(0.0);

        click(&mut rt, "reader-chunk-1");
        assert!(matches!(
            rx.try_recv(),
            Ok(DaemonRequest::SeekChunk { index: 1 })
        ));

        let selected = Cell::new(usize::MAX);
        rt.update(|s, _| selected.set(s.selected_chunk));
        assert_eq!(selected.get(), 1);

        let store = BookmarkStore::load_from(&bookmark_path).unwrap();
        let bookmark = store.get("Test source").unwrap();
        assert_eq!(bookmark.chapter_index, 0);
        assert_eq!(bookmark.sentence_index, 1);
        let _ = std::fs::remove_file(bookmark_path);
    }

    #[test]
    fn idle_bar_play_starts_the_selected_chapter() {
        let (tx, rx) = mpsc::channel();
        let mut state = StudioState {
            document: ingest::ingest_markdown("Test", "Test source", "First paragraph.\n\nSecond."),
            action_tx: Some(tx),
            ..Default::default()
        };
        state.status.total_chunks = 0;
        state.status.phase = SpeechPhase::Idle;
        actions::bar_play_pause(&mut state, &mut Tx::default());
        assert!(matches!(
            rx.try_recv(),
            Ok(DaemonRequest::Speak { text, app_id, .. })
                if text.contains("First paragraph") && app_id.as_deref() == Some("pex-studio")
        ));
    }

    #[test]
    fn job_queue_tracks_download_progress_and_cancel() {
        let (tx, rx) = mpsc::channel();
        let mut state = StudioState {
            action_tx: Some(tx),
            ..Default::default()
        };
        state.jobs.clear();
        state.job_started("job-1".into(), "Installing test".into(), JobKind::Download);
        state.job_download_progress(
            "job-1",
            &DownloadProgress {
                filename: "model.onnx".into(),
                artifact_index: 0,
                artifact_count: 2,
                downloaded_bytes: 5_000_000,
                total_bytes: Some(10_000_000),
                bytes_per_sec: 2_500_000.0,
                eta_secs: Some(2),
                percent: Some(50.0),
            },
        );
        assert_eq!(state.jobs.len(), 1);
        let job = &state.jobs[0];
        assert_eq!(
            job.percent,
            Some(25.0),
            "half of the first of two artifacts"
        );
        assert!(job.detail.contains("MB/s"));
        assert!(job.detail.contains("ETA 2s"));
        assert!(job.detail.contains("25%"));

        state.cancel_job("job-1");
        assert!(matches!(
            rx.try_recv(),
            Ok(DaemonRequest::CancelJob { id }) if id == "job-1"
        ));
        assert!(!state.jobs[0].cancellable);

        state.job_finished("job-1");
        assert!(state.jobs.is_empty());
    }

    #[test]
    fn job_queue_renders_a_cancel_button() {
        let (tx, rx) = mpsc::channel();
        let mut state = StudioState {
            action_tx: Some(tx),
            ..Default::default()
        };
        state.jobs.clear();
        state.job_started("job-ui".into(), "Exporting chapter".into(), JobKind::Export);
        state.job_export_progress("job-ui", 3);
        let env = Env {
            system_dark: true,
            scale: 1.0,
        };
        let mut rt = Runtime::new(state, studio_view, (860.0, 560.0), env);
        rt.frame(0.0);
        assert!(rt.find("job-queue").is_some());
        assert!(rt.find("cancel-job-job-ui").is_some());
        click(&mut rt, "cancel-job-job-ui");
        assert!(matches!(
            rx.try_recv(),
            Ok(DaemonRequest::CancelJob { id }) if id == "job-ui"
        ));
    }

    #[test]
    fn recommended_model_tracks_hardware_capacity() {
        let cpu = pex_core::hardware::HardwareProfile {
            cpu_cores: 8,
            total_ram_mb: 16_384,
            available_ram_mb: 12_000,
            unified_memory: false,
            gpu_backend: pex_core::hardware::GpuBackend::None,
            total_vram_mb: None,
            free_vram_mb: None,
            tier: pex_core::hardware::HardwareTier::Tier0Cpu,
        };
        assert_eq!(models::recommended_model_id(&cpu, 2_560), "kokoro-82m-int8");

        let gpu = pex_core::hardware::HardwareProfile {
            tier: pex_core::hardware::HardwareTier::Tier2MidGpu,
            gpu_backend: pex_core::hardware::GpuBackend::Cuda,
            total_vram_mb: Some(8_192),
            free_vram_mb: Some(6_000),
            available_ram_mb: 10_000,
            ..cpu
        };
        assert_eq!(models::recommended_model_id(&gpu, 2_560), "kokoro-82m-fp16");

        let tight_vram = pex_core::hardware::HardwareProfile {
            free_vram_mb: Some(512),
            total_vram_mb: Some(8_192),
            ..gpu
        };
        assert_eq!(
            models::recommended_model_id(&tight_vram, 2_560),
            "kokoro-82m-int8"
        );
    }

    #[test]
    fn auto_scroll_poll_moves_once_per_chunk_change() {
        let mut status = crate::player::UiState::default().status;
        status.total_chunks = 3;
        status.current_chunk = 1;
        status.phase = pex_core::ipc::SpeechPhase::Playing;
        let mut state = StudioState {
            tab: StudioTab::Reader,
            status,
            auto_scroll: true,
            last_auto_scroll_chunk: None,
            ..Default::default()
        };
        let mut tx = Tx::default();
        assert!(studio_poll(&mut state, 0.0, &mut tx));
        assert_eq!(state.last_auto_scroll_chunk, Some(1));
        assert!(!studio_poll(&mut state, 0.0, &mut tx));
        assert_eq!(state.last_auto_scroll_chunk, Some(1));
    }
}
