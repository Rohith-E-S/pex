use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::time::Duration;

use pex_core::catalog::curated_catalog;
use pex_core::config::CodeBlockMode;
use pex_core::config::PexConfig;
use pex_core::hardware::HardwareProfile;
use pex_core::ipc::{DaemonRequest, DaemonResponse, DaemonStatus};
use pex_core::voices::{VoiceProfile, VoiceStore};
use pex_text::ingest::{self, Document};
use pex_text::rules::{RulesConfig, prepare_speech};
use rune::tok::type_;
use rune::{
    Align, App, AppSpec, Color, Cx, DisplayTarget, El, KeyPolicy, OverlayInput, OverlayLevel,
    OverlayOptions, OverlayPlacement, OverlaySpec, RendererKind, RunOptions, ScreenEdge, TextEdit,
    TextStyle, Tx, WindowOptions, WindowSpec, col, el, row, text, text_input,
};

const MINI_SIZE: (f32, f32) = (560.0, 108.0);

fn hex(rgb: u32, a: f32) -> Color {
    let r = ((rgb >> 16) & 0xff) as f32 / 255.0;
    let g = ((rgb >> 8) & 0xff) as f32 / 255.0;
    let b = (rgb & 0xff) as f32 / 255.0;
    Color::p3a(r, g, b, a)
}

struct StitchTheme {
    bg: Color,
    card: Color,
    card_nested: Color,
    overlay_bg: Color,
    border: Color,
    border_subtle: Color,
    text: Color,
    text_muted: Color,
    green: Color,
    green_fill: Color,
    green_tint: Color,
    green_border: Color,
    pill_active: Color,
    pill_border: Color,
    btn_bg: Color,
    white_pill: Color,
    dark_text: Color,
}

fn stitch_theme() -> StitchTheme {
    StitchTheme {
        bg: hex(0x131313, 1.0),
        card: hex(0x1a1a1a, 1.0),
        card_nested: hex(0x202020, 1.0),
        overlay_bg: hex(0x161618, 0.98),
        border: hex(0x2c2c2e, 1.0),
        border_subtle: hex(0xffffff, 0.08),
        text: hex(0xe5e2e1, 1.0),
        text_muted: hex(0x9a9a9e, 1.0),
        green: hex(0x55ee71, 1.0),
        green_fill: hex(0x30d158, 1.0),
        green_tint: hex(0x30d158, 0.14),
        green_border: hex(0x55ee71, 0.35),
        pill_active: hex(0x2a2a2c, 1.0),
        pill_border: hex(0x3e3e42, 1.0),
        btn_bg: hex(0x262628, 1.0),
        white_pill: hex(0xe5e2e1, 1.0),
        dark_text: hex(0x0d140e, 1.0),
    }
}

#[derive(Clone, Debug)]
enum StudioJob {
    Install(String),
    Export {
        format: &'static str,
        title: String,
        text: String,
    },
}

#[derive(Clone)]
struct UiState {
    status: DaemonStatus,
    loading_model: Option<String>,
    error: Option<String>,
    action_tx: Option<Sender<DaemonRequest>>,
    read_sel_tx: Option<Sender<()>>,
    quit_tx: Option<Sender<()>>,
    socket: PathBuf,
    speed_index: usize,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            status: DaemonStatus {
                pid: 0,
                loaded_model: None,
                worker_pid: None,
                model_state: "unloaded".into(),
                idle_remaining_secs: None,
                playback_state: "idle".into(),
                current_sentence: 0,
                total_sentences: 0,
                audio_stream_active: false,
                rss_mb: 0,
            },
            loading_model: None,
            error: None,
            action_tx: None,
            read_sel_tx: None,
            quit_tx: None,
            socket: PexConfig::socket_path(),
            speed_index: 0,
        }
    }
}

impl UiState {
    fn send_action(&self, req: DaemonRequest) {
        if let Some(tx) = &self.action_tx {
            let _ = tx.send(req);
        }
    }
}

fn chip_button(
    key: &'static str,
    label_txt: &str,
    accent: bool,
    on_click: fn(&mut UiState, &mut Tx),
) -> El {
    let st = stitch_theme();
    let (bg, border_color, fg, radius) = if accent {
        (st.green_tint, st.green_border, st.green, 9999.0)
    } else {
        (
            hex(0xffffff, 0.04),
            st.border_subtle,
            hex(0xe5e2e1, 0.92),
            8.0,
        )
    };
    el().key(key)
        .role("button")
        .label(label_txt)
        .hit()
        .px(11.0)
        .py(5.0)
        .radius(radius)
        .fill(bg)
        .border(1.0, border_color)
        .on_press_tx(on_click)
        .child(
            text(label_txt)
                .font(TextStyle::new(12.0, 500.0))
                .color(fg),
        )
}

fn launch_studio(s: &mut UiState, _: &mut Tx) {
    let result = std::env::current_exe()
        .map_err(|e| e.to_string())
        .and_then(|exe| {
            std::process::Command::new(exe)
                .arg("--studio")
                .arg("--socket")
                .arg(&s.socket)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .map(|mut child| {
                    std::thread::spawn(move || {
                        let _ = child.wait();
                    });
                })
                .map_err(|e| e.to_string())
        });
    if let Err(err) = result {
        s.error = Some(format!("Could not open Studio: {err}"));
    }
}

fn view(s: &UiState, _: &mut Cx<UiState>) -> El {
    let st = stitch_theme();

    let state_label = if let Some(err) = &s.error {
        format!("Error: {err}")
    } else if s.status.model_state == "loading" {
        let model = s
            .status
            .loaded_model
            .as_deref()
            .or(s.loading_model.as_deref())
            .unwrap_or("model");
        format!("Loading · {model}...")
    } else if s.status.playback_state.eq_ignore_ascii_case("playing") {
        format!(
            "Speaking · {}",
            s.status.loaded_model.as_deref().unwrap_or("model")
        )
    } else if s.status.playback_state.eq_ignore_ascii_case("paused") {
        format!(
            "Paused · {}",
            s.status.loaded_model.as_deref().unwrap_or("model")
        )
    } else if let Some(model) = &s.loading_model {
        format!("Loading · {model}...")
    } else if let Some(model) = &s.status.loaded_model {
        format!("Idle · {model}")
    } else {
        "Idle · Highlight text to read".to_string()
    };

    let sentence_txt = if s.status.total_sentences > 0 {
        format!(
            "Sentence {} / {}",
            (s.status.current_sentence + 1).min(s.status.total_sentences),
            s.status.total_sentences
        )
    } else {
        "Idle".to_string()
    };

    let play_label = if s.status.playback_state.eq_ignore_ascii_case("playing") {
        "Pause"
    } else {
        "Play"
    };

    let header = row()
        .w_full()
        .center_y()
        .gap(10.0)
        .child(
            el().w(8.0)
                .h(8.0)
                .radius(9999.0)
                .fill(if s.error.is_some() {
                    hex(0xffb4ab, 1.0)
                } else {
                    st.green
                }),
        )
        .child(
            text(state_label)
                .key("state-label")
                .grow(1.0)
                .truncate()
                .font(TextStyle::new(14.0, 600.0))
                .color(st.text),
        )
        .child(
            el().key("close")
                .role("button")
                .label("Close overlay")
                .hit()
                .w(24.0)
                .h(24.0)
                .radius(9999.0)
                .center()
                .fill(hex(0xffffff, 0.04))
                .on_press_tx(|s: &mut UiState, tx: &mut Tx| {
                    if let Some(quit_tx) = &s.quit_tx {
                        let _ = quit_tx.send(());
                    }
                    tx.quit();
                })
                .child(
                    text("×")
                        .font(TextStyle::new(14.0, 500.0))
                        .color(st.text_muted),
                ),
        );

    let controls = row()
        .w_full()
        .center_y()
        .gap(8.0)
        .child(
            text(sentence_txt)
                .key("sentence-label")
                .grow(1.0)
                .truncate()
                .font(TextStyle::new(12.0, 400.0))
                .color(hex(0xbccbb7, 0.72)),
        )
        .child(chip_button("read-sel", "Read", true, |s, _| {
            s.error = None;
            s.loading_model = Some("selection".into());
            if let Some(tx) = &s.read_sel_tx {
                let _ = tx.send(());
            }
        }))
        .child(chip_button("toggle", play_label, false, |s, _| {
            let req = if s.status.playback_state.eq_ignore_ascii_case("playing") {
                DaemonRequest::Pause
            } else {
                DaemonRequest::Resume
            };
            s.send_action(req);
        }))
        .child(chip_button(
            "speed",
            &["1.0x", "1.25x", "1.5x", "2.0x", "0.8x"][s.speed_index % 5],
            false,
            |s, _| {
                const SPEEDS: [f32; 5] = [1.0, 1.25, 1.5, 2.0, 0.8];
                s.speed_index = (s.speed_index + 1) % SPEEDS.len();
                s.send_action(DaemonRequest::SetSpeed {
                    speed: SPEEDS[s.speed_index],
                });
            },
        ))
        .child(chip_button("studio", "Studio", false, launch_studio));

    col()
        .key("mini-player")
        .w_full()
        .h_full()
        .px(20.0)
        .py(14.0)
        .gap(12.0)
        .radius(16.0)
        .fill(st.overlay_bg)
        .border(1.0, st.border_subtle)
        .child(header)
        .child(controls)
}

#[derive(Clone)]
struct StudioState {
    tab: StudioTab,
    status: DaemonStatus,
    document: Document,
    selected_chapter: usize,
    target: TextEdit,
    rules: RulesConfig,
    config: PexConfig,
    cloned_voices: Vec<VoiceProfile>,
    message: String,
    action_tx: Option<Sender<DaemonRequest>>,
    job_tx: Option<Sender<StudioJob>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StudioTab {
    Reader,
    Rules,
    Voices,
    Models,
}

impl Default for StudioState {
    fn default() -> Self {
        let config = PexConfig::load_or_default().unwrap_or_default();
        let has_installed_model = curated_catalog()
            .iter()
            .any(|model| model.is_installed(&PexConfig::models_dir()));
        Self {
            tab: if has_installed_model {
                StudioTab::Reader
            } else {
                StudioTab::Models
            },
            status: UiState::default().status,
            document: ingest::ingest_markdown(
                "Welcome to Pex",
                "Sample text",
                "# Welcome to Pex\n\nThis sample chapter is ready to read. Paste text or enter a local file path above to load another document.\n\n## About Pex\n\nPex turns text into speech and can apply your pronunciation and reading rules.",
            ),
            selected_chapter: 0,
            target: TextEdit::default(),
            rules: RulesConfig::load_or_default().unwrap_or_default(),
            config,
            cloned_voices: VoiceStore::load_or_default()
                .map(|store| store.voices)
                .unwrap_or_default(),
            message: "Ready".into(),
            action_tx: None,
            job_tx: None,
        }
    }
}

impl StudioState {
    fn send(&self, req: DaemonRequest) {
        if let Some(tx) = &self.action_tx {
            let _ = tx.send(req);
        }
    }
}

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

fn reload_voices(state: &mut StudioState, _: &mut Tx) {
    match VoiceStore::load_or_default() {
        Ok(store) => {
            state.cloned_voices = store.voices;
            state.message = format!("Loaded {} saved voice profiles", state.cloned_voices.len());
        }
        Err(error) => state.message = format!("Could not reload voices: {error}"),
    }
}

fn preview_voice(state: &mut StudioState, _: &mut Tx) {
    state.send(DaemonRequest::Speak {
        text: "Hello, this is a preview of the selected voice.".into(),
        model_id: None,
        voice: Some(state.config.default_voice.clone()),
        speed: Some(state.config.default_speed),
        app_id: Some("pex-studio".into()),
        coalesce: false,
    });
    state.message = format!("Previewing {}", state.config.default_voice);
}

fn capture_selection_text() -> Result<Option<(String, Option<String>)>, String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    let captured = rt
        .block_on(pex_platform::capture_selected_text())
        .map_err(|e| e.to_string())?;
    if let Some(c) = captured {
        return Ok(Some((c.text, c.app.map(|a| a.app_id))));
    }
    if let Ok(out) = std::process::Command::new("wl-paste")
        .arg("--no-newline")
        .output()
        && out.status.success()
    {
        let txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !txt.is_empty() {
            return Ok(Some((txt, None)));
        }
    }
    Ok(None)
}

fn read_selection_into_studio(state: &mut StudioState, _: &mut Tx) {
    match capture_selection_text() {
        Ok(Some((txt, app_id))) => {
            state.document = ingest::ingest_markdown("Selected text", "Browser / Selection", &txt);
            state.selected_chapter = 0;
            state.target.text = txt.clone();
            state.send(DaemonRequest::Speak {
                text: txt,
                model_id: None,
                voice: Some(state.config.default_voice.clone()),
                speed: Some(state.config.default_speed),
                app_id,
                coalesce: false,
            });
            state.message = "Speaking captured selection".into();
        }
        Ok(None) => {
            state.message = "No selected or copied text found".into();
        }
        Err(err) => {
            state.message = format!("Capture failed: {err}");
        }
    }
}

fn load_document(state: &mut StudioState, _: &mut Tx) {
    let target = state.target.text.trim().to_string();
    if target.is_empty() {
        state.message = "Enter a source path, URL, or paste text".into();
        return;
    }
    let result = if Path::new(&target).exists()
        || target.starts_with("http://")
        || target.starts_with("https://")
    {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|e| e.to_string())
            .and_then(|runtime| {
                runtime
                    .block_on(ingest::ingest_target(&target))
                    .map_err(|e| e.to_string())
            })
    } else {
        Ok(ingest::ingest_markdown(
            "Pasted text",
            "Pasted text",
            &target,
        ))
    };
    match result {
        Ok(doc) if !doc.chapters.is_empty() => {
            state.message = format!("Loaded {}", doc.source);
            state.document = doc;
            state.selected_chapter = 0;
        }
        Ok(_) => state.message = "No readable text found".into(),
        Err(err) => state.message = format!("Could not load source: {err}"),
    }
}

fn speak_chapter(state: &mut StudioState, _: &mut Tx) {
    if let Some(chapter) = state.document.chapters.get(state.selected_chapter) {
        state.send(DaemonRequest::Speak {
            text: chapter.text.clone(),
            model_id: None,
            voice: Some(state.config.default_voice.clone()),
            speed: Some(state.config.default_speed),
            app_id: Some("pex-studio".into()),
            coalesce: false,
        });
        state.message = format!("Speaking {}", chapter.title);
    }
}
fn select_chapter(state: &mut StudioState, index: usize) {
    state.selected_chapter = index;
}
fn pause_resume(state: &mut StudioState, _: &mut Tx) {
    if state.status.playback_state.eq_ignore_ascii_case("playing") {
        state.send(DaemonRequest::Pause);
    } else {
        state.send(DaemonRequest::Resume);
    }
}
fn stop_playback(state: &mut StudioState, _: &mut Tx) {
    state.send(DaemonRequest::Stop);
}
fn unload_model(state: &mut StudioState, _: &mut Tx) {
    state.send(DaemonRequest::UnloadModel);
}
fn export_audio(state: &mut StudioState, format: &'static str) {
    if let Some(tx) = &state.job_tx {
        if let Some(chapter) = state.document.chapters.get(state.selected_chapter) {
            let _ = tx.send(StudioJob::Export {
                format,
                title: chapter.title.clone(),
                text: chapter.text.clone(),
            });
            state.message = "Exporting...".into();
        } else {
            state.message = "There is no chapter to export".into();
        }
    } else {
        state.message = "Export is unavailable in this window".into();
    }
}
fn export_m4b(state: &mut StudioState, _: &mut Tx) {
    export_audio(state, "m4b");
}
fn export_wav(state: &mut StudioState, _: &mut Tx) {
    export_audio(state, "wav");
}

fn install_model(state: &mut StudioState, id: &str) {
    if let Some(tx) = &state.job_tx {
        let _ = tx.send(StudioJob::Install(id.to_string()));
        state.message = format!("Installing {id}...");
    } else {
        state.message = "Install is unavailable in this window".into();
    }
}

fn set_default_model(state: &mut StudioState, id: &str) {
    state.config.default_short_model = id.to_string();
    state.config.default_long_model = id.to_string();
    state.message = match state.config.save_to(&PexConfig::config_path()) {
        Ok(()) => format!("Default model set to {id}"),
        Err(error) => format!("Could not save default model: {error}"),
    };
}

fn install_launcher(state: &mut StudioState, _: &mut Tx) {
    let result = (|| -> std::io::Result<PathBuf> {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let path = home.join(".local/share/applications/pex.desktop");
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(
            &path,
            "[Desktop Entry]\nType=Application\nName=Pex Studio\nExec=pex ui --studio\nTerminal=false\nCategories=Audio;Utility;\n",
        )?;
        Ok(path)
    })();
    state.message = match result {
        Ok(path) => format!("Installed launcher at {}", path.display()),
        Err(error) => format!("Could not install launcher: {error}"),
    };
}

fn set_speed(state: &mut StudioState, speed: f32) {
    state.config.default_speed = speed;
}
fn set_idle_offload(state: &mut StudioState, seconds: u64) {
    state.config.idle_unload_secs = seconds;
}
fn speed_08(s: &mut StudioState, _: &mut Tx) {
    set_speed(s, 0.8);
}
fn speed_10(s: &mut StudioState, _: &mut Tx) {
    set_speed(s, 1.0);
}
fn speed_125(s: &mut StudioState, _: &mut Tx) {
    set_speed(s, 1.25);
}
fn speed_15(s: &mut StudioState, _: &mut Tx) {
    set_speed(s, 1.5);
}
fn speed_20(s: &mut StudioState, _: &mut Tx) {
    set_speed(s, 2.0);
}
fn offload_30(s: &mut StudioState, _: &mut Tx) {
    set_idle_offload(s, 30);
}
fn offload_60(s: &mut StudioState, _: &mut Tx) {
    set_idle_offload(s, 60);
}
fn offload_120(s: &mut StudioState, _: &mut Tx) {
    set_idle_offload(s, 120);
}
fn install_id(s: &mut StudioState, id: &str) {
    install_model(s, id);
}
fn default_id(s: &mut StudioState, id: &str) {
    set_default_model(s, id);
}
fn install_kokoro_int8(s: &mut StudioState, _: &mut Tx) {
    install_id(s, "kokoro-82m-int8");
}
fn install_kokoro_fp16(s: &mut StudioState, _: &mut Tx) {
    install_id(s, "kokoro-82m-fp16");
}
fn install_piper(s: &mut StudioState, _: &mut Tx) {
    install_id(s, "piper-en-us-lessac");
}
fn install_f5(s: &mut StudioState, _: &mut Tx) {
    install_id(s, "f5-tts-fp16");
}
fn install_chatterbox(s: &mut StudioState, _: &mut Tx) {
    install_id(s, "chatterbox-turbo");
}
fn install_qwen(s: &mut StudioState, _: &mut Tx) {
    install_id(s, "qwen3-tts-0.6b");
}
fn default_kokoro_int8(s: &mut StudioState, _: &mut Tx) {
    default_id(s, "kokoro-82m-int8");
}
fn default_kokoro_fp16(s: &mut StudioState, _: &mut Tx) {
    default_id(s, "kokoro-82m-fp16");
}
fn default_piper(s: &mut StudioState, _: &mut Tx) {
    default_id(s, "piper-en-us-lessac");
}
fn default_f5(s: &mut StudioState, _: &mut Tx) {
    default_id(s, "f5-tts-fp16");
}
fn default_chatterbox(s: &mut StudioState, _: &mut Tx) {
    default_id(s, "chatterbox-turbo");
}
fn default_qwen(s: &mut StudioState, _: &mut Tx) {
    default_id(s, "qwen3-tts-0.6b");
}
fn toggle_strip_markdown(state: &mut StudioState, _: &mut Tx) {
    state.config.hygiene.strip_markdown = !state.config.hygiene.strip_markdown;
}
fn toggle_collapse_urls(state: &mut StudioState, _: &mut Tx) {
    state.config.hygiene.collapse_urls = !state.config.hygiene.collapse_urls;
}
fn cycle_code_mode(state: &mut StudioState, _: &mut Tx) {
    state.config.hygiene.code_block_mode = match state.config.hygiene.code_block_mode {
        CodeBlockMode::Skip => CodeBlockMode::Summarize,
        CodeBlockMode::Summarize => CodeBlockMode::Read,
        CodeBlockMode::Read => CodeBlockMode::Skip,
    };
}
fn load_default_rules(state: &mut StudioState, _: &mut Tx) {
    state.rules = RulesConfig::default_examples();
    state.message = "Loaded example rules".into();
}
fn save_configs(state: &mut StudioState, _: &mut Tx) {
    let result = state
        .config
        .save_to(&PexConfig::config_path())
        .and_then(|_| state.rules.save_to(&RulesConfig::path()));
    state.message = match result {
        Ok(()) => "Saved config.toml and rules.toml".into(),
        Err(e) => format!("Save failed: {e}"),
    };
}

fn studio_btn_styled(
    key: &str,
    label_txt: &str,
    bg: Color,
    border_color: Color,
    fg: Color,
    radius: f32,
    on_click: fn(&mut StudioState, &mut Tx),
) -> El {
    el().key(key)
        .role("button")
        .label(label_txt)
        .hit()
        .px(12.0)
        .py(6.0)
        .radius(radius)
        .fill(bg)
        .border(1.0, border_color)
        .on_press_tx(on_click)
        .child(
            text(label_txt)
                .font(TextStyle::new(12.0, 600.0))
                .color(fg),
        )
}

fn studio_button(
    key: &str,
    label_txt: &str,
    active: bool,
    on_click: fn(&mut StudioState, &mut Tx),
) -> El {
    let st = stitch_theme();
    if active {
        studio_btn_styled(
            key,
            label_txt,
            st.pill_active,
            st.pill_border,
            st.text,
            9999.0,
            on_click,
        )
    } else {
        studio_btn_styled(
            key,
            label_txt,
            st.btn_bg,
            st.border,
            st.text,
            9999.0,
            on_click,
        )
    }
}

fn studio_green_button(
    key: &str,
    label_txt: &str,
    on_click: fn(&mut StudioState, &mut Tx),
) -> El {
    let st = stitch_theme();
    studio_btn_styled(
        key,
        label_txt,
        st.green_fill,
        st.green_fill,
        st.dark_text,
        9999.0,
        on_click,
    )
}

fn studio_white_button(
    key: &str,
    label_txt: &str,
    on_click: fn(&mut StudioState, &mut Tx),
) -> El {
    let st = stitch_theme();
    studio_btn_styled(
        key,
        label_txt,
        st.white_pill,
        st.white_pill,
        st.dark_text,
        9999.0,
        on_click,
    )
}

fn studio_tab_button(
    key: &str,
    label_txt: &str,
    active: bool,
    on_click: fn(&mut StudioState, &mut Tx),
) -> El {
    let st = stitch_theme();
    if active {
        studio_btn_styled(
            key,
            label_txt,
            st.pill_active,
            st.pill_border,
            st.text,
            9999.0,
            on_click,
        )
    } else {
        studio_btn_styled(
            key,
            label_txt,
            Color::TRANSPARENT,
            Color::TRANSPARENT,
            st.text_muted,
            9999.0,
            on_click,
        )
    }
}

fn studio_card(st: &StitchTheme) -> El {
    col()
        .w_full()
        .px(14.0)
        .py(12.0)
        .gap(10.0)
        .radius(12.0)
        .fill(st.card)
        .border(1.0, st.border)
}

fn studio_models_view(s: &StudioState, st: &StitchTheme) -> El {
    let hardware = HardwareProfile::detect();
    let guard_pct = if hardware.available_ram_mb > 0 {
        ((s.config.unified_memory_floor_mb as f32 / hardware.available_ram_mb as f32) * 100.0)
            .min(100.0)
    } else {
        0.0
    };
    let hardware_info = format!(
        "Hardware Tier · {}   ·   Available RAM · {} MB   ·   Unified Memory Guard floor · {} MB",
        hardware.tier, hardware.available_ram_mb, s.config.unified_memory_floor_mb
    );

    let mut speed_pills = row().gap(4.0);
    for (speed, label) in [
        (0.8_f32, "0.8x"),
        (1.0, "1.0x"),
        (1.25, "1.25x"),
        (1.5, "1.5x"),
        (2.0, "2.0x"),
    ] {
        let key = format!("speed-{}", label.replace('.', "-"));
        let callback = if speed == 0.8 {
            speed_08
        } else if speed == 1.0 {
            speed_10
        } else if speed == 1.25 {
            speed_125
        } else if speed == 1.5 {
            speed_15
        } else {
            speed_20
        };
        let active = (s.config.default_speed - speed).abs() < f32::EPSILON;
        speed_pills = speed_pills.child(studio_btn_styled(
            &key,
            label,
            if active { st.pill_active } else { Color::TRANSPARENT },
            if active { st.pill_border } else { Color::TRANSPARENT },
            if active { st.text } else { st.text_muted },
            9999.0,
            callback,
        ));
    }
    let speed_card = row()
        .grow(1.0)
        .center_y()
        .px(14.0)
        .py(10.0)
        .radius(12.0)
        .fill(st.card)
        .border(1.0, st.border)
        .child(
            text("Speed")
                .font(TextStyle::new(12.0, 500.0))
                .color(st.text)
                .grow(1.0),
        )
        .child(
            row()
                .px(4.0)
                .py(3.0)
                .radius(9999.0)
                .fill(st.bg)
                .border(1.0, st.border)
                .child(speed_pills),
        );

    let mut offload_pills = row().gap(4.0);
    for seconds in [30_u64, 60, 120] {
        let key = format!("offload-{seconds}");
        let callback = match seconds {
            30 => offload_30,
            60 => offload_60,
            _ => offload_120,
        };
        let active = s.config.idle_unload_secs == seconds;
        offload_pills = offload_pills.child(studio_btn_styled(
            &key,
            &format!("{seconds}s"),
            if active { st.pill_active } else { Color::TRANSPARENT },
            if active { st.pill_border } else { Color::TRANSPARENT },
            if active { st.text } else { st.text_muted },
            9999.0,
            callback,
        ));
    }
    let offload_card = row()
        .grow(1.0)
        .center_y()
        .px(14.0)
        .py(10.0)
        .radius(12.0)
        .fill(st.card)
        .border(1.0, st.border)
        .child(
            text("Idle Offload")
                .font(TextStyle::new(12.0, 500.0))
                .color(st.text)
                .grow(1.0),
        )
        .child(
            row()
                .px(4.0)
                .py(3.0)
                .radius(9999.0)
                .fill(st.bg)
                .border(1.0, st.border)
                .child(offload_pills),
        );

    let models_root = PexConfig::models_dir();
    let mut model_rows = col().w_full().gap(8.0);
    for model in curated_catalog() {
        let installed = model.is_installed(&models_root);
        let is_default =
            s.config.default_short_model == model.id || s.config.default_long_model == model.id;
        let badge = if installed && is_default {
            "Installed · Default"
        } else if installed {
            "Installed"
        } else {
            "Not Installed"
        };
        let estimate = match model.estimated_vram_mb {
            Some(vram) => format!("RAM {} MB · VRAM {} MB", model.estimated_ram_mb, vram),
            None => format!("RAM {} MB", model.estimated_ram_mb),
        };
        let id = model.id.clone();
        let mut model_row = row().w_full().center_y().gap(10.0).child(
            col()
                .grow(1.0)
                .gap(2.0)
                .child(
                    text(model.display_name.clone())
                        .font(TextStyle::new(13.0, 600.0))
                        .color(st.text),
                )
                .child(
                    text(format!("{badge} · {estimate}"))
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                ),
        );
        if !installed {
            let callback = match id.as_str() {
                "kokoro-82m-int8" => install_kokoro_int8,
                "kokoro-82m-fp16" => install_kokoro_fp16,
                "piper-en-us-lessac" => install_piper,
                "f5-tts-fp16" => install_f5,
                "chatterbox-turbo" => install_chatterbox,
                _ => install_qwen,
            };
            model_row = model_row.child(studio_button(
                &format!("install-{}", id),
                "Install",
                false,
                callback,
            ));
        } else {
            let callback = match id.as_str() {
                "kokoro-82m-int8" => default_kokoro_int8,
                "kokoro-82m-fp16" => default_kokoro_fp16,
                "piper-en-us-lessac" => default_piper,
                "f5-tts-fp16" => default_f5,
                "chatterbox-turbo" => default_chatterbox,
                _ => default_qwen,
            };
            model_row = model_row.child(studio_button(
                &format!("default-{}", id),
                "Set Default",
                is_default,
                callback,
            ));
        }
        model_rows = model_rows.child(
            model_row
                .px(14.0)
                .py(10.0)
                .radius(12.0)
                .fill(st.card)
                .border(1.0, st.border),
        );
    }

    col()
        .w_full()
        .grow(1.0)
        .gap(10.0)
        .child(
            row()
                .w_full()
                .center_y()
                .px(14.0)
                .py(10.0)
                .radius(10.0)
                .fill(st.card)
                .border(1.0, st.border)
                .gap(10.0)
                .child(
                    text(hardware_info)
                        .grow(1.0)
                        .truncate()
                        .font(TextStyle::new(12.0, 500.0))
                        .color(st.text),
                )
                .child(
                    text(format!("{guard_pct:.1}% Guard"))
                        .font(TextStyle::new(11.0, 500.0))
                        .color(st.text_muted),
                ),
        )
        .child(row().w_full().gap(10.0).child(speed_card).child(offload_card))
        .child(
            col()
                .w_full()
                .grow(1.0)
                .scroll(rune::ScrollSpec::default())
                .child(model_rows),
        )
        .child(
            row()
                .w_full()
                .center_y()
                .gap(10.0)
                .child(
                    row()
                        .grow(1.0)
                        .center_y()
                        .gap(8.0)
                        .child(
                            text("Select text in any app, then run:")
                                .font(TextStyle::new(12.0, 400.0))
                                .color(st.text_muted),
                        )
                        .child(
                            el().px(8.0)
                                .py(3.0)
                                .radius(6.0)
                                .fill(st.card_nested)
                                .border(1.0, st.border)
                                .child(
                                    text("pex trigger read-selection")
                                        .font(TextStyle::new(11.0, 500.0))
                                        .color(st.text),
                                ),
                        ),
                )
                .child(studio_button(
                    "install-launcher",
                    "Install App Launcher",
                    false,
                    install_launcher,
                ))
                .child(studio_white_button(
                    "save-model-settings",
                    "Save",
                    save_configs,
                )),
        )
}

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
        .child(studio_tab_button(
            "tab-reader",
            "Reader",
            s.tab == StudioTab::Reader,
            studio_reader,
        ))
        .child(studio_tab_button(
            "tab-rules",
            "Rules",
            s.tab == StudioTab::Rules,
            studio_rules,
        ))
        .child(studio_tab_button(
            "tab-voices",
            "Voices",
            s.tab == StudioTab::Voices,
            studio_voices,
        ))
        .child(studio_tab_button(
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

    let content = if s.tab == StudioTab::Reader {
        let mut chapters = col().w_full().gap(4.0);
        let total_words: usize = s
            .document
            .chapters
            .iter()
            .map(|c| c.text.split_whitespace().count())
            .sum();
        for (i, chapter) in s.document.chapters.iter().enumerate() {
            let selected = i == s.selected_chapter;
            let label = format!(
                "{}{}",
                if selected { "● " } else { "  " },
                chapter.title
            );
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
                            .child(
                                el().w(6.0)
                                    .h(6.0)
                                    .radius(9999.0)
                                    .fill(if selected {
                                        st.green
                                    } else {
                                        Color::TRANSPARENT
                                    }),
                            )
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

        let sentence_progress = if s.status.total_sentences > 0 {
            format!(
                "{} / {}",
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
                        text(sentence_progress)
                            .font(TextStyle::new(11.0, 400.0))
                            .color(st.text_muted),
                    )
                    .child(
                        el().grow(1.0)
                            .h(4.0)
                            .radius(9999.0)
                            .fill(st.border),
                    ),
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
    } else if s.tab == StudioTab::Models {
        studio_models_view(s, &st)
    } else if s.tab == StudioTab::Voices {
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
                        .border(
                            1.0,
                            if selected { st.green_border } else { st.border },
                        )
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
                    .border(
                        1.0,
                        if selected { st.green_border } else { st.border },
                    )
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
                        text(if s.cloned_voices.is_empty() && selected_profile.is_none() {
                            metadata
                        } else {
                            metadata
                        })
                        .key("selected-voice-metadata")
                        .grow(1.0)
                        .font(TextStyle::new(11.0, 400.0))
                        .color(st.text_muted),
                    )
                    .child(
                        el().w(6.0)
                            .h(6.0)
                            .radius(9999.0)
                            .fill(st.green),
                    ),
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
    } else {
        let preview_source =
            "# Example heading\nVisit https://example.com and read `cargo test` with k8s.";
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
        let active_rules_count = usize::from(s.config.hygiene.strip_markdown)
            + usize::from(s.config.hygiene.collapse_urls);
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
                studio_card(&st)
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
                studio_card(&st)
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
                studio_card(&st)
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
    };

    col()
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
                .child(
                    el().w(6.0)
                        .h(6.0)
                        .radius(9999.0)
                        .fill(st.green),
                )
                .child(
                    text(s.message.clone())
                        .key("studio-message")
                        .font(TextStyle::new(12.0, 400.0))
                        .color(st.text_muted),
                ),
        )
        .child(tabs)
        .child(content)
        .child(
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

fn studio_spec() -> AppSpec<StudioState> {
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

fn app_spec() -> AppSpec<UiState> {
    AppSpec {
        scenes: &[
            ("idle", |_| {}),
            ("loading", |s| {
                s.status.model_state = "loading".into();
                s.status.loaded_model = Some("kokoro-82m-int8".into());
            }),
            ("playing", |s| {
                s.status.loaded_model = Some("kokoro-82m-int8".into());
                s.status.model_state = "idle_countdown".into();
                s.status.idle_remaining_secs = Some(52);
                s.status.playback_state = "playing".into();
                s.status.current_sentence = 1;
                s.status.total_sentences = 5;
            }),
            ("paused", |s| {
                s.status.loaded_model = None;
                s.status.model_state = "unloaded".into();
                s.status.playback_state = "paused".into();
                s.status.current_sentence = 2;
                s.status.total_sentences = 5;
            }),
        ],
        ..AppSpec::new("Pex Mini-Player", MINI_SIZE, UiState::default, view)
    }
}

fn send_sync_request(socket: &Path, req: &DaemonRequest) -> Result<DaemonResponse, String> {
    let mut stream = UnixStream::connect(socket).map_err(|e| e.to_string())?;
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .map_err(|e| e.to_string())?;
    let payload = serde_json::to_vec(req).map_err(|e| e.to_string())?;
    let len = u32::try_from(payload.len()).map_err(|_| "frame too large".to_string())?;
    stream
        .write_all(&len.to_le_bytes())
        .map_err(|e| e.to_string())?;
    stream.write_all(&payload).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;

    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
    let resp_len = u32::from_le_bytes(len_buf) as usize;
    let mut resp_buf = vec![0u8; resp_len];
    stream
        .read_exact(&mut resp_buf)
        .map_err(|e| e.to_string())?;
    serde_json::from_slice(&resp_buf).map_err(|e| e.to_string())
}

fn find_pex_binary() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|parent| parent.join("pex")))
        .filter(|path| path.is_file())
        .or_else(|| {
            std::env::split_paths(&std::env::var_os("PATH")?)
                .map(|dir| dir.join("pex"))
                .find(|path| path.is_file())
        })
}

fn start_daemon_if_needed(socket: &Path) {
    if UnixStream::connect(socket).is_ok() {
        return;
    }
    let Some(pex) = find_pex_binary() else {
        return;
    };
    let mut command = std::process::Command::new(pex);
    command
        .arg("daemon")
        .arg("--socket")
        .arg(socket)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let Ok(mut child) = command.spawn() else {
        return;
    };
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while std::time::Instant::now() < deadline {
        if UnixStream::connect(socket).is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn export_chapter(title: &str, text: &str, format: &str) -> Result<PathBuf, String> {
    let pex = find_pex_binary().ok_or_else(|| "pex executable not found".to_string())?;
    let slug = title
        .to_lowercase()
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("-");
    let slug = if slug.is_empty() { "chapter" } else { &slug };
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let input = std::env::temp_dir().join(format!("pex-export-{}-{nonce}.md", std::process::id()));
    std::fs::write(&input, text).map_err(|error| error.to_string())?;
    let output_dir = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Music");
    let output_dir = if std::fs::create_dir_all(&output_dir).is_ok() {
        output_dir
    } else {
        std::env::temp_dir()
    };
    let output = output_dir.join(format!("pex-{slug}.{format}"));
    let result = std::process::Command::new(pex)
        .arg("synth")
        .arg("--input")
        .arg(&input)
        .arg("--output")
        .arg(&output)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .output()
        .map_err(|error| error.to_string())?;
    let _ = std::fs::remove_file(&input);
    if result.status.success() {
        Ok(output)
    } else {
        Err(String::from_utf8_lossy(&result.stderr).trim().to_string())
    }
}

fn parse_pex_args() -> (PathBuf, Option<String>, Vec<String>, bool, bool) {
    let mut socket = PexConfig::socket_path();
    let mut loading = None;
    let mut passthrough = Vec::new();
    let mut headless = false;
    let mut studio = false;

    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--studio" => studio = true,
            "--socket" => {
                if let Some(val) = iter.next() {
                    socket = PathBuf::from(val);
                }
            }
            "--loading" => {
                loading = iter.next();
            }
            flag @ ("--snap" | "--tree" | "--scene" | "--script" | "--trace" | "--strip"
            | "--video" | "--html" | "--desktop") => {
                headless = true;
                passthrough.push(flag.to_string());
                if let Some(val) = iter.next() {
                    passthrough.push(val);
                }
            }
            other if other.starts_with('-') => passthrough.push(other.to_string()),
            _ => {}
        }
    }
    (socket, loading, passthrough, headless, studio)
}

fn main() {
    let (socket, loading_model, rune_args, headless, studio) = parse_pex_args();

    let mut args = vec!["pex-ui".to_string()];
    args.extend(rune_args);

    if headless && studio {
        rune::run_windows_with_args(RunOptions::default(), args, move |_| {
            let (action_tx, action_rx) = mpsc::channel::<DaemonRequest>();
            let init_state = StudioState {
                action_tx: Some(action_tx),
                ..Default::default()
            };
            let app = App::new(studio_spec()).init(move || init_state);
            let actions_socket = socket.clone();
            std::thread::spawn(move || {
                while let Ok(req) = action_rx.recv() {
                    let _ = send_sync_request(&actions_socket, &req);
                }
            });
            vec![WindowSpec::from_app("Pex Studio", app)]
        });
        return;
    }

    if headless {
        rune::run_windows_with_args(RunOptions::default(), args, move |_| {
            let mut init_state = UiState {
                loading_model: loading_model.clone(),
                socket: socket.clone(),
                ..Default::default()
            };
            if loading_model.is_some() {
                init_state.status.model_state = "loading".into();
            }
            let app = App::new(app_spec()).init(move || init_state);
            vec![
                WindowSpec::from_app("pex-mini-player", app).options(WindowOptions {
                    transparent: true,
                    ..Default::default()
                }),
            ]
        });
        return;
    }

    if studio {
        start_daemon_if_needed(&socket);
        let socket_for_poll = socket.clone();
        let socket_for_actions = socket.clone();
        rune::run_windows_with_args(RunOptions::default(), args, move |_| {
            let (action_tx, action_rx) = mpsc::channel::<DaemonRequest>();
            let (job_tx, job_rx) = mpsc::channel::<StudioJob>();
            let init_state = StudioState {
                action_tx: Some(action_tx),
                job_tx: Some(job_tx),
                ..Default::default()
            };
            let app = App::new(studio_spec()).init(move || init_state);
            let handle = app.handle();
            let job_handle = handle.clone();
            std::thread::spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    match job {
                        StudioJob::Install(id) => {
                            let started = id.clone();
                            job_handle
                                .update(move |s, _| s.message = format!("Installing {started}..."));
                            let install_id = id.clone();
                            let result = std::thread::spawn(move || {
                                let spec = curated_catalog()
                                    .into_iter()
                                    .find(|model| model.id == install_id)
                                    .ok_or_else(|| "Unknown model".to_string())?;
                                let runtime = tokio::runtime::Builder::new_multi_thread()
                                    .enable_all()
                                    .build()
                                    .map_err(|error| error.to_string())?;
                                runtime
                                    .block_on(pex_core::download::install_model(
                                        &spec,
                                        &PexConfig::models_dir(),
                                    ))
                                    .map_err(|error| error.to_string())
                            })
                            .join()
                            .unwrap_or_else(|_| Err("model installer panicked".into()));
                            let message = match result {
                                Ok(()) => format!("Installed {id}"),
                                Err(error) => format!("Could not install {id}: {error}"),
                            };
                            job_handle.update(move |s, _| s.message = message);
                        }
                        StudioJob::Export {
                            format,
                            title,
                            text,
                        } => {
                            let message = match export_chapter(&title, &text, format) {
                                Ok(path) => format!("Saved {}", path.display()),
                                Err(error) => format!("Export failed: {error}"),
                            };
                            job_handle.update(move |s, _| s.message = message);
                        }
                    }
                }
            });
            std::thread::spawn(move || {
                while let Ok(req) = action_rx.recv() {
                    match send_sync_request(&socket_for_actions, &req) {
                        Ok(DaemonResponse::Error { message }) => {
                            let message = message.clone();
                            handle.update(move |s, _| s.message = message);
                        }
                        Ok(DaemonResponse::Ok { message }) => {
                            let message = message.clone();
                            handle.update(move |s, _| s.message = message);
                        }
                        Ok(DaemonResponse::Status(status)) => {
                            handle.update(move |s, _| s.status = status)
                        }
                        Err(err) => handle
                            .update(move |s, _| s.message = format!("Daemon unavailable: {err}")),
                    }
                }
            });
            let poll_handle = app.handle();
            std::thread::spawn(move || {
                loop {
                    if let Ok(DaemonResponse::Status(status)) =
                        send_sync_request(&socket_for_poll, &DaemonRequest::Status)
                    {
                        poll_handle.update(move |s, _| s.status = status);
                    }
                    std::thread::sleep(Duration::from_millis(500));
                }
            });
            vec![WindowSpec::from_app("Pex Studio", app)]
        });
        return;
    }

    start_daemon_if_needed(&socket);
    let socket_for_poll = socket.clone();
    let socket_for_actions = socket;

    rune::run_windows_with_args(RunOptions { accessory: true }, args, move |_| {
        let (action_tx, action_rx) = mpsc::channel::<DaemonRequest>();
        let (read_sel_tx, read_sel_rx) = mpsc::channel::<()>();
        let (quit_tx, quit_rx) = mpsc::channel::<()>();
        let mut init_state = UiState {
            loading_model: loading_model.clone(),
            action_tx: Some(action_tx),
            read_sel_tx: Some(read_sel_tx),
            quit_tx: Some(quit_tx),
            socket: socket_for_poll.clone(),
            ..Default::default()
        };
        if loading_model.is_some() {
            init_state.status.model_state = "loading".into();
        }

        let mut app = App::new(app_spec()).windowless();
        let pill = app.overlay(
            OverlaySpec::new("Pex Mini-Player", MINI_SIZE, view)
                .options(OverlayOptions {
                    display: DisplayTarget::Primary,
                    placement: Some(OverlayPlacement::Edge {
                        edge: ScreenEdge::Bottom,
                        margin: 24.0,
                        align: Align::Center,
                        inset: 0.0,
                    }),
                    level: OverlayLevel::AboveOverlays,
                    keys: KeyPolicy::None,
                    input: OverlayInput::Regions,
                    ..Default::default()
                })
                .renderer(RendererKind::Cpu),
            init_state,
        );
        pill.show();

        let pill_quit = pill.clone();
        let app_quit = app.handle();
        std::thread::spawn(move || {
            if quit_rx.recv().is_ok() {
                pill_quit.hide();
                app_quit.quit();
            }
        });

        let pill_actions = pill.clone();
        std::thread::spawn(move || {
            while let Ok(req) = action_rx.recv() {
                if let Err(err) = send_sync_request(&socket_for_actions, &req) {
                    pill_actions.update(move |s, _| s.error = Some(err));
                }
            }
        });

        let pill_read = pill.clone();
        let socket_for_read = socket_for_poll.clone();
        std::thread::spawn(move || {
            while read_sel_rx.recv().is_ok() {
                match capture_selection_text() {
                    Ok(Some((text, app_id))) => {
                        let req = DaemonRequest::Speak {
                            text,
                            model_id: None,
                            voice: None,
                            speed: None,
                            app_id,
                            coalesce: false,
                        };
                        if let Err(err) = send_sync_request(&socket_for_read, &req) {
                            pill_read.update(move |s, _| {
                                s.loading_model = None;
                                s.error = Some(err);
                            });
                        }
                    }
                    Ok(None) => {
                        pill_read.update(|s, _| {
                            s.loading_model = None;
                            s.error = Some("No highlighted text or clipboard found".into());
                        });
                    }
                    Err(err) => {
                        pill_read.update(move |s, _| {
                            s.loading_model = None;
                            s.error = Some(err);
                        });
                    }
                }
            }
        });

        let pill_poll = pill.clone();
        std::thread::spawn(move || {
            loop {
                match send_sync_request(&socket_for_poll, &DaemonRequest::Status) {
                    Ok(DaemonResponse::Status(status)) => {
                        pill_poll.update(move |s, _| {
                            s.status = status;
                            s.error = None;
                            if s.status.loaded_model.is_some() || s.status.model_state == "unloaded"
                            {
                                s.loading_model = None;
                            }
                        });
                    }
                    Ok(DaemonResponse::Error { message }) => {
                        pill_poll.update(move |s, _| s.error = Some(message));
                    }
                    Ok(DaemonResponse::Ok { .. }) => {}
                    Err(_) => {
                        // Daemon not up yet or shut down; keep last status until connected.
                    }
                }
                std::thread::sleep(Duration::from_millis(250));
            }
        });

        vec![
            WindowSpec::from_app("pex-mini-player", app).options(WindowOptions {
                transparent: true,
                ..Default::default()
            }),
        ]
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::{Env, Runtime};
    use std::cell::{Cell, RefCell};

    #[test]
    fn mini_player_buttons_dispatch_daemon_actions() {
        let (tx, rx) = mpsc::channel();
        let state = UiState {
            status: DaemonStatus {
                pid: 1,
                loaded_model: Some("kokoro-82m-int8".into()),
                worker_pid: Some(99),
                model_state: "idle_countdown".into(),
                idle_remaining_secs: Some(45),
                playback_state: "playing".into(),
                current_sentence: 1,
                total_sentences: 4,
                audio_stream_active: true,
                rss_mb: 10,
            },
            loading_model: None,
            error: None,
            action_tx: Some(tx),
            read_sel_tx: None,
            quit_tx: None,
            socket: PexConfig::socket_path(),
            speed_index: 0,
        };
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state, view, MINI_SIZE, env);
        rt.frame(0.0);

        let (tx, ty) = rt.find("toggle").unwrap();
        rt.pointer_down(tx, ty);
        rt.pointer_up(tx, ty);
        rt.frame(1.0 / 60.0);
        assert!(matches!(rx.try_recv(), Ok(DaemonRequest::Pause)));

        let (sx, sy) = rt.find("speed").unwrap();
        rt.pointer_down(sx, sy);
        rt.pointer_up(sx, sy);
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.25).abs() < f32::EPSILON)
        );
    }

    #[test]
    fn mini_player_read_sel_triggers_capture_channel() {
        let (sel_tx, sel_rx) = mpsc::channel();
        let state = UiState {
            read_sel_tx: Some(sel_tx),
            ..Default::default()
        };
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state, view, MINI_SIZE, env);
        rt.frame(0.0);
        let (rx, ry) = rt.find("read-sel").unwrap();
        rt.pointer_down(rx, ry);
        rt.pointer_up(rx, ry);
        rt.frame(1.0 / 60.0);
        assert!(sel_rx.try_recv().is_ok());
    }

    #[test]
    fn mini_player_close_button_triggers_quit_channel() {
        let (quit_tx, quit_rx) = mpsc::channel();
        let state = UiState {
            quit_tx: Some(quit_tx),
            ..Default::default()
        };
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state, view, MINI_SIZE, env);
        rt.frame(0.0);
        let (cx, cy) = rt.find("close").unwrap();
        assert!((0.0..=MINI_SIZE.0).contains(&cx));
        assert!((0.0..=MINI_SIZE.1).contains(&cy));
        rt.pointer_down(cx, cy);
        rt.pointer_up(cx, cy);
        rt.frame(1.0 / 60.0);
        assert!(quit_rx.try_recv().is_ok());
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
    fn mini_player_speed_button_dispatches_set_speed() {
        let (tx, rx) = mpsc::channel();
        let state = UiState {
            action_tx: Some(tx),
            ..Default::default()
        };
        let env = Env {
            system_dark: true,
            scale: 2.0,
        };
        let mut rt = Runtime::new(state.clone(), view, MINI_SIZE, env);
        rt.frame(0.0);
        let (x, y) = rt.find("speed").unwrap();
        rt.pointer_down(x, y);
        rt.pointer_up(x, y);
        rt.frame(1.0 / 60.0);
        assert!(
            matches!(rx.try_recv(), Ok(DaemonRequest::SetSpeed { speed }) if (speed - 1.25).abs() < f32::EPSILON)
        );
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
}
