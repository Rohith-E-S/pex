use std::{
    io::{IsTerminal, Read},
    path::{Path, PathBuf},
    process::{Command as ProcessCommand, Stdio},
    str::FromStr,
    time::Duration,
};

use anyhow::{Context, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};
use pex_core::{
    catalog::{EngineKind, RuntimeKind, curated_catalog, find_model, recommended_models_for_tier},
    config::{AgentProfile, DictationInjectMode, PexConfig, SpokenMode, default_agent_label},
    download::{install_model, uninstall_model},
    hardware::{HardwareProfile, HardwareTier},
    ipc::{DaemonRequest, DaemonResponse, DaemonStatus, read_json_frame, write_json_frame},
    voices::VoiceStore,
};
use pex_daemon::{PexDaemon, http::serve_http_on};
use pex_mcp::McpServer;
use pex_text::{
    Bookmark, BookmarkStore, Chapter, RulesConfig,
    ingest::ingest_target,
    prepare_speech,
    sandbox::{SpeakHookContext, maybe_run_before_speak},
    spoken::{format_agent_reply, format_agent_reply_with_prefix},
};
use tokio::net::UnixStream;

#[derive(Debug, Parser)]
#[command(name = "pex", version, about = "Local text-to-speech")]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Guided first-run setup: downloads local TTS (and optional STT/VAD) models, configures Pex, and prints agent/hotkey snippets.
    Setup {
        #[arg(long)]
        model: Option<String>,
        /// Also download and configure local STT + Silero VAD for conversational voice mode.
        #[arg(long)]
        voice: bool,
        /// Explicit STT model id to install with `--voice` (overrides `--lang`).
        #[arg(long)]
        stt_model: Option<String>,
        /// Preferred language profile for `--voice`: en, eu, cjk, multi, or max.
        #[arg(long)]
        lang: Option<String>,
        /// Skip interactive prompts and accept recommended defaults.
        #[arg(short = 'y', long)]
        yes: bool,
        #[arg(long)]
        no_launcher: bool,
    },
    /// Start the speech daemon.
    Daemon {
        #[arg(long)]
        headless_audio: bool,
        #[arg(long)]
        test_synth: bool,
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        http: Option<std::net::SocketAddr>,
        /// Do not show a system tray icon for this daemon.
        #[arg(long)]
        no_tray: bool,
    },
    /// Run the stdio MCP server for AI coding agents.
    Mcp {
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        test_synth: bool,
        /// Do not start the Pex daemon automatically if it is not running.
        #[arg(long)]
        no_autostart: bool,
    },
    /// Start an OpenAI-compatible local TTS HTTP server (/v1/audio/speech).
    Serve {
        #[arg(long, default_value = "127.0.0.1:8765")]
        bind: std::net::SocketAddr,
        #[arg(long)]
        headless_audio: bool,
        #[arg(long)]
        test_synth: bool,
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Do not show a system tray icon for this daemon.
        #[arg(long)]
        no_tray: bool,
    },
    /// Manage saved voice cloning profiles.
    Voices {
        #[command(subcommand)]
        command: VoicesCommand,
    },
    /// Speak text through the daemon.
    Speak {
        #[arg(value_name = "TEXT", num_args = 0..)]
        text: Vec<String>,
        #[arg(long, conflicts_with = "text")]
        stdin: bool,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        voice: Option<String>,
        #[arg(long, value_parser = parse_speed)]
        speed: Option<f32>,
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        no_autostart: bool,
    },
    /// Synthesize text, documents, or URLs to WAV, MP3, or chaptered M4B.
    Synth {
        #[arg(value_name = "TEXT", num_args = 0..)]
        text: Vec<String>,
        #[arg(long, value_name = "FILE_OR_URL", conflicts_with = "text")]
        input: Option<String>,
        /// 1-based chapter number to render (default: whole document).
        #[arg(long)]
        chapter: Option<usize>,
        #[arg(long, value_name = "OUT")]
        output: PathBuf,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        voice: Option<String>,
        #[arg(long, value_parser = parse_speed)]
        speed: Option<f32>,
        #[arg(long)]
        test_synth: bool,
    },
    /// Read a document (MD, TXT, EPUB, PDF, HTML, URL) aloud via the daemon.
    Read {
        target: String,
        /// 1-based chapter number (default: first chapter, or the saved chapter with --resume).
        #[arg(long)]
        chapter: Option<usize>,
        #[arg(long)]
        resume: bool,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        voice: Option<String>,
        #[arg(long, value_parser = parse_speed)]
        speed: Option<f32>,
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        no_autostart: bool,
    },
    /// Manage pronunciation and per-app rules (~/.config/pex/rules.toml).
    Rules {
        #[command(subcommand)]
        command: RulesCommand,
    },
    /// Show daemon status.
    Status {
        #[arg(long)]
        json: bool,
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Unload the active model.
    Unload {
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Pause playback.
    Pause {
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Resume playback.
    Resume {
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Stop playback.
    Stop {
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Interrupt current speech (barge-in) and enter listening state.
    Interrupt {
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Restore playback gain after ducking.
    Unduck {
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Set active playback speed (0.5 to 3.0).
    Speed {
        #[arg(value_parser = parse_speed)]
        speed: f32,
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Cleanly shut down the running daemon.
    Shutdown {
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Capture a single voice turn from the local mic and print the transcript.
    Listen {
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        test_synth: bool,
        #[arg(long)]
        no_autostart: bool,
    },
    /// Transcribe a local WAV file via the daemon's HTTP/STT pipeline.
    Transcribe {
        path: PathBuf,
        #[arg(long)]
        http: Option<std::net::SocketAddr>,
        #[arg(long)]
        test_synth: bool,
    },
    /// Start an interactive local voice-mode loop (speak/listen via daemon).
    Voice {
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        test_synth: bool,
        #[arg(long)]
        no_autostart: bool,
    },
    /// Skip to the next paragraph.
    Next {
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Return to the previous paragraph.
    Prev {
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Run a playback, selection, or dictation action.
    Trigger {
        #[arg(value_enum)]
        action: TriggerAction,
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        no_ui: bool,
        /// Press Enter after inserting dictated text.
        #[arg(long)]
        submit: bool,
        /// Override dictation injection mode (auto, wtype, clipboard, ydotool, xdotool, clipboard_only).
        #[arg(long)]
        mode: Option<String>,
        /// Do not append a trailing space after inserted dictation text.
        #[arg(long)]
        no_trailing_space: bool,
        /// Print transcript to stdout instead of injecting into the focused window.
        #[arg(long)]
        stdout: bool,
    },
    /// Agent hook entry points (Claude Code, Codex, Antigravity, T3 Code).
    Hook {
        #[command(subcommand)]
        command: HookCommand,
    },
    /// Install or inspect coding-agent integrations.
    Integrations {
        #[command(subcommand)]
        command: IntegrationsCommand,
    },
    /// Manage personal dictation phrase replacements (config.toml dictation_dictionary).
    Dict {
        #[command(subcommand)]
        command: DictCommand,
    },
    /// Open the Rune floating mini-player or Studio window.
    Ui {
        #[arg(long)]
        studio: bool,
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        loading: Option<String>,
    },
    /// List or download speech models.
    Models {
        #[command(subcommand)]
        command: ModelsCommand,
    },
    /// Show or update configuration values in config.toml.
    Config {
        #[command(subcommand)]
        command: ConfigCommand,
    },
    /// Show detected hardware, installed models, and actionable fixes.
    Doctor {
        #[arg(long)]
        json: bool,
        /// Measure local VAD, resampling, and echo-suppression latency.
        #[arg(long)]
        bench: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ConfigCommand {
    /// Print the current configuration (with path).
    Show,
    /// Print one configuration value by key name.
    Get { key: String },
    /// Update and validate one configuration value in config.toml.
    Set { key: String, value: String },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TriggerAction {
    Toggle,
    Duck,
    Unduck,
    Interrupt,
    Stop,
    Next,
    Prev,
    Unload,
    ReadSelection,
    VoiceToggle,
    PushToTalk,
    Dictate,
    PttStart,
    PttStop,
}

#[derive(Debug, Subcommand)]
enum HookCommand {
    /// Read a coding-agent hook payload and speak the cleaned reply aloud.
    SpeakReply {
        /// Optional agent identifier (e.g. claude, codex, antigravity, t3code).
        #[arg(long)]
        agent: Option<String>,
        /// Spoken cleaning mode: full, concise, or summary (defaults to config).
        #[arg(long)]
        mode: Option<String>,
        /// Maximum sentences in concise mode (defaults to config).
        #[arg(long)]
        max_sentences: Option<usize>,
        /// Explicitly read hook payload from stdin.
        #[arg(long)]
        stdin: bool,
        /// Do not auto-start the daemon if it is not running.
        #[arg(long)]
        no_autostart: bool,
        /// Interrupt active speech instead of coalescing behind it.
        #[arg(long)]
        no_coalesce: bool,
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Optional raw JSON or text payload passed as a positional argument (e.g. Codex notify).
        #[arg(value_name = "PAYLOAD")]
        payload: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum IntegrationsCommand {
    /// Install or print integration config for claude, codex, antigravity, t3code, or all.
    Install {
        target: String,
        /// Show planned changes without writing files.
        #[arg(long)]
        dry_run: bool,
    },
    /// Inspect detected coding-agent configuration files and Pex integration status.
    Status,
}

#[derive(Debug, Subcommand)]
enum DictCommand {
    /// List configured dictation phrase replacements.
    List,
    /// Add or update a dictation phrase replacement.
    Add { phrase: String, replacement: String },
    /// Remove a dictation phrase replacement (case-insensitive).
    Remove { phrase: String },
}

#[derive(Debug, Subcommand)]
enum ModelsCommand {
    /// List models and their estimated requirements.
    List,
    /// Download and install a model.
    Pull { id: String },
    /// Delete a downloaded model's files from disk.
    Remove { id: String },
    /// Provision a uv Python sidecar environment (f5-tts, chatterbox, qwen3, g2p).
    SetupWorker { engine: String },
}

#[derive(Debug, Subcommand)]
enum VoicesCommand {
    /// List built-in and cloned voices.
    List,
    /// Register a cloned voice profile from a reference WAV clip.
    Add {
        name: String,
        #[arg(long = "ref")]
        reference_audio: PathBuf,
        #[arg(long)]
        transcript: Option<String>,
        #[arg(long, default_value = "f5-tts")]
        engine: String,
    },
    /// Remove a saved cloned voice profile.
    Remove { name: String },
}

#[derive(Debug, Subcommand)]
enum RulesCommand {
    /// Write example pronunciation and app rules to ~/.config/pex/rules.toml.
    Init {
        #[arg(long)]
        force: bool,
    },
    /// List configured pronunciation and per-app rules.
    List,
    /// Preview normalized text and overrides for sample input.
    Test {
        #[arg(value_name = "TEXT", num_args = 1..)]
        text: Vec<String>,
        #[arg(long)]
        app: Option<String>,
    },
}

/// `--speed` must be finite and inside the daemon's accepted 0.5–3.0 range;
/// clap would otherwise happily parse `inf`/`NaN`/negative values through.
fn parse_speed(value: &str) -> Result<f32, String> {
    let speed: f32 = value
        .parse()
        .map_err(|_| format!("invalid speed value: {value}"))?;
    if !speed.is_finite() || !(0.5..=3.0).contains(&speed) {
        return Err(format!("speed must be between 0.5 and 3.0, got {value}"));
    }
    Ok(speed)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Some(command) => run(command).await,
        None => print_quickstart().await,
    }
}

/// Convert a user-facing 1-based chapter number into a 0-based index.
fn resolve_chapter_index(chapter: Option<usize>, chapter_count: usize) -> anyhow::Result<usize> {
    match chapter {
        Some(0) => bail!("chapter numbers start at 1"),
        Some(number) => {
            let index = number - 1;
            if index >= chapter_count {
                bail!("chapter {number} is out of range (1..={chapter_count})");
            }
            Ok(index)
        }
        None => Ok(0),
    }
}

async fn run(command: Commands) -> anyhow::Result<()> {
    match command {
        Commands::Setup {
            model,
            voice,
            stt_model,
            lang,
            yes,
            no_launcher,
        } => run_setup(model, voice, stt_model, lang, yes, !no_launcher).await,
        Commands::Daemon {
            headless_audio,
            test_synth,
            socket,
            http,
            no_tray,
        } => {
            let config = PexConfig::load_or_default().context("loading Pex configuration")?;
            let socket = socket.unwrap_or_else(PexConfig::socket_path);
            let daemon = PexDaemon::new(
                config,
                HardwareProfile::detect(),
                headless_audio,
                test_synth,
            );
            if !no_tray {
                spawn_tray(&socket);
            }
            // Bind the HTTP listener up front: a bind failure must abort
            // startup visibly, not hide in a detached task behind a
            // misleading "listening" line.
            let http_listener = match http {
                Some(addr) => {
                    let listener = tokio::net::TcpListener::bind(addr)
                        .await
                        .with_context(|| format!("binding HTTP server on {addr}"))?;
                    eprintln!("pex HTTP server listening on http://{addr}");
                    Some(listener)
                }
                None => None,
            };
            eprintln!("pex daemon listening on {}", socket.display());
            let http_daemon = http_listener
                .as_ref()
                .map(|_| std::sync::Arc::clone(&daemon));
            let serving = daemon.serve_unix_socket(&socket);
            match http_listener {
                Some(listener) => {
                    let http_daemon = http_daemon.expect("cloned above when listener exists");
                    let serving_http = async move { serve_http_on(http_daemon, listener).await };
                    tokio::select! {
                        result = serving => result.context("serving daemon socket")?,
                        result = serving_http => result.context("serving HTTP API")?,
                        result = wait_for_shutdown_signal() => result.context("waiting for shutdown signal")?,
                    }
                }
                None => {
                    tokio::select! {
                        result = serving => result.context("serving daemon socket")?,
                        result = wait_for_shutdown_signal() => result.context("waiting for shutdown signal")?,
                    }
                }
            }
            Ok(())
        }
        Commands::Mcp {
            socket,
            test_synth,
            no_autostart,
        } => {
            let socket = socket.unwrap_or_else(PexConfig::socket_path);
            let mut server = McpServer::new(socket, test_synth);
            if !no_autostart {
                server = server.with_daemon_autostart(
                    std::env::current_exe().context("locating pex executable")?,
                );
            }
            server.serve_stdio().await
        }
        Commands::Serve {
            bind,
            headless_audio,
            test_synth,
            socket,
            no_tray,
        } => {
            let config = PexConfig::load_or_default().context("loading Pex configuration")?;
            let socket = socket.unwrap_or_else(PexConfig::socket_path);
            let daemon = PexDaemon::new(
                config,
                HardwareProfile::detect(),
                headless_audio,
                test_synth,
            );
            if !no_tray {
                spawn_tray(&socket);
            }
            let listener = tokio::net::TcpListener::bind(bind)
                .await
                .with_context(|| format!("binding HTTP speech API on {bind}"))?;
            eprintln!("pex OpenAI speech API listening on http://{bind}/v1/audio/speech");
            eprintln!("pex daemon listening on {}", socket.display());
            let serving_uds = std::sync::Arc::clone(&daemon).serve_unix_socket(&socket);
            let serving_http = serve_http_on(daemon, listener);
            tokio::select! {
                result = serving_http => result.context("serving HTTP speech API")?,
                result = serving_uds => result.context("serving daemon socket")?,
                result = wait_for_shutdown_signal() => result.context("waiting for shutdown signal")?,
            }
            Ok(())
        }
        Commands::Voices { command } => handle_voices(command),
        Commands::Speak {
            text,
            stdin,
            model,
            voice,
            speed,
            socket,
            no_autostart,
        } => {
            let text = if stdin { read_stdin()? } else { text.join(" ") };
            if text.trim().is_empty() {
                bail!("provide text as arguments or use --stdin");
            }
            let socket = socket.unwrap_or_else(PexConfig::socket_path);
            ensure_daemon(&socket, !no_autostart).await?;
            print_response(
                send_request(
                    &socket,
                    DaemonRequest::Speak {
                        text,
                        model_id: model,
                        voice,
                        speed,
                        app_id: None,
                        coalesce: false,
                        start_chunk: None,
                    },
                )
                .await?,
            )
        }
        Commands::Synth {
            text,
            input,
            chapter,
            output,
            model,
            voice,
            speed,
            test_synth,
        } => {
            let (title, chapters) = load_synth_chapters(text, input, chapter).await?;
            let config = PexConfig::load_or_default().context("loading Pex configuration")?;
            let daemon = PexDaemon::new(config, HardwareProfile::detect(), true, test_synth);
            let result = daemon
                .synthesize_chapters(&chapters, title.as_deref(), model, voice, speed, &output)
                .await;
            let unload = daemon.handle_request(DaemonRequest::UnloadModel).await;
            let unload_error = match unload {
                DaemonResponse::Error { message } => Some(message),
                _ => None,
            };
            // The output file is already complete when unload runs, so an
            // unload failure is a warning, never a failed command; a synth
            // failure still dominates the exit status.
            result.context("synthesizing audio")?;
            if let Some(message) = unload_error {
                eprintln!("warning: model unload after synth failed: {message}");
            }
            println!("Wrote {} ({} chapters)", output.display(), chapters.len());
            Ok(())
        }
        Commands::Read {
            target,
            chapter,
            resume,
            model,
            voice,
            speed,
            socket,
            no_autostart,
        } => {
            let doc = ingest_target(&target).await.context("ingesting document")?;
            if doc.chapters.is_empty() {
                bail!("document '{target}' produced no readable chapters");
            }
            // A corrupt bookmarks file must never be clobbered with a fresh
            // one-entry store: warn, keep playing, and skip saving.
            let (mut bookmarks, bookmarks_saveable) = match BookmarkStore::load_or_default() {
                Ok(store) => (store, true),
                Err(error) => {
                    eprintln!(
                        "warning: bookmarks unavailable ({error}); playback position will not be saved"
                    );
                    (BookmarkStore::default(), false)
                }
            };
            let saved = if resume && chapter.is_none() {
                bookmarks
                    .get(&doc.source)
                    .filter(|b| b.chapter_index < doc.chapters.len())
            } else {
                None
            };
            let chapter_idx = if chapter.is_some() {
                resolve_chapter_index(chapter, doc.chapters.len())?
            } else if let Some(bookmark) = saved {
                bookmark.chapter_index
            } else {
                0
            };
            let resume_sentence = saved.map_or(0, |b| b.sentence_index);
            let start_chunk = (resume_sentence > 0).then_some(resume_sentence + 1);
            let selected = doc
                .chapters
                .get(chapter_idx)
                .expect("chapter index validated above");
            let socket = socket.unwrap_or_else(PexConfig::socket_path);
            ensure_daemon(&socket, !no_autostart).await?;
            println!(
                "Reading '{}' chapter {}/{}: {}",
                doc.title,
                chapter_idx + 1,
                doc.chapters.len(),
                selected.title
            );
            let response = send_request(
                &socket,
                DaemonRequest::Speak {
                    text: selected.text.clone(),
                    model_id: model,
                    voice,
                    speed,
                    app_id: None,
                    coalesce: false,
                    start_chunk,
                },
            )
            .await?;
            // Only record the bookmark once the daemon accepted the speech;
            // print_response bails on a daemon Error, leaving no bookmark.
            print_response(response)?;
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            bookmarks.upsert(Bookmark {
                source: doc.source.clone(),
                chapter_index: chapter_idx,
                sentence_index: resume_sentence,
                updated_unix_secs: now,
            });
            if bookmarks_saveable {
                bookmarks
                    .save_to(&BookmarkStore::path())
                    .context("saving playback bookmark")?;
            }
            Ok(())
        }
        Commands::Rules { command } => handle_rules(command),
        Commands::Status { json, socket } => {
            let response = send_request(
                &socket.unwrap_or_else(PexConfig::socket_path),
                DaemonRequest::Status,
            )
            .await?;
            match response {
                DaemonResponse::Status(status) if json => {
                    println!("{}", serde_json::to_string_pretty(&status)?)
                }
                DaemonResponse::Status(status) => print_status(&status),
                other => print_response(other)?,
            }
            Ok(())
        }
        Commands::Unload { socket } => send_simple(socket, DaemonRequest::UnloadModel).await,
        Commands::Pause { socket } => send_simple(socket, DaemonRequest::Pause).await,
        Commands::Resume { socket } => send_simple(socket, DaemonRequest::Resume).await,
        Commands::Stop { socket } => send_simple(socket, DaemonRequest::Stop).await,
        Commands::Interrupt { socket } => send_simple(socket, DaemonRequest::Interrupt).await,
        Commands::Unduck { socket } => send_simple(socket, DaemonRequest::Unduck).await,
        Commands::Speed { speed, socket } => {
            send_simple(socket, DaemonRequest::SetSpeed { speed }).await
        }
        Commands::Shutdown { socket } => send_simple(socket, DaemonRequest::ShutdownDaemon).await,
        Commands::Listen {
            socket,
            test_synth,
            no_autostart,
        } => run_listen(socket, test_synth, !no_autostart).await,
        Commands::Transcribe {
            path,
            http,
            test_synth,
        } => {
            if let Some(addr) = http {
                let bytes = read_bounded_file(&path, MAX_TRANSCRIBE_WAV_BYTES)?;
                let text = transcribe_via_http(&addr.to_string(), "audio/wav", &bytes).await?;
                println!("{text}");
                Ok(())
            } else {
                run_transcribe(&path, test_synth).await
            }
        }
        Commands::Voice {
            socket,
            test_synth,
            no_autostart,
        } => run_voice_loop(socket, test_synth, !no_autostart).await,
        Commands::Next { socket } => send_simple(socket, DaemonRequest::NextSentence).await,
        Commands::Prev { socket } => send_simple(socket, DaemonRequest::PrevSentence).await,
        Commands::Trigger {
            action,
            socket,
            no_ui,
            submit,
            mode,
            no_trailing_space,
            stdout,
        } => {
            let inject_mode = match mode.as_deref() {
                None => None,
                Some(raw) => Some(DictationInjectMode::from_str(raw).map_err(|_| {
                    anyhow!("invalid --mode '{raw}' (expected auto, wtype, clipboard, ydotool, xdotool, clipboard_only)")
                })?),
            };
            let opts = TriggerOptions {
                submit,
                inject_mode,
                trailing_space: no_trailing_space.then_some(false),
                stdout,
            };
            trigger(
                action,
                socket.unwrap_or_else(PexConfig::socket_path),
                !no_ui,
                opts,
            )
            .await
        }
        Commands::Hook { command } => handle_hook(command).await,
        Commands::Integrations { command } => handle_integrations(command),
        Commands::Dict { command } => handle_dict(command),
        Commands::Ui {
            studio,
            socket,
            loading,
        } => {
            let socket = socket.unwrap_or_else(PexConfig::socket_path);
            ensure_daemon(&socket, true).await?;
            spawn_ui(&socket, loading.as_deref(), studio)
        }
        Commands::Models {
            command: ModelsCommand::List,
        } => {
            print_models();
            Ok(())
        }
        Commands::Models {
            command: ModelsCommand::Pull { id },
        } => {
            let model = find_model(&id).ok_or_else(|| anyhow!("unknown model id: {id}"))?;
            install_model(&model, &PexConfig::models_dir())
                .await
                .context("installing model")?;
            println!("Installed {} ({})", model.display_name, model.id);
            Ok(())
        }
        Commands::Models {
            command: ModelsCommand::Remove { id },
        } => {
            let model = find_model(&id).ok_or_else(|| anyhow!("unknown model id: {id}"))?;
            if !model.is_installed(&PexConfig::models_dir()) {
                bail!("model '{id}' is not installed");
            }
            uninstall_model(&model, &PexConfig::models_dir()).context("removing model")?;
            println!("Removed {} ({})", model.display_name, model.id);
            // Propagate config load errors: falling back to defaults here could
            // clobber a corrupt-but-recoverable config when fixing the default.
            let mut config = PexConfig::load_or_default()
                .context("loading Pex configuration to update the default model")?;
            let mut config_changed = false;
            if config.default_model == model.id {
                match pex_core::catalog::installed_models_of_kind(
                    &PexConfig::models_dir(),
                    pex_core::catalog::ModelKind::Tts,
                )
                .first()
                {
                    Some(next) => {
                        config.default_model = next.id.clone();
                        config_changed = true;
                        println!(
                            "Default model was {}, now defaulting to {}",
                            model.id, next.id
                        );
                    }
                    None => println!(
                        "Warning: {} was the default TTS model and nothing else is installed; run `pex setup`",
                        model.id
                    ),
                }
            }
            if config.default_stt_model.as_deref() == Some(model.id.as_str()) {
                let next_stt = pex_core::catalog::installed_models_of_kind(
                    &PexConfig::models_dir(),
                    pex_core::catalog::ModelKind::Stt,
                )
                .first()
                .map(|m| m.id.clone());
                config.default_stt_model = next_stt.clone();
                config_changed = true;
                match next_stt {
                    Some(id) => {
                        println!("Default STT model was {}, now defaulting to {id}", model.id)
                    }
                    None => println!("Cleared default STT model ({} was removed)", model.id),
                }
            }
            if config_changed {
                config.save_to(&PexConfig::config_path())?;
            }
            Ok(())
        }
        Commands::Models {
            command: ModelsCommand::SetupWorker { engine },
        } => setup_python_worker(&engine),
        Commands::Config { command } => handle_config(command),
        Commands::Doctor { json, bench } => doctor(json, bench).await,
    }
}

async fn run_listen(
    socket: Option<PathBuf>,
    test_synth: bool,
    allow_autostart: bool,
) -> anyhow::Result<()> {
    let socket = socket.unwrap_or_else(PexConfig::socket_path);
    ensure_daemon(&socket, allow_autostart).await?;
    let _ = send_request(
        &socket,
        DaemonRequest::SetVoiceState {
            state: pex_core::ipc::VoiceSessionState::Listening,
            mic_rms: None,
        },
    )
    .await;
    if test_synth {
        let _ = send_request(
            &socket,
            DaemonRequest::SetVoiceState {
                state: pex_core::ipc::VoiceSessionState::Idle,
                mic_rms: Some(0.0),
            },
        )
        .await;
        println!("test voice turn transcript");
        return Ok(());
    }
    let stt = pex_core::catalog::installed_models_of_kind(
        &PexConfig::models_dir(),
        pex_core::catalog::ModelKind::Stt,
    );
    let _ = send_request(
        &socket,
        DaemonRequest::SetVoiceState {
            state: pex_core::ipc::VoiceSessionState::Idle,
            mic_rms: Some(0.0),
        },
    )
    .await;
    if stt.is_empty() {
        bail!(
            "no local STT model installed. Pick one:\n  pex models pull moonshine-tiny-onnx       # fastest EN (~32 MB, MIT)\n  pex models pull moonshine-base-onnx       # balanced EN (~251 MB, MIT)\n  pex models pull parakeet-tdt-0.6b-v3-int8 # best EN/EU + punctuation\n  pex models pull cohere-transcribe-q4f16   # 14 langs, #1 ASR (Apache-2.0)\n  pex models pull dolphin-base              # 40+ langs incl. hi/ar (Wave 1C)\n  pex models pull sensevoice-small          # zh/en/ja/ko/yue + ITN (Wave 1C)"
        );
    }
    match send_request_with_timeout(
        &socket,
        DaemonRequest::Listen {
            timeout_ms: Some(20_000),
            language: None,
        },
        Duration::from_secs(60),
    )
    .await?
    {
        DaemonResponse::Transcript { text, .. } => {
            println!("{text}");
            Ok(())
        }
        DaemonResponse::Error { message } => bail!("{message}"),
        other => bail!("unexpected daemon response: {other:?}"),
    }
}

const MAX_TRANSCRIBE_WAV_BYTES: u64 = 64 * 1024 * 1024;

fn read_bounded_file(path: &Path, max_bytes: u64) -> anyhow::Result<Vec<u8>> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening audio file {}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(max_bytes + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("reading audio file {}", path.display()))?;
    if bytes.len() as u64 > max_bytes {
        bail!(
            "audio file {} exceeds the {} MiB limit",
            path.display(),
            max_bytes / (1024 * 1024)
        );
    }
    Ok(bytes)
}

async fn run_transcribe(path: &Path, test_synth: bool) -> anyhow::Result<()> {
    let bytes = read_bounded_file(path, MAX_TRANSCRIBE_WAV_BYTES)?;
    let mut reader = hound::WavReader::new(std::io::Cursor::new(&bytes))
        .with_context(|| format!("decoding WAV file {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.map(|v| if v.is_finite() { v } else { 0.0 }))
            .collect::<Result<Vec<_>, _>>()
            .context("reading float WAV samples")?,
        hound::SampleFormat::Int => {
            let max_val = match spec.bits_per_sample {
                8 => i8::MAX as f32,
                16 => i16::MAX as f32,
                24 => 8_388_607.0f32,
                _ => i32::MAX as f32,
            };
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| (v as f32 / max_val).clamp(-1.0, 1.0)))
                .collect::<Result<Vec<_>, _>>()
                .context("reading integer WAV samples")?
        }
    };
    let mono: Vec<f32> = if channels == 1 {
        raw
    } else {
        raw.chunks(channels)
            .map(|frame| frame.iter().copied().sum::<f32>() / frame.len().max(1) as f32)
            .collect()
    };
    let config = PexConfig::load_or_default().context("loading Pex configuration")?;
    let daemon = PexDaemon::new(config, HardwareProfile::detect(), true, test_synth);
    let result = daemon
        .transcribe_pcm(spec.sample_rate.max(1), &mono, None)
        .await;
    let _ = daemon.handle_request(DaemonRequest::ShutdownDaemon).await;
    let (text, _lang, _ms) = result.context("transcribing audio")?;
    println!("{text}");
    Ok(())
}

async fn run_voice_loop(
    socket: Option<PathBuf>,
    test_synth: bool,
    allow_autostart: bool,
) -> anyhow::Result<()> {
    let socket = socket.unwrap_or_else(PexConfig::socket_path);
    ensure_daemon(&socket, allow_autostart).await?;
    eprintln!(
        "pex voice loop ready (type text to speak, '/listen', '/interrupt', '/mute', '/unmute', '/speed <n>', '/retry', '/quit')"
    );
    let _ = send_request(
        &socket,
        DaemonRequest::SetVoiceState {
            state: pex_core::ipc::VoiceSessionState::Listening,
            mic_rms: None,
        },
    )
    .await;
    use tokio::io::{AsyncBufReadExt, BufReader};
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    while let Some(line) = lines.next_line().await.context("reading stdin")? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/quit" | "/exit") {
            break;
        }
        if trimmed == "/interrupt" {
            if let Err(err) = send_simple(Some(socket.clone()), DaemonRequest::Interrupt).await {
                eprintln!("interrupt error: {err}");
            }
            continue;
        }
        if trimmed == "/mute" {
            if let Err(err) = send_simple(
                Some(socket.clone()),
                DaemonRequest::SetMicMuted { muted: true },
            )
            .await
            {
                eprintln!("mute error: {err}");
            }
            continue;
        }
        if trimmed == "/unmute" {
            if let Err(err) = send_simple(
                Some(socket.clone()),
                DaemonRequest::SetMicMuted { muted: false },
            )
            .await
            {
                eprintln!("unmute error: {err}");
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("/speed ") {
            match parse_speed(rest.trim()) {
                Ok(speed) => {
                    if let Err(err) =
                        send_simple(Some(socket.clone()), DaemonRequest::SetSpeed { speed }).await
                    {
                        eprintln!("speed error: {err}");
                    }
                }
                Err(msg) => eprintln!("{msg}"),
            }
            continue;
        }
        if trimmed == "/retry" {
            match pex_daemon::latest_failed_recording() {
                Some(path) => {
                    eprintln!("retrying {}", path.display());
                    if let Err(err) = run_transcribe(&path, test_synth).await {
                        eprintln!("retry error: {err}");
                    }
                }
                None => eprintln!("no failed recordings saved"),
            }
            continue;
        }
        if trimmed == "/listen" {
            if let Err(err) = run_listen(Some(socket.clone()), test_synth, false).await {
                eprintln!("listen error: {err}");
            }
            continue;
        }
        let _ = send_request(
            &socket,
            DaemonRequest::SetVoiceState {
                state: pex_core::ipc::VoiceSessionState::Speaking,
                mic_rms: None,
            },
        )
        .await;
        if let Err(err) = send_request(
            &socket,
            DaemonRequest::Speak {
                text: trimmed.to_owned(),
                model_id: None,
                voice: None,
                speed: None,
                app_id: Some("pex-voice".into()),
                coalesce: false,
                start_chunk: None,
            },
        )
        .await
        {
            eprintln!("speak error: {err}");
        }
    }
    let _ = send_request(
        &socket,
        DaemonRequest::SetVoiceState {
            state: pex_core::ipc::VoiceSessionState::Idle,
            mic_rms: Some(0.0),
        },
    )
    .await;
    Ok(())
}

async fn send_simple(socket: Option<PathBuf>, request: DaemonRequest) -> anyhow::Result<()> {
    print_response(send_request(&socket.unwrap_or_else(PexConfig::socket_path), request).await?)
}

async fn send_request(socket: &Path, request: DaemonRequest) -> anyhow::Result<DaemonResponse> {
    send_request_with_timeout(socket, request, Duration::from_secs(10)).await
}

async fn send_request_with_timeout(
    socket: &Path,
    request: DaemonRequest,
    timeout: Duration,
) -> anyhow::Result<DaemonResponse> {
    let mut stream = match UnixStream::connect(socket).await {
        Ok(stream) => stream,
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::ConnectionRefused
            ) =>
        {
            bail!(
                "Pex daemon is not running (socket {} is unavailable); run `pex daemon` in the background, or `pex speak` / `pex ui` starts it automatically",
                socket.display()
            );
        }
        Err(error) => {
            return Err(error)
                .with_context(|| format!("connecting to daemon socket {}", socket.display()));
        }
    };
    tokio::time::timeout(timeout, write_json_frame(&mut stream, &request))
        .await
        .context("timed out sending daemon request")?
        .context("sending daemon request")?;
    tokio::time::timeout(timeout, read_json_frame(&mut stream))
        .await
        .context("timed out reading daemon response")?
        .context("reading daemon response")?
        .ok_or_else(|| anyhow!("daemon closed the connection without responding"))
}

fn print_response(response: DaemonResponse) -> anyhow::Result<()> {
    match response {
        DaemonResponse::Ok { message } => {
            println!("{message}");
            Ok(())
        }
        DaemonResponse::Transcript { text, .. } => {
            println!("{text}");
            Ok(())
        }
        DaemonResponse::DictationResult {
            text,
            target_app,
            method,
            fallback_clipboard_only,
            ..
        } => {
            if text.is_empty() {
                println!("(no speech captured)");
            } else if fallback_clipboard_only {
                println!("Copied to clipboard ({method}): {text}");
            } else if let Some(app) = target_app {
                println!("Inserted into {app} ({method}): {text}");
            } else {
                println!("Inserted ({method}): {text}");
            }
            Ok(())
        }
        DaemonResponse::Error { message } => bail!("{message}"),
        DaemonResponse::Status(status) => {
            print_status(&status);
            Ok(())
        }
    }
}

fn print_status(status: &DaemonStatus) {
    println!("Daemon:       running (pid {})", status.pid);
    println!("Phase:        {}", status.phase);
    println!("Voice state:  {}", status.voice_state);
    if status.mic_rms > 0.0 {
        println!("Mic RMS:      {:.4}", status.mic_rms);
    }
    println!(
        "Model:        {}",
        status.loaded_model.as_deref().unwrap_or("none")
    );
    println!("Model state:  {}", status.model_state);
    if let Some(preview) = status.preview_text.as_deref() {
        println!("Preview:      {preview}");
    }
    println!(
        "Worker PID:   {}",
        status
            .worker_pid
            .map(|pid| pid.to_string())
            .unwrap_or_else(|| "none".into())
    );
    println!(
        "Chunk:        {}/{}",
        status.current_chunk, status.total_chunks
    );
    println!("Playback:     {}", status.playback_state);
    println!(
        "Paragraph:    {}/{}",
        if status.total_sentences == 0 {
            0
        } else {
            (status.current_sentence.saturating_add(1)).min(status.total_sentences)
        },
        status.total_sentences
    );
    println!(
        "Audio stream: {}",
        if status.audio_stream_active {
            "active"
        } else {
            "inactive"
        }
    );
    if let Some(seconds) = status.unload_in_secs.or(status.idle_remaining_secs) {
        println!("Unload in:    {seconds}s");
    }
    println!("Speed:        {}x", status.speed);
    println!("Memory:       {} MB RSS", status.rss_mb);
    if let Some(mb) = status.worker_rss_mb {
        println!("Worker:       {mb} MB RSS");
    }
}

#[derive(Debug, Default, Clone)]
struct TriggerOptions {
    submit: bool,
    inject_mode: Option<DictationInjectMode>,
    trailing_space: Option<bool>,
    stdout: bool,
}

async fn run_dictate(socket: &Path, opts: &TriggerOptions) -> anyhow::Result<()> {
    let request = DaemonRequest::Dictate {
        timeout_ms: Some(20_000),
        language: None,
        submit: opts.submit.then_some(true),
        inject_mode: opts.inject_mode,
        trailing_space: opts.trailing_space,
        app_id: None,
    };
    let response = send_request_with_timeout(socket, request, Duration::from_secs(130)).await?;
    print_response(response)
}

async fn trigger(
    action: TriggerAction,
    socket: PathBuf,
    show_ui: bool,
    opts: TriggerOptions,
) -> anyhow::Result<()> {
    if matches!(action, TriggerAction::ReadSelection) {
        let captured = pex_platform::capture_selected_text()
            .await
            .context("capturing selected text")?
            .ok_or_else(|| {
                anyhow!("no selected text found via AT-SPI2, primary selection, or clipboard")
            })?;
        let config = PexConfig::load_or_default().context("loading Pex configuration")?;
        let chosen_model = config.default_model.clone();
        // Start/verify daemon BEFORE launching UI so the overlay connects cleanly.
        ensure_daemon(&socket, true).await?;
        if show_ui && let Err(err) = spawn_ui(&socket, Some(&chosen_model), false) {
            eprintln!("warning: could not open Pex overlay: {err}");
        }
        return print_response(
            send_request(
                &socket,
                DaemonRequest::Speak {
                    text: captured.text,
                    model_id: None,
                    voice: None,
                    speed: None,
                    app_id: captured.app.map(|a| a.app_id),
                    coalesce: false,
                    start_chunk: None,
                },
            )
            .await?,
        );
    }

    if matches!(action, TriggerAction::VoiceToggle) {
        ensure_daemon(&socket, true).await?;
        let status = match send_request(&socket, DaemonRequest::Status).await? {
            DaemonResponse::Status(s) => s,
            other => return print_response(other),
        };
        if matches!(
            status.voice_state,
            pex_core::ipc::VoiceSessionState::Listening
                | pex_core::ipc::VoiceSessionState::Speaking
                | pex_core::ipc::VoiceSessionState::Injecting
        ) {
            return print_response(send_request(&socket, DaemonRequest::Interrupt).await?);
        }
        return if opts.stdout {
            run_listen(Some(socket), false, false).await
        } else {
            run_dictate(&socket, &opts).await
        };
    }
    if matches!(action, TriggerAction::Dictate | TriggerAction::PushToTalk) {
        ensure_daemon(&socket, true).await?;
        return if opts.stdout {
            run_listen(Some(socket), false, false).await
        } else {
            run_dictate(&socket, &opts).await
        };
    }
    if matches!(action, TriggerAction::PttStart) {
        ensure_daemon(&socket, true).await?;
        return print_response(
            send_request(
                &socket,
                DaemonRequest::StartPtt {
                    language: None,
                    submit: opts.submit.then_some(true),
                    inject_mode: opts.inject_mode,
                    trailing_space: opts.trailing_space,
                    app_id: None,
                },
            )
            .await?,
        );
    }
    if matches!(action, TriggerAction::PttStop) {
        return print_response(
            send_request_with_timeout(&socket, DaemonRequest::StopPtt, Duration::from_secs(90))
                .await?,
        );
    }

    let request = match action {
        TriggerAction::Toggle => match send_request(&socket, DaemonRequest::Status).await? {
            DaemonResponse::Status(status) => match pex_core::ipc::transport_action(&status) {
                pex_core::ipc::TransportAction::Pause => DaemonRequest::Pause,
                pex_core::ipc::TransportAction::Resume => DaemonRequest::Resume,
                pex_core::ipc::TransportAction::Idle => {
                    bail!(
                        "cannot toggle playback while it is {}",
                        status.playback_state
                    )
                }
            },
            other => return print_response(other),
        },
        TriggerAction::Duck => DaemonRequest::Duck,
        TriggerAction::Unduck => DaemonRequest::Unduck,
        TriggerAction::Interrupt => DaemonRequest::Interrupt,
        TriggerAction::Stop => DaemonRequest::Stop,
        TriggerAction::Next => DaemonRequest::NextSentence,
        TriggerAction::Prev => DaemonRequest::PrevSentence,
        TriggerAction::Unload => DaemonRequest::UnloadModel,
        // Handled by early returns above; bail instead of unreachable!
        // so a future refactor cannot turn this into a panic.
        TriggerAction::ReadSelection
        | TriggerAction::VoiceToggle
        | TriggerAction::PushToTalk
        | TriggerAction::Dictate
        | TriggerAction::PttStart
        | TriggerAction::PttStop => {
            bail!("action is handled before transport actions")
        }
    };
    print_response(send_request(&socket, request).await?)
}

fn cmdline_is_mini_player(args: &[&str], socket: &Path) -> bool {
    let Some(bin) = args.first() else {
        return false;
    };
    let is_ui = Path::new(bin).file_name().and_then(|n| n.to_str()) == Some("pex-ui");
    if !is_ui
        || args
            .iter()
            .any(|a| matches!(*a, "--studio" | "--headless" | "--snapshot"))
    {
        return false;
    }
    let target = socket.to_string_lossy();
    // pex-ui's parser applies every --socket occurrence (last wins), so
    // mirror that here instead of returning on the first one.
    let mut chosen: Option<&str> = None;
    let mut iter = args.iter().skip(1);
    while let Some(arg) = iter.next() {
        if *arg == "--socket" {
            chosen = iter.next().copied();
        } else if let Some(rest) = arg.strip_prefix("--socket=") {
            chosen = Some(rest);
        }
    }
    match chosen {
        Some(value) => value == target,
        None => socket == PexConfig::socket_path(),
    }
}

fn is_mini_player_running(socket: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return false;
    };
    for entry in entries.flatten() {
        if !entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.bytes().all(|b| b.is_ascii_digit()))
        {
            continue;
        }
        let Ok(raw) = std::fs::read(entry.path().join("cmdline")) else {
            continue;
        };
        let parts: Vec<String> = raw
            .split(|b| *b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect();
        let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
        if cmdline_is_mini_player(&refs, socket) {
            return true;
        }
    }
    false
}

fn spawn_ui(socket: &Path, loading: Option<&str>, studio: bool) -> anyhow::Result<()> {
    if !studio && is_mini_player_running(socket) {
        return Ok(());
    }
    let ui_bin = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|p| p.join("pex-ui")))
        .filter(|p| is_executable_file(p))
        .or_else(|| find_in_path("pex-ui"))
        .ok_or_else(|| anyhow!("pex-ui binary not found beside pex or on PATH"))?;
    let mut cmd = ProcessCommand::new(ui_bin);
    cmd.arg("--socket").arg(socket).stdin(Stdio::null());
    match open_log_file(&PexConfig::data_dir().join("logs/pex-ui.log")) {
        Some(log) => {
            let _ = log.try_clone().map(|err| cmd.stderr(err));
            cmd.stdout(log);
        }
        None => {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }
    if studio {
        cmd.arg("--studio");
    }
    if let Some(model) = loading {
        cmd.arg("--loading").arg(model);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.spawn().context("launching pex-ui")?;
    Ok(())
}

fn handle_voices(command: VoicesCommand) -> anyhow::Result<()> {
    let path = VoiceStore::path();
    let mut store = VoiceStore::load_or_default().context("loading voices.json")?;
    match command {
        VoicesCommand::List => {
            println!("Built-in voices:");
            for model in curated_catalog() {
                println!("  {}: {}", model.id, model.voices.join(", "));
            }
            println!("Cloned voices ({}):", store.voices.len());
            for v in &store.voices {
                println!(
                    "  {} ({}) -> {}",
                    v.name,
                    v.engine,
                    v.reference_audio.display()
                );
            }
            Ok(())
        }
        VoicesCommand::Add {
            name,
            reference_audio,
            transcript,
            engine,
        } => {
            let engine_kind = match engine.to_ascii_lowercase().as_str() {
                "f5-tts" | "f5" => EngineKind::F5Tts,
                "chatterbox" => EngineKind::Chatterbox,
                "qwen3" | "qwen3-tts" => EngineKind::Qwen3Tts,
                other => bail!(
                    "unsupported cloning engine '{other}' (expected f5-tts, chatterbox, qwen3-tts)"
                ),
            };
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let profile = pex_core::voices::build_cloned_profile(
                &store,
                &name,
                &reference_audio,
                transcript,
                engine_kind,
                now,
            )?;
            if let Some(slug) = engine_kind.worker_slug()
                && !PexConfig::venvs_dir().join(slug).exists()
            {
                eprintln!(
                    "note: the {engine_kind} worker is not provisioned yet; run `pex models setup-worker {slug}` before speaking with this voice"
                );
            }
            store.upsert(profile);
            store.save_to(&path).context("saving voices.json")?;
            println!("Saved voice '{}' to {}", name, path.display());
            Ok(())
        }
        VoicesCommand::Remove { name } => {
            if store.remove(&name) {
                store.save_to(&path).context("saving voices.json")?;
                println!("Removed voice '{name}'");
                Ok(())
            } else {
                bail!("voice '{name}' not found");
            }
        }
    }
}

struct PythonWorkerSpec {
    /// Directory name under `PexConfig::venvs_dir()`.
    venv_name: String,
    packages: Vec<&'static str>,
    /// Catalog model id whose directory must exist for `is_installed` to pass.
    model_id: Option<&'static str>,
}

fn python_worker_spec(engine: &str) -> anyhow::Result<PythonWorkerSpec> {
    Ok(match engine.to_ascii_lowercase().as_str() {
        "f5-tts" | "f5" => PythonWorkerSpec {
            venv_name: "f5-tts".into(),
            // Version ranges mirror workers/pex-py-worker/pyproject.toml,
            // which documents the earliest releases exposing the APIs
            // worker.py uses; keep the two in sync.
            packages: vec!["f5-tts>=1.1.0,<2.0.0", "soundfile>=0.12,<1.0.0"],
            model_id: Some("f5-tts-fp16"),
        },
        "chatterbox" => PythonWorkerSpec {
            venv_name: "chatterbox".into(),
            packages: vec!["chatterbox-tts>=0.1.5,<0.2.0", "soundfile>=0.12,<1.0.0"],
            model_id: Some("chatterbox-turbo"),
        },
        "qwen3" | "qwen3-tts" => PythonWorkerSpec {
            venv_name: "qwen3".into(),
            packages: vec!["qwen-tts>=0.1.0,<0.2.0", "soundfile>=0.12,<1.0.0"],
            model_id: Some("qwen3-tts-0.6b"),
        },
        "g2p" => PythonWorkerSpec {
            venv_name: "g2p-venv".into(),
            packages: vec!["misaki", "espeakng-loader", "phonemizer"],
            model_id: None,
        },
        other => {
            bail!("unsupported worker engine '{other}' (expected f5-tts, chatterbox, qwen3, g2p)")
        }
    })
}

fn setup_python_worker(engine: &str) -> anyhow::Result<()> {
    let spec = python_worker_spec(engine)?;
    let venv_dir = PexConfig::venvs_dir().join(&spec.venv_name);
    std::fs::create_dir_all(PexConfig::venvs_dir())?;
    let status = ProcessCommand::new("uv")
        .arg("venv")
        .arg(&venv_dir)
        .status()
        .context("running `uv venv` (ensure `uv` is installed)")?;
    if !status.success() {
        bail!("uv venv exited with {status}");
    }
    let python = venv_dir.join("bin").join("python");
    let pip_status = ProcessCommand::new("uv")
        .args(["pip", "install", "--python"])
        .arg(&python)
        .args(&spec.packages)
        .status()
        .context("installing Python sidecar dependencies via uv")?;
    if !pip_status.success() {
        bail!("uv pip install exited with {pip_status}");
    }
    // Python-worker models have no downloadable artifacts (`is_installed`
    // checks only that the model directory exists), so create it now that
    // the worker is provisioned.
    if let Some(model_id) = spec.model_id {
        let model_dir = PexConfig::models_dir().join(model_id);
        std::fs::create_dir_all(&model_dir)
            .with_context(|| format!("creating model directory {}", model_dir.display()))?;
    }
    println!(
        "Provisioned {} worker at {}",
        spec.venv_name,
        venv_dir.display()
    );
    Ok(())
}

async fn print_quickstart() -> anyhow::Result<()> {
    let hardware = HardwareProfile::detect();
    let config = PexConfig::load_or_default().unwrap_or_else(|error| {
        eprintln!("warning: could not load config ({error}); showing built-in defaults");
        PexConfig::default()
    });
    let installed: Vec<_> = curated_catalog()
        .into_iter()
        .filter(|m| m.is_installed(&PexConfig::models_dir()))
        .collect();
    let daemon_running = UnixStream::connect(&PexConfig::socket_path()).await.is_ok();

    println!("Pex — Local Text-to-Speech");
    println!(
        "  Hardware: {} ({} MB RAM available)",
        hardware.tier, hardware.available_ram_mb
    );
    if installed.is_empty() {
        println!("  Models:   none installed yet -> run `pex setup`");
    } else {
        let names: Vec<_> = installed.iter().map(|m| m.id.as_str()).collect();
        println!(
            "  Models:   {} (default: {})",
            names.join(", "),
            config.default_model
        );
    }
    println!(
        "  Daemon:   {}",
        if daemon_running {
            "running"
        } else {
            "stopped (auto-starts on speak/ui)"
        }
    );
    println!();
    println!("Quick Start:");
    println!("  pex setup                   Download default voice model & desktop launcher");
    println!("  pex ui --studio             Open Pex Studio (Reader, Voices, Models, Rules)");
    println!("  pex ui                      Open floating mini-player overlay");
    println!("  pex speak \"Hello world\"     Speak text immediately");
    println!("  pex trigger read-selection  Read highlighted text from any window");
    println!("  pex read book.epub          Read EPUB, PDF, Markdown, or web URL aloud");
    println!("  pex --help                  Show all commands");
    Ok(())
}

fn pick_stt_for_lang(lang: Option<&str>, hardware: &HardwareProfile) -> &'static str {
    match lang.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("eu" | "european" | "de" | "fr" | "es" | "it" | "pt" | "pl" | "nl") => {
            "parakeet-tdt-0.6b-v3-int8"
        }
        Some("cjk" | "zh" | "ja" | "ko" | "yue") => "sensevoice-small",
        Some("multi" | "hi" | "ar" | "th" | "vi") => "dolphin-base",
        Some("max" | "cohere") => "cohere-transcribe-q4f16",
        Some("en-accurate" | "parakeet") => "parakeet-tdt-0.6b-v2-int8",
        Some("en-base" | "base") => "moonshine-base-onnx",
        Some("en") | None => {
            if hardware.available_ram_mb >= 4096 && hardware.tier >= HardwareTier::Tier1EntryGpu {
                "moonshine-base-onnx"
            } else {
                "moonshine-tiny-onnx"
            }
        }
        Some(_) => "moonshine-tiny-onnx",
    }
}

fn prompt_voice_lang() -> Option<String> {
    use std::io::{IsTerminal as _, Write as _};
    if !std::io::stdin().is_terminal() {
        return Some("en".into());
    }
    println!("Select primary voice language:");
    println!("  [1] English (fastest CPU, ~32 MB)   -> moonshine-tiny-onnx (MIT)");
    println!("  [2] English/EU + punctuation        -> parakeet-tdt-0.6b-v3-int8 (~660 MB)");
    println!("  [3] Max accuracy (14 langs, 1.5 GB) -> cohere-transcribe-q4f16 (Apache-2.0)");
    println!("  [4] CJK + English (Wave 1C)         -> sensevoice-small (~239 MB)");
    println!("  [5] Hindi/Arabic/40+ (Wave 1C)      -> dolphin-base (~104 MB)");
    print!("Choice [1]: ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line).is_err() {
        return Some("en".into());
    }
    Some(
        match line.trim() {
            "2" => "eu",
            "3" => "max",
            "4" => "cjk",
            "5" => "multi",
            _ => "en",
        }
        .into(),
    )
}

async fn run_setup(
    requested_model: Option<String>,
    voice: bool,
    requested_stt: Option<String>,
    lang: Option<String>,
    yes: bool,
    install_launcher: bool,
) -> anyhow::Result<()> {
    let hardware = HardwareProfile::detect();
    let tts_id = requested_model.unwrap_or_else(|| match hardware.tier {
        HardwareTier::Tier0Cpu => "kokoro-82m-int8".to_string(),
        _ => "kokoro-82m-fp16".to_string(),
    });
    let tts_spec = find_model(&tts_id).ok_or_else(|| anyhow!("unknown model id: {tts_id}"))?;
    if tts_spec.kind != pex_core::catalog::ModelKind::Tts {
        bail!("model '{tts_id}' is not a TTS model (see `pex models list`)");
    }
    println!(
        "Detected hardware: {} ({} cores, {} MB free RAM, GPU: {})",
        hardware.tier, hardware.cpu_cores, hardware.available_ram_mb, hardware.gpu_backend
    );

    if tts_spec.is_installed(&PexConfig::models_dir()) {
        println!("TTS model '{}' is already installed.", tts_spec.id);
    } else {
        println!(
            "Downloading TTS: {} (~{} MB RAM at runtime)...",
            tts_spec.display_name, tts_spec.estimated_ram_mb
        );
        install_model(&tts_spec, &PexConfig::models_dir())
            .await
            .context("downloading TTS model")?;
        println!("Installed {}.", tts_spec.id);
    }

    let mut chosen_stt: Option<String> = None;
    if voice {
        let stt_id = match requested_stt {
            Some(id) => id,
            None => {
                let picked_lang = if let Some(l) = lang {
                    Some(l)
                } else if yes {
                    Some("en".into())
                } else {
                    prompt_voice_lang()
                };
                pick_stt_for_lang(picked_lang.as_deref(), &hardware).to_string()
            }
        };
        let stt_spec = find_model(&stt_id).ok_or_else(|| anyhow!("unknown STT model: {stt_id}"))?;
        if stt_spec.kind != pex_core::catalog::ModelKind::Stt {
            bail!("model '{stt_id}' is not an STT model (see `pex models list`)");
        }
        if stt_spec.amd_cpu_only
            && hardware
                .gpu_backend
                .to_string()
                .to_lowercase()
                .contains("amd")
        {
            println!(
                "Note: '{}' runs on CPU on AMD MIGraphX GPUs for stability.",
                stt_spec.id
            );
        }
        if stt_spec.is_installed(&PexConfig::models_dir()) {
            println!("STT model '{}' is already installed.", stt_spec.id);
        } else {
            println!("Downloading STT: {}...", stt_spec.display_name);
            install_model(&stt_spec, &PexConfig::models_dir())
                .await
                .context("downloading STT model")?;
            println!("Installed {}.", stt_spec.id);
        }
        chosen_stt = Some(stt_spec.id.clone());

        if let Some(vad_spec) = find_model("silero-vad-v5") {
            if vad_spec.is_installed(&PexConfig::models_dir()) {
                println!("VAD model 'silero-vad-v5' is already installed.");
            } else {
                println!("Downloading VAD: {}...", vad_spec.display_name);
                install_model(&vad_spec, &PexConfig::models_dir())
                    .await
                    .context("downloading Silero VAD model")?;
                println!("Installed silero-vad-v5.");
            }
        }
    }

    // Propagate: falling back to defaults here would silently overwrite a
    // corrupt-but-recoverable config.toml with factory settings.
    let mut config = PexConfig::load_or_default()
        .context("loading existing config (fix or remove it; refusing to overwrite it)")?;
    config.default_model = tts_spec.id.clone();
    if let Some(first_voice) = tts_spec.voices.first() {
        config.default_voice = first_voice.clone();
    }
    if let Some(stt_id) = chosen_stt {
        config.default_stt_model = Some(stt_id);
    }
    let config_path = PexConfig::config_path();
    config.save_to(&config_path).context("saving config.toml")?;
    println!("Saved config: {}", config_path.display());

    let rules_path = RulesConfig::path();
    if !rules_path.exists() {
        RulesConfig::default_examples()
            .save_to(&rules_path)
            .context("saving rules.toml")?;
        println!("Saved rules:  {}", rules_path.display());
    }

    if install_launcher {
        install_desktop_launcher()?;
    }

    println!();
    println!("Setup complete! Quick cheat sheet:");
    println!("  pex speak \"Hello from Pex!\"     # test speaker output");
    if voice {
        println!("  pex voice                        # start interactive voice loop");
        println!("  pex listen                       # capture & transcribe one turn");
        println!("  pex trigger read-selection       # read highlighted text aloud");
        println!();
        println!("AI agent MCP snippet (~/.config/claude/mcp.json, Cursor, Codex, etc.):");
        println!(r#"  {{ "mcpServers": {{ "pex": {{ "command": "pex", "args": ["mcp"] }} }} }}"#);
    } else {
        println!("  pex setup --voice                # add local STT + Silero VAD");
        println!("  pex ui --studio                  # open Pex Studio");
    }
    println!();
    print_hotkey_snippets();
    Ok(())
}

fn print_hotkey_snippets() {
    let desktop = std::env::var("XDG_CURRENT_DESKTOP")
        .unwrap_or_default()
        .to_ascii_lowercase();
    if omarchy_desktop() {
        println!("Omarchy keybinds (~/.config/hypr/bindings.lua):");
        println!(
            "  o.bind(\"SUPER + ALT + R\", \"Read selection with Pex\", \"pex trigger read-selection\")"
        );
        println!(
            "  o.bind(\"SUPER + ALT + V\", \"Voice toggle with Pex\", \"pex trigger voice-toggle\")"
        );
        println!(
            "  o.bind(\"SUPER + ALT + D\", \"Dictate into focused window\", \"pex trigger dictate\")"
        );
    } else if desktop.contains("hyprland") {
        println!("Hyprland keybinds (~/.config/hypr/hyprland.conf):");
        println!("  bind = SUPER ALT, R, exec, pex trigger read-selection");
        println!("  bind = SUPER ALT, V, exec, pex trigger voice-toggle");
        println!("  bind = SUPER ALT, D, exec, pex trigger dictate");
        println!("  bind = SUPER ALT, P, exec, pex trigger ptt-start");
        println!("  bindr = SUPER ALT, P, exec, pex trigger ptt-stop");
    } else if desktop.contains("sway") {
        println!("Sway keybinds (~/.config/sway/config):");
        println!("  bindsym $mod+Mod1+r exec pex trigger read-selection");
        println!("  bindsym $mod+Mod1+v exec pex trigger voice-toggle");
        println!("  bindsym $mod+Mod1+d exec pex trigger dictate");
        println!("  bindsym $mod+Mod1+p exec pex trigger ptt-start");
        println!("  bindsym --release $mod+Mod1+p exec pex trigger ptt-stop");
    } else if desktop.contains("river") {
        println!("River keybinds (~/.config/river/init):");
        println!("  riverctl map normal Super+Alt R spawn 'pex trigger read-selection'");
        println!("  riverctl map normal Super+Alt V spawn 'pex trigger voice-toggle'");
        println!("  riverctl map normal Super+Alt D spawn 'pex trigger dictate'");
        println!("  riverctl map normal Super+Alt P spawn 'pex trigger ptt-start'");
        println!("  riverctl map -release normal Super+Alt P spawn 'pex trigger ptt-stop'");
    } else {
        println!("Desktop shortcuts (GNOME/KDE Custom Shortcuts):");
        println!("  Read selection: pex trigger read-selection");
        println!("  Voice toggle:   pex trigger voice-toggle");
        println!("  Dictate:        pex trigger dictate");
        println!("  PTT start/stop: pex trigger ptt-start / pex trigger ptt-stop");
    }
}

fn apply_config_key(config: &mut PexConfig, key: &str, value: &str) -> anyhow::Result<()> {
    match key {
        "default_model" => config.default_model = value.to_string(),
        "default_voice" => config.default_voice = value.to_string(),
        "default_speed" => {
            config.default_speed = value
                .parse::<f32>()
                .with_context(|| format!("invalid float for default_speed: {value}"))?;
        }
        "default_stt_model" => {
            config.default_stt_model = if value.eq_ignore_ascii_case("none") || value.is_empty() {
                None
            } else {
                let Some(spec) = find_model(value) else {
                    bail!("unknown STT model id: {value} (see `pex models list`)");
                };
                if spec.kind != pex_core::catalog::ModelKind::Stt {
                    bail!("model '{value}' is not an STT model (see `pex models list`)");
                }
                Some(value.to_string())
            };
        }
        "voice_mode" => {
            config.voice_mode = match value {
                "hands_free" => pex_core::config::VoiceMode::HandsFree,
                "push_to_talk" => pex_core::config::VoiceMode::PushToTalk,
                _ => bail!("voice_mode must be 'hands_free' or 'push_to_talk'"),
            };
        }
        "barge_in_enabled" => {
            config.barge_in_enabled = value
                .parse::<bool>()
                .with_context(|| format!("invalid bool for barge_in_enabled: {value}"))?;
        }
        "barge_in_confirm_ms" => {
            config.barge_in_confirm_ms = value
                .parse::<u32>()
                .with_context(|| format!("invalid integer for barge_in_confirm_ms: {value}"))?;
        }
        "duck_gain" => {
            config.duck_gain = value
                .parse::<f32>()
                .with_context(|| format!("invalid float for duck_gain: {value}"))?;
        }
        "dead_input_timeout_ms" => {
            config.dead_input_timeout_ms = value
                .parse::<u64>()
                .with_context(|| format!("invalid integer for dead_input_timeout_ms: {value}"))?;
        }
        "keep_failed_recordings" => {
            config.keep_failed_recordings = value
                .parse::<bool>()
                .with_context(|| format!("invalid bool for keep_failed_recordings: {value}"))?;
        }
        "silence_timeout_ms" => {
            config.silence_timeout_ms = value
                .parse::<u64>()
                .with_context(|| format!("invalid integer for silence_timeout_ms: {value}"))?;
        }
        "show_transcript_captions" => {
            config.show_transcript_captions = value
                .parse::<bool>()
                .with_context(|| format!("invalid bool for show_transcript_captions: {value}"))?;
        }
        "streaming_partials" => {
            config.streaming_partials = value
                .parse::<bool>()
                .with_context(|| format!("invalid bool for streaming_partials: {value}"))?;
        }
        "tts_style_preset" => {
            config.tts_style_preset = match value.to_ascii_lowercase().as_str() {
                "natural" => pex_core::config::TtsStylePreset::Natural,
                "conversational" => pex_core::config::TtsStylePreset::Conversational,
                "expressive" => pex_core::config::TtsStylePreset::Expressive,
                "calm" => pex_core::config::TtsStylePreset::Calm,
                "storyteller" => pex_core::config::TtsStylePreset::Storyteller,
                _ => bail!(
                    "invalid tts_style_preset '{value}' (expected: natural, conversational, expressive, calm, storyteller)"
                ),
            };
        }
        "tts_exaggeration" => {
            config.tts_exaggeration =
                if value.eq_ignore_ascii_case("none") || value.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    Some(
                        value.parse::<f32>().with_context(|| {
                            format!("invalid float for tts_exaggeration: {value}")
                        })?,
                    )
                };
        }
        "tts_cfg_weight" => {
            config.tts_cfg_weight =
                if value.eq_ignore_ascii_case("none") || value.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    Some(
                        value.parse::<f32>().with_context(|| {
                            format!("invalid float for tts_cfg_weight: {value}")
                        })?,
                    )
                };
        }
        "tts_temperature" => {
            config.tts_temperature =
                if value.eq_ignore_ascii_case("none") || value.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    Some(
                        value.parse::<f32>().with_context(|| {
                            format!("invalid float for tts_temperature: {value}")
                        })?,
                    )
                };
        }
        "tts_instruct" => {
            config.tts_instruct = if value.eq_ignore_ascii_case("none")
                || value.eq_ignore_ascii_case("auto")
                || value.trim().is_empty()
            {
                None
            } else {
                Some(value.to_string())
            };
        }
        "natural_pauses" => {
            config.natural_pauses = value
                .parse::<bool>()
                .with_context(|| format!("invalid bool for natural_pauses: {value}"))?;
        }
        "idle_unload_secs" => {
            config.idle_unload_secs = value
                .parse::<u64>()
                .with_context(|| format!("invalid integer for idle_unload_secs: {value}"))?;
        }
        "dictation_inject_mode" => {
            config.dictation_inject_mode = DictationInjectMode::from_str(value).map_err(|_| {
                anyhow!("invalid dictation_inject_mode '{value}' (expected: auto, wtype, clipboard, ydotool, xdotool, clipboard_only)")
            })?;
        }
        "dictation_auto_submit" => {
            config.dictation_auto_submit = value
                .parse::<bool>()
                .with_context(|| format!("invalid bool for dictation_auto_submit: {value}"))?;
        }
        "dictation_trailing_space" => {
            config.dictation_trailing_space = value
                .parse::<bool>()
                .with_context(|| format!("invalid bool for dictation_trailing_space: {value}"))?;
        }
        "dictation_restore_clipboard" => {
            config.dictation_restore_clipboard = value.parse::<bool>().with_context(|| {
                format!("invalid bool for dictation_restore_clipboard: {value}")
            })?;
        }
        "earcons_enabled" => {
            config.earcons_enabled = value
                .parse::<bool>()
                .with_context(|| format!("invalid bool for earcons_enabled: {value}"))?;
        }
        "spoken_mode" => {
            config.spoken_mode = SpokenMode::from_str(value).map_err(|_| {
                anyhow!("invalid spoken_mode '{value}' (expected: full, concise, summary)")
            })?;
        }
        "agent_reply_max_sentences" => {
            config.agent_reply_max_sentences = value.parse::<usize>().with_context(|| {
                format!("invalid integer for agent_reply_max_sentences: {value}")
            })?;
        }
        "dictation_voice_commands" => {
            config.dictation_voice_commands = value
                .parse::<bool>()
                .with_context(|| format!("invalid bool for dictation_voice_commands: {value}"))?;
        }
        "dictation_strip_fillers" => {
            config.dictation_strip_fillers = value
                .parse::<bool>()
                .with_context(|| format!("invalid bool for dictation_strip_fillers: {value}"))?;
        }
        "agent_announce_prefix" => {
            config.agent_announce_prefix = value
                .parse::<bool>()
                .with_context(|| format!("invalid bool for agent_announce_prefix: {value}"))?;
        }
        "inject_offer_settle_ms" => {
            config.inject_offer_settle_ms = value
                .parse::<u64>()
                .with_context(|| format!("invalid integer for inject_offer_settle_ms: {value}"))?;
        }
        "inject_restore_settle_ms" => {
            config.inject_restore_settle_ms = value.parse::<u64>().with_context(|| {
                format!("invalid integer for inject_restore_settle_ms: {value}")
            })?;
        }
        "inject_submit_settle_ms" => {
            config.inject_submit_settle_ms = value
                .parse::<u64>()
                .with_context(|| format!("invalid integer for inject_submit_settle_ms: {value}"))?;
        }
        _ => bail!(
            "unknown config key '{key}' (valid keys: {})",
            CONFIG_KEYS.join(", ")
        ),
    }
    config.validate().map_err(|e| anyhow!("{e}"))
}

fn get_config_key(config: &PexConfig, key: &str) -> anyhow::Result<String> {
    Ok(match key {
        "default_model" => config.default_model.clone(),
        "default_voice" => config.default_voice.clone(),
        "default_speed" => config.default_speed.to_string(),
        "default_stt_model" => config
            .default_stt_model
            .clone()
            .unwrap_or_else(|| "auto".into()),
        "voice_mode" => match config.voice_mode {
            pex_core::config::VoiceMode::HandsFree => "hands_free",
            pex_core::config::VoiceMode::PushToTalk => "push_to_talk",
        }
        .into(),
        "barge_in_enabled" => config.barge_in_enabled.to_string(),
        "barge_in_confirm_ms" => config.barge_in_confirm_ms.to_string(),
        "duck_gain" => config.duck_gain.to_string(),
        "dead_input_timeout_ms" => config.dead_input_timeout_ms.to_string(),
        "keep_failed_recordings" => config.keep_failed_recordings.to_string(),
        "silence_timeout_ms" => config.silence_timeout_ms.to_string(),
        "show_transcript_captions" => config.show_transcript_captions.to_string(),
        "streaming_partials" => config.streaming_partials.to_string(),
        "tts_style_preset" => config.tts_style_preset.as_str().into(),
        "tts_exaggeration" => config
            .tts_exaggeration
            .map(|v| v.to_string())
            .unwrap_or_else(|| "auto".into()),
        "tts_cfg_weight" => config
            .tts_cfg_weight
            .map(|v| v.to_string())
            .unwrap_or_else(|| "auto".into()),
        "tts_temperature" => config
            .tts_temperature
            .map(|v| v.to_string())
            .unwrap_or_else(|| "auto".into()),
        "tts_instruct" => config.tts_instruct.clone().unwrap_or_else(|| "auto".into()),
        "natural_pauses" => config.natural_pauses.to_string(),
        "idle_unload_secs" => config.idle_unload_secs.to_string(),
        "dictation_inject_mode" => config.dictation_inject_mode.as_str().into(),
        "dictation_auto_submit" => config.dictation_auto_submit.to_string(),
        "dictation_trailing_space" => config.dictation_trailing_space.to_string(),
        "dictation_restore_clipboard" => config.dictation_restore_clipboard.to_string(),
        "earcons_enabled" => config.earcons_enabled.to_string(),
        "spoken_mode" => config.spoken_mode.as_str().into(),
        "agent_reply_max_sentences" => config.agent_reply_max_sentences.to_string(),
        "dictation_voice_commands" => config.dictation_voice_commands.to_string(),
        "dictation_strip_fillers" => config.dictation_strip_fillers.to_string(),
        "agent_announce_prefix" => config.agent_announce_prefix.to_string(),
        "inject_offer_settle_ms" => config.inject_offer_settle_ms.to_string(),
        "inject_restore_settle_ms" => config.inject_restore_settle_ms.to_string(),
        "inject_submit_settle_ms" => config.inject_submit_settle_ms.to_string(),
        _ => bail!("unknown config key '{key}'"),
    })
}

const CONFIG_KEYS: &[&str] = &[
    "default_model",
    "default_voice",
    "default_speed",
    "default_stt_model",
    "voice_mode",
    "barge_in_enabled",
    "barge_in_confirm_ms",
    "duck_gain",
    "dead_input_timeout_ms",
    "keep_failed_recordings",
    "silence_timeout_ms",
    "show_transcript_captions",
    "streaming_partials",
    "tts_style_preset",
    "tts_exaggeration",
    "tts_cfg_weight",
    "tts_temperature",
    "tts_instruct",
    "natural_pauses",
    "idle_unload_secs",
    "dictation_inject_mode",
    "dictation_auto_submit",
    "dictation_trailing_space",
    "dictation_restore_clipboard",
    "dictation_voice_commands",
    "dictation_strip_fillers",
    "earcons_enabled",
    "spoken_mode",
    "agent_reply_max_sentences",
    "agent_announce_prefix",
    "inject_offer_settle_ms",
    "inject_restore_settle_ms",
    "inject_submit_settle_ms",
];

fn handle_config(command: ConfigCommand) -> anyhow::Result<()> {
    let path = PexConfig::config_path();
    let mut config = PexConfig::load_or_default().context("loading Pex configuration")?;
    match command {
        ConfigCommand::Show => {
            println!("# {}", path.display());
            for key in CONFIG_KEYS {
                println!("{key} = {}", get_config_key(&config, key)?);
            }
            println!(
                "dictation_dictionary = {} entries",
                config.dictation_dictionary.len()
            );
            for (phrase, replacement) in &config.dictation_dictionary {
                println!("  \"{phrase}\" -> \"{replacement}\"");
            }
            println!("agent_profiles = {} entries", config.agent_profiles.len());
            for (id, profile) in &config.agent_profiles {
                println!(
                    "  [{id}] voice={} speed={} model={} spoken_mode={} announce_prefix={}",
                    profile.voice.as_deref().unwrap_or("(default)"),
                    profile
                        .speed
                        .map(|s| format!("{s}x"))
                        .unwrap_or_else(|| "(default)".into()),
                    profile.model.as_deref().unwrap_or("(default)"),
                    profile
                        .spoken_mode
                        .map(|m| m.as_str())
                        .unwrap_or("(default)"),
                    profile
                        .announce_prefix
                        .map(|b| b.to_string())
                        .unwrap_or_else(|| "(default)".into()),
                );
            }
        }
        ConfigCommand::Get { key } => {
            println!("{}", get_config_key(&config, &key)?);
        }
        ConfigCommand::Set { key, value } => {
            apply_config_key(&mut config, &key, &value)?;
            config.save_to(&path).context("saving config.toml")?;
            println!("{key} = {}", get_config_key(&config, &key)?);
        }
    }
    Ok(())
}

/// True when this looks like an Omarchy desktop, so the setup hint prints the
/// right keybinding syntax instead of assuming Omarchy everywhere.
fn omarchy_desktop() -> bool {
    std::env::var_os("OMARCHY_PATH").is_some()
        || std::path::Path::new("/usr/share/omarchy").exists()
        || std::path::Path::new("/usr/share/omarchy/bin/omarchy").exists()
}

/// Install the desktop launcher using the shared pex-core implementation.
fn install_desktop_launcher() -> anyhow::Result<()> {
    let exe = std::env::current_exe().context("locating pex executable")?;
    let path = pex_core::desktop::install_desktop_launcher(&exe)?;
    println!("Installed desktop launcher: {}", path.display());
    Ok(())
}

fn handle_rules(command: RulesCommand) -> anyhow::Result<()> {
    match command {
        RulesCommand::Init { force } => {
            let path = RulesConfig::path();
            if path.exists() && !force {
                bail!(
                    "{} already exists (pass --force to overwrite)",
                    path.display()
                );
            }
            let rules = RulesConfig::default_examples();
            rules.save_to(&path).context("saving rules.toml")?;
            println!("Wrote {}", path.display());
            Ok(())
        }
        RulesCommand::List => {
            let rules = RulesConfig::load_or_default().context("loading rules.toml")?;
            for warning in rules.validate() {
                eprintln!("Warning: {warning}");
            }
            println!("Pronunciations ({}):", rules.pronunciations.len());
            for rule in &rules.pronunciations {
                println!("  {} -> {}", rule.pattern, rule.replacement);
            }
            println!("App rules ({}):", rules.app_rules.len());
            for app in &rules.app_rules {
                println!(
                    "  *{}* model={} voice={} speed={}",
                    app.app_id_contains,
                    app.model_id.as_deref().unwrap_or("(default)"),
                    app.voice.as_deref().unwrap_or("(default)"),
                    app.speed
                        .map(|speed| format!("{speed}x"))
                        .unwrap_or_else(|| "(default)".into())
                );
            }
            Ok(())
        }
        RulesCommand::Test { text, app } => {
            let config = PexConfig::load_or_default().context("loading Pex configuration")?;
            let rules = RulesConfig::load_or_default().context("loading rules.toml")?;
            for warning in rules.validate() {
                eprintln!("Warning: {warning}");
            }
            let raw = text.join(" ");
            let prepared = prepare_speech(&raw, app.as_deref(), &config.hygiene, &rules);
            let hook = maybe_run_before_speak(
                &prepared.cleaned_text,
                &SpeakHookContext {
                    app_id: app,
                    source: "cli-test".into(),
                    voice: prepared
                        .voice
                        .clone()
                        .unwrap_or_else(|| config.default_voice.clone()),
                    model_id: prepared
                        .model_id
                        .clone()
                        .unwrap_or_else(|| config.default_model.clone()),
                    speed: prepared.speed.unwrap_or(config.default_speed),
                },
            );
            println!("Cleaned: {}", hook.text);
            println!("Skip:    {}", hook.skip);
            println!(
                "Model:   {}",
                hook.model_id
                    .or(prepared.model_id)
                    .as_deref()
                    .unwrap_or("(default)")
            );
            println!(
                "Voice:   {}",
                hook.voice
                    .or(prepared.voice)
                    .as_deref()
                    .unwrap_or("(default)")
            );
            println!(
                "Speed:   {}",
                hook.speed
                    .or(prepared.speed)
                    .map(|speed| format!("{speed}x"))
                    .unwrap_or_else(|| "(current)".into())
            );
            Ok(())
        }
    }
}

fn print_models() {
    println!(
        "{:<4} {:<27} {:<11} {:>7}  {:<9} {:<7} NAME",
        "KIND", "ID", "TIER", "RAM MB", "INSTALLED", "DEFAULT"
    );
    let config = PexConfig::load_or_default().unwrap_or_else(|error| {
        eprintln!("warning: could not load config ({error}); showing built-in defaults");
        PexConfig::default()
    });
    for model in curated_catalog() {
        let kind = match model.kind {
            pex_core::catalog::ModelKind::Tts => "TTS",
            pex_core::catalog::ModelKind::Stt => "STT",
            pex_core::catalog::ModelKind::Vad => "VAD",
        };
        let installed = if model.is_installed(&PexConfig::models_dir()) {
            "yes"
        } else {
            "no"
        };
        let is_default = if config.default_model == model.id {
            "yes"
        } else {
            ""
        };
        let mut tags = Vec::new();
        if model.has_punctuation {
            tags.push("punct");
        }
        if model.amd_cpu_only {
            tags.push("CPU on AMD GPU");
        }
        if model
            .license
            .as_deref()
            .is_some_and(|l| l.contains("non-commercial"))
        {
            tags.push("non-commercial");
        }
        let suffix = if tags.is_empty() {
            String::new()
        } else {
            format!(" [{}]", tags.join(", "))
        };
        println!(
            "{:<4} {:<27} {:<11} {:>7}  {:<9} {:<7} {}{}",
            kind,
            model.id,
            tier_short(model.min_tier),
            model.estimated_ram_mb,
            installed,
            is_default,
            model.display_name,
            suffix
        );
    }
}

fn run_latency_bench(config: &PexConfig, detect_active_app_ms: Option<f64>) -> serde_json::Value {
    use pex_audio::VoiceActivityDetector as _;
    use std::time::Instant;

    let vad_cfg = pex_audio::VadConfig {
        hangover_ms: config.silence_timeout_ms.clamp(160, 5_000) as u32,
        ..pex_audio::VadConfig::default()
    };
    let n = vad_cfg.frame_samples();
    let frame: Vec<f32> = (0..n)
        .map(|i| 0.05 * (std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0).sin())
        .collect();
    let mut vad = pex_audio::EnergyVad::new(vad_cfg);
    let mut echo_guard =
        pex_audio::AdaptiveEchoGuard::new(vad_cfg.energy_threshold, vad_cfg.echo_ratio_threshold);
    let mut frame_us = Vec::with_capacity(500);
    for _ in 0..500 {
        let t0 = Instant::now();
        let rms = pex_audio::frame_rms(&frame);
        echo_guard.observe_ambient(rms, 0.0);
        vad.set_energy_threshold(echo_guard.effective_threshold(0.0));
        let _ = vad.process_frame(&frame, 0.0);
        frame_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    frame_us.sort_by(f64::total_cmp);
    let vad_avg_us = frame_us.iter().sum::<f64>() / frame_us.len() as f64;
    let vad_p95_us = frame_us[(frame_us.len() * 95 / 100).min(frame_us.len() - 1)];

    // 48 kHz -> 16 kHz mono resample benchmark (1 s input).
    let pcm_48k: Vec<f32> = (0..48_000)
        .map(|i| 0.1 * (std::f32::consts::TAU * 440.0 * i as f32 / 48_000.0).sin())
        .collect();
    let t_res = Instant::now();
    let resampled = pex_audio::resample_mono(&pcm_48k, 48_000, 16_000);
    let resample_1s_ms = t_res.elapsed().as_secs_f64() * 1000.0;

    // Echo suppression sanity check: speaker leakage (0.10) vs louder speech (0.50).
    let mut echo_vad = pex_audio::EnergyVad::new(pex_audio::VadConfig {
        start_frames: 2,
        echo_ratio_threshold: 2.0,
        energy_threshold: 0.01,
        ..pex_audio::VadConfig::default()
    });
    let echo_frame: Vec<f32> = (0..n)
        .map(|i| 0.1 * (std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0).sin())
        .collect();
    let speech_frame: Vec<f32> = (0..n)
        .map(|i| 0.5 * (std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0).sin())
        .collect();
    let mut echo_blocked = true;
    for _ in 0..5 {
        if echo_vad.process_frame(&echo_frame, 0.1) != pex_audio::VadEvent::Silence {
            echo_blocked = false;
        }
    }
    let _ = echo_vad.process_frame(&speech_frame, 0.1);
    let barge_in_triggered =
        echo_vad.process_frame(&speech_frame, 0.1) == pex_audio::VadEvent::SpeechStart;

    let sample_reply = "Updated the handler.\n```rust\nfn main() {}\n```\nSee /tmp/a/b/main.rs:12.";
    let t_fmt = Instant::now();
    for _ in 0..100 {
        let _ = format_agent_reply(sample_reply, SpokenMode::Summary, 3);
    }
    let format_reply_us = t_fmt.elapsed().as_secs_f64() * 1_000_000.0 / 100.0;

    serde_json::json!({
        "vad_frame_avg_us": (vad_avg_us * 10.0).round() / 10.0,
        "vad_frame_p95_us": (vad_p95_us * 10.0).round() / 10.0,
        "vad_target_us": 1000,
        "resample_1s_48k_to_16k_ms": (resample_1s_ms * 100.0).round() / 100.0,
        "resampled_samples": resampled.len(),
        "echo_suppressed": echo_blocked,
        "barge_in_triggered": barge_in_triggered,
        "format_agent_reply_us": (format_reply_us * 10.0).round() / 10.0,
        "detect_active_app_ms": detect_active_app_ms.map(|ms| (ms * 100.0).round() / 100.0),
        "targets_ms": {
            "vad_hangover_default": vad_cfg.hangover_ms,
            "stt_moonshine_tiny_cpu": 500,
            "stt_parakeet_gpu": 300,
            "tts_warm_ttfa": 300,
            "barge_in_stop": 150
        }
    })
}

async fn run_cmd_with_timeout(program: &str, args: &[&str], limit: Duration) -> Option<String> {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let output = tokio::time::timeout(limit, cmd.output()).await.ok()?.ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

async fn detect_bluetooth_audio_hint() -> Option<String> {
    if let Some(out) =
        run_cmd_with_timeout("pactl", &["list", "cards"], Duration::from_millis(1500)).await
    {
        if out.contains("bluez_card.") {
            if out.contains("headset-head-unit") && out.contains("Active Profile: headset") {
                return Some(
                    "Bluetooth headset is in HFP/HSP call profile (lower audio quality); switch to A2DP when only listening".into(),
                );
            }
            if out.contains("Active Profile: a2dp") {
                return Some("Bluetooth headset detected in A2DP profile (good for TTS; mic will switch to HFP when recording)".into());
            }
        }
    } else if let Some(out) =
        run_cmd_with_timeout("wpctl", &["status"], Duration::from_millis(1500)).await
        && out.to_ascii_lowercase().contains("bluez")
    {
        return Some(
            "Bluetooth audio device detected (verify mic profile in wpctl if STT sounds muffled)"
                .into(),
        );
    }
    None
}

async fn doctor(json: bool, bench: bool) -> anyhow::Result<()> {
    let hardware = HardwareProfile::detect();
    let config = PexConfig::load_or_default().context("loading Pex configuration")?;
    let uv_available = find_in_path("uv").is_some();
    let recommended: Vec<_> = recommended_models_for_tier(hardware.tier)
        .into_iter()
        .filter(|model| {
            model.min_tier <= hardware.tier
                && (model.runtime == RuntimeKind::NativeOnnx || uv_available)
                && matches!(
                    hardware.check_model_fit_with_available(
                        model.estimated_ram_mb,
                        model.estimated_vram_mb,
                        config.unified_memory_floor_mb,
                        hardware.available_ram_mb,
                    ),
                    pex_core::hardware::LoadFitDecision::FitsGpu
                        | pex_core::hardware::LoadFitDecision::FallbackCpu { .. }
                )
        })
        .collect();
    let worker_sibling = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|p| p.join("pex-worker-native")))
        .filter(|p| p.is_file());
    let worker_path = find_in_path("pex-worker-native");
    let ui_sibling = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|p| p.join("pex-ui")))
        .filter(|p| p.is_file());
    let wayland_display = std::env::var("WAYLAND_DISPLAY").ok();
    let ffmpeg = find_in_path("ffmpeg");
    let capture_tools: Vec<(&str, bool)> = [
        "wl-paste", "wl-copy", "wtype", "ydotool", "dotool", "xclip", "xsel", "xdotool", "kdotool",
    ]
    .into_iter()
    .map(|tool| (tool, find_in_path(tool).is_some()))
    .collect();
    let models_dir = PexConfig::models_dir();
    let installed_tts: Vec<String> =
        pex_core::catalog::installed_models_of_kind(&models_dir, pex_core::catalog::ModelKind::Tts)
            .into_iter()
            .map(|m| m.id)
            .collect();
    let installed_stt: Vec<String> =
        pex_core::catalog::installed_models_of_kind(&models_dir, pex_core::catalog::ModelKind::Stt)
            .into_iter()
            .map(|m| m.id)
            .collect();
    let installed_vad: Vec<String> =
        pex_core::catalog::installed_models_of_kind(&models_dir, pex_core::catalog::ModelKind::Vad)
            .into_iter()
            .map(|m| m.id)
            .collect();
    let socket_path = PexConfig::socket_path();
    let daemon_socket_exists = socket_path.exists();
    let failed_audio_count = std::fs::read_dir(pex_daemon::failed_audio_dir())
        .ok()
        .map(|it| {
            it.filter_map(Result::ok)
                .filter(|e| {
                    e.path()
                        .extension()
                        .is_some_and(|x| x.eq_ignore_ascii_case("wav"))
                })
                .count()
        })
        .unwrap_or(0);
    let injection_tools = pex_platform::inject::available_injection_tools();
    let bt_hint = detect_bluetooth_audio_hint().await;
    let bench_report = if bench {
        let t_app = std::time::Instant::now();
        let _ = pex_platform::active_window::detect_active_app().await;
        let app_ms = t_app.elapsed().as_secs_f64() * 1000.0;
        Some(run_latency_bench(&config, Some(app_ms)))
    } else {
        None
    };
    if json {
        let mut report = serde_json::json!({
            "hardware": hardware,
            "unified_memory_floor_mb": config.unified_memory_floor_mb,
            "recommended_models": recommended.iter().map(|model| serde_json::json!({
                "id": model.id, "name": model.display_name, "kind": model.kind,
                "ram_mb": model.estimated_ram_mb, "vram_mb": model.estimated_vram_mb
            })).collect::<Vec<_>>(),
            "installed_models": {
                "tts": installed_tts,
                "stt": installed_stt,
                "vad": installed_vad,
            },
            "worker": { "sibling": worker_sibling, "path": worker_path },
            "ui_sibling": ui_sibling,
            "ffmpeg": ffmpeg,
            "capture_tools": capture_tools.iter().map(|(k, v)| (*k, *v)).collect::<std::collections::BTreeMap<_, _>>(),
            "injection_tools": {
                "wl_copy": injection_tools.wl_copy,
                "wl_paste": injection_tools.wl_paste,
                "wtype": injection_tools.wtype,
                "ydotool": injection_tools.ydotool,
                "ydotoold_running": injection_tools.ydotoold_running,
                "xdotool": injection_tools.xdotool,
                "xclip": injection_tools.xclip,
                "xsel": injection_tools.xsel,
            },
            "bluetooth_hint": bt_hint,
            "wayland_display": wayland_display,
            "daemon_socket": socket_path,
            "daemon_socket_exists": daemon_socket_exists,
            "failed_recordings": failed_audio_count,
        });
        if let Some(bench_data) = bench_report {
            report["bench"] = bench_data;
        }
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("[Hardware & GPU]");
        println!("  Tier: {} ({} cores)", hardware.tier, hardware.cpu_cores);
        println!(
            "  RAM: {} MB total, {} MB available (floor: {} MB)",
            hardware.total_ram_mb, hardware.available_ram_mb, config.unified_memory_floor_mb
        );
        println!(
            "  GPU: {}, VRAM: {}",
            hardware.gpu_backend,
            hardware
                .total_vram_mb
                .map(|v| format!("{v} MB"))
                .unwrap_or_else(|| "unknown".into())
        );

        println!("\n[Models]");
        println!(
            "  TTS: {}",
            if installed_tts.is_empty() {
                "none".into()
            } else {
                installed_tts.join(", ")
            }
        );
        if installed_tts.is_empty() {
            println!("    Fix: pex models pull kokoro-82m-int8");
        }
        println!(
            "  STT: {}",
            if installed_stt.is_empty() {
                "none".into()
            } else {
                installed_stt.join(", ")
            }
        );
        if installed_stt.is_empty() {
            println!(
                "    Fix: pex setup --voice   (or `pex models pull moonshine-tiny-onnx` / `parakeet-tdt-0.6b-v3-int8`)"
            );
        }
        println!(
            "  VAD: {}",
            if installed_vad.is_empty() {
                "none (using built-in EnergyVad fallback)".into()
            } else {
                installed_vad.join(", ")
            }
        );
        if installed_vad.is_empty() {
            println!("    Fix: pex models pull silero-vad-v5");
        }
        if !recommended.is_empty() {
            let names: Vec<&str> = recommended.iter().take(4).map(|m| m.id.as_str()).collect();
            println!("  Recommended for this host: {}", names.join(", "));
        }

        println!("\n[Audio & Voice]");
        println!(
            "  Mode: {:?} | Barge-in: {} (confirm {} ms, duck {:.0}%)",
            config.voice_mode,
            if config.barge_in_enabled { "on" } else { "off" },
            config.barge_in_confirm_ms,
            config.duck_gain * 100.0
        );
        if failed_audio_count > 0 {
            println!(
                "  Saved failed recordings: {failed_audio_count} in {}",
                pex_daemon::failed_audio_dir().display()
            );
            println!("    Fix: run `/retry` in `pex voice` or `pex transcribe <file>`");
        }
        println!(
            "  ffmpeg (MP3/M4B export): {}",
            ffmpeg
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found".into())
        );

        println!("\n[Selection Capture]");
        let found_tools: Vec<&str> = capture_tools
            .iter()
            .filter_map(|(name, ok)| ok.then_some(*name))
            .collect();
        println!(
            "  Session: {}",
            wayland_display
                .as_deref()
                .map(|w| format!("Wayland ({w})"))
                .unwrap_or_else(|| "X11 / headless".into())
        );
        println!(
            "  Tools: {}",
            if found_tools.is_empty() {
                "none".into()
            } else {
                found_tools.join(", ")
            }
        );
        if wayland_display.is_some() && !found_tools.contains(&"wl-paste") {
            println!("    Fix: install `wl-clipboard` (and optionally `wtype` / `ydotool`)");
        } else if wayland_display.is_none()
            && !found_tools.contains(&"xclip")
            && !found_tools.contains(&"xsel")
        {
            println!("    Fix: install `xclip` or `xsel` for X11 clipboard fallback");
        }

        println!("\n[Dictation Injection]");
        println!(
            "  wtype: {} | wl-copy: {} | ydotool: {} (daemon: {}) | xdotool: {} | xclip: {} | xsel: {}",
            yes_no(injection_tools.wtype),
            yes_no(injection_tools.wl_copy),
            yes_no(injection_tools.ydotool),
            yes_no(injection_tools.ydotoold_running),
            yes_no(injection_tools.xdotool),
            yes_no(injection_tools.xclip),
            yes_no(injection_tools.xsel),
        );
        if wayland_display.is_some()
            && !injection_tools.wtype
            && !(injection_tools.ydotool && injection_tools.ydotoold_running)
        {
            println!(
                "    Fix: install `wtype` (wlroots) or enable `ydotoold` for universal Wayland typing"
            );
        }
        if wayland_display.is_some() && !injection_tools.wl_copy {
            println!("    Fix: install `wl-clipboard` for clipboard fallback/paste");
        }
        if injection_tools.ydotool && !injection_tools.ydotoold_running {
            println!("    Fix: start `ydotoold` service so `ydotool` can inject keystrokes");
        }
        if let Some(hint) = bt_hint.as_deref() {
            println!("  Bluetooth: {hint}");
        }

        println!("\n[Daemon & MCP]");
        println!(
            "  Daemon socket: {} ({})",
            socket_path.display(),
            if daemon_socket_exists {
                "active"
            } else {
                "not running"
            }
        );
        let has_worker = worker_sibling.is_some() || worker_path.is_some();
        println!(
            "  Worker binary: {}",
            worker_sibling
                .as_deref()
                .or(worker_path.as_deref())
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found".into())
        );
        if !has_worker {
            println!("    Fix: build `cargo build -p pex-worker-native` or place it beside `pex`");
        }
        println!(
            "  UI binary: {}",
            ui_sibling
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found".into())
        );
        println!(
            "  Python sidecars (uv): {}",
            if uv_available {
                "available"
            } else {
                "not found (optional — native ONNX engines need no Python)"
            }
        );
        if let Some(bench_data) = bench_report {
            println!("\n[Latency Bench]");
            println!(
                "  VAD + echo guard: avg {} µs / p95 {} µs (target < {} µs)",
                bench_data["vad_frame_avg_us"],
                bench_data["vad_frame_p95_us"],
                bench_data["vad_target_us"]
            );
            println!(
                "  Resample 1s (48k→16k): {} ms",
                bench_data["resample_1s_48k_to_16k_ms"]
            );
            println!(
                "  format_agent_reply: {} µs | detect_active_app: {} ms",
                bench_data["format_agent_reply_us"],
                bench_data["detect_active_app_ms"]
                    .as_f64()
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "n/a".into())
            );
            println!(
                "  Echo gate: {} | Barge-in trigger: {}",
                if bench_data["echo_suppressed"].as_bool().unwrap_or(false) {
                    "ok"
                } else {
                    "FAIL"
                },
                if bench_data["barge_in_triggered"].as_bool().unwrap_or(false) {
                    "ok"
                } else {
                    "FAIL"
                }
            );
            println!(
                "  Targets: STT Moonshine Tiny < 500 ms CPU | Parakeet < 300 ms GPU | TTS TTFA < 300 ms warm | Barge-in < 150 ms"
            );
        }
    }
    Ok(())
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

const MAX_HOOK_PAYLOAD_BYTES: u64 = 2 * 1024 * 1024;
const MAX_HTTP_RESPONSE_BYTES: usize = 1024 * 1024;

fn extract_content_text(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        serde_json::Value::Array(items) => {
            let parts: Vec<&str> = items
                .iter()
                .filter_map(|item| {
                    let kind = item.get("type").and_then(|t| t.as_str());
                    if matches!(kind, None | Some("text") | Some("output_text")) {
                        item.get("text").and_then(|t| t.as_str())
                    } else {
                        None
                    }
                })
                .filter(|s| !s.trim().is_empty())
                .collect();
            if parts.is_empty() {
                None
            } else {
                Some(parts.join("\n"))
            }
        }
        serde_json::Value::Object(obj) => obj
            .get("content")
            .and_then(extract_content_text)
            .or_else(|| obj.get("text").and_then(extract_content_text)),
        _ => None,
    }
}

fn read_last_assistant_from_jsonl(path: &Path) -> Option<String> {
    // Reject symlinks before opening so a hook payload cannot coerce reading
    // an arbitrary symlinked target.
    let link_meta = std::fs::symlink_metadata(path).ok()?;
    if link_meta.file_type().is_symlink() || !link_meta.is_file() {
        return None;
    }
    let mut reader = std::fs::File::open(path).ok()?;
    let meta = reader.metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    let seeked_mid_file = meta.len() > MAX_HOOK_PAYLOAD_BYTES;
    if seeked_mid_file {
        use std::io::{Seek, SeekFrom};
        let _ = reader.seek(SeekFrom::End(-(MAX_HOOK_PAYLOAD_BYTES as i64)));
    }
    let mut raw = Vec::new();
    reader
        .take(MAX_HOOK_PAYLOAD_BYTES)
        .read_to_end(&mut raw)
        .ok()?;
    let slice = if seeked_mid_file {
        // Seeking from EOF can land mid-line or mid-UTF-8 codepoint; discard
        // the partial first line before decoding.
        let idx = raw.iter().position(|&b| b == b'\n')?;
        &raw[idx + 1..]
    } else {
        &raw[..]
    };
    let buf = String::from_utf8_lossy(slice);
    for line in buf.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            continue;
        };
        let role = value
            .get("role")
            .and_then(|r| r.as_str())
            .or_else(|| {
                value
                    .get("message")
                    .and_then(|m| m.get("role"))
                    .and_then(|r| r.as_str())
            })
            .or_else(|| value.get("type").and_then(|t| t.as_str()));
        if !matches!(role, Some("assistant")) {
            continue;
        }
        if let Some(text) = value
            .get("message")
            .and_then(extract_content_text)
            .or_else(|| value.get("content").and_then(extract_content_text))
            .or_else(|| value.get("text").and_then(extract_content_text))
        {
            return Some(text);
        }
    }
    None
}

fn parse_hook_payload(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        return Some(trimmed.to_string());
    };
    let Some(obj) = value.as_object() else {
        return match value {
            serde_json::Value::String(s) if !s.trim().is_empty() => Some(s),
            _ => None,
        };
    };
    for key in [
        "last_assistant_message",
        "last-assistant-message",
        "text",
        "reply",
        "content",
        "output",
        "message",
    ] {
        if let Some(text) = obj.get(key).and_then(extract_content_text) {
            return Some(text);
        }
    }
    if let Some(path) = obj.get("transcript_path").and_then(|v| v.as_str()) {
        return read_last_assistant_from_jsonl(Path::new(path));
    }
    None
}

fn resolve_cli_agent_profile<'a>(
    config: &'a PexConfig,
    agent_id: Option<&str>,
) -> Option<&'a AgentProfile> {
    let raw = agent_id?.trim();
    if raw.is_empty() {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    let label = default_agent_label(raw).to_ascii_lowercase();
    config
        .agent_profiles
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(raw))
        .or_else(|| {
            config.agent_profiles.iter().find(|(key, _)| {
                let key_label = default_agent_label(key).to_ascii_lowercase();
                key.to_ascii_lowercase() == lower || key_label == label
            })
        })
        .map(|(_, profile)| profile)
}

struct HookSpeakParams {
    text: String,
    model_id: Option<String>,
    voice: Option<String>,
    speed: Option<f32>,
}

fn prepare_hook_speak_params(
    extracted: &str,
    config: &PexConfig,
    agent: Option<&str>,
    explicit_mode: Option<&str>,
    max_sentences: Option<usize>,
) -> anyhow::Result<HookSpeakParams> {
    let profile = resolve_cli_agent_profile(config, agent);
    let spoken_mode = match explicit_mode {
        Some(raw_mode) => SpokenMode::from_str(raw_mode).map_err(|_| {
            anyhow!("invalid --mode '{raw_mode}' (expected full, concise, or summary)")
        })?,
        None => profile
            .and_then(|p| p.spoken_mode)
            .unwrap_or(config.spoken_mode),
    };
    let max_s = max_sentences.unwrap_or(config.agent_reply_max_sentences);
    let announce = profile
        .and_then(|p| p.announce_prefix)
        .unwrap_or(config.agent_announce_prefix);
    let prefix = if announce {
        let label = default_agent_label(agent.unwrap_or("agent"));
        Some(format!("{label} finished"))
    } else {
        None
    };
    let text = format_agent_reply_with_prefix(extracted, spoken_mode, max_s, prefix.as_deref());
    Ok(HookSpeakParams {
        text,
        model_id: profile.and_then(|p| p.model.clone()),
        voice: profile.and_then(|p| p.voice.clone()),
        speed: profile.and_then(|p| p.speed),
    })
}

fn apply_dict_command(config: &mut PexConfig, command: &DictCommand) -> anyhow::Result<bool> {
    match command {
        DictCommand::List => Ok(false),
        DictCommand::Add {
            phrase,
            replacement,
        } => {
            let key = phrase.trim();
            if key.is_empty() {
                bail!("dictionary phrase must not be empty");
            }
            config
                .dictation_dictionary
                .insert(key.to_string(), replacement.clone());
            config.validate().map_err(|e| anyhow!("{e}"))?;
            Ok(true)
        }
        DictCommand::Remove { phrase } => {
            let target = phrase.trim().to_ascii_lowercase();
            let matching_key = config
                .dictation_dictionary
                .keys()
                .find(|k| k.to_ascii_lowercase() == target)
                .cloned();
            match matching_key {
                Some(key) => {
                    config.dictation_dictionary.remove(&key);
                    Ok(true)
                }
                None => bail!("dictionary phrase '{phrase}' not found"),
            }
        }
    }
}

fn handle_dict(command: DictCommand) -> anyhow::Result<()> {
    let path = PexConfig::config_path();
    let mut config = PexConfig::load_or_default().context("loading Pex configuration")?;
    match &command {
        DictCommand::List => {
            if config.dictation_dictionary.is_empty() {
                println!("No dictation dictionary entries configured.");
            } else {
                for (phrase, replacement) in &config.dictation_dictionary {
                    println!("{phrase} -> {replacement}");
                }
            }
            Ok(())
        }
        DictCommand::Add {
            phrase,
            replacement,
        } => {
            apply_dict_command(&mut config, &command)?;
            config.save_to(&path).context("saving config.toml")?;
            println!("Saved: {} -> {replacement}", phrase.trim());
            Ok(())
        }
        DictCommand::Remove { phrase } => {
            apply_dict_command(&mut config, &command)?;
            config.save_to(&path).context("saving config.toml")?;
            println!("Removed: {phrase}");
            Ok(())
        }
    }
}

async fn handle_hook(command: HookCommand) -> anyhow::Result<()> {
    match command {
        HookCommand::SpeakReply {
            agent,
            mode,
            max_sentences,
            stdin,
            no_autostart,
            no_coalesce,
            socket,
            payload,
        } => {
            let raw = if let Some(p) = payload {
                p
            } else if stdin || !std::io::stdin().is_terminal() {
                let mut buf = String::new();
                std::io::stdin()
                    .take(MAX_HOOK_PAYLOAD_BYTES)
                    .read_to_string(&mut buf)
                    .context("reading hook payload from stdin")?;
                buf
            } else {
                return Ok(());
            };
            let Some(extracted) = parse_hook_payload(&raw) else {
                return Ok(());
            };
            let config = PexConfig::load_or_default().unwrap_or_default();
            let params = prepare_hook_speak_params(
                &extracted,
                &config,
                agent.as_deref(),
                mode.as_deref(),
                max_sentences,
            )?;
            if params.text.trim().is_empty() {
                return Ok(());
            }
            let socket = socket.unwrap_or_else(PexConfig::socket_path);
            if ensure_daemon(&socket, !no_autostart).await.is_err() {
                // Never break a coding-agent turn when daemon is unavailable.
                return Ok(());
            }
            let _ = send_request_with_timeout(
                &socket,
                DaemonRequest::Speak {
                    text: params.text,
                    model_id: params.model_id,
                    voice: params.voice,
                    speed: params.speed,
                    app_id: agent.or_else(|| Some("agent".into())),
                    coalesce: !no_coalesce,
                    start_chunk: None,
                },
                Duration::from_secs(35),
            )
            .await;
            Ok(())
        }
    }
}

fn merge_claude_settings_json(existing: &str, command: &str) -> anyhow::Result<(String, bool)> {
    let mut root: serde_json::Value = if existing.trim().is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_str(existing).context("parsing existing Claude settings.json")?
    };
    let obj = root
        .as_object_mut()
        .ok_or_else(|| anyhow!("Claude settings.json must be a JSON object"))?;
    let hooks = obj
        .entry("hooks")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .ok_or_else(|| anyhow!("Claude settings.json 'hooks' must be a JSON object"))?;
    let stop = hooks
        .entry("Stop")
        .or_insert_with(|| serde_json::json!([]))
        .as_array_mut()
        .ok_or_else(|| anyhow!("Claude settings.json 'hooks.Stop' must be a JSON array"))?;
    let already_present = stop.iter().any(|entry| {
        entry
            .get("hooks")
            .and_then(|h| h.as_array())
            .is_some_and(|arr| {
                arr.iter().any(|item| {
                    item.get("command")
                        .and_then(|c| c.as_str())
                        .is_some_and(|c| c.contains("pex hook speak-reply"))
                })
            })
    });
    if already_present {
        return Ok((serde_json::to_string_pretty(&root)?, false));
    }
    stop.push(serde_json::json!({
        "matcher": "",
        "hooks": [{
            "type": "command",
            "command": command
        }]
    }));
    Ok((format!("{}\n", serde_json::to_string_pretty(&root)?), true))
}

fn merge_codex_config_toml(
    existing: &str,
    command_array: &[&str],
) -> (String, bool, Option<String>) {
    let mut first_table_idx = None;
    for (idx, line) in existing.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && first_table_idx.is_none() {
            first_table_idx = Some(idx);
        }
        if first_table_idx.is_none() && trimmed.starts_with("notify") {
            let after = trimmed.strip_prefix("notify").unwrap_or("").trim_start();
            if after.starts_with('=') {
                if after.contains("pex") && after.contains("speak-reply") {
                    return (existing.to_string(), false, None);
                }
                return (
                    existing.to_string(),
                    false,
                    Some("existing non-pex top-level `notify` setting left untouched".into()),
                );
            }
        }
    }
    let notify_line = format!(
        "notify = [{}]",
        command_array
            .iter()
            .map(|s| format!("\"{s}\""))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let mut out = String::new();
    let mut inserted = false;
    for (idx, line) in existing.lines().enumerate() {
        if Some(idx) == first_table_idx && !inserted {
            out.push_str(&notify_line);
            out.push_str("\n\n");
            inserted = true;
        }
        out.push_str(line);
        out.push('\n');
    }
    if !inserted {
        if !out.is_empty() && !out.ends_with("\n\n") {
            out.push('\n');
        }
        out.push_str(&notify_line);
        out.push('\n');
    }
    if let Err(err) = toml::from_str::<toml::Value>(&out) {
        return (
            existing.to_string(),
            false,
            Some(format!(
                "merged Codex config failed TOML validation ({err}); file left untouched"
            )),
        );
    }
    (out, true, None)
}

fn backup_and_write_atomic(path: &Path, contents: &str) -> anyhow::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating directory {}", parent.display()))?;
    }
    let existing_perms = if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            bail!("refusing to overwrite symlink {}", path.display());
        }
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("config");
        let bak = path.with_file_name(format!("{file_name}.bak"));
        std::fs::copy(path, &bak).with_context(|| format!("creating backup {}", bak.display()))?;
        Some(meta.permissions())
    } else {
        None
    };
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config");
    let (tmp, mut file) = (0..32)
        .find_map(|_| {
            let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate =
                path.with_file_name(format!(".{file_name}.tmp-{}-{id}", std::process::id()));
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
                let mode = existing_perms
                    .as_ref()
                    .map(|p| p.mode() & 0o777)
                    .unwrap_or(0o600);
                opts.mode(mode);
            }
            match opts.open(&candidate) {
                Ok(f) => Some(Ok((candidate, f))),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(err) => Some(Err(err)),
            }
        })
        .ok_or_else(|| anyhow!("could not create unique temp file near {}", path.display()))??;
    if let Err(err) = file
        .write_all(contents.as_bytes())
        .and_then(|_| file.sync_all())
    {
        let _ = std::fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("writing temp file {}", tmp.display()));
    }
    drop(file);
    if let Some(perms) = existing_perms {
        let _ = std::fs::set_permissions(&tmp, perms);
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("replacing {}", path.display()));
    }
    Ok(())
}

fn handle_integrations(command: IntegrationsCommand) -> anyhow::Result<()> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("cannot determine HOME directory"))?;
    let claude_path = home.join(".claude").join("settings.json");
    let codex_path = home.join(".codex").join("config.toml");

    match command {
        IntegrationsCommand::Status => {
            println!("Coding-agent integrations:");
            if let Ok(text) = std::fs::read_to_string(&claude_path) {
                let installed = text.contains("pex hook speak-reply");
                println!(
                    "  claude:      {} ({})",
                    claude_path.display(),
                    if installed {
                        "installed"
                    } else {
                        "not configured"
                    }
                );
            } else {
                println!("  claude:      {} (missing)", claude_path.display());
            }
            if let Ok(text) = std::fs::read_to_string(&codex_path) {
                let installed = text.contains("pex") && text.contains("speak-reply");
                println!(
                    "  codex:       {} ({})",
                    codex_path.display(),
                    if installed {
                        "installed"
                    } else {
                        "not configured"
                    }
                );
            } else {
                println!("  codex:       {} (missing)", codex_path.display());
            }
            println!(
                "  antigravity: MCP snippet available (`pex integrations install antigravity`)"
            );
            println!("  t3code:      MCP snippet available (`pex integrations install t3code`)");
            if let Ok(cfg) = PexConfig::load_or_default() {
                println!(
                    "\nDictation dictionary: {} entries",
                    cfg.dictation_dictionary.len()
                );
                if cfg.agent_profiles.is_empty() {
                    println!("Agent profiles: none configured");
                } else {
                    println!("Agent profiles ({}):", cfg.agent_profiles.len());
                    for (id, p) in &cfg.agent_profiles {
                        println!(
                            "  {id}: voice={} speed={} model={} spoken_mode={}",
                            p.voice.as_deref().unwrap_or("(default)"),
                            p.speed
                                .map(|s| format!("{s}x"))
                                .unwrap_or_else(|| "(default)".into()),
                            p.model.as_deref().unwrap_or("(default)"),
                            p.spoken_mode.map(|m| m.as_str()).unwrap_or("(default)"),
                        );
                    }
                }
            }
            Ok(())
        }
        IntegrationsCommand::Install { target, dry_run } => {
            let targets: Vec<&str> = match target.to_ascii_lowercase().as_str() {
                "claude" => vec!["claude"],
                "codex" => vec!["codex"],
                "antigravity" => vec!["antigravity"],
                "t3code" | "t3" => vec!["t3code"],
                "all" => vec!["claude", "codex", "antigravity", "t3code"],
                other => bail!(
                    "unknown integration target '{other}' (expected claude, codex, antigravity, t3code, or all)"
                ),
            };
            for t in targets {
                match t {
                    "claude" => {
                        let existing = std::fs::read_to_string(&claude_path).unwrap_or_default();
                        let (updated, changed) = merge_claude_settings_json(
                            &existing,
                            "pex hook speak-reply --agent claude --stdin",
                        )?;
                        if !changed {
                            println!("claude: already configured in {}", claude_path.display());
                        } else if dry_run {
                            println!(
                                "[dry-run] would update {}:\n{updated}",
                                claude_path.display()
                            );
                        } else {
                            backup_and_write_atomic(&claude_path, &updated)?;
                            println!("claude: installed Stop hook in {}", claude_path.display());
                        }
                    }
                    "codex" => {
                        let existing = std::fs::read_to_string(&codex_path).unwrap_or_default();
                        let (updated, changed, note) = merge_codex_config_toml(
                            &existing,
                            &["pex", "hook", "speak-reply", "--agent", "codex"],
                        );
                        if let Some(msg) = note {
                            println!("codex: {msg}");
                        } else if !changed {
                            println!("codex: already configured in {}", codex_path.display());
                        } else if dry_run {
                            println!(
                                "[dry-run] would update {}:\n{updated}",
                                codex_path.display()
                            );
                        } else {
                            backup_and_write_atomic(&codex_path, &updated)?;
                            println!("codex: installed notify hook in {}", codex_path.display());
                        }
                    }
                    "antigravity" => {
                        println!(
                            "antigravity: add this MCP server (no unknown schema files modified):"
                        );
                        println!(
                            r#"  {{ "mcpServers": {{ "pex": {{ "command": "pex", "args": ["mcp"] }} }} }}"#
                        );
                        println!(
                            "  Optional hook: pex hook speak-reply --agent antigravity --stdin"
                        );
                    }
                    "t3code" => {
                        println!("t3code: add this MCP server (no unknown schema files modified):");
                        println!(
                            r#"  {{ "mcpServers": {{ "pex": {{ "command": "pex", "args": ["mcp"] }} }} }}"#
                        );
                        println!("  Optional hook: pex hook speak-reply --agent t3code --stdin");
                    }
                    _ => {}
                }
            }
            Ok(())
        }
    }
}

fn decode_chunked_body(raw: &[u8]) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_end) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            bail!("malformed chunked HTTP response");
        };
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_end])
            .context("invalid chunk size line")?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_line, 16)
            .with_context(|| format!("invalid hex chunk size '{size_line}'"))?;
        pos += rel_end + 2;
        if chunk_len == 0 {
            break;
        }
        let end = pos
            .checked_add(chunk_len)
            .ok_or_else(|| anyhow!("chunk size overflow"))?;
        if end > raw.len() {
            bail!("truncated chunked HTTP body");
        }
        out.extend_from_slice(&raw[pos..end]);
        pos = end.saturating_add(2);
    }
    Ok(out)
}

async fn transcribe_via_http(
    target: &str,
    content_type: &str,
    body: &[u8],
) -> anyhow::Result<String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let host_port = target
        .strip_prefix("http://")
        .unwrap_or(target)
        .trim_end_matches('/');
    if host_port.contains(['\r', '\n']) {
        bail!("invalid HTTP target (contains CR/LF)");
    }
    let mut stream = tokio::time::timeout(
        Duration::from_secs(5),
        tokio::net::TcpStream::connect(host_port),
    )
    .await
    .with_context(|| format!("connecting to {host_port} timed out"))?
    .with_context(|| format!("connecting to HTTP transcription server at {host_port}"))?;
    let header = format!(
        "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(header.as_bytes())
        .await
        .context("sending HTTP request headers")?;
    stream
        .write_all(body)
        .await
        .context("sending HTTP audio body")?;
    stream.flush().await.context("flushing HTTP request")?;

    let mut resp = Vec::new();
    tokio::time::timeout(
        Duration::from_secs(125),
        (&mut stream)
            .take((MAX_HTTP_RESPONSE_BYTES + 1) as u64)
            .read_to_end(&mut resp),
    )
    .await
    .context("timed out waiting for HTTP transcription response")?
    .context("reading HTTP transcription response")?;
    if resp.len() > MAX_HTTP_RESPONSE_BYTES {
        bail!("HTTP transcription response exceeded 1 MiB limit");
    }
    let Some(split) = resp.windows(4).position(|w| w == b"\r\n\r\n") else {
        bail!("malformed HTTP response (missing header terminator)");
    };
    let head = std::str::from_utf8(&resp[..split]).context("invalid UTF-8 HTTP headers")?;
    let mut lines = head.lines();
    let status_line = lines
        .next()
        .ok_or_else(|| anyhow!("empty HTTP response status line"))?;
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("malformed HTTP status line: {status_line}"))?;
    let is_chunked = lines.any(|line| {
        let lower = line.to_ascii_lowercase();
        lower.starts_with("transfer-encoding:") && lower.contains("chunked")
    });
    let raw_body = &resp[split + 4..];
    let decoded_body = if is_chunked {
        decode_chunked_body(raw_body)?
    } else {
        raw_body.to_vec()
    };
    let body_text = String::from_utf8_lossy(&decoded_body);
    if !(200..300).contains(&status_code) {
        if let Ok(json) = serde_json::from_str::<serde_json::Value>(&body_text)
            && let Some(msg) = json["error"]["message"].as_str()
        {
            bail!("HTTP {status_code}: {msg}");
        }
        bail!("HTTP {status_code}: {}", body_text.trim());
    }
    let json: serde_json::Value =
        serde_json::from_str(&body_text).context("parsing transcription JSON response")?;
    Ok(json["text"].as_str().unwrap_or_default().to_string())
}

/// Best-effort session tray icon; headless/no-D-Bus sessions simply skip it.
fn spawn_tray(socket: &Path) {
    let socket = socket.to_path_buf();
    tokio::spawn(async move {
        let _ = pex_platform::tray::serve_tray_at(socket).await;
    });
}

fn tier_short(tier: HardwareTier) -> &'static str {
    match tier {
        HardwareTier::Tier0Cpu => "Tier 0",
        HardwareTier::Tier1EntryGpu => "Tier 1",
        HardwareTier::Tier2MidGpu => "Tier 2",
        HardwareTier::Tier3WorkstationGpu => "Tier 3",
    }
}

async fn wait_for_shutdown_signal() -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut term = signal(SignalKind::terminate())?;
        tokio::select! {
            res = tokio::signal::ctrl_c() => res,
            _ = term.recv() => Ok(()),
        }
    }
    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c().await
    }
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn find_in_path(binary: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(binary))
        .find(|path| is_executable_file(path))
}

/// Where an auto-started daemon's stdout/stderr go (was: discarded, making
/// a crashing daemon indistinguishable from a slow one).
fn daemon_log_path() -> PathBuf {
    PexConfig::data_dir().join("logs/daemon.log")
}

fn open_log_file(path: &Path) -> Option<std::fs::File> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path).ok()
}

/// Connect to the daemon, starting it when allowed and it is not running.
async fn ensure_daemon(socket: &Path, allow_autostart: bool) -> anyhow::Result<()> {
    if UnixStream::connect(socket).await.is_ok() {
        return Ok(());
    }
    if !allow_autostart {
        bail!(
            "cannot connect to daemon socket {}; start `pex daemon` first",
            socket.display()
        );
    }
    start_daemon(socket)?;
    wait_for_socket(socket).await
}

fn start_daemon(socket: &Path) -> anyhow::Result<()> {
    let exe = std::env::current_exe().context("locating pex executable")?;
    let mut command = ProcessCommand::new(exe);
    command
        .arg("daemon")
        .arg("--socket")
        .arg(socket)
        .stdin(Stdio::null());
    match open_log_file(&daemon_log_path()) {
        Some(log) => {
            let _ = log.try_clone().map(|err| command.stderr(err));
            command.stdout(log);
        }
        None => {
            command.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    command.spawn().context("starting pex daemon")?;
    Ok(())
}

async fn wait_for_socket(socket: &Path) -> anyhow::Result<()> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        if UnixStream::connect(socket).await.is_ok() {
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            bail!(
                "daemon socket {} did not become available within 2 seconds; check {} or run `pex daemon` in the foreground",
                socket.display(),
                daemon_log_path().display()
            );
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

fn read_stdin() -> anyhow::Result<String> {
    let mut text = String::new();
    std::io::stdin()
        .read_to_string(&mut text)
        .context("reading standard input")?;
    Ok(text)
}

async fn load_synth_chapters(
    args: Vec<String>,
    input: Option<String>,
    chapter: Option<usize>,
) -> anyhow::Result<(Option<String>, Vec<Chapter>)> {
    if let Some(target) = input {
        let doc = ingest_target(&target)
            .await
            .with_context(|| format!("ingesting {target}"))?;
        if doc.chapters.is_empty() {
            bail!("document '{target}' produced no readable content");
        }
        let chapters = if chapter.is_some() {
            let index = resolve_chapter_index(chapter, doc.chapters.len())?;
            vec![doc.chapters[index].clone()]
        } else {
            doc.chapters
        };
        return Ok((Some(doc.title), chapters));
    }
    let text = args.join(" ");
    if text.trim().is_empty() {
        bail!("provide text as arguments or use --input FILE_OR_URL");
    }
    Ok((None, vec![Chapter::new("Speech".to_string(), text)]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use pex_core::ipc::{read_json_frame, write_json_frame};
    use std::time::{SystemTime, UNIX_EPOCH};
    use tokio::net::UnixListener;

    #[test]
    fn clap_command_assertions_pass() {
        Cli::command().debug_assert();
    }

    #[test]
    fn parses_core_subcommands() {
        for args in [
            vec!["pex"],
            vec!["pex", "setup"],
            vec![
                "pex",
                "setup",
                "--model",
                "piper-en-us-lessac",
                "--no-launcher",
            ],
            vec!["pex", "daemon", "--headless-audio", "--test-synth"],
            vec!["pex", "daemon", "--no-tray"],
            vec!["pex", "serve", "--no-tray"],
            vec!["pex", "speak", "hello", "world"],
            vec!["pex", "synth", "hello", "--output", "out.wav"],
            vec!["pex", "status", "--json"],
            vec!["pex", "unload"],
            vec!["pex", "pause"],
            vec!["pex", "resume"],
            vec!["pex", "stop"],
            vec!["pex", "next"],
            vec!["pex", "prev"],
            vec!["pex", "trigger", "toggle"],
            vec!["pex", "trigger", "read-selection", "--no-ui"],
            vec!["pex", "ui"],
            vec!["pex", "ui", "--studio"],
            vec!["pex", "mcp", "--test-synth"],
            vec!["pex", "mcp", "--no-autostart"],
            vec!["pex", "serve", "--bind", "127.0.0.1:8765", "--test-synth"],
            vec!["pex", "voices", "list"],
            vec![
                "pex", "voices", "add", "Alice", "--ref", "ref.wav", "--engine", "f5-tts",
            ],
            vec!["pex", "trigger", "duck"],
            vec!["pex", "models", "setup-worker", "f5-tts"],
            vec!["pex", "models", "setup-worker", "g2p"],
            vec!["pex", "read", "article.md", "--chapter", "0", "--resume"],
            vec!["pex", "rules", "init"],
            vec!["pex", "rules", "list"],
            vec!["pex", "rules", "test", "hello", "k8s", "--app", "kitty"],
            vec!["pex", "models", "list"],
            vec!["pex", "models", "pull", "piper-en-us-lessac"],
            vec!["pex", "models", "remove", "piper-en-us-lessac"],
            vec!["pex", "doctor", "--json"],
        ] {
            assert!(Cli::try_parse_from(args).is_ok());
        }
    }

    #[test]
    fn python_worker_specs_cover_python_models_and_g2p() {
        let f5 = python_worker_spec("f5-tts").unwrap();
        assert_eq!(f5.model_id, Some("f5-tts-fp16"));
        assert_eq!(
            python_worker_spec("chatterbox").unwrap().model_id,
            Some("chatterbox-turbo")
        );
        assert_eq!(
            python_worker_spec("qwen3").unwrap().model_id,
            Some("qwen3-tts-0.6b")
        );
        let g2p = python_worker_spec("g2p").unwrap();
        assert_eq!(g2p.venv_name, "g2p-venv");
        assert_eq!(
            g2p.packages,
            vec!["misaki", "espeakng-loader", "phonemizer"]
        );
        assert_eq!(g2p.model_id, None);
        assert!(python_worker_spec("nope").is_err());
    }

    #[tokio::test]
    async fn send_request_round_trips_over_unix_socket() {
        let socket = std::env::temp_dir().join(format!(
            "pex-cli-{}-{}.sock",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let listener = UnixListener::bind(&socket).unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let request: DaemonRequest = read_json_frame(&mut stream).await.unwrap().unwrap();
            assert!(matches!(request, DaemonRequest::Status));
            write_json_frame(
                &mut stream,
                &DaemonResponse::Ok {
                    message: "round trip".into(),
                },
            )
            .await
            .unwrap();
        });
        let response = send_request(&socket, DaemonRequest::Status).await.unwrap();
        assert!(matches!(response, DaemonResponse::Ok { message } if message == "round trip"));
        server.await.unwrap();
        std::fs::remove_file(socket).unwrap();
    }

    #[test]
    fn speed_values_are_validated_at_parse_time() {
        assert!(Cli::try_parse_from(["pex", "speak", "hi", "--speed", "1.5"]).is_ok());
        assert!(Cli::try_parse_from(["pex", "speak", "hi", "--speed", "0.5"]).is_ok());
        assert!(Cli::try_parse_from(["pex", "speak", "hi", "--speed", "3.0"]).is_ok());
        for bad in ["0", "-1", "inf", "NaN", "3.1", "0.49", "fast"] {
            assert!(
                Cli::try_parse_from(["pex", "speak", "hi", "--speed", bad]).is_err(),
                "--speed {bad} must be rejected"
            );
            assert!(
                Cli::try_parse_from(["pex", "synth", "hi", "--output", "o.wav", "--speed", bad])
                    .is_err(),
                "synth --speed {bad} must be rejected"
            );
        }
        assert_eq!(parse_speed("2").unwrap(), 2.0);
        assert!(parse_speed("nan").is_err());
    }

    #[test]
    fn chapter_numbers_are_one_based_and_validated() {
        assert_eq!(resolve_chapter_index(None, 3).unwrap(), 0);
        assert_eq!(resolve_chapter_index(Some(1), 3).unwrap(), 0);
        assert_eq!(resolve_chapter_index(Some(3), 3).unwrap(), 2);
        assert!(resolve_chapter_index(Some(0), 3).is_err());
        assert!(resolve_chapter_index(Some(4), 3).is_err());
        let error = resolve_chapter_index(Some(4), 3).unwrap_err().to_string();
        assert!(error.contains("1..=3"), "{error}");
    }

    #[test]
    fn mini_player_cmdline_last_socket_wins() {
        let sock = Path::new("/run/user/1000/pex/pex.sock");
        assert!(cmdline_is_mini_player(
            &[
                "pex-ui",
                "--socket",
                "/tmp/other.sock",
                "--socket=/run/user/1000/pex/pex.sock"
            ],
            sock
        ));
        assert!(!cmdline_is_mini_player(
            &[
                "pex-ui",
                "--socket=/run/user/1000/pex/pex.sock",
                "--socket",
                "/tmp/other.sock"
            ],
            sock
        ));
    }

    #[test]
    fn detects_running_mini_player_cmdline_and_ignores_studio() {
        let sock = Path::new("/run/user/1000/pex/pex.sock");
        assert!(cmdline_is_mini_player(
            &[
                "/home/user/.local/bin/pex-ui",
                "--socket",
                "/run/user/1000/pex/pex.sock"
            ],
            sock
        ));
        assert!(!cmdline_is_mini_player(
            &[
                "/home/user/.local/bin/pex-ui",
                "--socket",
                "/run/user/1000/pex/pex.sock",
                "--studio"
            ],
            sock
        ));
        assert!(!cmdline_is_mini_player(
            &[
                "/home/user/.local/bin/pex-ui",
                "--socket",
                "/tmp/other.sock"
            ],
            sock
        ));
    }

    #[test]
    fn pick_stt_for_lang_matches_voxtype_recommendations() {
        let cpu = HardwareProfile {
            cpu_cores: 4,
            total_ram_mb: 8192,
            available_ram_mb: 4096,
            gpu_backend: pex_core::hardware::GpuBackend::None,
            total_vram_mb: None,
            free_vram_mb: None,
            unified_memory: false,
            tier: HardwareTier::Tier0Cpu,
        };
        assert_eq!(pick_stt_for_lang(Some("en"), &cpu), "moonshine-tiny-onnx");
        assert_eq!(
            pick_stt_for_lang(Some("eu"), &cpu),
            "parakeet-tdt-0.6b-v3-int8"
        );
        assert_eq!(pick_stt_for_lang(Some("cjk"), &cpu), "sensevoice-small");
        assert_eq!(pick_stt_for_lang(Some("hi"), &cpu), "dolphin-base");
        assert_eq!(
            pick_stt_for_lang(Some("max"), &cpu),
            "cohere-transcribe-q4f16"
        );
    }

    #[test]
    fn apply_config_key_validates_values_and_rejects_typos() {
        let mut cfg = PexConfig::default();
        apply_config_key(&mut cfg, "voice_mode", "push_to_talk").unwrap();
        assert_eq!(get_config_key(&cfg, "voice_mode").unwrap(), "push_to_talk");
        apply_config_key(&mut cfg, "default_stt_model", "moonshine-tiny-onnx").unwrap();
        assert_eq!(
            cfg.default_stt_model.as_deref(),
            Some("moonshine-tiny-onnx")
        );
        apply_config_key(&mut cfg, "default_stt_model", "none").unwrap();
        assert!(cfg.default_stt_model.is_none());
        assert!(apply_config_key(&mut cfg, "duck_gain", "2.5").is_err());
        assert!(apply_config_key(&mut cfg, "defualt_model", "x").is_err());
        assert!(
            apply_config_key(&mut cfg, "default_stt_model", "kokoro-82m-int8")
                .unwrap_err()
                .to_string()
                .contains("not an STT model")
        );
    }

    #[cfg(unix)]
    #[test]
    fn is_executable_file_checks_mode_bits() {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("pex-cli-exec-test-{}", std::process::id()));
        std::fs::write(&base, b"#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(!is_executable_file(&base));
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(is_executable_file(&base));
        let _ = std::fs::remove_file(&base);
    }

    #[test]
    fn latency_bench_and_m5_config_keys_work() {
        let mut cfg = PexConfig::default();
        assert_eq!(
            get_config_key(&cfg, "show_transcript_captions").unwrap(),
            "true"
        );
        assert_eq!(get_config_key(&cfg, "streaming_partials").unwrap(), "false");
        apply_config_key(&mut cfg, "show_transcript_captions", "false").unwrap();
        apply_config_key(&mut cfg, "streaming_partials", "true").unwrap();
        assert!(!cfg.show_transcript_captions);
        assert!(cfg.streaming_partials);

        let bench = run_latency_bench(&cfg, Some(1.25));
        assert_eq!(bench["echo_suppressed"], true);
        assert_eq!(bench["barge_in_triggered"], true);
        assert_eq!(bench["resampled_samples"], 16_000);
        assert!(bench["vad_frame_avg_us"].as_f64().unwrap() >= 0.0);
        assert!(bench["format_agent_reply_us"].as_f64().unwrap() >= 0.0);
        assert_eq!(bench["detect_active_app_ms"], 1.25);
    }

    #[test]
    fn phase2_config_keys_validate_and_round_trip() {
        let mut cfg = PexConfig::default();
        apply_config_key(&mut cfg, "dictation_inject_mode", "clipboard_only").unwrap();
        assert_eq!(
            get_config_key(&cfg, "dictation_inject_mode").unwrap(),
            "clipboard_only"
        );
        apply_config_key(&mut cfg, "dictation_auto_submit", "true").unwrap();
        apply_config_key(&mut cfg, "dictation_trailing_space", "false").unwrap();
        apply_config_key(&mut cfg, "dictation_restore_clipboard", "false").unwrap();
        apply_config_key(&mut cfg, "earcons_enabled", "false").unwrap();
        apply_config_key(&mut cfg, "spoken_mode", "concise").unwrap();
        apply_config_key(&mut cfg, "agent_reply_max_sentences", "5").unwrap();
        assert_eq!(get_config_key(&cfg, "spoken_mode").unwrap(), "concise");
        assert_eq!(
            get_config_key(&cfg, "agent_reply_max_sentences").unwrap(),
            "5"
        );
        assert!(apply_config_key(&mut cfg, "dictation_inject_mode", "invalid").is_err());
        assert!(apply_config_key(&mut cfg, "spoken_mode", "invalid").is_err());
    }

    #[test]
    fn parse_hook_payload_covers_agents_plain_empty_and_jsonl() {
        assert_eq!(parse_hook_payload("   "), None);
        assert_eq!(
            parse_hook_payload("plain text reply").as_deref(),
            Some("plain text reply")
        );
        assert_eq!(
            parse_hook_payload(r#"{"last_assistant_message":"Claude done."}"#).as_deref(),
            Some("Claude done.")
        );
        assert_eq!(
            parse_hook_payload(r#"{"last-assistant-message":"Codex done."}"#).as_deref(),
            Some("Codex done.")
        );
        assert_eq!(
            parse_hook_payload(r#"{"reply":"Antigravity done."}"#).as_deref(),
            Some("Antigravity done.")
        );
        assert_eq!(
            parse_hook_payload(r#"{"output":"T3 done."}"#).as_deref(),
            Some("T3 done.")
        );
        assert_eq!(parse_hook_payload(r#"{"unrelated":123}"#), None);

        let jsonl =
            std::env::temp_dir().join(format!("pex-hook-jsonl-{}.jsonl", std::process::id()));
        std::fs::write(
            &jsonl,
            concat!(
                r#"{"role":"user","content":"hi"}"#,
                "\n",
                r#"{"role":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"First reply."}]}}"#,
                "\n",
                r#"{"type":"assistant","message":{"content":[{"type":"text","text":"Final reply."}]}}"#,
                "\n"
            ),
        )
        .unwrap();
        let payload = serde_json::json!({ "transcript_path": jsonl }).to_string();
        let extracted = parse_hook_payload(&payload);
        let _ = std::fs::remove_file(&jsonl);
        assert_eq!(extracted.as_deref(), Some("Final reply."));
    }

    #[test]
    fn integration_merges_are_idempotent_and_non_destructive() {
        let cmd = "pex hook speak-reply --agent claude --stdin";
        let (first, changed1) = merge_claude_settings_json(r#"{"theme":"dark"}"#, cmd).unwrap();
        assert!(changed1);
        let parsed: serde_json::Value = serde_json::from_str(&first).unwrap();
        assert_eq!(parsed["theme"], "dark");
        let (second, changed2) = merge_claude_settings_json(&first, cmd).unwrap();
        assert!(!changed2);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&second).unwrap(),
            parsed
        );

        let (toml1, c1, note1) = merge_codex_config_toml(
            "model = \"o3\"\n\n[features]\nfoo = true\n",
            &["pex", "hook", "speak-reply", "--agent", "codex"],
        );
        assert!(c1);
        assert!(note1.is_none());
        let notify_pos = toml1.find("notify =").unwrap();
        let table_pos = toml1.find("[features]").unwrap();
        assert!(notify_pos < table_pos, "{toml1}");
        let (_toml2, c2, note2) =
            merge_codex_config_toml(&toml1, &["pex", "hook", "speak-reply", "--agent", "codex"]);
        assert!(!c2);
        assert!(note2.is_none());

        let (untouched, c3, note3) = merge_codex_config_toml(
            "notify = [\"other-tool\"]\n",
            &["pex", "hook", "speak-reply", "--agent", "codex"],
        );
        assert!(!c3);
        assert!(note3.is_some());
        assert_eq!(untouched, "notify = [\"other-tool\"]\n");
    }

    #[tokio::test]
    async fn transcribe_via_http_handles_json_chunked_and_error_responses() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let responses = [
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 21\r\n\r\n{\"text\":\"hello http\"}",
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n13\r\n{\"text\":\"chunked!\"}\r\n0\r\n\r\n",
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: 39\r\n\r\n{\"error\":{\"message\":\"empty audio body\"}}",
            ];
            for resp in responses {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let _ = stream.read(&mut buf).await.unwrap();
                stream.write_all(resp.as_bytes()).await.unwrap();
                let _ = stream.shutdown().await;
            }
        });

        let r1 = transcribe_via_http(&addr.to_string(), "audio/wav", b"RIFF")
            .await
            .unwrap();
        assert_eq!(r1, "hello http");
        let r2 = transcribe_via_http(&format!("http://{addr}"), "audio/wav", b"RIFF")
            .await
            .unwrap();
        assert_eq!(r2, "chunked!");
        let err = transcribe_via_http(&addr.to_string(), "audio/wav", b"")
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("400") && err.contains("empty audio body"),
            "{err}"
        );
        srv.await.unwrap();
    }

    #[test]
    fn codex_merge_rejects_invalid_existing_toml() {
        let (_out, changed, note) = merge_codex_config_toml(
            "model = [unterminated\n",
            &["pex", "hook", "speak-reply", "--agent", "codex"],
        );
        assert!(!changed);
        assert!(
            note.as_deref()
                .unwrap_or_default()
                .contains("TOML validation"),
            "{note:?}"
        );
    }

    #[test]
    fn wave2_config_keys_dict_and_hook_profile_prefix() {
        let mut cfg = PexConfig::default();
        apply_config_key(&mut cfg, "dictation_voice_commands", "false").unwrap();
        apply_config_key(&mut cfg, "dictation_strip_fillers", "false").unwrap();
        apply_config_key(&mut cfg, "agent_announce_prefix", "true").unwrap();
        apply_config_key(&mut cfg, "inject_offer_settle_ms", "80").unwrap();
        apply_config_key(&mut cfg, "inject_restore_settle_ms", "250").unwrap();
        apply_config_key(&mut cfg, "inject_submit_settle_ms", "90").unwrap();
        assert_eq!(
            get_config_key(&cfg, "dictation_voice_commands").unwrap(),
            "false"
        );
        assert_eq!(
            get_config_key(&cfg, "dictation_strip_fillers").unwrap(),
            "false"
        );
        assert_eq!(
            get_config_key(&cfg, "agent_announce_prefix").unwrap(),
            "true"
        );
        assert_eq!(
            get_config_key(&cfg, "inject_offer_settle_ms").unwrap(),
            "80"
        );
        assert_eq!(
            get_config_key(&cfg, "inject_restore_settle_ms").unwrap(),
            "250"
        );
        assert_eq!(
            get_config_key(&cfg, "inject_submit_settle_ms").unwrap(),
            "90"
        );
        assert!(apply_config_key(&mut cfg.clone(), "inject_offer_settle_ms", "9999").is_err());

        // Dict add/remove (case-insensitive) + empty rejection.
        assert!(
            apply_dict_command(
                &mut cfg,
                &DictCommand::Add {
                    phrase: "   ".into(),
                    replacement: "x".into(),
                }
            )
            .is_err()
        );
        apply_dict_command(
            &mut cfg,
            &DictCommand::Add {
                phrase: "Cube Control".into(),
                replacement: "kubectl".into(),
            },
        )
        .unwrap();
        assert_eq!(
            cfg.dictation_dictionary
                .get("Cube Control")
                .map(String::as_str),
            Some("kubectl")
        );
        apply_dict_command(
            &mut cfg,
            &DictCommand::Remove {
                phrase: "cube control".into(),
            },
        )
        .unwrap();
        assert!(cfg.dictation_dictionary.is_empty());

        // Hook profile + announce prefix resolution.
        cfg.agent_profiles.insert(
            "claude".into(),
            AgentProfile {
                voice: Some("bm_george".into()),
                speed: Some(1.2),
                model: Some("kokoro-82m-int8".into()),
                spoken_mode: Some(SpokenMode::Summary),
                announce_prefix: Some(true),
            },
        );
        let params = prepare_hook_speak_params(
            "Fixed the bug.\n```rust\nfn main() {}\n```",
            &cfg,
            Some("claude-code"),
            None,
            None,
        )
        .unwrap();
        assert!(
            params.text.starts_with("Claude finished:"),
            "{}",
            params.text
        );
        assert!(!params.text.contains("fn main"), "{}", params.text);
        assert_eq!(params.model_id.as_deref(), Some("kokoro-82m-int8"));
        assert_eq!(params.voice.as_deref(), Some("bm_george"));
        assert_eq!(params.speed, Some(1.2));
    }
}
