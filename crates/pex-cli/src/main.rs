use std::{
    io::Read,
    path::{Path, PathBuf},
    process::{Command as ProcessCommand, Stdio},
    time::Duration,
};

use anyhow::{Context, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};
use pex_core::{
    catalog::{EngineKind, RuntimeKind, curated_catalog, find_model, recommended_models_for_tier},
    config::PexConfig,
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
    /// Run a playback or selection action.
    Trigger {
        #[arg(value_enum)]
        action: TriggerAction,
        #[arg(long)]
        socket: Option<PathBuf>,
        #[arg(long)]
        no_ui: bool,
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
                bail!(
                    "--http ({addr}) is not yet supported by `pex transcribe`; omit --http to run local STT or POST directly to http://{addr}/v1/audio/transcriptions"
                );
            }
            run_transcribe(&path, test_synth).await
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
        } => {
            trigger(
                action,
                socket.unwrap_or_else(PexConfig::socket_path),
                !no_ui,
            )
            .await
        }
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
        Commands::Doctor { json, bench } => doctor(json, bench),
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

async fn run_transcribe(path: &Path, test_synth: bool) -> anyhow::Result<()> {
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening audio file {}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_TRANSCRIBE_WAV_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("reading audio file {}", path.display()))?;
    if bytes.len() as u64 > MAX_TRANSCRIBE_WAV_BYTES {
        bail!(
            "audio file {} exceeds the {} MiB limit",
            path.display(),
            MAX_TRANSCRIBE_WAV_BYTES / (1024 * 1024)
        );
    }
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

async fn trigger(action: TriggerAction, socket: PathBuf, show_ui: bool) -> anyhow::Result<()> {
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
        ) {
            return print_response(send_request(&socket, DaemonRequest::Interrupt).await?);
        }
        return run_listen(Some(socket), false, false).await;
    }
    if matches!(action, TriggerAction::PushToTalk) {
        ensure_daemon(&socket, true).await?;
        return run_listen(Some(socket), false, false).await;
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
        TriggerAction::ReadSelection | TriggerAction::VoiceToggle | TriggerAction::PushToTalk => {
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
    } else if desktop.contains("hyprland") {
        println!("Hyprland keybinds (~/.config/hypr/hyprland.conf):");
        println!("  bind = SUPER ALT, R, exec, pex trigger read-selection");
        println!("  bind = SUPER ALT, V, exec, pex trigger voice-toggle");
        println!("  bind = SUPER ALT, P, exec, pex trigger push-to-talk");
    } else if desktop.contains("sway") {
        println!("Sway keybinds (~/.config/sway/config):");
        println!("  bindsym $mod+Mod1+r exec pex trigger read-selection");
        println!("  bindsym $mod+Mod1+v exec pex trigger voice-toggle");
    } else if desktop.contains("river") {
        println!("River keybinds (~/.config/river/init):");
        println!("  riverctl map normal Super+Alt R spawn 'pex trigger read-selection'");
        println!("  riverctl map normal Super+Alt V spawn 'pex trigger voice-toggle'");
    } else {
        println!("Desktop shortcuts (GNOME/KDE Custom Shortcuts):");
        println!("  Read selection: pex trigger read-selection");
        println!("  Voice toggle:   pex trigger voice-toggle");
        println!("  Push-to-talk:   pex trigger push-to-talk");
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

fn run_latency_bench(config: &PexConfig) -> serde_json::Value {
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

    serde_json::json!({
        "vad_frame_avg_us": (vad_avg_us * 10.0).round() / 10.0,
        "vad_frame_p95_us": (vad_p95_us * 10.0).round() / 10.0,
        "vad_target_us": 1000,
        "resample_1s_48k_to_16k_ms": (resample_1s_ms * 100.0).round() / 100.0,
        "resampled_samples": resampled.len(),
        "echo_suppressed": echo_blocked,
        "barge_in_triggered": barge_in_triggered,
        "targets_ms": {
            "vad_hangover_default": vad_cfg.hangover_ms,
            "stt_moonshine_tiny_cpu": 500,
            "stt_parakeet_gpu": 300,
            "tts_warm_ttfa": 300,
            "barge_in_stop": 150
        }
    })
}

fn doctor(json: bool, bench: bool) -> anyhow::Result<()> {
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
    let bench_report = bench.then(|| run_latency_bench(&config));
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

        let bench = run_latency_bench(&cfg);
        assert_eq!(bench["echo_suppressed"], true);
        assert_eq!(bench["barge_in_triggered"], true);
        assert_eq!(bench["resampled_samples"], 16_000);
        assert!(bench["vad_frame_avg_us"].as_f64().unwrap() >= 0.0);
    }
}
