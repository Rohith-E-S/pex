use std::{
    io::Read,
    path::{Path, PathBuf},
    process::{Command as ProcessCommand, Stdio},
    time::Duration,
};

use anyhow::{Context, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};
use pex_core::{
    catalog::{
        EngineKind, RuntimeKind, curated_catalog, find_model, installed_models,
        recommended_models_for_tier,
    },
    config::PexConfig,
    download::{install_model, uninstall_model},
    hardware::{HardwareProfile, HardwareTier},
    ipc::{DaemonRequest, DaemonResponse, DaemonStatus, read_json_frame, write_json_frame},
    voices::{VoiceProfile, VoiceStore},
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
    /// Guided first-run setup: downloads a voice model, configures Pex, and installs the app launcher.
    Setup {
        #[arg(long)]
        model: Option<String>,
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
    /// Show detected hardware and available worker binaries.
    Doctor {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum TriggerAction {
    Toggle,
    Duck,
    Stop,
    Next,
    Prev,
    Unload,
    ReadSelection,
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
        Commands::Setup { model, no_launcher } => run_setup(model, !no_launcher).await,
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
                        result = tokio::signal::ctrl_c() => result.context("waiting for shutdown signal")?,
                    }
                }
                None => {
                    tokio::select! {
                        result = serving => result.context("serving daemon socket")?,
                        result = tokio::signal::ctrl_c() => result.context("waiting for shutdown signal")?,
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
                result = tokio::signal::ctrl_c() => result.context("waiting for shutdown signal")?,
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
            let chapter_idx = if chapter.is_some() {
                resolve_chapter_index(chapter, doc.chapters.len())?
            } else if resume {
                bookmarks
                    .get(&doc.source)
                    .map(|b| b.chapter_index)
                    .filter(|&index| index < doc.chapters.len())
                    .unwrap_or(0)
            } else {
                0
            };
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
                    start_chunk: None,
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
                sentence_index: 0,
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
            if config.default_model == model.id {
                match installed_models(&PexConfig::models_dir()).first() {
                    Some(next) => {
                        config.default_model = next.id.clone();
                        config.save_to(&PexConfig::config_path())?;
                        println!(
                            "Default model was {}, now defaulting to {}",
                            model.id, next.id
                        );
                    }
                    None => println!(
                        "Warning: {} was the default model and nothing else is installed; run `pex setup`",
                        model.id
                    ),
                }
            }
            Ok(())
        }
        Commands::Models {
            command: ModelsCommand::SetupWorker { engine },
        } => setup_python_worker(&engine),
        Commands::Doctor { json } => doctor(json),
    }
}

async fn send_simple(socket: Option<PathBuf>, request: DaemonRequest) -> anyhow::Result<()> {
    print_response(send_request(&socket.unwrap_or_else(PexConfig::socket_path), request).await?)
}

async fn send_request(socket: &Path, request: DaemonRequest) -> anyhow::Result<DaemonResponse> {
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
    write_json_frame(&mut stream, &request)
        .await
        .context("sending daemon request")?;
    read_json_frame(&mut stream)
        .await
        .context("reading daemon response")?
        .ok_or_else(|| anyhow!("daemon closed the connection without responding"))
}

fn print_response(response: DaemonResponse) -> anyhow::Result<()> {
    match response {
        DaemonResponse::Ok { message } => {
            println!("{message}");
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
        if show_ui {
            let _ = spawn_ui(&socket, Some(&chosen_model), false);
        }
        ensure_daemon(&socket, true).await?;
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
        TriggerAction::Stop => DaemonRequest::Stop,
        TriggerAction::Next => DaemonRequest::NextSentence,
        TriggerAction::Prev => DaemonRequest::PrevSentence,
        TriggerAction::Unload => DaemonRequest::UnloadModel,
        // Handled by the early return above; bail instead of unreachable!
        // so a future refactor cannot turn this into a panic.
        TriggerAction::ReadSelection => {
            bail!("read-selection is handled before transport actions")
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
        .filter(|p| p.is_file())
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
            if !reference_audio.is_file() {
                bail!("reference audio not found: {}", reference_audio.display());
            }
            let ext_ok = reference_audio
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| {
                    ["wav", "mp3", "flac", "ogg", "m4a"].contains(&e.to_ascii_lowercase().as_str())
                });
            if !ext_ok {
                bail!(
                    "reference audio must be a .wav, .mp3, .flac, .ogg, or .m4a file: {}",
                    reference_audio.display()
                );
            }
            if std::fs::metadata(&reference_audio).is_ok_and(|m| m.len() == 0) {
                bail!("reference audio is empty: {}", reference_audio.display());
            }
            let engine_kind = match engine.to_ascii_lowercase().as_str() {
                "f5-tts" | "f5" => EngineKind::F5Tts,
                "chatterbox" => EngineKind::Chatterbox,
                "qwen3" | "qwen3-tts" => EngineKind::Qwen3Tts,
                other => bail!(
                    "unsupported cloning engine '{other}' (expected f5-tts, chatterbox, qwen3-tts)"
                ),
            };
            let slug = name
                .to_ascii_lowercase()
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                .collect::<String>()
                .trim_matches('-')
                .to_string();
            if slug.is_empty() {
                bail!("voice name must contain at least one letter or digit: {name:?}");
            }
            if let Some(existing) = store.get(&slug).or_else(|| store.get(&name)) {
                bail!(
                    "a voice named '{}' already exists; remove it first (`pex voices remove {}`)",
                    existing.name,
                    existing.id
                );
            }
            if let Some(venv) = engine_venv_dir(engine_kind)
                && !venv.exists()
            {
                eprintln!(
                    "note: the {} worker is not provisioned yet; run `pex models setup-worker {}` before speaking with this voice",
                    engine_kind,
                    engine_cli_name(engine_kind)
                );
            }
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            store.upsert(VoiceProfile {
                id: slug,
                name: name.clone(),
                engine: engine_kind,
                reference_audio: reference_audio.canonicalize().unwrap_or(reference_audio),
                reference_text: transcript,
                created_unix_secs: now,
            });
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

fn engine_cli_name(engine: EngineKind) -> &'static str {
    match engine {
        EngineKind::F5Tts => "f5-tts",
        EngineKind::Chatterbox => "chatterbox",
        EngineKind::Qwen3Tts => "qwen3",
        _ => "f5-tts",
    }
}

fn engine_venv_dir(engine: EngineKind) -> Option<PathBuf> {
    match engine {
        EngineKind::F5Tts => Some(PexConfig::venvs_dir().join("f5-tts")),
        EngineKind::Chatterbox => Some(PexConfig::venvs_dir().join("chatterbox")),
        EngineKind::Qwen3Tts => Some(PexConfig::venvs_dir().join("qwen3")),
        _ => None,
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

async fn run_setup(requested_model: Option<String>, install_launcher: bool) -> anyhow::Result<()> {
    let hardware = HardwareProfile::detect();
    let model_id = requested_model.unwrap_or_else(|| match hardware.tier {
        HardwareTier::Tier0Cpu => "kokoro-82m-int8".to_string(),
        _ => "kokoro-82m-fp16".to_string(),
    });
    let spec = find_model(&model_id).ok_or_else(|| anyhow!("unknown model id: {model_id}"))?;
    println!(
        "Detected hardware: {} ({} MB free RAM)",
        hardware.tier, hardware.available_ram_mb
    );
    if spec.is_installed(&PexConfig::models_dir()) {
        println!("Model '{}' is already installed.", spec.id);
    } else {
        println!(
            "Downloading {} (model needs about {} MB RAM at runtime)...",
            spec.display_name, spec.estimated_ram_mb
        );
        install_model(&spec, &PexConfig::models_dir())
            .await
            .context("downloading voice model")?;
        println!("Installed {}.", spec.id);
    }

    // Propagate: falling back to defaults here would silently overwrite a
    // corrupt-but-recoverable config.toml with factory settings.
    let mut config = PexConfig::load_or_default()
        .context("loading existing config (fix or remove it; refusing to overwrite it)")?;
    config.default_model = spec.id.clone();
    if let Some(first_voice) = spec.voices.first() {
        config.default_voice = first_voice.clone();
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
    println!("Setup complete! Try:");
    println!("  pex speak \"Hello from Pex!\"");
    println!("  pex ui --studio");
    if omarchy_desktop() {
        println!(
            "  Omarchy keybind (~/.config/hypr/bindings.lua): o.bind(\"SUPER + ALT + R\", \"Read selection with Pex\", \"pex trigger read-selection\")"
        );
    } else {
        println!("  Bind a shortcut in your desktop settings to: pex trigger read-selection");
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
        "{:<22} {:<13} {:>8} {:>8}  {:<9} {:<8} NAME",
        "ID", "TIER", "RAM MB", "VRAM MB", "INSTALLED", "DEFAULT"
    );
    let config = PexConfig::load_or_default().unwrap_or_else(|error| {
        eprintln!("warning: could not load config ({error}); showing built-in defaults");
        PexConfig::default()
    });
    for model in curated_catalog() {
        let vram = model
            .estimated_vram_mb
            .map(|v| v.to_string())
            .unwrap_or_else(|| "—".into());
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
        println!(
            "{:<22} {:<13} {:>8} {:>8}  {:<9} {:<8} {}",
            model.id,
            tier_short(model.min_tier),
            model.estimated_ram_mb,
            vram,
            installed,
            is_default,
            model.display_name
        );
    }
}

fn doctor(json: bool) -> anyhow::Result<()> {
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
    if json {
        let report = serde_json::json!({
            "hardware": hardware,
            "unified_memory_floor_mb": config.unified_memory_floor_mb,
            "recommended_models": recommended.iter().map(|model| serde_json::json!({
                "id": model.id, "name": model.display_name, "ram_mb": model.estimated_ram_mb,
                "vram_mb": model.estimated_vram_mb
            })).collect::<Vec<_>>(),
            "worker": { "sibling": worker_sibling, "path": worker_path },
            "ui_sibling": ui_sibling,
            "wayland_display": wayland_display
        });
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("Hardware: {}", hardware.tier);
        println!("CPU cores: {}", hardware.cpu_cores);
        println!(
            "RAM: {} MB total, {} MB available",
            hardware.total_ram_mb, hardware.available_ram_mb
        );
        println!(
            "GPU: {}, VRAM: {}",
            hardware.gpu_backend,
            hardware
                .total_vram_mb
                .map(|v| format!("{v} MB"))
                .unwrap_or_else(|| "unknown".into())
        );
        println!(
            "Unified memory floor: {} MB",
            config.unified_memory_floor_mb
        );
        println!("Recommended models:");
        if recommended.is_empty() {
            println!("  (none fit the current free memory)");
        }
        for model in recommended {
            println!("  {} ({})", model.id, model.display_name);
        }
        println!(
            "Python sidecars (uv): {}",
            if uv_available {
                "available"
            } else {
                "not found"
            }
        );
        println!(
            "Worker sibling: {}",
            worker_sibling
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found".into())
        );
        println!(
            "Worker on PATH: {}",
            worker_path
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found".into())
        );
        println!(
            "UI sibling: {}",
            ui_sibling
                .as_deref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "not found".into())
        );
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

fn find_in_path(binary: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(binary))
        .find(|path| path.is_file())
}

/// Where an auto-started daemon's stdout/stderr go (was: discarded, making
/// a crashing daemon indistinguishable from a slow one).
fn daemon_log_path() -> PathBuf {
    PexConfig::data_dir().join("logs/daemon.log")
}

fn open_log_file(path: &Path) -> Option<std::fs::File> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok()?;
    }
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()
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
    fn desktop_exec_token_quotes_only_when_needed() {
        use pex_core::desktop::desktop_exec_token;
        assert_eq!(desktop_exec_token("/usr/bin/pex"), "/usr/bin/pex");
        assert_eq!(desktop_exec_token("/home/a b/pex"), "\"/home/a b/pex\"");
        assert_eq!(desktop_exec_token("/home/$x/pex"), "\"/home/\\$x/pex\"");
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
}
