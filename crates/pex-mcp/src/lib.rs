use std::{
    path::{Path, PathBuf},
    process::{Command as ProcessCommand, Stdio},
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, anyhow};
use pex_core::{
    catalog::{curated_catalog, find_model},
    config::{AgentProfile, DictationInjectMode, PexConfig, SpokenMode, default_agent_label},
    hardware::HardwareProfile,
    ipc::{DaemonRequest, DaemonResponse, read_json_frame, write_json_frame},
    voices::VoiceStore,
};
use pex_daemon::{PexDaemon, format_agent_reply_with_prefix};
use serde_json::{Value, json};
use std::str::FromStr;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::UnixStream,
    sync::Semaphore,
    time::{Instant, sleep, timeout},
};

const SPEAK_POLL_INTERVAL: Duration = Duration::from_millis(200);
/// How long enqueue/coalesce wait for current speech to finish before giving up.
const ENQUEUE_WAIT: Duration = Duration::from_secs(30);
/// A daemon that accepts a connection but never replies must not hang a
/// tool call forever.
const DAEMON_CALL_TIMEOUT: Duration = Duration::from_secs(30);
/// Cap on one JSON-RPC line from stdin; an unbounded line would OOM before
/// it ever reached JSON parsing.
const MAX_LINE_BYTES: u64 = 16 * 1024 * 1024;
/// Cap on how long enqueue/coalesce may wait for current speech to finish.
const MAX_WAIT_SECS: u64 = 600;
/// Cap on concurrent offline `synthesize_file` worker processes.
const MAX_CONCURRENT_FILE_SYNTH: usize = 4;
/// How long to wait for a freshly auto-started daemon to bind its socket.
const DAEMON_START_TIMEOUT: Duration = Duration::from_secs(5);

/// Protocol revisions this server understands. MCP clients send the revision
/// they support in `initialize`; echo it back when supported so newer clients
/// keep their framing conventions.
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];
const DEFAULT_PROTOCOL_VERSION: &str = "2025-06-18";

const TOOL_NAMES: &[&str] = &[
    "speak",
    "speak_summary",
    "stop_speaking",
    "interrupt",
    "pause_speaking",
    "resume_speaking",
    "duck_for_dictation",
    "unduck",
    "set_speed",
    "get_status",
    "list_voices",
    "list_models",
    "listen",
    "dictate",
    "converse",
    "synthesize_file",
];

const INSTRUCTIONS: &str = "Pex is a local-first TTS + STT voice daemon. Use speak or converse \
to speak aloud (interrupt stops current speech and enters listening mode; duck_for_dictation / \
unduck smoothly lower and restore gain), stop_speaking to cancel, set_speed to adjust rate, \
list_models to inspect TTS/STT/VAD models, list_voices to discover voices, listen to capture \
a local voice turn, and synthesize_file to render text to a WAV file. All audio stays on this \
machine.";

/// Model preferred for `speak_summary` when it is installed on disk.
const SUMMARY_MODEL: &str = "kokoro-82m-int8";

fn choose_summary_model(int8_installed: bool, configured_default: &str) -> String {
    if int8_installed {
        SUMMARY_MODEL.to_owned()
    } else {
        configured_default.to_owned()
    }
}

fn summary_model_id(configured_default: &str) -> String {
    let installed =
        find_model(SUMMARY_MODEL).is_some_and(|model| model.is_installed(&PexConfig::models_dir()));
    choose_summary_model(installed, configured_default)
}

/// Newline-delimited JSON-RPC MCP frontend for the Pex daemon.
pub struct McpServer {
    socket_path: PathBuf,
    test_synth: bool,
    /// Executable to spawn as `daemon` when the socket is not answering.
    /// `None` keeps the server a pure client (useful for tests and embedding).
    autostart_exe: Option<PathBuf>,
    /// Limits concurrent offline `synthesize_file` calls so clients cannot
    /// spawn unbounded worker processes while keeping control tools responsive.
    synth_limit: Arc<Semaphore>,
}

impl McpServer {
    pub fn new(socket_path: PathBuf, test_synth: bool) -> Self {
        Self {
            socket_path,
            test_synth,
            autostart_exe: None,
            synth_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_FILE_SYNTH)),
        }
    }

    /// Start the daemon automatically from this executable when a tool call
    /// finds no daemon listening. Matches the CLI's autostart behavior.
    pub fn with_daemon_autostart(mut self, exe: PathBuf) -> Self {
        self.autostart_exe = Some(exe);
        self
    }

    /// Handle one JSON-RPC request. Notifications have no response.
    pub async fn handle_line(&self, line: &str) -> Option<String> {
        let request: Value = match serde_json::from_str(line) {
            Ok(value) => value,
            Err(error) => return Some(rpc_error(Value::Null, -32700, error.to_string())),
        };
        if !request.is_object() {
            return Some(rpc_error(
                Value::Null,
                -32600,
                "Invalid Request: expected a JSON object",
            ));
        }
        let id = request.get("id").cloned();
        if let Some(ref raw_id) = id
            && !matches!(raw_id, Value::String(_) | Value::Number(_) | Value::Null)
        {
            return Some(rpc_error(
                Value::Null,
                -32600,
                "Invalid Request: id must be a string, number, or null",
            ));
        }
        if request.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(rpc_error(
                id.unwrap_or(Value::Null),
                -32600,
                "Invalid Request: jsonrpc must be \"2.0\"",
            ));
        }
        let Some(method) = request.get("method").and_then(Value::as_str) else {
            return Some(rpc_error(
                id.unwrap_or(Value::Null),
                -32600,
                "Invalid Request: missing method",
            ));
        };
        if method == "notifications/initialized" || method == "notifications/cancelled" {
            return None;
        }
        // Other notifications also must not receive JSON-RPC responses.
        let id = id?;
        let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
        let result: anyhow::Result<Value> = match method {
            "initialize" => {
                let requested = params.get("protocolVersion").and_then(Value::as_str);
                let version = requested
                    .filter(|version| SUPPORTED_PROTOCOL_VERSIONS.contains(version))
                    .unwrap_or(DEFAULT_PROTOCOL_VERSION);
                Ok(json!({
                    "protocolVersion": version,
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "pex-mcp", "version": env!("CARGO_PKG_VERSION") },
                    "instructions": INSTRUCTIONS,
                }))
            }
            "ping" => Ok(json!({})),
            "tools/list" => Ok(tools_list()),
            "tools/call" => {
                let Some(name) = params.get("name").and_then(Value::as_str) else {
                    return Some(rpc_error(id, -32602, "Invalid params: missing tool name"));
                };
                if !TOOL_NAMES.contains(&name) {
                    return Some(rpc_error(
                        id,
                        -32602,
                        format!(
                            "Unknown tool: {name}. Available tools: {}",
                            TOOL_NAMES.join(", ")
                        ),
                    ));
                }
                let arguments = match params.get("arguments") {
                    None | Some(Value::Null) => json!({}),
                    Some(value) if value.is_object() => value.clone(),
                    Some(_) => {
                        return Some(rpc_error(
                            id,
                            -32602,
                            "Invalid params: arguments must be an object",
                        ));
                    }
                };
                match self.call_tool(name, &arguments).await {
                    Ok(value) => Ok(tool_result(value, false)),
                    Err(error) => Ok(tool_result(json!({"error": error.to_string()}), true)),
                }
            }
            _ => return Some(rpc_error(id, -32601, format!("Method not found: {method}"))),
        };
        Some(match result {
            Ok(value) => rpc_result(id, value),
            Err(error) => rpc_error(id, -32603, error.to_string()),
        })
    }

    /// Read JSON-RPC lines from stdin and write responses to stdout.
    /// Lines are capped at [`MAX_LINE_BYTES`]; an oversized line is drained
    /// to its newline and answered with a parse-class error, keeping the
    /// stream synchronized for the next request. Invalid UTF-8 is answered
    /// with a parse error instead of terminating the server.
    pub async fn serve_stdio(&self) -> anyhow::Result<()> {
        let mut reader = BufReader::new(tokio::io::stdin());
        let mut stdout = tokio::io::stdout();
        self.serve_stream(&mut reader, &mut stdout).await
    }

    async fn serve_stream<R, W>(
        &self,
        reader: &mut BufReader<R>,
        stdout: &mut W,
    ) -> anyhow::Result<()>
    where
        R: tokio::io::AsyncRead + Unpin,
        W: tokio::io::AsyncWrite + Unpin,
    {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(64);
        let mut tasks = tokio::task::JoinSet::new();
        let mut eof = false;
        let mut bytes = Vec::new();
        loop {
            if eof && tasks.is_empty() && rx.is_empty() {
                break;
            }
            if eof {
                tokio::select! {
                    Some(line) = rx.recv() => {
                        write_line(stdout, &line).await?;
                    }
                    Some(res) = tasks.join_next() => {
                        if let Err(err) = res {
                            eprintln!("pex-mcp: request task panicked: {err}");
                        }
                    }
                }
                continue;
            }
            let remaining = MAX_LINE_BYTES.saturating_sub(bytes.len() as u64);
            let mut limited = (&mut *reader).take(remaining);
            tokio::select! {
                Some(line) = rx.recv() => {
                    write_line(stdout, &line).await?;
                    continue;
                }
                Some(res) = tasks.join_next(), if !tasks.is_empty() => {
                    if let Err(err) = res {
                        eprintln!("pex-mcp: request task panicked: {err}");
                    }
                    continue;
                }
                read_res = limited.read_until(b'\n', &mut bytes) => {
                    let read = read_res?;
                    if read == 0 && bytes.is_empty() {
                        eof = true;
                        continue;
                    }
                    if read == 0 {
                        // Flush final line without trailing newline on EOF.
                        eof = true;
                    }
                }
            }
            let oversized = bytes.len() as u64 >= MAX_LINE_BYTES && !bytes.ends_with(b"\n");
            if oversized {
                bytes.clear();
                let mut sink = Vec::new();
                loop {
                    sink.clear();
                    let n = reader.take(64 * 1024).read_until(b'\n', &mut sink).await?;
                    if n == 0 || sink.ends_with(b"\n") {
                        break;
                    }
                }
                write_line(
                    stdout,
                    &rpc_error(Value::Null, -32700, "request line too large"),
                )
                .await?;
                continue;
            }
            let line_bytes = std::mem::take(&mut bytes);
            let line = match std::str::from_utf8(&line_bytes) {
                Ok(line) => line.to_owned(),
                Err(_) => {
                    write_line(
                        stdout,
                        &rpc_error(Value::Null, -32700, "request is not valid UTF-8"),
                    )
                    .await?;
                    continue;
                }
            };
            if line.trim().is_empty() {
                continue;
            }
            let worker = McpServer {
                socket_path: self.socket_path.clone(),
                test_synth: self.test_synth,
                autostart_exe: self.autostart_exe.clone(),
                synth_limit: Arc::clone(&self.synth_limit),
            };
            let tx_clone = tx.clone();
            tasks.spawn(async move {
                if let Some(response) = worker.handle_line(&line).await {
                    let _ = tx_clone.send(response).await;
                }
            });
        }
        Ok(())
    }

    async fn call_tool(&self, name: &str, args: &Value) -> anyhow::Result<Value> {
        match name {
            "speak" | "speak_summary" => {
                let allowed: &[&str] = if name == "speak" {
                    &[
                        "text",
                        "mode",
                        "model_id",
                        "voice",
                        "speed",
                        "wait_seconds",
                        "spoken_mode",
                        "agent",
                        "announce_prefix",
                    ]
                } else {
                    &[
                        "summary",
                        "source",
                        "model_id",
                        "voice",
                        "speed",
                        "wait_seconds",
                    ]
                };
                reject_unknown_args(args, name, allowed)?;
                let raw_text =
                    required_string(args, if name == "speak" { "text" } else { "summary" })?;
                let agent_opt = if name == "speak" {
                    optional_string(args, "agent")?
                } else {
                    None
                };
                let cfg_opt = if name == "speak" || name == "speak_summary" {
                    if name == "speak_summary" {
                        Some(
                            PexConfig::load_or_default()
                                .context("loading Pex config for speak_summary")?,
                        )
                    } else if agent_opt.is_some()
                        || args.get("spoken_mode").is_some()
                        || args.get("announce_prefix").is_some()
                    {
                        PexConfig::load_or_default().ok()
                    } else {
                        None
                    }
                } else {
                    None
                };
                let profile = if name == "speak" {
                    cfg_opt
                        .as_ref()
                        .and_then(|cfg| resolve_agent_profile(cfg, agent_opt))
                } else {
                    None
                };
                let explicit_spoken = if name == "speak" {
                    optional_spoken_mode(args)?
                } else {
                    None
                };
                let explicit_prefix = if name == "speak" {
                    optional_bool(args, "announce_prefix")?
                } else {
                    None
                };
                let spoken_mode = explicit_spoken.or_else(|| profile.and_then(|p| p.spoken_mode));
                let announce = explicit_prefix
                    .or_else(|| profile.and_then(|p| p.announce_prefix))
                    .or_else(|| {
                        if agent_opt.is_some() {
                            cfg_opt.as_ref().map(|c| c.agent_announce_prefix)
                        } else {
                            None
                        }
                    })
                    .unwrap_or(false);
                let text = match spoken_mode {
                    Some(sm) => {
                        let max_sentences = cfg_opt
                            .as_ref()
                            .map(|c| c.agent_reply_max_sentences)
                            .unwrap_or(3);
                        let prefix = announce.then(|| {
                            format!(
                                "{} finished",
                                default_agent_label(agent_opt.unwrap_or("agent"))
                            )
                        });
                        format_agent_reply_with_prefix(
                            raw_text,
                            sm,
                            max_sentences,
                            prefix.as_deref(),
                        )
                    }
                    None if announce => {
                        let prefix = format!(
                            "{} finished",
                            default_agent_label(agent_opt.unwrap_or("agent"))
                        );
                        prepend_prefix_if_missing(raw_text, &prefix)
                    }
                    None => raw_text.to_owned(),
                };
                let mode = if name == "speak_summary" {
                    "coalesce"
                } else {
                    optional_string(args, "mode")?.unwrap_or("interrupt")
                };
                if !matches!(mode, "enqueue" | "interrupt" | "coalesce") {
                    anyhow::bail!("mode must be enqueue, interrupt, or coalesce");
                }
                let model_id = optional_string(args, "model_id")?
                    .map(str::to_owned)
                    .or_else(|| profile.and_then(|p| p.model.clone()));
                let voice = optional_string(args, "voice")?
                    .map(str::to_owned)
                    .or_else(|| profile.and_then(|p| p.voice.clone()));
                let speed = optional_speed(args)?.or_else(|| profile.and_then(|p| p.speed));
                let wait_seconds = optional_wait_seconds(args)?;
                if !matches!(mode, "enqueue" | "coalesce") && wait_seconds.is_some() {
                    anyhow::bail!(
                        "wait_seconds is only valid with mode \"enqueue\" or \"coalesce\""
                    );
                }
                // Config is only needed to pick the summary model; load it
                // lazily there and surface corruption instead of silently
                // substituting every default.
                let summary_model = if name == "speak_summary" {
                    let cfg = cfg_opt
                        .as_ref()
                        .context("loading Pex config for speak_summary")?;
                    Some(summary_model_id(&cfg.default_model))
                } else {
                    None
                };
                let source = if name == "speak_summary" {
                    optional_string(args, "source")?.map(str::to_owned)
                } else {
                    agent_opt.map(str::to_owned)
                };
                let request = DaemonRequest::Speak {
                    text,
                    model_id: model_id.or(summary_model),
                    voice,
                    speed,
                    app_id: source,
                    coalesce: mode == "coalesce",
                    start_chunk: None,
                };
                // `enqueue` waits for idle (erroring if still busy); `coalesce`
                // currently behaves the same — it queues after current speech —
                // while still sending coalesce=true to the daemon.
                if matches!(mode, "enqueue" | "coalesce") {
                    let wait = wait_seconds
                        .map(Duration::from_secs_f64)
                        .unwrap_or(ENQUEUE_WAIT);
                    self.wait_until_idle(wait).await?;
                }
                daemon_response_json(self.daemon_call(request).await?)
            }
            "stop_speaking" => {
                reject_unknown_args(args, name, &[])?;
                daemon_response_json(self.daemon_call(DaemonRequest::Stop).await?)
            }
            "interrupt" => {
                reject_unknown_args(args, name, &[])?;
                daemon_response_json(self.daemon_call(DaemonRequest::Interrupt).await?)
            }
            "pause_speaking" => {
                reject_unknown_args(args, name, &[])?;
                daemon_response_json(self.daemon_call(DaemonRequest::Pause).await?)
            }
            "resume_speaking" => {
                reject_unknown_args(args, name, &[])?;
                daemon_response_json(self.daemon_call(DaemonRequest::Resume).await?)
            }
            "duck_for_dictation" => {
                reject_unknown_args(args, name, &[])?;
                daemon_response_json(self.daemon_call(DaemonRequest::Duck).await?)
            }
            "unduck" => {
                reject_unknown_args(args, name, &[])?;
                daemon_response_json(self.daemon_call(DaemonRequest::Unduck).await?)
            }
            "set_speed" => {
                reject_unknown_args(args, name, &["speed"])?;
                let speed = optional_speed(args)?
                    .ok_or_else(|| anyhow!("missing required argument: speed"))?;
                daemon_response_json(self.daemon_call(DaemonRequest::SetSpeed { speed }).await?)
            }
            "get_status" => {
                reject_unknown_args(args, name, &[])?;
                let response = self.daemon_call(DaemonRequest::Status).await?;
                match response {
                    DaemonResponse::Status(status) => Ok(serde_json::to_value(status)?),
                    other => anyhow::bail!("daemon returned unexpected status response: {other:?}"),
                }
            }
            "list_voices" => {
                reject_unknown_args(args, name, &[])?;
                let custom = VoiceStore::load_or_default()?.voices;
                let curated: Vec<Value> = curated_catalog()
                    .into_iter()
                    .filter(|model| model.kind == pex_core::catalog::ModelKind::Tts)
                    .map(|model| json!({"model_id": model.id, "display_name": model.display_name, "voices": model.voices}))
                    .collect();
                Ok(json!({"curated": curated, "cloned": custom}))
            }
            "list_models" => {
                reject_unknown_args(args, name, &[])?;
                let root = PexConfig::models_dir();
                let models: Vec<Value> = curated_catalog()
                    .into_iter()
                    .map(|model| {
                        let installed = model.is_installed(&root);
                        json!({
                            "id": model.id,
                            "display_name": model.display_name,
                            "kind": model.kind,
                            "runtime": model.runtime,
                            "installed": installed,
                            "estimated_ram_mb": model.estimated_ram_mb,
                            "sample_rate": model.sample_rate,
                            "voices": model.voices,
                        })
                    })
                    .collect();
                Ok(json!({"models": models}))
            }
            "listen" => {
                reject_unknown_args(args, name, &["max_seconds"])?;
                let timeout_ms = match args.get("max_seconds") {
                    None | Some(Value::Null) => 20_000u64,
                    Some(v) => {
                        let secs = v
                            .as_f64()
                            .ok_or_else(|| anyhow!("max_seconds must be a number"))?;
                        if !secs.is_finite() || !(1.0..=120.0).contains(&secs) {
                            anyhow::bail!("max_seconds must be between 1 and 120");
                        }
                        (secs * 1000.0).round() as u64
                    }
                };
                if self.test_synth {
                    let _ = self
                        .daemon_call(DaemonRequest::SetVoiceState {
                            state: pex_core::ipc::VoiceSessionState::Listening,
                            mic_rms: None,
                        })
                        .await;
                    let _ = self
                        .daemon_call(DaemonRequest::SetVoiceState {
                            state: pex_core::ipc::VoiceSessionState::Idle,
                            mic_rms: Some(0.0),
                        })
                        .await;
                    return Ok(json!({
                        "text": "test voice turn transcript",
                        "language": "en",
                        "mode": "test_synth",
                    }));
                }
                let root = PexConfig::models_dir();
                let stt = pex_core::catalog::installed_models_of_kind(
                    &root,
                    pex_core::catalog::ModelKind::Stt,
                );
                if stt.is_empty() {
                    anyhow::bail!(
                        "no local STT model installed; run `pex models pull moonshine-tiny-onnx` or use `pex mcp --test-synth` for synthetic loop tests"
                    );
                }
                let call_limit = Duration::from_millis(timeout_ms) + DAEMON_CALL_TIMEOUT;
                daemon_response_json(
                    self.daemon_call_with_timeout(
                        DaemonRequest::Listen {
                            timeout_ms: Some(timeout_ms),
                            language: None,
                        },
                        call_limit,
                    )
                    .await?,
                )
            }
            "dictate" => {
                reject_unknown_args(args, name, &["max_seconds", "submit", "inject_mode"])?;
                let timeout_ms = optional_max_seconds_ms(args, 20_000)?;
                let submit = optional_bool(args, "submit")?;
                let inject_mode = optional_inject_mode(args)?;
                let call_limit = Duration::from_millis(timeout_ms) + DAEMON_CALL_TIMEOUT;
                daemon_response_json(
                    self.daemon_call_with_timeout(
                        DaemonRequest::Dictate {
                            timeout_ms: Some(timeout_ms),
                            language: None,
                            submit,
                            inject_mode,
                            trailing_space: None,
                            app_id: None,
                        },
                        call_limit,
                    )
                    .await?,
                )
            }
            "converse" => {
                reject_unknown_args(
                    args,
                    name,
                    &[
                        "text",
                        "model_id",
                        "voice",
                        "speed",
                        "spoken_mode",
                        "agent",
                        "announce_prefix",
                    ],
                )?;
                let raw_text = required_string(args, "text")?;
                let agent_opt = optional_string(args, "agent")?;
                let cfg_opt = PexConfig::load_or_default().ok();
                let profile = cfg_opt
                    .as_ref()
                    .and_then(|cfg| resolve_agent_profile(cfg, agent_opt));
                let spoken_mode =
                    optional_spoken_mode(args)?.or_else(|| profile.and_then(|p| p.spoken_mode));
                let announce = optional_bool(args, "announce_prefix")?
                    .or_else(|| profile.and_then(|p| p.announce_prefix))
                    .or_else(|| {
                        if agent_opt.is_some() {
                            cfg_opt.as_ref().map(|c| c.agent_announce_prefix)
                        } else {
                            None
                        }
                    })
                    .unwrap_or(false);
                let text = match spoken_mode {
                    Some(sm) => {
                        let max_sentences = cfg_opt
                            .as_ref()
                            .map(|c| c.agent_reply_max_sentences)
                            .unwrap_or(3);
                        let prefix = announce.then(|| {
                            format!(
                                "{} finished",
                                default_agent_label(agent_opt.unwrap_or("agent"))
                            )
                        });
                        format_agent_reply_with_prefix(
                            raw_text,
                            sm,
                            max_sentences,
                            prefix.as_deref(),
                        )
                    }
                    None if announce => {
                        let prefix = format!(
                            "{} finished",
                            default_agent_label(agent_opt.unwrap_or("agent"))
                        );
                        prepend_prefix_if_missing(raw_text, &prefix)
                    }
                    None => raw_text.to_owned(),
                };
                let model_id = optional_string(args, "model_id")?
                    .map(str::to_owned)
                    .or_else(|| profile.and_then(|p| p.model.clone()));
                let voice = optional_string(args, "voice")?
                    .map(str::to_owned)
                    .or_else(|| profile.and_then(|p| p.voice.clone()));
                let speed = optional_speed(args)?.or_else(|| profile.and_then(|p| p.speed));
                let agent = agent_opt
                    .map(str::to_owned)
                    .unwrap_or_else(|| "pex-mcp".into());
                let _ = self
                    .daemon_call(DaemonRequest::SetVoiceState {
                        state: pex_core::ipc::VoiceSessionState::Speaking,
                        mic_rms: None,
                    })
                    .await;
                let spoken = match self
                    .daemon_call(DaemonRequest::Speak {
                        text,
                        model_id,
                        voice,
                        speed,
                        app_id: Some(agent),
                        coalesce: false,
                        start_chunk: None,
                    })
                    .await
                    .and_then(daemon_response_json)
                {
                    Ok(reply) => reply,
                    Err(err) => {
                        let _ = self
                            .daemon_call(DaemonRequest::SetVoiceState {
                                state: pex_core::ipc::VoiceSessionState::Idle,
                                mic_rms: Some(0.0),
                            })
                            .await;
                        return Err(err);
                    }
                };
                let _ = self
                    .daemon_call(DaemonRequest::SetVoiceState {
                        state: pex_core::ipc::VoiceSessionState::Listening,
                        mic_rms: None,
                    })
                    .await;
                Ok(json!({
                    "spoken": spoken,
                    "voice_state": "listening",
                }))
            }
            "synthesize_file" => self.synthesize_file(args).await,
            _ => anyhow::bail!("unknown tool: {name}"),
        }
    }

    async fn wait_until_idle(&self, wait: Duration) -> anyhow::Result<()> {
        let deadline = Instant::now() + wait;
        let mut first = true;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if !first && remaining.is_zero() {
                anyhow::bail!("{}", busy_message(wait));
            }
            // With wait=0 still probe once so "busy" is an actual answer,
            // not an assumption.
            let probe_timeout = if first && remaining.is_zero() {
                DAEMON_CALL_TIMEOUT
            } else {
                remaining.min(DAEMON_CALL_TIMEOUT)
            };
            first = false;
            let status = match self
                .daemon_call_with_timeout(DaemonRequest::Status, probe_timeout)
                .await
            {
                Ok(status) => status,
                Err(_) if Instant::now() >= deadline && !wait.is_zero() => {
                    anyhow::bail!("{}", busy_message(wait));
                }
                Err(error) => {
                    return Err(error).context("checking daemon status while waiting for idle");
                }
            };
            let busy = match status {
                // Treat any active phase or non-idle playback state as busy so a
                // second speaker never overlaps capturing/loading/synthesizing.
                DaemonResponse::Status(status) => {
                    let phase_idle = matches!(
                        status.phase,
                        pex_core::ipc::DaemonPhase::Idle | pex_core::ipc::DaemonPhase::Error(_)
                    );
                    !phase_idle || !status.playback_state.eq_ignore_ascii_case("idle")
                }
                other => anyhow::bail!("daemon returned unexpected status response: {other:?}"),
            };
            if !busy {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                anyhow::bail!("{}", busy_message(wait));
            }
            sleep(SPEAK_POLL_INTERVAL.min(deadline.saturating_duration_since(now))).await;
        }
    }

    async fn synthesize_file(&self, args: &Value) -> anyhow::Result<Value> {
        reject_unknown_args(
            args,
            "synthesize_file",
            &[
                "text",
                "output_path",
                "model_id",
                "voice",
                "speed",
                "overwrite",
            ],
        )?;
        let text = required_string(args, "text")?;
        let output_path = expand_tilde(required_string(args, "output_path")?);
        let model_id = optional_string(args, "model_id")?.map(str::to_owned);
        let voice = optional_string(args, "voice")?.map(str::to_owned);
        let speed = optional_speed(args)?;
        // Refuse to clobber an existing file unless the caller explicitly
        // opts in with overwrite=true; an MCP client must not be able to
        // truncate arbitrary files via a synthesized path.
        let overwrite = optional_bool(args, "overwrite")?.unwrap_or(false);
        if output_path.is_dir() {
            anyhow::bail!(
                "output_path {} is a directory; pass a file path",
                output_path.display()
            );
        }
        // Use symlink_metadata so a dangling symlink cannot bypass !overwrite.
        if std::fs::symlink_metadata(&output_path).is_ok() && !overwrite {
            anyhow::bail!(
                "output_path {} already exists; pass overwrite=true to replace it",
                output_path.display()
            );
        }
        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
            && !parent.is_dir()
        {
            anyhow::bail!(
                "output directory {} does not exist; create it first",
                parent.display()
            );
        }
        let Ok(_permit) = self.synth_limit.clone().try_acquire_owned() else {
            anyhow::bail!("too many concurrent synthesize_file requests; try again shortly");
        };
        // Test-synth mode is a server-side setting only: a tool caller must
        // not be able to bypass real synthesis by passing test_synth=true.
        let daemon = PexDaemon::new(
            PexConfig::load_or_default().context("loading Pex config")?,
            HardwareProfile::detect(),
            true,
            self.test_synth,
        );
        let synth_result = daemon
            .synthesize_to_wav(text, model_id, voice, speed, &output_path)
            .await;
        // Synthesis leases may leave the worker resident until the idle timeout.
        // Force an unload before returning from this one-shot operation.
        let unload_result = daemon.handle_request(DaemonRequest::UnloadModel).await;
        synth_result.context("file synthesis failed")?;
        if let DaemonResponse::Error { message } = unload_result {
            anyhow::bail!("file was synthesized but model unload failed: {message}");
        }
        Ok(json!({"output_path": output_path, "message": "audio synthesized"}))
    }

    async fn daemon_call(&self, request: DaemonRequest) -> anyhow::Result<DaemonResponse> {
        self.daemon_call_with_timeout(request, DAEMON_CALL_TIMEOUT)
            .await
    }

    async fn daemon_call_with_timeout(
        &self,
        request: DaemonRequest,
        limit: Duration,
    ) -> anyhow::Result<DaemonResponse> {
        let exchange = async {
            let mut socket = self.connect_daemon().await?;
            write_json_frame(&mut socket, &request).await?;
            read_json_frame(&mut socket)
                .await?
                .ok_or_else(|| anyhow!("daemon closed the connection without a response"))
        };
        timeout(limit, exchange)
            .await
            .context("timed out waiting for the Pex daemon")?
    }

    async fn connect_daemon(&self) -> anyhow::Result<UnixStream> {
        match UnixStream::connect(&self.socket_path).await {
            Ok(stream) => Ok(stream),
            Err(first) if daemon_unavailable(&first) => {
                if let Some(exe) = self.autostart_exe.clone() {
                    self.start_daemon(&exe).await?;
                    UnixStream::connect(&self.socket_path)
                        .await
                        .with_context(|| {
                            format!(
                                "connecting to auto-started Pex daemon at {}",
                                self.socket_path.display()
                            )
                        })
                } else {
                    anyhow::bail!(
                        "Pex daemon is not running at {} ({first}). Start it with `pex daemon`, or run `pex mcp` without --no-autostart.",
                        self.socket_path.display()
                    )
                }
            }
            Err(error) => Err(error).with_context(|| {
                format!("connecting to Pex daemon at {}", self.socket_path.display())
            }),
        }
    }

    async fn start_daemon(&self, exe: &Path) -> anyhow::Result<()> {
        let log_path = PexConfig::data_dir().join("logs/daemon.log");
        let mut command = ProcessCommand::new(exe);
        command
            .arg("daemon")
            .arg("--no-tray")
            .arg("--socket")
            .arg(&self.socket_path)
            .stdin(Stdio::null());
        if self.test_synth {
            command.arg("--test-synth");
        }
        if let Some(log) = open_log_file(&log_path) {
            if let Ok(stderr) = log.try_clone() {
                command.stdout(log);
                command.stderr(stderr);
            } else {
                command.stdout(log);
            }
        } else {
            command.stdout(Stdio::null()).stderr(Stdio::null());
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        command
            .spawn()
            .with_context(|| format!("starting Pex daemon with {}", exe.display()))?;
        let deadline = Instant::now() + DAEMON_START_TIMEOUT;
        loop {
            if UnixStream::connect(&self.socket_path).await.is_ok() {
                return Ok(());
            }
            if Instant::now() >= deadline {
                anyhow::bail!(
                    "Pex daemon did not start within {}s (socket {}); check {} or run `pex daemon` in the foreground",
                    DAEMON_START_TIMEOUT.as_secs(),
                    self.socket_path.display(),
                    log_path.display()
                );
            }
            sleep(Duration::from_millis(50)).await;
        }
    }
}

fn daemon_unavailable(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::NotFound | std::io::ErrorKind::ConnectionRefused
    )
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

fn busy_message(wait: Duration) -> String {
    format!(
        "daemon busy: current speech did not finish within {}s; use mode \"interrupt\" to interrupt it, or call stop_speaking first",
        wait.as_secs_f64()
    )
}

async fn write_line<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    line: &str,
) -> std::io::Result<()> {
    writer.write_all(line.as_bytes()).await?;
    writer.write_all(b"\n").await?;
    writer.flush().await
}

/// Validate an optional `speed` argument at the MCP boundary (matching the
/// daemon's 0.5–3.0 clamp range) instead of silently reinterpreting it.
fn optional_speed(args: &Value) -> anyhow::Result<Option<f32>> {
    match args.get("speed") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let speed = value
                .as_f64()
                .ok_or_else(|| anyhow!("speed must be a number"))?;
            if !(0.5..=3.0).contains(&speed) {
                anyhow::bail!("speed must be between 0.5 and 3.0");
            }
            Ok(Some(speed as f32))
        }
    }
}

fn optional_wait_seconds(args: &Value) -> anyhow::Result<Option<f64>> {
    match args.get("wait_seconds") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let secs = value
                .as_f64()
                .ok_or_else(|| anyhow!("wait_seconds must be a number"))?;
            if !secs.is_finite() || !(0.0..=MAX_WAIT_SECS as f64).contains(&secs) {
                anyhow::bail!("wait_seconds must be between 0 and {MAX_WAIT_SECS}");
            }
            Ok(Some(secs))
        }
    }
}

fn optional_string<'a>(args: &'a Value, field: &str) -> anyhow::Result<Option<&'a str>> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(Some(value)),
        Some(Value::String(_)) => anyhow::bail!("{field} must not be empty"),
        Some(other) => anyhow::bail!("{field} must be a string, got {}", value_type(other)),
    }
}

fn optional_bool(args: &Value, field: &str) -> anyhow::Result<Option<bool>> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(other) => anyhow::bail!("{field} must be a boolean, got {}", value_type(other)),
    }
}

fn required_string<'a>(args: &'a Value, field: &str) -> anyhow::Result<&'a str> {
    match args.get(field) {
        None | Some(Value::Null) => anyhow::bail!("missing required argument: {field}"),
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(value),
        Some(Value::String(_)) => anyhow::bail!("{field} must not be empty or whitespace"),
        Some(other) => anyhow::bail!("{field} must be a string, got {}", value_type(other)),
    }
}

fn reject_unknown_args(args: &Value, tool: &str, allowed: &[&str]) -> anyhow::Result<()> {
    let Some(object) = args.as_object() else {
        anyhow::bail!("arguments must be an object");
    };
    let mut unknown: Vec<&str> = object
        .keys()
        .map(String::as_str)
        .filter(|key| !allowed.contains(key))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    if allowed.is_empty() {
        anyhow::bail!(
            "{tool} takes no arguments; unexpected: {}",
            unknown.join(", ")
        );
    }
    anyhow::bail!(
        "unknown argument(s) for {tool}: {} (allowed: {})",
        unknown.join(", "),
        allowed.join(", ")
    )
}

fn value_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn expand_tilde(path: &str) -> PathBuf {
    if path == "~" {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = path.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(path)
}

fn prepend_prefix_if_missing(text: &str, prefix: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let prefix = prefix.trim();
    if prefix.is_empty() {
        return trimmed.to_owned();
    }
    let lower_text = trimmed.to_lowercase();
    let lower_prefix = prefix.to_lowercase();
    if let Some(rest) = lower_text.strip_prefix(&lower_prefix)
        && rest
            .chars()
            .next()
            .is_none_or(|c| matches!(c, ':' | '-' | '—' | ',' | '.' | ' ') || c.is_whitespace())
    {
        return trimmed.to_owned();
    }
    format!("{prefix}: {trimmed}")
}

fn resolve_agent_profile<'a>(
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

fn optional_spoken_mode(args: &Value) -> anyhow::Result<Option<SpokenMode>> {
    match optional_string(args, "spoken_mode")? {
        None => Ok(None),
        Some(value) => SpokenMode::from_str(value)
            .map(Some)
            .map_err(|_| anyhow!("spoken_mode must be full, concise, or summary")),
    }
}

fn optional_inject_mode(args: &Value) -> anyhow::Result<Option<DictationInjectMode>> {
    match optional_string(args, "inject_mode")? {
        None => Ok(None),
        Some(value) => DictationInjectMode::from_str(value).map(Some).map_err(|_| {
            anyhow!(
                "inject_mode must be auto, wtype, clipboard, ydotool, xdotool, or clipboard_only"
            )
        }),
    }
}

fn optional_max_seconds_ms(args: &Value, default_ms: u64) -> anyhow::Result<u64> {
    match args.get("max_seconds") {
        None | Some(Value::Null) => Ok(default_ms),
        Some(v) => {
            let secs = v
                .as_f64()
                .ok_or_else(|| anyhow!("max_seconds must be a number"))?;
            if !secs.is_finite() || !(1.0..=120.0).contains(&secs) {
                anyhow::bail!("max_seconds must be between 1 and 120");
            }
            Ok((secs * 1000.0).round() as u64)
        }
    }
}

fn daemon_response_json(response: DaemonResponse) -> anyhow::Result<Value> {
    match response {
        DaemonResponse::Status(status) => Ok(serde_json::to_value(status)?),
        DaemonResponse::Ok { message } => Ok(json!({"message": message})),
        DaemonResponse::Transcript {
            text,
            language,
            duration_ms,
        } => Ok(json!({"text": text, "language": language, "duration_ms": duration_ms})),
        DaemonResponse::DictationResult {
            text,
            target_app,
            method,
            submitted,
            fallback_clipboard_only,
            duration_ms,
        } => Ok(json!({
            "text": text,
            "target_app": target_app,
            "method": method,
            "submitted": submitted,
            "fallback_clipboard_only": fallback_clipboard_only,
            "duration_ms": duration_ms,
        })),
        DaemonResponse::Error { message } => anyhow::bail!("daemon error: {message}"),
    }
}

fn tool_result(value: Value, is_error: bool) -> Value {
    let mut result = json!({
        "content": [{"type": "text", "text": value.to_string()}],
        "isError": is_error
    });
    if value.is_object() {
        result["structuredContent"] = value;
    }
    result
}

fn rpc_result(id: Value, result: Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()
}

fn rpc_error(id: Value, code: i32, message: impl Into<String>) -> String {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
        .to_string()
}

fn tools_list() -> Value {
    let text = json!({"type": "string", "minLength": 1, "description": "Text to speak aloud"});
    let text_required = json!({"type": "string", "minLength": 1});
    let model_id = json!({"type": "string", "minLength": 1, "description": "Catalog model id from list_voices (or an installed model); defaults to the configured model"});
    let voice = json!({"type": "string", "minLength": 1, "description": "Voice name from list_voices; defaults to the model/config default"});
    let speed = json!({"type": "number", "minimum": 0.5, "maximum": 3.0, "description": "Playback speed from 0.5 to 3.0 (default 1.0)"});
    let wait_seconds = json!({"type": "number", "minimum": 0, "maximum": MAX_WAIT_SECS, "description": "For enqueue/coalesce: seconds to wait for current speech to finish before failing (default 30; 0 checks once immediately)"});
    let mode = json!({
        "type": "string",
        "enum": ["enqueue", "interrupt", "coalesce"],
        "default": "interrupt",
        "description": "interrupt stops current speech and speaks now; enqueue and coalesce wait for current speech to finish (up to wait_seconds) and then speak"
    });
    let spoken_mode_schema = json!({
        "type": "string",
        "enum": ["full", "concise", "summary"],
        "description": "Optional agent-reply speech cleaner mode"
    });
    let agent_schema = json!({
        "type": "string",
        "minLength": 1,
        "description": "Optional caller/agent name (e.g. claude, codex, antigravity, t3code)"
    });
    let announce_prefix_schema = json!({
        "type": "boolean",
        "description": "Optional flag to prepend '<Agent> finished: ' (defaults from agent profile or config)"
    });
    let speak_schema = json!({
        "type": "object",
        "properties": {
            "text": text,
            "mode": mode,
            "model_id": model_id,
            "voice": voice,
            "speed": speed,
            "wait_seconds": wait_seconds,
            "spoken_mode": spoken_mode_schema,
            "agent": agent_schema,
            "announce_prefix": announce_prefix_schema
        },
        "required": ["text"],
        "additionalProperties": false
    });
    let summary_schema = json!({
        "type": "object",
        "properties": {
            "summary": text_required,
            "source": {"type": "string", "minLength": 1, "description": "Optional source tag (for example a file path) used by per-app rules"},
            "model_id": model_id,
            "voice": voice,
            "speed": speed,
            "wait_seconds": wait_seconds
        },
        "required": ["summary"],
        "additionalProperties": false
    });
    let tools = vec![
        tool(
            "speak",
            "Speak text",
            "Speak text aloud through the Pex daemon. interrupt (default) stops current speech and speaks now; enqueue and coalesce wait for current speech to finish (up to wait_seconds, default 30s) before speaking.",
            speak_schema,
            false,
            false,
            false,
        ),
        tool(
            "speak_summary",
            "Speak a summary",
            "Speak a short summary using kokoro-82m-int8 when installed, otherwise the configured default model. Waits for current speech to finish (up to wait_seconds, default 30s) and uses source as an optional app/source tag.",
            summary_schema,
            false,
            false,
            false,
        ),
        tool(
            "stop_speaking",
            "Stop speaking",
            "Stop current speech and cancel pending synthesis immediately. Playback cannot be resumed after stop; use pause_speaking to hold your place.",
            empty_schema(),
            false,
            false,
            true,
        ),
        tool(
            "interrupt",
            "Interrupt speech (barge-in)",
            "Immediately stop current speech, restore gain, and transition voice mode into listening state.",
            empty_schema(),
            false,
            false,
            true,
        ),
        tool(
            "pause_speaking",
            "Pause speaking",
            "Pause current speech mid-playback and keep its position so a long response can be paused and resumed with resume_speaking.",
            empty_schema(),
            false,
            false,
            true,
        ),
        tool(
            "resume_speaking",
            "Resume speaking",
            "Resume speech paused mid-playback by pause_speaking.",
            empty_schema(),
            false,
            false,
            true,
        ),
        tool(
            "duck_for_dictation",
            "Duck for dictation",
            "Smoothly lower playback gain while the user speaks or dictates. Call unduck to restore full volume.",
            empty_schema(),
            false,
            false,
            true,
        ),
        tool(
            "unduck",
            "Restore playback gain",
            "Restore playback gain to 1.0 after duck_for_dictation.",
            empty_schema(),
            false,
            false,
            true,
        ),
        tool(
            "set_speed",
            "Set playback speed",
            "Set the daemon's active playback speed (0.5 to 3.0).",
            json!({
                "type": "object",
                "properties": { "speed": speed },
                "required": ["speed"],
                "additionalProperties": false
            }),
            false,
            false,
            true,
        ),
        tool(
            "get_status",
            "Get daemon status",
            "Get Pex daemon, model, voice_state, mic_rms, and playback status as JSON.",
            empty_schema(),
            true,
            false,
            true,
        ),
        tool(
            "list_voices",
            "List voices",
            "List curated TTS models with their built-in voices and the user's cloned voices.",
            empty_schema(),
            true,
            false,
            true,
        ),
        tool(
            "list_models",
            "List models",
            "List all curated TTS, STT, and VAD models with install status and RAM estimates.",
            empty_schema(),
            true,
            false,
            true,
        ),
        tool(
            "listen",
            "Listen for voice turn",
            "Capture and transcribe a local voice turn via STT/VAD (returns synthetic output only in server --test-synth mode).",
            json!({
                "type": "object",
                "properties": {
                    "max_seconds": {"type": "number", "minimum": 1, "maximum": 120}
                },
                "additionalProperties": false
            }),
            false,
            false,
            false,
        ),
        tool(
            "dictate",
            "Dictate into focused window",
            "Capture a voice turn via local STT/VAD and insert the transcript into the currently focused window.",
            json!({
                "type": "object",
                "properties": {
                    "max_seconds": {"type": "number", "minimum": 1, "maximum": 120},
                    "submit": {"type": "boolean", "description": "Press Enter after inserting text"},
                    "inject_mode": {
                        "type": "string",
                        "enum": ["auto", "wtype", "clipboard", "ydotool", "xdotool", "clipboard_only"],
                        "description": "Override text injection strategy"
                    }
                },
                "additionalProperties": false
            }),
            false,
            false,
            false,
        ),
        tool(
            "converse",
            "Speak and listen",
            "Speak an agent reply aloud and transition the daemon's voice session state to listening for the next user turn.",
            json!({
                "type": "object",
                "properties": {
                    "text": text,
                    "model_id": model_id,
                    "voice": voice,
                    "speed": speed,
                    "spoken_mode": spoken_mode_schema,
                    "agent": agent_schema,
                    "announce_prefix": announce_prefix_schema
                },
                "required": ["text"],
                "additionalProperties": false
            }),
            false,
            false,
            false,
        ),
        tool(
            "synthesize_file",
            "Synthesize to file",
            "Synthesize text to a WAV file offline (without the daemon). A leading ~/ in output_path is expanded. Refuses to replace an existing file unless overwrite=true.",
            json!({
                "type": "object",
                "properties": {
                    "text": text,
                    "output_path": {"type": "string", "minLength": 1, "description": "Destination WAV path; parent directory must exist. A leading ~/ is expanded."},
                    "model_id": model_id,
                    "voice": voice,
                    "speed": speed,
                    "overwrite": {"type": "boolean", "default": false, "description": "Must be true to replace an existing output file (default false)"}
                },
                "required": ["text", "output_path"],
                "additionalProperties": false
            }),
            false,
            true,
            false,
        ),
    ];
    json!({"tools": tools})
}

fn tool(
    name: &str,
    title: &str,
    description: &str,
    input_schema: Value,
    read_only: bool,
    destructive: bool,
    idempotent: bool,
) -> Value {
    json!({
        "name": name,
        "title": title,
        "description": description,
        "inputSchema": input_schema,
        "annotations": {
            "title": title,
            "readOnlyHint": read_only,
            "destructiveHint": destructive,
            "idempotentHint": idempotent,
            "openWorldHint": false
        }
    })
}

fn empty_schema() -> Value {
    json!({"type":"object","properties":{},"additionalProperties":false})
}

#[cfg(test)]
mod tests {
    use super::*;
    use pex_core::ipc::{DaemonPhase, DaemonStatus, write_json_frame};
    use tokio::{net::UnixListener, task::JoinHandle};

    async fn mock_daemon(responses: Vec<DaemonResponse>) -> (PathBuf, JoinHandle<()>) {
        let path = std::env::temp_dir().join(format!(
            "pex-mcp-{}-{}.sock",
            std::process::id(),
            rand_suffix()
        ));
        let listener = UnixListener::bind(&path).unwrap();
        let task = tokio::spawn(async move {
            for response in responses {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let _: Option<DaemonRequest> = read_json_frame(&mut stream).await.unwrap();
                write_json_frame(&mut stream, &response).await.unwrap();
            }
        });
        (path, task)
    }

    fn rand_suffix() -> u64 {
        // Timestamp-only suffixes collide when parallel tests run in the same
        // process; a monotonic counter is unique by construction.
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
    }

    fn status() -> DaemonStatus {
        DaemonStatus {
            pid: 17,
            loaded_model: None,
            worker_pid: None,
            model_state: "unloaded".into(),
            idle_remaining_secs: None,
            playback_state: "idle".into(),
            current_sentence: 0,
            total_sentences: 0,
            audio_stream_active: false,
            rss_mb: 1,
            phase: DaemonPhase::Idle,
            preview_text: None,
            current_chunk: 0,
            total_chunks: 0,
            unload_in_secs: None,
            worker_rss_mb: None,
            speed: 1.0,
            ..DaemonStatus::default()
        }
    }

    async fn call(server: &McpServer, name: &str, args: Value) -> Value {
        let line = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}}).to_string();
        let response: Value =
            serde_json::from_str(&server.handle_line(&line).await.unwrap()).unwrap();
        serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    }

    #[tokio::test]
    async fn initialize_and_notification() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let value: Value = serde_json::from_str(
            &server
                .handle_line(r#"{"jsonrpc":"2.0","id":4,"method":"initialize"}"#)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(value["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(value["result"]["serverInfo"]["name"], "pex-mcp");
        assert!(
            value["result"]["instructions"]
                .as_str()
                .unwrap()
                .contains("speak")
        );
        assert!(
            server
                .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn tools_list_has_required_tools_and_schema() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let value: Value = serde_json::from_str(
            &server
                .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)
                .await
                .unwrap(),
        )
        .unwrap();
        let tools = value["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), TOOL_NAMES.len());
        let names: Vec<&str> = tools
            .iter()
            .map(|tool| tool["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, TOOL_NAMES);
        let speak = tools.iter().find(|t| t["name"] == "speak").unwrap();
        assert_eq!(
            speak["inputSchema"]["properties"]["mode"]["default"],
            "interrupt"
        );
        assert_eq!(speak["inputSchema"]["required"][0], "text");
        assert_eq!(speak["inputSchema"]["additionalProperties"], false);
        assert_eq!(speak["annotations"]["readOnlyHint"], false);
        assert!(speak["title"].is_string());
        for tool in tools {
            assert_eq!(
                tool["inputSchema"]["additionalProperties"], false,
                "{} must reject unknown arguments in its schema",
                tool["name"]
            );
        }
        let status = tools.iter().find(|t| t["name"] == "get_status").unwrap();
        assert_eq!(status["annotations"]["readOnlyHint"], true);
        let synth = tools
            .iter()
            .find(|t| t["name"] == "synthesize_file")
            .unwrap();
        assert_eq!(synth["annotations"]["destructiveHint"], true);
    }

    #[tokio::test]
    async fn initialize_negotiates_protocol_version() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        for version in ["2025-06-18", "2025-03-26", "2024-11-05"] {
            let line = json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": version}
            })
            .to_string();
            let value: Value =
                serde_json::from_str(&server.handle_line(&line).await.unwrap()).unwrap();
            assert_eq!(value["result"]["protocolVersion"], version);
        }
        let line = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "9999-01-01"}
        })
        .to_string();
        let value: Value = serde_json::from_str(&server.handle_line(&line).await.unwrap()).unwrap();
        assert_eq!(value["result"]["protocolVersion"], "2025-06-18");
    }

    #[tokio::test]
    async fn unknown_tool_and_invalid_requests_follow_jsonrpc() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let value: Value = serde_json::from_str(
            &server
                .handle_line(
                    r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"nope"}}"#,
                )
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(value["error"]["code"], -32602);
        let message = value["error"]["message"].as_str().unwrap();
        assert!(message.contains("Unknown tool: nope"), "{message}");
        assert!(message.contains("speak"), "{message}");

        for line in ["not json", r#"{"id":1,"method":"ping"}"#, "[1,2]"] {
            let value: Value =
                serde_json::from_str(&server.handle_line(line).await.unwrap()).unwrap();
            assert!(
                matches!(value["error"]["code"].as_i64(), Some(-32700 | -32600)),
                "{line} -> {value}"
            );
        }
    }

    #[tokio::test]
    async fn invalid_arguments_get_helpful_tool_errors() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let result = call(
            &server,
            "speak",
            json!({"text":"hi", "voice_id":"af_heart"}),
        )
        .await;
        let error = result["error"].as_str().unwrap();
        assert!(
            error.contains("unknown argument") && error.contains("voice_id"),
            "{error}"
        );

        let result = call(&server, "speak", json!({"text":"hi", "model_id": 5})).await;
        let error = result["error"].as_str().unwrap();
        assert!(
            error.contains("model_id") && error.contains("string"),
            "{error}"
        );

        let result = call(&server, "speak", json!({"text":"hi", "wait_seconds": 5})).await;
        assert!(
            result["error"].as_str().unwrap().contains("wait_seconds"),
            "{result}"
        );
        let result = call(
            &server,
            "speak",
            json!({"text":"hi", "mode":"enqueue", "wait_seconds": 9999}),
        )
        .await;
        assert!(
            result["error"]
                .as_str()
                .unwrap()
                .contains("between 0 and 600"),
            "{result}"
        );
        let result = call(&server, "get_status", json!({"unexpected": true})).await;
        assert!(
            result["error"]
                .as_str()
                .unwrap()
                .contains("takes no arguments"),
            "{result}"
        );

        let dir = std::env::temp_dir();
        let result = call(
            &server,
            "synthesize_file",
            json!({"text":"hi", "output_path": dir}),
        )
        .await;
        assert!(
            result["error"].as_str().unwrap().contains("is a directory"),
            "{result}"
        );
        let result = call(
            &server,
            "synthesize_file",
            json!({"text":"hi", "output_path": "out.wav", "overwrite": "yes"}),
        )
        .await;
        assert!(
            result["error"].as_str().unwrap().contains("overwrite")
                && result["error"].as_str().unwrap().contains("boolean"),
            "{result}"
        );
    }

    #[tokio::test]
    async fn tool_results_include_structured_content() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let line = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "list_voices", "arguments": {}}
        })
        .to_string();
        let response: Value =
            serde_json::from_str(&server.handle_line(&line).await.unwrap()).unwrap();
        assert!(response["result"]["structuredContent"]["curated"].is_array());
        let text: Value =
            serde_json::from_str(response["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(response["result"]["structuredContent"], text);
    }

    #[tokio::test]
    async fn daemon_unavailable_error_is_actionable() {
        let path = std::env::temp_dir().join(format!(
            "pex-mcp-missing-{}-{}.sock",
            std::process::id(),
            rand_suffix()
        ));
        let server = McpServer::new(path.clone(), false);
        let result = call(&server, "get_status", json!({})).await;
        let error = result["error"].as_str().unwrap();
        assert!(error.contains("not running"), "{error}");
        assert!(error.contains("pex daemon"), "{error}");
        assert!(error.contains(&path.display().to_string()), "{error}");
    }

    #[tokio::test]
    async fn stdio_recovers_from_invalid_utf8_and_blank_lines() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let input = b"\xff\xfe not utf8\n\n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n";
        let mut reader = BufReader::new(&input[..]);
        let mut output = Vec::new();
        server.serve_stream(&mut reader, &mut output).await.unwrap();
        let text = String::from_utf8(output).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "{text}");
        let parse_error: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(parse_error["error"]["code"], -32700);
        let pong: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(pong["result"], json!({}));
    }

    #[tokio::test]
    async fn list_voices_includes_curated_and_clone_groups() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let result = call(&server, "list_voices", json!({})).await;
        assert!(!result["curated"].as_array().unwrap().is_empty());
        assert!(result["cloned"].is_array());
    }

    #[test]
    fn summary_model_prefers_installed_int8() {
        assert_eq!(
            choose_summary_model(true, "kokoro-82m-fp16"),
            "kokoro-82m-int8"
        );
        assert_eq!(
            choose_summary_model(false, "kokoro-82m-fp16"),
            "kokoro-82m-fp16"
        );
    }

    #[tokio::test]
    async fn wait_until_idle_errors_daemon_busy_after_deadline() {
        let mut playing = status();
        playing.playback_state = "playing".into();
        let (path, _task) = mock_daemon(vec![DaemonResponse::Status(Box::new(playing)); 20]).await;
        let server = McpServer::new(path.clone(), false);
        let err = server
            .wait_until_idle(Duration::from_millis(120))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("daemon busy"), "{err}");
        let _ = std::fs::remove_file(path);
    }

    #[tokio::test]
    async fn enqueue_waits_for_idle_then_speaks() {
        let mut playing = status();
        playing.playback_state = "playing".into();
        let (path, task) = mock_daemon(vec![
            DaemonResponse::Status(Box::new(playing)),
            DaemonResponse::Status(Box::new(status())),
            DaemonResponse::Ok {
                message: "speech queued".into(),
            },
        ])
        .await;
        let server = McpServer::new(path.clone(), false);
        assert_eq!(
            call(&server, "speak", json!({"text":"hello", "mode":"enqueue"})).await["message"],
            "speech queued"
        );
        task.await.unwrap();
        let _ = std::fs::remove_file(path);
    }

    #[tokio::test]
    async fn status_speak_and_duck_use_mock_daemon() {
        let ok = |message: &str| DaemonResponse::Ok {
            message: message.into(),
        };
        let (path, task) = mock_daemon(vec![
            DaemonResponse::Status(Box::new(status())),
            ok("speech queued"),
            ok("paused"),
            ok("ducked"),
            ok("resumed"),
        ])
        .await;
        let server = McpServer::new(path.clone(), false);
        assert_eq!(call(&server, "get_status", json!({})).await["pid"], 17);
        assert_eq!(
            call(
                &server,
                "speak",
                json!({"text":"hello", "mode":"interrupt"})
            )
            .await["message"],
            "speech queued"
        );
        assert_eq!(
            call(&server, "pause_speaking", json!({})).await["message"],
            "paused"
        );
        assert_eq!(
            call(&server, "duck_for_dictation", json!({})).await["message"],
            "ducked"
        );
        assert_eq!(
            call(&server, "resume_speaking", json!({})).await["message"],
            "resumed"
        );
        task.await.unwrap();
        let _ = std::fs::remove_file(path);
    }

    #[tokio::test]
    async fn ping_and_invalid_params_follow_the_spec() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let value: Value = serde_json::from_str(
            &server
                .handle_line(r#"{"jsonrpc":"2.0","id":9,"method":"ping"}"#)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(value["result"], json!({}));
        let value: Value = serde_json::from_str(
            &server
                .handle_line(r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{}}"#)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(value["error"]["code"], -32602);
    }

    #[tokio::test]
    async fn synthesize_file_refuses_to_clobber_and_validates_speed() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let existing = std::env::temp_dir().join(format!(
            "pex-mcp-clobber-{}-{}.wav",
            std::process::id(),
            rand_suffix()
        ));
        std::fs::write(&existing, b"keep me").unwrap();
        let result = call(
            &server,
            "synthesize_file",
            json!({"text":"hello", "output_path": existing}),
        )
        .await;
        assert!(
            result["error"].as_str().unwrap().contains("already exists"),
            "{result}"
        );
        assert_eq!(std::fs::read(&existing).unwrap(), b"keep me");
        let _ = std::fs::remove_file(&existing);

        let result = call(&server, "speak", json!({"text":"hello", "speed": 99.0})).await;
        assert!(
            result["error"].as_str().unwrap().contains("speed"),
            "{result}"
        );
        let result = call(&server, "speak", json!({"text":"   "})).await;
        assert!(
            result["error"].as_str().unwrap().contains("text"),
            "{result}"
        );
    }

    #[tokio::test]
    async fn listen_validates_max_seconds() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), true);
        for bad in [json!(0), json!(121), json!("ten")] {
            let result = call(&server, "listen", json!({"max_seconds": bad})).await;
            assert!(
                result["error"].as_str().unwrap().contains("max_seconds"),
                "{bad} -> {result}"
            );
        }
    }

    #[tokio::test]
    async fn converse_resets_voice_state_to_idle_on_speak_error() {
        let path = std::env::temp_dir().join(format!(
            "pex-mcp-converse-{}-{}.sock",
            std::process::id(),
            rand_suffix()
        ));
        let listener = UnixListener::bind(&path).unwrap();
        let states = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let states_srv = std::sync::Arc::clone(&states);
        let task = tokio::spawn(async move {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let req: DaemonRequest = read_json_frame(&mut stream).await.unwrap().unwrap();
                let resp = match req {
                    DaemonRequest::SetVoiceState { state, .. } => {
                        states_srv.lock().unwrap().push(state);
                        DaemonResponse::Ok {
                            message: state.to_string(),
                        }
                    }
                    DaemonRequest::Speak { .. } => DaemonResponse::Error {
                        message: "boom".into(),
                    },
                    other => panic!("unexpected request: {other:?}"),
                };
                write_json_frame(&mut stream, &resp).await.unwrap();
            }
        });
        let server = McpServer::new(path.clone(), false);
        let result = call(&server, "converse", json!({"text": "hello"})).await;
        assert!(result["error"].as_str().unwrap().contains("boom"));
        task.await.unwrap();
        let _ = std::fs::remove_file(path);
        assert_eq!(
            *states.lock().unwrap(),
            vec![
                pex_core::ipc::VoiceSessionState::Speaking,
                pex_core::ipc::VoiceSessionState::Idle,
            ]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn synthesize_file_refuses_dangling_symlink_without_overwrite() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let link = std::env::temp_dir().join(format!(
            "pex-mcp-dangling-{}-{}.wav",
            std::process::id(),
            rand_suffix()
        ));
        let target = std::env::temp_dir().join(format!(
            "pex-mcp-missing-target-{}-{}.wav",
            std::process::id(),
            rand_suffix()
        ));
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let result = call(
            &server,
            "synthesize_file",
            json!({"text": "hi", "output_path": link}),
        )
        .await;
        let _ = std::fs::remove_file(&link);
        assert!(
            result["error"].as_str().unwrap().contains("already exists"),
            "{result}"
        );
    }

    #[tokio::test]
    async fn dictate_validates_args_and_forwards_dictation_result() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let bad_mode = call(&server, "dictate", json!({"inject_mode": "telepathy"})).await;
        assert!(bad_mode["error"].as_str().unwrap().contains("inject_mode"));
        let bad_sec = call(&server, "dictate", json!({"max_seconds": 0})).await;
        assert!(bad_sec["error"].as_str().unwrap().contains("max_seconds"));
        let bad_submit = call(&server, "dictate", json!({"submit": "yes"})).await;
        assert!(bad_submit["error"].as_str().unwrap().contains("submit"));

        let (path, task) = mock_daemon(vec![DaemonResponse::DictationResult {
            text: "ship it".into(),
            target_app: Some("kitty".into()),
            method: "wtype".into(),
            submitted: true,
            fallback_clipboard_only: false,
            duration_ms: 420,
        }])
        .await;
        let server = McpServer::new(path.clone(), false);
        let res = call(
            &server,
            "dictate",
            json!({"max_seconds": 5, "submit": true, "inject_mode": "wtype"}),
        )
        .await;
        task.await.unwrap();
        let _ = std::fs::remove_file(path);
        assert_eq!(res["text"], "ship it");
        assert_eq!(res["target_app"], "kitty");
        assert_eq!(res["method"], "wtype");
        assert_eq!(res["submitted"], true);
    }

    #[tokio::test]
    async fn speak_cleans_spoken_mode_and_passes_agent() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let bad = call(
            &server,
            "speak",
            json!({"text": "hi", "spoken_mode": "ramble"}),
        )
        .await;
        assert!(bad["error"].as_str().unwrap().contains("spoken_mode"));

        let path = std::env::temp_dir().join(format!(
            "pex-mcp-spoken-{}-{}.sock",
            std::process::id(),
            rand_suffix()
        ));
        let listener = UnixListener::bind(&path).unwrap();
        let captured = std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_srv = std::sync::Arc::clone(&captured);
        let task = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let req: DaemonRequest = read_json_frame(&mut stream).await.unwrap().unwrap();
            if let DaemonRequest::Speak { text, app_id, .. } = req {
                *captured_srv.lock().unwrap() = Some((text, app_id));
            }
            write_json_frame(
                &mut stream,
                &DaemonResponse::Ok {
                    message: "speech queued".into(),
                },
            )
            .await
            .unwrap();
        });
        let server = McpServer::new(path.clone(), false);
        let res = call(
            &server,
            "speak",
            json!({
                "text": "Done.\n```rust\nfn main() {}\n```\n",
                "spoken_mode": "summary",
                "agent": "claude"
            }),
        )
        .await;
        task.await.unwrap();
        let _ = std::fs::remove_file(path);
        assert_eq!(res["message"], "speech queued");
        let (sent_text, sent_agent) = captured.lock().unwrap().clone().unwrap();
        assert!(!sent_text.contains("fn main"), "{sent_text}");
        assert_eq!(sent_agent.as_deref(), Some("claude"));
    }

    #[tokio::test]
    async fn speak_supports_announce_prefix_and_validates_type() {
        let server = McpServer::new(PathBuf::from("/tmp/not-used"), false);
        let bad = call(
            &server,
            "speak",
            json!({"text": "hi", "announce_prefix": "yes"}),
        )
        .await;
        assert!(bad["error"].as_str().unwrap().contains("announce_prefix"));

        let path = std::env::temp_dir().join(format!(
            "pex-mcp-prefix-{}-{}.sock",
            std::process::id(),
            rand_suffix()
        ));
        let listener = UnixListener::bind(&path).unwrap();
        let captured = std::sync::Arc::new(std::sync::Mutex::new(None));
        let captured_srv = std::sync::Arc::clone(&captured);
        let task = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let req: DaemonRequest = read_json_frame(&mut stream).await.unwrap().unwrap();
            if let DaemonRequest::Speak { text, app_id, .. } = req {
                *captured_srv.lock().unwrap() = Some((text, app_id));
            }
            write_json_frame(
                &mut stream,
                &DaemonResponse::Ok {
                    message: "speech queued".into(),
                },
            )
            .await
            .unwrap();
        });
        let server = McpServer::new(path.clone(), false);
        let res = call(
            &server,
            "speak",
            json!({
                "text": "Tests passed.",
                "spoken_mode": "concise",
                "agent": "codex",
                "announce_prefix": true
            }),
        )
        .await;
        task.await.unwrap();
        let _ = std::fs::remove_file(path);
        assert_eq!(res["message"], "speech queued");
        let (sent_text, sent_agent) = captured.lock().unwrap().clone().unwrap();
        assert!(sent_text.starts_with("Codex finished:"), "{sent_text}");
        assert_eq!(sent_agent.as_deref(), Some("codex"));

        // Verify resolve_agent_profile matches by id and normalized label.
        let mut cfg = PexConfig::default();
        cfg.agent_profiles.insert(
            "t3code".into(),
            AgentProfile {
                voice: Some("bf_emma".into()),
                speed: Some(1.1),
                ..Default::default()
            },
        );
        assert_eq!(
            resolve_agent_profile(&cfg, Some("t3-code")).and_then(|p| p.voice.as_deref()),
            Some("bf_emma")
        );
        assert_eq!(
            prepend_prefix_if_missing("Codex finished: Tests passed.", "Codex finished"),
            "Codex finished: Tests passed."
        );
        assert_eq!(
            prepend_prefix_if_missing("codex finished - done", "Codex finished"),
            "codex finished - done"
        );
        assert_eq!(
            prepend_prefix_if_missing("Tests passed.", "Codex finished"),
            "Codex finished: Tests passed."
        );
        assert_eq!(
            prepend_prefix_if_missing("Codex finishedx", "Codex finished"),
            "Codex finished: Codex finishedx"
        );
    }
}
