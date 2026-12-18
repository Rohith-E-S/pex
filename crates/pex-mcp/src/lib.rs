use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, anyhow};
use pex_core::{
    catalog::{curated_catalog, find_model},
    config::PexConfig,
    hardware::HardwareProfile,
    ipc::{DaemonRequest, DaemonResponse, read_json_frame, write_json_frame},
    voices::VoiceStore,
};
use pex_daemon::PexDaemon;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::UnixStream,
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
}

impl McpServer {
    pub fn new(socket_path: PathBuf, test_synth: bool) -> Self {
        Self {
            socket_path,
            test_synth,
        }
    }

    /// Handle one JSON-RPC request. Notifications have no response.
    pub async fn handle_line(&self, line: &str) -> Option<String> {
        let request: Value = match serde_json::from_str(line) {
            Ok(value) => value,
            Err(error) => return Some(rpc_error(Value::Null, -32700, error.to_string())),
        };
        let id = request.get("id").cloned();
        let Some(method) = request.get("method").and_then(Value::as_str) else {
            return Some(rpc_error(
                id.unwrap_or(Value::Null),
                -32600,
                "Invalid Request",
            ));
        };
        if method == "notifications/initialized" {
            return None;
        }
        // Other notifications also must not receive JSON-RPC responses.
        let id = id?;
        let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
        let result: anyhow::Result<Value> = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "pex-mcp", "version": env!("CARGO_PKG_VERSION") }
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(tools_list()),
            "tools/call" => {
                let Some(name) = params.get("name").and_then(Value::as_str) else {
                    return Some(rpc_error(id, -32602, "Invalid params: missing tool name"));
                };
                let arguments = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                if !arguments.is_object() {
                    return Some(rpc_error(
                        id,
                        -32602,
                        "Invalid params: arguments must be an object",
                    ));
                }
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
    /// stream synchronized for the next request.
    pub async fn serve_stdio(&self) -> anyhow::Result<()> {
        let mut reader = BufReader::new(tokio::io::stdin());
        let mut stdout = tokio::io::stdout();
        loop {
            let mut line = String::new();
            let read = (&mut reader)
                .take(MAX_LINE_BYTES)
                .read_line(&mut line)
                .await?;
            if read == 0 {
                break;
            }
            let oversized = line.len() as u64 >= MAX_LINE_BYTES && !line.ends_with('\n');
            if oversized {
                // Drain the remainder of the line so the next read starts
                // at a request boundary.
                let mut sink = Vec::new();
                loop {
                    sink.clear();
                    let n = (&mut reader)
                        .take(64 * 1024)
                        .read_until(b'\n', &mut sink)
                        .await?;
                    if n == 0 || sink.ends_with(b"\n") {
                        break;
                    }
                }
                let response = rpc_error(Value::Null, -32700, "request line too large");
                stdout.write_all(response.as_bytes()).await?;
                stdout.write_all(b"\n").await?;
                stdout.flush().await?;
                continue;
            }
            if let Some(response) = self.handle_line(&line).await {
                stdout.write_all(response.as_bytes()).await?;
                stdout.write_all(b"\n").await?;
                stdout.flush().await?;
            }
        }
        Ok(())
    }

    async fn call_tool(&self, name: &str, args: &Value) -> anyhow::Result<Value> {
        match name {
            "speak" | "speak_summary" => {
                let text = required_string(args, if name == "speak" { "text" } else { "summary" })?;
                let mode = if name == "speak_summary" {
                    "coalesce"
                } else {
                    args.get("mode")
                        .and_then(Value::as_str)
                        .unwrap_or("interrupt")
                };
                if !matches!(mode, "enqueue" | "interrupt" | "coalesce") {
                    anyhow::bail!("mode must be enqueue, interrupt, or coalesce");
                }
                // Config is only needed to pick the summary model; load it
                // lazily there and surface corruption instead of silently
                // substituting every default.
                let summary_model = if name == "speak_summary" {
                    let cfg = PexConfig::load_or_default()
                        .context("loading Pex config for speak_summary")?;
                    Some(summary_model_id(&cfg.default_model))
                } else {
                    None
                };
                let request = DaemonRequest::Speak {
                    text: text.to_owned(),
                    model_id: args
                        .get("model_id")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .or(summary_model),
                    voice: args.get("voice").and_then(Value::as_str).map(str::to_owned),
                    speed: optional_speed(args)?,
                    app_id: (name == "speak_summary")
                        .then(|| {
                            args.get("source")
                                .and_then(Value::as_str)
                                .map(str::to_owned)
                        })
                        .flatten(),
                    coalesce: mode == "coalesce",
                };
                // `enqueue` waits for idle (erroring if still busy); `coalesce`
                // currently behaves the same — it queues after current speech —
                // while still sending coalesce=true to the daemon.
                if matches!(mode, "enqueue" | "coalesce") {
                    self.wait_until_idle(ENQUEUE_WAIT).await?;
                }
                daemon_response_json(daemon_call(&self.socket_path, request).await?)
            }
            "stop_speaking" => {
                daemon_response_json(daemon_call(&self.socket_path, DaemonRequest::Stop).await?)
            }
            "duck_for_dictation" => {
                daemon_response_json(daemon_call(&self.socket_path, DaemonRequest::Duck).await?)
            }
            "get_status" => {
                let response = daemon_call(&self.socket_path, DaemonRequest::Status).await?;
                match response {
                    DaemonResponse::Status(status) => Ok(serde_json::to_value(status)?),
                    other => anyhow::bail!("daemon returned unexpected status response: {other:?}"),
                }
            }
            "list_voices" => {
                let custom = VoiceStore::load_or_default()?.voices;
                let curated: Vec<Value> = curated_catalog()
                    .into_iter()
                    .map(|model| json!({"model_id": model.id, "display_name": model.display_name, "voices": model.voices}))
                    .collect();
                Ok(json!({"curated": curated, "cloned": custom}))
            }
            "synthesize_file" => self.synthesize_file(args).await,
            _ => anyhow::bail!("unknown tool: {name}"),
        }
    }

    async fn wait_until_idle(&self, wait: Duration) -> anyhow::Result<()> {
        let deadline = Instant::now() + wait;
        loop {
            let status = daemon_call(&self.socket_path, DaemonRequest::Status).await?;
            let busy = match status {
                // Anything other than a definite idle counts as busy: an
                // unexpected state string must not become a second speaker.
                DaemonResponse::Status(status) => {
                    !status.playback_state.eq_ignore_ascii_case("idle")
                }
                other => anyhow::bail!("daemon returned unexpected status response: {other:?}"),
            };
            if !busy {
                return Ok(());
            }
            if Instant::now() >= deadline {
                anyhow::bail!("daemon busy");
            }
            sleep(SPEAK_POLL_INTERVAL).await;
        }
    }

    async fn synthesize_file(&self, args: &Value) -> anyhow::Result<Value> {
        let text = required_string(args, "text")?;
        let output_path = PathBuf::from(required_string(args, "output_path")?);
        // Refuse to clobber an existing file unless the caller explicitly
        // opts in with overwrite=true; an MCP client must not be able to
        // truncate arbitrary files via a synthesized path.
        let overwrite = args
            .get("overwrite")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if output_path.exists() && !overwrite {
            anyhow::bail!(
                "output_path {} already exists; pass overwrite=true to replace it",
                output_path.display()
            );
        }
        if let Some(parent) = output_path.parent()
            && !parent.as_os_str().is_empty()
            && !parent.is_dir()
        {
            anyhow::bail!("output directory {} does not exist", parent.display());
        }
        // Test-synth mode is a server-side setting only: a tool caller must
        // not be able to bypass real synthesis by passing test_synth=true.
        let daemon = PexDaemon::new(
            PexConfig::load_or_default().context("loading Pex config")?,
            HardwareProfile::detect(),
            true,
            self.test_synth,
        );
        let synth_result = daemon
            .synthesize_to_wav(
                text,
                args.get("model_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                args.get("voice").and_then(Value::as_str).map(str::to_owned),
                optional_speed(args)?,
                &output_path,
            )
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
}

async fn daemon_call(path: &Path, request: DaemonRequest) -> anyhow::Result<DaemonResponse> {
    let exchange = async {
        let mut socket = UnixStream::connect(path)
            .await
            .with_context(|| format!("Pex daemon is unavailable at {}", path.display()))?;
        write_json_frame(&mut socket, &request).await?;
        read_json_frame(&mut socket)
            .await?
            .ok_or_else(|| anyhow!("daemon closed the connection without a response"))
    };
    timeout(DAEMON_CALL_TIMEOUT, exchange)
        .await
        .context("timed out waiting for the Pex daemon")?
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

fn required_string<'a>(args: &'a Value, field: &str) -> anyhow::Result<&'a str> {
    args.get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| anyhow!("missing required string argument: {field}"))
}

fn daemon_response_json(response: DaemonResponse) -> anyhow::Result<Value> {
    match response {
        DaemonResponse::Status(status) => Ok(serde_json::to_value(status)?),
        DaemonResponse::Ok { message } => Ok(json!({"message": message})),
        DaemonResponse::Error { message } => anyhow::bail!("daemon error: {message}"),
    }
}

fn tool_result(value: Value, is_error: bool) -> Value {
    json!({
        "content": [{"type": "text", "text": value.to_string()}],
        "isError": is_error
    })
}

fn rpc_result(id: Value, result: Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()
}

fn rpc_error(id: Value, code: i32, message: impl Into<String>) -> String {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
        .to_string()
}

fn tools_list() -> Value {
    let string = json!({"type": "string"});
    let number = json!({"type": "number"});
    let speak_schema = json!({
        "type": "object",
        "properties": {
            "text": string,
            "mode": {"type":"string", "enum":["enqueue", "interrupt", "coalesce"], "default":"interrupt", "description": "interrupt speaks now; enqueue waits until the daemon is idle (up to 30s, then errors 'daemon busy'); coalesce queues after current speech (waits for current speech to finish, then speaks)"},
            "model_id": string,
            "voice": string,
            "speed": number
        },
        "required": ["text"]
    });
    let tools = vec![
        tool(
            "speak",
            "Speak text through Pex. Modes: interrupt (default) speaks now; enqueue waits until idle (up to 30s, then errors if still busy); coalesce queues after current speech — it waits for current speech to finish, then speaks",
            speak_schema,
        ),
        tool(
            "speak_summary",
            "Speak a short summary using kokoro-82m-int8 when installed, otherwise the configured default model. Queues after current speech (waits for current speech to finish, then speaks)",
            json!({
                "type":"object", "properties":{"summary":string,"source":string,"model_id":string,"voice":string,"speed":number}, "required":["summary"]
            }),
        ),
        tool("stop_speaking", "Stop current speech", empty_schema()),
        tool(
            "duck_for_dictation",
            "Pause playback for duplex dictation",
            empty_schema(),
        ),
        tool("get_status", "Get Pex daemon status", empty_schema()),
        tool(
            "list_voices",
            "List curated and cloned voices",
            empty_schema(),
        ),
        tool(
            "synthesize_file",
            "Synthesize text to a WAV file offline",
            json!({
                "type":"object",
                "properties":{"text":string,"output_path":string,"model_id":string,"voice":string,"speed":number,"overwrite":{"type":"boolean","description":"Must be true to replace an existing output file (default false)"}},
                "required":["text","output_path"]
            }),
        ),
    ];
    json!({"tools": tools})
}

fn tool(name: &str, description: &str, input_schema: Value) -> Value {
    json!({"name":name,"description":description,"inputSchema":input_schema})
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
        assert_eq!(value["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(value["result"]["serverInfo"]["name"], "pex-mcp");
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
        assert_eq!(tools.len(), 7);
        let speak = tools.iter().find(|t| t["name"] == "speak").unwrap();
        assert_eq!(
            speak["inputSchema"]["properties"]["mode"]["default"],
            "interrupt"
        );
        assert_eq!(speak["inputSchema"]["required"][0], "text");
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
            ok("ducked"),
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
            call(&server, "duck_for_dictation", json!({})).await["message"],
            "ducked"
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
}
