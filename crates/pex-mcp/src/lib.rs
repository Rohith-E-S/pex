use std::{path::PathBuf, time::Duration};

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
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::UnixStream,
    time::{Instant, sleep},
};

const SPEAK_POLL_INTERVAL: Duration = Duration::from_millis(50);
/// How long enqueue/coalesce wait for current speech to finish before giving up.
const ENQUEUE_WAIT: Duration = Duration::from_secs(30);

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
        let Some(id) = id else {
            return None;
        };
        let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
        let result: anyhow::Result<Value> = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "pex-mcp", "version": env!("CARGO_PKG_VERSION") }
            })),
            "tools/list" => Ok(tools_list()),
            "tools/call" => {
                let name = params
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let arguments = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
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
    pub async fn serve_stdio(&self) -> anyhow::Result<()> {
        let mut lines = BufReader::new(tokio::io::stdin()).lines();
        let mut stdout = tokio::io::stdout();
        while let Some(line) = lines.next_line().await? {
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
                let cfg = PexConfig::load_or_default().unwrap_or_default();
                let request = DaemonRequest::Speak {
                    text: text.to_owned(),
                    model_id: args
                        .get("model_id")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .or_else(|| {
                            (name == "speak_summary").then(|| summary_model_id(&cfg.default_model))
                        }),
                    voice: args.get("voice").and_then(Value::as_str).map(str::to_owned),
                    speed: args.get("speed").and_then(Value::as_f64).map(|n| n as f32),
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
                DaemonResponse::Status(status) => {
                    status.playback_state == "playing" || status.playback_state == "paused"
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
        let test_synth = args
            .get("test_synth")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || self.test_synth;
        let daemon = PexDaemon::new(
            PexConfig::load_or_default().unwrap_or_default(),
            HardwareProfile::detect(),
            true,
            test_synth,
        );
        let synth_result = daemon
            .synthesize_to_wav(
                text,
                args.get("model_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                args.get("voice").and_then(Value::as_str).map(str::to_owned),
                args.get("speed").and_then(Value::as_f64).map(|n| n as f32),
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

async fn daemon_call(path: &PathBuf, request: DaemonRequest) -> anyhow::Result<DaemonResponse> {
    let mut socket = UnixStream::connect(path)
        .await
        .with_context(|| format!("Pex daemon is unavailable at {}", path.display()))?;
    write_json_frame(&mut socket, &request).await?;
    read_json_frame(&mut socket)
        .await?
        .ok_or_else(|| anyhow!("daemon closed the connection without a response"))
}

fn required_string<'a>(args: &'a Value, field: &str) -> anyhow::Result<&'a str> {
    args.get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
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
                "type":"object", "properties":{"summary":string,"source":string}, "required":["summary"]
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
                "properties":{"text":string,"output_path":string,"model_id":string,"voice":string,"speed":number,"test_synth":{"type":"boolean"}},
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
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64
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
        let (path, _task) = mock_daemon(vec![DaemonResponse::Status(playing); 20]).await;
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
            DaemonResponse::Status(playing),
            DaemonResponse::Status(status()),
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
            DaemonResponse::Status(status()),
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
}
