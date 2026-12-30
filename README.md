<div align="center">
  <a href="#quick-start"><img src="docs/banner.svg" alt="pex — local-first text-to-speech" width="100%"></a>

  <p>
    <b>Press play on anything you can read.</b><br/>
    A local-first speech engine for the Linux desktop: daemon, CLI, reader, MCP server,<br/>
    and an OpenAI-compatible speech API — all running on your own machine.
  </p>

  <p>
    <img alt="Rust" src="https://img.shields.io/badge/rust-2024%20edition-orange?logo=rust&logoColor=white">
    <img alt="Linux" src="https://img.shields.io/badge/platform-Linux-6f7370?logo=linux&logoColor=white">
    <img alt="Local-first" src="https://img.shields.io/badge/local--first-offline-1a7f37">
    <img alt="License" src="https://img.shields.io/badge/license-MIT-0969da">
    <img alt="Status" src="https://img.shields.io/badge/status-pre--1.0-9a6700">
  </p>
</div>

> **Status:** `0.0.1`, pre-1.0. Linux-first by design; on-disk formats and IPC may still move. The core TTS path works fully offline once a model is installed.

**Jump to:** [Quick start](#quick-start) · [Surfaces](#the-surfaces) · [Models](#models--hardware) · [Integrations](#integrations) · [Rules & hooks](#rules--hooks) · [Configuration](#configuration) · [Architecture](#architecture) · [Development](#development) · [Troubleshooting](#troubleshooting)

---

## Why Pex

| | |
| --- | --- |
| **Your text stays yours** | Speech runs locally. No accounts, no telemetry, no cloud TTS. The only network calls are model downloads you ask for and URLs you explicitly open. |
| **Idle means idle** | Models are leased while synthesizing and unloaded after 60 seconds idle. The audio device is released too, so Pex does not hold your speakers hostage. |
| **Built for real reading** | Chapters, bookmarks, Markdown/HTML cleanup, pronunciation rules, per-app voices and speeds — not just a text box. |
| **Every surface you need** | A floating mini-player, a full Studio window, a scriptable CLI, MCP tools for coding agents, an OpenAI-compatible endpoint, and MPRIS2 media-key support. |
| **Natural paragraph flow** | Each paragraph is synthesized as a unit, keeping sentence context together for smoother prosody. |

---

## Quick start

**Requirements:** Linux (Wayland or X11), Rust **1.95+**, and ALSA headers to build.

```bash
# Arch
sudo pacman -S --needed base-devel pkg-config alsa-lib fontconfig \
  freetype2 libxkbcommon wayland vulkan-icd-loader libx11 libxcursor \
  libxi libxrandr libxfixes libglvnd systemd-libs zlib

# Debian / Ubuntu
sudo apt install build-essential pkg-config \
  libasound2-dev libfontconfig1-dev libfreetype-dev \
  libxkbcommon-dev libxkbcommon-x11-dev libwayland-dev libvulkan-dev \
  libx11-dev libxcursor-dev libxi-dev libxrandr-dev libxfixes-dev \
  libgl-dev libegl-dev libudev-dev zlib1g-dev
```

```bash
# Build the three binaries
cargo build --release
install -m755 target/release/{pex,pex-ui,pex-worker-native} ~/.local/bin/

# Detect hardware, download a matching model, write config + launcher
pex doctor
pex setup
```

The first build is heavy: it compiles the Rune UI stack and ONNX Runtime support. After that:

```bash
pex speak "Pex is running entirely on this machine."
pex ui --studio
```

Optional extras:

| Tool | Unlocks |
| --- | --- |
| `ffmpeg` (with `libmp3lame`, AAC) | MP3 and chaptered M4B export |
| `wl-clipboard` / `xclip` + `wtype` | Selection capture on Wayland / X11 |
| `uv` | Python sidecars for F5-TTS, Chatterbox, and Qwen3-TTS cloning |
| `epub`/PDF files, no extra tooling | Built-in EPUB and PDF ingestion |

> **Tiny-model shortcut:** `pex setup --model piper-en-us-lessac --no-launcher` installs a 180 MB CPU voice and skips the desktop entry.

---

## The 30-second tour

```bash
pex                                  # hardware, models, daemon state, quick help
pex speak "Hello from the other side of your CPU."
pex read ~/Books/dune.epub --resume  # chaptered playback, remembers your place
pex synth --input https://example.com/post --output post.m4b
pex trigger read-selection           # read whatever is highlighted, in any app
pex ui                               # floating mini-player
pex ui --studio                      # Reader · Rules · Voices · Models
```

### Command map

| Command | What it does |
| --- | --- |
| `pex setup` | First-run: model download, `config.toml`, `rules.toml`, desktop launcher |
| `pex doctor [--json] [--bench]` | Hardware tier, models, worker & injection tool checks, Bluetooth HFP/A2DP hint, latency benchmarks |
| `pex speak [TEXT] [--stdin]` | Speak now; auto-starts the daemon (`--no-autostart` to forbid) |
| `pex read <PATH\|URL> [--chapter N] [--resume]` | Read a document aloud through the daemon (`--chapter` is 1-based) |
| `pex synth --input <PATH\|URL> --output <FILE>` | Offline render to `.wav`, `.mp3`, or chaptered `.m4b` (use `--chapter N`, 1-based, for one chapter) |
| `pex transcribe <WAV> [--http <ADDR>]` | Transcribe a local WAV file offline or via the daemon's HTTP API |
| `pex hook speak-reply [--agent <NAME>] [--mode full\|concise\|summary] [--max-sentences N]` | Clean and speak a coding-agent reply from a hook payload (applies `[agent_profiles.<id>]` and optional prefix) |
| `pex dict list\|add\|remove` | Manage custom word-boundary dictation replacements (`dictation_dictionary`) |
| `pex integrations install claude\|codex\|antigravity\|t3code\|all [--dry-run]` | Safe, idempotent agent integration setup (`.bak` backup on edited configs); `status` inspects profiles & dictionary |
| `pex ui [--studio]` | Mini-player overlay or full Studio window |
| `pex trigger <action>` | `read-selection`, `dictate`, `push-to-talk`, `ptt-start`, `ptt-stop`, `voice-toggle`, `toggle`, `duck`, `unduck`, `interrupt`, `stop`, `next`, `prev`, `unload` |
| `pex status [--json]` | Model, playback, paragraph, audio stream, RSS, idle countdown |
| `pex models list\|pull\|remove\|setup-worker` | Catalog, native downloads and deletion, Python sidecar provisioning |
| `pex voices list\|add\|remove` | Built-in voices and cloned profiles |
| `pex rules init\|list\|test` | Pronunciation and per-app rules, with a dry-run preview |
| `pex serve` | OpenAI-compatible HTTP API on `127.0.0.1:8765` |
| `pex mcp` | Stdio MCP server for AI agents |
| `pex daemon` | Foreground daemon (`--headless-audio`, `--http`, `--test-synth`) |
| `pex pause` · `resume` · `stop` · `next` · `prev` · `unload` | Transport and lifecycle control |

---

## The surfaces

### Mini-player

A 560 × 126 always-available overlay along the bottom edge: current paragraph, pause/resume, stop, speed, read-selection, and a jump into Studio. The ✕ button (or `Esc`/`q`) stops speech before closing, so playback never continues unattended after the overlay exits; `s` stops without closing. It reuses the running UI instead of stacking duplicates.

### Pex Studio

The full desktop window, organized into four tabs:

- **Reader** — browse for or drop a document file, enter a URL, or switch to the multi-line paste box; chapter list with word counts; click any chunk to play from there; resumes your last chapter and chunk; capture the current selection; export the selected chapter to a destination you choose.
- **Rules** — add and remove pronunciation and per-app rules, live preview and tester for what will be spoken, validation warnings for invalid rules.
- **Voices** — audition curated voices, set the default, add and remove cloned profiles (name, reference clip, transcript, engine).
- **Models** — hardware guard, install one default model, delete models you no longer need, choose the idle-offload window, install the desktop launcher.

### Reading pipeline

Documents become ordered chapters, and each chapter is cleaned before it reaches the synthesizer:

`Markdown · plain text · HTML · URL · EPUB spine · PDF` → chapter split → Markdown/URL hygiene → pronunciation rules → per-app overrides → sandboxed `onBeforeSpeak` hook → paragraph chunks.

`--resume` restores the saved chapter per source, and Studio also restores the saved chunk, so a long book picks up where you left it.

---

## Models & hardware

Pex classifies the machine into four tiers, then admits models against **live** available memory and VRAM:

| Tier | Target hardware |
| --- | --- |
| **Tier 0** | CPU-only or low RAM |
| **Tier 1** | Entry GPU / unified memory 8–16 GB |
| **Tier 2** | Midrange GPU, 6–8 GB VRAM |
| **Tier 3** | Workstation GPU, 12 GB+ VRAM |

| Model | Engine | Runtime | Min tier | RAM | VRAM | Notes |
| --- | --- | --- | --- | ---: | ---: | --- |
| `kokoro-82m-int8` | Kokoro | Native ONNX | 0 | 380 MB | — | Default CPU voice, 24 kHz |
| `kokoro-82m-fp16` | Kokoro | Native ONNX | 1 | 650 MB | 750 MB | Default GPU voice |
| `kokoro-82m-fp32` | Kokoro | Native ONNX | 0 | 700 MB | — | Studio-quality CPU, 8 voices |
| `piper-en-us-lessac` | Piper | Native ONNX | 0 | 180 MB | — | Smallest/fastest, 22.05 kHz |
| `f5-tts-fp16` | F5-TTS | Python sidecar | 2 | 2.4 GB | 2.8 GB | Zero-shot cloning |
| `chatterbox-turbo` | Chatterbox | Python sidecar | 2 | 2.8 GB | 3.4 GB | Expressive cloning |
| `qwen3-tts-0.6b` | Qwen3-TTS | Python sidecar | 2 | 2.2 GB | 2.4 GB | Multilingual, 0.6B |

```bash
pex models list                     # exact catalog + install state
pex models pull piper-en-us-lessac  # download a native ONNX model
pex models remove piper-en-us-lessac # delete a downloaded model from disk
pex models setup-worker f5-tts      # provision a uv sidecar (f5-tts | chatterbox | qwen3)
```

Native models land in `~/.local/share/pex/models/<model-id>/` and are checksum-verified when the catalog declares a checksum. Python engines are different: `setup-worker` builds the virtualenv, the engine fetches its own checkpoint on first load, and Pex treats the engine as installed once its model directory exists:

```bash
pex models setup-worker f5-tts
pex voices add narrator --ref ~/voice-samples/narrator.wav \
  --transcript "A short transcript of the reference clip." --engine f5-tts
pex speak --model f5-tts-fp16 --voice narrator "Cloned voices stay on this machine too."
```

### Lifecycle, in one paragraph

A speech request acquires a **lease**, which pins the model while chunks are synthesized. When the lease is dropped, the idle reaper arms a countdown (`idle_unload_secs`, default 60). Expiry shuts the worker down, and `pex unload` forces it immediately. Pausing a speech releases its synthesis lease; after **30 seconds paused** the model is unloaded, and resuming reloads it and continues from the held playback position. The native worker is a separate process group, so Pex can escalate cleanly from `SIGTERM` to `SIGKILL` and never leaves an orphan model process behind.

---

## Integrations

### MCP for coding agents

Point any MCP-capable agent at the stdio server:

```json
{
  "mcpServers": {
    "pex": {
      "command": "pex",
      "args": ["mcp"]
    }
  }
}
```

`pex mcp` starts the daemon automatically the first time a tool needs it (pass `--no-autostart` to disable that). Tool schemas include per-field descriptions, validation, and MCP annotations (`readOnlyHint`, `destructiveHint`), and errors include actionable hints instead of raw socket failures.

| Tool | Purpose |
| --- | --- |
| `speak` | Speak text — `mode`: `interrupt` (default), `enqueue`, or `coalesce`; optional `wait_seconds` (default 30, max 600), `spoken_mode` (`full` \| `concise` \| `summary`), `agent`, and `announce_prefix` |
| `converse` | Speak an agent reply then listen for the user's turn; optional `spoken_mode`, `agent`, and `announce_prefix` |
| `dictate` | Capture one local mic utterance and inject into the focused window (`max_seconds`, `submit`, `inject_mode`) |
| `speak_summary` | Short summary on the default model, tagged with a source |
| `stop_speaking` | Stop playback immediately and cancel pending synthesis |
| `pause_speaking` | Pause mid-playback and keep your place |
| `resume_speaking` | Resume speech paused by `pause_speaking` or ducking |
| `duck_for_dictation` | Pause playback so a dictation tool can take over |
| `get_status` | Daemon/model/playback state as JSON |
| `list_voices` | Curated and cloned voices |
| `synthesize_file` | Render text to WAV offline (`~/` paths expanded; never overwrites unless `overwrite=true`) |

### System tray

While the daemon runs — including one auto-started by an MCP tool call — it registers a StatusNotifierItem tray icon on the session bus (Waybar's tray module, Quickshell, etc.). The icon is **dim** when the daemon is idle and **bright** while speech is active (including paused). Left-click toggles pause/resume; the menu has Pause/Resume, Stop, Open Studio, Read Selection, and Show Mini-Player, and the tooltip shows the current state.

`pex daemon --no-tray` and `pex serve --no-tray` disable it; headless sessions with no session bus skip it automatically.

### OpenAI-compatible speech API

```bash
pex serve   # http://127.0.0.1:8765

curl -s http://127.0.0.1:8765/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "kokoro-82m-int8",
    "input": "Any OpenAI-compatible client can talk to this endpoint.",
    "voice": "af_heart",
    "response_format": "wav"
  }' \
  --output hello.wav
```

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/audio/speech`. Formats: `wav`, `mp3`, `pcm` (raw float32 little-endian).

### Desktop glue

```lua
-- ~/.config/hypr/bindings.lua (Omarchy)
o.bind("SUPER + ALT + R", "Read selection with Pex", "pex trigger read-selection")
o.bind("SUPER + ALT + P", "Pause or resume Pex", "pex trigger toggle")
```

```ini
# Plain Hyprland equivalent
bind = SUPER ALT, R, exec, pex trigger read-selection
bind = SUPER ALT, D, exec, pex trigger dictate
bind = SUPER ALT, P, exec, pex trigger push-to-talk
bind = SUPER ALT, Space, exec, pex trigger ptt-start
bindr = SUPER ALT, Space, exec, pex trigger ptt-stop
bind = SUPER ALT, T, exec, pex trigger toggle
```

`pex trigger dictate` (and `push-to-talk`, unless `--stdout` is passed) injects transcribed text into the focused window on Wayland/X11 (`--submit`, `--mode`, `--no-trailing-space`). Use `pex integrations install all --dry-run` to preview Claude Code, Codex CLI, Antigravity, and T3 Code hook/MCP setups. See [docs/voice-mode.md](docs/voice-mode.md) for Sway, River, KDE/GNOME, and agent hook examples.

Selection capture is careful by design: AT-SPI2 first (no clipboard mutation), then the primary selection, then a clipboard copy fallback that restores the previous clipboard. The fallback is skipped in terminals, because sending `Ctrl+C` there would signal the foreground process.

The daemon also publishes `org.mpris.MediaPlayer2.pex`, so media keys and desktop media widgets control Pex like any other player. For scripts and status bars: `pex status --json`.

---

## Rules & hooks

### Pronunciation and per-app rules — `~/.config/pex/rules.toml`

```toml
[[pronunciations]]
pattern = "k8s"
replacement = "Kubernetes"
is_regex = false
case_sensitive = false

[[app_rules]]
app_id_contains = "kitty"
model_id = "kokoro-82m-int8"
voice = "af_heart"
speed = 1.15
code_block_mode = "summarize"   # skip | summarize | read
strip_markdown = true
inject_mode = "clipboard"       # auto | wtype | clipboard | ydotool | xdotool | clipboard_only
paste_shortcut = "ctrl+shift+v" # ctrl+v | ctrl+shift+v | shift+insert
auto_submit = false
trailing_space = true
spoken_mode = "concise"         # full | concise | summary
```

```bash
pex rules init --force
pex rules test "kubectl get pods on k8s" --app kitty
```

### Sandboxed before-speak hook — `~/.config/pex/pex.config.ts`

A small TypeScript-or-JavaScript file can rewrite, reroute, or skip speech. It runs in an isolated QuickJS runtime with a 16 MB memory cap, a 512 KB stack, and a 1-second deadline.

```ts
interface SpeechContext {
  appId?: string;
  source: string;
  voice: string;
  modelId: string;
  speed: number;
}

export default {
  onBeforeSpeak(text: string, ctx: SpeechContext) {
    if (ctx.appId?.includes("discord")) {
      return { skip: true };
    }
    return {
      text: text.replace(/\bTODO\b/g, "to do"),
      speed: 1.1,
    };
  },
};
```

Return `null`/nothing to pass text through, a string to replace the text, or an object with `text`, `voice`, `modelId`, `speed`, and/or `skip`.

---

## Configuration

`~/.config/pex/config.toml` — every field is optional.

| Key | Default | Meaning |
| --- | --- | --- |
| `default_model` | `kokoro-82m-int8` | The one model used for speech (legacy `default_short_model` / `default_long_model` keys are merged into this on load) |
| `default_voice` | `af_heart` | Initial voice |
| `default_speed` | `1.0` | Initial speed (0.5–3.0 at runtime) |
| `idle_unload_secs` | `60` | Idle time before the model is unloaded |
| `audio_drop_secs` | `5` | Idle time before the audio device is released |
| `unified_memory_floor_mb` | `2560` | Headroom kept free on unified-memory systems |
| `burst_short_max_chars` | `1800` | Text this short is synthesized in one burst |
| `burst_long_window_chars` | `4500` | Window size for long-form synthesis |
| `max_cpu_threads` | *(unset)* | Worker thread override; otherwise cores minus two |
| `hygiene.strip_markdown` | `true` | Remove Markdown syntax before speaking |
| `hygiene.collapse_urls` | `true` | Read URLs as “link to host” |
| `hygiene.code_block_mode` | `summarize` | `skip`, `summarize`, or `read` code fences |
| `dictation_inject_mode` | `auto` | `auto`, `wtype`, `clipboard`, `ydotool`, `xdotool`, or `clipboard_only` |
| `dictation_auto_submit` | `false` | Press Enter automatically after injecting dictated text |
| `dictation_trailing_space` | `true` | Append a trailing space after non-empty injected dictation |
| `dictation_restore_clipboard` | `true` | Restore previous clipboard contents after clipboard-based injection |
| `dictation_voice_commands` | `true` | Recognize trailing submit (`send it`, `submit`, `submit that`, `press enter`, `hit enter`) and cancel (`scratch that`, `cancel dictation`, `never mind`, `discard that`) commands |
| `dictation_strip_fillers` | `true` | Remove standalone hesitation fillers (`um`, `umm`, `uh`, `uhh`, `er`, `erm`, `ah`) |
| `dictation_dictionary` | `{}` | Single-pass word-boundary replacements (`pex dict list\|add\|remove`) |
| `earcons_enabled` | `true` | Play subtle audio cues for voice state transitions |
| `spoken_mode` | `full` | Coding-agent reply verbosity: `full`, `concise`, or `summary` |
| `agent_reply_max_sentences` | `3` | Sentence cap when `spoken_mode = "concise"` (`0` = unlimited) |
| `agent_announce_prefix` | `false` | Prepend `"<Agent> finished: "` to coding-agent replies |
| `agent_profiles` | `{}` | Per-agent `[agent_profiles.<id>]` overrides (`voice`, `speed`, `model`, `spoken_mode`, `announce_prefix`) |
| `inject_offer_settle_ms` | `30` | Delay after clipboard write before paste (Electron/Chromium apps floor defaults at `50 ms`) |
| `inject_restore_settle_ms` | `150` | Delay after paste before clipboard restore (Electron/Chromium apps floor defaults at `220 ms`) |
| `inject_submit_settle_ms` | `60` | Delay after paste before sending Return on auto-submit |
| `streaming_partials` | `false` | Emit live rolling-window partial captions while capturing speech |

<details>
<summary><b>Full default config.toml</b></summary>

```toml
default_model = "kokoro-82m-int8"
default_voice = "af_heart"
default_speed = 1.0
idle_unload_secs = 60
audio_drop_secs = 5
unified_memory_floor_mb = 2560
burst_short_max_chars = 1800
burst_long_window_chars = 4500
# max_cpu_threads = 6

[hygiene]
strip_markdown = true
collapse_urls = true
code_block_mode = "summarize"
```

</details>

### Where things live

| Path | Contents |
| --- | --- |
| `~/.config/pex/config.toml` | Runtime configuration |
| `~/.config/pex/rules.toml` | Pronunciation and per-app rules |
| `~/.config/pex/pex.config.ts` | Optional before-speak hook (`.js` also works) |
| `~/.local/share/pex/models/` | Installed models |
| `~/.local/share/pex/voices/voices.json` | Cloned voice profiles |
| `~/.local/share/pex/bookmarks.json` | Per-document reading positions |
| `~/.local/share/pex/venvs/` | Python sidecar environments |
| `$XDG_RUNTIME_DIR/pex/pex.sock` | Daemon socket |

---

## Architecture

```mermaid
flowchart LR
  subgraph clients["Clients"]
    cli["pex CLI"]
    ui["Studio + mini-player"]
    mcp["MCP agents"]
    api["OpenAI-compatible clients"]
  end

  subgraph daemon["pex daemon"]
    sock["Unix socket<br/>length-prefixed JSON"]
    text["Text pipeline<br/>hygiene · rules · hooks"]
    life["Model lifecycle<br/>leases · idle offload"]
    audio["Audio engine<br/>queue · resample · WSOLA"]
  end

  native["Native worker<br/>Kokoro · Piper (ONNX)"]
  python["Python sidecar<br/>F5-TTS · Chatterbox · Qwen3"]
  out["speakers<br/>WAV · MP3 · M4B"]

  cli --> sock
  ui --> sock
  mcp --> sock
  api --> sock
  sock --> text --> life
  life --> native
  life --> python
  native --> audio
  python --> audio
  audio --> out

  classDef client fill:#161618,stroke:#3e3e42,color:#e5e2e1
  classDef pex fill:#0f1712,stroke:#55ee71,color:#e5e2e1
  classDef worker fill:#101312,stroke:#2c2c2e,color:#9a9a9e
  class cli,ui,mcp,api client
  class sock,text,life,audio pex
  class native,python,out worker
```

### Workspace

| Crate | Responsibility |
| --- | --- |
| `pex-core` | Config, curated catalog, hardware tiers, model download + checksums, IPC framing, lifecycle leases, voice profiles, chunk/burst planning |
| `pex-text` | Markdown/HTML/URL/EPUB/PDF ingestion, text hygiene, rules, bookmarks, sandboxed QuickJS hooks |
| `pex-audio` | cpal output, resampling, WSOLA time-stretch, transport queue, WAV/MP3/M4B export |
| `pex-platform` | Active-window detection (Hyprland, Sway, niri, X11), selection capture, MPRIS2 |
| `pex-daemon` | Unix-socket server, axum HTTP API, worker supervision, speech orchestration |
| `pex-worker-native` | ONNX worker for Kokoro and Piper, pure-Rust English G2P/tokenizers, misaki/espeak bridge |
| `pex-ui` | Rune-based mini-player and Studio window |
| `pex-mcp` | Stdio JSON-RPC MCP frontend |
| `pex-cli` | The `pex` binary |
| `workers/pex-py-worker` | Optional Python sidecars for cloning-capable engines |

### Design notes

- **One owner for audio.** The daemon owns playback and model processes; CLI, UI, MCP, and HTTP are stateless clients.
- **Length-prefixed worker protocol.** A 4-byte little-endian length + JSON header describes each message; PCM travels as a raw `f32` frame, so audio never gets base64-encoded or copied through text.
- **Admission, not hope.** Before loading, Pex re-reads live `MemAvailable`, accounts for a unified-memory floor, and can fall back to CPU or refuse rather than swap-thrash your desktop.
- **Keep paragraph context.** Each paragraph is synthesized as one utterance and is the unit for previous/next navigation. Short text plays in one burst; long text uses adaptive windows.
- **Hooks are guests.** User JavaScript never gets the worker, the filesystem, or unbounded time.
- **Export is a pipeline.** WAV is written directly; MP3 and M4B go through ffmpeg with FFMETADATA1 chapter markers.

---

## Development

```bash
cargo fmt --all
cargo clippy --workspace --all-targets
cargo test
cargo run -p pex-cli -- doctor
```

Handy for CI and machines without models or a sound card:

```bash
cargo run -p pex-cli -- daemon --test-synth --headless-audio
cargo run -p pex-cli -- synth "smoke test" --output /tmp/smoke.wav --test-synth
```

The unit suite covers catalog and hardware admission, chunk planning, lifecycle, IPC framing, ingestion, rules, hooks, capture priority, audio export, MCP schemas, and CLI parsing.

Contributions are welcome — keep changes focused, add a test where behavior is non-obvious, and run the three commands above before opening a PR.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| No audio from the daemon | Check `pex status`; verify a model is installed and `audio_stream_active` is true. `--headless-audio` intentionally produces no sound. |
| `model not installed locally` | `pex setup`, or `pex models pull <id>` |
| MP3/M4B export fails | Install ffmpeg with `libmp3lame` and an AAC encoder |
| Selection capture returns nothing | Install `wl-clipboard` (Wayland) or `xclip` (X11); ensure AT-SPI is enabled for the app |
| Python engines will not load | `pex models setup-worker f5-tts` (or `chatterbox` / `qwen3`); requires `uv` |
| Daemon already running / stale socket | `pex status`; remove `$XDG_RUNTIME_DIR/pex/pex.sock` only after confirming no daemon is alive |
| First build is very slow | Expected: Rune, wgpu, and ONNX Runtime are part of the graph. Later builds are incremental. |

Need a machine-readable snapshot for a bug report?

```bash
pex status --json
pex doctor --json
```

---

## License

MIT, as declared in the workspace manifest. Pex is pre-1.0; pin a commit if you depend on its IPC or file formats.

<div align="center">
  <sub>Built with Rust, cpal, Rune, zbus, and a stubborn preference for keeping your words on your own disk.</sub>
</div>
