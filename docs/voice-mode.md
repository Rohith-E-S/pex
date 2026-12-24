# Pex Local Voice Mode — Quick Start Guide

Talk to any AI agent using **100% local TTS + STT** (zero cloud API cost), and read selected text aloud from any app.

---

## 1. Two-Minute Setup

```bash
# Non-interactive recommended English voice setup (Kokoro + Moonshine Tiny + Silero VAD):
pex setup --voice --yes

# Or pick a language profile:
pex setup --voice --lang eu     # Parakeet TDT v3 INT8 (25 European langs, built-in punctuation)
pex setup --voice --lang en     # Moonshine Tiny (~32 MB, fastest CPU, MIT)
pex setup --voice --lang max    # Cohere Transcribe Q4F16 (14 langs, Apache-2.0, GPU/fast CPU)
pex setup --voice --lang cjk    # SenseVoice Small (zh/en/ja/ko/yue, Wave 1C)
pex setup --voice --lang multi  # Dolphin Base (40+ langs incl. hi/ar/th/vi, Wave 1C)
```

Verify everything is healthy with actionable one-line fixes:

```bash
pex doctor
```

---

## 2. Which Local STT Model Should I Pick?

Pex aligns its STT catalog with [`peteonrails/voxtype`](https://github.com/peteonrails/voxtype) (pinned HuggingFace commits, byte sizes, and SHA-256 digests). Run `pex models list` to see exact tags (`[punct]`, `[CPU on AMD GPU]`, `[non-commercial]`).

| Goal | Model ID | Notes |
| --- | --- | --- |
| Fastest English on laptop CPU | `moonshine-tiny-onnx` | ~32 MB quantized, MIT, variable-length audio |
| Balanced English on CPU | `moonshine-base-onnx` | ~251 MB, MIT |
| Best English + punctuation | `parakeet-tdt-0.6b-v2-int8` | ~646 MB, CC-BY-4.0, built-in punctuation |
| Best European (25 langs) + punctuation | `parakeet-tdt-0.6b-v3-int8` | ~660 MB, CC-BY-4.0, built-in punctuation |
| Highest accuracy (14 langs) | `cohere-transcribe-q4f16` | ~1.5 GB, Apache-2.0, `TranscriptMode::Clean` |
| CJK + English + ITN *(Wave 1C)* | `sensevoice-small` | ~239 MB, CPU on AMD MIGraphX |
| Hindi / Arabic / Thai / Vietnamese *(Wave 1C)* | `dolphin-base` | ~104 MB, 40+ langs + 22 zh dialects |
| Multilingual Whisper *(Wave 1C)* | `whisper-tiny-en-onnx`, `whisper-base-en-onnx` | Pinned ONNX exports |

> Multilingual Moonshine models (`base-ja`, `base-zh`, `tiny-ko`, `tiny-ar`) use the non-commercial Community License and are labeled `[non-commercial]` in `pex models list`.

---

## 3. Connect Your AI Agent (MCP)

Add this entry to your MCP client config (Claude Code, Cursor, Codex, Gemini CLI, etc.):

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

### Exposed MCP Voice Tools
- `converse` — speak an agent reply with conversational chunking, then listen for the user's turn.
- `speak` — speak text (respects speed, voice, rules, and markdown hygiene).
- `listen` — capture one local mic turn (VAD-segmented, echo-suppressed).
- `interrupt` — barge-in immediately (stops playback and switches to listening).
- `unduck` / `set_speed` / `list_models` — fine-grained session control.

### Prompt Hint for Natural Voice Agents
Tell your agent:
> *"When voice mode is active, reply concisely in natural spoken sentences. Avoid reading raw URLs, stack traces, or long code blocks aloud."*

### OpenAI-Compatible Local HTTP API
Start the daemon with `--http 127.0.0.1:8787`:
- `POST /v1/audio/speech` — TTS (`wav`, `mp3`, or `pcm` `s16le` @ 24 kHz)
- `POST /v1/audio/transcriptions` — STT (WAV or raw `audio/pcm` `s16le` @ 16 kHz, 16 MiB cap)
- `GET /v1/voice/events` — long-poll voice state & transcript events

---

## 4. Desktop Hotkeys (Wayland & X11)

**Hyprland** (`~/.config/hypr/hyprland.conf`):
```ini
bind = SUPER ALT, R, exec, pex trigger read-selection
bind = SUPER ALT, V, exec, pex trigger voice-toggle
bind = SUPER ALT, P, exec, pex trigger push-to-talk
```

**Sway** (`~/.config/sway/config`):
```text
bindsym $mod+Mod1+r exec pex trigger read-selection
bindsym $mod+Mod1+v exec pex trigger voice-toggle
bindsym $mod+Mod1+p exec pex trigger push-to-talk
```

**River** (`~/.config/river/init`):
```sh
riverctl map normal Super+Alt R spawn 'pex trigger read-selection'
riverctl map normal Super+Alt V spawn 'pex trigger voice-toggle'
riverctl map normal Super+Alt P spawn 'pex trigger push-to-talk'
```

**KDE Plasma / GNOME:** Create custom shortcuts pointing to:
- `pex trigger read-selection` (read highlighted text aloud)
- `pex trigger voice-toggle` (start/interrupt voice turn)
- `pex trigger push-to-talk` (capture one spoken turn)

---

## 5. Everyday Commands & Recovery

```bash
pex voice                    # interactive loop (/listen, /interrupt, /mute, /unmute, /speed 1.2, /retry, /quit)
pex listen                   # capture & transcribe one spoken turn
pex transcribe clip.wav      # transcribe a local WAV file offline (64 MiB cap)
pex config show              # print current config.toml settings
pex config set duck_gain 0.15
pex config set default_stt_model parakeet-tdt-0.6b-v3-int8
pex config set streaming_partials false
pex interrupt                # cut playback immediately
pex doctor                   # grouped diagnostics with Fix: lines
pex doctor --bench           # local VAD, resampling, and echo-gate latency check
```

### Floating Voice HUD Shortcuts
- `Space` — pause/resume (or replay last text)
- `m` — mute/unmute microphone
- `i` — interrupt playback and listen (barge-in)
- `[` / `]` — step playback speed ±0.1× (2 s toast, persisted)
- `s` — stop playback
- `Esc` / `q` — hide HUD only (playback continues until Stop, Interrupt, or tray Stop)

- **Muted mic safeguard:** `listen` detects 5 s of exact digital silence and stops with a clear message instead of hanging.
- **Speaker echo safeguard:** `AdaptiveEchoGuard` adapts to room noise floor and emits a one-time hint to try `push_to_talk` or headphones after repeated brief echo false triggers.
- **Failed recordings never lost:** up to 20 failed utterances are saved privately (`0600`) under `$XDG_STATE_HOME/pex/failed-audio/` — retry anytime with `/retry` or `pex transcribe <file>`.

---

## 6. Slim Builds & Packaging

The default `pex-worker-native` build enables `onnx` (Kokoro, Piper, Moonshine, Silero VAD) and `parakeet` (Parakeet TDT v2/v3, Cohere Transcribe). Packagers targeting minimal CPU-only installs can omit `parakeet-rs`:

```bash
cargo build -p pex-worker-native --release --no-default-features --features moonshine
```

Remaining optional items requiring real hardware or upstream ecosystem work: `parakeet-unified-en-0.6b` cache-aware streaming execution, physical mic/Bluetooth HFP/A2DP & CUDA/ROCm validation, workspace-level feature-gating of Studio/EPUB/PDF/Python sidecars, and re-evaluating the pinned `anomalyco/rune` dependency graph once upstream releases align.

---

## 7. Expressive, Human-Like Voices (Stop Sounding Robotic)

Pex defaults to `tts_style_preset = "conversational"` and `natural_pauses = true`. Choose the TTS tier matching your hardware:

| Hardware | Best Expressive Engine | Why It Sounds Human |
| --- | --- | --- |
| **GPU (4 GB+ VRAM)** | `chatterbox-expressive` or `chatterbox-turbo` *(MIT)* | Full emotion **`exaggeration`** + **`cfg_weight`** pacing control; Turbo supports native `[laugh]`, `[chuckle]`, `[sigh]`, `[gasp]` tags! |
| **GPU (23 langs incl. Hindi)** | `chatterbox-multilingual` *(MIT)* | Zero-shot expressive cloning across 23 languages. |
| **GPU (10 langs, Apache-2.0)** | `qwen3-tts-1.7b-customvoice` / `qwen3-tts-1.7b-voicedesign` | Natural-language **`instruct`** emotion/prosody prompts (e.g. `"Warm, lively, with gentle pauses"`). |
| **CPU only (no Python)** | `kokoro-82m-int8` / `kokoro-82m-fp32` | Blend voices for warmer timbre (e.g. `af_heart:0.65+af_bella:0.35`) + automatic punctuation-aware breath pauses. |

### Quick Tuning Commands
```bash
# Switch global style preset (natural | conversational | expressive | calm | storyteller)
pex config set tts_style_preset expressive

# Fine-tune Chatterbox emotion & pacing
pex config set tts_exaggeration 0.75
pex config set tts_cfg_weight 0.35
pex config set tts_temperature 0.9

# Direct Qwen3-TTS emotion/prosody in plain English
pex config set tts_instruct "Speak warmly like a close friend with natural intonation and pauses."

# Warm Kokoro CPU blend (no GPU needed)
pex config set default_voice "af_heart:0.65+af_bella:0.35"
pex config set natural_pauses true
```

