#!/usr/bin/env python3
"""Length-prefixed JSON/PCM worker for Pex. Protocol output is stdout only."""

from __future__ import annotations

import array
import gc
import hashlib
import importlib
import json
import math
import os
import struct
import sys
from typing import Any

SAMPLE_RATE = 24000
MAX_FRAME_BYTES = 64 * 1024 * 1024
_loaded_model: str | None = None
_backend: str | None = None
_engine: Any = None
_torch: Any = None
_test_mode = False
# Buffered writer over a dup of the real stdout fd. At startup fd 1 is
# redirected to stderr (see `_init_protocol_writer`), so engine libraries
# printing to stdout can never corrupt protocol framing; protocol frames
# go to the saved fd, which is the same pipe the client reads.
_protocol_writer: Any = None


def _init_protocol_writer() -> None:
    global _protocol_writer
    if _protocol_writer is not None:
        return
    try:
        saved_fd = os.dup(1)
    except OSError:
        _protocol_writer = sys.stdout.buffer
        return
    try:
        os.dup2(2, 1)
    except OSError:
        pass
    _protocol_writer = os.fdopen(saved_fd, "wb")


def _read_exact(stream: Any, size: int) -> bytes | None:
    data = bytearray()
    while len(data) < size:
        part = stream.read(size - len(data))
        if not part:
            return None
        data.extend(part)
    return bytes(data)


def read_frame(stream: Any) -> bytes | None:
    header = _read_exact(stream, 4)
    if header is None:
        return None
    length = struct.unpack("<I", header)[0]
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"frame exceeds {MAX_FRAME_BYTES} bytes")
    return _read_exact(stream, length)


def write_raw_frame(payload: bytes) -> None:
    if len(payload) > 0xFFFFFFFF:
        raise ValueError("frame too large")
    out = _protocol_writer if _protocol_writer is not None else sys.stdout.buffer
    out.write(struct.pack("<I", len(payload)))
    out.write(payload)
    out.flush()


def write_json(message: dict[str, Any]) -> None:
    write_raw_frame(json.dumps(message, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _engine_for_model(model_id: str) -> tuple[str, str] | None:
    for prefix, label, module in (
        ("f5-tts-", "f5-tts", "f5_tts"),
        ("chatterbox-", "chatterbox", "chatterbox"),
        ("qwen3-tts-", "qwen3", "qwen_tts"),
    ):
        if model_id.startswith(prefix):
            return label, module
    return None


def _select_device(use_gpu: bool) -> str:
    if not use_gpu or _torch is None:
        return "cpu"
    if _torch.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(_torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _load_model(request: dict[str, Any]) -> dict[str, Any]:
    global _loaded_model, _backend, _engine, _torch, _test_mode
    model_id = str(request.get("model_id", ""))
    use_gpu = bool(request.get("use_gpu", False))
    target = _engine_for_model(model_id)
    if target is None:
        return {"type": "error", "message": f"Unsupported Python worker model: {model_id}"}
    label, module_name = target
    _unload()
    _test_mode = request.get("model_dir") == "__test__" or os.environ.get("PEX_WORKER_TEST_SYNTH") == "1"
    if _test_mode:
        _loaded_model, _backend = model_id, "test"
        return {"type": "loaded", "model_id": model_id, "sample_rate": SAMPLE_RATE, "backend": _backend}
    try:
        _torch = importlib.import_module("torch")
    except Exception:
        _torch = None
    device = _select_device(use_gpu)
    try:
        if module_name == "f5_tts":
            from f5_tts.api import F5TTS  # type: ignore

            _engine = F5TTS(model="F5TTS_v1_Base", device=device)
            rate = SAMPLE_RATE
        elif module_name == "chatterbox":
            from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore

            _engine = ChatterboxTurboTTS.from_pretrained(device=device)
            rate = int(getattr(_engine, "sr", SAMPLE_RATE))
        else:
            from qwen_tts import Qwen3TTSModel  # type: ignore

            kwargs: dict[str, Any] = {"device_map": device}
            if _torch is not None and device != "cpu":
                kwargs["dtype"] = _torch.bfloat16
            _engine = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base", **kwargs)
            rate = SAMPLE_RATE
    except ImportError as exc:
        _engine = None
        return {
            "type": "error",
            "message": f"The {label} Python engine is unavailable ({exc}). Install it with `pex models setup-worker {label}`.",
        }
    except Exception as exc:
        _engine = None
        return {
            "type": "error",
            "message": f"Failed to load the {label} Python engine ({type(exc).__name__}): {exc}",
        }
    _loaded_model, _backend = model_id, label
    return {"type": "loaded", "model_id": model_id, "sample_rate": rate, "backend": label}


def _reference_seed(reference: Any) -> bytes:
    if not reference:
        return b""
    if isinstance(reference, bytes):
        return reference
    value = os.fspath(reference) if isinstance(reference, os.PathLike) else str(reference)
    try:
        with open(value, "rb") as source:
            return source.read()
    except (OSError, ValueError):
        return value.encode("utf-8", errors="replace")


def _synthesize_test(request: dict[str, Any]) -> bytes:
    text = str(request.get("text", ""))
    try:
        speed = float(request.get("speed", 1.0))
    except (TypeError, ValueError):
        speed = 1.0
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be a finite positive number")
    # 80 ms per character gives test frames a measurable duration while keeping
    # short protocol tests small. Clamp the duration against pathological input.
    duration = min(max(len(text) * 0.08 / speed, 0.04), 30.0)
    count = max(1, round(duration * SAMPLE_RATE))
    seed = hashlib.sha256(_reference_seed(request.get("reference_audio"))).digest()
    phase = int.from_bytes(seed[:4], "little") / 2**32 * math.tau
    frequency = 180.0 + (int.from_bytes(seed[4:8], "little") % 160)
    samples = array.array("f")
    for index in range(count):
        envelope = min(1.0, index / 240.0, (count - index) / 240.0)
        samples.append(0.18 * envelope * math.sin(math.tau * frequency * index / SAMPLE_RATE + phase))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _waveform_to_f32_le(wav: Any) -> bytes:
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().float().numpy()
    if hasattr(wav, "squeeze"):
        wav = wav.squeeze()
    if hasattr(wav, "astype") and hasattr(wav, "tobytes"):
        import numpy as np  # type: ignore

        arr = np.asarray(wav, dtype="<f4").reshape(-1)
        return arr.tobytes()
    samples = array.array("f", (float(x) for x in wav))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _synthesize(request: dict[str, Any]) -> tuple[dict[str, Any], bytes | None]:
    if _loaded_model is None:
        return {"type": "error", "message": "No model is loaded"}, None
    if _test_mode:
        pcm = _synthesize_test(request)
        return {"type": "audio_chunk", "sample_rate": SAMPLE_RATE, "pcm_f32_le_bytes": len(pcm)}, pcm
    text = str(request.get("text", ""))
    raw_speed = request.get("speed", 1.0)
    if raw_speed is None:
        raw_speed = 1.0
    try:
        speed = float(raw_speed)
    except (TypeError, ValueError):
        return {"type": "error", "message": "speed must be a finite positive number"}, None
    if not math.isfinite(speed) or speed <= 0:
        return {"type": "error", "message": "speed must be a finite positive number"}, None
    ref_audio = request.get("reference_audio")
    ref_text = request.get("reference_text") or ""
    if _backend == "f5-tts":
        if not ref_audio:
            return {"type": "error", "message": "F5-TTS requires a reference_audio voice clip"}, None
        wav, sr, _ = _engine.infer(ref_file=ref_audio, ref_text=ref_text, gen_text=text, speed=speed)
        pcm = _waveform_to_f32_le(wav)
        return {"type": "audio_chunk", "sample_rate": int(sr), "pcm_f32_le_bytes": len(pcm)}, pcm
    if _backend == "chatterbox":
        kwargs: dict[str, Any] = {}
        if ref_audio:
            kwargs["audio_prompt_path"] = ref_audio
        wav = _engine.generate(text, **kwargs)
        sr = int(getattr(_engine, "sr", SAMPLE_RATE))
        pcm = _waveform_to_f32_le(wav)
        return {"type": "audio_chunk", "sample_rate": sr, "pcm_f32_le_bytes": len(pcm)}, pcm
    if _backend == "qwen3":
        if ref_audio and hasattr(_engine, "generate_voice_clone"):
            wavs, sr = _engine.generate_voice_clone(text=text, language="English", ref_audio=ref_audio, ref_text=ref_text)
        else:
            speaker = str(request.get("voice") or "default")
            wavs, sr = _engine.generate_custom_voice(text=text, language="English", speaker=speaker)
        wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        pcm = _waveform_to_f32_le(wav)
        return {"type": "audio_chunk", "sample_rate": int(sr), "pcm_f32_le_bytes": len(pcm)}, pcm
    return {"type": "error", "message": f"Unknown active backend: {_backend}"}, None


def _unload() -> None:
    global _loaded_model, _backend, _engine, _test_mode
    _loaded_model = None
    _backend = None
    _engine = None
    _test_mode = False
    gc.collect()
    if _torch is not None:
        try:
            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()
        except Exception as exc:  # CUDA may be unavailable or partially initialized.
            print(f"torch CUDA cache cleanup failed: {exc}", file=sys.stderr)


def main() -> int:
    _init_protocol_writer()
    while True:
        try:
            payload = read_frame(sys.stdin.buffer)
            if payload is None:
                _unload()
                return 0
            request = json.loads(payload.decode("utf-8"))
            kind = request.get("type")
            if kind == "load_model":
                response = _load_model(request)
                write_json(response)
            elif kind == "synthesize":
                response, pcm = _synthesize(request)
                write_json(response)
                if pcm is not None:
                    write_raw_frame(pcm)
            elif kind == "shutdown":
                _unload()
                write_json({"type": "bye"})
                return 0
            else:
                write_json({"type": "error", "message": f"Unknown worker request type: {kind}"})
        except Exception as exc:
            print(f"worker request failed: {exc}", file=sys.stderr)
            try:
                write_json({"type": "error", "message": str(exc)})
            except Exception:
                return 1


if __name__ == "__main__":
    raise SystemExit(main())
