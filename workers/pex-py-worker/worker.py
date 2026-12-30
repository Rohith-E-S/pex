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
_engine_variant: str | None = None
_load_options: dict[str, Any] = {}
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
    try:
        _protocol_writer = os.fdopen(saved_fd, "wb")
    except OSError:
        os.close(saved_fd)
        _protocol_writer = sys.stdout.buffer


def _read_exact(stream: Any, size: int, *, allow_clean_eof: bool = False) -> bytes | None:
    data = bytearray()
    while len(data) < size:
        part = stream.read(size - len(data))
        if not part:
            if allow_clean_eof and not data:
                return None
            raise EOFError(f"truncated frame: EOF after {len(data)}/{size} bytes")
        data.extend(part)
    return bytes(data)


def read_frame(stream: Any) -> bytes | None:
    header = _read_exact(stream, 4, allow_clean_eof=True)
    if header is None:
        return None
    length = struct.unpack("<I", header)[0]
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"frame exceeds {MAX_FRAME_BYTES} bytes")
    payload = _read_exact(stream, length)
    assert payload is not None
    return payload


def write_raw_frame(payload: bytes) -> None:
    # The daemon rejects frames over MAX_FRAME_BYTES; emitting a larger one
    # would poison the stream, so fail here before writing anything.
    if len(payload) > MAX_FRAME_BYTES:
        raise ValueError(f"frame exceeds {MAX_FRAME_BYTES} bytes")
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


def _parse_speed(request: dict[str, Any]) -> float:
    raw = request.get("speed", 1.0)
    if isinstance(raw, bool):
        raise ValueError("speed must be a finite positive number")
    try:
        speed = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError("speed must be a finite positive number") from None
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be a finite positive number")
    return min(max(speed, 0.25), 4.0)


def _apply_thread_env(request: dict[str, Any]) -> None:
    threads = request.get("threads")
    if not isinstance(threads, int) or isinstance(threads, bool) or threads <= 0:
        return
    value = str(threads)
    os.environ.setdefault("OMP_NUM_THREADS", value)
    os.environ.setdefault("MKL_NUM_THREADS", value)


def _apply_thread_limit(request: dict[str, Any]) -> None:
    threads = request.get("threads")
    if _torch is None or not isinstance(threads, int) or isinstance(threads, bool) or threads <= 0:
        return
    try:
        _torch.set_num_threads(threads)
    except Exception as exc:  # noqa: BLE001 - best effort; torch may refuse after parallel work started
        print(f"torch thread limit ignored: {exc}", file=sys.stderr)


def _load_qwen_model(variant: str, device: str, model_id: str = "") -> Any:
    from qwen_tts import Qwen3TTSModel  # type: ignore

    kwargs: dict[str, Any] = {"device_map": device}
    if _torch is not None and device != "cpu":
        cuda_bf16 = (
            device == "cuda"
            and callable(getattr(_torch.cuda, "is_bf16_supported", None))
            and _torch.cuda.is_bf16_supported()
        )
        kwargs["dtype"] = _torch.bfloat16 if cuda_bf16 else _torch.float16
    if variant == "voicedesign":
        repo = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    elif "1.7b" in model_id.lower():
        repo = (
            "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
            if variant == "base"
            else "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
        )
    else:
        repo = (
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
            if variant == "base"
            else "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
        )
    return Qwen3TTSModel.from_pretrained(repo, **kwargs)


def _load_model(request: dict[str, Any]) -> dict[str, Any]:
    global _loaded_model, _backend, _engine, _engine_variant, _load_options, _torch, _test_mode
    # A failed load (including an unsupported model id) must leave nothing
    # loaded; otherwise a later synthesize would silently use the old engine.
    _unload()
    model_id = str(request.get("model_id") or "")
    use_gpu = bool(request.get("use_gpu", False))
    target = _engine_for_model(model_id)
    if target is None:
        return {"type": "error", "message": f"Unsupported Python worker model: {model_id}"}
    label, module_name = target
    _test_mode = request.get("model_dir") == "__test__" or os.environ.get("PEX_WORKER_TEST_SYNTH") == "1"
    if _test_mode:
        _loaded_model, _backend = model_id, "test"
        return {"type": "loaded", "model_id": model_id, "sample_rate": SAMPLE_RATE, "backend": _backend}
    # Set BLAS/OpenMP thread caps before importing torch.
    _apply_thread_env(request)
    try:
        _torch = importlib.import_module("torch")
    except Exception as exc:  # noqa: BLE001 - any torch import failure means CPU-only
        print(f"torch import failed (continuing CPU-only): {exc}", file=sys.stderr)
        _torch = None
    try:
        device = _select_device(use_gpu)
        _apply_thread_limit(request)
        if module_name == "f5_tts":
            from f5_tts.api import F5TTS  # type: ignore

            _engine = F5TTS(model="F5TTS_v1_Base", device=device)
            _engine_variant = "base"
            rate = SAMPLE_RATE
        elif module_name == "chatterbox":
            if "multilingual" in model_id.lower():
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore

                _engine = ChatterboxMultilingualTTS.from_pretrained(device=device)
                _engine_variant = "multilingual"
            elif "expressive" in model_id.lower() or "full" in model_id.lower():
                from chatterbox.tts import ChatterboxTTS  # type: ignore

                _engine = ChatterboxTTS.from_pretrained(device=device)
                _engine_variant = "full"
            else:
                from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore

                _engine = ChatterboxTurboTTS.from_pretrained(device=device)
                _engine_variant = "turbo"
            rate = int(getattr(_engine, "sr", SAMPLE_RATE))
        else:
            model_id_lower = model_id.lower()
            if "voicedesign" in model_id_lower:
                _engine_variant = "voicedesign"
            elif bool(request.get("reference_audio")) or "base" in model_id_lower or "clone" in model_id_lower:
                _engine_variant = "base"
            else:
                _engine_variant = "custom"
            _engine = _load_qwen_model(_engine_variant, device, model_id=model_id)
            rate = SAMPLE_RATE
        _load_options = {"device": device, "use_gpu": use_gpu, "model_id": model_id}
    except ImportError as exc:
        _engine = None
        _engine_variant = None
        return {
            "type": "error",
            "message": (
                f"The {label} Python engine is unavailable ({exc}). Install it with `pex models setup-worker {label}`."
            ),
        }
    except Exception as exc:  # noqa: BLE001 - third-party engine load errors are reported, not fatal
        _engine = None
        _engine_variant = None
        return {
            "type": "error",
            "message": f"Failed to load the {label} Python engine ({type(exc).__name__}): {exc}",
        }
    _loaded_model, _backend = model_id, label
    return {"type": "loaded", "model_id": model_id, "sample_rate": rate, "backend": label}


MAX_REFERENCE_BYTES = 16 * 1024 * 1024


def _reference_seed(reference: Any) -> bytes:
    if not reference:
        return b""
    if isinstance(reference, bytes):
        return reference
    value = os.fspath(reference) if isinstance(reference, os.PathLike) else str(reference)
    if not os.path.isfile(value):
        return value.encode("utf-8", errors="replace")
    try:
        with open(value, "rb") as source:
            data = source.read(MAX_REFERENCE_BYTES + 1)
    except OSError:
        return value.encode("utf-8", errors="replace")
    if len(data) > MAX_REFERENCE_BYTES:
        raise ValueError(f"reference audio exceeds {MAX_REFERENCE_BYTES} bytes")
    return data


def _synthesize_test(request: dict[str, Any]) -> bytes:
    text = str(request.get("text", ""))
    speed = _parse_speed(request)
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
        # numpy arrives with the engine packages (torch etc.); it is not a
        # direct dependency of this worker.
        import numpy as np  # type: ignore

        arr = np.asarray(wav, dtype="<f4")
        if arr.ndim > 2:
            raise ValueError(f"expected mono/multi-channel waveform, got shape {arr.shape}")
        if arr.ndim == 2:
            if arr.shape[0] == 0 or arr.shape[1] == 0:
                raise ValueError("waveform has no channels")
            # Detect channels-first (C, N) vs channels-last (N, C) and downmix.
            if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                arr = arr.mean(axis=0) if arr.shape[0] > 1 else arr.reshape(-1)
            else:
                arr = arr.mean(axis=1) if arr.shape[1] > 1 else arr.reshape(-1)
        else:
            arr = arr.reshape(-1)
        if not np.isfinite(arr).all():
            raise ValueError("engine produced non-finite samples")
        return arr.astype("<f4", copy=False).tobytes()
    samples = array.array("f", (float(x) for x in wav))
    if not all(math.isfinite(sample) for sample in samples):
        raise ValueError("engine produced non-finite samples")
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _audio_response(sample_rate: int, pcm: bytes) -> tuple[dict[str, Any], bytes | None]:
    if len(pcm) > MAX_FRAME_BYTES:
        return {
            "type": "error",
            "message": f"synthesized PCM exceeds {MAX_FRAME_BYTES} bytes ({len(pcm)})",
        }, None
    return {"type": "audio_chunk", "sample_rate": int(sample_rate), "pcm_f32_le_bytes": len(pcm)}, pcm


def _inference_ctx() -> Any:
    if _torch is not None and callable(getattr(_torch, "inference_mode", None)):
        return _torch.inference_mode()
    from contextlib import nullcontext

    return nullcontext()


def _accepted_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """Pass only kwargs supported by the installed engine version."""
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {k: v for k, v in candidates.items() if v is not None}
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return {k: v for k, v in candidates.items() if v is not None}
    return {k: v for k, v in candidates.items() if v is not None and k in params}


def _optional_float(request: dict[str, Any], key: str, low: float, high: float) -> float | None:
    raw = request.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be a finite number")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a finite number") from None
    if not math.isfinite(value) or value < low or value > high:
        raise ValueError(f"{key} must be in [{low}, {high}], got {value}")
    return value


_CHATTERBOX_LANG_IDS: dict[str, str] = {
    "arabic": "ar",
    "chinese": "zh",
    "mandarin": "zh",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hebrew": "he",
    "hindi": "hi",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "malay": "ms",
    "norwegian": "no",
    "polish": "pl",
    "portuguese": "pt",
    "russian": "ru",
    "spanish": "es",
    "swahili": "sw",
    "swedish": "sv",
    "turkish": "tr",
}


def _chatterbox_lang_id(language: str) -> str:
    norm = language.strip().lower()
    if not norm:
        return "en"
    if norm in _CHATTERBOX_LANG_IDS:
        return _CHATTERBOX_LANG_IDS[norm]
    base = norm.replace("_", "-").split("-", 1)[0]
    if base in _CHATTERBOX_LANG_IDS:
        return _CHATTERBOX_LANG_IDS[base]
    if len(base) == 2 and base.isalpha():
        return base
    return "en"


def _clear_torch_cache() -> None:
    if _torch is not None:
        try:
            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001 - CUDA may be unavailable or partially initialized.
            print(f"torch CUDA cache cleanup failed: {exc}", file=sys.stderr)
        mps = getattr(getattr(_torch, "backends", None), "mps", None)
        if mps is not None:
            try:
                if mps.is_available() and callable(getattr(getattr(_torch, "mps", None), "empty_cache", None)):
                    _torch.mps.empty_cache()
            except Exception as exc:  # noqa: BLE001 - MPS may be unavailable or partially initialized.
                print(f"torch MPS cache cleanup failed: {exc}", file=sys.stderr)


def _switch_qwen_variant(target_variant: str, device: str, model_id: str) -> None:
    global _loaded_model, _backend, _engine, _engine_variant
    # Release the previous variant before loading the replacement so two
    # full Qwen3 models do not coexist in GPU VRAM.
    _engine = None
    _engine_variant = None
    gc.collect()
    _clear_torch_cache()
    try:
        _engine = _load_qwen_model(target_variant, device, model_id=model_id)
        _engine_variant = target_variant
    except Exception:
        _loaded_model = None
        _backend = None
        _engine = None
        _engine_variant = None
        raise


def _synthesize(request: dict[str, Any]) -> tuple[dict[str, Any], bytes | None]:
    global _engine, _engine_variant
    if _loaded_model is None:
        return {"type": "error", "message": "No model is loaded"}, None
    if _test_mode:
        try:
            pcm = _synthesize_test(request)
        except ValueError as exc:
            return {"type": "error", "message": str(exc)}, None
        return _audio_response(SAMPLE_RATE, pcm)
    raw_text = request.get("text")
    text = raw_text.strip() if isinstance(raw_text, str) else ""
    if not text:
        return {"type": "error", "message": "text must not be empty"}, None
    try:
        speed = _parse_speed(request)
        exaggeration = _optional_float(request, "exaggeration", 0.25, 2.0)
        cfg_weight = _optional_float(request, "cfg_weight", 0.0, 1.0)
        temperature = _optional_float(request, "temperature", 0.05, 2.0)
    except ValueError as exc:
        return {"type": "error", "message": str(exc)}, None
    instruct = str(request.get("instruct") or "").strip() or None
    ref_audio = request.get("reference_audio")
    if ref_audio is not None:
        ref_audio = str(ref_audio)
        if not ref_audio or not os.path.isfile(ref_audio):
            return {"type": "error", "message": f"reference_audio file not found: {ref_audio}"}, None
    ref_text = str(request.get("reference_text") or "").strip()
    language = str(request.get("language") or "English").strip() or "English"
    with _inference_ctx():
        if _backend == "f5-tts":
            if not ref_audio:
                return {"type": "error", "message": "F5-TTS requires a reference_audio voice clip"}, None
            wav, sr, _ = _engine.infer(ref_file=ref_audio, ref_text=ref_text, gen_text=text, speed=speed)
            return _audio_response(int(sr), _waveform_to_f32_le(wav))
        if _backend == "chatterbox":
            raw_kwargs: dict[str, Any] = {
                "audio_prompt_path": ref_audio,
                "exaggeration": exaggeration,
                "cfg_weight": cfg_weight,
                "temperature": temperature,
            }
            if _engine_variant == "multilingual":
                raw_kwargs["language_id"] = _chatterbox_lang_id(language)
            kwargs = _accepted_kwargs(_engine.generate, raw_kwargs)
            wav = _engine.generate(text, **kwargs)
            sr = int(getattr(_engine, "sr", SAMPLE_RATE))
            return _audio_response(sr, _waveform_to_f32_le(wav))
        if _backend == "qwen3":
            device = str(_load_options.get("device", "cpu"))
            model_id = str(_load_options.get("model_id", ""))
            if _engine_variant == "voicedesign":
                vd_kwargs = _accepted_kwargs(
                    _engine.generate_voice_design,
                    {"text": text, "language": language, "instruct": instruct},
                )
                wavs, sr = _engine.generate_voice_design(**vd_kwargs)
            elif ref_audio:
                if _engine_variant != "base":
                    _switch_qwen_variant("base", device, model_id)
                clone_kwargs: dict[str, Any] = {
                    "text": text,
                    "language": language,
                    "ref_audio": ref_audio,
                    "ref_text": ref_text,
                }
                if not ref_text:
                    clone_kwargs["x_vector_only_mode"] = True
                wavs, sr = _engine.generate_voice_clone(**clone_kwargs)
            else:
                if _engine_variant != "custom":
                    _switch_qwen_variant("custom", device, model_id)
                speaker = str(request.get("voice") or "default")
                cv_kwargs = _accepted_kwargs(
                    _engine.generate_custom_voice,
                    {
                        "text": text,
                        "language": language,
                        "speaker": speaker,
                        "instruct": instruct,
                    },
                )
                wavs, sr = _engine.generate_custom_voice(**cv_kwargs)
            if isinstance(wavs, (list, tuple)):
                if not wavs:
                    return {"type": "error", "message": "Qwen3 engine returned no audio"}, None
                wav = wavs[0]
            else:
                wav = wavs
            return _audio_response(int(sr), _waveform_to_f32_le(wav))
    return {"type": "error", "message": f"Unknown active backend: {_backend}"}, None


def _unload() -> None:
    global _loaded_model, _backend, _engine, _engine_variant, _load_options, _test_mode
    _loaded_model = None
    _backend = None
    _engine = None
    _engine_variant = None
    _load_options = {}
    _test_mode = False
    gc.collect()
    _clear_torch_cache()


def main() -> int:
    _init_protocol_writer()
    while True:
        try:
            payload = read_frame(sys.stdin.buffer)
        except (ValueError, EOFError) as exc:
            # Framing is lost (oversize/truncated frame): the remaining bytes
            # cannot be reinterpreted as new frames without desync, so exit
            # and let the daemon restart the worker instead of busy-looping.
            print(f"worker framing error: {exc}", file=sys.stderr)
            return 1
        if payload is None:
            _unload()
            return 0
        try:
            request = json.loads(payload.decode("utf-8"))
            if not isinstance(request, dict):
                write_json({"type": "error", "message": "request must be a JSON object"})
                continue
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
        except Exception as exc:  # noqa: BLE001 - one bad request must not kill the worker
            print(f"worker request failed: {exc}", file=sys.stderr)
            try:
                write_json({"type": "error", "message": str(exc)})
            except Exception:  # noqa: BLE001 - stdout is gone; nothing left to report on
                return 1


if __name__ == "__main__":
    raise SystemExit(main())
