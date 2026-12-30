import json
import os
import select
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WORKER = Path(__file__).with_name("worker.py")
# Must match MAX_FRAME_BYTES in worker.py.
MAX_FRAME_BYTES = 64 * 1024 * 1024
READ_TIMEOUT_SECS = 10


def frame(payload: bytes) -> bytes:
    return struct.pack("<I", len(payload)) + payload


def request(kind: str, **fields: object) -> bytes:
    return frame(json.dumps({"type": kind, **fields}).encode("utf-8"))


def _read_exact(stream: object, size: int) -> bytes:
    fd = stream.fileno()  # type: ignore[attr-defined]
    data = bytearray()
    while len(data) < size:
        ready, _, _ = select.select([fd], [], [], READ_TIMEOUT_SECS)
        if not ready:
            raise AssertionError(f"timed out reading frame ({len(data)}/{size} bytes)")
        part = os.read(fd, size - len(data))
        if not part:
            raise AssertionError(f"worker closed stdout mid-frame ({len(data)}/{size} bytes)")
        data.extend(part)
    return bytes(data)


def read_frame(stream: object) -> bytes:
    header = _read_exact(stream, 4)
    length = struct.unpack("<I", header)[0]
    return _read_exact(stream, length)


class WorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        env = os.environ.copy()
        env["PEX_WORKER_TEST_SYNTH"] = "1"
        self.process = subprocess.Popen(
            [sys.executable, str(WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        self.stdin = self.process.stdin
        self.stdout = self.process.stdout
        self.stdin.write(request("load_model", model_id="f5-tts-test", model_dir="/unused", use_gpu=False, threads=1))
        self.stdin.flush()
        self.loaded = json.loads(read_frame(self.stdout))

    def tearDown(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None:
                stream.close()

    def synthesize(
        self, text: str, speed: float = 1.0, reference_audio: str | None = None
    ) -> tuple[dict[str, object], bytes]:
        assert self.process.stdin is not None
        self.stdin.write(
            request(
                "synthesize",
                text=text,
                voice="reference",
                speed=speed,
                reference_audio=reference_audio,
                reference_text=None,
            )
        )
        self.stdin.flush()
        response = json.loads(read_frame(self.stdout))
        if response.get("type") != "audio_chunk":
            return response, b""
        pcm = read_frame(self.stdout)
        return response, pcm

    def send_raw(self, payload: bytes) -> dict[str, object]:
        self.stdin.write(frame(payload))
        self.stdin.flush()
        return json.loads(read_frame(self.stdout))  # type: ignore[no-any-return]

    def test_load_model(self) -> None:
        self.assertEqual(
            self.loaded, {"type": "loaded", "model_id": "f5-tts-test", "sample_rate": 24000, "backend": "test"}
        )

    def test_synthesize_pcm_frame_and_reference_seed(self) -> None:
        response, pcm = self.synthesize("hello there", reference_audio="reference-A")
        _, other_pcm = self.synthesize("hello there", reference_audio="reference-B")
        self.assertEqual(response["type"], "audio_chunk")
        self.assertEqual(response["sample_rate"], 24000)
        self.assertEqual(response["pcm_f32_le_bytes"], len(pcm))
        self.assertGreater(len(pcm), 0)
        self.assertEqual(len(pcm) % 4, 0)
        self.assertNotEqual(pcm, other_pcm)

    def test_speed_scales_duration_inversely(self) -> None:
        _, normal = self.synthesize("duration check", speed=1.0)
        _, fast = self.synthesize("duration check", speed=2.0)
        self.assertAlmostEqual(len(normal) / len(fast), 2.0, delta=0.02)

    def test_invalid_speed_is_rejected_and_worker_recovers(self) -> None:
        self.stdin.write(
            request(
                "synthesize",
                text="hello",
                voice="reference",
                speed=float("nan"),
                reference_audio=None,
                reference_text=None,
            )
        )
        self.stdin.flush()
        response = json.loads(read_frame(self.stdout))
        self.assertEqual(response["type"], "error")
        self.assertIn("speed", response["message"])
        # The framing is intact: a valid request still synthesizes.
        ok, pcm = self.synthesize("hello again")
        self.assertEqual(ok["type"], "audio_chunk")
        self.assertGreater(len(pcm), 0)

    def test_failed_engine_load_errors_and_worker_still_shuts_down(self) -> None:
        # Force the qwen import to fail deterministically with a stub module
        # shadowing any installed qwen_tts (hermetic on developer machines).
        stub_dir = tempfile.mkdtemp(prefix="pex-qwen-stub-")
        Path(stub_dir, "qwen_tts.py").write_text('raise ImportError("stub: engine unavailable")\n', encoding="utf-8")
        env = os.environ.copy()
        env.pop("PEX_WORKER_TEST_SYNTH", None)
        env["PYTHONPATH"] = stub_dir + os.pathsep + env.get("PYTHONPATH", "")
        process = subprocess.Popen(
            [sys.executable, str(WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(
                request("load_model", model_id="qwen3-tts-bogus", model_dir="/unused", use_gpu=False, threads=1)
            )
            process.stdin.flush()
            response = json.loads(read_frame(process.stdout))
            self.assertEqual(response["type"], "error")
            self.assertIn("qwen3", response["message"])
            process.stdin.write(request("shutdown"))
            process.stdin.flush()
            self.assertEqual(json.loads(read_frame(process.stdout)), {"type": "bye"})
            self.assertEqual(process.wait(timeout=5), 0)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
            import shutil

            shutil.rmtree(stub_dir, ignore_errors=True)

    def test_invalid_speed_variants_are_rejected_in_test_mode(self) -> None:
        for bad_speed in ("fast", None, True, 0, -1.0):
            response = self.send_raw(
                json.dumps({"type": "synthesize", "text": "hi", "voice": "reference", "speed": bad_speed}).encode()
            )
            self.assertEqual(response["type"], "error", f"speed={bad_speed!r}")
            self.assertIn("speed", response["message"])  # type: ignore[arg-type]
        ok, pcm = self.synthesize("hello again")
        self.assertEqual(ok["type"], "audio_chunk")
        self.assertGreater(len(pcm), 0)

    def test_non_object_and_malformed_requests_error_and_recover(self) -> None:
        response = self.send_raw(b"[1, 2, 3]")
        self.assertEqual(response["type"], "error")
        self.assertIn("JSON object", response["message"])  # type: ignore[arg-type]
        response = self.send_raw(b"{not json")
        self.assertEqual(response["type"], "error")
        ok, _ = self.synthesize("still alive")
        self.assertEqual(ok["type"], "audio_chunk")

    def test_unsupported_model_load_clears_previous_model(self) -> None:
        response = self.send_raw(json.dumps({"type": "load_model", "model_id": "bogus-1"}).encode())
        self.assertEqual(response["type"], "error")
        self.assertIn("Unsupported", response["message"])  # type: ignore[arg-type]
        response, _ = self.synthesize("hello")
        self.assertEqual(response["type"], "error")
        self.assertIn("No model is loaded", response["message"])  # type: ignore[arg-type]

    def test_synthesize_before_load_errors(self) -> None:
        env = os.environ.copy()
        env["PEX_WORKER_TEST_SYNTH"] = "1"
        process = subprocess.Popen(
            [sys.executable, str(WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(request("synthesize", text="hi", speed=1.0))
            process.stdin.flush()
            response = json.loads(read_frame(process.stdout))
            self.assertEqual(response["type"], "error")
            self.assertIn("No model is loaded", response["message"])
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()

    def test_oversized_frame_header_is_fatal(self) -> None:
        self.stdin.write(struct.pack("<I", MAX_FRAME_BYTES + 1))
        self.stdin.flush()
        self.assertEqual(self.process.wait(timeout=5), 1)

    def test_truncated_frame_is_fatal(self) -> None:
        self.stdin.write(struct.pack("<I", 100) + b"0123456789")
        self.stdin.flush()
        self.stdin.close()
        self.assertEqual(self.process.wait(timeout=5), 1)

    def test_truncated_header_is_fatal(self) -> None:
        self.stdin.write(b"\x01\x02")
        self.stdin.flush()
        self.stdin.close()
        self.assertEqual(self.process.wait(timeout=5), 1)

    def test_clean_eof_shuts_down(self) -> None:
        self.stdin.close()
        self.assertEqual(self.process.wait(timeout=5), 0)

    def test_shutdown_is_clean(self) -> None:
        self.stdin.write(request("shutdown"))
        self.stdin.flush()
        self.assertEqual(json.loads(read_frame(self.stdout)), {"type": "bye"})
        self.assertEqual(self.process.wait(timeout=5), 0)


class WorkerInternalsTests(unittest.TestCase):
    def setUp(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("pex_worker_mod", WORKER)
        assert spec is not None and spec.loader is not None
        self.worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.worker)

    def tearDown(self) -> None:
        self.worker._torch = None
        self.worker._unload()

    def test_parse_speed_clamps_to_supported_range(self) -> None:
        self.assertEqual(self.worker._parse_speed({"speed": 0.05}), 0.25)
        self.assertEqual(self.worker._parse_speed({"speed": 9.0}), 4.0)
        self.assertEqual(self.worker._parse_speed({"speed": 1.25}), 1.25)

    def test_audio_response_rejects_oversize_pcm_before_framing(self) -> None:
        resp, pcm = self.worker._audio_response(24000, b"\x00" * (MAX_FRAME_BYTES + 4))
        self.assertEqual(resp["type"], "error")
        self.assertIn(str(MAX_FRAME_BYTES), resp["message"])
        self.assertIsNone(pcm)

    def test_select_device_and_unload_handle_cuda_and_mps(self) -> None:
        class _Cuda:
            def __init__(self, avail: bool) -> None:
                self._avail = avail
                self.cleared = 0

            def is_available(self) -> bool:
                return self._avail

            def empty_cache(self) -> None:
                self.cleared += 1

        class _Mps:
            def __init__(self, avail: bool) -> None:
                self._avail = avail
                self.cleared = 0

            def is_available(self) -> bool:
                return self._avail

            def empty_cache(self) -> None:
                self.cleared += 1

        class _Backends:
            def __init__(self, mps: _Mps) -> None:
                self.mps = mps

        class _Torch:
            def __init__(self, cuda: _Cuda, mps: _Mps) -> None:
                self.cuda = cuda
                self.mps = mps
                self.backends = _Backends(mps)

        cuda = _Cuda(True)
        mps = _Mps(True)
        self.worker._torch = _Torch(cuda, mps)
        self.assertEqual(self.worker._select_device(False), "cpu")
        self.assertEqual(self.worker._select_device(True), "cuda")
        cuda._avail = False
        self.assertEqual(self.worker._select_device(True), "mps")
        self.worker._unload()
        self.assertEqual(mps.cleared, 1)

    def test_channels_first_downmix_if_numpy_available(self) -> None:
        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("numpy not installed")
        # Channels-first stereo (2, 100): ch0=0.2, ch1=0.6 -> mean=0.4
        wav = np.vstack([np.full(100, 0.2, dtype=np.float32), np.full(100, 0.6, dtype=np.float32)])
        pcm = self.worker._waveform_to_f32_le(wav)
        self.assertEqual(len(pcm), 100 * 4)
        sample = struct.unpack("<f", pcm[:4])[0]
        self.assertAlmostEqual(sample, 0.4, places=5)

    def test_mock_qwen3_dispatch_and_empty_text_guard(self) -> None:
        calls: list[tuple[str, dict[str, object]]] = []

        class _FakeQwen:
            def generate_custom_voice(self, **kwargs: object) -> tuple[list[list[float]], int]:
                calls.append(("custom", kwargs))
                return [[0.1, 0.2, 0.3]], 24000

            def generate_voice_clone(self, **kwargs: object) -> tuple[list[list[float]], int]:
                calls.append(("clone", kwargs))
                return [[0.2, 0.3]], 24000

        self.worker._loaded_model = "qwen3-tts-0.6b"
        self.worker._backend = "qwen3"
        self.worker._engine_variant = "custom"
        self.worker._engine = _FakeQwen()
        resp, pcm = self.worker._synthesize({"text": "   ", "speed": 1.0})
        self.assertEqual(resp["type"], "error")
        self.assertIsNone(pcm)

        resp, pcm = self.worker._synthesize({"text": "hi", "voice": "serena", "language": "English"})
        self.assertEqual(resp["type"], "audio_chunk")
        assert pcm is not None
        self.assertEqual(len(pcm), 3 * 4)
        self.assertEqual(calls[0][0], "custom")
        self.assertEqual(calls[0][1]["speaker"], "serena")

        with tempfile.NamedTemporaryFile(suffix=".wav") as ref:
            self.worker._engine_variant = "base"
            resp, pcm = self.worker._synthesize({"text": "hi", "reference_audio": ref.name, "reference_text": ""})
            self.assertEqual(resp["type"], "audio_chunk")
            assert pcm is not None
            self.assertEqual(calls[1][0], "clone")
            self.assertTrue(calls[1][1].get("x_vector_only_mode"))

    def test_expressive_kwargs_forwarded_and_validated(self) -> None:
        cb_calls: list[dict[str, object]] = []

        class _FakeChatterbox:
            sr = 24000

            def generate(
                self,
                text: str,
                audio_prompt_path: str | None = None,
                exaggeration: float = 0.5,
                cfg_weight: float = 0.5,
                temperature: float = 0.8,
            ) -> list[float]:
                cb_calls.append(
                    {
                        "text": text,
                        "exaggeration": exaggeration,
                        "cfg_weight": cfg_weight,
                        "temperature": temperature,
                    }
                )
                return [0.0, 0.1, -0.1]

        self.worker._loaded_model = "chatterbox-expressive"
        self.worker._backend = "chatterbox"
        self.worker._engine_variant = "full"
        self.worker._engine = _FakeChatterbox()
        self.worker._test_mode = False
        resp, pcm = self.worker._synthesize(
            {
                "text": "Oh! [chuckle] That actually worked.",
                "exaggeration": 0.75,
                "cfg_weight": 0.35,
                "temperature": 0.9,
            }
        )
        self.assertEqual(resp["type"], "audio_chunk")
        assert pcm is not None
        self.assertEqual(cb_calls[0]["exaggeration"], 0.75)
        self.assertEqual(cb_calls[0]["cfg_weight"], 0.35)
        self.assertEqual(cb_calls[0]["temperature"], 0.9)

        # Out-of-range exaggeration is rejected cleanly.
        resp, pcm = self.worker._synthesize({"text": "hi", "exaggeration": 9.9})
        self.assertEqual(resp["type"], "error")
        self.assertIsNone(pcm)

        qwen_calls: list[dict[str, object]] = []

        class _FakeQwenInstruct:
            def generate_custom_voice(
                self, text: str, language: str, speaker: str, instruct: str | None = None
            ) -> tuple[list[list[float]], int]:
                qwen_calls.append({"text": text, "speaker": speaker, "instruct": instruct})
                return ([[0.0, 0.2, -0.2]], 24000)

        self.worker._loaded_model = "qwen3-tts-1.7b-customvoice"
        self.worker._backend = "qwen3"
        self.worker._engine_variant = "custom"
        self.worker._engine = _FakeQwenInstruct()
        resp, _ = self.worker._synthesize(
            {
                "text": "Hey, how are you doing?",
                "voice": "Vivian",
                "instruct": "Warm and friendly",
            }
        )
        self.assertEqual(resp["type"], "audio_chunk")
        self.assertEqual(qwen_calls[0]["instruct"], "Warm and friendly")

    def test_optional_float_rejects_non_numeric_types_as_value_error(self) -> None:
        for bad_val in ("abc", {"x": 1}, [1.0], True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.worker._optional_float({"exaggeration": bad_val}, "exaggeration", 0.25, 2.0)

    def test_chatterbox_lang_id_maps_names_and_bcp47(self) -> None:
        self.assertEqual(self.worker._chatterbox_lang_id("Chinese"), "zh")
        self.assertEqual(self.worker._chatterbox_lang_id("Spanish"), "es")
        self.assertEqual(self.worker._chatterbox_lang_id("German"), "de")
        self.assertEqual(self.worker._chatterbox_lang_id("Portuguese"), "pt")
        self.assertEqual(self.worker._chatterbox_lang_id("Polish"), "pl")
        self.assertEqual(self.worker._chatterbox_lang_id("Dutch"), "nl")
        self.assertEqual(self.worker._chatterbox_lang_id("Swedish"), "sv")
        self.assertEqual(self.worker._chatterbox_lang_id("Turkish"), "tr")
        self.assertEqual(self.worker._chatterbox_lang_id("Greek"), "el")
        self.assertEqual(self.worker._chatterbox_lang_id("Malay"), "ms")
        self.assertEqual(self.worker._chatterbox_lang_id("zh-CN"), "zh")
        self.assertEqual(self.worker._chatterbox_lang_id("pt_BR"), "pt")
        self.assertEqual(self.worker._chatterbox_lang_id("fr"), "fr")
        self.assertEqual(self.worker._chatterbox_lang_id(""), "en")

    def test_synthesize_rejects_none_text_and_empty_qwen_wavs(self) -> None:
        class _EmptyQwen:
            def generate_custom_voice(self, **kwargs: object) -> tuple[list[list[float]], int]:
                return [], 24000

        self.worker._loaded_model = "qwen3-tts-0.6b"
        self.worker._backend = "qwen3"
        self.worker._engine_variant = "custom"
        self.worker._engine = _EmptyQwen()
        self.worker._test_mode = False

        resp, pcm = self.worker._synthesize({"text": None, "speed": 1.0})
        self.assertEqual(resp["type"], "error")
        self.assertIn("empty", resp["message"])
        self.assertIsNone(pcm)

        resp, pcm = self.worker._synthesize({"text": "hello", "voice": "serena"})
        self.assertEqual(resp["type"], "error")
        self.assertIn("no audio", resp["message"])
        self.assertIsNone(pcm)

    def test_qwen_variant_switch_releases_old_engine_and_handles_failure(self) -> None:
        events: list[str] = []

        class _FakeTorch:
            class _Cuda:
                def is_available(self) -> bool:
                    return True

                def empty_cache(self) -> None:
                    events.append("clear_cache")

            cuda = _Cuda()

        def _fake_load(variant: str, device: str, model_id: str = "") -> object:
            events.append(f"load:{variant}")
            self.assertIsNone(self.worker._engine)
            raise RuntimeError("boom")

        self.worker._torch = _FakeTorch()
        self.worker._loaded_model = "qwen3-tts-1.7b"
        self.worker._backend = "qwen3"
        self.worker._engine = object()
        self.worker._engine_variant = "custom"
        orig_loader = self.worker._load_qwen_model
        self.worker._load_qwen_model = _fake_load
        try:
            with self.assertRaises(RuntimeError):
                self.worker._switch_qwen_variant("base", "cuda", "qwen3-tts-1.7b")
        finally:
            self.worker._load_qwen_model = orig_loader
        self.assertEqual(events, ["clear_cache", "load:base"])
        self.assertIsNone(self.worker._loaded_model)
        self.assertIsNone(self.worker._engine)


if __name__ == "__main__":
    unittest.main()
