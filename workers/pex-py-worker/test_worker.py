import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest

WORKER = Path(__file__).with_name("worker.py")


def frame(payload: bytes) -> bytes:
    return struct.pack("<I", len(payload)) + payload


def request(kind: str, **fields: object) -> bytes:
    return frame(json.dumps({"type": kind, **fields}).encode("utf-8"))


def read_frame(stream: object) -> bytes:
    header = stream.read(4)  # type: ignore[attr-defined]
    if len(header) != 4:
        raise AssertionError(f"expected a frame header, got {len(header)} bytes")
    length = struct.unpack("<I", header)[0]
    payload = stream.read(length)  # type: ignore[attr-defined]
    if len(payload) != length:
        raise AssertionError(f"expected {length} bytes, got {len(payload)}")
    return payload


class WorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        env = os.environ.copy()
        env["PEX_WORKER_TEST_SYNTH"] = "1"
        self.process = subprocess.Popen(
            [sys.executable, str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env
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

    def synthesize(self, text: str, speed: float = 1.0, reference_audio: str | None = None) -> tuple[dict[str, object], bytes]:
        assert self.process.stdin is not None
        self.stdin.write(request("synthesize", text=text, voice="reference", speed=speed, reference_audio=reference_audio, reference_text=None))
        self.stdin.flush()
        response = json.loads(read_frame(self.stdout))
        pcm = read_frame(self.stdout)
        return response, pcm

    def test_load_model(self) -> None:
        self.assertEqual(self.loaded, {"type": "loaded", "model_id": "f5-tts-test", "sample_rate": 24000, "backend": "test"})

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
        self.stdin.write(request("synthesize", text="hello", voice="reference", speed=float("nan"), reference_audio=None, reference_text=None))
        self.stdin.flush()
        response = json.loads(read_frame(self.stdout))
        self.assertEqual(response["type"], "error")
        self.assertIn("speed", response["message"])
        # The framing is intact: a valid request still synthesizes.
        ok, pcm = self.synthesize("hello again")
        self.assertEqual(ok["type"], "audio_chunk")
        self.assertGreater(len(pcm), 0)

    def test_failed_engine_load_errors_and_worker_still_shuts_down(self) -> None:
        env = os.environ.copy()
        env.pop("PEX_WORKER_TEST_SYNTH", None)
        process = subprocess.Popen(
            [sys.executable, str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env
        )
        try:
            assert process.stdin is not None and process.stdout is not None
            process.stdin.write(request("load_model", model_id="qwen3-tts-bogus", model_dir="/unused", use_gpu=False, threads=1))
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

    def test_shutdown_is_clean(self) -> None:
        self.stdin.write(request("shutdown"))
        self.stdin.flush()
        self.assertEqual(json.loads(read_frame(self.stdout)), {"type": "bye"})
        self.assertEqual(self.process.wait(timeout=5), 0)


if __name__ == "__main__":
    unittest.main()
