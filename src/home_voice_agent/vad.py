from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np

LOGGER = logging.getLogger(__name__)

SILERO_VAD_SHA256 = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"
DEFAULT_SILERO_MODEL_PATH = Path(__file__).resolve().parents[2] / "assets" / "silero_vad_v5.onnx"
CONTAINER_SILERO_MODEL_PATH = Path("/app/assets/silero_vad_v5.onnx")
SILERO_SAMPLE_RATE = 16000
SILERO_WINDOW_SAMPLES = 512  # 32 ms @ 16 kHz
SILERO_CONTEXT_SAMPLES = 64


def _resolve_silero_model_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_override = os.environ.get("SILERO_VAD_MODEL_PATH", "").strip()
    if env_override:
        return Path(env_override)
    if DEFAULT_SILERO_MODEL_PATH.is_file():
        return DEFAULT_SILERO_MODEL_PATH
    if CONTAINER_SILERO_MODEL_PATH.is_file():
        return CONTAINER_SILERO_MODEL_PATH
    return DEFAULT_SILERO_MODEL_PATH


class SpeechProbabilityGate(Protocol):
    def reset(self) -> None: ...

    def speech_probability(self, pcm16_16k: bytes) -> float: ...


class SileroVadGate:
    """Local CPU Silero VAD v5 ONNX gate (<0.3 ms per 32 ms window, zero network calls)."""

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        verify_sha256: bool = True,
        expected_sha256: str = SILERO_VAD_SHA256,
    ) -> None:
        path = _resolve_silero_model_path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Silero VAD v5 ONNX asset not found at {path}")
        if verify_sha256:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected_sha256:
                raise ValueError(
                    f"Silero VAD v5 SHA256 mismatch: expected {expected_sha256}, got {digest}"
                )

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.model_path = path
        self._session: Any = ort.InferenceSession(
            str(path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._sr = np.array(SILERO_SAMPLE_RATE, dtype=np.int64)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, SILERO_CONTEXT_SAMPLES), dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)
        self._last_prob: float = 0.0

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, SILERO_CONTEXT_SAMPLES), dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)
        self._last_prob = 0.0

    def speech_probability(self, pcm16_16k: bytes) -> float:
        """Feed arbitrary-length 16 kHz mono PCM16 bytes and return peak speech probability."""
        even = len(pcm16_16k) - (len(pcm16_16k) % 2)
        if even <= 0:
            return self._last_prob
        samples = np.frombuffer(pcm16_16k[:even], dtype="<i2").astype(np.float32) / 32768.0
        buf = np.concatenate([self._pending, samples]) if self._pending.size > 0 else samples

        peak_prob: float | None = None
        offset = 0
        while offset + SILERO_WINDOW_SAMPLES <= buf.size:
            window = buf[offset : offset + SILERO_WINDOW_SAMPLES].reshape(1, SILERO_WINDOW_SAMPLES)
            inp = np.concatenate([self._context, window], axis=1)
            out, next_state = self._session.run(
                None,
                {"input": inp, "state": self._state, "sr": self._sr},
            )
            self._state = next_state
            self._context = window[:, -SILERO_CONTEXT_SAMPLES:]
            prob = float(out.squeeze())
            self._last_prob = prob
            peak_prob = prob if peak_prob is None else max(peak_prob, prob)
            offset += SILERO_WINDOW_SAMPLES

        self._pending = buf[offset:].copy() if offset < buf.size else np.empty(0, dtype=np.float32)
        return self._last_prob if peak_prob is None else peak_prob


def try_create_silero_vad_gate(
    *,
    enabled: bool = True,
    model_path: Path | None = None,
) -> SileroVadGate | None:
    """Create a SileroVadGate when enabled and onnxruntime/asset are available."""
    if not enabled:
        return None
    try:
        return SileroVadGate(model_path=model_path)
    except Exception as exc:
        LOGGER.warning("Silero VAD v5 unavailable (%s); continuing with WebRTC VAD + ZCR", exc)
        return None
