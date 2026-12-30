#!/usr/bin/env python3
"""Realistic end-to-end doorbell voice-concierge benchmark suite (HRX Loom vs Legacy Halo).

Exercises the full local doorbell session pipeline across multi-turn visitor scenarios:
1. Cached opening greeting synthesis & parallel 1024x576 porch JPEG multimodal prefill
2. Acoustic front-end: 10 ms WebRTC APM (AEC + NS + 2/3 FIR) + Silero VAD v5 + 470 ms endpointing
3. Speech-to-text transcription latency & word-level transcript fidelity (WER / similarity)
4. Multimodal VLM TTFT, decode throughput (tok/s), KV cache hit tokens, & 2-step tool loop
5. Parallel household notification latency (visitor speech end -> notify_occupants dispatch)
6. Streaming 24 kHz PCM TTS first-chunk latency & full synthesis real-time factor (RTF)
7. True end-to-end turn latency (excluding and including 470 ms END_SILENCE_MS)
8. Live APU telemetry (socket power W, GFX/CPU clocks MHz, temperatures C, fan/EC metadata)
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import difflib
import glob
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import wave
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import av
import httpx
import numpy as np

from home_voice_agent.aec import WebRtcApmClient
from home_voice_agent.barge_in import (
    BYTES_PER_MS_16K,
    CompletedVisitorTurn,
    FullDuplexBargeInController,
)
from home_voice_agent.loom_engine import (
    LoomConversationEngine,
    LoomSessionContext,
    OccupantNotification,
)
from home_voice_agent.loom_lock import LoomLockfile, load_loom_lock
from home_voice_agent.rocm_engine import RocmConversationEngine
from home_voice_agent.rocm_lock import RocmLockfile, load_rocm_lock
from home_voice_agent.settings import Settings
from home_voice_agent.vad import SpeechProbabilityGate, try_create_silero_vad_gate

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE_16K = 16000
SAMPLE_RATE_24K = 24000
FRAME_MS = 20
FRAME_BYTES_16K = (SAMPLE_RATE_16K * 2 * FRAME_MS) // 1000  # 640 bytes
FRAME_BYTES_24K = (SAMPLE_RATE_24K * 2 * FRAME_MS) // 1000  # 960 bytes
WORD_RE = re.compile(r"[a-z0-9']+")

TRUSTED_ENV_CONTEXT = (
    "Local time: Saturday 4:15 PM; outdoor weather: clear skies, 68 degF, light breeze."
)


@dataclass(frozen=True)
class ScenarioStepSpec:
    step_id: str
    kind: str  # "visitor_audio" | "standby_checkin" | "timeout_goodbye"
    utterance_id: str = ""
    expected_transcript: str = ""
    barge_in: bool = False
    expect_notify: bool = False
    expect_end_session: bool = False
    goodbye_reason: str = "post_notify_idle"


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    description: str
    trigger_reason: str
    occupants_home_count: int
    steps: tuple[ScenarioStepSpec, ...]


FROZEN_VISITOR_UTTERANCES: dict[str, str] = {
    "vague_greeting": "Hi there, good afternoon.",
    "fedex_signature": "This is Alex with FedEx, I need a signature for a parcel.",
    "fast_amazon_drop": "Amazon delivery here, I left a package by the front door.",
    "solar_solicitor": "Hi, we are offering free rooftop solar estimates in the neighborhood today.",
    "solicitor_farewell": "Okay, no problem at all, thanks anyway and have a good afternoon.",
    "urgent_water_barge_in": (
        "Excuse me, a sprinkler pipe near your driveway burst and water is spraying everywhere."
    ),
}

DOORBELL_SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        scenario_id="multiturn_parcel_signature",
        description=(
            "2-turn visitor intake (vague greeting -> FedEx signature request with parallel "
            "notify_occupants + Step-2 small talk) followed by standby_checkin_cue and timeout_goodbye_cue."
        ),
        trigger_reason="physical_button_edge",
        occupants_home_count=2,
        steps=(
            ScenarioStepSpec(
                step_id="turn1_vague_greeting",
                kind="visitor_audio",
                utterance_id="vague_greeting",
                expected_transcript=FROZEN_VISITOR_UTTERANCES["vague_greeting"],
            ),
            ScenarioStepSpec(
                step_id="turn2_fedex_purpose",
                kind="visitor_audio",
                utterance_id="fedex_signature",
                expected_transcript=FROZEN_VISITOR_UTTERANCES["fedex_signature"],
                expect_notify=True,
            ),
            ScenarioStepSpec(
                step_id="turn3_standby_checkin",
                kind="standby_checkin",
            ),
            ScenarioStepSpec(
                step_id="turn4_timeout_goodbye",
                kind="timeout_goodbye",
                goodbye_reason="post_notify_idle",
            ),
        ),
    ),
    ScenarioSpec(
        scenario_id="fast_dropoff_1turn",
        description="1-turn courier package drop-off reaching immediate notify_occupants + spoken ack.",
        trigger_reason="person_dwell",
        occupants_home_count=1,
        steps=(
            ScenarioStepSpec(
                step_id="turn1_amazon_drop",
                kind="visitor_audio",
                utterance_id="fast_amazon_drop",
                expected_transcript=FROZEN_VISITOR_UTTERANCES["fast_amazon_drop"],
                expect_notify=True,
            ),
        ),
    ),
    ScenarioSpec(
        scenario_id="solicitor_polite_conclusion",
        description="2-turn neighborhood solar solicitor intake and polite farewell conclusion.",
        trigger_reason="physical_button_edge",
        occupants_home_count=1,
        steps=(
            ScenarioStepSpec(
                step_id="turn1_solar_pitch",
                kind="visitor_audio",
                utterance_id="solar_solicitor",
                expected_transcript=FROZEN_VISITOR_UTTERANCES["solar_solicitor"],
            ),
            ScenarioStepSpec(
                step_id="turn2_polite_goodbye",
                kind="visitor_audio",
                utterance_id="solicitor_farewell",
                expected_transcript=FROZEN_VISITOR_UTTERANCES["solicitor_farewell"],
                expect_end_session=True,
            ),
        ),
    ),
    ScenarioSpec(
        scenario_id="barge_in_urgent_water",
        description=(
            "Full-duplex mid-greeting visitor barge-in over active 24 kHz speaker echo with "
            "WebRTC APM echo cancellation and urgent notify_occupants alert."
        ),
        trigger_reason="physical_button_edge",
        occupants_home_count=2,
        steps=(
            ScenarioStepSpec(
                step_id="turn1_barge_in_urgent",
                kind="visitor_audio",
                utterance_id="urgent_water_barge_in",
                expected_transcript=FROZEN_VISITOR_UTTERANCES["urgent_water_barge_in"],
                barge_in=True,
                expect_notify=True,
            ),
        ),
    ),
)


@dataclass
class LlmCallTelemetry:
    is_stream: bool
    ttft_ms: float
    wall_ms: float
    decode_ms: float
    prompt_tokens: int
    completion_tokens: int
    kv_attached_tokens: int | None
    decode_tps: float
    had_tool_call: bool


@dataclass
class TtsCallTelemetry:
    first_chunk_ms: float
    wall_ms: float
    pcm_bytes: int
    audio_ms: float
    rtf: float


@dataclass
class SttCallTelemetry:
    wall_ms: float


@dataclass
class TurnTraceCollector:
    llm_calls: list[LlmCallTelemetry] = field(default_factory=list)
    tts_calls: list[TtsCallTelemetry] = field(default_factory=list)
    stt_calls: list[SttCallTelemetry] = field(default_factory=list)

    def reset(self) -> None:
        self.llm_calls.clear()
        self.tts_calls.clear()
        self.stt_calls.clear()


@dataclass
class AcousticTurnMetrics:
    committed_pcm16_16k: bytes
    input_speech_ms: float
    committed_turn_ms: int
    end_silence_configured_ms: float
    end_silence_committed_ms: float
    utterance_cpu_ms: float
    frame_mean_ms: float
    commit_frame_ms: float
    barge_in_triggered: bool
    peak_erle_db: float
    frames_processed: int


@dataclass
class BackendProfileConfig:
    name: str  # "loom" | "rocm" | "legacy"
    llm_url: str
    speech_url: str
    llm_model_id: str
    stt_model_id: str
    tts_model_id: str
    tts_voice: str = "aiden"
    legacy_stt_mode: str = "whisper_cpp_http"  # "whisper_cpp_http" | "wyoming_tcp"
    legacy_stt_url: str = "http://127.0.0.1:18020/inference"
    legacy_stt_wyoming_uri: str = "tcp://127.0.0.1:10300"
    legacy_tts_mode: str = "wyoming_tcp"  # "wyoming_tcp" | "openai_http"
    legacy_tts_wyoming_uri: str = "tcp://127.0.0.1:18201"
    legacy_tts_http_url: str = "http://127.0.0.1:18022/v1/audio/speech"


def compute_distribution_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0.0, "median": 0.0, "mean": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(values)
    if len(ordered) == 1:
        p95 = ordered[0]
    else:
        pos = 0.95 * (len(ordered) - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        frac = pos - lo
        p95 = ordered[lo] * (1.0 - frac) + ordered[hi] * frac
    return {
        "count": float(len(ordered)),
        "median": round(statistics.median(ordered), 2),
        "mean": round(statistics.fmean(ordered), 2),
        "p95": round(p95, 2),
        "min": round(ordered[0], 2),
        "max": round(ordered[-1], 2),
    }


def compute_word_error_rate(expected: str, actual: str) -> tuple[float, float]:
    """Return (wer, similarity) over normalized lowercase word tokens."""
    ref = WORD_RE.findall(expected.lower())
    hyp = WORD_RE.findall(actual.lower())
    if not ref:
        return (0.0 if not hyp else 1.0), (1.0 if not hyp else 0.0)
    rows = len(ref) + 1
    cols = len(hyp) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    wer = dp[len(ref)][len(hyp)] / float(len(ref))
    seq_sim = difflib.SequenceMatcher(None, ref, hyp).ratio()
    return round(wer, 4), round(seq_sim, 4)


def build_synthetic_porch_jpeg(
    width: int = 1024,
    height: int = 576,
    *,
    variant_seed: int = 0,
) -> bytes:
    """Render a deterministic 1024x576 afternoon front-porch scene with a visitor in a navy jacket.

    ``variant_seed`` applies a small deterministic visitor-position & lighting variation so each
    scenario models a unique real-world camera frame (preventing artificial cross-visitor image KV
    cache hits while preserving identical scene semantics).
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Clear afternoon sky & distant trees on left third, warm siding/brick porch on right two-thirds
    y_grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    sky_shift = float((variant_seed % 5) - 2) * 3.0
    img[:, : width // 3, 0] = np.clip(115 + sky_shift + 60 * (1.0 - y_grad), 0, 255).astype(
        np.uint8
    )
    img[:, : width // 3, 1] = np.clip(165 + sky_shift + 55 * (1.0 - y_grad), 0, 255).astype(
        np.uint8
    )
    img[:, : width // 3, 2] = np.clip(225 + 25 * (1.0 - y_grad), 0, 255).astype(np.uint8)

    # Porch wall & walkway
    img[:, width // 3 :, :] = np.array([178, 166, 150], dtype=np.uint8)
    img[int(height * 0.68) :, :, :] = np.array([138, 136, 132], dtype=np.uint8)

    # Warm porch sconce light at upper right
    yy, xx = np.ogrid[:height, :width]
    lamp_dist2 = (xx - int(width * 0.78)) ** 2 + (yy - int(height * 0.22)) ** 2
    glow = np.exp(-lamp_dist2 / float(2 * (95**2)))
    for ch, boost in enumerate((75.0, 62.0, 30.0)):
        img[:, :, ch] = np.clip(img[:, :, ch].astype(np.float32) + glow * boost, 0, 255).astype(
            np.uint8
        )

    # Visitor standing centered on porch: navy blue jacket, tan trousers, dark cap
    cx = int(width * 0.52) + ((variant_seed % 9) - 4) * 8
    # Trousers
    img[int(height * 0.62) : int(height * 0.92), cx - 55 : cx - 8] = (176, 152, 118)
    img[int(height * 0.62) : int(height * 0.92), cx + 8 : cx + 55] = (176, 152, 118)
    # Navy blue jacket torso & sleeves
    jacket_delta = (variant_seed % 4) * 3
    img[int(height * 0.34) : int(height * 0.64), cx - 82 : cx + 82] = (
        28 + jacket_delta,
        48 + jacket_delta,
        92 + jacket_delta,
    )
    # Head & dark cap
    head_cy = int(height * 0.24)
    head_mask = ((xx - cx) ** 2 + (yy - head_cy) ** 2) <= (44**2)
    img[head_mask] = (214, 178, 148)
    cap_mask = head_mask & (yy <= head_cy - 10)
    img[cap_mask] = (32, 36, 44)

    ctx: Any = av.CodecContext.create("mjpeg", "w")
    ctx.width = width
    ctx.height = height
    ctx.pix_fmt = "yuvj420p"
    ctx.time_base = Fraction(1, 1)
    ctx.open()
    vframe: Any = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuvj420p")
    packets: list[Any] = list(ctx.encode(vframe)) + list(ctx.encode(None))
    if not packets:
        raise RuntimeError("PyAV MJPEG encoder returned zero packets")
    return bytes(packets[0])


def synthesize_harmonic_speech_pcm16_16k(text: str, *, peak: int = 11500) -> bytes:
    """Deterministic voiced harmonic 16 kHz mono PCM16 for offline --dry-run acoustic testing."""
    words = max(3, len(text.split()))
    duration_s = min(3.4, max(1.1, 0.24 * words))
    n_samples = round(duration_s * SAMPLE_RATE_16K)
    n_samples -= n_samples % (FRAME_BYTES_16K // 2)
    t = np.arange(n_samples, dtype=np.float64) / float(SAMPLE_RATE_16K)
    # Voiced fundamental + formants placing ZCR cleanly inside [150, 6800] Hz
    f0 = 195.0 + 15.0 * np.sin(2.0 * math.pi * 2.2 * t)
    carrier = (
        0.60 * np.sin(2.0 * math.pi * f0 * t)
        + 0.28 * np.sin(2.0 * math.pi * (2.0 * f0) * t)
        + 0.12 * np.sin(2.0 * math.pi * 780.0 * t)
    )
    # Syllable amplitude modulation without dropping below dynamic speech floor
    syllable_env = 0.68 + 0.32 * np.sin(2.0 * math.pi * 3.8 * t) ** 2
    fade = np.minimum(1.0, np.minimum(t / 0.03, (duration_s - t) / 0.03))
    waveform = carrier * syllable_env * fade
    max_abs = float(np.max(np.abs(waveform))) or 1.0
    pcm = np.clip(np.round((waveform / max_abs) * peak), -32767, 32767).astype("<i2")
    return pcm.tobytes()


def resample_pcm16_mono(
    pcm_bytes: bytes,
    *,
    src_rate: int,
    dst_rate: int,
    target_peak: int | None = 13500,
) -> bytes:
    """Resample mono PCM16 using PyAV AudioResampler and optionally normalize peak amplitude."""
    even = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if even <= 0:
        return b""
    if src_rate != dst_rate:
        samples_in = np.frombuffer(pcm_bytes[:even], dtype="<i2").reshape(1, -1)
        aframe: Any = av.AudioFrame.from_ndarray(samples_in, format="s16", layout="mono")
        aframe.sample_rate = src_rate
        resampler: Any = av.AudioResampler(format="s16", layout="mono", rate=dst_rate)
        out_chunks: list[bytes] = []
        for rframe in resampler.resample(aframe):
            arr = np.asarray(rframe.to_ndarray(), dtype="<i2").reshape(-1)
            out_chunks.append(arr.tobytes())
        for rframe in resampler.resample(None):
            arr = np.asarray(rframe.to_ndarray(), dtype="<i2").reshape(-1)
            out_chunks.append(arr.tobytes())
        raw_out = b"".join(out_chunks)
    else:
        raw_out = pcm_bytes[:even]

    if target_peak is not None and raw_out:
        arr_out = np.frombuffer(raw_out, dtype="<i2").astype(np.float32)
        cur_peak = float(np.max(np.abs(arr_out)))
        if cur_peak > 50.0:
            scaled = np.clip(np.round(arr_out * (target_peak / cur_peak)), -32767, 32767).astype(
                "<i2"
            )
            raw_out = scaled.tobytes()
    return raw_out


def pcm16_to_wav_bytes(pcm16: bytes, *, sample_rate: int = SAMPLE_RATE_16K) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


def parse_tcp_uri(uri: str) -> tuple[str, int]:
    parsed = urlparse(uri if "://" in uri else f"tcp://{uri}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port
    if port is None:
        raise ValueError(f"Missing TCP port in URI: {uri!r}")
    return host, port


async def wyoming_transcribe_pcm16_16k(pcm16_16k: bytes, *, uri: str) -> str:
    host, port = parse_tcp_uri(uri)
    reader, writer = await asyncio.open_connection(host, port)
    try:

        async def _send_event(
            ev_type: str,
            data: dict[str, Any] | None = None,
            payload: bytes | None = None,
        ) -> None:
            header: dict[str, Any] = {"type": ev_type}
            if data:
                header["data"] = data
            if payload:
                header["payload_length"] = len(payload)
            writer.write((json.dumps(header) + "\n").encode("utf-8"))
            if payload:
                writer.write(payload)
            await writer.drain()

        await _send_event("transcribe", {"language": "en"})
        await _send_event("audio-start", {"rate": SAMPLE_RATE_16K, "width": 2, "channels": 1})
        chunk_step = 3200
        for idx in range(0, len(pcm16_16k), chunk_step):
            await _send_event(
                "audio-chunk",
                {"rate": SAMPLE_RATE_16K, "width": 2, "channels": 1},
                pcm16_16k[idx : idx + chunk_step],
            )
        await _send_event("audio-stop")

        while True:
            raw_line = await asyncio.wait_for(reader.readline(), timeout=45.0)
            if not raw_line:
                raise RuntimeError(f"Unexpected EOF from Wyoming STT at {uri}")
            ev = json.loads(raw_line.decode("utf-8"))
            dlen = int(ev.get("data_length") or 0)
            plen = int(ev.get("payload_length") or 0)
            data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
            if dlen > 0:
                data = json.loads((await reader.readexactly(dlen)).decode("utf-8"))
            if plen > 0:
                await reader.readexactly(plen)
            if ev.get("type") == "transcript":
                return str(data.get("text") or "")
            if ev.get("type") == "error":
                raise RuntimeError(f"Wyoming STT error: {data}")
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


async def wyoming_stream_tts_pcm24k(
    text: str,
    *,
    uri: str,
    voice: str | None = None,
) -> AsyncIterator[bytes]:
    """Stream Wyoming TTS audio chunks and yield 24 kHz mono PCM16 bytes as chunks arrive."""
    host, port = parse_tcp_uri(uri)
    reader, writer = await asyncio.open_connection(host, port)
    try:
        synth_data: dict[str, Any] = {"text": text}
        if voice:
            synth_data["voice"] = {"name": voice}
        writer.write((json.dumps({"type": "synthesize", "data": synth_data}) + "\n").encode())
        await writer.drain()

        stream_rate = SAMPLE_RATE_24K
        while True:
            raw_line = await asyncio.wait_for(reader.readline(), timeout=90.0)
            if not raw_line:
                break
            ev = json.loads(raw_line.decode("utf-8"))
            dlen = int(ev.get("data_length") or 0)
            plen = int(ev.get("payload_length") or 0)
            data: dict[str, Any] = ev.get("data") if isinstance(ev.get("data"), dict) else {}
            if dlen > 0:
                data = json.loads((await reader.readexactly(dlen)).decode("utf-8"))
            payload = await reader.readexactly(plen) if plen > 0 else b""
            ev_type = ev.get("type")
            if ev_type == "audio-start":
                stream_rate = int(data.get("rate") or stream_rate)
            elif ev_type == "audio-chunk" and payload:
                chunk_rate = int(data.get("rate") or stream_rate)
                if chunk_rate == SAMPLE_RATE_24K:
                    yield payload
                else:
                    yield resample_pcm16_mono(
                        payload,
                        src_rate=chunk_rate,
                        dst_rate=SAMPLE_RATE_24K,
                        target_peak=None,
                    )
            elif ev_type == "audio-stop":
                break
            elif ev_type == "error":
                raise RuntimeError(f"Wyoming TTS error from {uri}: {data}")
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


def _extract_pcm_from_multipart(body: bytes, content_type: str) -> bytes:
    m = re.search(r"boundary=([^\s;]+)", content_type)
    if not m:
        raise ValueError(f"Missing multipart boundary in {content_type!r}")
    boundary = m.group(1).strip('"').encode("utf-8")
    parts = body.split(b"--" + boundary)
    for part in parts:
        if b'name="file"' in part:
            sep_idx = part.find(b"\r\n\r\n")
            if sep_idx == -1:
                continue
            payload = part[sep_idx + 4 :]
            if payload.endswith(b"\r\n"):
                payload = payload[:-2]
            return payload
    raise ValueError("Multipart request contained no 'file' field")


class _AsyncGeneratorByteStream(httpx.AsyncByteStream):
    def __init__(self, gen: AsyncIterator[bytes]) -> None:
        self._gen = gen

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._gen:
            yield chunk

    async def aclose(self) -> None:
        aclose_fn = getattr(self._gen, "aclose", None)
        if callable(aclose_fn):
            await aclose_fn()


class LegacyBackendTransport(httpx.AsyncBaseTransport):
    """Translates LoomConversationEngine HTTP calls to Halo's Legacy llama.cpp / Whisper / Wyoming stack."""

    def __init__(self, profile: BackendProfileConfig) -> None:
        self.profile = profile
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(120.0))

    async def aclose(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _adapt_chat_payload(raw_payload: dict[str, Any]) -> dict[str, Any]:
        payload = dict(raw_payload)
        adapted_msgs: list[dict[str, Any]] = []
        for msg in payload.get("messages") or []:
            if not isinstance(msg, dict):
                continue
            cloned = dict(msg)
            if cloned.get("role") == "assistant" and cloned.get("content") is None:
                cloned["content"] = ""
            adapted_msgs.append(cloned)
        payload["messages"] = adapted_msgs
        payload["cache_prompt"] = True
        if "max_completion_tokens" in payload and "max_tokens" not in payload:
            payload["max_tokens"] = payload["max_completion_tokens"]
        return payload

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        raw_body = await request.aread()

        if path == "/v1/chat/completions":
            req_json = json.loads(raw_body.decode("utf-8"))
            adapted = self._adapt_chat_payload(req_json)
            target_url = f"{self.profile.llm_url.rstrip('/')}/v1/chat/completions"
            if adapted.get("stream"):
                out_req = self._client.build_request("POST", target_url, json=adapted)
                upstream_resp = await self._client.send(out_req, stream=True)
                upstream_resp.raise_for_status()

                async def _iter_sse() -> AsyncIterator[bytes]:
                    try:
                        async for chunk in upstream_resp.aiter_raw():
                            yield chunk
                    finally:
                        await upstream_resp.aclose()

                return httpx.Response(
                    upstream_resp.status_code,
                    headers={"content-type": "text/event-stream"},
                    stream=_AsyncGeneratorByteStream(_iter_sse()),
                )

            resp = await self._client.post(target_url, json=adapted)
            resp.raise_for_status()
            return httpx.Response(
                resp.status_code,
                headers={"content-type": "application/json"},
                content=resp.content,
            )

        if path == "/v1/audio/transcriptions":
            ctype = request.headers.get("content-type", "")
            pcm16_16k = _extract_pcm_from_multipart(raw_body, ctype)
            if self.profile.legacy_stt_mode == "wyoming_tcp":
                transcript = await wyoming_transcribe_pcm16_16k(
                    pcm16_16k,
                    uri=self.profile.legacy_stt_wyoming_uri,
                )
            else:
                wav_bytes = pcm16_to_wav_bytes(pcm16_16k, sample_rate=SAMPLE_RATE_16K)
                files = {"file": ("turn.wav", wav_bytes, "audio/wav")}
                data = {"response_format": "json", "temperature": "0.0"}
                resp = await self._client.post(
                    self.profile.legacy_stt_url,
                    data=data,
                    files=files,
                )
                resp.raise_for_status()
                transcript = str(resp.json().get("text") or "")
            return httpx.Response(200, json={"text": transcript})

        if path == "/v1/audio/speech":
            req_json = json.loads(raw_body.decode("utf-8"))
            text = str(req_json.get("input") or "")
            voice = str(req_json.get("voice") or self.profile.tts_voice)
            if self.profile.legacy_tts_mode == "openai_http":
                out_req = self._client.build_request(
                    "POST",
                    self.profile.legacy_tts_http_url,
                    json={
                        "model": self.profile.tts_model_id,
                        "input": text,
                        "voice": voice,
                        "response_format": "pcm",
                    },
                )
                upstream_tts = await self._client.send(out_req, stream=True)
                upstream_tts.raise_for_status()

                async def _iter_http_pcm() -> AsyncIterator[bytes]:
                    try:
                        async for chunk in upstream_tts.aiter_bytes(3840):
                            if chunk:
                                yield chunk
                    finally:
                        await upstream_tts.aclose()

                return httpx.Response(
                    200,
                    headers={"content-type": "application/octet-stream"},
                    stream=_AsyncGeneratorByteStream(_iter_http_pcm()),
                )

            return httpx.Response(
                200,
                headers={"content-type": "application/octet-stream"},
                stream=_AsyncGeneratorByteStream(
                    wyoming_stream_tts_pcm24k(
                        text,
                        uri=self.profile.legacy_tts_wyoming_uri,
                        voice=voice if "10200" not in self.profile.legacy_tts_wyoming_uri else None,
                    )
                ),
            )

        return httpx.Response(404, json={"error": f"Unhandled legacy adapter path: {path}"})


class DryRunBackendTransport(httpx.AsyncBaseTransport):
    """Deterministic multi-turn mock transport exercising prefill, 2-step tools, cues, and TTS."""

    def __init__(self, *, backend_name: str) -> None:
        self.backend_name = backend_name
        self._next_transcript: str = ""

    def set_next_transcript(self, text: str) -> None:
        self._next_transcript = text

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        raw_body = await request.aread()

        if path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": self._next_transcript or "Hi there."})

        if path == "/v1/audio/speech":
            req_json = json.loads(raw_body.decode("utf-8"))
            spoken = str(req_json.get("input") or "Welcome.")
            # 24 kHz mono PCM16 (~60 ms per word, split into multiple streaming chunks)
            n_frames = max(12, min(140, len(spoken.split()) * 4))
            pcm_chunk = (b"\x20\x01" * (FRAME_BYTES_24K // 2)) * 4

            async def _stream_pcm() -> AsyncIterator[bytes]:
                remaining = n_frames
                while remaining > 0:
                    step = min(4, remaining)
                    yield pcm_chunk[: step * FRAME_BYTES_24K]
                    remaining -= step

            return httpx.Response(
                200,
                headers={"content-type": "application/octet-stream"},
                stream=_AsyncGeneratorByteStream(_stream_pcm()),
            )

        if path == "/v1/chat/completions":
            payload = json.loads(raw_body.decode("utf-8"))
            messages: list[dict[str, Any]] = payload.get("messages") or []
            is_stream = bool(payload.get("stream"))
            last_msg = messages[-1] if messages else {}
            last_role = str(last_msg.get("role") or "")
            last_content = last_msg.get("content")

            # Non-streaming vision prefill
            if not is_stream:
                scene = (
                    "SCENE: One visitor in a navy blue jacket, tan trousers, and dark cap "
                    "standing on the front porch in clear late-afternoon light."
                )
                headers = (
                    {"x-loom-checkpoint": "ckpt-prefill-1"} if self.backend_name == "loom" else {}
                )
                return httpx.Response(
                    200,
                    headers=headers,
                    json={
                        "choices": [{"message": {"role": "assistant", "content": scene}}],
                        "usage": {"prompt_tokens": 580, "completion_tokens": 24},
                    },
                )

            # Determine contextual assistant turn or tool call
            kv_tokens = 612 if self.backend_name == "loom" else 540
            tool_call: dict[str, Any] | None = None
            reply_text = "How can I help you today?"

            if last_role == "tool":
                tool_name = str(last_msg.get("name") or "")
                if tool_name == "end_session":
                    reply_text = "Thanks for stopping by, enjoy the rest of your afternoon!"
                else:
                    reply_text = (
                        "I have let the household know right away. "
                        "Lovely clear 68-degree afternoon out there while you wait!"
                    )
            elif isinstance(last_content, str):
                low = last_content.lower()
                if "waiting quietly after household notification" in low:
                    reply_text = "Still a nice pleasant breeze out on the porch this afternoon, someone should be right with you."
                elif "session time limit reached" in low:
                    reply_text = "Thanks for your patience this afternoon, please take care!"
                elif any(k in low for k in ("fedex", "amazon", "sprinkler", "parcel", "package")):
                    urgent = "sprinkler" in low
                    tool_call = {
                        "index": 0,
                        "id": "call_dry_1",
                        "type": "function",
                        "function": {
                            "name": "notify_occupants",
                            "arguments": json.dumps(
                                {
                                    "visitor_name": "Alex" if "alex" in low else "",
                                    "affiliation": "FedEx" if "fedex" in low else "Courier",
                                    "purpose": last_content[:100],
                                    "announcement": "A visitor is at the front door.",
                                    "urgent": urgent,
                                }
                            ),
                        },
                    }
                    reply_text = ""
                elif "thanks anyway" in low or ("good afternoon" in low and "no problem" in low):
                    tool_call = {
                        "index": 0,
                        "id": "call_dry_end",
                        "type": "function",
                        "function": {
                            "name": "end_session",
                            "arguments": json.dumps({"reason": "visitor_concluded"}),
                        },
                    }
                    reply_text = ""
                elif "solar" in low:
                    reply_text = (
                        "Thank you for stopping by, we are not looking for solar estimates today."
                    )
                else:
                    reply_text = "Good afternoon! How can I help you today?"

            async def _sse_events() -> AsyncIterator[bytes]:
                if self.backend_name == "loom":
                    yield (
                        f'data: {{"session":"dry","position":{kv_tokens},"choices":[]}}\n\n'
                    ).encode()
                if tool_call is not None:
                    ev = {"choices": [{"delta": {"tool_calls": [tool_call]}}]}
                    yield f"data: {json.dumps(ev)}\n\n".encode()
                    comp_toks = 28
                else:
                    words = reply_text.split(" ")
                    mid = max(1, len(words) // 2)
                    part1 = " ".join(words[:mid]) + (" " if mid < len(words) else "")
                    part2 = " ".join(words[mid:])
                    yield f'data: {{"choices":[{{"delta":{{"content":{json.dumps(part1)}}}}}]}}\n\n'.encode()
                    if part2:
                        yield f'data: {{"choices":[{{"delta":{{"content":{json.dumps(part2)}}}}}]}}\n\n'.encode()
                    comp_toks = max(6, len(words) + 3)

                tail_obj: dict[str, Any] = {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": kv_tokens + 42,
                        "completion_tokens": comp_toks,
                        "prompt_tokens_details": {"cached_tokens": kv_tokens},
                    },
                }
                if self.backend_name in {"legacy", "rocm"}:
                    tail_obj["timings"] = {
                        "cache_n": kv_tokens,
                        "predicted_per_second": 54.5 if self.backend_name == "rocm" else 42.5,
                    }
                yield f"data: {json.dumps(tail_obj)}\n\n".encode()
                yield b"data: [DONE]\n\n"

            headers = (
                {"content-type": "text/event-stream", "x-loom-checkpoint": "ckpt-turn"}
                if self.backend_name == "loom"
                else {"content-type": "text/event-stream"}
            )
            return httpx.Response(
                200,
                headers=headers,
                stream=_AsyncGeneratorByteStream(_sse_events()),
            )

        return httpx.Response(404, json={"error": f"Unknown dry-run path {path}"})


class InstrumentedTransport(httpx.AsyncBaseTransport):
    """Non-invasive perf_counter interceptor recording STT, VLM (TTFT/tok/s/KV), and streaming TTS."""

    def __init__(self, inner: httpx.AsyncBaseTransport, collector: TurnTraceCollector) -> None:
        self._inner = inner
        self._collector = collector

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        raw_req = await request.aread()
        t0 = time.perf_counter()

        if path == "/v1/audio/transcriptions":
            resp = await self._inner.handle_async_request(request)
            await resp.aread()
            self._collector.stt_calls.append(
                SttCallTelemetry(wall_ms=(time.perf_counter() - t0) * 1000.0)
            )
            return resp

        if path == "/v1/audio/speech":
            resp = await self._inner.handle_async_request(request)

            async def _tap_tts() -> AsyncIterator[bytes]:
                first_ms: float | None = None
                pcm_bytes = 0
                try:
                    async for chunk in resp.aiter_raw():
                        if not chunk:
                            continue
                        if first_ms is None:
                            first_ms = (time.perf_counter() - t0) * 1000.0
                        pcm_bytes += len(chunk)
                        yield chunk
                finally:
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    audio_ms = (pcm_bytes / float(SAMPLE_RATE_24K * 2)) * 1000.0
                    rtf = (wall_ms / audio_ms) if audio_ms > 0.0 else 0.0
                    self._collector.tts_calls.append(
                        TtsCallTelemetry(
                            first_chunk_ms=first_ms if first_ms is not None else wall_ms,
                            wall_ms=wall_ms,
                            pcm_bytes=pcm_bytes,
                            audio_ms=audio_ms,
                            rtf=rtf,
                        )
                    )
                    await resp.aclose()

            return httpx.Response(
                resp.status_code,
                headers=resp.headers,
                stream=_AsyncGeneratorByteStream(_tap_tts()),
            )

        if path == "/v1/chat/completions":
            req_obj = json.loads(raw_req.decode("utf-8"))
            is_stream = bool(req_obj.get("stream"))
            resp = await self._inner.handle_async_request(request)
            if not is_stream:
                body = await resp.aread()
                wall_ms = (time.perf_counter() - t0) * 1000.0
                data = json.loads(body.decode("utf-8"))
                usage = data.get("usage") or {}
                ptoks = int(usage.get("prompt_tokens") or 0)
                ctoks = int(usage.get("completion_tokens") or 0)
                ptd = usage.get("prompt_tokens_details") or {}
                kv_toks: int | None = (
                    int(ptd["cached_tokens"]) if isinstance(ptd.get("cached_tokens"), int) else None
                )
                timings = data.get("timings") or {}
                if kv_toks is None and isinstance(timings.get("cache_n"), int):
                    kv_toks = int(timings["cache_n"])
                tps = (ctoks / (wall_ms / 1000.0)) if wall_ms > 0.0 and ctoks > 0 else 0.0
                self._collector.llm_calls.append(
                    LlmCallTelemetry(
                        is_stream=False,
                        ttft_ms=wall_ms,
                        wall_ms=wall_ms,
                        decode_ms=0.0,
                        prompt_tokens=ptoks,
                        completion_tokens=ctoks,
                        kv_attached_tokens=kv_toks,
                        decode_tps=tps,
                        had_tool_call=False,
                    )
                )
                return resp

            async def _tap_sse() -> AsyncIterator[bytes]:
                ttft_ms: float | None = None
                prompt_tokens = 0
                completion_tokens = 0
                delta_events = 0
                kv_toks: int | None = None
                reported_tps: float = 0.0
                had_tool = False
                line_buf = bytearray()
                try:
                    async for raw_chunk in resp.aiter_raw():
                        if not raw_chunk:
                            continue
                        line_buf.extend(raw_chunk)
                        while b"\n" in line_buf:
                            nl_idx = line_buf.index(b"\n")
                            raw_line = bytes(line_buf[:nl_idx]).decode("utf-8", errors="replace")
                            del line_buf[: nl_idx + 1]
                            stripped = raw_line.strip()
                            if not stripped.startswith("data:"):
                                continue
                            payload_str = stripped[5:].strip()
                            if not payload_str or payload_str == "[DONE]":
                                continue
                            with contextlib.suppress(json.JSONDecodeError):
                                ev = json.loads(payload_str)
                                if not isinstance(ev, dict):
                                    continue
                                if "session" in ev and isinstance(ev.get("position"), int):
                                    kv_toks = int(ev["position"])
                                usage_obj = ev.get("usage")
                                if isinstance(usage_obj, dict):
                                    prompt_tokens = int(
                                        usage_obj.get("prompt_tokens") or prompt_tokens
                                    )
                                    completion_tokens = int(
                                        usage_obj.get("completion_tokens") or completion_tokens
                                    )
                                    ptd = usage_obj.get("prompt_tokens_details")
                                    if isinstance(ptd, dict) and isinstance(
                                        ptd.get("cached_tokens"), int
                                    ):
                                        kv_toks = int(ptd["cached_tokens"])
                                timings_obj = ev.get("timings")
                                if isinstance(timings_obj, dict):
                                    if isinstance(timings_obj.get("cache_n"), int):
                                        kv_toks = int(timings_obj["cache_n"])
                                    if isinstance(
                                        timings_obj.get("predicted_per_second"), int | float
                                    ):
                                        reported_tps = float(timings_obj["predicted_per_second"])
                                choices = ev.get("choices") or []
                                if choices:
                                    delta = choices[0].get("delta") or {}
                                    has_content = bool(delta.get("content"))
                                    has_tc = bool(delta.get("tool_calls"))
                                    if has_tc:
                                        had_tool = True
                                    if has_content or has_tc:
                                        delta_events += 1
                                        if ttft_ms is None:
                                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        yield raw_chunk
                finally:
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    eff_ttft = ttft_ms if ttft_ms is not None else wall_ms
                    decode_ms = max(0.0, wall_ms - eff_ttft)
                    eff_ctoks = completion_tokens if completion_tokens > 0 else delta_events
                    if eff_ctoks >= 2 and decode_ms >= 4.0:
                        tps = (eff_ctoks - 1) / (decode_ms / 1000.0)
                    elif eff_ctoks >= 1 and wall_ms > 0.0:
                        tps = eff_ctoks / (wall_ms / 1000.0)
                    elif reported_tps > 0.0:
                        tps = reported_tps
                    else:
                        tps = 0.0
                    self._collector.llm_calls.append(
                        LlmCallTelemetry(
                            is_stream=True,
                            ttft_ms=eff_ttft,
                            wall_ms=wall_ms,
                            decode_ms=decode_ms,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=eff_ctoks,
                            kv_attached_tokens=kv_toks,
                            decode_tps=tps,
                            had_tool_call=had_tool,
                        )
                    )
                    await resp.aclose()

            return httpx.Response(
                resp.status_code,
                headers=resp.headers,
                stream=_AsyncGeneratorByteStream(_tap_sse()),
            )

        return await self._inner.handle_async_request(request)


class _DeterministicDryRunVadGate:
    """Deterministic speech gate for synthetic harmonic --dry-run clips while benchmarking Silero ONNX."""

    def __init__(self, real_silero: SpeechProbabilityGate | None = None) -> None:
        self._real_silero = real_silero

    def reset(self) -> None:
        if self._real_silero is not None:
            self._real_silero.reset()

    def speech_probability(self, pcm16_16k: bytes) -> float:
        if self._real_silero is not None:
            # Execute the real ONNX inference so CPU VAD latency reflects actual Silero v5 cost
            _ = self._real_silero.speech_probability(pcm16_16k)
        even = len(pcm16_16k) - (len(pcm16_16k) % 2)
        if even <= 0:
            return 0.0
        arr = np.frombuffer(pcm16_16k[:even], dtype="<i2").astype(np.float32)
        rms = float(np.sqrt(np.mean(arr * arr)))
        return 0.94 if rms >= 450.0 else 0.02


class ApuTelemetrySampler:
    """Low-overhead sysfs + optional amd-smi APU power, clock, and temperature sampler."""

    def __init__(self, *, interval_seconds: float = 0.15) -> None:
        self.interval_seconds = max(0.05, float(interval_seconds))
        self._power_path = self._first_glob(
            "/sys/class/drm/card*/device/hwmon/hwmon*/power1_average"
        ) or self._first_glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_input")
        self._gfx_freq_path = self._first_glob(
            "/sys/class/drm/card*/device/hwmon/hwmon*/freq1_input"
        )
        self._temp_path = self._first_glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp1_input")
        self._cpu_freq_paths = sorted(
            Path(p) for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")
        )
        self._governor_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        self._epp_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")

        self.watts: list[float] = []
        self.gfx_mhz: list[float] = []
        self.cpu_peak_mhz: list[float] = []
        self.temps_c: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _first_glob(pattern: str) -> Path | None:
        matches = sorted(glob.glob(pattern))
        return Path(matches[0]) if matches else None

    @staticmethod
    def _read_int(path: Path | None) -> int | None:
        if path is None or not path.is_file():
            return None
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    @staticmethod
    def _read_str(path: Path) -> str:
        if not path.is_file():
            return "unavailable"
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            return "unavailable"

    def _sample_once(self) -> None:
        uw = self._read_int(self._power_path)
        if uw is not None and uw > 0:
            self.watts.append(uw / 1_000_000.0)
        hz = self._read_int(self._gfx_freq_path)
        if hz is not None and hz > 0:
            self.gfx_mhz.append(hz / 1_000_000.0)
        mc = self._read_int(self._temp_path)
        if mc is not None and mc > 0:
            self.temps_c.append(mc / 1_000.0)
        if self._cpu_freq_paths:
            core_khz = [
                val
                for p in self._cpu_freq_paths
                if (val := self._read_int(p)) is not None and val > 0
            ]
            if core_khz:
                self.cpu_peak_mhz.append(max(core_khz) / 1_000.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_seconds)

    def __enter__(self) -> ApuTelemetrySampler:
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="apu-telemetry")
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._sample_once()

    @staticmethod
    def probe_amd_smi_snapshot() -> dict[str, Any]:
        amd_smi_bin = shutil.which("amd-smi")
        if not amd_smi_bin:
            return {}
        try:
            proc = subprocess.run(
                [amd_smi_bin, "metric", "-p", "-c", "-t", "--json"],
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return {}
            parsed = json.loads(proc.stdout)
            gpu0 = (parsed.get("gpu_data") or [{}])[0]

            def _val(section: str, key: str) -> float | None:
                obj = (gpu0.get(section) or {}).get(key)
                if isinstance(obj, dict) and isinstance(obj.get("value"), int | float):
                    return round(float(obj["value"]), 2)
                return None

            return {
                "amd_smi_socket_power_w": _val("power", "apu_average_socket_power")
                or _val("power", "socket_power"),
                "amd_smi_gfx_power_w": _val("power", "apu_average_gfx_power"),
                "amd_smi_sys_power_w": _val("power", "apu_average_sys_power"),
                "amd_smi_gfxclk_mhz": _val("clock", "apu_average_gfxclk_frequency"),
                "amd_smi_fclk_mhz": _val("clock", "apu_average_fclk_frequency"),
                "amd_smi_uclk_mhz": _val("clock", "apu_average_uclk_frequency"),
                "amd_smi_core_maxfreq_mhz": _val("clock", "apu_current_core_maxfreq"),
                "amd_smi_temp_gfx_c": _val("temperature", "apu_temperature_gfx"),
                "amd_smi_temp_soc_c": _val("temperature", "apu_temperature_soc"),
            }
        except Exception:
            return {}

    def summary(self, *, extra_host_telemetry: dict[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sample_count": len(self.watts) or len(self.cpu_peak_mhz),
            "scaling_governor": self._read_str(self._governor_path),
            "energy_performance_preference": self._read_str(self._epp_path),
            "avg_apu_power_w": round(statistics.fmean(self.watts), 2) if self.watts else None,
            "peak_apu_power_w": round(max(self.watts), 2) if self.watts else None,
            "min_apu_power_w": round(min(self.watts), 2) if self.watts else None,
            "avg_gfxclk_mhz": round(statistics.fmean(self.gfx_mhz), 1) if self.gfx_mhz else None,
            "peak_gfxclk_mhz": round(max(self.gfx_mhz), 1) if self.gfx_mhz else None,
            "avg_peak_coreclk_mhz": (
                round(statistics.fmean(self.cpu_peak_mhz), 1) if self.cpu_peak_mhz else None
            ),
            "max_coreclk_mhz": round(max(self.cpu_peak_mhz), 1) if self.cpu_peak_mhz else None,
            "avg_edge_temp_c": round(statistics.fmean(self.temps_c), 1) if self.temps_c else None,
            "peak_edge_temp_c": round(max(self.temps_c), 1) if self.temps_c else None,
        }
        smi = self.probe_amd_smi_snapshot()
        if smi:
            out.update(smi)
        if extra_host_telemetry:
            out.update(extra_host_telemetry)
        return out


def resolve_default_aec_command() -> str:
    native_bin = Path("/usr/local/bin/doorbell-webrtc-apm-worker")
    local_build = REPO_ROOT / "build" / "doorbell-webrtc-apm-worker"
    if native_bin.is_file() and os.access(native_bin, os.X_OK):
        return f"{native_bin} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}"
    if local_build.is_file() and os.access(local_build, os.X_OK):
        return f"{local_build} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}"
    dev_worker = REPO_ROOT / "scripts" / "dev_aec_worker.py"
    return f"{sys.executable} {dev_worker} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}"


def cap_internal_clip_pauses_pcm16_16k(
    pcm16_16k: bytes,
    *,
    max_pause_ms: int = 220,
    silence_rms_threshold: float = 160.0,
) -> bytes:
    """Trim leading/trailing silence and cap mid-sentence TTS comma pauses (< END_SILENCE_MS) so single-turn clips stay single-turn."""
    even = len(pcm16_16k) - (len(pcm16_16k) % 2)
    if even <= 0:
        return b""
    n_frames = even // FRAME_BYTES_16K
    if n_frames <= 4:
        return pcm16_16k[:even]

    frames = [
        pcm16_16k[idx * FRAME_BYTES_16K : (idx + 1) * FRAME_BYTES_16K] for idx in range(n_frames)
    ]
    tail = pcm16_16k[n_frames * FRAME_BYTES_16K : even]
    is_voiced: list[bool] = []
    for fr in frames:
        arr = np.frombuffer(fr, dtype="<i2").astype(np.float32)
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        is_voiced.append(rms >= silence_rms_threshold)

    if not any(is_voiced):
        return pcm16_16k[:even]

    first_voiced = is_voiced.index(True)
    last_voiced = len(is_voiced) - 1 - is_voiced[::-1].index(True)
    max_silent_frames = max(1, max_pause_ms // FRAME_MS)

    out_frames: list[bytes] = []
    silent_run = 0
    for idx in range(first_voiced, last_voiced + 1):
        if is_voiced[idx]:
            silent_run = 0
            out_frames.append(frames[idx])
        else:
            silent_run += 1
            if silent_run <= max_silent_frames:
                out_frames.append(frames[idx])
    if tail and last_voiced == n_frames - 1:
        out_frames.append(tail)
    return b"".join(out_frames)


def _try_load_cached_clip_bank(clips_dir: Path | None) -> dict[str, bytes] | None:
    if clips_dir is None or not clips_dir.is_dir():
        return None
    if not all((clips_dir / f"{utt_id}.pcm").is_file() for utt_id in FROZEN_VISITOR_UTTERANCES):
        return None
    return {
        utt_id: (clips_dir / f"{utt_id}.pcm").read_bytes() for utt_id in FROZEN_VISITOR_UTTERANCES
    }


async def ensure_visitor_clip_bank(
    *,
    dry_run: bool,
    clips_dir: Path | None,
    synth_wyoming_uri: str | None,
    synth_speech_url: str,
    synth_model: str,
    synth_voice: str,
) -> dict[str, bytes]:
    """Load cached deterministic 16 kHz PCM16 visitor utterances or synthesize once and freeze."""
    cached = await asyncio.to_thread(_try_load_cached_clip_bank, clips_dir)
    if cached is not None:
        return cached
    bank: dict[str, bytes] = {}

    if dry_run:
        for utt_id, text in FROZEN_VISITOR_UTTERANCES.items():
            bank[utt_id] = synthesize_harmonic_speech_pcm16_16k(text)
    elif synth_wyoming_uri:
        for utt_id, text in FROZEN_VISITOR_UTTERANCES.items():
            pcm24_parts: list[bytes] = []
            async for chunk in wyoming_stream_tts_pcm24k(text, uri=synth_wyoming_uri, voice=None):
                pcm24_parts.append(chunk)
            bank[utt_id] = cap_internal_clip_pauses_pcm16_16k(
                resample_pcm16_mono(
                    b"".join(pcm24_parts),
                    src_rate=SAMPLE_RATE_24K,
                    dst_rate=SAMPLE_RATE_16K,
                    target_peak=13500,
                )
            )
    else:
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
            for utt_id, text in FROZEN_VISITOR_UTTERANCES.items():
                resp = await client.post(
                    f"{synth_speech_url.rstrip('/')}/v1/audio/speech",
                    json={
                        "model": synth_model,
                        "input": text,
                        "voice": synth_voice,
                        "response_format": "pcm",
                    },
                )
                resp.raise_for_status()
                bank[utt_id] = cap_internal_clip_pauses_pcm16_16k(
                    resample_pcm16_mono(
                        resp.content,
                        src_rate=SAMPLE_RATE_24K,
                        dst_rate=SAMPLE_RATE_16K,
                        target_peak=13500,
                    )
                )

    if clips_dir is not None:
        await asyncio.to_thread(_persist_clip_bank, clips_dir, bank)
    return bank


def _persist_clip_bank(clips_dir: Path, bank: dict[str, bytes]) -> None:
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}
    for utt_id, pcm in bank.items():
        out_file = clips_dir / f"{utt_id}.pcm"
        out_file.write_bytes(pcm)
        manifest[utt_id] = {
            "text": FROZEN_VISITOR_UTTERANCES[utt_id],
            "bytes": len(pcm),
            "duration_ms": round(len(pcm) / float(BYTES_PER_MS_16K), 1),
        }
    (clips_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


async def run_acoustic_frontend_turn(
    *,
    aec: WebRtcApmClient,
    vad_gate: SpeechProbabilityGate | None,
    visitor_pcm16_16k: bytes,
    greeting_pcm24k: bytes,
    end_silence_ms: int,
    silero_threshold: float,
    barge_in_mode: bool,
) -> AcousticTurnMetrics:
    """Stream 20 ms capture frames through WebRTC APM + Silero VAD + FullDuplexBargeInController."""
    await aec.reset()
    if vad_gate is not None:
        vad_gate.reset()

    barge_triggered = False

    def _on_barge(_new_gen: int) -> None:
        nonlocal barge_triggered
        barge_triggered = True

    controller = FullDuplexBargeInController(
        end_silence_ms=end_silence_ms,
        silero_vad=vad_gate,
        silero_vad_threshold=silero_threshold,
        on_barge_in=_on_barge,
    )

    total_cpu_s = 0.0
    frames_processed = 0
    last_frame_s = 0.0
    peak_erle = 0.0
    silence_frame_16k = b"\x00" * FRAME_BYTES_16K

    # 1. Warm pre-roll floor (160 ms = 8 frames)
    for _ in range(8):
        ft0 = time.perf_counter()
        cap_frame = await aec.process_capture(silence_frame_16k, sample_rate=SAMPLE_RATE_16K)
        _ = controller.process_frame(cap_frame)
        total_cpu_s += time.perf_counter() - ft0
        frames_processed += 1

    # Prepare aligned 20 ms visitor frames (boosted during barge-in so visitor voice > barge_in_min_rms)
    even_vis = len(visitor_pcm16_16k) - (len(visitor_pcm16_16k) % 2)
    vis_arr = np.frombuffer(visitor_pcm16_16k[:even_vis], dtype="<i2").astype(np.float32)
    if barge_in_mode and vis_arr.size > 0:
        cur_rms = float(np.sqrt(np.mean(vis_arr * vis_arr))) or 1.0
        if cur_rms < 4200.0:
            vis_arr = np.clip(vis_arr * (4500.0 / cur_rms), -32767, 32767)
    pad_rem = (-int(vis_arr.size)) % (FRAME_BYTES_16K // 2)
    if pad_rem:
        vis_arr = np.concatenate([vis_arr, np.zeros(pad_rem, dtype=np.float32)])
    vis_pcm_aligned = vis_arr.astype("<i2").tobytes()
    n_vis_frames = len(vis_pcm_aligned) // FRAME_BYTES_16K

    # 2. Optional active 24 kHz greeting playback + delayed acoustic echo coupling for barge-in test
    delay_frames = max(0, aec.stream_delay_ms // FRAME_MS)
    lead_in_frames = delay_frames + 32
    render_frames_24k: list[bytes] = []
    echo_frames_16k: list[np.ndarray[Any, Any]] = []
    if barge_in_mode:
        controller.begin_assistant_turn(echo_active=True)
        src_render = (
            greeting_pcm24k
            if len(greeting_pcm24k) >= FRAME_BYTES_24K * 12
            else (b"\x40\x06" * (FRAME_BYTES_24K // 2)) * 40
        )
        total_needed = lead_in_frames + n_vis_frames + 30
        while len(src_render) < total_needed * FRAME_BYTES_24K:
            src_render = src_render + src_render
        for idx in range(total_needed):
            r24 = src_render[idx * FRAME_BYTES_24K : (idx + 1) * FRAME_BYTES_24K]
            render_frames_24k.append(r24)
            r16_bytes = resample_pcm16_mono(
                r24,
                src_rate=SAMPLE_RATE_24K,
                dst_rate=SAMPLE_RATE_16K,
                target_peak=None,
            )
            r16_arr = np.frombuffer(r16_bytes[:FRAME_BYTES_16K], dtype="<i2").astype(np.float32)
            if r16_arr.size < FRAME_BYTES_16K // 2:
                r16_arr = np.pad(r16_arr, (0, (FRAME_BYTES_16K // 2) - r16_arr.size))
            echo_frames_16k.append(r16_arr * 0.14)

        # Stream lead-in echo-only frames (~760 ms) so WebRTC AEC3 adaptive filter converges before interruption
        for idx in range(lead_in_frames):
            ft0 = time.perf_counter()
            r24 = render_frames_24k[idx]
            r_arr = np.frombuffer(r24, dtype="<i2").astype(np.float32)
            r_rms = float(np.sqrt(np.mean(r_arr * r_arr))) if r_arr.size else 0.0
            await aec.observe_render(r24, sample_rate=SAMPLE_RATE_24K)
            controller.set_echo_window_active(True, render_rms=r_rms)
            echo_idx = idx - delay_frames
            if echo_idx >= 0:
                mic_bytes = (
                    np.clip(np.round(echo_frames_16k[echo_idx]), -32767, 32767)
                    .astype("<i2")
                    .tobytes()
                )
            else:
                mic_bytes = silence_frame_16k
            cap_frame = await aec.process_capture(mic_bytes, sample_rate=SAMPLE_RATE_16K)
            peak_erle = max(peak_erle, cap_frame.erle_db)
            _ = controller.process_frame(cap_frame)
            total_cpu_s += time.perf_counter() - ft0
            frames_processed += 1

    # 3. Stream visitor speech frames
    committed: CompletedVisitorTurn | None = None
    render_cursor = lead_in_frames
    for f_idx in range(n_vis_frames):
        vis_slice = vis_pcm_aligned[f_idx * FRAME_BYTES_16K : (f_idx + 1) * FRAME_BYTES_16K]
        ft0 = time.perf_counter()
        if barge_in_mode and controller.speaking_active and render_cursor < len(render_frames_24k):
            r24 = render_frames_24k[render_cursor]
            r_arr = np.frombuffer(r24, dtype="<i2").astype(np.float32)
            r_rms = float(np.sqrt(np.mean(r_arr * r_arr))) if r_arr.size else 0.0
            await aec.observe_render(r24, sample_rate=SAMPLE_RATE_24K)
            controller.set_echo_window_active(True, render_rms=r_rms)
            echo_src = echo_frames_16k[render_cursor - delay_frames]
            v_arr = np.frombuffer(vis_slice, dtype="<i2").astype(np.float32)
            mixed = np.clip(np.round(v_arr + echo_src), -32767, 32767).astype("<i2").tobytes()
            render_cursor += 1
        else:
            mixed = vis_slice

        cap_frame = await aec.process_capture(mixed, sample_rate=SAMPLE_RATE_16K)
        peak_erle = max(peak_erle, cap_frame.erle_db)
        ev = controller.process_frame(cap_frame)
        dt = time.perf_counter() - ft0
        total_cpu_s += dt
        last_frame_s = dt
        frames_processed += 1
        if isinstance(ev, CompletedVisitorTurn):
            committed = ev
            break

    # 4. Stream trailing silence frames until END_SILENCE_MS endpointing commits
    trailing_silence_ms = 0
    max_silence_frames = (end_silence_ms // FRAME_MS) + 15
    if committed is None:
        for _ in range(max_silence_frames):
            trailing_silence_ms += FRAME_MS
            ft0 = time.perf_counter()
            cap_frame = await aec.process_capture(silence_frame_16k, sample_rate=SAMPLE_RATE_16K)
            ev = controller.process_frame(cap_frame)
            dt = time.perf_counter() - ft0
            total_cpu_s += dt
            last_frame_s = dt
            frames_processed += 1
            if isinstance(ev, CompletedVisitorTurn):
                committed = ev
                break

    if committed is None:
        # Fallback safety so an ultra-quiet clip never stalls a benchmark run
        committed = CompletedVisitorTurn(
            pcm16_16k=vis_pcm_aligned,
            duration_ms=n_vis_frames * FRAME_MS,
            barge_in=barge_triggered,
            generation_id=controller.generation_id,
        )
        trailing_silence_ms = end_silence_ms

    utterance_cpu_ms = total_cpu_s * 1000.0
    return AcousticTurnMetrics(
        committed_pcm16_16k=committed.pcm16_16k,
        input_speech_ms=round(n_vis_frames * float(FRAME_MS), 1),
        committed_turn_ms=committed.duration_ms,
        end_silence_configured_ms=float(end_silence_ms),
        end_silence_committed_ms=float(trailing_silence_ms),
        utterance_cpu_ms=round(utterance_cpu_ms, 2),
        frame_mean_ms=round(utterance_cpu_ms / max(1, frames_processed), 3),
        commit_frame_ms=round(last_frame_s * 1000.0, 3),
        barge_in_triggered=barge_triggered or committed.barge_in,
        peak_erle_db=round(peak_erle, 2),
        frames_processed=frames_processed,
    )


def _build_engine_for_profile(
    *,
    base_settings: Settings,
    base_lock: LoomLockfile,
    rocm_lock: RocmLockfile,
    profile: BackendProfileConfig,
    collector: TurnTraceCollector,
    dry_run: bool,
) -> tuple[LoomConversationEngine, DryRunBackendTransport | None]:
    dry_transport: DryRunBackendTransport | None = None
    if dry_run:
        dry_transport = DryRunBackendTransport(backend_name=profile.name)
        inner: httpx.AsyncBaseTransport = dry_transport
    elif profile.name == "legacy":
        inner = LegacyBackendTransport(profile)
    else:
        inner = httpx.AsyncHTTPTransport()

    instrumented = InstrumentedTransport(inner, collector)
    if profile.name == "rocm":
        rocm_cfg = base_settings.model_copy(
            update={
                "inference_backend": "rocm",
                "rocm_llm_url": profile.llm_url,
                "rocm_speech_url": profile.speech_url,
                "loom_tts_voice": profile.tts_voice,
                "rocm_request_timeout_seconds": 90.0,
            }
        )
        engine: LoomConversationEngine = RocmConversationEngine(
            settings=rocm_cfg,
            lock=rocm_lock,
            http_transport=instrumented,
        )
    else:
        cfg = base_settings.model_copy(
            update={
                "inference_backend": "loom",
                "loom_llm_url": profile.llm_url,
                "loom_speech_url": profile.speech_url,
                "loom_tts_voice": profile.tts_voice,
                "loom_request_timeout_seconds": 90.0,
            }
        )
        engine = LoomConversationEngine(
            settings=cfg,
            lock=base_lock,
            http_transport=instrumented,
        )
    engine.llm_model_id = profile.llm_model_id
    engine.stt_model_id = profile.stt_model_id
    engine.tts_model_id = profile.tts_model_id
    return engine, dry_transport


async def run_backend_profile_benchmark(
    *,
    profile: BackendProfileConfig,
    settings: Settings,
    lock: LoomLockfile,
    rocm_lock: RocmLockfile,
    clip_bank: dict[str, bytes],
    porch_jpeg: bytes,
    aec: WebRtcApmClient,
    vad_gate: SpeechProbabilityGate | None,
    dry_run: bool,
    warmup_repetitions: int,
    repetitions: int,
    power_mode_label: str,
    nominal_tdp_watts: int | None,
    extra_host_telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    collector = TurnTraceCollector()
    engine, dry_transport = _build_engine_for_profile(
        base_settings=settings,
        base_lock=lock,
        rocm_lock=rocm_lock,
        profile=profile,
        collector=collector,
        dry_run=dry_run,
    )

    try:
        # 1. Warm greeting TTS cache (matching live startup warm_greeting_cache)
        if warmup_repetitions > 0:
            collector.reset()
            _ = await engine.synthesize_greeting_pcm24k()

        collector.reset()
        t_greet0 = time.perf_counter()
        greeting_pcm24k = await engine.synthesize_greeting_pcm24k()
        greeting_synth_wall_ms = (time.perf_counter() - t_greet0) * 1000.0
        greeting_tts_call = collector.tts_calls[-1] if collector.tts_calls else None
        greeting_audio_ms = (len(greeting_pcm24k) / float(SAMPLE_RATE_24K * 2)) * 1000.0

        # 2. Optional full end-to-end warm-up passes (excluded from timed aggregations)
        for w_idx in range(warmup_repetitions):
            await _execute_single_repetition(
                rep_index=-(w_idx + 1),
                is_warmup=True,
                engine=engine,
                collector=collector,
                dry_transport=dry_transport,
                settings=settings,
                clip_bank=clip_bank,
                porch_jpeg=porch_jpeg,
                greeting_pcm24k=greeting_pcm24k,
                greeting_audio_ms=greeting_audio_ms,
                aec=aec,
                vad_gate=vad_gate,
            )

        # 3. Timed repetitions under continuous APU telemetry sampling
        session_records: list[dict[str, Any]] = []
        turn_records: list[dict[str, Any]] = []
        with ApuTelemetrySampler(interval_seconds=0.15) as apu_sampler:
            t_matrix0 = time.perf_counter()
            for rep_idx in range(repetitions):
                s_recs, t_recs = await _execute_single_repetition(
                    rep_index=rep_idx,
                    is_warmup=False,
                    engine=engine,
                    collector=collector,
                    dry_transport=dry_transport,
                    settings=settings,
                    clip_bank=clip_bank,
                    porch_jpeg=porch_jpeg,
                    greeting_pcm24k=greeting_pcm24k,
                    greeting_audio_ms=greeting_audio_ms,
                    aec=aec,
                    vad_gate=vad_gate,
                )
                session_records.extend(s_recs)
                turn_records.extend(t_recs)
            timed_wall_s = time.perf_counter() - t_matrix0

        apu_summary = apu_sampler.summary(extra_host_telemetry=extra_host_telemetry)
        return _aggregate_backend_results(
            profile=profile,
            power_mode_label=power_mode_label,
            nominal_tdp_watts=nominal_tdp_watts,
            dry_run=dry_run,
            warmup_repetitions=warmup_repetitions,
            repetitions=repetitions,
            porch_jpeg_bytes=len(porch_jpeg),
            greeting_pcm_bytes=len(greeting_pcm24k),
            greeting_audio_ms=greeting_audio_ms,
            greeting_synth_wall_ms=greeting_synth_wall_ms,
            greeting_first_chunk_ms=(
                greeting_tts_call.first_chunk_ms
                if greeting_tts_call is not None
                else greeting_synth_wall_ms
            ),
            timed_wall_seconds=timed_wall_s,
            session_records=session_records,
            turn_records=turn_records,
            apu_telemetry=apu_summary,
        )
    finally:
        await engine.aclose()


async def _execute_single_repetition(
    *,
    rep_index: int,
    is_warmup: bool,
    engine: LoomConversationEngine,
    collector: TurnTraceCollector,
    dry_transport: DryRunBackendTransport | None,
    settings: Settings,
    clip_bank: dict[str, bytes],
    porch_jpeg: bytes,
    greeting_pcm24k: bytes,
    greeting_audio_ms: float,
    aec: WebRtcApmClient,
    vad_gate: SpeechProbabilityGate | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    session_records: list[dict[str, Any]] = []
    turn_records: list[dict[str, Any]] = []

    for scenario_idx, scenario in enumerate(DOORBELL_SCENARIOS):
        tag = f"w{abs(rep_index)}" if is_warmup else f"r{rep_index}"
        session_id = f"e2e-{engine.settings.loom_tts_voice}-{tag}-{scenario.scenario_id}-{time.time_ns() % 1_000_000}"
        ctx = LoomSessionContext(
            session_id=session_id,
            occupants_home_count=scenario.occupants_home_count,
            door_state="closed",
            trigger_reason=scenario.trigger_reason,
            environment_context=TRUSTED_ENV_CONTEXT,
        )

        # Unique realistic camera frame per visitor session (prevents artificial cross-visitor image KV reuse)
        scenario_jpeg = (
            build_synthetic_porch_jpeg(
                1024, 576, variant_seed=(rep_index + 10) * 17 + scenario_idx + 1
            )
            if len(porch_jpeg) > 1024
            else porch_jpeg
        )

        # Parallel multimodal prefill during cached opening greeting window
        collector.reset()
        t_pre0 = time.perf_counter()
        await engine.prefill_session_context(ctx=ctx, snapshot_jpeg=scenario_jpeg)
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
        prefill_llm = collector.llm_calls[-1] if collector.llm_calls else None
        within_greeting = prefill_ms <= greeting_audio_ms
        session_records.append(
            {
                "rep": rep_index,
                "scenario_id": scenario.scenario_id,
                "session_id": session_id,
                "prefill_ms": round(prefill_ms, 2),
                "greeting_window_ms": round(greeting_audio_ms, 2),
                "prefill_within_greeting_window": within_greeting,
                "prefill_headroom_ms": round(greeting_audio_ms - prefill_ms, 2),
                "prefill_prompt_tokens": prefill_llm.prompt_tokens if prefill_llm else 0,
                "prefill_completion_tokens": prefill_llm.completion_tokens if prefill_llm else 0,
                "visual_summary": ctx.visual_summary,
            }
        )

        for step_num, step in enumerate(scenario.steps, start=1):
            collector.reset()
            pcm_out_bytes = 0
            notify_ts: float | None = None
            dispatched_notif: OccupantNotification | None = None

            def _on_pcm(
                chunk: bytes,
                _gen: int,
            ) -> None:
                nonlocal pcm_out_bytes
                pcm_out_bytes += len(chunk)

            if step.kind == "visitor_audio":
                raw_clip = clip_bank[step.utterance_id]
                acoustic = await run_acoustic_frontend_turn(
                    aec=aec,
                    vad_gate=vad_gate,
                    visitor_pcm16_16k=raw_clip,
                    greeting_pcm24k=greeting_pcm24k,
                    end_silence_ms=settings.end_silence_ms,
                    silero_threshold=settings.silero_vad_threshold,
                    barge_in_mode=step.barge_in,
                )
                if dry_transport is not None:
                    dry_transport.set_next_transcript(step.expected_transcript)

                turn_commit_t0 = time.perf_counter()

                def _on_notify(
                    notif: OccupantNotification,
                    _t0: float = turn_commit_t0,
                    _ctx: LoomSessionContext = ctx,
                ) -> None:
                    nonlocal notify_ts, dispatched_notif
                    if notify_ts is None:
                        notify_ts = time.perf_counter() - _t0
                    dispatched_notif = notif
                    _ctx.notified_occupants = True

                res = await engine.run_visitor_turn(
                    ctx=ctx,
                    pcm16_16k=acoustic.committed_pcm16_16k,
                    generation_id=step_num,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=_on_pcm,
                    on_notification=_on_notify,
                    barge_in=acoustic.barge_in_triggered,
                )
                turn_wall_ms = (time.perf_counter() - turn_commit_t0) * 1000.0
                wer, sim = compute_word_error_rate(
                    step.expected_transcript,
                    res.visitor_transcript,
                )
                pipeline_first_audio_ms = res.first_audio_seconds * 1000.0
                true_e2e_excl_silence_ms = acoustic.commit_frame_ms + pipeline_first_audio_ms
                true_e2e_incl_470ms_ms = (
                    acoustic.end_silence_configured_ms + true_e2e_excl_silence_ms
                )
                true_e2e_incl_quantized_ms = (
                    acoustic.end_silence_committed_ms + true_e2e_excl_silence_ms
                )

                notify_excl_ms: float | None = None
                notify_incl_470ms_ms: float | None = None
                if notify_ts is not None:
                    notify_excl_ms = round(acoustic.commit_frame_ms + notify_ts * 1000.0, 2)
                    notify_incl_470ms_ms = round(
                        acoustic.end_silence_configured_ms + notify_excl_ms,
                        2,
                    )

                turn_records.append(
                    _build_turn_record(
                        rep_index=rep_index,
                        scenario_id=scenario.scenario_id,
                        step=step,
                        collector=collector,
                        res_transcript=res.visitor_transcript,
                        res_reply=res.assistant_reply,
                        res_stt_ms=res.stt_latency_seconds * 1000.0,
                        res_ttft_ms=res.llm_ttft_seconds * 1000.0,
                        res_kv_tokens=res.kv_attached_tokens,
                        end_session_requested=res.end_session_requested,
                        notification=dispatched_notif or res.notification,
                        notify_excl_ms=notify_excl_ms,
                        notify_incl_470ms_ms=notify_incl_470ms_ms,
                        pcm_out_bytes=pcm_out_bytes,
                        turn_wall_ms=turn_wall_ms,
                        pipeline_first_audio_ms=pipeline_first_audio_ms,
                        true_e2e_excl_silence_ms=true_e2e_excl_silence_ms,
                        true_e2e_incl_470ms_ms=true_e2e_incl_470ms_ms,
                        true_e2e_incl_quantized_ms=true_e2e_incl_quantized_ms,
                        wer=wer,
                        transcript_similarity=sim,
                        acoustic=acoustic,
                    )
                )
            elif step.kind == "standby_checkin":
                cue_t0 = time.perf_counter()
                res = await engine.run_standby_smalltalk_checkin(
                    ctx=ctx,
                    generation_id=step_num,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=_on_pcm,
                )
                cue_wall_ms = (time.perf_counter() - cue_t0) * 1000.0
                fa_ms = res.first_audio_seconds * 1000.0
                turn_records.append(
                    _build_turn_record(
                        rep_index=rep_index,
                        scenario_id=scenario.scenario_id,
                        step=step,
                        collector=collector,
                        res_transcript="",
                        res_reply=res.assistant_reply,
                        res_stt_ms=0.0,
                        res_ttft_ms=res.llm_ttft_seconds * 1000.0,
                        res_kv_tokens=res.kv_attached_tokens,
                        end_session_requested=False,
                        notification=None,
                        notify_excl_ms=None,
                        notify_incl_470ms_ms=None,
                        pcm_out_bytes=pcm_out_bytes,
                        turn_wall_ms=cue_wall_ms,
                        pipeline_first_audio_ms=fa_ms,
                        true_e2e_excl_silence_ms=fa_ms,
                        true_e2e_incl_470ms_ms=fa_ms,
                        true_e2e_incl_quantized_ms=fa_ms,
                        wer=None,
                        transcript_similarity=None,
                        acoustic=None,
                    )
                )
            elif step.kind == "timeout_goodbye":
                bye_t0 = time.perf_counter()
                res = await engine.run_closing_goodbye(
                    ctx=ctx,
                    reason=step.goodbye_reason,
                    generation_id=step_num,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=_on_pcm,
                )
                bye_wall_ms = (time.perf_counter() - bye_t0) * 1000.0
                fa_ms = res.first_audio_seconds * 1000.0
                turn_records.append(
                    _build_turn_record(
                        rep_index=rep_index,
                        scenario_id=scenario.scenario_id,
                        step=step,
                        collector=collector,
                        res_transcript="",
                        res_reply=res.assistant_reply,
                        res_stt_ms=0.0,
                        res_ttft_ms=res.llm_ttft_seconds * 1000.0,
                        res_kv_tokens=res.kv_attached_tokens,
                        end_session_requested=True,
                        notification=None,
                        notify_excl_ms=None,
                        notify_incl_470ms_ms=None,
                        pcm_out_bytes=pcm_out_bytes,
                        turn_wall_ms=bye_wall_ms,
                        pipeline_first_audio_ms=fa_ms,
                        true_e2e_excl_silence_ms=fa_ms,
                        true_e2e_incl_470ms_ms=fa_ms,
                        true_e2e_incl_quantized_ms=fa_ms,
                        wer=None,
                        transcript_similarity=None,
                        acoustic=None,
                    )
                )

    return session_records, turn_records


def _build_turn_record(
    *,
    rep_index: int,
    scenario_id: str,
    step: ScenarioStepSpec,
    collector: TurnTraceCollector,
    res_transcript: str,
    res_reply: str,
    res_stt_ms: float,
    res_ttft_ms: float,
    res_kv_tokens: int | None,
    end_session_requested: bool,
    notification: OccupantNotification | None,
    notify_excl_ms: float | None,
    notify_incl_470ms_ms: float | None,
    pcm_out_bytes: int,
    turn_wall_ms: float,
    pipeline_first_audio_ms: float,
    true_e2e_excl_silence_ms: float,
    true_e2e_incl_470ms_ms: float,
    true_e2e_incl_quantized_ms: float,
    wer: float | None,
    transcript_similarity: float | None,
    acoustic: AcousticTurnMetrics | None,
) -> dict[str, Any]:
    stream_llms = [c for c in collector.llm_calls if c.is_stream]
    step1_llm = stream_llms[0] if stream_llms else None
    step2_llm = stream_llms[1] if len(stream_llms) >= 2 else None
    spoken_llm = step2_llm or step1_llm
    first_tts = collector.tts_calls[0] if collector.tts_calls else None
    total_tts_wall_ms = sum(c.wall_ms for c in collector.tts_calls)
    total_tts_audio_ms = sum(c.audio_ms for c in collector.tts_calls)
    combined_tts_rtf = (total_tts_wall_ms / total_tts_audio_ms) if total_tts_audio_ms > 0.0 else 0.0

    decode_tps_vals = [c.decode_tps for c in stream_llms if c.decode_tps > 0.0]
    kv_vals = [c.kv_attached_tokens for c in stream_llms if c.kv_attached_tokens is not None]
    eff_kv = kv_vals[-1] if kv_vals else res_kv_tokens

    return {
        "rep": rep_index,
        "scenario_id": scenario_id,
        "step_id": step.step_id,
        "kind": step.kind,
        "expected_transcript": step.expected_transcript,
        "visitor_transcript": res_transcript,
        "wer": wer,
        "transcript_similarity": transcript_similarity,
        "assistant_reply": res_reply,
        "notified": notification is not None,
        "notification_purpose": notification.purpose if notification is not None else "",
        "notification_urgent": notification.urgent if notification is not None else False,
        "end_session_requested": end_session_requested,
        "llm_step_count": len(stream_llms),
        "stt_ms": round(res_stt_ms, 2),
        "llm_ttft_ms": round(
            step1_llm.ttft_ms if step1_llm is not None else res_ttft_ms,
            2,
        ),
        "llm_step2_ttft_ms": round(step2_llm.ttft_ms, 2) if step2_llm is not None else None,
        "llm_total_wall_ms": round(sum(c.wall_ms for c in stream_llms), 2),
        "llm_decode_tps": (
            round(spoken_llm.decode_tps, 2)
            if spoken_llm is not None and spoken_llm.decode_tps > 0.0
            else (round(statistics.fmean(decode_tps_vals), 2) if decode_tps_vals else 0.0)
        ),
        "llm_completion_tokens": sum(c.completion_tokens for c in stream_llms),
        "kv_attached_tokens": eff_kv,
        "time_to_notify_excl_silence_ms": notify_excl_ms,
        "time_to_notify_incl_470ms_silence_ms": notify_incl_470ms_ms,
        "tts_first_chunk_ms": round(first_tts.first_chunk_ms, 2) if first_tts is not None else 0.0,
        "tts_wall_ms": round(total_tts_wall_ms, 2),
        "tts_audio_ms": round(total_tts_audio_ms, 2),
        "tts_rtf": round(combined_tts_rtf, 4),
        "pcm_out_bytes": pcm_out_bytes,
        "pipeline_first_audio_ms": round(pipeline_first_audio_ms, 2),
        "true_e2e_excl_silence_ms": round(true_e2e_excl_silence_ms, 2),
        "true_e2e_incl_470ms_silence_ms": round(true_e2e_incl_470ms_ms, 2),
        "true_e2e_incl_quantized_silence_ms": round(true_e2e_incl_quantized_ms, 2),
        "turn_wall_ms": round(turn_wall_ms, 2),
        "acoustic": (
            {
                "input_speech_ms": acoustic.input_speech_ms,
                "committed_turn_ms": acoustic.committed_turn_ms,
                "end_silence_configured_ms": acoustic.end_silence_configured_ms,
                "end_silence_committed_ms": acoustic.end_silence_committed_ms,
                "utterance_cpu_ms": acoustic.utterance_cpu_ms,
                "frame_mean_ms": acoustic.frame_mean_ms,
                "commit_frame_ms": acoustic.commit_frame_ms,
                "barge_in_triggered": acoustic.barge_in_triggered,
                "peak_erle_db": acoustic.peak_erle_db,
                "frames_processed": acoustic.frames_processed,
            }
            if acoustic is not None
            else None
        ),
    }


def _aggregate_backend_results(
    *,
    profile: BackendProfileConfig,
    power_mode_label: str,
    nominal_tdp_watts: int | None,
    dry_run: bool,
    warmup_repetitions: int,
    repetitions: int,
    porch_jpeg_bytes: int,
    greeting_pcm_bytes: int,
    greeting_audio_ms: float,
    greeting_synth_wall_ms: float,
    greeting_first_chunk_ms: float,
    timed_wall_seconds: float,
    session_records: list[dict[str, Any]],
    turn_records: list[dict[str, Any]],
    apu_telemetry: dict[str, Any],
) -> dict[str, Any]:
    audio_turns = [t for t in turn_records if t["kind"] == "visitor_audio"]
    cue_turns = [t for t in turn_records if t["kind"] != "visitor_audio"]
    notify_turns = [t for t in audio_turns if t["time_to_notify_excl_silence_ms"] is not None]
    barge_turns = [
        t
        for t in audio_turns
        if isinstance(t.get("acoustic"), dict) and t["acoustic"].get("barge_in_triggered")
    ]
    kv_values = [
        float(t["kv_attached_tokens"])
        for t in turn_records
        if isinstance(t.get("kv_attached_tokens"), int)
    ]
    step2_ttfts = [
        float(t["llm_step2_ttft_ms"])
        for t in turn_records
        if isinstance(t.get("llm_step2_ttft_ms"), int | float)
    ]
    prefill_ms_list = [float(s["prefill_ms"]) for s in session_records]
    within_window_count = sum(1 for s in session_records if s["prefill_within_greeting_window"])

    return {
        "backend": profile.name,
        "power_mode": power_mode_label,
        "nominal_tdp_watts": nominal_tdp_watts,
        "dry_run": dry_run,
        "models": {
            "llm_vision": profile.llm_model_id,
            "stt": profile.stt_model_id,
            "tts": profile.tts_model_id,
            "tts_voice": profile.tts_voice,
        },
        "warmup_repetitions": warmup_repetitions,
        "repetitions": repetitions,
        "scenario_count": len(DOORBELL_SCENARIOS),
        "timed_sessions": len(session_records),
        "timed_turns_total": len(turn_records),
        "timed_visitor_audio_turns": len(audio_turns),
        "timed_agent_cue_turns": len(cue_turns),
        "timed_wall_seconds": round(timed_wall_seconds, 2),
        "porch_snapshot_jpeg_bytes": porch_jpeg_bytes,
        "greeting_cache": {
            "pcm24k_bytes": greeting_pcm_bytes,
            "audio_duration_ms": round(greeting_audio_ms, 2),
            "warm_first_chunk_ms": round(greeting_first_chunk_ms, 2),
            "warm_full_synth_ms": round(greeting_synth_wall_ms, 2),
        },
        "stage_metrics": {
            "multimodal_prefill_ms": compute_distribution_stats(prefill_ms_list),
            "prefill_within_greeting_window_rate": round(
                within_window_count / max(1, len(session_records)),
                4,
            ),
            "acoustic_utterance_cpu_ms": compute_distribution_stats(
                [float(t["acoustic"]["utterance_cpu_ms"]) for t in audio_turns if t["acoustic"]]
            ),
            "acoustic_frame_mean_ms": compute_distribution_stats(
                [float(t["acoustic"]["frame_mean_ms"]) for t in audio_turns if t["acoustic"]]
            ),
            "acoustic_commit_frame_ms": compute_distribution_stats(
                [float(t["acoustic"]["commit_frame_ms"]) for t in audio_turns if t["acoustic"]]
            ),
            "end_silence_configured_ms": float(
                audio_turns[0]["acoustic"]["end_silence_configured_ms"]
                if audio_turns and audio_turns[0]["acoustic"]
                else 470.0
            ),
            "end_silence_committed_ms": compute_distribution_stats(
                [
                    float(t["acoustic"]["end_silence_committed_ms"])
                    for t in audio_turns
                    if t["acoustic"]
                ]
            ),
            "barge_in_erle_db": compute_distribution_stats(
                [float(t["acoustic"]["peak_erle_db"]) for t in barge_turns if t["acoustic"]]
            ),
            "stt_latency_ms": compute_distribution_stats([float(t["stt_ms"]) for t in audio_turns]),
            "stt_wer": compute_distribution_stats(
                [float(t["wer"]) for t in audio_turns if t["wer"] is not None]
            ),
            "stt_transcript_similarity": compute_distribution_stats(
                [
                    float(t["transcript_similarity"])
                    for t in audio_turns
                    if t["transcript_similarity"] is not None
                ]
            ),
            "llm_ttft_ms": compute_distribution_stats(
                [float(t["llm_ttft_ms"]) for t in turn_records]
            ),
            "llm_step2_post_tool_ttft_ms": compute_distribution_stats(step2_ttfts),
            "llm_decode_tps": compute_distribution_stats(
                [float(t["llm_decode_tps"]) for t in turn_records if t["llm_decode_tps"] > 0.0]
            ),
            "kv_attached_tokens": compute_distribution_stats(kv_values),
            "time_to_notify_excl_silence_ms": compute_distribution_stats(
                [float(t["time_to_notify_excl_silence_ms"]) for t in notify_turns]
            ),
            "time_to_notify_incl_470ms_silence_ms": compute_distribution_stats(
                [float(t["time_to_notify_incl_470ms_silence_ms"]) for t in notify_turns]
            ),
            "tts_first_chunk_ms": compute_distribution_stats(
                [
                    float(t["tts_first_chunk_ms"])
                    for t in turn_records
                    if t["tts_first_chunk_ms"] > 0
                ]
            ),
            "tts_full_wall_ms": compute_distribution_stats(
                [float(t["tts_wall_ms"]) for t in turn_records if t["tts_wall_ms"] > 0]
            ),
            "tts_rtf": compute_distribution_stats(
                [float(t["tts_rtf"]) for t in turn_records if t["tts_rtf"] > 0]
            ),
            "true_e2e_turn_excl_silence_ms": compute_distribution_stats(
                [float(t["true_e2e_excl_silence_ms"]) for t in audio_turns]
            ),
            "true_e2e_turn_incl_470ms_silence_ms": compute_distribution_stats(
                [float(t["true_e2e_incl_470ms_silence_ms"]) for t in audio_turns]
            ),
            "true_e2e_turn_incl_quantized_silence_ms": compute_distribution_stats(
                [float(t["true_e2e_incl_quantized_silence_ms"]) for t in audio_turns]
            ),
            "proactive_cue_first_audio_ms": compute_distribution_stats(
                [float(t["true_e2e_excl_silence_ms"]) for t in cue_turns]
            ),
        },
        "functional_checks": {
            "notifications_dispatched": len(notify_turns),
            "barge_in_turns_triggered": len(barge_turns),
            "non_empty_replies": sum(1 for t in turn_records if bool(t["assistant_reply"])),
            "all_turns_produced_pcm24k": all(int(t["pcm_out_bytes"]) > 0 for t in turn_records),
        },
        "apu_telemetry": apu_telemetry,
        "sessions": session_records,
        "turns": turn_records,
    }


async def run_e2e_suite(
    *,
    backends: tuple[str, ...],
    dry_run: bool = False,
    warmup_repetitions: int = 1,
    repetitions: int = 2,
    power_mode_label: str = "unspecified",
    nominal_tdp_watts: int | None = None,
    clips_dir: Path | None = None,
    clip_synth_wyoming_uri: str | None = None,
    clip_synth_speech_url: str = "http://127.0.0.1:13320",
    clip_synth_model: str = "Qwen/Qwen3-TTS-12Hz-0.6B",
    clip_synth_voice: str = "aiden",
    loom_llm_url: str = "http://127.0.0.1:13321",
    loom_speech_url: str = "http://127.0.0.1:13320",
    rocm_llm_url: str = "http://127.0.0.1:13331",
    rocm_speech_url: str = "http://127.0.0.1:13330",
    legacy_llm_url: str = "http://127.0.0.1:18021",
    legacy_llm_model: str = "unsloth/gemma-4-E4B-it-GGUF:Q4_K_M",
    legacy_stt_mode: str = "whisper_cpp_http",
    legacy_stt_url: str = "http://127.0.0.1:18020/inference",
    legacy_stt_wyoming_uri: str = "tcp://127.0.0.1:10300",
    legacy_stt_model_label: str = "ggerganov/whisper.cpp:ggml-large-v3-turbo",
    legacy_tts_mode: str = "wyoming_tcp",
    legacy_tts_wyoming_uri: str = "tcp://127.0.0.1:18201",
    legacy_tts_http_url: str = "http://127.0.0.1:18022/v1/audio/speech",
    legacy_tts_model_label: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice:pytorch-rocm",
    tts_voice: str = "aiden",
    aec_worker_command: str | None = None,
    aec_stream_delay_ms: int = 120,
    extra_host_telemetry: dict[str, Any] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    # Isolate benchmark runs from host .env secrets or personal prompt fragments
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        passive_mode=True,
        prompts_dir=REPO_ROOT / "prompts",
        local_prompts_dir=REPO_ROOT / "prompts" / "_nonexistent_bench_local",
        loom_lock_path=REPO_ROOT / "locks" / "loom-models.json",
        rocm_lock_path=REPO_ROOT / "locks" / "rocm-models.json",
        aec_worker_command=aec_worker_command or resolve_default_aec_command(),
        aec_stream_delay_ms=aec_stream_delay_ms,
        end_silence_ms=470,
        silero_vad_enabled=True,
        silero_vad_threshold=0.45,
        loom_tts_voice=tts_voice,
    )
    lock = load_loom_lock(settings.loom_lock_path)
    rocm_lock = load_rocm_lock(settings.rocm_lock_path)
    porch_jpeg = build_synthetic_porch_jpeg(1024, 576)

    clip_bank = await ensure_visitor_clip_bank(
        dry_run=dry_run,
        clips_dir=clips_dir,
        synth_wyoming_uri=clip_synth_wyoming_uri,
        synth_speech_url=clip_synth_speech_url,
        synth_model=clip_synth_model,
        synth_voice=clip_synth_voice,
    )

    real_silero = try_create_silero_vad_gate(enabled=True)
    vad_gate: SpeechProbabilityGate | None = (
        _DeterministicDryRunVadGate(real_silero) if dry_run else real_silero
    )

    aec = WebRtcApmClient(
        command=settings.aec_worker_command,
        stream_delay_ms=settings.aec_stream_delay_ms,
        require_native_engine=True,
    )
    await aec.start()

    profiles: dict[str, BackendProfileConfig] = {
        "loom": BackendProfileConfig(
            name="loom",
            llm_url=loom_llm_url,
            speech_url=loom_speech_url,
            llm_model_id=lock.slots["llm_vision"].model_id,
            stt_model_id=lock.slots["stt"].model_id,
            tts_model_id=lock.slots["tts"].model_id,
            tts_voice=tts_voice,
        ),
        "rocm": BackendProfileConfig(
            name="rocm",
            llm_url=rocm_llm_url,
            speech_url=rocm_speech_url,
            llm_model_id=rocm_lock.slots["llm_vision"].model_id,
            stt_model_id=rocm_lock.slots["stt"].model_id,
            tts_model_id=rocm_lock.slots["tts"].model_id,
            tts_voice=tts_voice,
        ),
        "legacy": BackendProfileConfig(
            name="legacy",
            llm_url=legacy_llm_url,
            speech_url="http://127.0.0.1:18020",
            llm_model_id=legacy_llm_model,
            stt_model_id=legacy_stt_model_label,
            tts_model_id=legacy_tts_model_label,
            tts_voice=tts_voice,
            legacy_stt_mode=legacy_stt_mode,
            legacy_stt_url=legacy_stt_url,
            legacy_stt_wyoming_uri=legacy_stt_wyoming_uri,
            legacy_tts_mode=legacy_tts_mode,
            legacy_tts_wyoming_uri=legacy_tts_wyoming_uri,
            legacy_tts_http_url=legacy_tts_http_url,
        ),
    }

    results_by_backend: dict[str, Any] = {}
    try:
        for backend_key in backends:
            if backend_key not in profiles:
                raise ValueError(f"Unsupported backend profile: {backend_key!r}")
            results_by_backend[backend_key] = await run_backend_profile_benchmark(
                profile=profiles[backend_key],
                settings=settings,
                lock=lock,
                rocm_lock=rocm_lock,
                clip_bank=clip_bank,
                porch_jpeg=porch_jpeg,
                aec=aec,
                vad_gate=vad_gate,
                dry_run=dry_run,
                warmup_repetitions=warmup_repetitions,
                repetitions=repetitions,
                power_mode_label=power_mode_label,
                nominal_tdp_watts=nominal_tdp_watts,
                extra_host_telemetry=extra_host_telemetry,
            )
    finally:
        await aec.stop()

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(tz=UTC).isoformat(),
        "dry_run": dry_run,
        "power_mode": power_mode_label,
        "nominal_tdp_watts": nominal_tdp_watts,
        "aec_engine": aec.engine,
        "aec_internal_frame_ms": aec.internal_frame_ms,
        "aec_stream_delay_ms": settings.aec_stream_delay_ms,
        "silero_vad_loaded": real_silero is not None,
        "end_silence_ms": settings.end_silence_ms,
        "porch_snapshot_resolution": "1024x576",
        "scenarios": [asdict(s) for s in DOORBELL_SCENARIOS],
        "backends": results_by_backend,
    }
    if output_path is not None:
        await asyncio.to_thread(_write_report_json, output_path, report)
    return report


def _write_report_json(output_path: Path, report: dict[str, Any]) -> None:
    target = (
        output_path / "e2e_doorbell_bench.json"
        if output_path.suffix.lower() != ".json"
        else output_path
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _parse_host_telemetry(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    candidate = Path(raw)
    if candidate.is_file():
        return dict(json.loads(candidate.read_text(encoding="utf-8")))
    return dict(json.loads(raw))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Realistic E2E doorbell voice-concierge benchmark (HRX Loom vs Legacy Halo)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic offline multi-turn simulation with real AEC/VAD state machine.",
    )
    parser.add_argument(
        "--backend",
        choices=("loom", "rocm", "legacy", "loom-rocm", "both", "all"),
        default="loom",
        help="Inference backend profile(s) to benchmark.",
    )
    parser.add_argument("--power-mode-label", default="unspecified")
    parser.add_argument("--nominal-tdp-watts", type=int, default=None)
    parser.add_argument("--warmup-repetitions", type=int, default=None)
    parser.add_argument("--repetitions", type=int, default=None)
    parser.add_argument("--clips-dir", type=Path, default=None)
    parser.add_argument("--clip-synth-wyoming-uri", default=None)
    parser.add_argument("--clip-synth-speech-url", default="http://127.0.0.1:13320")
    parser.add_argument("--clip-synth-model", default="Qwen/Qwen3-TTS-12Hz-0.6B")
    parser.add_argument("--clip-synth-voice", default="aiden")
    parser.add_argument("--loom-llm-url", default="http://127.0.0.1:13321")
    parser.add_argument("--loom-speech-url", default="http://127.0.0.1:13320")
    parser.add_argument("--rocm-llm-url", default="http://127.0.0.1:13331")
    parser.add_argument("--rocm-speech-url", default="http://127.0.0.1:13330")
    parser.add_argument("--legacy-llm-url", default="http://127.0.0.1:18021")
    parser.add_argument("--legacy-llm-model", default="unsloth/gemma-4-E4B-it-GGUF:Q4_K_M")
    parser.add_argument(
        "--legacy-stt-mode",
        choices=("whisper_cpp_http", "wyoming_tcp"),
        default="whisper_cpp_http",
    )
    parser.add_argument("--legacy-stt-url", default="http://127.0.0.1:18020/inference")
    parser.add_argument("--legacy-stt-wyoming-uri", default="tcp://127.0.0.1:10300")
    parser.add_argument(
        "--legacy-stt-model-label",
        default="ggerganov/whisper.cpp:ggml-large-v3-turbo",
    )
    parser.add_argument(
        "--legacy-tts-mode",
        choices=("wyoming_tcp", "openai_http"),
        default="wyoming_tcp",
    )
    parser.add_argument("--legacy-tts-wyoming-uri", default="tcp://127.0.0.1:18201")
    parser.add_argument("--legacy-tts-http-url", default="http://127.0.0.1:18022/v1/audio/speech")
    parser.add_argument(
        "--legacy-tts-model-label",
        default="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice:pytorch-rocm",
    )
    parser.add_argument("--tts-voice", default="aiden")
    parser.add_argument("--aec-worker-command", default=None)
    parser.add_argument("--aec-stream-delay-ms", type=int, default=120)
    parser.add_argument("--host-telemetry-json", default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    backend_map: dict[str, tuple[str, ...]] = {
        "loom": ("loom",),
        "rocm": ("rocm",),
        "legacy": ("legacy",),
        "loom-rocm": ("loom", "rocm"),
        "both": ("loom", "legacy"),
        "all": ("loom", "rocm", "legacy"),
    }
    backends = backend_map[args.backend]
    warmups = (
        args.warmup_repetitions
        if args.warmup_repetitions is not None
        else (0 if args.dry_run else 1)
    )
    reps = args.repetitions if args.repetitions is not None else (1 if args.dry_run else 2)

    report = asyncio.run(
        run_e2e_suite(
            backends=backends,
            dry_run=args.dry_run,
            warmup_repetitions=max(0, warmups),
            repetitions=max(1, reps),
            power_mode_label=args.power_mode_label,
            nominal_tdp_watts=args.nominal_tdp_watts,
            clips_dir=args.clips_dir,
            clip_synth_wyoming_uri=args.clip_synth_wyoming_uri,
            clip_synth_speech_url=args.clip_synth_speech_url,
            clip_synth_model=args.clip_synth_model,
            clip_synth_voice=args.clip_synth_voice,
            loom_llm_url=args.loom_llm_url,
            loom_speech_url=args.loom_speech_url,
            rocm_llm_url=args.rocm_llm_url,
            rocm_speech_url=args.rocm_speech_url,
            legacy_llm_url=args.legacy_llm_url,
            legacy_llm_model=args.legacy_llm_model,
            legacy_stt_mode=args.legacy_stt_mode,
            legacy_stt_url=args.legacy_stt_url,
            legacy_stt_wyoming_uri=args.legacy_stt_wyoming_uri,
            legacy_stt_model_label=args.legacy_stt_model_label,
            legacy_tts_mode=args.legacy_tts_mode,
            legacy_tts_wyoming_uri=args.legacy_tts_wyoming_uri,
            legacy_tts_http_url=args.legacy_tts_http_url,
            legacy_tts_model_label=args.legacy_tts_model_label,
            tts_voice=args.tts_voice,
            aec_worker_command=args.aec_worker_command,
            aec_stream_delay_ms=args.aec_stream_delay_ms,
            extra_host_telemetry=_parse_host_telemetry(args.host_telemetry_json),
            output_path=args.output,
        )
    )

    for b_name, b_res in report["backends"].items():
        sm = b_res["stage_metrics"]
        print(
            f"[{b_name} | mode={b_res['power_mode']}] "
            f"prefill={sm['multimodal_prefill_ms']['median']}ms | "
            f"STT={sm['stt_latency_ms']['median']}ms (WER={sm['stt_wer']['mean']}) | "
            f"TTFT={sm['llm_ttft_ms']['median']}ms ({sm['llm_decode_tps']['median']} tok/s) | "
            f"notify={sm['time_to_notify_excl_silence_ms']['median']}ms | "
            f"TTS-1st={sm['tts_first_chunk_ms']['median']}ms (RTF={sm['tts_rtf']['median']}) | "
            f"E2E(excl/incl 470ms)={sm['true_e2e_turn_excl_silence_ms']['median']}/"
            f"{sm['true_e2e_turn_incl_470ms_silence_ms']['median']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
