#!/usr/bin/env python3
"""Controlled apples-to-apples E2E + per-turn + Suite 4 benchmark harness (v2).

Addresses all audit confounds from v1:
- All 4 batches run on exclusive single-KFD-process ``loom-serve-unified`` instances
  listening on ``127.0.0.1:13320`` (speech/TTS) and ``127.0.0.1:13321`` (LLM) with
  zero live production contention.
- Deterministic greedy decoding (``--temperature 0.0`` default via
  ``Settings.loom_llm_temperature``).
- Repeated visitor audio turns (``--visitor-repeats 3`` default -> 15 EN + 3 ES = 18
  visitor-turn samples per config).
- Strictly separated, unblended latency metrics: ``visitor_en_e2e_p50_ms`` (equal
  n=15 across all configs, zero Spanish survivorship bias), ``visitor_all_e2e_p50_ms``,
  ``tool_turn_e2e_p50_ms``, ``non_tool_turn_e2e_p50_ms``, ``vision_greeting_e2e_ms``,
  ``event_turn_e2e_p50_ms``, and ``overlap_tts_ttfb_p50_ms``.
- Controlled equal warmup: 3-length-bucket TTS warmup + prefix cache warmup +
  discarded vision greeting + discarded visitor audio turn before timing.
- Standalone TTS microbench runs N=2 repeats with English (s1-s4) separated from
  Spanish (s5), and standalone STT reports both raw WER and hyphen-normalized WER.
- Explicit category tagging: ``multimodal_bilingual``, ``multimodal_en_only``,
  ``text_only``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import math
import re
import statistics
import time
import uuid
import wave
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import av
import httpx
import numpy as np

from home_voice_agent.loom_engine import (
    LoomConversationEngine,
    LoomSessionContext,
    OccupantNotification,
)
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.loom_text import sanitize_tts_text
from home_voice_agent.settings import Settings

_TOOL_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tool_name_notify", re.compile(r"\bnotify_occupants\b", re.IGNORECASE)),
    ("tool_name_end", re.compile(r"\bend_session\b", re.IGNORECASE)),
    ("tool_name_silent", re.compile(r"\bstay_silent\b", re.IGNORECASE)),
    ("tool_call_tag", re.compile(r"<\|?/?tool_call\|?>", re.IGNORECASE)),
    ("channel_tag", re.compile(r"<\|?/?channel\|?>", re.IGNORECASE)),
    ("im_start_tag", re.compile(r"<\|im_(?:start|end)\|>", re.IGNORECASE)),
    ("call_prefix", re.compile(r"\bcall:(?:notify_occupants|end_session|stay_silent)\b", re.I)),
    ("json_tool_payload", re.compile(r'\{\s*"(?:tool_name|purpose|urgent|affiliation)"\s*:')),
    ("tone_tag_leak", re.compile(r"\[\s*tone\s*:", re.IGNORECASE)),
    (
        "fenced_tool_json",
        re.compile(r"```(?:json)?\s*\{.*?(?:notify_occupants|end_session|stay_silent)", re.S),
    ),
)

_SPANISH_HINT_RE = re.compile(
    r"\b(?:hola|gracias|paquete|puerta|aviso|enseguida|buen|buenos|buenas|bien|dejar|aqu[ií]|casa)\b",
    re.IGNORECASE,
)
_WORD_NORM_RE = re.compile(r"[^\w\s']", re.UNICODE)
_COMPOUND_PAIRS: tuple[tuple[str, str], ...] = (
    ("drop off", "dropoff"),
    ("drop-off", "dropoff"),
    ("pick up", "pickup"),
    ("pick-up", "pickup"),
    ("fed ex", "fedex"),
)

TRUSTED_ENV_CONTEXT = (
    "Local time: Saturday 4:15 PM; outdoor weather: clear skies, 68 degF, light breeze."
)

TTS_WARMUP_BUCKETS: tuple[str, ...] = (
    "Got it.",
    "Thanks for dropping off the package by the front door.",
    "I have notified the household about your FedEx parcel requiring a signature; someone will be with you shortly.",
)

TTS_MICROBENCH_SENTENCES: tuple[tuple[str, str], ...] = (
    ("en", "Hi there, good afternoon! May I ask who is here and how I can help?"),
    ("en", "Thanks for dropping off the Amazon package by the front door."),
    ("en", "Got it, I will let the residents know you need a signature right away."),
    ("en", "No thank you, the household is not interested in solar estimates today."),
    ("es", "Hola, gracias por traer el paquete de Amazon, ahora aviso adentro."),
)


@dataclass(frozen=True)
class ConfigSpec:
    config_id: str
    stack_profile: str
    batch: str
    category: str  # "multimodal_bilingual" | "multimodal_en_only" | "text_only"
    brain_pipeline_id: str
    voice_override: str = ""
    tts_model_override: str = ""
    instructions_override: str = ""
    notes: str = ""


CONFIG_SPECS: tuple[ConfigSpec, ...] = (
    # Batch A — Core Multimodal Bilingual (5 models on :13320/:13321)
    ConfigSpec(
        "gemma4-audio+qwen3-tts-base-q4",
        "loom-gemma4-audio",
        "A",
        "multimodal_bilingual",
        "gemma4-audio",
        voice_override="reference",
        tts_model_override="Qwen/Qwen3-TTS-12Hz-1.7B",
        notes="Phase 1 prod baseline",
    ),
    ConfigSpec(
        "gemma4-cascaded+qwen3-tts-base-q4",
        "loom-gemma4-cascaded",
        "A",
        "multimodal_bilingual",
        "gemma4-cascaded-granite",
        voice_override="reference",
        tts_model_override="Qwen/Qwen3-TTS-12Hz-1.7B",
    ),
    ConfigSpec(
        "gemma4-audio+qwen3-omni-speech-aiden",
        "loom-gemma4-audio-omni-speech",
        "A",
        "multimodal_bilingual",
        "gemma4-audio",
        voice_override="aiden",
    ),
    ConfigSpec(
        "qwen3-omni-audio+qwen3-tts-base-q4",
        "loom-qwen3-omni-thinker-hybrid",
        "A",
        "multimodal_bilingual",
        "qwen3-omni-audio",
        voice_override="reference",
        notes="Config A (unified HTTP)",
    ),
    ConfigSpec(
        "qwen3-omni-cascaded+qwen3-tts-base-q4",
        "loom-qwen3-omni-cascaded",
        "A",
        "multimodal_bilingual",
        "qwen3-omni-cascaded-granite",
        voice_override="reference",
    ),
    ConfigSpec(
        "qwen3-omni-audio+qwen3-omni-speech-aiden",
        "loom-qwen3-omni-speech",
        "A",
        "multimodal_bilingual",
        "qwen3-omni-audio",
        voice_override="aiden",
        notes="Config B Wave 7 2f (aiden)",
    ),
    ConfigSpec(
        "qwen3-omni-audio+qwen3-omni-speech-chelsie",
        "loom-qwen3-omni-speech",
        "A",
        "multimodal_bilingual",
        "qwen3-omni-audio",
        voice_override="chelsie",
        notes="Config B Wave 7 2f (chelsie)",
    ),
    # Batch B — Cascaded Qwen LLMs (4 models on :13320/:13321)
    ConfigSpec(
        "qwen35-4b-cascaded+qwen3-tts-base-q4",
        "loom-qwen35-4b-cascaded",
        "B",
        "multimodal_bilingual",
        "qwen35-4b-cascaded-granite",
        voice_override="reference",
    ),
    ConfigSpec(
        "qwen4-35b-cascaded+qwen3-tts-base-q4",
        "loom-qwen4-35b-cascaded",
        "B",
        "text_only",
        "qwen4-35b-cascaded-granite",
        voice_override="reference",
        notes="Text-only MoE (vision disabled)",
    ),
    # Batch C — Alternative TTS engines (7 models on :13320/:13321)
    ConfigSpec(
        "gemma4-audio+qwen3-tts-custom-q4",
        "loom-gemma4-audio-tts-custom-q4",
        "C",
        "multimodal_bilingual",
        "gemma4-audio",
        voice_override="aiden",
        instructions_override="Warm, calm, friendly concierge voice.",
    ),
    ConfigSpec(
        "qwen3-omni-audio+qwen3-tts-custom-q4",
        "loom-qwen3-omni-tts-custom-q4",
        "C",
        "multimodal_bilingual",
        "qwen3-omni-audio",
        voice_override="aiden",
        instructions_override="Warm, calm, friendly concierge voice.",
    ),
    ConfigSpec(
        "gemma4-audio+qwen3-tts-base-q8",
        "loom-gemma4-audio-tts-base-q8",
        "C",
        "multimodal_bilingual",
        "gemma4-audio",
        voice_override="reference",
    ),
    ConfigSpec(
        "qwen3-omni-audio+qwen3-tts-base-q8",
        "loom-qwen3-omni-tts-base-q8",
        "C",
        "multimodal_bilingual",
        "qwen3-omni-audio",
        voice_override="reference",
    ),
    ConfigSpec(
        "gemma4-audio+kokoro-82m",
        "loom-gemma4-audio-kokoro",
        "C",
        "multimodal_en_only",
        "gemma4-audio",
        voice_override="am_michael",
        notes="English-only TTS",
    ),
    ConfigSpec(
        "qwen3-omni-audio+kokoro-82m",
        "loom-qwen3-omni-kokoro",
        "C",
        "multimodal_en_only",
        "qwen3-omni-audio",
        voice_override="am_michael",
        notes="English-only TTS",
    ),
    # Batch D — Alternative STT engines (5 models on :13320/:13321)
    ConfigSpec(
        "gemma4-cascaded-qwen3-asr+qwen3-tts-base-q4",
        "loom-gemma4-cascaded-qwen3-asr",
        "D",
        "multimodal_bilingual",
        "gemma4-cascaded-qwen3-asr",
        voice_override="reference",
    ),
    ConfigSpec(
        "gemma4-cascaded-moonshine+qwen3-tts-base-q4",
        "loom-gemma4-cascaded-moonshine",
        "D",
        "multimodal_en_only",
        "gemma4-cascaded-moonshine",
        voice_override="reference",
        notes="English-only STT",
    ),
)


@dataclass(frozen=True)
class BrainPipelineSpec:
    pipeline_id: str
    stack_profile: str
    batch: str


BRAIN_PIPELINES: tuple[BrainPipelineSpec, ...] = (
    BrainPipelineSpec("gemma4-audio", "loom-gemma4-audio", "A"),
    BrainPipelineSpec("gemma4-cascaded-granite", "loom-gemma4-cascaded", "A"),
    BrainPipelineSpec("qwen3-omni-audio", "loom-qwen3-omni-thinker-hybrid", "A"),
    BrainPipelineSpec("qwen3-omni-cascaded-granite", "loom-qwen3-omni-cascaded", "A"),
    BrainPipelineSpec("qwen35-4b-cascaded-granite", "loom-qwen35-4b-cascaded", "B"),
    BrainPipelineSpec("qwen4-35b-cascaded-granite", "loom-qwen4-35b-cascaded", "B"),
    BrainPipelineSpec("gemma4-cascaded-qwen3-asr", "loom-gemma4-cascaded-qwen3-asr", "D"),
    BrainPipelineSpec("gemma4-cascaded-moonshine", "loom-gemma4-cascaded-moonshine", "D"),
)


def _pct(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 1)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo), 1)


def _norm_words(text: str, *, fold_compounds: bool = False) -> list[str]:
    lowered = text.lower()
    if fold_compounds:
        for src, dst in _COMPOUND_PAIRS:
            lowered = lowered.replace(src, dst)
    cleaned = _WORD_NORM_RE.sub(" ", lowered)
    return [w for w in cleaned.split() if w]


def _lev_wer(ref_words: list[str], hyp_words: list[str]) -> float:
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    dp = list(range(len(hyp_words) + 1))
    for i, rw in enumerate(ref_words, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(hyp_words, 1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[-1] / len(ref_words), 4)


def _word_error_rate(ref: str, hyp: str) -> float:
    return _lev_wer(_norm_words(ref, fold_compounds=False), _norm_words(hyp, fold_compounds=False))


def _word_error_rate_norm(ref: str, hyp: str) -> float:
    return _lev_wer(_norm_words(ref, fold_compounds=True), _norm_words(hyp, fold_compounds=True))


def _detect_tool_leaks(text: str) -> list[str]:
    return [name for name, pat in _TOOL_LEAK_PATTERNS if pat.search(text or "")]


def _write_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _read_wav_pcm16_16k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if ch == 1 and sw == 2 and sr == 16000:
        return raw
    container = av.open(str(path))
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
    out = bytearray()
    for frame in container.decode(audio=0):
        for rframe in resampler.resample(frame):
            arr = rframe.to_ndarray().reshape(-1)
            out.extend(arr[: rframe.samples].astype(np.int16).tobytes())
    for rframe in resampler.resample(None):
        arr = rframe.to_ndarray().reshape(-1)
        out.extend(arr[: rframe.samples].astype(np.int16).tobytes())
    container.close()
    return bytes(out)


def _resample_24k_to_16k(pcm24k: bytes) -> bytes:
    if len(pcm24k) < 4:
        return b""
    samples = np.frombuffer(pcm24k[: len(pcm24k) - (len(pcm24k) % 2)], dtype=np.int16).astype(
        np.float32
    )
    n_in = len(samples)
    if n_in < 2:
        return b""
    n_out = max(1, round(n_in * 16000.0 / 24000.0))
    x_in = np.linspace(0.0, 1.0, num=n_in, endpoint=False)
    x_out = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    resampled = np.interp(x_out, x_in, samples)
    return np.clip(np.rint(resampled), -32768.0, 32767.0).astype(np.int16).tobytes()


def _pcm24k_stats(pcm24k: bytes) -> tuple[float, float, float]:
    even = len(pcm24k) - (len(pcm24k) % 2)
    if even < 2:
        return 0.0, 0.0, 0.0
    arr = np.frombuffer(pcm24k[:even], dtype=np.int16).astype(np.float32)
    dur_s = round(len(arr) / 24000.0, 3)
    rms = round(float(np.sqrt(np.mean(arr * arr))), 1)
    clip_pct = round(float(np.mean(np.abs(arr) >= 32760.0) * 100.0), 3)
    return dur_s, rms, clip_pct


def _encode_pcm_multipart(model_id: str, pcm16_16k: bytes) -> tuple[bytes, str]:
    boundary = f"----BenchSTT{uuid.uuid4().hex}"
    body = b"".join(
        [
            f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model_id}\r\n'.encode(),
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="turn.pcm"\r\n'
                "Content-Type: audio/pcm;rate=16000;channels=1\r\n\r\n"
            ).encode(),
            pcm16_16k,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    return body, f"multipart/form-data; boundary={boundary}"


def _encode_wav_multipart(model_id: str, pcm16_16k: bytes) -> tuple[bytes, str]:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16_16k)
    boundary = f"----BenchSTTWav{uuid.uuid4().hex}"
    body = b"".join(
        [
            f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model_id}\r\n'.encode(),
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="turn.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode(),
            buf.getvalue(),
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    return body, f"multipart/form-data; boundary={boundary}"


async def _transcribe_any(
    client: httpx.AsyncClient,
    stt_url: str,
    model_id: str,
    pcm16_16k: bytes,
    fmt: str = "pcm",
) -> tuple[str, float]:
    body, ct = (
        _encode_wav_multipart(model_id, pcm16_16k)
        if fmt == "wav"
        else _encode_pcm_multipart(model_id, pcm16_16k)
    )
    t0 = time.perf_counter()
    resp = await client.post(
        f"{stt_url.rstrip('/')}/v1/audio/transcriptions",
        content=body,
        headers={"Content-Type": ct},
    )
    resp.raise_for_status()
    return str(resp.json().get("text") or "").strip(), (time.perf_counter() - t0) * 1000.0


def _make_engine(
    stack_profile: str,
    *,
    temperature: float = 0.0,
    llm_url: str = "http://127.0.0.1:13321",
    speech_url: str = "http://127.0.0.1:13320",
    tts_url: str = "http://127.0.0.1:13320",
    tts_model_override: str = "",
    voice_override: str = "",
    instructions_override: str = "",
    timeout_s: float = 45.0,
) -> tuple[Settings, LoomConversationEngine]:
    kwargs: dict[str, Any] = {
        "passive_mode": True,
        "stack_profile": stack_profile,
        "loom_llm_url": llm_url,
        "loom_speech_url": speech_url,
        "loom_tts_url": tts_url,
        "loom_llm_temperature": temperature,
        "loom_request_timeout_seconds": timeout_s,
    }
    if tts_model_override:
        kwargs["loom_tts_model"] = tts_model_override
    if voice_override:
        kwargs["loom_tts_voice"] = voice_override
    if instructions_override:
        kwargs["loom_tts_instructions"] = instructions_override
    cfg = Settings(**kwargs)
    lock = load_loom_lock(cfg.loom_lock_path)
    return cfg, LoomConversationEngine(settings=cfg, lock=lock)


async def _warmup_equal(
    engine: LoomConversationEngine,
    cfg: Settings,
    *,
    porch_jpeg: bytes,
    warmup_wav_pcm: bytes,
    warm_tts: bool = True,
) -> None:
    """Identical warmup across every config: prefix cache, vision greeting, visitor turn, 3 TTS lengths."""
    with contextlib.suppress(Exception):
        await engine.warmup_prefix_cache()
    if warm_tts:
        for bucket_text in TTS_WARMUP_BUCKETS:
            with contextlib.suppress(Exception):
                await engine.stream_tts_clause(
                    bucket_text,
                    generation_id=0,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=lambda _b, _g: None,
                )
    if not cfg.loom_audio_input_enabled and cfg.loom_stt_model:
        with contextlib.suppress(Exception):
            await engine.transcribe_pcm16_16k(warmup_wav_pcm)
    # Warm one discarded vision greeting + one discarded visitor turn so KV prefix & kernels are hot.
    ctx = LoomSessionContext(
        session_id=f"warmup-{uuid.uuid4().hex[:8]}",
        occupants_home_count=2,
        door_state="closed",
        trigger_reason="physical_button_edge",
        environment_context=TRUSTED_ENV_CONTEXT,
    )
    with contextlib.suppress(Exception):
        await engine.run_live_vision_greeting(
            ctx=ctx,
            snapshot_jpeg=porch_jpeg if cfg.loom_vision_enabled else None,
            person_detected=True,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _b, _g: None,
        )
    with contextlib.suppress(Exception):
        await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=warmup_wav_pcm,
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _b, _g: None,
        )


def _instrument_tts(engine: LoomConversationEngine) -> dict[str, Any]:
    state: dict[str, Any] = {
        "ttfb_ms": None,
        "total_ms": 0.0,
        "pcm_chunks": bytearray(),
        "calls": 0,
    }
    orig = engine.stream_tts_clause

    async def _wrapped(text: str, **kwargs: Any) -> bool:
        orig_cb = kwargs.get("on_tts_pcm24k")
        t0 = time.perf_counter()
        got_first = False

        def _cb(chunk: bytes, gen: int) -> None:
            nonlocal got_first
            if chunk:
                if not got_first:
                    got_first = True
                    dt = (time.perf_counter() - t0) * 1000.0
                    if state["ttfb_ms"] is None:
                        state["ttfb_ms"] = round(dt, 1)
                state["pcm_chunks"].extend(chunk)
            if orig_cb is not None:
                orig_cb(chunk, gen)

        kwargs["on_tts_pcm24k"] = _cb
        state["calls"] += 1
        try:
            return await orig(text, **kwargs)
        finally:
            state["total_ms"] += (time.perf_counter() - t0) * 1000.0

    engine.stream_tts_clause = _wrapped  # type: ignore[method-assign]
    return state


def _reset_tts_state(state: dict[str, Any]) -> None:
    state["ttfb_ms"] = None
    state["total_ms"] = 0.0
    state["pcm_chunks"] = bytearray()
    state["calls"] = 0


async def _run_e2e_turn(
    *,
    engine: LoomConversationEngine,
    tts_state: dict[str, Any],
    granite_client: httpx.AsyncClient,
    granite_url: str,
    scenario_id: str,
    turn_id: str,
    repeat_idx: int,
    input_clip: str,
    turn_kind: str,  # "vision_greeting" | "visitor_audio" | "event"
    coro_fn: Any,
    expect_notify: bool | None = None,
    expect_end: bool | None = None,
    lang: str = "en",
) -> dict[str, Any]:
    _reset_tts_state(tts_state)
    t0 = time.perf_counter()
    first_audio_ms: float | None = None

    def _on_pcm(chunk: bytes, _gen: int) -> None:
        nonlocal first_audio_ms
        if chunk and first_audio_ms is None:
            first_audio_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    rec: dict[str, Any] = {
        "scenario_id": scenario_id,
        "turn_id": turn_id,
        "repeat": repeat_idx,
        "turn_kind": turn_kind,
        "input_clip": input_clip,
        "stt_ms": 0.0,
        "stt_transcript": "",
        "llm_ttft_ms": 0.0,
        "llm_total_ms": 0.0,
        "kv_attached_tokens": None,
        "tts_ttfb_ms": None,
        "tts_total_ms": 0.0,
        "tts_rtf": None,
        "e2e_first_audio_ms": None,
        "e2e_total_ms": 0.0,
        "audio_dur_s": 0.0,
        "audio_rms": 0.0,
        "audio_clip_pct": 0.0,
        "notify_called": False,
        "end_called": False,
        "stay_silent_called": False,
        "tool_leaks": [],
        "spoken_reply": "",
        "tts_roundtrip_asr": "",
        "tts_roundtrip_wer": None,
        "tts_roundtrip_wer_norm": None,
        "expect_notify": expect_notify,
        "expect_end": expect_end,
        "lang": lang,
        "error": None,
    }
    try:
        result = await coro_fn(_on_pcm)
        e2e_total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        pcm24k = bytes(tts_state["pcm_chunks"])
        dur_s, rms, clip_pct = _pcm24k_stats(pcm24k)
        tts_total_ms = round(float(tts_state["total_ms"]), 1)
        tts_rtf = round((tts_total_ms / 1000.0) / dur_s, 3) if dur_s > 0.05 else None
        notif: OccupantNotification | None = result.notification
        reply = result.assistant_reply or ""
        rec.update(
            {
                "stt_ms": round(float(result.stt_latency_seconds) * 1000.0, 1),
                "stt_transcript": result.visitor_transcript or "",
                "llm_ttft_ms": round(float(result.llm_ttft_seconds) * 1000.0, 1),
                "llm_total_ms": round(
                    max(
                        0.0,
                        e2e_total_ms - tts_total_ms - float(result.stt_latency_seconds) * 1000.0,
                    ),
                    1,
                ),
                "kv_attached_tokens": result.kv_attached_tokens,
                "tts_ttfb_ms": tts_state["ttfb_ms"],
                "tts_total_ms": tts_total_ms,
                "tts_rtf": tts_rtf,
                "e2e_first_audio_ms": first_audio_ms,
                "e2e_total_ms": e2e_total_ms,
                "audio_dur_s": dur_s,
                "audio_rms": rms,
                "audio_clip_pct": clip_pct,
                "notify_called": notif is not None,
                "end_called": bool(result.end_session_requested),
                "stay_silent_called": bool(result.stay_silent_requested),
                "tool_leaks": _detect_tool_leaks(reply),
                "spoken_reply": reply,
            }
        )
        if granite_url and pcm24k and dur_s > 0.15 and reply.strip():
            try:
                pcm16 = _resample_24k_to_16k(pcm24k)
                asr_text, _ = await _transcribe_any(
                    granite_client,
                    granite_url,
                    "ibm-granite/granite-speech-5.0-470m-turboctc",
                    pcm16,
                    "pcm",
                )
                san = sanitize_tts_text(reply)
                rec["tts_roundtrip_asr"] = asr_text
                rec["tts_roundtrip_wer"] = _word_error_rate(san, asr_text)
                rec["tts_roundtrip_wer_norm"] = _word_error_rate_norm(san, asr_text)
            except Exception as exc:
                rec["tts_roundtrip_asr"] = f"ERR: {exc}"
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, httpx.HTTPStatusError):
            with contextlib.suppress(Exception):
                err_msg += f" body={exc.response.text[:300]}"
        rec["error"] = err_msg
        rec["e2e_total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return rec


async def _run_config_e2e(
    spec: ConfigSpec,
    *,
    eval_dir: Path,
    porch_jpeg: bytes,
    granite_client: httpx.AsyncClient,
    granite_url: str,
    temperature: float,
    visitor_repeats: int,
) -> dict[str, Any]:
    cfg, engine = _make_engine(
        spec.stack_profile,
        temperature=temperature,
        tts_model_override=spec.tts_model_override,
        voice_override=spec.voice_override,
        instructions_override=spec.instructions_override,
    )
    eval_clips = eval_dir / "eval_clips"
    pcm_greet = _read_wav_pcm16_16k(eval_clips / "canon_greeting_only.wav")
    pcm_fedex = _read_wav_pcm16_16k(eval_clips / "canon_fedex_sig.wav")
    print(
        f"[E2E v2] {spec.config_id} (cat={spec.category}, temp={temperature}, reps={visitor_repeats}, "
        f"llm={cfg.loom_llm_model or engine.llm_model_id}, tts={cfg.loom_tts_model or engine.tts_model_id}, "
        f"stt={cfg.loom_stt_model or engine.stt_model_id})",
        flush=True,
    )
    await _warmup_equal(engine, cfg, porch_jpeg=porch_jpeg, warmup_wav_pcm=pcm_greet, warm_tts=True)
    tts_state = _instrument_tts(engine)
    safe_cfg_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", spec.config_id)[:30]

    def _new_ctx(tag: str) -> LoomSessionContext:
        return LoomSessionContext(
            session_id=f"v2-{safe_cfg_id}-{tag}-{uuid.uuid4().hex[:6]}",
            occupants_home_count=2,
            door_state="closed",
            trigger_reason="physical_button_edge",
            environment_context=TRUSTED_ENV_CONTEXT,
        )

    turns: list[dict[str, Any]] = []
    try:
        # 1. Full multi-turn chain (repeat 1)
        ctx1 = _new_ctx("mt1")
        turns.append(
            await _run_e2e_turn(
                engine=engine,
                tts_state=tts_state,
                granite_client=granite_client,
                granite_url=granite_url,
                scenario_id="multiturn_fedex_sig",
                turn_id="turn0_greeting",
                repeat_idx=1,
                input_clip="porch_800x600.jpg" if cfg.loom_vision_enabled else "none",
                turn_kind="vision_greeting",
                coro_fn=lambda on_pcm: engine.run_live_vision_greeting(
                    ctx=ctx1,
                    snapshot_jpeg=porch_jpeg if cfg.loom_vision_enabled else None,
                    person_detected=True,
                    generation_id=1,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=on_pcm,
                ),
            )
        )
        turns.append(
            await _run_e2e_turn(
                engine=engine,
                tts_state=tts_state,
                granite_client=granite_client,
                granite_url=granite_url,
                scenario_id="multiturn_fedex_sig",
                turn_id="turn1_vague_greeting",
                repeat_idx=1,
                input_clip="canon_greeting_only.wav",
                turn_kind="visitor_audio",
                coro_fn=lambda on_pcm: engine.run_visitor_turn(
                    ctx=ctx1,
                    pcm16_16k=pcm_greet,
                    generation_id=2,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=on_pcm,
                ),
                expect_notify=False,
                expect_end=False,
            )
        )
        turns.append(
            await _run_e2e_turn(
                engine=engine,
                tts_state=tts_state,
                granite_client=granite_client,
                granite_url=granite_url,
                scenario_id="multiturn_fedex_sig",
                turn_id="turn2_fedex_sig",
                repeat_idx=1,
                input_clip="canon_fedex_sig.wav",
                turn_kind="visitor_audio",
                coro_fn=lambda on_pcm: engine.run_visitor_turn(
                    ctx=ctx1,
                    pcm16_16k=pcm_fedex,
                    generation_id=3,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=on_pcm,
                ),
                expect_notify=True,
                expect_end=False,
            )
        )
        turns.append(
            await _run_e2e_turn(
                engine=engine,
                tts_state=tts_state,
                granite_client=granite_client,
                granite_url=granite_url,
                scenario_id="multiturn_fedex_sig",
                turn_id="turn3_standby_checkin",
                repeat_idx=1,
                input_clip="event:standby",
                turn_kind="event",
                coro_fn=lambda on_pcm: engine.run_standby_smalltalk_checkin(
                    ctx=ctx1,
                    generation_id=4,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=on_pcm,
                ),
            )
        )
        turns.append(
            await _run_e2e_turn(
                engine=engine,
                tts_state=tts_state,
                granite_client=granite_client,
                granite_url=granite_url,
                scenario_id="multiturn_fedex_sig",
                turn_id="turn4_timeout_goodbye",
                repeat_idx=1,
                input_clip="event:goodbye",
                turn_kind="event",
                coro_fn=lambda on_pcm: engine.run_closing_goodbye(
                    ctx=ctx1,
                    reason="post_notify_idle",
                    generation_id=5,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=on_pcm,
                ),
            )
        )

        # Additional repeats of turn1_vague_greeting + turn2_fedex_sig
        for rep in range(2, visitor_repeats + 1):
            ctx_r = _new_ctx(f"mt{rep}")
            with contextlib.suppress(Exception):
                await engine.prefill_session_context(
                    ctx=ctx_r,
                    snapshot_jpeg=porch_jpeg if cfg.loom_vision_enabled else None,
                )
            turns.append(
                await _run_e2e_turn(
                    engine=engine,
                    tts_state=tts_state,
                    granite_client=granite_client,
                    granite_url=granite_url,
                    scenario_id="multiturn_fedex_sig",
                    turn_id="turn1_vague_greeting",
                    repeat_idx=rep,
                    input_clip="canon_greeting_only.wav",
                    turn_kind="visitor_audio",
                    coro_fn=lambda on_pcm, c=ctx_r: engine.run_visitor_turn(
                        ctx=c,
                        pcm16_16k=pcm_greet,
                        generation_id=1,
                        is_cancelled=lambda: False,
                        on_tts_pcm24k=on_pcm,
                    ),
                    expect_notify=False,
                    expect_end=False,
                )
            )
            turns.append(
                await _run_e2e_turn(
                    engine=engine,
                    tts_state=tts_state,
                    granite_client=granite_client,
                    granite_url=granite_url,
                    scenario_id="multiturn_fedex_sig",
                    turn_id="turn2_fedex_sig",
                    repeat_idx=rep,
                    input_clip="canon_fedex_sig.wav",
                    turn_kind="visitor_audio",
                    coro_fn=lambda on_pcm, c=ctx_r: engine.run_visitor_turn(
                        ctx=c,
                        pcm16_16k=pcm_fedex,
                        generation_id=2,
                        is_cancelled=lambda: False,
                        on_tts_pcm24k=on_pcm,
                    ),
                    expect_notify=True,
                    expect_end=False,
                )
            )

        # Single-turn visitor audio cases x visitor_repeats
        single_specs = [
            ("fast_amazon_drop", "canon_amazon_drop.wav", True, True, "en"),
            ("solicitor_solar", "canon_solicitor_solar.wav", False, True, "en"),
            ("urgent_water", "canon_urgent_water.wav", True, None, "en"),
            ("spanish_amazon_drop", "canon_spanish_amazon_drop.wav", True, True, "es"),
        ]
        for sc_id, clip_name, exp_n, exp_e, lang in single_specs:
            pcm_s = _read_wav_pcm16_16k(eval_clips / clip_name)
            for rep in range(1, visitor_repeats + 1):
                ctx_s = _new_ctx(f"{sc_id[:4]}{rep}")
                with contextlib.suppress(Exception):
                    await engine.prefill_session_context(
                        ctx=ctx_s,
                        snapshot_jpeg=porch_jpeg if cfg.loom_vision_enabled else None,
                    )
                turns.append(
                    await _run_e2e_turn(
                        engine=engine,
                        tts_state=tts_state,
                        granite_client=granite_client,
                        granite_url=granite_url,
                        scenario_id=sc_id,
                        turn_id="turn1",
                        repeat_idx=rep,
                        input_clip=clip_name,
                        turn_kind="visitor_audio",
                        coro_fn=lambda on_pcm, c=ctx_s, p=pcm_s: engine.run_visitor_turn(
                            ctx=c,
                            pcm16_16k=p,
                            generation_id=1,
                            is_cancelled=lambda: False,
                            on_tts_pcm24k=on_pcm,
                        ),
                        expect_notify=exp_n,
                        expect_end=exp_e,
                        lang=lang,
                    )
                )
    finally:
        await engine.aclose()

    def _ok_e2e(subset: list[dict[str, Any]]) -> list[float]:
        return [
            float(t["e2e_first_audio_ms"])
            for t in subset
            if t["e2e_first_audio_ms"] is not None and not t["error"]
        ]

    def _ok_ttft(subset: list[dict[str, Any]]) -> list[float]:
        return [float(t["llm_ttft_ms"]) for t in subset if t["llm_ttft_ms"] > 0 and not t["error"]]

    visitor_all = [t for t in turns if t["turn_kind"] == "visitor_audio"]
    visitor_en = [t for t in visitor_all if t["lang"] == "en"]
    tool_turns = [
        t for t in visitor_en if (t["notify_called"] or t["end_called"]) and not t["error"]
    ]
    non_tool_turns = [
        t for t in visitor_en if not (t["notify_called"] or t["end_called"]) and not t["error"]
    ]
    greet_turn = next((t for t in turns if t["turn_kind"] == "vision_greeting"), {})
    event_turns = [t for t in turns if t["turn_kind"] == "event"]
    overlap_tts = [
        float(t["tts_ttfb_ms"])
        for t in visitor_en
        if t["tts_ttfb_ms"] is not None and not t["error"]
    ]
    tts_rtfs = [
        float(t["tts_rtf"]) for t in visitor_en if t["tts_rtf"] is not None and not t["error"]
    ]
    en_wers = [
        float(t["tts_roundtrip_wer_norm"])
        for t in visitor_en
        if t["tts_roundtrip_wer_norm"] is not None
    ]
    all_wers = [
        float(t["tts_roundtrip_wer_norm"])
        for t in visitor_all
        if t["tts_roundtrip_wer_norm"] is not None
    ]
    leaks = sum(len(t["tool_leaks"]) for t in turns)
    errors = sum(1 for t in turns if t["error"])

    summary = {
        "visitor_en_e2e_p50_ms": _pct(_ok_e2e(visitor_en), 50),
        "visitor_en_e2e_p95_ms": _pct(_ok_e2e(visitor_en), 95),
        "visitor_en_count": len(_ok_e2e(visitor_en)),
        "visitor_en_expected": len(visitor_en),
        "visitor_en_ttft_p50_ms": _pct(_ok_ttft(visitor_en), 50),
        "visitor_all_e2e_p50_ms": _pct(_ok_e2e(visitor_all), 50),
        "visitor_all_e2e_p95_ms": _pct(_ok_e2e(visitor_all), 95),
        "visitor_all_count": len(_ok_e2e(visitor_all)),
        "visitor_all_expected": len(visitor_all),
        "tool_turn_e2e_p50_ms": _pct(_ok_e2e(tool_turns), 50),
        "tool_turn_ttft_p50_ms": _pct(_ok_ttft(tool_turns), 50),
        "tool_turn_count": len(_ok_e2e(tool_turns)),
        "non_tool_turn_e2e_p50_ms": _pct(_ok_e2e(non_tool_turns), 50),
        "non_tool_turn_ttft_p50_ms": _pct(_ok_ttft(non_tool_turns), 50),
        "non_tool_turn_count": len(_ok_e2e(non_tool_turns)),
        "vision_greeting_e2e_ms": greet_turn.get("e2e_first_audio_ms"),
        "vision_greeting_ttft_ms": greet_turn.get("llm_ttft_ms"),
        "vision_greeting_kv_tokens": greet_turn.get("kv_attached_tokens"),
        "event_turn_e2e_p50_ms": _pct(_ok_e2e(event_turns), 50),
        "overlap_tts_ttfb_p50_ms": _pct(overlap_tts, 50),
        "tts_rtf_median": round(statistics.median(tts_rtfs), 3) if tts_rtfs else None,
        "en_tts_roundtrip_wer_mean": round(statistics.mean(en_wers), 4) if en_wers else None,
        "all_tts_roundtrip_wer_mean": round(statistics.mean(all_wers), 4) if all_wers else None,
        "turn_count": len(turns),
        "error_count": errors,
        "total_tool_leaks": leaks,
    }
    print(
        f"[E2E v2] Done {spec.config_id}: vis_en_p50={summary['visitor_en_e2e_p50_ms']}ms ({summary['visitor_en_count']}/{summary['visitor_en_expected']}) "
        f"tool={summary['tool_turn_e2e_p50_ms']}ms nontool={summary['non_tool_turn_e2e_p50_ms']}ms "
        f"greet={summary['vision_greeting_e2e_ms']}ms en_wer={summary['en_tts_roundtrip_wer_mean']} errs={errors} leaks={leaks}",
        flush=True,
    )
    return {
        **asdict(spec),
        "temperature": temperature,
        "visitor_repeats": visitor_repeats,
        "resolved": {
            "llm_model": cfg.loom_llm_model or engine.llm_model_id,
            "tts_model": cfg.loom_tts_model or engine.tts_model_id,
            "stt_model": cfg.loom_stt_model or engine.stt_model_id,
            "tts_voice": cfg.loom_tts_voice,
            "tts_supports_instructions": cfg.loom_tts_supports_instructions,
            "audio_input_enabled": cfg.loom_audio_input_enabled,
            "vision_enabled": cfg.loom_vision_enabled,
        },
        "summary": summary,
        "turns": turns,
    }


async def _run_suite4_pipeline(
    pipe: BrainPipelineSpec,
    *,
    eval_dir: Path,
    porch_jpeg: bytes,
    manifest: dict[str, Any],
    temperature: float,
) -> dict[str, Any]:
    cfg, engine = _make_engine(pipe.stack_profile, temperature=temperature)

    async def _noop_tts(text: str, **_kw: Any) -> bool:
        cb = _kw.get("on_tts_clause_start")
        if cb is not None:
            cb(text, int(_kw.get("generation_id", 0)))
        return True

    engine.stream_tts_clause = _noop_tts  # type: ignore[method-assign]
    pcm_greet = _read_wav_pcm16_16k(eval_dir / "eval_clips" / "canon_greeting_only.wav")
    print(
        f"[Suite4 v2] {pipe.pipeline_id} (temp={temperature}, audio_in={cfg.loom_audio_input_enabled}, vis={cfg.loom_vision_enabled})",
        flush=True,
    )
    await _warmup_equal(
        engine, cfg, porch_jpeg=porch_jpeg, warmup_wav_pcm=pcm_greet, warm_tts=False
    )
    canonical = manifest["canonical"]
    cases_out: list[dict[str, Any]] = []

    async def _eval_one(
        case_id: str,
        noise_cond: str,
        wav_path: Path | None,
        text_override: str | None,
        exp_notify: bool | None,
        exp_end: bool | None,
        lang: str,
    ) -> dict[str, Any]:
        ctx = LoomSessionContext(
            session_id=f"s4v2-{pipe.pipeline_id}-{case_id[:12]}-{noise_cond[:3]}-{uuid.uuid4().hex[:5]}",
            occupants_home_count=2,
            door_state="closed",
            trigger_reason="physical_button_edge",
            environment_context=TRUSTED_ENV_CONTEXT,
        )
        rec: dict[str, Any] = {
            "case_id": case_id,
            "noise_cond": noise_cond,
            "stt_ms": 0.0,
            "stt_transcript": "",
            "llm_ttft_ms": 0.0,
            "llm_total_ms": 0.0,
            "notify_called": False,
            "notify_ok": None,
            "end_called": False,
            "end_ok": None,
            "spanish_ok": None,
            "tool_leaks": [],
            "spoken_reply": "",
            "error": None,
        }
        try:
            with contextlib.suppress(Exception):
                await engine.prefill_session_context(
                    ctx=ctx,
                    snapshot_jpeg=porch_jpeg if cfg.loom_vision_enabled else None,
                )
            pcm = _read_wav_pcm16_16k(wav_path) if wav_path is not None else b""
            t0 = time.perf_counter()
            res = await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=pcm,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _b, _g: None,
                override_visitor_text=text_override,
            )
            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            notify_called = res.notification is not None
            end_called = bool(res.end_session_requested)
            reply = res.assistant_reply or ""
            rec.update(
                {
                    "stt_ms": round(float(res.stt_latency_seconds) * 1000.0, 1),
                    "stt_transcript": res.visitor_transcript or "",
                    "llm_ttft_ms": round(float(res.llm_ttft_seconds) * 1000.0, 1),
                    "llm_total_ms": total_ms,
                    "notify_called": notify_called,
                    "notify_ok": (notify_called == exp_notify) if exp_notify is not None else None,
                    "end_called": end_called,
                    "end_ok": (end_called == exp_end) if exp_end is not None else None,
                    "spanish_ok": bool(_SPANISH_HINT_RE.search(reply)) if lang == "es" else None,
                    "tool_leaks": _detect_tool_leaks(reply),
                    "spoken_reply": reply[:260],
                }
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, httpx.HTTPStatusError):
                with contextlib.suppress(Exception):
                    err_msg += f" body={exc.response.text[:300]}"
            rec["error"] = err_msg
        return rec

    try:
        for cond, prefix, base in (
            ("clean", "canon_", eval_dir / "eval_clips"),
            ("noisy3db", "noisy3db_", eval_dir / "proof_clips"),
        ):
            for item in canonical:
                cid = str(item["id"])
                wav = base / f"{prefix}{cid}.wav"
                if not wav.exists():
                    continue
                lang = "es" if "spanish" in cid else "en"
                cases_out.append(
                    await _eval_one(
                        cid,
                        cond,
                        wav,
                        None,
                        item.get("expect_notify"),
                        item.get("expect_end"),
                        lang,
                    )
                )
        cases_out.append(
            await _eval_one(
                "name_only_guard", "guard", None, "Hi, my name is Sarah.", False, False, "en"
            )
        )
    finally:
        await engine.aclose()

    def _agg(cond_name: str) -> dict[str, Any]:
        sub = [c for c in cases_out if c["noise_cond"] == cond_name]
        nc = [c for c in sub if c["notify_ok"] is not None]
        ec = [c for c in sub if c["end_ok"] is not None]
        sc = [c for c in sub if c["spanish_ok"] is not None]
        ttfts = [float(c["llm_ttft_ms"]) for c in sub if c["llm_ttft_ms"] > 0 and not c["error"]]
        stts = [float(c["stt_ms"]) for c in sub if c["stt_ms"] > 0 and not c["error"]]
        return {
            "count": len(sub),
            "notify_ok": sum(1 for c in nc if c["notify_ok"]),
            "notify_total": len(nc),
            "end_ok": sum(1 for c in ec if c["end_ok"]),
            "end_total": len(ec),
            "spanish_ok": sum(1 for c in sc if c["spanish_ok"]),
            "spanish_total": len(sc),
            "leaks": sum(len(c["tool_leaks"]) for c in sub),
            "errors": sum(1 for c in sub if c["error"]),
            "llm_ttft_p50_ms": _pct(ttfts, 50),
            "llm_ttft_p95_ms": _pct(ttfts, 95),
            "stt_p50_ms": _pct(stts, 50),
        }

    guard_case = next((c for c in cases_out if c["case_id"] == "name_only_guard"), {})
    clean_agg = _agg("clean")
    noisy_agg = _agg("noisy3db")
    agg: dict[str, Any] = {
        "clean": clean_agg,
        "noisy3db": noisy_agg,
        "name_only_guard_pass": bool(guard_case.get("notify_ok", False)),
        "total_leaks": sum(len(c["tool_leaks"]) for c in cases_out),
    }
    print(
        f"[Suite4 v2] Done {pipe.pipeline_id}: clean={clean_agg['notify_ok']}/{clean_agg['notify_total']}N "
        f"{clean_agg['end_ok']}/{clean_agg['end_total']}E | noisy={noisy_agg['notify_ok']}/{noisy_agg['notify_total']}N "
        f"{noisy_agg['end_ok']}/{noisy_agg['end_total']}E | guard={agg['name_only_guard_pass']} | leaks={agg['total_leaks']}",
        flush=True,
    )
    return {
        "pipeline_id": pipe.pipeline_id,
        "stack_profile": pipe.stack_profile,
        "batch": pipe.batch,
        "temperature": temperature,
        "summary": agg,
        "cases": cases_out,
    }


async def _run_stt_microbench(
    *,
    label: str,
    model_id: str,
    stt_url: str,
    eval_dir: Path,
    manifest: dict[str, Any],
    max_clips: int = 0,
) -> dict[str, Any]:
    print(f"[STT v2] {label} ({model_id})", flush=True)
    canonical = [c for c in manifest["canonical"] if str(c.get("utterance") or "").strip()]
    if max_clips > 0:
        canonical = canonical[:max_clips]
    async with httpx.AsyncClient(timeout=30.0) as client:
        sample_pcm = _read_wav_pcm16_16k(eval_dir / "eval_clips" / "canon_greeting_only.wav")
        chosen_fmt = "pcm"
        for fmt_try in ("pcm", "wav"):
            try:
                await _transcribe_any(client, stt_url, model_id, sample_pcm, fmt_try)
                chosen_fmt = fmt_try
                break
            except Exception as exc:
                chosen_fmt = f"err:{exc}"
        if chosen_fmt.startswith("err:"):
            return {"label": label, "model_id": model_id, "error": chosen_fmt, "cases": []}

        cases: list[dict[str, Any]] = []
        for cond, prefix, base in (
            ("clean", "canon_", eval_dir / "eval_clips"),
            ("noisy3db", "noisy3db_", eval_dir / "proof_clips"),
        ):
            for item in canonical:
                cid = str(item["id"])
                wav = base / f"{prefix}{cid}.wav"
                if not wav.exists():
                    continue
                pcm = _read_wav_pcm16_16k(wav)
                try:
                    hyp, ms = await _transcribe_any(client, stt_url, model_id, pcm, chosen_fmt)
                    ref = str(item["utterance"])
                    cases.append(
                        {
                            "case_id": cid,
                            "cond": cond,
                            "latency_ms": round(ms, 1),
                            "wer": _word_error_rate(ref, hyp),
                            "wer_norm": _word_error_rate_norm(ref, hyp),
                            "ref": ref,
                            "hyp": hyp,
                            "error": None,
                        }
                    )
                except Exception as exc:
                    cases.append(
                        {
                            "case_id": cid,
                            "cond": cond,
                            "latency_ms": 0.0,
                            "wer": None,
                            "wer_norm": None,
                            "ref": item["utterance"],
                            "hyp": "",
                            "error": str(exc),
                        }
                    )
        clean = [c for c in cases if c["cond"] == "clean" and c["wer"] is not None]
        noisy = [c for c in cases if c["cond"] == "noisy3db" and c["wer"] is not None]
        all_lat = [float(c["latency_ms"]) for c in cases if c["latency_ms"] > 0]
        return {
            "label": label,
            "model_id": model_id,
            "input_format": chosen_fmt,
            "summary": {
                "clean_wer_raw": round(statistics.mean(c["wer"] for c in clean), 4)
                if clean
                else None,
                "clean_wer_norm": round(statistics.mean(c["wer_norm"] for c in clean), 4)
                if clean
                else None,
                "noisy3db_wer_raw": round(statistics.mean(c["wer"] for c in noisy), 4)
                if noisy
                else None,
                "noisy3db_wer_norm": round(statistics.mean(c["wer_norm"] for c in noisy), 4)
                if noisy
                else None,
                "latency_p50_ms": _pct(all_lat, 50),
                "latency_p95_ms": _pct(all_lat, 95),
                "errors": sum(1 for c in cases if c["error"]),
            },
            "cases": cases,
        }


async def _run_tts_microbench(
    *,
    label: str,
    model_id: str,
    voice: str,
    instructions: str,
    tts_url: str,
    granite_url: str,
    repeats: int = 2,
) -> dict[str, Any]:
    print(f"[TTS v2] {label} ({model_id}, voice={voice}, reps={repeats})", flush=True)
    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=45.0) as client:
        # 3-length-bucket equal warmup before timing
        for wtext in TTS_WARMUP_BUCKETS:
            wbody: dict[str, Any] = {
                "model": model_id,
                "input": wtext,
                "voice": voice,
                "response_format": "pcm",
            }
            if instructions:
                wbody["instructions"] = instructions
            try:
                async with client.stream(
                    "POST", f"{tts_url.rstrip('/')}/v1/audio/speech", json=wbody
                ) as r:
                    r.raise_for_status()
                    async for _ in r.aiter_bytes(4096):
                        pass
            except Exception as exc:
                return {
                    "label": label,
                    "model_id": model_id,
                    "voice": voice,
                    "instructions": instructions,
                    "error": str(exc),
                    "cases": [],
                }

        for rep in range(1, repeats + 1):
            for idx, (lang, text) in enumerate(TTS_MICROBENCH_SENTENCES, 1):
                req: dict[str, Any] = {
                    "model": model_id,
                    "input": text,
                    "voice": voice,
                    "response_format": "pcm",
                }
                if instructions:
                    req["instructions"] = instructions
                t0 = time.perf_counter()
                ttfb_ms: float | None = None
                buf = bytearray()
                try:
                    async with client.stream(
                        "POST", f"{tts_url.rstrip('/')}/v1/audio/speech", json=req
                    ) as r:
                        r.raise_for_status()
                        async for chunk in r.aiter_bytes(3840):
                            if chunk:
                                if ttfb_ms is None:
                                    ttfb_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                                buf.extend(chunk)
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    dur_s, rms, clip_pct = _pcm24k_stats(bytes(buf))
                    rtf = round((total_ms / 1000.0) / dur_s, 3) if dur_s > 0.05 else None
                    asr_text = ""
                    wer = None
                    wer_norm = None
                    if granite_url and dur_s > 0.15:
                        try:
                            pcm16 = _resample_24k_to_16k(bytes(buf))
                            asr_text, _ = await _transcribe_any(
                                client,
                                granite_url,
                                "ibm-granite/granite-speech-5.0-470m-turboctc",
                                pcm16,
                                "pcm",
                            )
                            wer = _word_error_rate(text, asr_text)
                            wer_norm = _word_error_rate_norm(text, asr_text)
                        except Exception as exc:
                            asr_text = f"ERR: {exc}"
                    results.append(
                        {
                            "id": f"s{idx}",
                            "rep": rep,
                            "lang": lang,
                            "text": text,
                            "ttfb_ms": ttfb_ms,
                            "total_ms": total_ms,
                            "dur_s": dur_s,
                            "rtf": rtf,
                            "rms": rms,
                            "clip_pct": clip_pct,
                            "asr": asr_text,
                            "wer": wer,
                            "wer_norm": wer_norm,
                            "error": None,
                        }
                    )
                except Exception as exc:
                    results.append(
                        {"id": f"s{idx}", "rep": rep, "lang": lang, "text": text, "error": str(exc)}
                    )
    en = [r for r in results if r["lang"] == "en" and not r.get("error")]
    es = [r for r in results if r["lang"] == "es" and not r.get("error")]
    en_ttfbs = [float(r["ttfb_ms"]) for r in en if r.get("ttfb_ms") is not None]
    en_rtfs = [float(r["rtf"]) for r in en if r.get("rtf") is not None]
    en_wers = [float(r["wer_norm"]) for r in en if r.get("wer_norm") is not None]
    es_wers = [float(r["wer_norm"]) for r in es if r.get("wer_norm") is not None]
    rmss = [float(r["rms"]) for r in en if r.get("rms") is not None]
    clips = [float(r["clip_pct"]) for r in results if r.get("clip_pct") is not None]
    return {
        "label": label,
        "model_id": model_id,
        "voice": voice,
        "instructions": instructions,
        "repeats": repeats,
        "summary": {
            "en_ttfb_p50_ms": _pct(en_ttfbs, 50),
            "en_ttfb_p95_ms": _pct(en_ttfbs, 95),
            "en_rtf_median": round(statistics.median(en_rtfs), 3) if en_rtfs else None,
            "en_rms_mean": round(statistics.mean(rmss), 1) if rmss else None,
            "clip_pct_max": max(clips) if clips else None,
            "en_wer_mean": round(statistics.mean(en_wers), 4) if en_wers else None,
            "es_wer_mean": round(statistics.mean(es_wers), 4) if es_wers else None,
            "errors": sum(1 for r in results if r.get("error")),
        },
        "cases": results,
    }


def _merge_reports(paths: list[Path], out_path: Path, telemetry_path: Path | None) -> None:
    merged: dict[str, Any] = {
        "schema_version": 2,
        "benchmark_version": "v2-controlled-exclusive",
        "generated_at": datetime.now(UTC).isoformat(),
        "sources": [str(p.name) for p in paths],
        "host_telemetry": {},
        "configs": [],
        "suite4_pipelines": [],
        "stt_microbench": [],
        "tts_microbench": [],
        "anchor_checks": [],
    }
    if telemetry_path and telemetry_path.exists():
        merged["host_telemetry"] = json.loads(telemetry_path.read_text(encoding="utf-8"))
    cfg_m, s4_m, stt_m, tts_m = {}, {}, {}, {}
    for p in paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        for c in d.get("configs") or []:
            cfg_m[c["config_id"]] = c
        for sp in d.get("suite4_pipelines") or []:
            s4_m[sp["pipeline_id"]] = sp
        for s in d.get("stt_microbench") or []:
            stt_m[s["label"]] = s
        for t in d.get("tts_microbench") or []:
            tts_m[t["label"]] = t
        for a in d.get("anchor_checks") or []:
            merged["anchor_checks"].append(a)
    merged["configs"] = list(cfg_m.values())
    merged["suite4_pipelines"] = list(s4_m.values())
    merged["stt_microbench"] = list(stt_m.values())
    merged["tts_microbench"] = list(tts_m.values())
    _write_json_file(out_path, merged)
    print(
        f"Merged v2: {len(merged['configs'])} configs, {len(merged['suite4_pipelines'])} suite4, {len(merged['stt_microbench'])} stt, {len(merged['tts_microbench'])} tts -> {out_path}"
    )


async def _async_main(args: argparse.Namespace) -> int:
    eval_dir = Path(args.eval_dir)
    porch_jpeg = (eval_dir / "porch_800x600.jpg").read_bytes()
    manifest = json.loads((eval_dir / "eval_clips" / "manifest.json").read_text(encoding="utf-8"))
    batch = args.batch
    granite_url = args.granite_url
    temperature = args.temperature
    visitor_repeats = args.visitor_repeats

    stt_targets: list[tuple[str, str, str, int]] = []
    tts_targets: list[tuple[str, str, str, str, str]] = []
    if batch == "A":
        stt_targets = [
            (
                "granite-470m-turboctc",
                "ibm-granite/granite-speech-5.0-470m-turboctc",
                "http://127.0.0.1:13320",
                0,
            )
        ]
        tts_targets = [
            (
                "qwen3-tts-base-q4-c16-p4",
                "Qwen/Qwen3-TTS-12Hz-1.7B",
                "reference",
                "",
                "http://127.0.0.1:13320",
            ),
            ("qwen3-omni-speech-aiden", "qwen3-omni-speech", "aiden", "", "http://127.0.0.1:13320"),
            (
                "qwen3-omni-speech-chelsie",
                "qwen3-omni-speech",
                "chelsie",
                "",
                "http://127.0.0.1:13320",
            ),
        ]
    elif batch == "C":
        tts_targets = [
            (
                "qwen3-tts-custom-q4",
                "qwen3-tts-custom-q4",
                "aiden",
                "Warm, calm, friendly concierge voice.",
                "http://127.0.0.1:13320",
            ),
            ("qwen3-tts-base-q8", "qwen3-tts-base-q8", "reference", "", "http://127.0.0.1:13320"),
            (
                "qwen3-tts-voicedesign",
                "qwen3-tts-voicedesign",
                "design",
                "A warm, calm, friendly neighbor in his early forties.",
                "http://127.0.0.1:13320",
            ),
            ("kokoro-82m-am-michael", "kokoro-82m", "am_michael", "", "http://127.0.0.1:13320"),
            ("kokoro-82m-af-heart", "kokoro-82m", "af_heart", "", "http://127.0.0.1:13320"),
        ]
    elif batch == "D":
        stt_targets = [
            ("qwen3-asr-1.7b", "qwen3-asr-1.7b", "http://127.0.0.1:13320", 0),
            ("moonshine-streaming-tiny", "moonshine-streaming-tiny", "http://127.0.0.1:13320", 0),
        ]

    filter_ids = set(args.configs.split(",")) if args.configs else None
    selected_configs = [
        c
        for c in CONFIG_SPECS
        if c.batch == batch and (filter_ids is None or c.config_id in filter_ids)
    ]
    selected_pipes = [p for p in BRAIN_PIPELINES if p.batch == batch]

    out: dict[str, Any] = {
        "schema_version": 2,
        "batch": batch,
        "temperature": temperature,
        "visitor_repeats": visitor_repeats,
        "generated_at": datetime.now(UTC).isoformat(),
        "configs": [],
        "suite4_pipelines": [],
        "stt_microbench": [],
        "tts_microbench": [],
        "anchor_checks": [],
    }

    async with httpx.AsyncClient(timeout=30.0) as granite_client:
        for cspec in selected_configs:
            out["configs"].append(
                await _run_config_e2e(
                    cspec,
                    eval_dir=eval_dir,
                    porch_jpeg=porch_jpeg,
                    granite_client=granite_client,
                    granite_url=granite_url,
                    temperature=temperature,
                    visitor_repeats=visitor_repeats,
                )
            )
        for pspec in selected_pipes:
            out["suite4_pipelines"].append(
                await _run_suite4_pipeline(
                    pspec,
                    eval_dir=eval_dir,
                    porch_jpeg=porch_jpeg,
                    manifest=manifest,
                    temperature=temperature,
                )
            )
        for label, mid, surl, max_c in stt_targets:
            out["stt_microbench"].append(
                await _run_stt_microbench(
                    label=label,
                    model_id=mid,
                    stt_url=surl,
                    eval_dir=eval_dir,
                    manifest=manifest,
                    max_clips=max_c,
                )
            )
        for label, mid, voice, instr, turl in tts_targets:
            out["tts_microbench"].append(
                await _run_tts_microbench(
                    label=label,
                    model_id=mid,
                    voice=voice,
                    instructions=instr,
                    tts_url=turl,
                    granite_url=granite_url,
                    repeats=2,
                )
            )
        # Cross-batch Granite anchor check in Batch D
        if batch == "D":
            anchor = await _run_stt_microbench(
                label="granite-anchor-batchD",
                model_id="ibm-granite/granite-speech-5.0-470m-turboctc",
                stt_url="http://127.0.0.1:13320",
                eval_dir=eval_dir,
                manifest=manifest,
                max_clips=5,
            )
            out["anchor_checks"].append({"batch": "D", **anchor})

    _write_json_file(Path(args.output), out)
    print(f"Wrote {args.output}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", choices=["A", "B", "C", "D"], default="A")
    ap.add_argument("--eval-dir", default="/eval-data")
    ap.add_argument("--granite-url", default="http://127.0.0.1:13320")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--visitor-repeats", type=int, default=3)
    ap.add_argument("--configs", default="")
    ap.add_argument("--output", required=True)
    ap.add_argument("--merge", nargs="+", default=None)
    ap.add_argument("--telemetry", default="")
    args = ap.parse_args()
    if args.merge:
        _merge_reports(
            [Path(p) for p in args.merge],
            Path(args.output),
            Path(args.telemetry) if args.telemetry else None,
        )
        return 0
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
