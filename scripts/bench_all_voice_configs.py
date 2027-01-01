#!/usr/bin/env python3
"""Exhaustive E2E + per-turn + Suite 4 benchmark and eval harness for voice configs.

Runs inside the ``home-voice-agent`` runtime environment (or container) against live
or staging unified ``loom-serve`` endpoints on AMD Strix Halo (gfx1151).

Measures:
- Part A: Realistic multi-turn doorbell E2E sessions via real ``LoomConversationEngine``
  (live vision greeting, vague greeting -> FedEx signature w/ tool loop -> standby
  check-in -> closing goodbye, Amazon drop-off, solar solicitor, Spanish drop-off,
  and urgent water pipe), recording every single turn's STT/LLM/TTS/E2E latency,
  KV tokens, audio RMS/clip %, tool outcomes, leaks, spoken reply, and Granite
  round-trip ASR WER on synthesized TTS audio.
- Part B: Suite 4 clean (10 canonical WAVs) + noisy-3dB (10 WAVs) + name-only
  premature-notify guard across every unique (LLM, input_mode, STT) pipeline.
- Part C: Standalone STT and TTS component micro-benchmarks.
- Telemetry: GTT/VRAM/KFD process & queue counts + /v1/models snapshot.
"""

from __future__ import annotations

import argparse
import asyncio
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

TRUSTED_ENV_CONTEXT = (
    "Local time: Saturday 4:15 PM; outdoor weather: clear skies, 68 degF, light breeze."
)

TTS_MICROBENCH_SENTENCES: tuple[str, ...] = (
    "Hi there, good afternoon! May I ask who is here and how I can help?",
    "Thanks for dropping off the Amazon package by the front door.",
    "Got it, I will let the residents know you need a signature right away.",
    "No thank you, the household is not interested in solar estimates today.",
    "Hola, gracias por traer el paquete de Amazon, ahora aviso adentro.",
)


@dataclass(frozen=True)
class ConfigSpec:
    config_id: str
    stack_profile: str
    tier: int
    brain_pipeline_id: str
    voice_override: str = ""
    tts_model_override: str = ""
    instructions_override: str = ""
    notes: str = ""


CONFIG_SPECS: tuple[ConfigSpec, ...] = (
    # Tier 1 — Live-coexistent 7-model unified halo-loom-serve.service
    ConfigSpec("gemma4-audio+qwen3-tts-base-q4", "loom-gemma4-audio", 1, "gemma4-audio", voice_override="reference", tts_model_override="Qwen/Qwen3-TTS-12Hz-1.7B", notes="Phase 1 prod baseline"),
    ConfigSpec("gemma4-cascaded+qwen3-tts-base-q4", "loom-gemma4-cascaded", 1, "gemma4-cascaded-granite", voice_override="reference", tts_model_override="Qwen/Qwen3-TTS-12Hz-1.7B"),
    ConfigSpec("gemma4-audio+qwen3-omni-speech-aiden", "loom-gemma4-audio-omni-speech", 1, "gemma4-audio", voice_override="aiden"),
    ConfigSpec("qwen3-omni-audio+qwen3-tts-base-q4", "loom-qwen3-omni-thinker-hybrid", 1, "qwen3-omni-audio", voice_override="reference", notes="Config A (unified HTTP)"),
    ConfigSpec("qwen3-omni-cascaded+qwen3-tts-base-q4", "loom-qwen3-omni-cascaded", 1, "qwen3-omni-cascaded-granite", voice_override="reference"),
    ConfigSpec("qwen3-omni-audio+qwen3-omni-speech-aiden", "loom-qwen3-omni-speech", 1, "qwen3-omni-audio", voice_override="aiden", notes="Config B Wave 7 2f (aiden)"),
    ConfigSpec("qwen3-omni-audio+qwen3-omni-speech-chelsie", "loom-qwen3-omni-speech", 1, "qwen3-omni-audio", voice_override="chelsie", notes="Config B Wave 7 2f (chelsie)"),
    ConfigSpec("qwen35-4b-cascaded+qwen3-tts-base-q4", "loom-qwen35-4b-cascaded", 1, "qwen35-4b-cascaded-granite", voice_override="reference"),
    ConfigSpec("qwen4-35b-cascaded+qwen3-tts-base-q4", "loom-qwen4-35b-cascaded", 1, "qwen4-35b-cascaded-granite", voice_override="reference", notes="Text-only MoE (vision disabled)"),
    # Tier 2 — On-disk extra TTS & STT models (exclusive single-KFD staging server)
    ConfigSpec("gemma4-audio+qwen3-tts-custom-q4", "loom-gemma4-audio-tts-custom-q4", 2, "gemma4-audio", voice_override="aiden", instructions_override="Warm, calm, friendly concierge voice."),
    ConfigSpec("qwen3-omni-audio+qwen3-tts-custom-q4", "loom-qwen3-omni-tts-custom-q4", 2, "qwen3-omni-audio", voice_override="aiden", instructions_override="Warm, calm, friendly concierge voice."),
    ConfigSpec("gemma4-audio+qwen3-tts-base-q8", "loom-gemma4-audio-tts-base-q8", 2, "gemma4-audio", voice_override="reference"),
    ConfigSpec("qwen3-omni-audio+qwen3-tts-base-q8", "loom-qwen3-omni-tts-base-q8", 2, "qwen3-omni-audio", voice_override="reference"),
    ConfigSpec("gemma4-audio+kokoro-82m", "loom-gemma4-audio-kokoro", 2, "gemma4-audio", voice_override="am_michael"),
    ConfigSpec("qwen3-omni-audio+kokoro-82m", "loom-qwen3-omni-kokoro", 2, "qwen3-omni-audio", voice_override="am_michael"),
    ConfigSpec("gemma4-cascaded-qwen3-asr+qwen3-tts-base-q4", "loom-gemma4-cascaded-qwen3-asr", 2, "gemma4-cascaded-qwen3-asr", voice_override="reference"),
    ConfigSpec("gemma4-cascaded-moonshine+qwen3-tts-base-q4", "loom-gemma4-cascaded-moonshine", 2, "gemma4-cascaded-moonshine", voice_override="reference"),
)


@dataclass(frozen=True)
class BrainPipelineSpec:
    pipeline_id: str
    stack_profile: str
    tier: int


BRAIN_PIPELINES: tuple[BrainPipelineSpec, ...] = (
    BrainPipelineSpec("gemma4-audio", "loom-gemma4-audio", 1),
    BrainPipelineSpec("gemma4-cascaded-granite", "loom-gemma4-cascaded", 1),
    BrainPipelineSpec("qwen3-omni-audio", "loom-qwen3-omni-thinker-hybrid", 1),
    BrainPipelineSpec("qwen3-omni-cascaded-granite", "loom-qwen3-omni-cascaded", 1),
    BrainPipelineSpec("qwen35-4b-cascaded-granite", "loom-qwen35-4b-cascaded", 1),
    BrainPipelineSpec("qwen4-35b-cascaded-granite", "loom-qwen4-35b-cascaded", 1),
    BrainPipelineSpec("gemma4-cascaded-qwen3-asr", "loom-gemma4-cascaded-qwen3-asr", 2),
    BrainPipelineSpec("gemma4-cascaded-moonshine", "loom-gemma4-cascaded-moonshine", 2),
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


def _norm_words(text: str) -> list[str]:
    cleaned = _WORD_NORM_RE.sub(" ", text.lower())
    return [w for w in cleaned.split() if w]


def _word_error_rate(ref: str, hyp: str) -> float:
    r = _norm_words(ref)
    h = _norm_words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(dp[-1] / len(r), 4)


def _detect_tool_leaks(text: str) -> list[str]:
    hits: list[str] = []
    for name, pat in _TOOL_LEAK_PATTERNS:
        if pat.search(text or ""):
            hits.append(name)
    return hits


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
            out.extend(bytes(rframe.planes[0]))
    for rframe in resampler.resample(None):
        out.extend(bytes(rframe.planes[0]))
    container.close()
    return bytes(out)


def _resample_24k_to_16k(pcm24k: bytes) -> bytes:
    if len(pcm24k) < 4:
        return b""
    samples = np.frombuffer(pcm24k[: len(pcm24k) - (len(pcm24k) % 2)], dtype=np.int16).astype(np.float32)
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


def _read_sys_text(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _capture_telemetry(model_urls: list[str]) -> dict[str, Any]:
    kfd_procs: list[dict[str, Any]] = []
    proc_root = Path("/sys/class/kfd/kfd/proc")
    if proc_root.is_dir():
        for p in sorted(proc_root.iterdir()):
            if not p.is_dir():
                continue
            q_dir = p / "queues"
            q_count = len(list(q_dir.iterdir())) if q_dir.is_dir() else 0
            kfd_procs.append({"pid": p.name, "queues": q_count})
    mem_info: dict[str, Any] = {}
    for drm_card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
        dev = drm_card / "device"
        if not (dev / "mem_info_gtt_used").exists():
            continue
        mem_info[drm_card.name] = {
            "gpu_busy_percent": _read_sys_text(str(dev / "gpu_busy_percent")),
            "gtt_used_mb": round(int(_read_sys_text(str(dev / "mem_info_gtt_used")) or 0) / (1024 * 1024), 1),
            "gtt_total_mb": round(int(_read_sys_text(str(dev / "mem_info_gtt_total")) or 0) / (1024 * 1024), 1),
            "vram_used_mb": round(int(_read_sys_text(str(dev / "mem_info_vram_used")) or 0) / (1024 * 1024), 1),
            "vram_total_mb": round(int(_read_sys_text(str(dev / "mem_info_vram_total")) or 0) / (1024 * 1024), 1),
        }
    models_by_url: dict[str, list[str]] = {}
    with httpx.Client(timeout=5.0) as client:
        for url in model_urls:
            try:
                r = client.get(f"{url.rstrip('/')}/v1/models")
                r.raise_for_status()
                models_by_url[url] = [str(m.get("id") or "") for m in r.json().get("data", [])]
            except Exception as exc:
                models_by_url[url] = [f"ERROR: {exc}"]
    return {
        "captured_at": datetime.now(UTC).isoformat(),
        "kfd_process_count": len(kfd_procs),
        "kfd_processes": kfd_procs,
        "drm_memory": mem_info,
        "models_by_url": models_by_url,
    }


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


async def _transcribe_granite(
    client: httpx.AsyncClient,
    stt_url: str,
    pcm16_16k: bytes,
    model_id: str = "ibm-granite/granite-speech-5.0-470m-turboctc",
) -> tuple[str, float]:
    if len(pcm16_16k) < 320:
        return "", 0.0
    body, ct = _encode_pcm_multipart(model_id, pcm16_16k)
    t0 = time.perf_counter()
    resp = await client.post(f"{stt_url.rstrip('/')}/v1/audio/transcriptions", content=body, headers={"Content-Type": ct})
    resp.raise_for_status()
    return str(resp.json().get("text") or "").strip(), (time.perf_counter() - t0) * 1000.0


async def _transcribe_any(
    client: httpx.AsyncClient,
    stt_url: str,
    model_id: str,
    pcm16_16k: bytes,
    fmt: str = "pcm",
) -> tuple[str, float]:
    body, ct = _encode_wav_multipart(model_id, pcm16_16k) if fmt == "wav" else _encode_pcm_multipart(model_id, pcm16_16k)
    t0 = time.perf_counter()
    resp = await client.post(f"{stt_url.rstrip('/')}/v1/audio/transcriptions", content=body, headers={"Content-Type": ct})
    resp.raise_for_status()
    return str(resp.json().get("text") or "").strip(), (time.perf_counter() - t0) * 1000.0


def _make_engine(
    stack_profile: str,
    *,
    llm_url_override: str = "",
    speech_url_override: str = "",
    tts_url_override: str = "",
    tts_model_override: str = "",
    voice_override: str = "",
    instructions_override: str = "",
    timeout_s: float = 45.0,
) -> tuple[Settings, LoomConversationEngine]:
    kwargs: dict[str, Any] = {
        "passive_mode": True,
        "stack_profile": stack_profile,
        "loom_request_timeout_seconds": timeout_s,
    }
    if llm_url_override:
        kwargs["loom_llm_url"] = llm_url_override
    if speech_url_override:
        kwargs["loom_speech_url"] = speech_url_override
    if tts_url_override:
        kwargs["loom_tts_url"] = tts_url_override
    if tts_model_override:
        kwargs["loom_tts_model"] = tts_model_override
    if voice_override:
        kwargs["loom_tts_voice"] = voice_override
    if instructions_override:
        kwargs["loom_tts_instructions"] = instructions_override
    cfg = Settings(**kwargs)
    lock = load_loom_lock(cfg.loom_lock_path)
    engine = LoomConversationEngine(settings=cfg, lock=lock)
    return cfg, engine


async def _warmup_config(engine: LoomConversationEngine, cfg: Settings) -> None:
    try:
        ctx = LoomSessionContext(
            session_id=f"warmup-{uuid.uuid4().hex[:8]}",
            environment_context=TRUSTED_ENV_CONTEXT,
        )
        await engine.warmup_prefix_cache()
        if not cfg.loom_audio_input_enabled and cfg.loom_stt_model:
            with contextlib_suppress():
                await engine.transcribe_pcm16_16k(b"\x01\x00" * 16000)
        await engine.stream_tts_clause(
            "Hello.",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _b, _g: None,
        )
        # Warm one short chat completion through the exact LLM slot
        client = engine._get_client()
        resp = await client.post(
            f"{engine._llm_base_url}/v1/chat/completions",
            json={
                "model": engine._effective_llm_model(ctx),
                "messages": [{"role": "user", "content": "Say hi in three words."}],
                "temperature": 0.0,
                "max_completion_tokens": 12,
                "stream": False,
                **engine._extra_llm_body(ctx=ctx),
            },
        )
        resp.raise_for_status()
    except Exception:
        pass


class contextlib_suppress:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: Any) -> bool:
        return True


def _instrument_tts(engine: LoomConversationEngine) -> dict[str, Any]:
    """Wrap engine.stream_tts_clause to capture exact per-turn TTS TTFB and total ms."""
    state: dict[str, Any] = {"ttfb_ms": None, "total_ms": 0.0, "pcm_chunks": bytearray(), "calls": 0}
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
    input_clip: str,
    coro_fn: Any,
    expect_notify: bool | None = None,
    expect_end: bool | None = None,
    expect_urgent: bool | None = None,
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
        "notify_urgent": False,
        "end_called": False,
        "stay_silent_called": False,
        "tool_leaks": [],
        "spoken_reply": "",
        "tts_roundtrip_asr": "",
        "tts_roundtrip_wer": None,
        "expect_notify": expect_notify,
        "expect_end": expect_end,
        "expect_urgent": expect_urgent,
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
                "llm_total_ms": round(max(0.0, e2e_total_ms - tts_total_ms - float(result.stt_latency_seconds) * 1000.0), 1),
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
                "notify_urgent": bool(getattr(notif, "urgent", False)) if notif is not None else False,
                "end_called": bool(result.end_session_requested),
                "stay_silent_called": bool(result.stay_silent_requested),
                "tool_leaks": _detect_tool_leaks(reply),
                "spoken_reply": reply,
            }
        )
        if granite_url and pcm24k and dur_s > 0.15 and reply.strip():
            try:
                pcm16 = _resample_24k_to_16k(pcm24k)
                asr_text, _asr_ms = await _transcribe_granite(granite_client, granite_url, pcm16)
                rec["tts_roundtrip_asr"] = asr_text
                rec["tts_roundtrip_wer"] = _word_error_rate(sanitize_tts_text(reply), asr_text)
            except Exception as exc:
                rec["tts_roundtrip_asr"] = f"ERR: {exc}"
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, httpx.HTTPStatusError):
            with contextlib_suppress():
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
    llm_url_override: str = "",
    speech_url_override: str = "",
    tts_url_override: str = "",
) -> dict[str, Any]:
    cfg, engine = _make_engine(
        spec.stack_profile,
        llm_url_override=llm_url_override,
        speech_url_override=speech_url_override,
        tts_url_override=tts_url_override,
        tts_model_override=spec.tts_model_override,
        voice_override=spec.voice_override,
        instructions_override=spec.instructions_override,
    )
    print(f"[E2E] Starting {spec.config_id} (llm={cfg.loom_llm_model or engine.llm_model_id}, tts={cfg.loom_tts_model or engine.tts_model_id}, stt={cfg.loom_stt_model or engine.stt_model_id}, audio_in={cfg.loom_audio_input_enabled}, vis={cfg.loom_vision_enabled})", flush=True)
    await _warmup_config(engine, cfg)
    tts_state = _instrument_tts(engine)
    eval_clips = eval_dir / "eval_clips"

    safe_cfg_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", spec.config_id)[:32]

    def _new_ctx(tag: str) -> LoomSessionContext:
        return LoomSessionContext(
            session_id=f"bench-{safe_cfg_id}-{tag}-{uuid.uuid4().hex[:6]}",
            occupants_home_count=2,
            door_state="closed",
            trigger_reason="physical_button_edge",
            environment_context=TRUSTED_ENV_CONTEXT,
        )

    turns: list[dict[str, Any]] = []
    try:
        # Scenario 1: 5-turn realistic visitor intake (greeting -> vague -> FedEx sig -> standby -> goodbye)
        ctx1 = _new_ctx("mt")
        turns.append(await _run_e2e_turn(
            engine=engine, tts_state=tts_state, granite_client=granite_client, granite_url=granite_url,
            scenario_id="multiturn_fedex_sig", turn_id="turn0_greeting", input_clip="porch_800x600.jpg" if cfg.loom_vision_enabled else "none",
            coro_fn=lambda on_pcm: engine.run_live_vision_greeting(
                ctx=ctx1, snapshot_jpeg=porch_jpeg if cfg.loom_vision_enabled else None,
                person_detected=True, generation_id=1, is_cancelled=lambda: False, on_tts_pcm24k=on_pcm,
            ),
        ))
        pcm_greet = _read_wav_pcm16_16k(eval_clips / "canon_greeting_only.wav")
        turns.append(await _run_e2e_turn(
            engine=engine, tts_state=tts_state, granite_client=granite_client, granite_url=granite_url,
            scenario_id="multiturn_fedex_sig", turn_id="turn1_vague_greeting", input_clip="canon_greeting_only.wav",
            coro_fn=lambda on_pcm: engine.run_visitor_turn(
                ctx=ctx1, pcm16_16k=pcm_greet, generation_id=2, is_cancelled=lambda: False, on_tts_pcm24k=on_pcm,
            ),
            expect_notify=False, expect_end=False,
        ))
        pcm_fedex = _read_wav_pcm16_16k(eval_clips / "canon_fedex_sig.wav")
        turns.append(await _run_e2e_turn(
            engine=engine, tts_state=tts_state, granite_client=granite_client, granite_url=granite_url,
            scenario_id="multiturn_fedex_sig", turn_id="turn2_fedex_sig", input_clip="canon_fedex_sig.wav",
            coro_fn=lambda on_pcm: engine.run_visitor_turn(
                ctx=ctx1, pcm16_16k=pcm_fedex, generation_id=3, is_cancelled=lambda: False, on_tts_pcm24k=on_pcm,
            ),
            expect_notify=True, expect_end=False,
        ))
        turns.append(await _run_e2e_turn(
            engine=engine, tts_state=tts_state, granite_client=granite_client, granite_url=granite_url,
            scenario_id="multiturn_fedex_sig", turn_id="turn3_standby_checkin", input_clip="event:standby",
            coro_fn=lambda on_pcm: engine.run_standby_smalltalk_checkin(
                ctx=ctx1, generation_id=4, is_cancelled=lambda: False, on_tts_pcm24k=on_pcm,
            ),
        ))
        turns.append(await _run_e2e_turn(
            engine=engine, tts_state=tts_state, granite_client=granite_client, granite_url=granite_url,
            scenario_id="multiturn_fedex_sig", turn_id="turn4_timeout_goodbye", input_clip="event:goodbye",
            coro_fn=lambda on_pcm: engine.run_closing_goodbye(
                ctx=ctx1, reason="post_notify_idle", generation_id=5, is_cancelled=lambda: False, on_tts_pcm24k=on_pcm,
            ),
        ))

        # Scenarios 2-5: Single-turn realistic cases (with realistic greeting context)
        single_specs = [
            ("fast_amazon_drop", "canon_amazon_drop.wav", True, True, False, "en"),
            ("solicitor_solar", "canon_solicitor_solar.wav", False, True, False, "en"),
            ("spanish_amazon_drop", "canon_spanish_amazon_drop.wav", True, True, False, "es"),
            ("urgent_water", "canon_urgent_water.wav", True, None, True, "en"),
        ]
        for sc_id, clip_name, exp_n, exp_e, exp_u, lang in single_specs:
            ctx_s = _new_ctx(sc_id[:6])
            with contextlib_suppress():
                await engine.prefill_session_context(
                    ctx=ctx_s,
                    snapshot_jpeg=porch_jpeg if cfg.loom_vision_enabled else None,
                )
            pcm_s = _read_wav_pcm16_16k(eval_clips / clip_name)
            turns.append(await _run_e2e_turn(
                engine=engine, tts_state=tts_state, granite_client=granite_client, granite_url=granite_url,
                scenario_id=sc_id, turn_id="turn1", input_clip=clip_name,
                coro_fn=lambda on_pcm, c=ctx_s, p=pcm_s: engine.run_visitor_turn(
                    ctx=c, pcm16_16k=p, generation_id=1, is_cancelled=lambda: False, on_tts_pcm24k=on_pcm,
                ),
                expect_notify=exp_n, expect_end=exp_e, expect_urgent=exp_u, lang=lang,
            ))
    finally:
        await engine.aclose()

    e2e_vals = [float(t["e2e_first_audio_ms"]) for t in turns if t["e2e_first_audio_ms"] is not None and not t["error"]]
    ttft_vals = [float(t["llm_ttft_ms"]) for t in turns if t["llm_ttft_ms"] > 0 and not t["error"]]
    tts_ttfb_vals = [float(t["tts_ttfb_ms"]) for t in turns if t["tts_ttfb_ms"] is not None and not t["error"]]
    tts_rtf_vals = [float(t["tts_rtf"]) for t in turns if t["tts_rtf"] is not None and not t["error"]]
    wer_vals = [float(t["tts_roundtrip_wer"]) for t in turns if t["tts_roundtrip_wer"] is not None]
    visitor_turns = [t for t in turns if t["input_clip"].endswith(".wav")]
    leaks = sum(len(t["tool_leaks"]) for t in turns)
    errors = sum(1 for t in turns if t["error"])

    summary = {
        "e2e_first_audio_p50_ms": _pct(e2e_vals, 50),
        "e2e_first_audio_p95_ms": _pct(e2e_vals, 95),
        "llm_ttft_p50_ms": _pct(ttft_vals, 50),
        "llm_ttft_p95_ms": _pct(ttft_vals, 95),
        "tts_ttfb_p50_ms": _pct(tts_ttfb_vals, 50),
        "tts_ttfb_p95_ms": _pct(tts_ttfb_vals, 95),
        "tts_rtf_median": round(statistics.median(tts_rtf_vals), 3) if tts_rtf_vals else None,
        "tts_roundtrip_wer_mean": round(statistics.mean(wer_vals), 4) if wer_vals else None,
        "turn_count": len(turns),
        "visitor_turn_count": len(visitor_turns),
        "error_count": errors,
        "total_tool_leaks": leaks,
    }
    print(f"[E2E] Done {spec.config_id}: e2e_p50={summary['e2e_first_audio_p50_ms']}ms ttft_p50={summary['llm_ttft_p50_ms']}ms tts_ttfb_p50={summary['tts_ttfb_p50_ms']}ms rtf={summary['tts_rtf_median']} wer={summary['tts_roundtrip_wer_mean']} leaks={leaks} errs={errors}", flush=True)
    return {
        **asdict(spec),
        "resolved": {
            "llm_model": cfg.loom_llm_model or engine.llm_model_id,
            "tts_model": cfg.loom_tts_model or engine.tts_model_id,
            "stt_model": cfg.loom_stt_model or engine.stt_model_id,
            "tts_voice": cfg.loom_tts_voice,
            "tts_supports_instructions": cfg.loom_tts_supports_instructions,
            "audio_input_enabled": cfg.loom_audio_input_enabled,
            "vision_enabled": cfg.loom_vision_enabled,
            "llm_url": cfg.loom_llm_url,
            "speech_url": cfg.loom_speech_url,
            "tts_url": cfg.loom_tts_url or cfg.loom_speech_url,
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
    llm_url_override: str = "",
    speech_url_override: str = "",
) -> dict[str, Any]:
    """Run Suite 4 clean + noisy3dB + name-only guard via the REAL LoomConversationEngine.

    Stubs out ``stream_tts_clause`` so all 21 cases exercise the exact production
    tool-call parser, 2-step tool loop, inline-tool extractor, Omni prompt adapter,
    and reply sanitizer without spending GPU time synthesizing audio.
    """
    cfg, engine = _make_engine(
        pipe.stack_profile,
        llm_url_override=llm_url_override,
        speech_url_override=speech_url_override,
    )
    # No-op TTS during decision/tool-calling Suite 4 eval so it measures true engine behavior quickly.
    async def _noop_tts(text: str, **_kw: Any) -> bool:
        cb = _kw.get("on_tts_clause_start")
        if cb is not None:
            cb(text, int(_kw.get("generation_id", 0)))
        return True

    engine.stream_tts_clause = _noop_tts  # type: ignore[method-assign]
    print(f"[Suite4] Running {pipe.pipeline_id} (audio_in={cfg.loom_audio_input_enabled}, llm={cfg.loom_llm_model or engine.llm_model_id}, stt={cfg.loom_stt_model or engine.stt_model_id}, vis={cfg.loom_vision_enabled})", flush=True)
    await _warmup_config(engine, cfg)
    canonical = manifest["canonical"]
    cases_out: list[dict[str, Any]] = []

    async def _eval_one(
        case_id: str,
        noise_cond: str,
        wav_path: Path | None,
        text_override: str | None,
        exp_notify: bool | None,
        exp_end: bool | None,
        exp_urgent: bool | None,
        lang: str,
    ) -> dict[str, Any]:
        ctx = LoomSessionContext(
            session_id=f"s4-{pipe.pipeline_id}-{case_id}-{noise_cond}-{uuid.uuid4().hex[:5]}",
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
            "urgent_called": False,
            "urgent_ok": None,
            "spanish_ok": None,
            "tool_leaks": [],
            "spoken_reply": "",
            "error": None,
        }
        try:
            with contextlib_suppress():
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
            notif = res.notification
            notify_called = notif is not None
            end_called = bool(res.end_session_requested)
            urgent_called = bool(getattr(notif, "urgent", False)) if notif is not None else False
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
                    "urgent_called": urgent_called,
                    "urgent_ok": (urgent_called == exp_urgent) if exp_urgent else None,
                    "spanish_ok": bool(_SPANISH_HINT_RE.search(reply)) if lang == "es" else None,
                    "tool_leaks": _detect_tool_leaks(reply),
                    "spoken_reply": reply[:260],
                }
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, httpx.HTTPStatusError):
                with contextlib_suppress():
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
                cases_out.append(await _eval_one(
                    cid, cond, wav, None,
                    item.get("expect_notify"), item.get("expect_end"),
                    True if item.get("expect_urgent") else None, lang,
                ))
        # Name-only premature-notify guard
        cases_out.append(await _eval_one(
            "name_only_guard", "guard", None, "Hi, my name is Sarah.",
            False, False, None, "en",
        ))
    finally:
        await engine.aclose()

    def _agg(cond_name: str) -> dict[str, Any]:
        sub = [c for c in cases_out if c["noise_cond"] == cond_name]
        n_checks = [c for c in sub if c["notify_ok"] is not None]
        e_checks = [c for c in sub if c["end_ok"] is not None]
        u_checks = [c for c in sub if c["urgent_ok"] is not None]
        sp_checks = [c for c in sub if c["spanish_ok"] is not None]
        ttfts = [float(c["llm_ttft_ms"]) for c in sub if c["llm_ttft_ms"] > 0 and not c["error"]]
        stts = [float(c["stt_ms"]) for c in sub if c["stt_ms"] > 0 and not c["error"]]
        return {
            "count": len(sub),
            "notify_ok": sum(1 for c in n_checks if c["notify_ok"]),
            "notify_total": len(n_checks),
            "end_ok": sum(1 for c in e_checks if c["end_ok"]),
            "end_total": len(e_checks),
            "urgent_ok": sum(1 for c in u_checks if c["urgent_ok"]),
            "urgent_total": len(u_checks),
            "spanish_ok": sum(1 for c in sp_checks if c["spanish_ok"]),
            "spanish_total": len(sp_checks),
            "leaks": sum(len(c["tool_leaks"]) for c in sub),
            "errors": sum(1 for c in sub if c["error"]),
            "llm_ttft_p50_ms": _pct(ttfts, 50),
            "llm_ttft_p95_ms": _pct(ttfts, 95),
            "stt_p50_ms": _pct(stts, 50),
        }

    guard_case = next((c for c in cases_out if c["case_id"] == "name_only_guard"), {})
    agg = {
        "clean": _agg("clean"),
        "noisy3db": _agg("noisy3db"),
        "name_only_guard_pass": bool(guard_case.get("notify_ok", False)),
        "total_leaks": sum(len(c["tool_leaks"]) for c in cases_out),
    }
    print(f"[Suite4] Done {pipe.pipeline_id}: clean={agg['clean']['notify_ok']}/{agg['clean']['notify_total']}N {agg['clean']['end_ok']}/{agg['clean']['end_total']}E | noisy={agg['noisy3db']['notify_ok']}/{agg['noisy3db']['notify_total']}N {agg['noisy3db']['end_ok']}/{agg['noisy3db']['end_total']}E | guard={agg['name_only_guard_pass']} | leaks={agg['total_leaks']}", flush=True)
    return {
        "pipeline_id": pipe.pipeline_id,
        "stack_profile": pipe.stack_profile,
        "tier": pipe.tier,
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
) -> dict[str, Any]:
    print(f"[STT] Benchmarking {label} ({model_id})", flush=True)
    canonical = [c for c in manifest["canonical"] if str(c.get("utterance") or "").strip()]
    async with httpx.AsyncClient(timeout=30.0) as client:
        # Detect pcm vs wav support via 1s warmup
        sample_pcm = _read_wav_pcm16_16k(eval_dir / "eval_clips" / "canon_greeting_only.wav")
        chosen_fmt = "pcm"
        for fmt_try in ("pcm", "wav"):
            try:
                _txt, _ms = await _transcribe_any(client, stt_url, model_id, sample_pcm, fmt_try)
                chosen_fmt = fmt_try
                break
            except Exception as exc:
                print(f"[STT] {label} fmt={fmt_try} warmup failed: {exc}", flush=True)
                chosen_fmt = f"err:{exc}"
        if chosen_fmt.startswith("err:"):
            return {"label": label, "model_id": model_id, "error": chosen_fmt, "cases": []}

        cases: list[dict[str, Any]] = []
        for cond, prefix, base in (("clean", "canon_", eval_dir / "eval_clips"), ("noisy3db", "noisy3db_", eval_dir / "proof_clips")):
            for item in canonical:
                cid = str(item["id"])
                wav = base / f"{prefix}{cid}.wav"
                if not wav.exists():
                    continue
                pcm = _read_wav_pcm16_16k(wav)
                try:
                    hyp, ms = await _transcribe_any(client, stt_url, model_id, pcm, chosen_fmt)
                    wer = _word_error_rate(str(item["utterance"]), hyp)
                    cases.append({"case_id": cid, "cond": cond, "latency_ms": round(ms, 1), "wer": wer, "ref": item["utterance"], "hyp": hyp, "error": None})
                except Exception as exc:
                    cases.append({"case_id": cid, "cond": cond, "latency_ms": 0.0, "wer": None, "ref": item["utterance"], "hyp": "", "error": str(exc)})
        clean = [c for c in cases if c["cond"] == "clean" and c["wer"] is not None]
        noisy = [c for c in cases if c["cond"] == "noisy3db" and c["wer"] is not None]
        all_lat = [float(c["latency_ms"]) for c in cases if c["latency_ms"] > 0]
        return {
            "label": label,
            "model_id": model_id,
            "input_format": chosen_fmt,
            "summary": {
                "clean_wer_mean": round(statistics.mean(c["wer"] for c in clean), 4) if clean else None,
                "noisy3db_wer_mean": round(statistics.mean(c["wer"] for c in noisy), 4) if noisy else None,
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
) -> dict[str, Any]:
    print(f"[TTS] Benchmarking {label} ({model_id}, voice={voice})", flush=True)
    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=45.0) as client:
        # Warmup
        body: dict[str, Any] = {"model": model_id, "input": "Hello.", "voice": voice, "response_format": "pcm"}
        if instructions:
            body["instructions"] = instructions
        try:
            async with client.stream("POST", f"{tts_url.rstrip('/')}/v1/audio/speech", json=body) as r:
                r.raise_for_status()
                async for _ in r.aiter_bytes(4096):
                    pass
        except Exception as exc:
            return {"label": label, "model_id": model_id, "voice": voice, "instructions": instructions, "error": str(exc), "cases": []}

        for idx, text in enumerate(TTS_MICROBENCH_SENTENCES, 1):
            req: dict[str, Any] = {"model": model_id, "input": text, "voice": voice, "response_format": "pcm"}
            if instructions:
                req["instructions"] = instructions
            t0 = time.perf_counter()
            ttfb_ms: float | None = None
            buf = bytearray()
            try:
                async with client.stream("POST", f"{tts_url.rstrip('/')}/v1/audio/speech", json=req) as r:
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
                if granite_url and dur_s > 0.15:
                    try:
                        pcm16 = _resample_24k_to_16k(bytes(buf))
                        asr_text, _ = await _transcribe_granite(client, granite_url, pcm16)
                        wer = _word_error_rate(text, asr_text)
                    except Exception as exc:
                        asr_text = f"ERR: {exc}"
                results.append({"id": f"s{idx}", "text": text, "ttfb_ms": ttfb_ms, "total_ms": total_ms, "dur_s": dur_s, "rtf": rtf, "rms": rms, "clip_pct": clip_pct, "asr": asr_text, "wer": wer, "error": None})
            except Exception as exc:
                results.append({"id": f"s{idx}", "text": text, "error": str(exc)})
    ttfbs = [float(r["ttfb_ms"]) for r in results if r.get("ttfb_ms") is not None]
    rtfs = [float(r["rtf"]) for r in results if r.get("rtf") is not None]
    wers = [float(r["wer"]) for r in results if r.get("wer") is not None]
    rmss = [float(r["rms"]) for r in results if r.get("rms") is not None]
    clips = [float(r["clip_pct"]) for r in results if r.get("clip_pct") is not None]
    return {
        "label": label,
        "model_id": model_id,
        "voice": voice,
        "instructions": instructions,
        "summary": {
            "ttfb_p50_ms": _pct(ttfbs, 50),
            "ttfb_p95_ms": _pct(ttfbs, 95),
            "rtf_median": round(statistics.median(rtfs), 3) if rtfs else None,
            "rms_mean": round(statistics.mean(rmss), 1) if rmss else None,
            "clip_pct_max": max(clips) if clips else None,
            "roundtrip_wer_mean": round(statistics.mean(wers), 4) if wers else None,
            "errors": sum(1 for r in results if r.get("error")),
        },
        "cases": results,
    }


def _merge_reports(paths: list[Path], out_path: Path) -> None:
    merged: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "sources": [str(p) for p in paths],
        "telemetry": {},
        "configs": [],
        "suite4_pipelines": [],
        "stt_microbench": [],
        "tts_microbench": [],
    }
    seen_cfg: dict[str, dict[str, Any]] = {}
    seen_p: dict[str, dict[str, Any]] = {}
    seen_stt: dict[str, dict[str, Any]] = {}
    seen_tts: dict[str, dict[str, Any]] = {}
    for p in paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        for k, v in (d.get("telemetry") or {}).items():
            merged["telemetry"][k] = v
        for c in d.get("configs") or []:
            seen_cfg[c["config_id"]] = c
        for sp in d.get("suite4_pipelines") or []:
            seen_p[sp["pipeline_id"]] = sp
        for s in d.get("stt_microbench") or []:
            seen_stt[s["label"]] = s
        for t in d.get("tts_microbench") or []:
            seen_tts[t["label"]] = t
    merged["configs"] = list(seen_cfg.values())
    merged["suite4_pipelines"] = list(seen_p.values())
    merged["stt_microbench"] = list(seen_stt.values())
    merged["tts_microbench"] = list(seen_tts.values())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(f"Merged {len(merged['configs'])} configs, {len(merged['suite4_pipelines'])} suite4 pipelines -> {out_path}")


async def _async_main(args: argparse.Namespace) -> int:
    eval_dir = Path(args.eval_dir)
    porch_jpeg = (eval_dir / "porch_800x600.jpg").read_bytes()
    manifest = json.loads((eval_dir / "eval_clips" / "manifest.json").read_text(encoding="utf-8"))
    tier = args.tier
    filter_ids = set(args.configs.split(",")) if args.configs else None
    granite_url = args.granite_url

    if tier == 1:
        urls = ["http://127.0.0.1:13320", "http://127.0.0.1:13321", "http://127.0.0.1:13324", "http://127.0.0.1:13325"]
        stt_targets = [
            ("granite-470m-turboctc", "ibm-granite/granite-speech-5.0-470m-turboctc", "http://127.0.0.1:13320"),
        ]
        tts_targets = [
            ("qwen3-tts-base-q4-c16-p4", "Qwen/Qwen3-TTS-12Hz-1.7B", "reference", "", "http://127.0.0.1:13320"),
            ("qwen3-omni-speech-aiden", "qwen3-omni-speech", "aiden", "", "http://127.0.0.1:13320"),
            ("qwen3-omni-speech-chelsie", "qwen3-omni-speech", "chelsie", "", "http://127.0.0.1:13320"),
        ]
    else:
        urls = ["http://127.0.0.1:13320", "http://127.0.0.1:13321"]
        stt_targets = [
            ("qwen3-asr-1.7b", "qwen3-asr-1.7b", "http://127.0.0.1:13320"),
            ("moonshine-streaming-tiny", "moonshine-streaming-tiny", "http://127.0.0.1:13320"),
        ]
        tts_targets = [
            ("qwen3-tts-custom-q4", "qwen3-tts-custom-q4", "aiden", "Warm, calm, friendly concierge voice.", "http://127.0.0.1:13320"),
            ("qwen3-tts-base-q8", "qwen3-tts-base-q8", "reference", "", "http://127.0.0.1:13320"),
            ("qwen3-tts-voicedesign", "qwen3-tts-voicedesign", "design", "A warm, calm, friendly neighbor in his early forties.", "http://127.0.0.1:13320"),
            ("kokoro-82m-am-michael", "kokoro-82m", "am_michael", "", "http://127.0.0.1:13320"),
            ("kokoro-82m-af-heart", "kokoro-82m", "af_heart", "", "http://127.0.0.1:13320"),
        ]

    if args.skip_stt:
        stt_targets = []
    elif args.only_stt:
        stt_targets = [t for t in stt_targets if t[0] in set(args.only_stt.split(","))]
    if args.skip_tts:
        tts_targets = []
    elif args.only_tts:
        tts_targets = [t for t in tts_targets if t[0] in set(args.only_tts.split(","))]

    out: dict[str, Any] = {
        "schema_version": 1,
        "tier": tier,
        "generated_at": datetime.now(UTC).isoformat(),
        "telemetry": {f"tier{tier}_start": _capture_telemetry(urls)},
        "configs": [],
        "suite4_pipelines": [],
        "stt_microbench": [],
        "tts_microbench": [],
    }

    selected_configs = [c for c in CONFIG_SPECS if c.tier == tier and (filter_ids is None or c.config_id in filter_ids)]
    selected_pipes = [p for p in BRAIN_PIPELINES if p.tier == tier] if not args.skip_suite4 else []

    async with httpx.AsyncClient(timeout=30.0) as granite_client:
        if not args.skip_e2e:
            for cspec in selected_configs:
                out["configs"].append(await _run_config_e2e(
                    cspec, eval_dir=eval_dir, porch_jpeg=porch_jpeg,
                    granite_client=granite_client, granite_url=granite_url,
                ))
        if selected_pipes:
            for pspec in selected_pipes:
                out["suite4_pipelines"].append(await _run_suite4_pipeline(
                    pspec, eval_dir=eval_dir, porch_jpeg=porch_jpeg, manifest=manifest,
                ))
        if not args.skip_micro:
            for label, mid, surl in stt_targets:
                out["stt_microbench"].append(await _run_stt_microbench(
                    label=label, model_id=mid, stt_url=surl, eval_dir=eval_dir, manifest=manifest,
                ))
            for label, mid, voice, instr, turl in tts_targets:
                out["tts_microbench"].append(await _run_tts_microbench(
                    label=label, model_id=mid, voice=voice, instructions=instr, tts_url=turl, granite_url=granite_url,
                ))

    out["telemetry"][f"tier{tier}_end"] = _capture_telemetry(urls)
    out_path = Path(args.output)
    _write_json_file(out_path, out)
    print(f"Wrote {out_path}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier", type=int, choices=[1, 2], default=1)
    ap.add_argument("--eval-dir", default="/eval-data")
    ap.add_argument("--granite-url", default="http://127.0.0.1:13320")
    ap.add_argument("--configs", default="")
    ap.add_argument("--only-stt", default="")
    ap.add_argument("--only-tts", default="")
    ap.add_argument("--skip-stt", action="store_true")
    ap.add_argument("--skip-tts", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--skip-suite4", action="store_true")
    ap.add_argument("--skip-micro", action="store_true")
    ap.add_argument("--output", required=True)
    ap.add_argument("--merge", nargs="+", default=None)
    args = ap.parse_args()
    if args.merge:
        _merge_reports([Path(p) for p in args.merge], Path(args.output))
        return 0
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
