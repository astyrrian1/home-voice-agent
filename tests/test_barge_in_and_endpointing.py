from __future__ import annotations

import asyncio
import math
import struct
import time
from pathlib import Path

import httpx
import numpy as np

from home_voice_agent.aec import AecCaptureFrame
from home_voice_agent.barge_in import (
    CompletedVisitorTurn,
    FullDuplexBargeInController,
)
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import LoomConversationEngine
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.settings import Settings
from home_voice_agent.vad import SileroVadGate

LOCK_PATH = Path(__file__).resolve().parents[1] / "locks" / "loom-models.json"


def _frame(pcm: bytes, *, rms: int, voice: bool = True) -> AecCaptureFrame:
    return AecCaptureFrame(
        pcm16_16k=pcm,
        engine="native_webrtc_apm",
        reference_ready=True,
        capture_peak=rms,
        capture_rms=rms,
        output_peak=rms,
        output_rms=rms,
        residual_echo_ratio=0.0,
        erle_db=20.0,
        residual_echo_likelihood=0.0,
        voice_detected=voice,
        suppressed=False,
    )


def _speech_tone_40ms(freq_hz: float = 650.0, amplitude: int = 3500) -> bytes:
    return b"".join(
        struct.pack("<h", round(amplitude * math.sin(2.0 * math.pi * freq_hz * i / 16000.0)))
        for i in range(640)
    )


def test_silero_vad_v5_rejects_30s_broadband_wind_gusts_and_runs_under_0_5ms() -> None:
    gate = SileroVadGate(verify_sha256=True)

    # Benchmark per-512-sample frame latency (< 0.5 ms CPU)
    silence_32ms = b"\x00\x00" * 512
    for _ in range(5):
        gate.speech_probability(silence_32ms)
    t0 = time.perf_counter()
    for _ in range(100):
        gate.speech_probability(silence_32ms)
    avg_ms = (time.perf_counter() - t0) / 100.0 * 1000.0
    assert avg_ms < 0.5, f"Silero VAD v5 frame time too high: {avg_ms:.3f} ms"

    # Generate 30 seconds of broadband pink/wind-gust noise (180..4500 Hz, RMS=1800)
    gate.reset()
    rng = np.random.default_rng(1234)
    n = 16000 * 30
    raw = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(n, 1.0 / 16000.0)
    mask = np.where(
        (freqs >= 180.0) & (freqs <= 4500.0), 1.0 / np.sqrt(np.maximum(freqs, 180.0)), 0.0
    )
    wind = np.fft.irfft(spec * mask, n=n).astype(np.float32)
    wind *= 1800.0 / (float(np.sqrt(np.mean(wind**2))) + 1e-8)
    wind_i16 = np.clip(wind, -32767.0, 32767.0).astype("<i2").tobytes()

    barge_ins = 0

    def _on_barge(_g: int) -> None:
        nonlocal barge_ins
        barge_ins += 1

    ctrl = FullDuplexBargeInController(
        silero_vad=gate,
        silero_vad_threshold=0.45,
        on_barge_in=_on_barge,
    )
    chunk_bytes = 1280  # 40 ms
    for offset in range(0, len(wind_i16), chunk_bytes):
        chunk = wind_i16[offset : offset + chunk_bytes]
        if len(chunk) < chunk_bytes:
            break
        # Simulate WebRTC legacy GMM VAD falsely firing on wind!
        assert ctrl.process_frame(_frame(chunk, rms=1800, voice=True)) is None
    assert barge_ins == 0


def test_single_acoustic_end_silence_ms_holds_mid_pause_and_commits_once() -> None:
    import home_voice_agent.barge_in as barge_in_mod
    import home_voice_agent.loom_text as loom_text_mod

    assert not hasattr(loom_text_mod, "is_incomplete_visitor_clause")
    assert not hasattr(barge_in_mod, "SpeculativeEndpointProbe")

    cfg = Settings(loom_lock_path=LOCK_PATH)
    assert cfg.end_silence_ms == 470
    assert not hasattr(cfg, "fast_end_silence_ms")
    assert not hasattr(cfg, "extended_end_silence_ms")
    assert not hasattr(cfg, "min_fast_commit_words")
    assert not hasattr(cfg, "max_uncooperative_turns")

    ctrl = FullDuplexBargeInController(end_silence_ms=480)
    speech = _speech_tone_40ms()
    sil = b"\x00\x00" * 640
    for _ in range(4):
        assert ctrl.process_frame(_frame(speech, rms=2400, voice=True)) is None
    # 440 ms mid-sentence breath pause (< 480 ms) stays open without speculative text probing
    for _ in range(11):
        assert ctrl.process_frame(_frame(sil, rms=20, voice=False)) is None
    assert ctrl.utterance_open is True
    # Speaker resumes -> turn merges cleanly into a single utterance
    for _ in range(4):
        assert ctrl.process_frame(_frame(speech, rms=2400, voice=True)) is None
    committed: CompletedVisitorTurn | None = None
    for _ in range(13):  # 520 ms >= 480 ms commits
        ev = ctrl.process_frame(_frame(sil, rms=20, voice=False))
        if ev is not None:
            committed = ev
            break
    assert isinstance(committed, CompletedVisitorTurn)
    assert committed.duration_ms >= 1000


def test_run_visitor_turn_accepts_override_visitor_text_without_duplicate_stt() -> None:
    stt_calls = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal stt_calls
        if req.url.path == "/v1/audio/transcriptions":
            stt_calls += 1
            return httpx.Response(200, json={"text": "Hi, FedEx package for the front desk."})
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x01\x00" * 480)
        if req.url.path == "/v1/chat/completions":
            sse = (
                b'data: {"choices":[{"delta":{"content":"Thanks, please set it by the door."}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        return httpx.Response(200, json={})

    async def _run() -> None:
        cfg = Settings(passive_mode=False, loom_lock_path=LOCK_PATH)
        transport = httpx.MockTransport(_handler)
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        go2rtc = Go2RtcBridge(
            go2rtc_base_url=cfg.go2rtc_base_url,
            rtsp_url=cfg.go2rtc_rtsp_url,
            talk_stream=cfg.go2rtc_talk_stream,
            passive_mode=True,
            http_transport=transport,
        )
        loom = LoomConversationEngine(
            settings=cfg, lock=load_loom_lock(LOCK_PATH), http_transport=transport
        )
        _ = DoorbellOrchestrator(settings=cfg, ha=ha, loom=loom, go2rtc=go2rtc)
        from home_voice_agent.loom_engine import LoomSessionContext

        transcript, stt_sec = await loom.transcribe_pcm16_16k(b"\x02\x00" * 3200)
        assert stt_calls == 1
        result = await loom.run_visitor_turn(
            ctx=LoomSessionContext(session_id="spec-1"),
            pcm16_16k=b"\x02\x00" * 3200,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text=transcript,
            override_stt_latency_seconds=stt_sec,
        )
        assert stt_calls == 1, "Speculative transcript must be reused without a second STT call"
        assert result.visitor_transcript == "Hi, FedEx package for the front desk."
        assert result.stt_latency_seconds > 0.0
        await loom.aclose()
        await go2rtc.aclose()
        await ha.aclose()

    asyncio.run(_run())


def test_cancelled_turn_preserves_visitor_name_for_continuation_merge() -> None:
    from home_voice_agent.loom_engine import LoomSessionContext

    # Interrupted turn before any assistant speech MUST keep the user turn so the follow-up merges
    seen_user_contents: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x01\x00" * 480)
        if req.url.path == "/v1/chat/completions":
            import json as _json

            body = _json.loads(req.content.decode("utf-8"))
            seen_user_contents.append(str(body["messages"][-1].get("content")))
            sse = (
                b'data: {"choices":[{"delta":{"content":"Thanks, Alex, how can I help?"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        return httpx.Response(200, json={})

    async def _run() -> None:
        cfg = Settings(passive_mode=False, loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        ctx = LoomSessionContext(session_id="merge-name-1")
        ctx.messages.append({"role": "system", "content": "sys"})
        cancel_res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=1,
            is_cancelled=lambda: True,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="I'm Alex.",
        )
        assert cancel_res.cancelled is True
        # Clean rollback keeps ctx.messages at [system] while carrying the visitor's utterance into Turn 2
        ctx.interrupted_user_text = "I'm Alex."
        assert ctx.messages == [{"role": "system", "content": "sys"}]

        await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="And I'm here for a delivery.",
        )
        assert (
            seen_user_contents[-1]
            == "<interrupted_prior_visitor_utterance>I'm Alex.</interrupted_prior_visitor_utterance>\nAnd I'm here for a delivery."
        )
        await engine.aclose()

    asyncio.run(_run())
