from __future__ import annotations

import asyncio
import math
import struct
import sys
from pathlib import Path

import httpx

from home_voice_agent.aec import WarmAecWorkerPool
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import LoomConversationEngine
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.metrics import AgentMetrics
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def test_prometheus_metrics_renders_valid_histograms_counters_and_aec_gauges() -> None:
    metrics = AgentMetrics(ready=True, passive_mode=False)
    metrics.observe_stt_latency(0.023)
    metrics.observe_stt_latency(0.080)
    metrics.observe_llm_ttft(0.110)
    metrics.observe_turn_first_audio(0.320)
    metrics.webrtc_dial_failures_total = 3
    metrics.record_ha_notify_failure("notify.signal")
    metrics.last_aec_delay_ms = 160
    metrics.last_aec_divergent_filter_fraction = 0.0125

    text = metrics.render_prometheus()
    assert "# TYPE home_voice_agent_stt_latency_seconds histogram" in text
    assert 'home_voice_agent_stt_latency_seconds_bucket{le="0.025"} 1' in text
    assert 'home_voice_agent_stt_latency_seconds_bucket{le="0.1"} 2' in text
    assert 'home_voice_agent_stt_latency_seconds_bucket{le="+Inf"} 2' in text
    assert "home_voice_agent_stt_latency_seconds_count 2" in text
    assert "# TYPE home_voice_agent_turn_ttft_seconds histogram" in text
    assert "# TYPE home_voice_agent_turn_first_audio_seconds histogram" in text
    assert "uncooperative_cutoffs" not in text
    assert "home_voice_agent_webrtc_dial_failures_total 3" in text
    assert 'home_voice_agent_ha_notify_failures_total{service="notify.signal"} 1' in text
    assert "home_voice_agent_aec_delay_ms 160" in text
    assert "home_voice_agent_aec_divergent_filter_fraction 0.0125" in text


def test_polyphase_fir_decimator_attenuates_10_5khz_by_over_35db() -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import dev_aec_worker as worker_mod

        resamp = worker_mod._Polyphase24kTo16kResampler()
        tone_10k5 = [
            round(16000 * math.sin(2.0 * math.pi * 10500.0 * i / 24000.0)) for i in range(4800)
        ]
        out_16k_stop = resamp.process(tone_10k5)
        rms_in = math.sqrt(sum(s * s for s in tone_10k5) / len(tone_10k5))
        rms_stop = math.sqrt(sum(s * s for s in out_16k_stop[64:]) / len(out_16k_stop[64:]))
        attenuation_db = 20.0 * math.log10(max(1e-9, rms_stop) / rms_in)
        assert attenuation_db <= -35.0, (
            f"Expected <= -35 dB at 10.5 kHz, got {attenuation_db:.1f} dB"
        )

        resamp.reset()
        tone_1k = [
            round(16000 * math.sin(2.0 * math.pi * 1000.0 * i / 24000.0)) for i in range(4800)
        ]
        out_16k_pass = resamp.process(tone_1k)
        rms_pass = math.sqrt(sum(s * s for s in out_16k_pass[64:]) / len(out_16k_pass[64:]))
        pass_db = 20.0 * math.log10(rms_pass / rms_in)
        assert abs(pass_db) <= 0.5, f"Expected flat 1 kHz passband, got {pass_db:.2f} dB"
    finally:
        sys.path.pop(0)


def test_warm_aec_worker_pool_reuses_pid_and_respawns_after_crash() -> None:
    async def _run() -> None:
        cmd = f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}"
        pool = WarmAecWorkerPool(command=cmd, stream_delay_ms=160, require_native_engine=True)
        try:
            probe_res = await pool.probe()
            assert probe_res["reused_warm_worker"] is True

            w1 = await pool.acquire()
            pid1 = w1.pid
            assert pid1 is not None
            await pool.release(w1)

            w2 = await pool.acquire()
            assert w2.pid == pid1, "Expected WarmAecWorkerPool to reuse the exact same worker PID"

            # Simulate unexpected worker crash -> next acquire MUST respawn cleanly
            assert w2._process is not None
            w2._process.kill()
            await w2._process.wait()
            await pool.release(w2)

            w3 = await pool.acquire()
            assert w3.pid is not None
            assert w3.pid != pid1
            frame = await w3.process_capture(b"\x00\x00" * 160, sample_rate=16000)
            assert frame.delay_ms == 160
            assert frame.divergent_filter_fraction == 0.0
            await pool.release(w3)
        finally:
            await pool.close()

    asyncio.run(_run())


def test_greeting_cache_retries_on_startup_failure_and_heals_from_live_fallback() -> None:
    calls = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        if req.url.path == "/v1/audio/speech":
            calls += 1
            if calls <= 2:
                return httpx.Response(503, text="tts warming")
            return httpx.Response(200, content=struct.pack("<480h", *([120] * 480)))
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
        orch = DoorbellOrchestrator(settings=cfg, ha=ha, loom=loom, go2rtc=go2rtc)
        await orch.warm_greeting_cache(max_attempts=4, initial_backoff_seconds=0.01)
        assert calls == 3
        assert orch.debug_snapshot()["greeting_cached_bytes"] == 960
        await loom.aclose()
        await go2rtc.aclose()
        await ha.aclose()

    asyncio.run(_run())


def test_aec_client_preserves_explicit_zero_delay_ms() -> None:
    from typing import Any

    from home_voice_agent.aec import WebRtcApmClient

    class _ZeroDelayAec(WebRtcApmClient):
        async def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
            del payload
            return {
                "ok": True,
                "result": {
                    "output_audio_b64": "",
                    "engine": "native_webrtc_apm",
                    "delay_ms": 0,
                    "divergent_filter_fraction": 0.0,
                },
            }

    async def _run() -> None:
        client = _ZeroDelayAec(command="noop", stream_delay_ms=160, require_native_engine=False)
        frame = await client.process_capture(b"\x00\x00" * 160, sample_rate=16000)
        assert frame.delay_ms == 0

    asyncio.run(_run())


def test_external_cancel_does_not_increment_barge_in_metric() -> None:
    from home_voice_agent.aec import AecCaptureFrame
    from home_voice_agent.barge_in import FullDuplexBargeInController

    barge_calls: list[int] = []
    cancel_calls: list[int] = []
    ctrl = FullDuplexBargeInController(
        on_barge_in=barge_calls.append,
        on_external_cancel=cancel_calls.append,
    )
    ctrl.begin_assistant_turn(echo_active=False)
    ctrl.cancel_active_generation()
    assert cancel_calls == [2]
    assert barge_calls == []

    # Real mid-speech visitor barge-in MUST invoke on_barge_in
    ctrl.begin_assistant_turn(echo_active=False)
    # 1 kHz sine @ amplitude 8000 (passes ZCR band & RMS floor)
    pcm = struct.pack(
        "<640h",
        *[round(8000 * math.sin(2.0 * math.pi * 1000.0 * i / 16000.0)) for i in range(640)],
    )
    loud_frame = AecCaptureFrame(
        pcm16_16k=pcm,
        engine="native_webrtc_apm",
        reference_ready=False,
        capture_peak=8000,
        capture_rms=5656,
        output_peak=8000,
        output_rms=5656,
        residual_echo_ratio=0.0,
        erle_db=0.0,
        residual_echo_likelihood=0.0,
        voice_detected=True,
        suppressed=False,
    )
    for _ in range(4):
        ctrl.process_frame(loud_frame)
    assert len(barge_calls) == 1
    assert len(cancel_calls) == 1


def test_mic_webrtc_fallback_does_not_count_as_dial_failure_while_talk_failure_does() -> None:
    from home_voice_agent.speaker_queue import DoorbellSpeakerQueue
    from home_voice_agent.webrtc_transport import WebRtcTransportError

    class _FailingRtcPeer:
        def __init__(self, **_kw: object) -> None:
            self.has_inbound_audio = False

        @property
        def is_healthy(self) -> bool:
            return False

        async def start(self, _client: httpx.AsyncClient) -> None:
            raise WebRtcTransportError("codecs not matched")

        async def aclose(self) -> None:
            return None

    async def _run() -> None:
        import contextlib

        metrics = AgentMetrics(passive_mode=False)
        bridge = Go2RtcBridge(
            go2rtc_base_url="http://192.0.2.20:1984",
            rtsp_url="rtsp://192.0.2.20:8554/cam_sub?audio",
            talk_stream="cam_talk",
            passive_mode=False,
            http_transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
            webrtc_session_factory=_FailingRtcPeer,
            metrics=metrics,
        )
        # Optional mic probe failure -> falls back to PyAV without incrementing counter
        with contextlib.suppress(Exception):
            async for _ in bridge.iter_mic_pcm16_16k():
                break
        assert metrics.webrtc_dial_failures_total == 0

        # Real talk backchannel dial failure MUST increment counter
        queue = DoorbellSpeakerQueue(session_id="dial-fail-1")
        with contextlib.suppress(WebRtcTransportError):
            await bridge.ensure_talk_drain("dial-fail-1", speaker_queue=queue)
        assert metrics.webrtc_dial_failures_total == 1
        queue.close()
        await bridge.aclose()

    asyncio.run(_run())


def test_llm_stream_requests_usage_and_tracks_cached_tokens_and_timings() -> None:
    import json

    from home_voice_agent.loom_engine import LoomSessionContext

    seen_bodies: list[dict[str, object]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(req.content.decode("utf-8")))
        sse = (
            b'data: {"choices":[{"delta":{"content":"It is 10:47 PM."}}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens_details":{"cached_tokens":142}},'
            b'"timings":{"cache_n":142}}\n\n'
            b"data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        ctx = LoomSessionContext(session_id="kv-usage-1")
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="What time is it?",
        )
        assert seen_bodies[0]["stream_options"] == {"include_usage": True}
        assert res.kv_attached_tokens == 142
        await engine.aclose()

    asyncio.run(_run())
