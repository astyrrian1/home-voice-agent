from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
from pydantic import SecretStr

from home_voice_agent.aec import WebRtcApmClient
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.loom_text import (
    extract_inline_tool_calls,
    has_inline_stay_silent_call,
    has_stay_silent_tool_call,
    parse_structured_tool_outcomes,
)
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.prompts import CONCIERGE_TOOLS
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


class _FakeRtcPeer:
    def __init__(self, *, speaker_queue: Any = None, **_kwargs: Any) -> None:
        self._speaker_queue = speaker_queue
        self.has_inbound_audio = False
        self.is_healthy = True

    async def start(self, _client: httpx.AsyncClient) -> None:
        return None

    async def aclose(self) -> None:
        self.is_healthy = False


class _FastAec(WebRtcApmClient):
    def __init__(self, command: str) -> None:
        super().__init__(command=command, stream_delay_ms=0, require_native_engine=False)


def test_stay_silent_tool_schema_and_parsers() -> None:
    """stay_silent is exposed in CONCIERGE_TOOLS and parsed cleanly without leaking spoken text."""
    tool_names = {t["function"]["name"] for t in CONCIERGE_TOOLS}
    assert {"notify_occupants", "end_session", "stay_silent"} <= tool_names

    # Structured stay_silent tool call
    tool_accum = {0: {"name": "stay_silent", "arguments": '{"reason": "waiting quietly"}'}}
    notif, end_req = parse_structured_tool_outcomes(tool_accum, fallback_purpose="")
    assert notif is None
    assert end_req is False
    assert has_stay_silent_tool_call(tool_accum) is True

    # Inline stay_silent + end_session must strip all tool syntax from spoken text
    raw_inline = 'stay_silent{"reason":"empty_porch"} end_session{"reason":"visitor_left"}'
    cleaned, inline_notif, inline_end = extract_inline_tool_calls(
        raw_inline,
        fallback_purpose="",
    )
    assert cleaned == ""
    assert inline_notif is None
    assert inline_end is True
    assert has_inline_stay_silent_call(raw_inline) is True

    # Malformed/truncated JSON stay_silent must NEVER set end_requested=True (Tier 2 P1 #1)
    malformed = '{"name": "stay_silent", "reason": "waiting'
    m_cleaned, m_notif, m_end = extract_inline_tool_calls(malformed, fallback_purpose="")
    assert m_cleaned == ""
    assert m_notif is None
    assert m_end is False
    assert has_inline_stay_silent_call(malformed) is True


def test_run_agent_event_stay_silent_preserves_kv_checkpoint_and_emits_no_tts() -> None:
    """When agent chooses stay_silent, history and KV checkpoint roll back cleanly with 0 TTS calls."""
    tts_calls: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/chat/completions":
            sse = (
                b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc1","type":"function",'
                b'"function":{"name":"stay_silent","arguments":"{\\"reason\\":\\"waiting\\"}"}}]}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "x-loom-checkpoint": "ckpt-dirty"},
                content=sse,
            )
        if req.url.path == "/v1/audio/speech":
            tts_calls.append(req.content.decode("utf-8"))
            return httpx.Response(200, content=b"\x01\x00" * 480)
        return httpx.Response(200, json={})

    async def _run() -> None:
        settings = Settings(passive_mode=False, loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=settings,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        ctx = LoomSessionContext(
            session_id="sess-silent-kv",
            loom_checkpoint="ckpt-clean",
            messages=[
                {"role": "system", "content": "Concierge"},
                {"role": "user", "content": "Hi, delivery for Alex."},
                {"role": "assistant", "content": "I have let the household know."},
            ],
        )
        prior_len = len(ctx.messages)
        result = await engine.run_agent_event(
            ctx=ctx,
            event_text="[Event: Visitor silent for 6s (consecutive tick 1; household_notified=true).]",
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _pcm, _g: None,
        )
        assert result.stay_silent_requested is True
        assert result.end_session_requested is False
        assert result.assistant_reply == ""
        assert tts_calls == []
        assert len(ctx.messages) == prior_len
        assert ctx.loom_checkpoint == "ckpt-clean"
        await engine.aclose()

    asyncio.run(_run())


def test_unified_silence_ticks_reprompt_then_goodbye_and_end_session() -> None:
    """Pre-notify silence emits tick 1 (reprompt) then tick 2 (goodbye + end_session) via agent."""
    seen_events: list[str] = []
    spoken_tts: list[str] = []
    tick_calls = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal tick_calls
        if req.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0snap")
        if req.url.path == "/v1/audio/speech":
            body = json.loads(req.content.decode("utf-8"))
            spoken_tts.append(str(body.get("input") or ""))
            return httpx.Response(200, content=b"\x01\x00" * 480)
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            if not body.get("stream"):
                return httpx.Response(
                    200, json={"choices": [{"message": {"content": "SCENE: Porch view."}}]}
                )
            last_msg = body["messages"][-1]
            if last_msg.get("role") == "tool":
                sse = (
                    b'data: {"choices":[{"delta":{"content":"No problem, have a lovely evening!"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            seen_events.append(str(last_msg.get("content") or ""))
            tick_calls += 1
            if tick_calls == 1:
                sse = (
                    b'data: {"choices":[{"delta":{"content":"Hello? Are you still there? How can I help?"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
            else:
                sse = (
                    b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc-end","type":"function",'
                    b'"function":{"name":"end_session","arguments":"{\\"reason\\":\\"no_response\\"}"}}]}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        return httpx.Response(200, json=[])

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("tok"),
            aec_stream_delay_ms=0,
            output_silence_preroll_seconds=0.0,
            output_burst_preroll_frames=0,
            post_playback_echo_tail_ms=0,
            snapshot_settle_delay_seconds=0.0,
            silence_tick_seconds=0.12,
            max_consecutive_silence_ticks=5,
            max_session_seconds=0.0,
            ha_announce_media_player="",
            ha_signal_notify_service="",
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        transport = httpx.MockTransport(_handler)
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        ha.apply_state_snapshot(
            [
                {"entity_id": cfg.ha_enabled_entity, "state": "on"},
                {"entity_id": cfg.ha_door_sensor_entity, "state": "off"},
            ]
        )
        go2rtc = Go2RtcBridge(
            go2rtc_base_url=cfg.go2rtc_base_url,
            rtsp_url=cfg.go2rtc_rtsp_url,
            talk_stream=cfg.go2rtc_talk_stream,
            passive_mode=False,
            http_transport=transport,
            webrtc_session_factory=_FakeRtcPeer,
        )
        loom = LoomConversationEngine(
            settings=cfg, lock=load_loom_lock(LOCK_PATH), http_transport=transport
        )

        async def _mic():
            for _ in range(80):
                yield b"\x00" * 1280
                await asyncio.sleep(0.02)

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
            aec_factory=lambda: _FastAec(cfg.aec_worker_command),
            mic_stream_factory=_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480
        assert await orch.handle_button_press(event_id="btn-silence-loop") is True
        orch.mark_greeting_playback_finished_for_test()
        if orch._active is not None:
            orch._active.speaker_queue._frames.clear()

        # Wait for tick 1 (reprompt) + tick 2 (goodbye + end_session) to close session
        for _ in range(80):
            if orch.active_session_id is None:
                break
            await asyncio.sleep(0.025)

        assert orch.active_session_id is None
        await orch.stop_active_session(reason="test_done")
        assert len(seen_events) >= 2
        assert "consecutive tick 1" in seen_events[0]
        assert "consecutive tick 2" in seen_events[1]
        assert any("Are you still there" in s for s in spoken_tts)
        assert any("lovely evening" in s for s in spoken_tts)

        await go2rtc.aclose()
        await loom.aclose()
        await ha.aclose()

    asyncio.run(_run())


def test_silence_circuit_breaker_closes_session_if_agent_keeps_staying_silent() -> None:
    """Hard safety rail closes session if agent calls stay_silent past max_consecutive_silence_ticks."""

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0snap")
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            if not body.get("stream"):
                return httpx.Response(
                    200, json={"choices": [{"message": {"content": "SCENE: Porch view."}}]}
                )
            sse = (
                b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc-wait","type":"function",'
                b'"function":{"name":"stay_silent","arguments":"{\\"reason\\":\\"waiting\\"}"}}]}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        return httpx.Response(200, json=[])

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("tok"),
            aec_stream_delay_ms=0,
            output_silence_preroll_seconds=0.0,
            output_burst_preroll_frames=0,
            post_playback_echo_tail_ms=0,
            snapshot_settle_delay_seconds=0.0,
            silence_tick_seconds=0.08,
            max_consecutive_silence_ticks=2,
            max_session_seconds=0.0,
            ha_announce_media_player="",
            ha_signal_notify_service="",
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        transport = httpx.MockTransport(_handler)
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        ha.apply_state_snapshot(
            [
                {"entity_id": cfg.ha_enabled_entity, "state": "on"},
                {"entity_id": cfg.ha_door_sensor_entity, "state": "off"},
            ]
        )
        go2rtc = Go2RtcBridge(
            go2rtc_base_url=cfg.go2rtc_base_url,
            rtsp_url=cfg.go2rtc_rtsp_url,
            talk_stream=cfg.go2rtc_talk_stream,
            passive_mode=False,
            http_transport=transport,
            webrtc_session_factory=_FakeRtcPeer,
        )
        loom = LoomConversationEngine(
            settings=cfg, lock=load_loom_lock(LOCK_PATH), http_transport=transport
        )

        async def _mic():
            for _ in range(80):
                yield b"\x00" * 1280
                await asyncio.sleep(0.02)

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
            aec_factory=lambda: _FastAec(cfg.aec_worker_command),
            mic_stream_factory=_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480
        assert await orch.handle_button_press(event_id="btn-breaker") is True
        orch.mark_greeting_playback_finished_for_test()
        if orch._active is not None:
            orch._active.speaker_queue._frames.clear()

        for _ in range(60):
            if orch.active_session_id is None:
                break
            await asyncio.sleep(0.025)

        assert orch.active_session_id is None
        await orch.stop_active_session(reason="test_done")
        await go2rtc.aclose()
        await loom.aclose()
        await ha.aclose()

    asyncio.run(_run())
