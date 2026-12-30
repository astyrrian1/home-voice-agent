from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
from pydantic import SecretStr

from home_voice_agent.aec import WebRtcApmClient
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def test_go2rtc_direct_snapshot_skips_ha_camera_proxy_and_falls_back_on_error() -> None:
    async def _run() -> None:
        seen_paths: list[str] = []
        fail_go2rtc_frame = False

        def _handler(req: httpx.Request) -> httpx.Response:
            seen_paths.append(f"{req.method} {req.url.path}?{req.url.query.decode()}")
            if req.url.path == "/api/frame.jpeg":
                if fail_go2rtc_frame:
                    return httpx.Response(502, text="go2rtc frame unavailable")
                assert req.url.params.get("src") == "front_doorbell"
                return httpx.Response(
                    200,
                    headers={"content-type": "image/jpeg"},
                    content=b"\xff\xd8\xff\xe0direct-go2rtc-jpeg",
                )
            if req.url.path.startswith("/api/camera_proxy/"):
                return httpx.Response(
                    200,
                    headers={"content-type": "image/jpeg"},
                    content=b"\xff\xd8\xff\xe0ha-fallback-jpeg",
                )
            if req.url.path == "/api/streams":
                return httpx.Response(200, json={})
            if req.url.path == "/v1/chat/completions":
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "SCENE: One person at door."}}]},
                )
            return httpx.Response(200, json={})

        transport = httpx.MockTransport(_handler)
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("local-token"),
            aec_stream_delay_ms=0,
            snapshot_settle_delay_seconds=0.0,
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        ha.apply_state_snapshot([{"entity_id": cfg.ha_enabled_entity, "state": "on"}])

        class _FakeRtcPeer:
            def __init__(self, **_kw: object) -> None:
                self.has_inbound_audio = False
                self._healthy = False

            @property
            def is_healthy(self) -> bool:
                return self._healthy

            async def start(self, _client: httpx.AsyncClient) -> None:
                self._healthy = True

            async def iter_inbound_pcm16_16k(self):
                if False:
                    yield b""

            async def aclose(self) -> None:
                self._healthy = False

        go2rtc = Go2RtcBridge(
            go2rtc_base_url=cfg.go2rtc_base_url,
            rtsp_url=cfg.go2rtc_rtsp_url,
            talk_stream=cfg.go2rtc_talk_stream,
            passive_mode=False,
            http_transport=transport,
            webrtc_session_factory=_FakeRtcPeer,
        )
        loom = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=transport,
        )
        mic_q: asyncio.Queue[bytes | None] = asyncio.Queue()

        async def _idle_mic():
            while True:
                item = await mic_q.get()
                if item is None:
                    break
                yield item

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
            aec_factory=lambda: WebRtcApmClient(
                command=cfg.aec_worker_command,
                stream_delay_ms=0,
                require_native_engine=True,
            ),
            mic_stream_factory=_idle_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480

        try:
            # 1. Primary path: go2rtc /api/frame.jpeg succeeds -> ZERO HA /api/camera_proxy hops!
            assert await orch.handle_button_press(event_id="ring-direct-snap") is True
            await asyncio.sleep(0.08)
            assert any("/api/frame.jpeg?src=front_doorbell" in p for p in seen_paths)
            assert not any("/api/camera_proxy/" in p for p in seen_paths)
            assert orch.debug_snapshot()["visual_summary"] == "SCENE: One person at door."
            await orch.stop_active_session(reason="done_1")

            # 2. Fallback path: go2rtc /api/frame.jpeg fails -> falls back cleanly to HA /api/camera_proxy
            seen_paths.clear()
            fail_go2rtc_frame = True
            assert await orch.handle_button_press(event_id="ring-fallback-snap") is True
            await asyncio.sleep(0.08)
            assert any("/api/frame.jpeg?src=front_doorbell" in p for p in seen_paths)
            assert any("/api/camera_proxy/" in p for p in seen_paths)
            await mic_q.put(None)
            await orch.stop_active_session(reason="done_2")
        finally:
            await go2rtc.aclose()
            await loom.aclose()
            await ha.aclose()

    asyncio.run(_run())


def test_multi_turn_intake_stays_agent_driven_with_zero_python_strike_cutoffs() -> None:
    async def _run() -> None:
        tts_inputs: list[str] = []

        def _handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/chat/completions":
                sse = (
                    b'data: {"choices":[{"delta":{"content":"I am the automated concierge. How can I help you today?"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=sse,
                )
            if req.url.path == "/v1/audio/speech":
                payload = json.loads(req.content.decode("utf-8"))
                tts_inputs.append(payload["input"])
                return httpx.Response(200, content=b"\x08\x00" * 960)
            return httpx.Response(200, json={})

        cfg = Settings(loom_lock_path=LOCK_PATH)
        assert not hasattr(cfg, "max_uncooperative_turns")
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(_handler),
        )
        ctx = LoomSessionContext(session_id="agent-driven-intake")
        assert not hasattr(ctx, "unproductive_turns")
        try:
            for idx, phrase in enumerate(
                ("What's your name?", "Watch you.", "Okay.", "Can you hear me?"), start=1
            ):
                result = await engine.run_visitor_turn(
                    ctx=ctx,
                    pcm16_16k=b"",
                    generation_id=idx,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=lambda _c, _g: None,
                    override_visitor_text=phrase,
                )
                assert result.end_session_requested is False
                assert "How can I help you today?" in result.assistant_reply
            assert len(tts_inputs) == 8
            assert all(
                " ".join(tts_inputs[i : i + 2])
                == "I am the automated concierge. How can I help you today?"
                for i in range(0, 8, 2)
            )
        finally:
            await engine.aclose()

    asyncio.run(_run())


def test_noise_echo_cancelled_and_cooperative_turns_flow_cleanly() -> None:
    async def _run() -> None:
        emit_notify = False
        cancel_stream = False

        def _handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/audio/transcriptions":
                return httpx.Response(200, json={"text": "   "})
            if req.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"\x06\x00" * 960)
            if req.url.path == "/v1/chat/completions":
                body = json.loads(req.content.decode("utf-8"))
                last_role = body["messages"][-1]["role"]
                if emit_notify and last_role == "user":
                    sse = (
                        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_n1","function":{"name":"notify_occupants","arguments":'
                        + json.dumps(
                            json.dumps(
                                {
                                    "visitor_name": "Alex",
                                    "purpose": "Package delivery",
                                    "announcement": "Alex is delivering a package at the front door.",
                                }
                            )
                        )
                        + "}}]}}]}\n\n"
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                if emit_notify and last_role == "tool":
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"Thanks Alex, I let them know."}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                sse = (
                    b'data: {"choices":[{"delta":{"content":"Please tell me your reason for visiting."}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            return httpx.Response(200, json=[])

        transport = httpx.MockTransport(_handler)
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=transport,
        )
        ctx = LoomSessionContext(session_id="coop-turn3")
        notified_events: list[str] = []
        try:
            # 1. Filler/noise STT and self-echo drop cleanly without generating replies
            r_empty = await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=b"\x01\x00" * 3200,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
            )
            assert r_empty.assistant_reply == ""

            # 2. Cancelled (barge-in interrupted) turn marks cancelled=True
            cancel_stream = True
            res_cancel = await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=b"",
                generation_id=3,
                is_cancelled=lambda: cancel_stream,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Hello there",
            )
            assert res_cancel.cancelled is True
            cancel_stream = False

            # 3. Multiple intake turns followed by cooperation notify cleanly
            for idx, phrase in enumerate(("Hi there.", "Can you hear me?"), start=4):
                r = await engine.run_visitor_turn(
                    ctx=ctx,
                    pcm16_16k=b"",
                    generation_id=idx,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=lambda _c, _g: None,
                    override_visitor_text=phrase,
                )
                assert r.end_session_requested is False

            emit_notify = True
            r_coop = await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=b"",
                generation_id=6,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                on_notification=lambda n: notified_events.append(n.purpose),
                override_visitor_text="Sorry, I have a package delivery for the house.",
            )
            assert r_coop.end_session_requested is False
            assert r_coop.notification is not None
            assert notified_events == ["Package delivery"]
            assert (
                ctx.notified_occupants is True
            )  # Guarded immediately after on_notification fires to prevent Step-2 double-notify

            # 4. Post-notification follow-up turns continue smoothly
            emit_notify = False
            for idx in range(7, 11):
                r_follow = await engine.run_visitor_turn(
                    ctx=ctx,
                    pcm16_16k=b"",
                    generation_id=idx,
                    is_cancelled=lambda: False,
                    on_tts_pcm24k=lambda _c, _g: None,
                    override_visitor_text="Should I set it by the bench?",
                )
                assert r_follow.end_session_requested is False
        finally:
            await engine.aclose()

    asyncio.run(_run())
