from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
from pydantic import SecretStr

from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.loom_text import OccupantNotification
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"


def _sse_bytes(events: list[dict[str, object]]) -> bytes:
    lines = [f"data: {json.dumps(ev)}\n\n" for ev in events]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_urgent_escalation_dispatches_after_prior_non_urgent_and_is_idempotent() -> None:
    fired: list[OccupantNotification] = []
    turn_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn_idx
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Visitor speech."})
        if request.url.path == "/v1/chat/completions":
            turn_idx += 1
            if turn_idx == 1:
                content = 'Got it.\n{"name":"notify_occupants","parameters":{"purpose":"visitor"}}'
            elif turn_idx == 2:
                content = (
                    "Okay.\n"
                    '{"name":"notify_occupants","parameters":{"purpose":"duplicate visitor"}}'
                )
            elif turn_idx == 3:
                content = (
                    "Understood, alerting them now.\n"
                    '{"name":"notify_occupants","parameters":{"purpose":"threat","urgent":true}}'
                )
            else:
                content = (
                    "Still alerting.\n"
                    '{"name":"notify_occupants","parameters":{"purpose":"dup threat","urgent":true}}'
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": content}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=False)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-urgent-escalate")
        for i in range(4):
            await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=b"\x00\x00" * 800,
                generation_id=i + 1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _chunk, _gen: None,
                on_notification=fired.append,
            )
        await engine.aclose()

    asyncio.run(_run())
    assert len(fired) == 2
    assert fired[0].urgent is False
    assert fired[0].purpose == "visitor"
    assert fired[1].urgent is True
    assert fired[1].purpose == "threat"


def test_urgent_notification_uses_urgent_tag_suffix() -> None:
    sent_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/api/services/notify/" in request.url.path:
            sent_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json=[])
        return httpx.Response(200, json=[])

    async def _run() -> None:
        cfg = Settings(
            loom_lock_path=LOCK_PATH,
            passive_mode=False,
            ha_token=SecretStr("test-token"),
            ha_notifications_enabled=True,
            ha_mobile_notify_service="notify.mobile_app_test",
            ha_signal_notify_service="",
            ha_announce_media_player="",
        )
        ha = HomeAssistantBridge(settings=cfg, http_transport=httpx.MockTransport(handler))
        ha.ai_enabled = True
        await ha.dispatch_visitor_summary(
            session_id="door-test1",
            notification=OccupantNotification(
                visitor_name="",
                affiliation="",
                purpose="routine visit",
                announcement="Routine visit.",
                urgent=False,
            ),
        )
        await ha.dispatch_visitor_summary(
            session_id="door-test1",
            notification=OccupantNotification(
                visitor_name="",
                affiliation="",
                purpose="burst pipe",
                announcement="Urgent burst pipe.",
                urgent=True,
            ),
        )
        await ha.aclose()

    asyncio.run(_run())
    assert len(sent_payloads) == 2
    assert sent_payloads[0]["data"]["tag"] == "doorbell_ai_door-test1_notify"
    assert sent_payloads[0]["data"]["channel"] == "Doorbell Alerts"
    assert sent_payloads[1]["data"]["tag"] == "doorbell_ai_door-test1_urgent"
    assert sent_payloads[1]["data"]["channel"] == "Doorbell Urgent"


def test_llm_stream_409_clears_checkpoint_and_retries_without_session_headers() -> None:
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hello."})
        if request.url.path == "/v1/chat/completions":
            hdrs = {k.lower(): v for k, v in request.headers.items()}
            seen_headers.append(hdrs)
            if len(seen_headers) == 1:
                return httpx.Response(409, json={"error": "session conflict"})
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_bytes([{"choices": [{"delta": {"content": "Recovered cleanly."}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x10\x00" * 400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> LoomSessionContext:
        cfg = Settings(loom_lock_path=LOCK_PATH, loom_audio_input_enabled=False)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-409", loom_checkpoint="ckpt-old")
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"\x00\x00" * 800,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _chunk, _gen: None,
        )
        assert res.assistant_reply == "Recovered cleanly."
        await engine.aclose()
        return ctx

    ctx = asyncio.run(_run())
    assert len(seen_headers) == 2
    assert "x-loom-session" in seen_headers[0]
    assert seen_headers[0]["x-loom-checkpoint"] == "ckpt-old"
    assert "x-loom-session" not in seen_headers[1]
    assert "x-loom-checkpoint" not in seen_headers[1]
    assert ctx.loom_checkpoint == ""
