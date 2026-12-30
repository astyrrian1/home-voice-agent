from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import LoomSessionContext, OpenAICompatEngine
from home_voice_agent.loom_text import OccupantNotification
from home_voice_agent.main import create_app
from home_voice_agent.metrics import AgentMetrics
from home_voice_agent.settings import Settings
from home_voice_agent.standalone_platform import StandalonePlatform
from home_voice_agent.triggers import DoorbellTriggerFilter, FrigateMqttListener

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def test_standalone_platform_webhook_lifecycle_and_door_interlock() -> None:
    """HOME_PLATFORM=webhook runs with zero Home Assistant credentials and posts typed JSON webhooks."""
    posted: list[tuple[str, str, dict[str, Any]]] = []
    door_opened_events: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        posted.append(
            (
                str(req.url),
                req.headers.get("authorization", ""),
                json.loads(req.content.decode("utf-8")),
            )
        )
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            home_platform="webhook",
            webhook_url="http://192.0.2.60:8080/hook",
            webhook_token=SecretStr("hook-secret"),
            local_timezone="America/Chicago",
            door_activity_cooldown_seconds=30.0,
        )

        async def _on_door() -> None:
            door_opened_events.append("opened")

        plat = StandalonePlatform(
            settings=cfg,
            http_transport=httpx.MockTransport(_handler),
            on_door_opened=_on_door,
        )
        await plat.start()
        assert plat.ai_enabled is True
        assert plat.door_open is False
        assert "Local time:" in plat.build_environment_context_note()

        await plat.dispatch_session_started(
            session_id="sess-1", trigger_reason="physical_button_edge"
        )
        await plat.dispatch_visitor_summary(
            session_id="sess-1",
            notification=OccupantNotification(
                visitor_name="Alex",
                affiliation="FedEx",
                purpose="Package delivery",
                announcement="Alex with FedEx is at the front door: Package delivery.",
            ),
            transcript_lines=["Visitor: FedEx delivery."],
        )
        await plat.dispatch_live_transcript_update(
            session_id="sess-1",
            transcript_lines=["Visitor: FedEx delivery.", "Agent: Thank you!"],
            session_ended=True,
        )
        await plat.dispatch_clear_session_notification(session_id="sess-1")

        # Door open triggers callback + cooldown; closing keeps cooldown active
        await plat.set_door_open(True)
        assert door_opened_events == ["opened"]
        assert plat.is_door_blocking_triggers() is True
        await plat.set_door_open(False)
        assert plat.door_open is False
        assert plat.is_door_cooldown_active() is True
        await plat.stop()

        events = [body["event"] for _, _, body in posted]
        assert events == ["session_started", "visitor_summary", "session_ended", "session_cleared"]
        assert all(auth == "Bearer hook-secret" for _, auth, _ in posted)
        assert posted[1][2]["summary"] == "Alex / FedEx: Package delivery"

    asyncio.run(_run())


def test_ha_announce_supports_standard_tts_speak_and_blocks_cloud_tts() -> None:
    """HA_ANNOUNCE_SERVICE=tts.speak uses standard HA schema; cloud TTS and unsafe services fail closed."""
    called_services: list[tuple[str, dict[str, Any]]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.startswith("/api/services/"):
            called_services.append((req.url.path, json.loads(req.content.decode("utf-8"))))
        return httpx.Response(200, json=[])

    # Cloud TTS providers must still fail closed
    for bad_provider in ("tts.google_translate_en_com", "tts.openai_tts", "tts.edge_tts_say"):
        with pytest.raises(ValueError, match="forbidden"):
            HomeAssistantBridge(
                settings=Settings(
                    passive_mode=False,
                    ha_token=SecretStr("tok"),
                    ha_local_tts_providers=(bad_provider,),
                ),
                http_transport=httpx.MockTransport(_handler),
            )

    # Unsafe HA_ANNOUNCE_SERVICE values (cloud TTS bypass, lock domain, path traversal, dotless) fail closed
    for bad_service in (
        "tts.cloud_say",
        "tts.google_translate_say",
        "lock.unlock",
        "tts.speak/../../lock/unlock",
        "tts_speak",
    ):
        with pytest.raises(ValueError, match=r"Invalid|Disallowed|forbidden"):
            HomeAssistantBridge(
                settings=Settings(
                    passive_mode=False,
                    ha_token=SecretStr("tok"),
                    ha_announce_service=bad_service,
                ),
                http_transport=httpx.MockTransport(_handler),
            )

    # Generic local HA TTS provider (e.g. tts.piper) + standard tts.speak (case-normalized) works cleanly
    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            ha_token=SecretStr("tok"),
            ha_announce_service="TTS.SPEAK",
            ha_announce_media_player="media_player.living_room",
            ha_local_tts_providers=("tts.piper",),
            ha_signal_notify_service="",
        )
        ha = HomeAssistantBridge(settings=cfg, http_transport=httpx.MockTransport(_handler))
        ha.apply_state_snapshot(
            [
                {"entity_id": cfg.ha_enabled_entity, "state": "on"},
                {"entity_id": cfg.ha_zone_home_entity, "state": "2"},
            ]
        )
        await ha.dispatch_visitor_summary(
            session_id="sess-tts-speak",
            notification=OccupantNotification(
                visitor_name="Sam",
                affiliation="UPS",
                purpose="Parcel",
                announcement="Sam with UPS is at the front door.",
            ),
        )
        # set_door_open on HomeAssistantBridge arms cooldown and sets door_open
        await ha.set_door_open(True)
        assert ha.door_open is True
        assert ha.is_door_blocking_triggers() is True
        await ha.set_door_open(False)
        assert ha.door_open is False
        assert ha.is_door_cooldown_active() is True
        await ha.aclose()

        tts_calls = [p for path, p in called_services if path == "/api/services/tts/speak"]
        assert len(tts_calls) == 1
        assert tts_calls[0]["entity_id"] == "tts.piper"
        assert tts_calls[0]["media_player_entity_id"] == "media_player.living_room"
        assert "Sam with UPS" in tts_calls[0]["message"]

    asyncio.run(_run())


def test_openai_compat_backend_readyz_and_turn_omits_loom_headers() -> None:
    """INFERENCE_BACKEND=openai_compat sends standard WAV STT, clean LLM/TTS payloads, and fails closed."""
    seen_headers: list[dict[str, str]] = []
    seen_paths: list[str] = []
    stt_uploads: list[bytes] = []
    llm_bodies: list[dict[str, Any]] = []
    tts_bodies: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(req.headers))
        seen_paths.append(req.url.path)
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "generic-model"}]})
        if req.url.path == "/v1/audio/transcriptions":
            stt_uploads.append(req.content)
            return httpx.Response(200, json={"text": "Hello from generic STT."})
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            llm_bodies.append(body)
            if not body.get("stream"):
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "Person at door."}}]},
                )
            sse = (
                b'data: {"choices":[{"delta":{"content":"Hi there, how can I help?"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        if req.url.path == "/v1/audio/speech":
            tts_bodies.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, content=b"\x04\x00" * 480)
        return httpx.Response(404, json={"error": "not found"})

    async def _run() -> None:
        cfg = Settings(
            passive_mode=True,
            inference_backend="openai_compat",
            home_platform="standalone",
            # Verify trailing /v1 is stripped cleanly (never /v1/v1/...)
            stt_url="http://127.0.0.1:8000/v1",
            stt_model="faster-whisper",
            llm_url="http://127.0.0.1:8001/v1/",
            llm_model="llama-3.2",
            tts_url="http://127.0.0.1:8002",
            tts_model="kokoro",
            tts_voice="bm_george",
            # Ensure Loom-specific overrides do NOT leak into OpenAICompatEngine
            loom_tts_speed=1.35,
            loom_tts_pronunciations={"there": "/ðɛə/"},
            inference_api_key=SecretStr("local-key"),
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        transport = httpx.MockTransport(_handler)
        app = create_app(settings=cfg, http_transport=transport)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1",
            ) as client:
                r_ready = await client.get("/readyz")
                assert r_ready.status_code == 200
                body = r_ready.json()
                assert body["inference_backend"] == "openai_compat"
                assert body["home_platform"] == "standalone"
                assert body["openai_compat"]["models"]["tts"] == "kokoro"

                # OpenAPI 3.1 schema advertises all /v1/events/* endpoints and HTTPBearer security
                schema = (await client.get("/openapi.json")).json()
                for route in (
                    "/v1/events/ring",
                    "/v1/events/person",
                    "/v1/events/door",
                    "/v1/events/owner-action",
                ):
                    assert route in schema["paths"]
                assert "HTTPBearer" in schema.get("components", {}).get("securitySchemes", {})
        finally:
            await app.state.aec_pool.close()

        # HTML 200 from a misconfigured proxy must fail closed (/readyz == 503)
        html_app = create_app(
            settings=cfg,
            http_transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, text="<html>not json</html>")
            ),
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=html_app),
                base_url="http://127.0.0.1",
            ) as client:
                assert (await client.get("/readyz")).status_code == 503
        finally:
            await html_app.state.aec_pool.close()

        engine = OpenAICompatEngine(settings=cfg, http_transport=transport)
        assert engine.needs_vocoder_cushion is False
        ctx = LoomSessionContext(session_id="compat-1")
        await engine.prefill_session_context(ctx=ctx, snapshot_jpeg=None)
        assert ctx.loom_checkpoint == ""
        pcm_out: list[bytes] = []
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"\x02\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda c, _g: pcm_out.append(c),
        )
        await engine.aclose()
        assert res.visitor_transcript == "Hello from generic STT."
        assert res.assistant_reply == "Hi there, how can I help?"
        assert pcm_out
        assert not any(p.startswith("/v1/v1/") for p in seen_paths)
        assert not any("x-loom-session" in h for h in seen_headers)
        assert any(h.get("authorization") == "Bearer local-key" for h in seen_headers)
        # STT upload uses standard RIFF/WAVE container, not raw headerless PCM
        assert len(stt_uploads) == 1
        assert b'filename="turn.wav"' in stt_uploads[0]
        assert b"Content-Type: audio/wav" in stt_uploads[0]
        assert b"RIFF" in stt_uploads[0]
        assert b"WAVE" in stt_uploads[0]
        # LLM requests omit Loom-specific chat_template_kwargs
        assert llm_bodies
        assert all("chat_template_kwargs" not in b for b in llm_bodies)
        # TTS requests omit Loom speed & Kokoro inline IPA rewrites
        assert tts_bodies
        assert all("speed" not in b for b in tts_bodies)
        assert all("(/ðɛə/)" not in b["input"] for b in tts_bodies)

    asyncio.run(_run())


def test_http_event_api_auth_boundaries_triggers_and_standalone_errors() -> None:
    """Test EVENT_API_TOKEN enforcement, non-ASCII auth safety, NaN/inactive triggers, and webhook errors."""

    async def _run() -> None:
        # home_assistant alias normalizes cleanly to homeassistant
        assert Settings(home_platform="home_assistant").home_platform == "homeassistant"  # type: ignore[arg-type]

        # Empty FRIGATE_MQTT_HOST cleanly no-ops
        listener = FrigateMqttListener(
            settings=Settings(passive_mode=False, frigate_mqtt_host=""),
            on_event_payload=lambda _p: asyncio.sleep(0),
        )
        await listener.start()
        assert listener._client is None
        await listener.stop()

        # DoorbellTriggerFilter rejects NaN area/dwell and ignores unknown-track departure
        filt = DoorbellTriggerFilter(camera_name="front_doorbell", min_person_area=20000)
        assert (
            filt.evaluate_person_detected(
                event_id="nan-1",
                area=float("nan"),
                dwell_seconds=5.0,
                ai_enabled=True,
                door_open=False,
            )
            is None
        )
        assert (
            filt.evaluate_person_detected(
                event_id="nan-2",
                area=30000.0,
                dwell_seconds=float("nan"),
                ai_enabled=True,
                door_open=False,
            )
            is None
        )
        filt.active_person_ids.clear()
        filt.last_porch_empty_at = None
        filt.evaluate_person_departed(event_id="never-seen", source="webhook", now=100.0)
        assert filt.last_porch_empty_at is None

        # StandalonePlatform suppresses webhooks when ai_enabled=False or passive_mode=True and counts failures
        metrics = AgentMetrics(passive_mode=False)
        disabled_events: list[str] = []

        async def _on_disabled() -> None:
            disabled_events.append("disabled")

        fail_plat = StandalonePlatform(
            settings=Settings(
                passive_mode=False,
                home_platform="webhook",
                webhook_url="http://192.0.2.60:8080/hook",
            ),
            http_transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="boom")),
            metrics=metrics,
            on_ai_disabled=_on_disabled,
        )
        await fail_plat.dispatch_session_started(session_id="s-err", trigger_reason="test")
        assert metrics.ha_notify_failures_total.get("webhook", 0) == 1
        await fail_plat.set_ai_enabled(False)
        assert disabled_events == ["disabled"]
        # With ai_enabled=False, webhook dispatch must be a complete no-op (no new failure recorded)
        await fail_plat.dispatch_session_started(session_id="s-off", trigger_reason="test")
        assert metrics.ha_notify_failures_total.get("webhook", 0) == 1
        await fail_plat.stop()

        # When EVENT_API_TOKEN is set, even loopback must present the Bearer token,
        # and non-ASCII headers must return 403 (never HTTP 500 TypeError)
        cfg = Settings(
            passive_mode=True,
            event_api_token=SecretStr("evt-secret-123"),
        )
        app = create_app(settings=cfg)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 55555)),
                base_url="http://127.0.0.1",
            ) as local_client:
                # Loopback without token when EVENT_API_TOKEN is set -> 403 (no reverse-proxy bypass)
                assert (await local_client.post("/v1/events/ring", json={})).status_code == 403

                # Non-ASCII Bearer header (sent as raw latin-1 bytes on the wire) -> 403, not 500
                non_ascii = await local_client.post(
                    "/v1/events/ring",
                    json={},
                    headers=httpx.Headers([(b"authorization", b"Bearer caf\xe9")]),
                )
                assert non_ascii.status_code == 403

                # Empty reply_text on REPLY -> 422 validation error
                bad_reply = await local_client.post(
                    "/v1/events/owner-action",
                    json={"session_id": "s1", "action": "REPLY", "reply_text": "   "},
                    headers={"Authorization": "Bearer evt-secret-123"},
                )
                assert bad_reply.status_code == 422

                # Empty source -> 422 validation error
                bad_source = await local_client.post(
                    "/v1/events/ring",
                    json={"source": "   "},
                    headers={"Authorization": "Bearer evt-secret-123"},
                )
                assert bad_source.status_code == 422

                # Valid Bearer token passes auth on all 4 routes (503 due to passive_mode=True)
                auth_headers = {"Authorization": "Bearer evt-secret-123"}
                assert (
                    await local_client.post(
                        "/v1/events/ring", json={"source": "unifi"}, headers=auth_headers
                    )
                ).status_code == 503
                assert (
                    await local_client.post(
                        "/v1/events/person",
                        json={"state": "detected", "event_id": "p1"},
                        headers=auth_headers,
                    )
                ).status_code == 503
                assert (
                    await local_client.post(
                        "/v1/events/door", json={"open": True}, headers=auth_headers
                    )
                ).status_code == 503
                assert (
                    await local_client.post(
                        "/v1/events/owner-action",
                        json={"session_id": "s1", "action": "WAIT"},
                        headers=auth_headers,
                    )
                ).status_code == 503

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("192.0.2.99", 55555)),
                base_url="http://192.0.2.10",
            ) as remote_client:
                assert (await remote_client.post("/v1/events/ring", json={})).status_code == 403
                assert (
                    await remote_client.post(
                        "/v1/events/ring",
                        json={"source": "unifi"},
                        headers={"Authorization": "Bearer wrong-token"},
                    )
                ).status_code == 403
        finally:
            await app.state.aec_pool.close()

        # When EVENT_API_TOKEN is unset, loopback (including IPv4-mapped ::ffff:127.0.0.1) passes auth
        no_tok_app = create_app(settings=Settings(passive_mode=True))
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=no_tok_app, client=("::ffff:127.0.0.1", 55555)),
                base_url="http://127.0.0.1",
            ) as v6_local:
                assert (await v6_local.post("/v1/events/ring", json={})).status_code == 503
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=no_tok_app, client=("192.0.2.99", 55555)),
                base_url="http://192.0.2.10",
            ) as remote:
                assert (await remote.post("/v1/events/ring", json={})).status_code == 403
        finally:
            await no_tok_app.state.aec_pool.close()

    asyncio.run(_run())


def test_http_event_api_active_standalone_lifecycle() -> None:
    """Active standalone mode processes /v1/events/{ring,person,door,owner-action} end-to-end."""

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x04\x00" * 480)
        if req.url.path == "/v1/chat/completions":
            return httpx.Response(200, json={"choices": [{"message": {"content": "Person"}}]})
        if req.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0img")
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="openai_compat",
            frigate_mqtt_host="",
            stt_url="http://127.0.0.1:8000",
            llm_url="http://127.0.0.1:8001",
            tts_url="http://127.0.0.1:8002",
            door_activity_cooldown_seconds=30.0,
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        app = create_app(settings=cfg, http_transport=httpx.MockTransport(_handler))
        async with app.router.lifespan_context(app):
            orch = app.state.orchestrator
            plat = app.state.platform
            assert orch is not None
            assert plat is not None
            # Stub WebRTC peer & mic stream so active-mode HTTP lifecycle runs fully offline
            stop_mic = asyncio.Event()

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

            orch.go2rtc._webrtc_session_factory = _FakeRtcPeer

            async def _idle_mic():
                await stop_mic.wait()
                if False:
                    yield b""

            orch._mic_stream_factory = _idle_mic

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 55555)),
                base_url="http://127.0.0.1",
            ) as client:
                # 1. Keyed + TTL /v1/context/{key}: multiple producers never clobber, TTL auto-expires
                r_ctx1 = await client.put(
                    "/v1/context/delivery",
                    json={"note": "Expecting a plumber around 2 PM.", "ttl_seconds": 3600},
                )
                assert r_ctx1.status_code == 200
                assert r_ctx1.json()["detail"] == "context_updated"

                r_ctx2 = await client.put(
                    "/v1/context/ephemeral",
                    json={"note": "Temporary note.", "ttl_seconds": 0.05},
                )
                assert r_ctx2.status_code == 200

                r_ctx_bad = await client.put(
                    "/v1/context/bad key!",
                    json={"note": "Invalid key"},
                )
                assert r_ctx_bad.status_code == 422

                await asyncio.sleep(0.08)
                r_list = await client.get("/v1/context")
                assert r_list.status_code == 200
                entries = r_list.json()["entries"]
                assert "delivery" in entries
                assert "ephemeral" not in entries
                assert entries["delivery"]["ttl_remaining_seconds"] is not None

                # 2. Generic person detected starts session with combined runtime + event context
                r_person = await client.post(
                    "/v1/events/person",
                    json={
                        "state": "detected",
                        "event_id": "u-1",
                        "source": "unifi",
                        "context": "Camera notes: carrying a toolbox.",
                    },
                )
                assert r_person.status_code == 200
                body = r_person.json()
                assert body["ok"] is True
                sid = body["active_session_id"]
                assert sid is not None
                assert orch._active is not None
                assert (
                    "Expecting a plumber around 2 PM." in orch._active.context.environment_context
                )
                assert "Temporary note." not in orch._active.context.environment_context
                assert (
                    "Camera notes: carrying a toolbox." in orch._active.context.environment_context
                )

                r_del = await client.delete("/v1/context/delivery")
                assert r_del.status_code == 200
                assert r_del.json()["ok"] is True
                assert (await client.delete("/v1/context/delivery")).json()["ok"] is False

                # 2. Owner action with wrong session_id returns ok=False
                r_bad_owner = await client.post(
                    "/v1/events/owner-action",
                    json={"session_id": "wrong-sid", "action": "STOP"},
                )
                assert r_bad_owner.status_code == 200
                assert r_bad_owner.json()["ok"] is False

                # 3. Valid STOP ends active session
                r_stop = await client.post(
                    "/v1/events/owner-action",
                    json={"session_id": sid, "action": "STOP"},
                )
                assert r_stop.status_code == 200
                assert r_stop.json()["ok"] is True
                assert r_stop.json()["active_session_id"] is None

                # 4. Door open updates platform state + cooldown and blocks subsequent rings
                r_door_open = await client.post("/v1/events/door", json={"open": True})
                assert r_door_open.status_code == 200
                assert plat.door_open is True
                r_ring_blocked = await client.post(
                    "/v1/events/ring", json={"event_id": "btn-blocked"}
                )
                assert r_ring_blocked.status_code == 200
                assert r_ring_blocked.json()["ok"] is False

                r_door_close = await client.post("/v1/events/door", json={"open": False})
                assert r_door_close.status_code == 200
                assert plat.door_open is False
                assert plat.is_door_cooldown_active() is True
            stop_mic.set()

    asyncio.run(_run())


def test_tts_punctuation_collapse_ha_context_entity_and_urgent_standby() -> None:
    """Verify repeated punctuation collapses cleanly, HA_CONTEXT_ENTITY injects context, and urgent alerts skip small talk."""
    from home_voice_agent.loom_text import sanitize_tts_text

    assert sanitize_tts_text("No!!!") == "No!"
    assert sanitize_tts_text("No!!!!!!!!!!!!") == "No!"
    assert sanitize_tts_text("What???") == "What?"
    assert sanitize_tts_text("Really?!") == "Really!"
    assert sanitize_tts_text("Hold on...") == "Hold on."
    assert sanitize_tts_text("Hello!") == "Hello!"
    assert sanitize_tts_text("Thanks for stoppin' by, y'all!") == "Thanks for stoppin by, y'all!"
    assert sanitize_tts_text("‘cause folks’ boots") == "cause folks boots"

    # HA_CONTEXT_ENTITY appends dynamic state and clears on unavailable
    cfg = Settings(
        passive_mode=False,
        ha_token=SecretStr("tok"),
        ha_context_entity="input_text.doorbell_context",
        local_timezone="America/Chicago",
    )
    ha = HomeAssistantBridge(settings=cfg)
    ha.apply_state_snapshot(
        [{"entity_id": "input_text.doorbell_context", "state": "Baby is sleeping; keep it brief."}]
    )
    assert "Baby is sleeping; keep it brief." in ha.build_environment_context_note()
    ha.apply_state_snapshot([{"entity_id": "input_text.doorbell_context", "state": "unavailable"}])
    assert "Baby is sleeping" not in ha.build_environment_context_note()

    # urgent=True notify_occupants tool response uses urgent_standby mode instead of post_notify_smalltalk
    recorded_tool_messages: list[dict[str, Any]] = []

    def _urgent_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Emergency at the front door."})
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
            if not tool_msgs:
                sse = (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_u1","function":'
                    '{"name":"notify_occupants","arguments":'
                    + json.dumps(
                        json.dumps(
                            {
                                "visitor_name": "",
                                "affiliation": "",
                                "purpose": "Emergency",
                                "announcement": "Urgent alert at the front door.",
                                "urgent": True,
                            }
                        )
                    )
                    + "}}]}}]}\n\n"
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            recorded_tool_messages.extend(tool_msgs)
            sse2 = (
                b'data: {"choices":[{"delta":{"content":"The household has been urgently alerted."}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse2)
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x04\x00" * 480)
        return httpx.Response(200, json={})

    async def _run() -> None:
        engine = OpenAICompatEngine(
            settings=Settings(
                passive_mode=False,
                inference_backend="openai_compat",
                stt_url="http://127.0.0.1:8000",
                llm_url="http://127.0.0.1:8001",
                tts_url="http://127.0.0.1:8002",
            ),
            http_transport=httpx.MockTransport(_urgent_handler),
        )
        ctx = LoomSessionContext(session_id="urgent-1")
        await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"\x02\x00" * 1600,
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
        )
        await engine.aclose()
        assert recorded_tool_messages
        tool_payload = json.loads(recorded_tool_messages[0]["content"])
        assert tool_payload["mode"] == "urgent_standby"
        assert "do NOT make light small talk" in tool_payload["note"]

    asyncio.run(_run())


def test_dynamic_greeting_generates_at_startup_and_rotates_after_session_ends() -> None:
    """Greeting is generated dynamically at startup and rotated in the background when a session ends."""
    greetings = iter(
        [
            "Good afternoon, welcome! Who is stopping by today?",
            "Hello there, welcome to the residence! How can I help you?",
        ]
    )
    tts_inputs: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            if "Generate one brief, warm" in str(body["messages"][-1].get("content")):
                return httpx.Response(
                    200, json={"choices": [{"message": {"content": next(greetings)}}]}
                )
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "SCENE: Porch."}}]}
            )
        if req.url.path == "/v1/audio/speech":
            tts_inputs.append(json.loads(req.content.decode("utf-8"))["input"])
            return httpx.Response(200, content=b"\x04\x00" * 480)
        if req.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0img")
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="openai_compat",
            frigate_mqtt_host="",
            stt_url="http://127.0.0.1:8000",
            llm_url="http://127.0.0.1:8001",
            tts_url="http://127.0.0.1:8002",
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        app = create_app(settings=cfg, http_transport=httpx.MockTransport(_handler))
        async with app.router.lifespan_context(app):
            orch = app.state.orchestrator
            assert orch is not None
            for _ in range(30):
                if orch._cached_greeting_text:
                    break
                await asyncio.sleep(0.02)
            assert (
                orch._cached_greeting_text == "Good afternoon, welcome! Who is stopping by today?"
            )

            stop_mic = asyncio.Event()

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

            orch.go2rtc._webrtc_session_factory = _FakeRtcPeer

            async def _idle_mic():
                await stop_mic.wait()
                if False:
                    yield b""

            orch._mic_stream_factory = _idle_mic

            assert await orch.handle_button_press(event_id="ring-rotate-1") is True
            await orch.stop_active_session(reason="concierge_concluded")
            for _ in range(30):
                if (
                    orch._cached_greeting_text
                    == "Hello there, welcome to the residence! How can I help you?"
                ):
                    break
                await asyncio.sleep(0.02)
            assert (
                orch._cached_greeting_text
                == "Hello there, welcome to the residence! How can I help you?"
            )
            assert len(tts_inputs) == 2
            stop_mic.set()

    asyncio.run(_run())


def test_live_vision_greeting_uses_snapshot_and_guards_against_hallucinated_compliments() -> None:
    """LIVE_VISION_GREETING=true streams live vision greeting and passes person_detected guardrails."""
    seen_prompts: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        if req.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0porch")
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            content = body["messages"][-1]["content"]
            if isinstance(content, list):
                seen_prompts.append(str(content[0].get("text") or ""))
            else:
                seen_prompts.append(str(content))
            sse = (
                b'data: {"choices":[{"delta":{"content":"Howdy! Welcome to the porch, who is stoppin by?"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x04\x00" * 480)
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="openai_compat",
            frigate_mqtt_host="",
            live_vision_greeting=True,
            snapshot_settle_delay_seconds=0.0,
            stt_url="http://127.0.0.1:8000",
            llm_url="http://127.0.0.1:8001",
            tts_url="http://127.0.0.1:8002",
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        app = create_app(settings=cfg, http_transport=httpx.MockTransport(_handler))
        async with app.router.lifespan_context(app):
            orch = app.state.orchestrator
            assert orch is not None
            assert orch._cached_greeting_pcm24k == b""

            stop_mic = asyncio.Event()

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

            orch.go2rtc._webrtc_session_factory = _FakeRtcPeer

            async def _idle_mic():
                await stop_mic.wait()
                if False:
                    yield b""

            orch._mic_stream_factory = _idle_mic

            # 1. Person detection trigger -> visual compliment + multi-person prompt guidance
            assert await orch.handle_person_detected(event_id="p-vis-1", source="unifi") is True
            assert orch._active is not None
            assert orch._active.turn_task is not None
            await orch._active.turn_task
            assert seen_prompts
            assert "multiple people" in seen_prompts[-1]
            await orch.stop_active_session(reason="done")

            # 2. Button press with NO active person detected -> explicit anti-hallucination prompt
            orch.trigger_filter.active_person_ids.clear()
            assert await orch.handle_button_press(event_id="btn-no-person") is True
            assert orch._active is not None
            assert orch._active.turn_task is not None
            await orch._active.turn_task
            assert "Do NOT invent or hallucinate" in seen_prompts[-1]
            await orch.stop_active_session(reason="done")
            stop_mic.set()

    asyncio.run(_run())
