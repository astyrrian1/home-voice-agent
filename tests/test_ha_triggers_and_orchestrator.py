from __future__ import annotations

import asyncio
import json
import math
import struct
import sys
import time
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from home_voice_agent.aec import WebRtcApmClient
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.ha_ws import HA_WS_MAX_MESSAGE_BYTES, HomeAssistantBridge
from home_voice_agent.loom_engine import LoomConversationEngine, OccupantNotification
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.settings import Settings
from home_voice_agent.triggers import DoorbellTriggerFilter, extract_onvif_visitor_press

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def _voice_pcm16_16k(duration_ms: int = 400) -> bytes:
    count = 16000 * duration_ms // 1000
    return b"".join(
        struct.pack("<h", round(6500 * math.sin(2.0 * math.pi * 880.0 * idx / 16000)))
        for idx in range(count)
    )


def test_trigger_filter_gates_frigate_person_dwell_area_door_open_and_within_latch_buttons() -> (
    None
):
    filt = DoorbellTriggerFilter(
        camera_name="front_doorbell",
        min_person_area=20000,
        min_dwell_seconds=2.5,
        cooldown_seconds=30.0,
    )

    # 1. Disabled toggle or already-open front door -> strictly ignored
    ev_valid = {
        "type": "update",
        "after": {
            "id": "frig-1",
            "camera": "front_doorbell",
            "label": "person",
            "area": 32000,
            "start_time": 100.0,
            "snapshot_time": 103.5,
        },
    }
    assert (
        filt.evaluate_frigate_event(ev_valid, ai_enabled=False, door_open=False, now=103.5) is None
    )
    ev_door_open = {**ev_valid, "after": {**ev_valid["after"], "id": "frig-open"}}  # type: ignore[dict-item]
    assert (
        filt.evaluate_frigate_event(ev_door_open, ai_enabled=True, door_open=True, now=103.5)
        is None
    )
    # Track observed while door was open remains suppressed even after door closes
    assert (
        filt.evaluate_frigate_event(ev_door_open, ai_enabled=True, door_open=False, now=104.0)
        is None
    )

    # 2. Too small or insufficient dwell -> ignored
    ev_small = {
        "type": "update",
        "after": {
            "id": "frig-small",
            "camera": "front_doorbell",
            "label": "person",
            "area": 9000,
            "start_time": 100.0,
            "snapshot_time": 104.0,
        },
    }
    assert (
        filt.evaluate_frigate_event(ev_small, ai_enabled=True, door_open=False, now=104.0) is None
    )

    # 3. Qualified person -> accepted once, duplicate event_id and cooldown rejected
    decision = filt.evaluate_frigate_event(ev_valid, ai_enabled=True, door_open=False, now=103.5)
    assert decision is not None
    assert decision.kind == "start_session"
    assert (
        filt.evaluate_frigate_event(ev_valid, ai_enabled=True, door_open=False, now=104.0) is None
    )

    # 4. Distinct physical button presses within a 15s latch emit distinct button triggers
    b1 = filt.evaluate_button_press(event_id="onvif:press-1", ai_enabled=True, now=105.0)
    b1_dup = filt.evaluate_button_press(event_id="onvif:press-1", ai_enabled=True, now=105.1)
    b2 = filt.evaluate_button_press(event_id="onvif:press-2", ai_enabled=True, now=108.0)
    assert b1 is not None
    assert b1.kind == "button_pressed"
    assert b1_dup is None
    assert b2 is not None
    assert b2.kind == "button_pressed"
    assert (
        extract_onvif_visitor_press("tns1:RuleEngine/MyRuleDetector/Visitor", {"State": "true"})
        is True
    )
    assert (
        extract_onvif_visitor_press(
            "tns1:RuleEngine/CellMotionDetector/Motion", {"IsMotion": "true"}
        )
        is False
    )


def test_ha_bridge_enforces_local_only_tts_providers_and_bounds_stalled_notifications() -> None:
    dispatched: list[tuple[str, dict[str, object]]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/services/notify/notify":
            # Simulate a stalled mobile notify endpoint (>1.5s) -> must time out cleanly without raising
            await asyncio.sleep(0.35)
            return httpx.Response(200, json=[])
        body = json.loads(request.content.decode("utf-8"))
        dispatched.append((request.url.path, body))
        return httpx.Response(200, json=[])

    async def _run() -> None:
        # Reject cloud TTS providers structurally
        bad_cfg = Settings(
            passive_mode=False,
            ha_token=SecretStr("ha-local-token"),
            ha_local_tts_providers=("tts.halo_qwen3_aiden", "tts.cloud_say"),
        )
        with pytest.raises(ValueError, match="only local HA"):
            HomeAssistantBridge(settings=bad_cfg)

        cfg = Settings(
            passive_mode=False,
            ha_token=SecretStr("ha-local-token"),
            ha_notify_timeout_seconds=0.12,
            ha_announce_service="house_communications.speak",
        )
        ha = HomeAssistantBridge(
            settings=cfg,
            http_transport=httpx.MockTransport(handler),
        )
        ha.apply_state_snapshot(
            [
                {"entity_id": cfg.ha_enabled_entity, "state": "on"},
                {"entity_id": cfg.ha_door_sensor_entity, "state": "off"},
                {"entity_id": cfg.ha_zone_home_entity, "state": "2"},
            ]
        )
        assert ha.ai_enabled is True
        assert ha.door_open is False
        assert ha.occupants_home_count == 2

        t0 = time.perf_counter()
        await ha.dispatch_visitor_summary(
            session_id="sess-9",
            notification=OccupantNotification(
                visitor_name="Jamie",
                affiliation="UPS",
                purpose="Signature required parcel",
                announcement="Jamie with UPS is at the front door with a parcel.",
            ),
        )
        elapsed = time.perf_counter() - t0
        # Stalled mobile notify timed out at ~0.12s while Signal and house_communications.speak succeeded!
        assert elapsed < 0.30
        paths = [p for p, _ in dispatched]
        assert "/api/services/notify/signal" in paths
        assert "/api/services/house_communications/speak" in paths
        speak_body = next(
            b for p, b in dispatched if p == "/api/services/house_communications/speak"
        )
        assert speak_body["providers"] == ["tts.halo_piper_lessac", "tts.halo_qwen3_aiden"]
        assert HA_WS_MAX_MESSAGE_BYTES >= 16 * 1024 * 1024

    asyncio.run(_run())


def test_ha_bridge_hydrates_only_tracked_entities_via_rest_without_5mb_get_states() -> None:
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path.endswith("/input_boolean.front_door_doorbell_ai_enabled"):
            return httpx.Response(
                200,
                json={"entity_id": "input_boolean.front_door_doorbell_ai_enabled", "state": "on"},
            )
        if request.url.path.endswith("/binary_sensor.front_door_contact"):
            return httpx.Response(
                200, json={"entity_id": "binary_sensor.front_door_contact", "state": "on"}
            )
        if request.url.path.endswith("/zone.home"):
            return httpx.Response(200, json={"entity_id": "zone.home", "state": "1"})
        return httpx.Response(404, json={})

    async def _run() -> None:
        cfg = Settings(passive_mode=False, ha_token=SecretStr("ha-local-token"))
        ha = HomeAssistantBridge(settings=cfg, http_transport=httpx.MockTransport(handler))
        await ha.hydrate_tracked_states()
        assert ha.ai_enabled is True
        assert ha.door_open is True
        assert ha.occupants_home_count == 1
        assert requested_paths == [
            "/api/states/input_boolean.front_door_doorbell_ai_enabled",
            "/api/states/binary_sensor.front_door_contact",
            "/api/states/zone.home",
            "/api/states/sun.sun",
            "/api/states/input_text.house_voice_announce_player",
            "/api/config",
        ]
        await ha.aclose()

    asyncio.run(_run())


def test_orchestrator_disabled_zero_side_effects_and_full_session_with_door_open_shutdown() -> None:
    calls: list[str] = []
    stream_srcs: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/api/streams" and request.method == "POST":
            stream_srcs.append(request.url.params.get("src", ""))
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/api/streams" and request.method == "GET":
            return httpx.Response(200, json={})
        if request.url.path == "/api/frame.jpeg" or request.url.path.startswith(
            "/api/camera_proxy/"
        ):
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0porch")
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x08\x00" * 1920)
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "Hi, I am Sam delivering flowers."})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            if not body.get("stream"):
                return httpx.Response(
                    200,
                    headers={"x-loom-checkpoint": "ckpt-1"},
                    json={"choices": [{"message": {"content": "Person holding bouquet."}}]},
                )
            sse = (
                'data: {"choices":[{"delta":{"content":"Thank you Sam, please set the flowers by the door."}}]}\n\n'
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"notify_occupants","arguments":'
                + json.dumps(
                    json.dumps(
                        {
                            "visitor_name": "Sam",
                            "affiliation": "Florist",
                            "purpose": "Flower delivery",
                            "announcement": "Sam is at the front door delivering flowers.",
                        }
                    )
                )
                + "}}]}}]}\n\n"
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        if request.url.path.startswith("/api/services/"):
            return httpx.Response(200, json=[])
        raise AssertionError(f"Unhandled request: {request.method} {request.url}")

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("ha-local-token"),
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
            end_silence_ms=470,
            snapshot_settle_delay_seconds=0.0,
        )
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        # 1. Start with toggle OFF -> trigger must produce ZERO external calls or sessions
        ha.apply_state_snapshot(
            [
                {"entity_id": cfg.ha_enabled_entity, "state": "off"},
                {"entity_id": cfg.ha_door_sensor_entity, "state": "off"},
                {"entity_id": cfg.ha_zone_home_entity, "state": "1"},
            ]
        )

        closed_peers: list[str] = []

        class _FakeRtcPeer:
            def __init__(self, *, session_id: str, **_kw: object) -> None:
                self.session_id = session_id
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
                closed_peers.append(self.session_id)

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

        mic_queue: asyncio.Queue[bytes | None] = asyncio.Queue()

        async def _fake_mic_iter():
            while True:
                item = await mic_queue.get()
                if item is None:
                    return
                yield item

        orchestrator = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
            aec_factory=lambda: WebRtcApmClient(
                command=cfg.aec_worker_command,
                stream_delay_ms=0,
                require_native_engine=True,
            ),
            mic_stream_factory=_fake_mic_iter,
        )

        started_off = await orchestrator.handle_button_press(event_id="onvif:off-test")
        assert started_off is False
        assert calls == []

        # 2. Turn toggle ON and warm greeting cache -> start session, inject visitor speech, then open front door
        ha.apply_state_snapshot([{"entity_id": cfg.ha_enabled_entity, "state": "on"}])
        await orchestrator.warm_greeting_cache()
        calls.clear()

        started_on = await orchestrator.handle_button_press(event_id="onvif:ring-1")
        assert started_on is True
        assert orchestrator.active_session_id is not None

        # Feed 240 ms of visitor speech (6 x 40ms) + 680 ms silence (17 x 40ms)
        speech_chunk = _voice_pcm16_16k(40)
        silence_chunk = b"\x00\x00" * (16000 * 40 // 1000)
        await asyncio.sleep(0.05)
        orchestrator.mark_greeting_playback_finished_for_test()
        for _ in range(6):
            await mic_queue.put(speech_chunk)
        for _ in range(17):
            await mic_queue.put(silence_chunk)

        # Allow turn & notification to complete
        for _ in range(30):
            if "POST /api/services/tts/speak" in calls:
                break
            await asyncio.sleep(0.02)

        assert "POST /api/services/tts/speak" in calls
        assert "POST /api/services/notify/signal" in calls

        # 3. Front door opens -> session must shut down and release go2rtc talk stream within <=2.0s!
        t_open = time.perf_counter()
        await mic_queue.put(None)
        await orchestrator.handle_door_opened()
        shutdown_sec = time.perf_counter() - t_open
        assert shutdown_sec <= 2.0
        assert orchestrator.active_session_id is None
        assert len(closed_peers) == 1
        await go2rtc.aclose()
        await loom.aclose()
        await ha.aclose()

    asyncio.run(_run())
