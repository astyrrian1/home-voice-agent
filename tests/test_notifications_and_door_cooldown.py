from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from home_voice_agent.aec import WebRtcApmClient
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import (
    LoomConversationEngine,
    OccupantNotification,
)
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


class _FakeRtcPeer:
    def __init__(self, **_kw: Any) -> None:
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


class _FastAec(WebRtcApmClient):
    """Subclass keeping settings.aec_stream_delay_ms > 0 while running dev worker fast in tests."""

    def __init__(self, command: str) -> None:
        super().__init__(command=command, stream_delay_ms=0, require_native_engine=True)


def test_session_start_notification_uses_clean_copy_attaches_snapshot_and_auto_clears_silent_session() -> (
    None
):
    posted_notifications: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/services/notify/mobile_app_primary_phone":
            posted_notifications.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json=[])
        if req.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0snap")
        if req.url.path == "/v1/chat/completions":
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "SCENE: Porch view."}}]}
            )
        return httpx.Response(200, json=[])

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("tok"),
            aec_stream_delay_ms=120,
            output_silence_preroll_seconds=0.0,
            output_burst_preroll_frames=0,
            post_playback_echo_tail_ms=0,
            snapshot_settle_delay_seconds=0.0,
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
        mic_q: asyncio.Queue[bytes | None] = asyncio.Queue()

        async def _mic():
            while True:
                item = await mic_q.get()
                if item is None:
                    return
                yield item

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
            aec_factory=lambda: _FastAec(cfg.aec_worker_command),
            mic_stream_factory=_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480

        try:
            started = await orch.handle_frigate_event(
                {
                    "type": "update",
                    "after": {
                        "id": "frig-silent-1",
                        "camera": cfg.frigate_camera_name,
                        "label": "person",
                        "area": 30000,
                        "start_time": 100.0,
                        "snapshot_time": 103.5,
                    },
                }
            )
            assert started is True
            sid = orch.active_session_id
            assert sid is not None
            await asyncio.sleep(0.05)

            assert len(posted_notifications) == 1
            start_notif = posted_notifications[0]
            assert start_notif["title"] == "Front Door — Visitor at Door"
            assert start_notif["message"] == "Someone is at the front door. Greeting them now."
            assert "frigate_qualified_person" not in json.dumps(start_notif)
            assert "Tap below to steer" not in json.dumps(start_notif)
            assert (
                start_notif["data"]["image"] == "/api/camera_proxy/camera.front_doorbell_mainstream"
            )
            assert start_notif["data"]["tag"] == f"doorbell_ai_{sid}"
            assert len(start_notif["data"]["actions"]) >= 3

            # Silent departure -> notification must be cleared automatically!
            await orch.handle_frigate_event(
                {
                    "type": "end",
                    "after": {
                        "id": "frig-silent-1",
                        "camera": cfg.frigate_camera_name,
                        "label": "person",
                    },
                }
            )
            await asyncio.sleep(0.05)
            assert orch.active_session_id is None
            assert len(posted_notifications) == 2
            clear_notif = posted_notifications[1]
            assert clear_notif["message"] == "clear_notification"
            assert clear_notif["data"]["tag"] == f"doorbell_ai_{sid}"
        finally:
            await mic_q.put(None)
            await go2rtc.aclose()
            await loom.aclose()
            await ha.aclose()

    asyncio.run(_run())


def test_button_ring_copy_and_non_silent_end_strips_dead_actions_without_clearing_summary() -> None:
    posted_notifications: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/services/notify/mobile_app_primary_phone":
            posted_notifications.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json=[])
        if req.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0snap")
        if req.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x02\x00" * 480)
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            if not body.get("stream"):
                return httpx.Response(
                    200, json={"choices": [{"message": {"content": "SCENE: Porch view."}}]}
                )
            sse = (
                b'data: {"choices":[{"delta":{"content":"No problem, have a good morning!"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)
        return httpx.Response(200, json=[])

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("tok"),
            aec_stream_delay_ms=120,
            output_silence_preroll_seconds=0.0,
            output_burst_preroll_frames=0,
            post_playback_echo_tail_ms=0,
            snapshot_settle_delay_seconds=0.0,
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
        mic_q: asyncio.Queue[bytes | None] = asyncio.Queue()

        async def _mic():
            while True:
                item = await mic_q.get()
                if item is None:
                    return
                yield item

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
            aec_factory=lambda: _FastAec(cfg.aec_worker_command),
            mic_stream_factory=_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480

        try:
            # Part A: Session with notify_occupants summary keeps summary on close & strips dead buttons
            assert await orch.handle_button_press(event_id="ha_button:ring-1") is True
            sid1 = orch.active_session_id
            assert sid1 is not None
            await asyncio.sleep(0.05)

            assert posted_notifications[0]["title"] == "Front Door — Doorbell Rang"
            assert (
                posted_notifications[0]["message"]
                == "Someone rang the doorbell. Greeting them now."
            )
            assert "physical_button_edge" not in json.dumps(posted_notifications[0])
            assert (
                posted_notifications[0]["data"]["image"]
                == "/api/camera_proxy/camera.front_doorbell_mainstream"
            )

            assert orch._active is not None
            orch._dispatch_notification_once(
                orch._active,
                OccupantNotification(
                    visitor_name="Jamie",
                    affiliation="UPS",
                    purpose="Signature required parcel",
                    announcement="Jamie with UPS is at the front door.",
                ),
            )
            await asyncio.sleep(0.05)
            assert posted_notifications[1]["title"] == "Front Door Concierge"
            assert posted_notifications[1]["message"] == "Jamie / UPS: Signature required parcel"
            assert (
                posted_notifications[1]["data"]["image"]
                == "/api/camera_proxy/camera.front_doorbell_mainstream"
            )

            await orch.stop_active_session(reason="concierge_concluded")
            await asyncio.sleep(0.05)
            assert len(posted_notifications) == 4
            ended_by_tag = {n["data"]["tag"]: n for n in posted_notifications[2:]}
            assert set(ended_by_tag) == {
                f"doorbell_ai_{sid1}",
                f"doorbell_ai_{sid1}_notify",
            }
            for tag_name, ended_card in ended_by_tag.items():
                assert ended_card["title"] == "Front Door Concierge (Ended)", tag_name
                assert ended_card["message"] == "Jamie / UPS: Signature required parcel", tag_name
                assert ended_card["data"]["alert_once"] is True, tag_name
                assert ended_card["data"]["actions"] == [], tag_name
                assert (
                    ended_card["data"]["image"]
                    == "/api/camera_proxy/camera.front_doorbell_mainstream"
                ), tag_name

            # Part B: Visitor speaks briefly without notify_occupants -> ends cleanly with transcript, no stuck "Greeting them now"
            posted_notifications.clear()
            assert await orch.handle_button_press(event_id="ha_button:ring-2") is True
            sid2 = orch.active_session_id
            assert sid2 is not None
            assert orch._active is not None
            gen = orch._active.barge_in.begin_assistant_turn(echo_active=False)
            await orch._execute_turn(orch._active, b"", gen, override_text="Sorry, wrong house!")
            await orch.stop_active_session(reason="concierge_concluded")
            await asyncio.sleep(0.05)
            assert posted_notifications[-1]["title"] == "Front Door Concierge (Ended)"
            assert "Visitor: Sorry, wrong house!" in posted_notifications[-1]["message"]
            assert posted_notifications[-1]["data"]["actions"] == []
        finally:
            await mic_q.put(None)
            await go2rtc.aclose()
            await loom.aclose()
            await ha.aclose()

    asyncio.run(_run())


def test_door_open_and_one_minute_cooldown_block_triggers_and_suppress_lingering_frigate_tracks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_clock = [1000.0]
    monkeypatch.setattr("home_voice_agent.ha_ws.time.monotonic", lambda: fake_clock[0])
    monkeypatch.setattr("home_voice_agent.orchestrator.time.monotonic", lambda: fake_clock[0])
    monkeypatch.setattr("home_voice_agent.triggers.time.monotonic", lambda: fake_clock[0])

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0snap")
        if req.url.path == "/v1/chat/completions":
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "SCENE: Porch."}}]}
            )
        return httpx.Response(200, json=[])

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("tok"),
            aec_stream_delay_ms=0,
            door_activity_cooldown_seconds=60.0,
            snapshot_settle_delay_seconds=0.0,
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
        mic_q: asyncio.Queue[bytes | None] = asyncio.Queue()

        async def _mic():
            while True:
                item = await mic_q.get()
                if item is None:
                    return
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
            mic_stream_factory=_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480

        try:
            # 1. Door opens at t=1000 and stays open for 95 seconds -> NEVER triggers even >60s while still open!
            await ha._handle_ws_event(
                {
                    "variables": {
                        "trigger": {
                            "entity_id": cfg.ha_door_sensor_entity,
                            "from_state": {"state": "off"},
                            "to_state": {"state": "on"},
                        }
                    }
                }
            )
            fake_clock[0] = 1095.0
            assert ha.door_open is True
            assert ha.is_door_blocking_triggers() is True
            assert await orch.handle_button_press(event_id="btn-while-open") is False
            assert (
                await orch.handle_frigate_event(
                    {
                        "type": "update",
                        "after": {
                            "id": "frig-resident-1",
                            "camera": cfg.frigate_camera_name,
                            "label": "person",
                            "area": 34000,
                            "start_time": 1091.0,
                            "snapshot_time": 1095.0,
                        },
                    }
                )
                is False
            )

            # 2. Door closes at t=1100 -> 60s cooldown begins! Reproduces 08:07 morning trigger (+3.4s after close)
            fake_clock[0] = 1100.0
            await ha._handle_ws_event(
                {
                    "variables": {
                        "trigger": {
                            "entity_id": cfg.ha_door_sensor_entity,
                            "from_state": {"state": "on"},
                            "to_state": {"state": "off"},
                        }
                    }
                }
            )
            assert ha.door_open is False

            # +3.4s after door close: new Frigate track for resident stepping onto porch -> BLOCKED & track suppressed!
            fake_clock[0] = 1103.4
            assert ha.is_door_blocking_triggers() is True
            assert (
                await orch.handle_frigate_event(
                    {
                        "type": "update",
                        "after": {
                            "id": "frig-resident-2",
                            "camera": cfg.frigate_camera_name,
                            "label": "person",
                            "area": 34000,
                            "start_time": 1100.5,
                            "snapshot_time": 1103.4,
                        },
                    }
                )
                is False
            )
            # +59.5s after door close: button press & Frigate still blocked inside 1-minute cooldown
            fake_clock[0] = 1159.5
            assert ha.is_door_blocking_triggers() is True
            assert await orch.handle_button_press(event_id="btn-in-cooldown") is False

            # 3. At +62.0s (cooldown expired): lingering resident track frig-resident-2 MUST NOT suddenly fire!
            fake_clock[0] = 1162.0
            assert ha.is_door_blocking_triggers() is False
            assert (
                await orch.handle_frigate_event(
                    {
                        "type": "update",
                        "after": {
                            "id": "frig-resident-2",
                            "camera": cfg.frigate_camera_name,
                            "label": "person",
                            "area": 34000,
                            "start_time": 1100.5,
                            "snapshot_time": 1162.0,
                        },
                    }
                )
                is False
            )

            # 4. Brand-new visitor arriving AFTER the 60s cooldown succeeds normally!
            assert (
                await orch.handle_frigate_event(
                    {
                        "type": "update",
                        "after": {
                            "id": "frig-new-visitor",
                            "camera": cfg.frigate_camera_name,
                            "label": "person",
                            "area": 32000,
                            "start_time": 1160.5,
                            "snapshot_time": 1164.0,
                        },
                    }
                )
                is True
            )
            assert orch.active_session_id is not None
            await orch.stop_active_session(reason="test_done")
        finally:
            await mic_q.put(None)
            await go2rtc.aclose()
            await loom.aclose()
            await ha.aclose()

    asyncio.run(_run())


def test_startup_hydration_seeds_door_cooldown_from_recent_last_changed_and_go2rtc_caps_snapshot_width() -> (
    None
):
    recent_close_iso = (datetime.now(UTC) - timedelta(seconds=18)).isoformat()
    seen_frame_queries: list[dict[str, str]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/input_boolean.front_door_doorbell_ai_enabled"):
            return httpx.Response(
                200,
                json={"entity_id": "input_boolean.front_door_doorbell_ai_enabled", "state": "on"},
            )
        if req.url.path.endswith("/binary_sensor.front_door_contact"):
            return httpx.Response(
                200,
                json={
                    "entity_id": "binary_sensor.front_door_contact",
                    "state": "off",
                    "last_changed": recent_close_iso,
                },
            )
        if req.url.path == "/api/frame.jpeg":
            seen_frame_queries.append(dict(req.url.params))
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0resized")
        return httpx.Response(404, json={})

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            ha_token=SecretStr("tok"),
            door_activity_cooldown_seconds=60.0,
            snapshot_max_width=1024,
        )
        transport = httpx.MockTransport(_handler)
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        await ha.hydrate_tracked_states()
        assert ha.door_open is False
        assert ha.is_door_blocking_triggers() is True
        assert 30.0 <= ha.door_cooldown_remaining_seconds() <= 60.0

        go2rtc = Go2RtcBridge(
            go2rtc_base_url=cfg.go2rtc_base_url,
            rtsp_url=cfg.go2rtc_rtsp_url,
            talk_stream=cfg.go2rtc_talk_stream,
            snapshot_max_width=cfg.snapshot_max_width,
            passive_mode=False,
            http_transport=transport,
        )
        snap = await go2rtc.fetch_snapshot_jpeg()
        assert snap == b"\xff\xd8\xff\xe0resized"
        assert seen_frame_queries == [{"src": "front_doorbell", "width": "1024"}]

        # Out-of-order HTTP completion guard: delayed start push must NEVER land after clear_notification!
        ordered_payloads: list[dict[str, Any]] = []

        async def _slow_notify_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            if body.get("message") != "clear_notification":
                await asyncio.sleep(0.12)
            ordered_payloads.append(body)
            return httpx.Response(200, json=[])

        ha_race = HomeAssistantBridge(
            settings=cfg,
            http_transport=httpx.MockTransport(_slow_notify_handler),
        )
        ha_race.apply_state_snapshot([{"entity_id": cfg.ha_enabled_entity, "state": "on"}])
        t_start = asyncio.create_task(
            ha_race.dispatch_session_started(
                session_id="door-race-1",
                trigger_reason="frigate_qualified_person",
            )
        )
        await asyncio.sleep(0.02)
        t_clear = asyncio.create_task(
            ha_race.dispatch_clear_session_notification(session_id="door-race-1")
        )
        await asyncio.gather(t_start, t_clear)
        assert ordered_payloads[-1]["message"] == "clear_notification"

        await ha_race.aclose()
        await go2rtc.aclose()
        await ha.aclose()

    asyncio.run(_run())


def test_door_sensor_unavailable_flap_does_not_trigger_cooldown_on_hydration_or_ws() -> None:
    now_utc = datetime.now(UTC)
    flap_close_iso = (now_utc - timedelta(seconds=15)).isoformat()
    real_open_iso = (now_utc - timedelta(seconds=25)).isoformat()
    real_close_iso = (now_utc - timedelta(seconds=18)).isoformat()

    def _flap_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/input_boolean.front_door_doorbell_ai_enabled"):
            return httpx.Response(
                200,
                json={"entity_id": "input_boolean.front_door_doorbell_ai_enabled", "state": "on"},
            )
        if req.url.path.endswith("/binary_sensor.front_door_contact"):
            return httpx.Response(
                200,
                json={
                    "entity_id": "binary_sensor.front_door_contact",
                    "state": "off",
                    "last_changed": flap_close_iso,
                },
            )
        if "/api/history/period/" in req.url.path:
            # Exact door contact sensor flap: off -> unavailable -> off -> unavailable -> off
            return httpx.Response(
                200,
                json=[
                    [
                        {
                            "state": "off",
                            "last_changed": (now_utc - timedelta(hours=2)).isoformat(),
                        },
                        {
                            "state": "unavailable",
                            "last_changed": (now_utc - timedelta(seconds=28)).isoformat(),
                        },
                        {
                            "state": "off",
                            "last_changed": (now_utc - timedelta(seconds=17)).isoformat(),
                        },
                        {
                            "state": "unavailable",
                            "last_changed": (now_utc - timedelta(seconds=16)).isoformat(),
                        },
                        {"state": "off", "last_changed": flap_close_iso},
                    ]
                ],
            )
        return httpx.Response(404, json={})

    def _real_close_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/input_boolean.front_door_doorbell_ai_enabled"):
            return httpx.Response(
                200,
                json={"entity_id": "input_boolean.front_door_doorbell_ai_enabled", "state": "on"},
            )
        if req.url.path.endswith("/binary_sensor.front_door_contact"):
            return httpx.Response(
                200,
                json={
                    "entity_id": "binary_sensor.front_door_contact",
                    "state": "off",
                    "last_changed": flap_close_iso,
                },
            )
        if "/api/history/period/" in req.url.path:
            # Real door open -> close followed by an unavailable flap
            return httpx.Response(
                200,
                json=[
                    [
                        {
                            "state": "off",
                            "last_changed": (now_utc - timedelta(hours=1)).isoformat(),
                        },
                        {"state": "on", "last_changed": real_open_iso},
                        {"state": "off", "last_changed": real_close_iso},
                        {
                            "state": "unavailable",
                            "last_changed": (now_utc - timedelta(seconds=16)).isoformat(),
                        },
                        {"state": "off", "last_changed": flap_close_iso},
                    ]
                ],
            )
        return httpx.Response(404, json={})

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            ha_token=SecretStr("tok"),
            door_activity_cooldown_seconds=60.0,
        )

        # 1. Pure unavailable <-> off flap during startup hydration MUST NOT seed cooldown
        ha_flap = HomeAssistantBridge(
            settings=cfg,
            http_transport=httpx.MockTransport(_flap_handler),
        )
        await ha_flap.hydrate_tracked_states()
        assert ha_flap.door_open is False
        assert ha_flap.is_door_blocking_triggers() is False
        assert ha_flap.door_cooldown_remaining_seconds() == 0.0

        # 2. Live WebSocket unavailable / unknown flaps MUST NOT seed cooldown
        ha_flap._apply_entity_transition(
            entity_id=cfg.ha_door_sensor_entity,
            old_val="off",
            new_val="unavailable",
        )
        ha_flap._apply_entity_transition(
            entity_id=cfg.ha_door_sensor_entity,
            old_val="unavailable",
            new_val="off",
        )
        ha_flap._apply_entity_transition(
            entity_id=cfg.ha_door_sensor_entity,
            old_val="off",
            new_val="unknown",
        )
        ha_flap._apply_entity_transition(
            entity_id=cfg.ha_door_sensor_entity,
            old_val="unknown",
            new_val="off",
        )
        assert ha_flap.is_door_blocking_triggers() is False

        # 3. Direct snapshot with state="unavailable" and recent last_changed MUST NOT seed cooldown
        ha_flap.apply_state_snapshot(
            [
                {
                    "entity_id": cfg.ha_door_sensor_entity,
                    "state": "unavailable",
                    "last_changed": flap_close_iso,
                }
            ]
        )
        assert ha_flap.is_door_blocking_triggers() is False

        # 4. Real open -> close in history DOES seed cooldown accurately from the real close timestamp
        ha_real = HomeAssistantBridge(
            settings=cfg,
            http_transport=httpx.MockTransport(_real_close_handler),
        )
        await ha_real.hydrate_tracked_states()
        assert ha_real.door_open is False
        assert ha_real.is_door_blocking_triggers() is True
        assert 30.0 <= ha_real.door_cooldown_remaining_seconds() <= 50.0

        await ha_flap.aclose()
        await ha_real.aclose()

    asyncio.run(_run())
