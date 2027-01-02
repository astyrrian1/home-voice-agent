from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import paho.mqtt.client as mqtt
import pytest

from home_voice_agent import main as main_mod
from home_voice_agent import triggers as triggers_mod
from home_voice_agent.barge_in import FullDuplexBargeInController
from home_voice_agent.loom_engine import LoomSessionContext, LoomTurnResult
from home_voice_agent.loom_text import OccupantNotification
from home_voice_agent.mqtt_events import (
    CRITICAL_QOS1_EVENTS,
    FREE_TEXT_KEYS,
    MqttEventPublisher,
    build_mqtt_payload,
)
from home_voice_agent.observability import EventBus, ObservabilityEvent, _scrub_string
from home_voice_agent.orchestrator import DoorbellOrchestrator, _ActiveDoorSession
from home_voice_agent.settings import Settings
from home_voice_agent.speaker_queue import DoorbellSpeakerQueue
from home_voice_agent.triggers import FrigateMqttListener
from home_voice_agent.zones import VoiceZoneConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"


class _FakePublishInfo:
    def __init__(self, rc: int = 0) -> None:
        self.rc = rc
        self.waited = False

    def wait_for_publish(self, timeout: float | None = None) -> None:
        del timeout
        self.waited = True


class _FakeMqttClient:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.on_connect: Any = None
        self.on_message: Any = None
        self.will: tuple[str, str, int, bool] | None = None
        self.subscribed: list[tuple[str, int]] = []
        self.published: list[tuple[str, str, int, bool]] = []
        self.events: list[str] = []
        self.publish_infos: list[_FakePublishInfo] = []
        self.connected = True
        self.raise_on_publish = False
        self.publish_rc = 0
        self.auth: tuple[str, str] | None = None

    def username_pw_set(self, username: str, password: str = "") -> None:
        self.auth = (username, password)

    def will_set(self, topic: str, payload: str, qos: int = 0, retain: bool = False) -> None:
        self.will = (topic, payload, qos, retain)
        self.events.append("will_set")

    def connect_async(self, host: str, port: int, keepalive: int) -> None:
        del host, port, keepalive
        self.events.append("connect_async")

    def loop_start(self) -> None:
        self.events.append("loop_start")

    def loop_stop(self) -> None:
        self.events.append("loop_stop")

    def disconnect(self) -> None:
        self.connected = False
        self.events.append("disconnect")

    def is_connected(self) -> bool:
        return self.connected

    def subscribe(self, topic: str, qos: int = 0) -> None:
        self.subscribed.append((topic, qos))

    def publish(
        self,
        topic: str,
        payload: str,
        qos: int = 0,
        retain: bool = False,
    ) -> _FakePublishInfo:
        if self.raise_on_publish:
            raise RuntimeError("broker boom")
        self.published.append((topic, payload, qos, retain))
        self.events.append(f"publish:{topic}:{payload}")
        info = _FakePublishInfo(rc=self.publish_rc)
        self.publish_infos.append(info)
        return info


class _RecordingPublisher:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, bool, int]] = []

    def publish(self, topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> bool:
        self.calls.append((topic, payload, retain, qos))
        return True


def test_settings_mqtt_events_defaults_and_overlay_profile(tmp_path: Path) -> None:
    defaults = Settings()
    assert defaults.mqtt_events_enabled is False
    assert defaults.mqtt_events_topic_prefix == "home_voice_agent/events"
    assert defaults.mqtt_events_availability_topic == "home_voice_agent/status"
    assert defaults.mqtt_events_include_text is False

    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "profile.yaml").write_text(
        "\n".join(
            [
                "mqtt_events_enabled: true",
                "mqtt_events_topic_prefix: custom/voice/events",
                "mqtt_events_availability_topic: custom/voice/status",
                "mqtt_events_include_text: true",
            ]
        ),
        encoding="utf-8",
    )
    loaded = Settings(overlay_dir=overlay)
    assert loaded.mqtt_events_enabled is True
    assert loaded.mqtt_events_topic_prefix == "custom/voice/events"
    assert loaded.mqtt_events_availability_topic == "custom/voice/status"
    assert loaded.mqtt_events_include_text is True


def test_event_bus_schema_fields_sink_dispatch_removal_and_exception_isolation() -> None:
    bus = EventBus()
    seen: list[str] = []

    def _bad_sink(_ev: ObservabilityEvent) -> None:
        raise RuntimeError("sink exploded")

    def _good_sink(ev: ObservabilityEvent) -> None:
        seen.append(ev.event_type)

    bus.add_sink(_bad_sink)
    bus.add_sink(_good_sink)
    bus.add_sink(_good_sink)  # duplicate registration ignored

    ev1 = bus.emit("session_started", session_id="s-1", zone_id="front_door")
    payload = ev1.to_dict()
    assert payload["schema_version"] == 1
    assert payload["source"] == "home_voice_agent"
    assert seen == ["session_started"]

    bus.remove_sink(_good_sink)
    bus.remove_sink(_good_sink)  # idempotent removal
    ev2 = bus.emit("session_ended", session_id="s-1", zone_id="front_door")
    assert ev2.seq == 2
    assert seen == ["session_started"]


def test_mqtt_event_publisher_qos_latest_and_text_stripping() -> None:
    for pii_key in ("visitor_name", "affiliation", "purpose", "announcement"):
        assert pii_key in FREE_TEXT_KEYS

    rec = _RecordingPublisher()
    pub = MqttEventPublisher(
        publisher=rec,
        topic_prefix="home_voice_agent/+/events/#/",
        include_text=False,
    )
    assert pub.topic_prefix == "home_voice_agent/_/events/_"
    bus = EventBus()
    bus.add_sink(pub.handle_event)

    free_text_payload: dict[str, Any] = {key: f"sample-{key}" for key in FREE_TEXT_KEYS}
    free_text_payload.update(
        {
            "reason": "physical_button_edge",
            "api_key": "must-drop",
            "nested": {
                "reply_text": "nested secret reply",
                "visitor_name": "Nested Visitor",
                "authorization": "Bearer secret-tok",
                "keep": 42,
            },
            "nested_list": [
                {"affiliation": "Secret Co", "purpose": "Drop", "ok": True},
                [{"announcement": "Hidden announce", "idx": 1}],
                "scalar",
            ],
            "chars": 12,
        }
    )
    source_ev = bus.emit(
        "session_started",
        session_id="s-10",
        zone_id="front_door",
        data=free_text_payload,
    )
    # Original event must NOT be mutated
    for key in FREE_TEXT_KEYS:
        assert key in source_ev.data

    assert len(rec.calls) == 2
    topic, raw, retain, qos = rec.calls[0]
    assert topic == "home_voice_agent/_/events/_/session_started"
    assert retain is False
    assert qos == 1
    decoded = json.loads(raw)
    assert decoded["schema_version"] == 1
    assert decoded["source"] == "home_voice_agent"
    assert decoded["data"]["reason"] == "physical_button_edge"
    assert decoded["data"]["chars"] == 12
    assert "api_key" not in decoded["data"]
    for key in FREE_TEXT_KEYS:
        assert key not in decoded["data"]
    assert decoded["data"]["nested"] == {"keep": 42}
    assert decoded["data"]["nested_list"] == [
        {"ok": True},
        [{"idx": 1}],
        "scalar",
    ]

    latest_topic, latest_raw, latest_retain, latest_qos = rec.calls[1]
    assert latest_topic == "home_voice_agent/_/events/_/latest"
    assert latest_retain is True
    assert latest_qos == 1
    assert json.loads(latest_raw) == decoded

    # Guard against reserved "latest" event segment
    rec.calls.clear()
    bus.emit("latest", session_id="s-bad", zone_id="front_door")
    assert rec.calls == []

    # Verify all critical events get qos=1 + retained latest (qos=1)
    for ev_type in CRITICAL_QOS1_EVENTS:
        rec.calls.clear()
        bus.emit(ev_type, session_id="s-q", zone_id="front_door")
        assert len(rec.calls) == 2
        assert rec.calls[0][3] == 1, f"{ev_type} must publish with qos=1"
        assert rec.calls[1][0] == "home_voice_agent/_/events/_/latest"
        assert rec.calls[1][2] is True
        assert rec.calls[1][3] == 1

    # Informational QoS 0 events must NOT overwrite retained latest
    for ev_type in (
        "eou_peek",
        "barge_in_rollback",
        "turn_completed",
        "prefill_completed",
        "live_vision_greeting_completed",
        "session_rejected",
    ):
        rec.calls.clear()
        bus.emit(ev_type, session_id="s-info", zone_id="front_door")
        assert len(rec.calls) == 1, f"{ev_type} must not publish retained latest"
        assert rec.calls[0][3] == 0, f"{ev_type} must publish with qos=0"


def test_observability_scrub_string_basic_and_query_secrets() -> None:
    raw = (
        "Authorization: Basic dXNlcjpzZWNyZXQ= "
        "https://cam.example/snap.jpg?token=tok123&access_token=at456&api_key=ak789"
        "&apikey=ak000&key=k111&password=pw222&secret=sc333&sig=s444&signature=sg555&width=640"
    )
    scrubbed = _scrub_string(raw)
    for secret in (
        "dXNlcjpzZWNyZXQ=",
        "tok123",
        "at456",
        "ak789",
        "ak000",
        "k111",
        "pw222",
        "sc333",
        "s444",
        "sg555",
    ):
        assert secret not in scrubbed
    assert "Basic [REDACTED]" in scrubbed
    assert "token=[REDACTED]" in scrubbed
    assert "access_token=[REDACTED]" in scrubbed
    assert "api_key=[REDACTED]" in scrubbed
    assert "apikey=[REDACTED]" in scrubbed
    assert "key=[REDACTED]" in scrubbed
    assert "password=[REDACTED]" in scrubbed
    assert "secret=[REDACTED]" in scrubbed
    assert "sig=[REDACTED]" in scrubbed
    assert "signature=[REDACTED]" in scrubbed
    assert "width=640" in scrubbed


def test_mqtt_event_publisher_include_text_keeps_scrubbed_text_and_strips_secrets() -> None:
    ev = ObservabilityEvent(
        seq=7,
        ts_utc="2026-12-31T00:00:00Z",
        correlation_id="corr-7",
        session_id="s-7",
        turn_id=2,
        zone_id="front_door",
        event_type="turn_completed",
        data={
            "transcript": "Hello, Bearer sk-live-999 and rtsp://user:pass@192.0.2.1/cam",
            "reply_text": "One moment please.",
            "token": "top-secret-token",
            "raw_audio_bytes": b"\x00\x01\x02",
        },
    )
    payload = build_mqtt_payload(ev, include_text=True)
    data = payload["data"]
    assert data["reply_text"] == "One moment please."
    assert "sk-live-999" not in data["transcript"]
    assert "Bearer [REDACTED]" in data["transcript"]
    assert "pass@" not in data["transcript"]
    assert "token" not in data
    assert "raw_audio_bytes" not in data

    stripped = build_mqtt_payload(ev, include_text=False)
    assert "transcript" not in stripped["data"]
    assert "reply_text" not in stripped["data"]
    assert "transcript" in ev.data


def test_frigate_mqtt_listener_lwt_publish_safety_and_publish_only_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeMqttClient] = []

    def _fake_factory(*_args: Any, **_kwargs: Any) -> _FakeMqttClient:
        c = _FakeMqttClient()
        created.append(c)
        return c

    monkeypatch.setattr(triggers_mod.mqtt, "Client", _fake_factory)  # type: ignore[attr-defined]

    async def _noop(_payload: dict[str, Any]) -> None:
        return None

    async def _run() -> None:
        # 1. Publish-only mode: empty frigate_mqtt_topic + mqtt_events_enabled=True
        cfg_pub_only = Settings(
            passive_mode=False,
            frigate_mqtt_host="192.0.2.40",
            frigate_mqtt_topic="",
            mqtt_events_enabled=True,
        )
        listener = FrigateMqttListener(
            settings=cfg_pub_only,
            on_event_payload=_noop,
            availability_topic="home_voice_agent/status",
        )
        # Disconnected before start() -> publish is safe no-op returning False
        assert listener.publish("home_voice_agent/events/test", "{}") is False

        await listener.start()
        assert len(created) == 1
        fake = created[0]
        assert fake.will == ("home_voice_agent/status", "offline", 1, True)
        assert fake.events.index("will_set") < fake.events.index("connect_async")

        # Simulate successful connect -> skips Frigate subscribe, publishes online retained qos=1
        fake.on_connect(fake, None, None, 0, None)
        assert fake.subscribed == []
        assert fake.published == [("home_voice_agent/status", "online", 1, True)]

        # Publish happy path
        assert listener.publish("home_voice_agent/events/ping", '{"ok":true}', qos=1) is True
        assert fake.published[-1] == ("home_voice_agent/events/ping", '{"ok":true}', 1, False)

        # Error / nonzero rc / disconnected safety
        fake.publish_rc = mqtt.MQTT_ERR_NO_CONN
        assert listener.publish("home_voice_agent/events/ping", "{}") is False
        fake.publish_rc = 0
        fake.raise_on_publish = True
        assert listener.publish("home_voice_agent/events/ping", "{}") is False
        fake.raise_on_publish = False
        fake.connected = False
        assert listener.publish("home_voice_agent/events/ping", "{}") is False

        # Clean stop publishes offline (qos=1, retain=True) and waits only when rc==0
        fake.connected = True
        fake.publish_rc = mqtt.MQTT_ERR_SUCCESS
        fake.events.clear()
        fake.publish_infos.clear()
        await listener.stop()
        assert fake.events.index("publish:home_voice_agent/status:offline") < fake.events.index(
            "disconnect"
        )
        assert fake.published[-1] == ("home_voice_agent/status", "offline", 1, True)
        assert fake.publish_infos[-1].waited is True

        # Non-zero rc skips wait_for_publish on stop
        listener_err = FrigateMqttListener(
            settings=cfg_pub_only,
            on_event_payload=_noop,
            availability_topic="home_voice_agent/status",
        )
        await listener_err.start()
        fake_err = created[-1]
        fake_err.publish_rc = mqtt.MQTT_ERR_NO_CONN
        await listener_err.stop()
        assert fake_err.publish_infos[-1].waited is False

        # 2. Empty frigate_mqtt_topic + mqtt_events_enabled=False stays disabled
        cfg_disabled = Settings(
            passive_mode=False,
            frigate_mqtt_host="192.0.2.40",
            frigate_mqtt_topic="",
            mqtt_events_enabled=False,
        )
        disabled_listener = FrigateMqttListener(
            settings=cfg_disabled,
            on_event_payload=_noop,
        )
        await disabled_listener.start()
        assert len(created) == 2

    asyncio.run(_run())


def test_app_lifespan_registers_mqtt_sink_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeMqttClient] = []

    def _fake_factory(*_args: Any, **_kwargs: Any) -> _FakeMqttClient:
        c = _FakeMqttClient()
        created.append(c)
        return c

    monkeypatch.setattr(triggers_mod.mqtt, "Client", _fake_factory)  # type: ignore[attr-defined]

    async def _run_case(*, enabled: bool) -> list[tuple[str, str, int, bool]]:
        created.clear()
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            media_transport="null",
            loom_lock_path=LOCK_PATH,
            frigate_mqtt_host="192.0.2.40",
            frigate_mqtt_topic="",
            mqtt_events_enabled=enabled,
            mqtt_events_topic_prefix="hva/events",
            mqtt_events_availability_topic="hva/status",
            aec_require_native_engine=False,
        )
        transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={"data": []}))
        app = main_mod.create_app(settings=cfg, http_transport=transport)
        async with app.router.lifespan_context(app):
            bus: EventBus = app.state.event_bus
            assert (app.state.mqtt_publisher is not None) is enabled
            if created:
                created[0].on_connect(created[0], None, None, 0, None)
            bus.emit("session_started", session_id="s-life", zone_id="front_door")
            return list(created[0].published) if created else []

    async def _run() -> None:
        disabled_pubs = await _run_case(enabled=False)
        assert disabled_pubs == []

        enabled_pubs = await _run_case(enabled=True)
        topics = [t for t, _p, _q, _r in enabled_pubs]
        assert "hva/status" in topics
        assert "hva/events/session_started" in topics
        assert "hva/events/latest" in topics

    asyncio.run(_run())


def test_app_lifespan_shutdown_publishes_session_ended_before_mqtt_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeMqttClient] = []

    def _fake_factory(*_args: Any, **_kwargs: Any) -> _FakeMqttClient:
        c = _FakeMqttClient()
        created.append(c)
        return c

    monkeypatch.setattr(triggers_mod.mqtt, "Client", _fake_factory)  # type: ignore[attr-defined]

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            media_transport="null",
            loom_lock_path=LOCK_PATH,
            frigate_mqtt_host="192.0.2.40",
            frigate_mqtt_topic="",
            mqtt_events_enabled=True,
            mqtt_events_topic_prefix="hva/events",
            mqtt_events_availability_topic="hva/status",
            aec_require_native_engine=False,
        )
        transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={"data": []}))
        app = main_mod.create_app(settings=cfg, http_transport=transport)
        async with app.router.lifespan_context(app):
            assert created
            fake = created[0]
            fake.on_connect(fake, None, None, 0, None)
            orch: DoorbellOrchestrator = app.state.orchestrator
            zone = orch.resolve_zone("front_door")
            queue = DoorbellSpeakerQueue(session_id="s-shutdown")
            orch._active = _ActiveDoorSession(
                session_id="s-shutdown",
                trigger_event_id="btn:shutdown",
                started_at=0.0,
                last_activity_at=0.0,
                context=LoomSessionContext(
                    session_id="s-shutdown",
                    trigger_reason="physical_button_edge",
                ),
                aec=None,  # type: ignore[arg-type]
                barge_in=FullDuplexBargeInController(on_barge_in=lambda _g: None),
                speaker_queue=queue,
                zone=zone,
                bridge=_MinimalBridge(),  # type: ignore[arg-type]
            )
            queue.close()

        topics = [t for t, _p, _q, _r in fake.published]
        assert "hva/events/session_ended" in topics
        ended_idx = topics.index("hva/events/session_ended")
        offline_idx = max(
            i
            for i, (t, p, _q, _r) in enumerate(fake.published)
            if t == "hva/status" and p == "offline"
        )
        assert ended_idx < offline_idx
        ended_payload = json.loads(fake.published[ended_idx][1])
        assert ended_payload["session_id"] == "s-shutdown"
        assert ended_payload["data"]["reason"] == "app_shutdown"

    asyncio.run(_run())


class _MinimalHome:
    def __init__(self) -> None:
        self.ai_enabled = True
        self.door_open = False
        self.occupants_home_count = 1
        self.on_door_opened: Any = None
        self.on_ai_disabled: Any = None
        self.on_button_pressed: Any = None
        self.on_owner_action: Any = None

    def is_door_cooldown_active(self) -> bool:
        return False

    def is_door_blocking_triggers(self) -> bool:
        return False

    async def set_door_open(self, is_open: bool) -> None:
        self.door_open = is_open

    async def fetch_camera_snapshot(self) -> bytes | None:
        return None

    async def dispatch_visitor_summary(self, **_kw: Any) -> None:
        return None

    async def dispatch_live_transcript_update(self, **_kw: Any) -> None:
        return None

    async def dispatch_clear_session_notification(self, **_kw: Any) -> None:
        return None

    async def dispatch_session_started(self, **_kw: Any) -> None:
        return None

    def build_environment_context_note(self) -> str:
        return ""


class _MinimalBridge:
    talk_drain_failed = False
    talk_drain_connecting = False

    def describe_streams(self) -> dict[str, str]:
        return {"talk_stream": "mock"}

    async def ensure_talk_drain(self, *_a: Any, **_kw: Any) -> bool:
        return True

    async def stop_talk_drain(self) -> None:
        return None

    async def fetch_snapshot_jpeg(self) -> bytes | None:
        return None

    async def iter_mic_pcm16_16k(self) -> Any:
        if False:
            yield b""


class _MinimalLoom:
    needs_vocoder_cushion = False
    tts_model_id = "mock-tts"

    async def stream_tts_clause(self, *_a: Any, **_kw: Any) -> bool:
        return True

    async def run_live_vision_greeting(self, **_kw: Any) -> LoomTurnResult:
        return LoomTurnResult(
            visitor_transcript="",
            assistant_reply="Hello, how can I help?",
            stt_latency_seconds=0.0,
            llm_ttft_seconds=0.12,
            first_audio_seconds=0.25,
            cancelled=False,
        )


def test_orchestrator_emits_audited_lifecycle_events() -> None:
    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            snapshot_settle_delay_seconds=0.0,
        )
        home = _MinimalHome()
        bridge = _MinimalBridge()
        loom = _MinimalLoom()
        bus = EventBus()
        zones = [
            VoiceZoneConfig(
                zone_id="front_door",
                display_name="Front Door",
                priority=10,
                capabilities=frozenset({"duplex", "announce"}),
            ),
            VoiceZoneConfig(
                zone_id="side_gate",
                display_name="Side Gate",
                priority=5,
                capabilities=frozenset({"duplex"}),
                ha_door_sensor_entity="binary_sensor.side_gate_contact",
            ),
        ]
        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=home,  # type: ignore[arg-type]
            loom=loom,  # type: ignore[arg-type]
            go2rtc=bridge,  # type: ignore[arg-type]
            event_bus=bus,
            zones=zones,
            zone_bridges={"front_door": bridge, "side_gate": bridge},  # type: ignore[dict-item]
        )

        # session_rejected when AI disabled
        home.ai_enabled = False
        ok, detail = await orch.start_session(zone_id="front_door", trigger_reason="api_test")
        assert ok is False
        assert detail == "blocked"
        home.ai_enabled = True

        # door_opened (idle default zone & edge-gated non-default zone)
        await orch.handle_door_opened()
        await orch.handle_door_state_change(is_open=True, zone_id="side_gate")
        await orch.handle_door_state_change(
            is_open=True, zone_id="side_gate"
        )  # duplicate suppressed
        side_door_events = [
            ev
            for ev in bus.recent_events(limit=50)
            if ev.event_type == "door_opened" and ev.zone_id == "side_gate"
        ]
        assert len(side_door_events) == 1
        await orch.handle_door_state_change(is_open=False, zone_id="side_gate")
        await orch.handle_door_state_change(is_open=True, zone_id="side_gate")
        side_door_events = [
            ev
            for ev in bus.recent_events(limit=50)
            if ev.event_type == "door_opened" and ev.zone_id == "side_gate"
        ]
        assert len(side_door_events) == 2

        # person_departed (generic + frigate)
        orch.trigger_filter.evaluate_person_detected(
            event_id="p-1", area=30000, dwell_seconds=3.0, ai_enabled=True, door_open=False
        )
        await orch.handle_person_departed(event_id="p-1", source="webhook", zone_id="front_door")
        await orch.handle_frigate_event(
            {
                "type": "end",
                "after": {"camera": cfg.frigate_camera_name, "label": "person", "id": "p-2"},
            }
        )

        # announce_executed
        ann = await orch.announce(zone_id="front_door", mode="verbatim", text="Package arrived.")
        assert ann.ok is True

        # Build active session to exercise notification_dispatched, owner_utterance_completed, live_vision_greeting_completed
        queue = DoorbellSpeakerQueue(session_id="s-audit")
        session = _ActiveDoorSession(
            session_id="s-audit",
            trigger_event_id="btn:1",
            started_at=0.0,
            last_activity_at=0.0,
            context=LoomSessionContext(session_id="s-audit", trigger_reason="physical_button_edge"),
            aec=None,  # type: ignore[arg-type]
            barge_in=FullDuplexBargeInController(on_barge_in=lambda _g: None),
            speaker_queue=queue,
            zone=zones[0],
            bridge=bridge,  # type: ignore[arg-type]
        )
        orch._active = session
        orch._dispatch_notification_once(
            session,
            OccupantNotification(
                visitor_name="Alex",
                affiliation="Courier",
                purpose="Signature delivery",
                announcement="Alex from Courier needs a signature.",
            ),
        )
        owner_gen = session.barge_in.begin_assistant_turn(echo_active=False)
        await orch._speak_owner_utterance(session, "Please leave it by the bench.", owner_gen)
        lvg_gen = session.barge_in.begin_assistant_turn(echo_active=False)
        await orch._run_live_vision_greeting(session, lvg_gen)
        queue.close()

        types = [ev.event_type for ev in bus.recent_events(limit=50)]
        for expected in (
            "session_rejected",
            "door_opened",
            "person_departed",
            "announce_executed",
            "notification_dispatched",
            "owner_utterance_completed",
            "live_vision_greeting_completed",
        ):
            assert expected in types, f"Missing {expected} in {types}"

        notif_ev = next(
            ev for ev in bus.recent_events(limit=50) if ev.event_type == "notification_dispatched"
        )
        assert notif_ev.data == {
            "visitor_name": "Alex",
            "affiliation": "Courier",
            "purpose": "Signature delivery",
        }
        lvg_ev = next(
            ev
            for ev in bus.recent_events(limit=50)
            if ev.event_type == "live_vision_greeting_completed"
        )
        assert lvg_ev.data["chars"] == len("Hello, how can I help?")
        owner_ev = next(
            ev for ev in bus.recent_events(limit=50) if ev.event_type == "owner_utterance_completed"
        )
        assert owner_ev.data["chars"] == len("Please leave it by the bench.")

    asyncio.run(_run())
