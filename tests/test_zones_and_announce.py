from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from home_voice_agent.aec import AecCaptureFrame, WarmAecWorkerPool, WebRtcApmClient
from home_voice_agent.barge_in import FullDuplexBargeInController
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.loom_engine import LoomConversationEngine
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.main import create_app
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.settings import Settings
from home_voice_agent.standalone_platform import StandalonePlatform
from home_voice_agent.zones import DEFAULT_ZONE_ID, VoiceZoneConfig, load_zones_config

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


class _FakeRtcPeer:
    def __init__(
        self,
        *,
        stream: str = "",
        request_inbound_audio: bool = True,
        speaker_queue: Any = None,
        **_kw: object,
    ) -> None:
        self.stream = stream
        self.request_inbound_audio = request_inbound_audio
        self.speaker_queue = speaker_queue
        self.has_inbound_audio = False
        self._healthy = False
        self._drain_task: asyncio.Task[None] | None = None
        self.frames_drained = 0

    @property
    def is_healthy(self) -> bool:
        return self._healthy

    async def start(self, _client: httpx.AsyncClient) -> None:
        self._healthy = True
        if self.speaker_queue is not None:

            async def _drain() -> None:
                async for _frame in self.speaker_queue.iter_pcm24k_frames():
                    self.frames_drained += 1

            self._drain_task = asyncio.create_task(_drain())

    async def iter_inbound_pcm16_16k(self):
        if False:
            yield b""

    async def aclose(self) -> None:
        self._healthy = False
        if self._drain_task is not None and not self._drain_task.done():
            self._drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._drain_task


def _make_dev_aec_cmd() -> str:
    return (
        f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm "
        "--stream-delay-ms {stream_delay_ms}"
    )


def _mock_loom_handler(
    *,
    seen_chat: list[tuple[dict[str, str], dict[str, Any]]] | None = None,
    seen_tts: list[str] | None = None,
    warmup_status: int = 200,
) -> httpx.MockTransport:
    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            if req.url.port == 13320:
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": "ibm-granite/granite-speech-5.0-470m-turboctc",
                                "loom": {"kind": "recognition", "registration": "ready"},
                            },
                            {
                                "id": "Qwen/Qwen3-TTS-12Hz-1.7B",
                                "loom": {"kind": "speech", "registration": "ready"},
                            },
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "google/gemma-4-E4B-it",
                            "loom": {"kind": "text", "registration": "ready"},
                        }
                    ]
                },
            )
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content.decode("utf-8"))
            if seen_chat is not None:
                seen_chat.append((dict(req.headers), body))
            if body.get("max_completion_tokens") == 0:
                return httpx.Response(warmup_status, json={"choices": []})
            return httpx.Response(
                200,
                headers={"x-loom-checkpoint": "ckpt-1"},
                json={"choices": [{"message": {"content": "Please step back from the gate."}}]},
            )
        if req.url.path == "/v1/audio/speech":
            body = json.loads(req.content.decode("utf-8"))
            if seen_tts is not None:
                seen_tts.append(str(body.get("input") or ""))
            return httpx.Response(200, content=b"\x08\x00" * 960)
        if req.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=b"\xff\xd8\xff\xe0fakejpeg")
        return httpx.Response(200, json={"ok": True})

    return httpx.MockTransport(_handler)


def test_default_single_zone_backward_compat_and_yaml_loading(tmp_path: Path) -> None:
    # 1. When ZONES_CONFIG_PATH is unset, synthesize single front_door zone matching Settings
    cfg = Settings(
        go2rtc_rtsp_url="rtsp://192.0.2.20:8554/front_door?audio",
        go2rtc_talk_stream="front_talk",
        go2rtc_snapshot_stream="front_snap",
        aec_stream_delay_ms=145,
        aec_render_lead_ms=320,
        post_playback_echo_tail_ms=1100,
    )
    zones = load_zones_config(cfg)
    assert len(zones) == 1
    z0 = zones[0]
    assert z0.zone_id == DEFAULT_ZONE_ID
    assert z0.priority == 100
    assert z0.capabilities == frozenset({"duplex", "announce"})
    assert z0.go2rtc_talk_stream == "front_talk"
    assert z0.go2rtc_snapshot_stream == "front_snap"
    assert z0.aec_stream_delay_ms == 145
    assert z0.aec_render_lead_ms == 320
    assert z0.post_playback_echo_tail_ms == 1100
    assert z0.half_duplex_mode is False

    # 2. Loading valid YAML with overlay + multi-zone overrides
    overlay = tmp_path / "gate_overlay.md"
    overlay.write_text("You are at the side gate intercom.", encoding="utf-8")
    zones_yaml = tmp_path / "zones.yaml"
    zones_yaml.write_text(
        f"""
zones:
  - zone_id: front_door
    display_name: Front Door
    priority: 100
    capabilities: [duplex, announce]
    go2rtc_rtsp_url: rtsp://192.0.2.20:8554/front_cam?audio
    go2rtc_talk_stream: front_talk
    aec_stream_delay_ms: 160
  - zone_id: side_gate
    display_name: Side Gate
    priority: 60
    capabilities: [duplex, announce]
    go2rtc_rtsp_url: rtsp://192.0.2.20:8554/side_cam?audio
    go2rtc_talk_stream: side_talk
    aec_stream_delay_ms: 90
    half_duplex_mode: true
    ha_door_sensor_entity: binary_sensor.side_gate_contact
    ha_camera_entity: camera.side_gate
    notification_prefix: "[Side Gate]"
    prompt_overlay_path: {overlay.name}
  - zone_id: yard_horn
    display_name: Yard Speaker
    priority: 20
    capabilities: [announce]
    go2rtc_talk_stream: yard_talk
""",
        encoding="utf-8",
    )
    cfg_yaml = Settings(zones_config_path=zones_yaml)
    loaded = load_zones_config(cfg_yaml)
    assert [z.zone_id for z in loaded] == ["front_door", "side_gate", "yard_horn"]
    assert loaded[1].half_duplex_mode is True
    assert loaded[1].aec_stream_delay_ms == 90
    assert loaded[1].prompt_overlay_path == overlay.resolve()
    assert loaded[1].notification_prefix == "[Side Gate]"
    assert loaded[2].capabilities == frozenset({"announce"})

    # 3. Duplicate zone_id fails closed
    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text(
        """
zones:
  - zone_id: z1
    capabilities: [announce]
    go2rtc_talk_stream: t1
  - zone_id: z1
    capabilities: [announce]
    go2rtc_talk_stream: t2
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate zone_id"):
        load_zones_config(Settings(zones_config_path=dup_yaml))


def test_loom_startup_warmup_sends_zero_tokens_and_ignores_errors() -> None:
    seen_chat: list[tuple[dict[str, str], dict[str, Any]]] = []

    async def _run() -> None:
        cfg = Settings(inference_backend="loom", loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=_mock_loom_handler(seen_chat=seen_chat, warmup_status=200),
        )
        assert await engine.warmup_prefix_cache() is True
        assert len(seen_chat) == 1
        headers, body = seen_chat[0]
        assert "x-loom-session" not in headers
        assert body["max_completion_tokens"] == 0
        assert body["messages"][0]["role"] == "system"
        assert body.get("tools")
        await engine.aclose()

        # Older server/mock returning 400 -> ignored cleanly (False, no exception)
        engine_old = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=_mock_loom_handler(warmup_status=400),
        )
        assert await engine_old.warmup_prefix_cache() is False
        await engine_old.aclose()

        # Non-loom backend skips warmup completely
        cfg_other = Settings(inference_backend="openai_compat", loom_lock_path=LOCK_PATH)
        other_chat: list[tuple[dict[str, str], dict[str, Any]]] = []
        engine_other = LoomConversationEngine(
            settings=cfg_other,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=_mock_loom_handler(seen_chat=other_chat),
        )
        assert await engine_other.warmup_prefix_cache() is False
        assert other_chat == []
        await engine_other.aclose()

    asyncio.run(_run())


def test_aec_reset_accepts_optional_stream_delay_ms() -> None:
    async def _run() -> None:
        cmd = f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms 160"
        client = WebRtcApmClient(command=cmd, stream_delay_ms=160, require_native_engine=True)
        await client.start()
        try:
            # Omitting stream_delay_ms leaves delay unchanged
            await client.reset()
            assert client.stream_delay_ms == 160
            frame1 = await client.process_capture(b"\x00\x00" * 160, sample_rate=16000)
            assert frame1.delay_ms == 160

            # Passing stream_delay_ms updates worker delay cleanly
            await client.reset(stream_delay_ms=70)
            assert client.stream_delay_ms == 70
            frame2 = await client.process_capture(b"\x00\x00" * 160, sample_rate=16000)
            assert frame2.delay_ms == 70
        finally:
            await client.stop()

        # Pool switches worker delay cleanly when acquiring for a different zone
        pool = WarmAecWorkerPool(
            command=_make_dev_aec_cmd(),
            stream_delay_ms=160,
            require_native_engine=True,
        )
        try:
            w1 = await pool.acquire(stream_delay_ms=120)
            assert w1.stream_delay_ms == 120
            await pool.release(w1)
            w2 = await pool.acquire(stream_delay_ms=50)
            assert w2 is w1
            assert w2.stream_delay_ms == 50
            await pool.release(w2)
        finally:
            await pool.close()

    asyncio.run(_run())


def test_half_duplex_mode_disables_mid_speech_barge_in() -> None:
    barge_events: list[int] = []
    ctrl = FullDuplexBargeInController(
        half_duplex_mode=True,
        onset_confirm_ms=80,
        idle_onset_confirm_ms=80,
        end_silence_ms=120,
        on_barge_in=lambda g: barge_events.append(g),
    )
    gen = ctrl.begin_assistant_turn(echo_active=True)
    # 1 kHz loud voice frame (high ZCR in speech band, high RMS)
    import math
    import struct

    loud_voice = b"".join(
        struct.pack("<h", round(9000 * math.sin(2.0 * math.pi * 1000.0 * i / 16000.0)))
        for i in range(640)
    )
    frame = AecCaptureFrame(
        pcm16_16k=loud_voice,
        engine="native_webrtc_apm",
        reference_ready=True,
        capture_peak=9000,
        capture_rms=6000,
        output_peak=9000,
        output_rms=6000,
        residual_echo_ratio=1.0,
        erle_db=0.0,
        residual_echo_likelihood=0.0,
        voice_detected=True,
        suppressed=False,
    )
    for _ in range(10):
        assert ctrl.process_frame(frame) is None
    assert ctrl.generation_id == gen
    assert ctrl.speaking_active is True
    assert barge_events == []

    # After playback + echo tail end, normal speech capture works again
    ctrl.finish_assistant_playback()
    assert ctrl.process_frame(frame) is None  # 40ms
    assert ctrl.process_frame(frame) is None  # 80ms opens utterance
    assert ctrl.utterance_open is True
    assert barge_events == []


def test_priority_preemption_busy_rejection_and_aec_delay_switch() -> None:
    seen_chat: list[tuple[dict[str, str], dict[str, Any]]] = []
    seen_tts: list[str] = []

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="loom",
            loom_lock_path=LOCK_PATH,
            aec_worker_command=_make_dev_aec_cmd(),
            aec_stream_delay_ms=160,
        )
        zone_low = VoiceZoneConfig(
            zone_id="side_gate",
            display_name="Side Gate",
            priority=50,
            capabilities=frozenset({"duplex", "announce"}),
            go2rtc_rtsp_url="rtsp://192.0.2.20:8554/side?audio",
            go2rtc_talk_stream="side_talk",
            aec_stream_delay_ms=80,
            half_duplex_mode=True,
        )
        zone_equal = VoiceZoneConfig(
            zone_id="back_door",
            display_name="Back Door",
            priority=50,
            capabilities=frozenset({"duplex", "announce"}),
            go2rtc_rtsp_url="rtsp://192.0.2.20:8554/back?audio",
            go2rtc_talk_stream="back_talk",
            aec_stream_delay_ms=110,
        )
        zone_high = VoiceZoneConfig(
            zone_id="front_door",
            display_name="Front Door",
            priority=100,
            capabilities=frozenset({"duplex", "announce"}),
            go2rtc_rtsp_url="rtsp://192.0.2.20:8554/front?audio",
            go2rtc_talk_stream="front_talk",
            aec_stream_delay_ms=140,
        )
        transport = _mock_loom_handler(seen_chat=seen_chat, seen_tts=seen_tts)
        plat = StandalonePlatform(settings=cfg)
        engine = LoomConversationEngine(
            settings=cfg, lock=load_loom_lock(LOCK_PATH), http_transport=transport
        )
        bridges = {
            z.zone_id: Go2RtcBridge(
                go2rtc_base_url=cfg.go2rtc_base_url,
                rtsp_url=z.go2rtc_rtsp_url,
                talk_stream=z.go2rtc_talk_stream,
                passive_mode=False,
                http_transport=transport,
                webrtc_session_factory=_FakeRtcPeer,
            )
            for z in (zone_low, zone_equal, zone_high)
        }
        pool = WarmAecWorkerPool(
            command=cfg.aec_worker_command,
            stream_delay_ms=160,
            require_native_engine=True,
        )
        stop_mic = asyncio.Event()

        async def _idle_mic():
            await stop_mic.wait()
            if False:
                yield b""

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=plat,
            loom=engine,
            go2rtc=bridges["front_door"],
            aec_pool=pool,
            mic_stream_factory=_idle_mic,
            zones=(zone_high, zone_low, zone_equal),
            zone_bridges=bridges,
        )
        try:
            # 1. Start low-priority side_gate session
            ok1, d1 = await orch.start_session(zone_id="side_gate", trigger_reason="ring")
            assert ok1 is True
            assert d1 == "session_started"
            s1 = orch.active_session_id
            assert orch.active_zone_id == "side_gate"
            assert orch._active is not None
            assert orch._active.aec.stream_delay_ms == 80
            assert orch._active.barge_in.half_duplex_mode is True

            # 2. Equal-priority back_door rejected without interrupting side_gate
            ok2, d2 = await orch.start_session(zone_id="back_door", trigger_reason="ring")
            assert ok2 is False
            assert d2 == "busy_higher_or_equal_priority"
            assert orch.active_session_id == s1
            assert orch.active_zone_id == "side_gate"

            # 3. Higher-priority front_door preempts side_gate and switches AEC delay to 140 ms
            ok3, d3 = await orch.start_session(zone_id="front_door", trigger_reason="ring")
            assert ok3 is True
            assert d3 == "preempted_and_started"
            assert orch.active_session_id != s1
            assert orch.active_zone_id == "front_door"
            assert orch._active is not None
            assert orch._active.aec.stream_delay_ms == 140
            assert orch._active.barge_in.half_duplex_mode is False

            # 4. Lower-priority side_gate rejected while front_door holds slot
            ok4, d4 = await orch.start_session(zone_id="side_gate", trigger_reason="ring")
            assert ok4 is False
            assert d4 == "busy_higher_or_equal_priority"
            assert orch.active_zone_id == "front_door"
        finally:
            stop_mic.set()
            await orch.stop_active_session(reason="test_done")
            await pool.close()
            for b in bridges.values():
                await b.aclose()
            await engine.aclose()

    asyncio.run(_run())


def test_announce_verbatim_styled_stateless_and_busy_skip() -> None:
    seen_chat: list[tuple[dict[str, str], dict[str, Any]]] = []
    seen_tts: list[str] = []
    peer_flags: list[tuple[str, bool]] = []

    class _TrackingRtcPeer(_FakeRtcPeer):
        def __init__(self, **kw: Any) -> None:
            peer_flags.append((str(kw.get("stream", "")), bool(kw.get("request_inbound_audio"))))
            super().__init__(**kw)

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="loom",
            loom_lock_path=LOCK_PATH,
            aec_worker_command=_make_dev_aec_cmd(),
            aec_stream_delay_ms=120,
        )
        zone = VoiceZoneConfig(
            zone_id="front_door",
            display_name="Front Door",
            priority=100,
            capabilities=frozenset({"duplex", "announce"}),
            go2rtc_rtsp_url="rtsp://192.0.2.20:8554/front?audio",
            go2rtc_talk_stream="front_talk",
            go2rtc_snapshot_stream="front_snap",
            aec_stream_delay_ms=120,
        )
        transport = _mock_loom_handler(seen_chat=seen_chat, seen_tts=seen_tts)
        plat = StandalonePlatform(settings=cfg)
        engine = LoomConversationEngine(
            settings=cfg, lock=load_loom_lock(LOCK_PATH), http_transport=transport
        )
        bridge = Go2RtcBridge(
            go2rtc_base_url=cfg.go2rtc_base_url,
            rtsp_url=zone.go2rtc_rtsp_url,
            talk_stream=zone.go2rtc_talk_stream,
            snapshot_stream=zone.go2rtc_snapshot_stream,
            passive_mode=False,
            http_transport=transport,
            webrtc_session_factory=_TrackingRtcPeer,
        )
        pool = WarmAecWorkerPool(
            command=cfg.aec_worker_command,
            stream_delay_ms=120,
            require_native_engine=True,
        )
        stop_mic = asyncio.Event()

        async def _idle_mic():
            await stop_mic.wait()
            if False:
                yield b""

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=plat,
            loom=engine,
            go2rtc=bridge,
            aec_pool=pool,
            mic_stream_factory=_idle_mic,
            zones=(zone,),
            zone_bridges={"front_door": bridge},
        )
        try:
            # 1. Verbatim announce uses one-way backchannel (request_inbound_audio=False, zero LLM calls)
            r1 = await orch.announce(
                zone_id="front_door",
                mode="verbatim",
                text="Package accepted. Thank you.",
            )
            assert r1.ok is True
            assert r1.detail == "announced"
            assert r1.spoken_text == "Package accepted. Thank you."
            assert seen_chat == []
            assert seen_tts[-1] == "Package accepted. Thank you."
            assert peer_flags[-1] == ("front_talk", False)

            # 2. Styled announce with snapshot is stateless (NO X-Loom-Session header!)
            r2 = await orch.announce(
                zone_id="front_door",
                mode="styled",
                directive="Ask the visitor to step back from the gate.",
                tone="firm",
                include_snapshot=True,
            )
            assert r2.ok is True
            assert len(seen_chat) == 1
            headers, body = seen_chat[0]
            assert "x-loom-session" not in headers
            assert "x-loom-checkpoint" not in headers
            assert any(
                isinstance(p, dict) and p.get("type") == "image_url"
                for p in body["messages"][-1]["content"]
            )
            assert "firm" in body["messages"][0]["content"].lower()
            assert seen_tts[-1] == "Please step back from the gate."

            # 3. if_busy="skip" refuses to interrupt an active duplex session
            ok_s, _ = await orch.start_session(zone_id="front_door")
            assert ok_s is True
            sid = orch.active_session_id
            r3 = await orch.announce(
                zone_id="front_door",
                mode="verbatim",
                text="Should skip.",
                if_busy="skip",
            )
            assert r3.ok is False
            assert r3.detail == "skipped_busy"
            assert orch.active_session_id == sid
        finally:
            stop_mic.set()
            await orch.stop_active_session(reason="test_done")
            await pool.close()
            await bridge.aclose()
            await engine.aclose()

    asyncio.run(_run())


def test_http_zones_sessions_announce_auth_and_passive_mode(tmp_path: Path) -> None:
    zones_yaml = tmp_path / "zones.yaml"
    zones_yaml.write_text(
        """
zones:
  - zone_id: front_door
    display_name: Front Door
    priority: 100
    capabilities: [duplex, announce]
    go2rtc_rtsp_url: rtsp://192.0.2.20:8554/front?audio
    go2rtc_talk_stream: front_talk
    aec_stream_delay_ms: 150
  - zone_id: side_gate
    display_name: Side Gate
    priority: 40
    capabilities: [duplex, announce]
    go2rtc_rtsp_url: rtsp://192.0.2.20:8554/side?audio
    go2rtc_talk_stream: side_talk
    aec_stream_delay_ms: 80
    half_duplex_mode: true
""",
        encoding="utf-8",
    )

    async def _run() -> None:
        # 1. Auth enforcement + PASSIVE_MODE=true -> 503 on new routes
        passive_app = create_app(
            settings=Settings(
                passive_mode=True,
                event_api_token=SecretStr("secret-tok"),
                zones_config_path=zones_yaml,
            )
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=passive_app, client=("127.0.0.1", 55555)),
                base_url="http://127.0.0.1",
            ) as client:
                # Missing token -> 403
                assert (await client.get("/v1/zones")).status_code == 403
                assert (await client.post("/v1/sessions", json={})).status_code == 403
                assert (await client.delete("/v1/sessions/s1")).status_code == 403
                assert (
                    await client.post(
                        "/v1/events/announce",
                        json={"mode": "verbatim", "text": "Hello"},
                    )
                ).status_code == 403

                auth = {"Authorization": "Bearer secret-tok"}
                # Validation: missing text/directive -> 422
                assert (
                    await client.post(
                        "/v1/events/announce",
                        json={"mode": "verbatim"},
                        headers=auth,
                    )
                ).status_code == 422
                assert (
                    await client.post(
                        "/v1/events/announce",
                        json={"mode": "styled"},
                        headers=auth,
                    )
                ).status_code == 422

                # Valid requests in PASSIVE_MODE -> 503
                assert (await client.get("/v1/zones", headers=auth)).status_code == 503
                assert (await client.post("/v1/sessions", json={}, headers=auth)).status_code == 503
                assert (await client.delete("/v1/sessions/s1", headers=auth)).status_code == 503
                assert (
                    await client.post(
                        "/v1/events/announce",
                        json={"mode": "verbatim", "text": "Hello"},
                        headers=auth,
                    )
                ).status_code == 503
        finally:
            await passive_app.state.aec_pool.close()

        # 2. Active lifecycle with GET /v1/zones, POST /v1/sessions, preemption, DELETE /v1/sessions/{id}
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="loom",
            frigate_mqtt_host="",
            loom_lock_path=LOCK_PATH,
            zones_config_path=zones_yaml,
            event_api_token=SecretStr("secret-tok"),
            aec_worker_command=_make_dev_aec_cmd(),
        )
        app = create_app(settings=cfg, http_transport=_mock_loom_handler())
        stop_mic = asyncio.Event()

        async def _idle_mic():
            await stop_mic.wait()
            if False:
                yield b""

        async with app.router.lifespan_context(app):
            orch = app.state.orchestrator
            assert orch is not None
            orch._custom_mic_stream_factory = _idle_mic
            for bridge in orch._zone_bridges.values():
                bridge._webrtc_session_factory = _FakeRtcPeer

            auth = {"Authorization": "Bearer secret-tok"}
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 55555)),
                base_url="http://127.0.0.1",
            ) as client:
                r_zones = await client.get("/v1/zones", headers=auth)
                assert r_zones.status_code == 200
                zdata = r_zones.json()
                assert zdata["default_zone_id"] == "front_door"
                assert [z["zone_id"] for z in zdata["zones"]] == ["front_door", "side_gate"]

                # Unknown zone_id -> 404
                assert (
                    await client.post(
                        "/v1/sessions",
                        json={"zone_id": "nonexistent"},
                        headers=auth,
                    )
                ).status_code == 404
                assert (
                    await client.post(
                        "/v1/events/announce",
                        json={"zone_id": "nonexistent", "mode": "verbatim", "text": "Hi"},
                        headers=auth,
                    )
                ).status_code == 404

                # Start low-priority session on side_gate
                r_s1 = await client.post(
                    "/v1/sessions",
                    json={"zone_id": "side_gate", "trigger_reason": "manual"},
                    headers=auth,
                )
                assert r_s1.status_code == 200
                s1 = r_s1.json()["active_session_id"]
                assert s1 is not None

                # Preempt via POST /v1/events/ring on front_door
                r_ring = await client.post(
                    "/v1/events/ring",
                    json={"zone_id": "front_door"},
                    headers=auth,
                )
                assert r_ring.status_code == 200
                assert r_ring.json()["ok"] is True
                assert r_ring.json()["detail"] == "preempted_and_started"
                s2 = r_ring.json()["active_session_id"]
                assert s2 != s1

                # Announce skips while duplex active
                r_ann = await client.post(
                    "/v1/events/announce",
                    json={"zone_id": "front_door", "mode": "verbatim", "text": "Hello"},
                    headers=auth,
                )
                assert r_ann.status_code == 200
                assert r_ann.json()["ok"] is False
                assert r_ann.json()["detail"] == "skipped_busy"

                # DELETE wrong session ID -> ok=False
                r_del_wrong = await client.delete(f"/v1/sessions/{s1}", headers=auth)
                assert r_del_wrong.status_code == 200
                assert r_del_wrong.json()["ok"] is False

                # DELETE active session ID -> stops it
                r_del = await client.delete(
                    f"/v1/sessions/{s2}?reason=operator_done",
                    headers=auth,
                )
                assert r_del.status_code == 200
                assert r_del.json()["ok"] is True
                assert r_del.json()["active_session_id"] is None

                # Now announce succeeds
                r_ann2 = await client.post(
                    "/v1/events/announce",
                    json={
                        "zone_id": "side_gate",
                        "mode": "styled",
                        "directive": "Politely ask them to step back.",
                        "tone": "firm",
                    },
                    headers=auth,
                )
                assert r_ann2.status_code == 200
                assert r_ann2.json()["ok"] is True
                assert r_ann2.json()["zone_id"] == "side_gate"
            stop_mic.set()

    asyncio.run(_run())


def test_zones_yaml_strict_validation_rejects_bad_types_traversal_duplicates_and_missing_rtsp(
    tmp_path: Path,
) -> None:
    # 1. Malformed YAML wrapped as ValueError
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("zones: [unclosed", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid YAML"):
        load_zones_config(Settings(zones_config_path=bad_yaml))

    # 2. String "false" rejected for half_duplex_mode (must not become True!)
    bad_bool = tmp_path / "bad_bool.yaml"
    bad_bool.write_text(
        """
zones:
  - zone_id: z1
    capabilities: [announce]
    go2rtc_talk_stream: t1
    half_duplex_mode: "false"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="boolean"):
        load_zones_config(Settings(zones_config_path=bad_bool))

    # 3. Float rejected for integer fields
    bad_int = tmp_path / "bad_int.yaml"
    bad_int.write_text(
        """
zones:
  - zone_id: z1
    capabilities: [announce]
    go2rtc_talk_stream: t1
    aec_stream_delay_ms: 120.7
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="integer"):
        load_zones_config(Settings(zones_config_path=bad_int))

    # 4. Duplicate go2rtc_talk_stream rejected across zones
    dup_talk = tmp_path / "dup_talk.yaml"
    dup_talk.write_text(
        """
zones:
  - zone_id: z1
    capabilities: [announce]
    go2rtc_talk_stream: shared_talk
  - zone_id: z2
    capabilities: [announce]
    go2rtc_talk_stream: shared_talk
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate go2rtc_talk_stream"):
        load_zones_config(Settings(zones_config_path=dup_talk))

    # 5. Relative prompt_overlay_path traversal escaping config dir rejected
    outside = tmp_path / "outside.md"
    outside.write_text("escape attempt", encoding="utf-8")
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    trav_yaml = cfg_dir / "zones.yaml"
    trav_yaml.write_text(
        """
zones:
  - zone_id: z1
    capabilities: [announce]
    go2rtc_talk_stream: t1
    prompt_overlay_path: ../outside.md
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes config directory"):
        load_zones_config(Settings(zones_config_path=trav_yaml))

    # 6. Duplex capability without go2rtc_rtsp_url fails closed
    no_rtsp = tmp_path / "no_rtsp.yaml"
    no_rtsp.write_text(
        """
zones:
  - zone_id: side_gate
    capabilities: [duplex, announce]
    go2rtc_talk_stream: side_talk
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="go2rtc_rtsp_url"):
        load_zones_config(Settings(zones_config_path=no_rtsp))


def test_dev_aec_worker_reset_clamping_bool_and_overflow_safety() -> None:
    async def _run() -> None:
        cmd = f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms 160"
        client = WebRtcApmClient(command=cmd, stream_delay_ms=160, require_native_engine=True)
        await client.start()
        try:
            # Bool / string / negative ignored safely without changing delay
            for bad in (True, "90", 12.5):
                resp = await client._request({"type": "reset", "stream_delay_ms": bad})
                assert resp["ok"] is True
                assert resp["result"]["stream_delay_ms"] == 160
            # Huge positive clamped to 500
            resp_hi = await client._request({"type": "reset", "stream_delay_ms": 999999})
            assert resp_hi["ok"] is True
            assert resp_hi["result"]["stream_delay_ms"] == 500
            # Negative clamped to 0
            resp_lo = await client._request({"type": "reset", "stream_delay_ms": -42})
            assert resp_lo["ok"] is True
            assert resp_lo["result"]["stream_delay_ms"] == 0
        finally:
            await client.stop()

    asyncio.run(_run())


def test_rocm_styled_announce_hits_rocm_llm_url() -> None:
    from home_voice_agent.rocm_engine import RocmConversationEngine
    from home_voice_agent.rocm_lock import load_rocm_lock

    seen_urls: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Please leave the parcel here."}}]}
        )

    async def _run() -> None:
        cfg = Settings(
            inference_backend="rocm",
            loom_llm_url="http://127.0.0.1:13321",
            rocm_llm_url="http://127.0.0.1:13331",
            rocm_lock_path=REPO_ROOT / "locks" / "rocm-models.json",
        )
        engine = RocmConversationEngine(
            settings=cfg,
            lock=load_rocm_lock(cfg.rocm_lock_path),
            http_transport=httpx.MockTransport(_handler),
        )
        try:
            text = await engine.generate_styled_announcement(
                directive="Ask delivery driver to leave the parcel.",
                tone="friendly",
                extra_context="Two boxes near the driveway.",
            )
            assert text == "Please leave the parcel here."
            assert seen_urls == ["http://127.0.0.1:13331/v1/chat/completions"]
        finally:
            await engine.aclose()

    asyncio.run(_run())


def test_announce_context_event_id_dedupe_wait_race_and_non_default_isolation(
    tmp_path: Path,
) -> None:
    seen_chat: list[tuple[dict[str, str], dict[str, Any]]] = []
    seen_tts: list[str] = []
    overlay = tmp_path / "gate.md"
    overlay.write_text("Gate persona overlay active.", encoding="utf-8")
    zones_yaml = tmp_path / "zones.yaml"
    zones_yaml.write_text(
        f"""
zones:
  - zone_id: front_door
    display_name: Front Door
    priority: 100
    capabilities: [duplex, announce]
    go2rtc_rtsp_url: rtsp://192.0.2.20:8554/front?audio
    go2rtc_talk_stream: front_talk
    aec_stream_delay_ms: 0
  - zone_id: side_gate
    display_name: Side Gate
    priority: 40
    capabilities: [duplex, announce]
    go2rtc_rtsp_url: rtsp://192.0.2.20:8554/side?audio
    go2rtc_talk_stream: side_talk
    aec_stream_delay_ms: 0
    half_duplex_mode: true
    ha_door_sensor_entity: binary_sensor.side_gate_contact
    ha_camera_entity: camera.side_gate
    prompt_overlay_path: {overlay.name}
  - zone_id: yard_horn
    display_name: Yard Horn
    priority: 10
    capabilities: [announce]
    go2rtc_talk_stream: yard_talk
    aec_stream_delay_ms: 0
  - zone_id: duplex_only
    display_name: Duplex Only
    priority: 50
    capabilities: [duplex]
    go2rtc_rtsp_url: rtsp://192.0.2.20:8554/dup?audio
    go2rtc_talk_stream: dup_talk
    aec_stream_delay_ms: 0
""",
        encoding="utf-8",
    )

    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="loom",
            frigate_mqtt_host="",
            loom_lock_path=LOCK_PATH,
            zones_config_path=zones_yaml,
            aec_worker_command=_make_dev_aec_cmd(),
            aec_stream_delay_ms=0,
            post_playback_echo_tail_ms=80,
        )
        transport = _mock_loom_handler(seen_chat=seen_chat, seen_tts=seen_tts)
        app = create_app(settings=cfg, http_transport=transport)
        stop_mic = asyncio.Event()

        async def _idle_mic():
            await stop_mic.wait()
            if False:
                yield b""

        async with app.router.lifespan_context(app):
            orch = app.state.orchestrator
            plat = app.state.platform
            assert orch is not None
            assert plat is not None
            orch._custom_mic_stream_factory = _idle_mic
            for bridge in orch._zone_bridges.values():
                bridge._webrtc_session_factory = _FakeRtcPeer

            # 1. Non-default announce-only zone MUST NOT inherit front door RTSP/snapshot streams
            yard = orch._zone_bridges["yard_horn"]
            assert yard.rtsp_url == ""
            assert yard.snapshot_stream == ""

            # 2. zone_not_announce_capable rejected
            r_no_ann = await orch.announce(zone_id="duplex_only", mode="verbatim", text="No")
            assert r_no_ann.ok is False
            assert r_no_ann.detail == "zone_not_announce_capable"

            # 3. POST /v1/events/announce forwards context & dedupes event_id
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 55555)),
                base_url="http://127.0.0.1",
            ) as client:
                r1 = await client.post(
                    "/v1/events/announce",
                    json={
                        "zone_id": "side_gate",
                        "mode": "styled",
                        "directive": "Warn person away from the gate.",
                        "tone": "firm",
                        "context": "Person lingered near gate latch at 02:15.",
                        "event_id": "evt-dedupe-1",
                    },
                )
                assert r1.status_code == 200
                assert r1.json()["ok"] is True
                assert r1.json()["detail"] == "announced"
                assert "02:15" in seen_chat[-1][1]["messages"][-1]["content"]
                tts_count = len(seen_tts)

                r_dup = await client.post(
                    "/v1/events/announce",
                    json={
                        "zone_id": "side_gate",
                        "mode": "styled",
                        "directive": "Warn person away from the gate.",
                        "tone": "firm",
                        "context": "Person lingered near gate latch at 02:15.",
                        "event_id": "evt-dedupe-1",
                    },
                )
                assert r_dup.status_code == 200
                assert r_dup.json()["ok"] is True
                assert r_dup.json()["detail"] == "duplicate_event_id"
                assert r_dup.json()["announce_id"] == r1.json()["announce_id"]
                assert len(seen_tts) == tts_count

            # 4. Non-default door isolation: opening front door does NOT block side_gate
            await plat.set_door_open(True)
            ok_side, _ = await orch.start_session(zone_id="side_gate")
            assert ok_side is True
            assert orch._active is not None
            assert orch._active.context.prompt_overlay_text == "Gate persona overlay active."
            s_side = orch.active_session_id
            assert s_side is not None
            # Half-duplex echo-tail settle runs even when aec_stream_delay_ms=0
            orch._active.barge_in.set_echo_window_active(True, render_rms=1000.0)
            t0 = asyncio.get_running_loop().time()
            await orch._drain_closing_utterance(orch._active, orch._active.barge_in.generation_id)
            assert (asyncio.get_running_loop().time() - t0) >= 0.06
            await plat.set_door_open(False)

            # 5. Stale expected_session_id MUST NOT stop active session
            await orch.stop_active_session(reason="stale", expected_session_id="wrong-id")
            assert orch.active_session_id == s_side

            # 6. if_busy="wait" times out while duplex stays active
            r_timeout = await orch.announce(
                zone_id="yard_horn",
                mode="verbatim",
                text="Wait timeout test.",
                if_busy="wait",
                wait_timeout_seconds=0.06,
            )
            assert r_timeout.ok is False
            assert r_timeout.detail == "wait_timeout_busy"

            # 7. if_busy="wait" succeeds once duplex ends (and does not trigger during swap)
            wait_task = asyncio.create_task(
                orch.announce(
                    zone_id="yard_horn",
                    mode="verbatim",
                    text="After session ends.",
                    if_busy="wait",
                    wait_timeout_seconds=2.0,
                )
            )
            await asyncio.sleep(0.05)
            await orch.stop_session_by_id(s_side, reason="done")
            r_wait_ok = await wait_task
            assert r_wait_ok.ok is True
            assert r_wait_ok.detail == "announced"

            # 8. Announce teardown timeout refuses to double-drive bridge
            orch._announce_active_zone_id = "side_gate"
            orch._announce_cancel_event = asyncio.Event()
            orch._announce_done_event = asyncio.Event()  # Never set
            real_wait_for = asyncio.wait_for

            async def _fast_wait_for(aw: Any, timeout: float | None = None) -> Any:  # noqa: ASYNC109
                return await real_wait_for(aw, timeout=0.03 if timeout == 2.0 else timeout)

            orig_wf = asyncio.wait_for
            asyncio.wait_for = _fast_wait_for  # type: ignore[assignment]
            try:
                ok_refused, detail_refused = await orch.start_session(zone_id="side_gate")
                assert ok_refused is False
                assert detail_refused == "announce_teardown_timeout"
            finally:
                asyncio.wait_for = orig_wf
                orch._announce_active_zone_id = None
                orch._announce_cancel_event = None
                orch._announce_done_event.set()

            # 9. ai_disabled cancels announce immediately
            await plat.set_ai_enabled(False)
            r_off = await orch.announce(zone_id="yard_horn", mode="verbatim", text="Blocked.")
            assert r_off.ok is False
            assert r_off.detail == "ai_disabled"
            stop_mic.set()

    asyncio.run(_run())
