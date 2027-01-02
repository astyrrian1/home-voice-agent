from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from collections.abc import AsyncIterator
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


def test_per_zone_model_routing_config_validation_and_public_api(tmp_path: Path) -> None:
    cfg_path = tmp_path / "zones.yaml"
    cfg_path.write_text(
        """
zones:
  - zone_id: front_door
    display_name: Front Door
    capabilities: [duplex, announce]
    go2rtc_rtsp_url: rtsp://192.0.2.10:8554/front?audio
    go2rtc_talk_stream: front_talk
    llm_model: "   "
    tts_model: ""
  - zone_id: primary_suite
    display_name: Primary Suite
    capabilities: [duplex, announce]
    go2rtc_rtsp_url: rtsp://192.0.2.10:8554/suite?audio
    go2rtc_talk_stream: suite_talk
    llm_model: "  qwen3-omni-thinker  "
    tts_model: "  qwen3-omni-speech  "
    tts_voice: chelsie
""",
        encoding="utf-8",
    )
    cfg = Settings(
        passive_mode=True,
        zones_config_path=cfg_path,
        event_api_token=SecretStr("secret-tok"),
    )
    zones = load_zones_config(cfg)
    assert zones[0].llm_model is None
    assert zones[0].tts_model is None
    assert zones[1].llm_model == "qwen3-omni-thinker"
    assert zones[1].tts_model == "qwen3-omni-speech"
    assert zones[1].tts_voice == "chelsie"

    async def _check_api() -> None:
        api_cfg = cfg.model_copy(update={"passive_mode": False})
        plat = StandalonePlatform(settings=api_cfg)
        engine = LoomConversationEngine(
            settings=api_cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=_mock_loom_handler(),
        )
        front_bridge = _FakeZoneBridge("front_talk")
        suite_bridge = _FakeZoneBridge("suite_talk")
        orch = DoorbellOrchestrator(
            settings=api_cfg,
            ha=plat,
            loom=engine,
            go2rtc=front_bridge,
            aec_factory=lambda: _FakeZoneAec(),  # type: ignore[arg-type, return-value]
            mic_stream_factory=lambda: _empty_async_gen(),
            zones=zones,
            zone_bridges={"front_door": front_bridge, "primary_suite": suite_bridge},
        )
        app = create_app(settings=api_cfg)
        app.state.orchestrator = orch
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 55555)),
                base_url="http://127.0.0.1",
            ) as client:
                resp = await client.get("/v1/zones", headers={"Authorization": "Bearer secret-tok"})
                assert resp.status_code == 200
                by_id = {z["zone_id"]: z for z in resp.json()["zones"]}
                assert by_id["front_door"]["llm_model"] is None
                assert by_id["front_door"]["tts_model"] is None
                assert by_id["primary_suite"]["llm_model"] == "qwen3-omni-thinker"
                assert by_id["primary_suite"]["tts_model"] == "qwen3-omni-speech"
                assert by_id["primary_suite"]["tts_voice"] == "chelsie"
        finally:
            await engine.aclose()

    asyncio.run(_check_api())

    for bad_field, bad_val in (
        ("llm_model", "true"),
        ("tts_model", "123"),
        ("llm_model", "[a, b]"),
        ("tts_model", "{a: 1}"),
    ):
        bad_path = tmp_path / f"bad_{bad_field}_{abs(hash(bad_val))}.yaml"
        bad_path.write_text(
            f"""
zones:
  - zone_id: primary_suite
    capabilities: [announce]
    go2rtc_talk_stream: suite_talk
    {bad_field}: {bad_val}
""",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=bad_field):
            load_zones_config(Settings(passive_mode=True, zones_config_path=bad_path))


def test_per_zone_model_routing_runtime_isolation_and_omni_hooks(tmp_path: Path) -> None:
    from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
    from home_voice_agent.loom_lock import load_loom_lock
    from home_voice_agent.settings import DEFAULT_LOCK_PATH

    chat_bodies: list[dict[str, Any]] = []
    tts_bodies: list[dict[str, Any]] = []
    pcm_chunk = b"\x01\x00" * 480

    def _sse(events: list[dict[str, Any]]) -> bytes:
        return (
            b"".join(f"data: {json.dumps(ev)}\n\n".encode() for ev in events) + b"data: [DONE]\n\n"
        )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            chat_bodies.append(body)
            model = body["model"]
            has_tool = any(m.get("role") == "tool" for m in body["messages"])
            # Styled announcement request has no tools.
            if not body.get("tools"):
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "Package at the door."}}]},
                )
            if not has_tool:
                # Simulate empty content + notify_occupants tool call.
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse(
                        [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "call_1",
                                                    "function": {
                                                        "name": "notify_occupants",
                                                        "arguments": json.dumps(
                                                            {"purpose": "delivery"}
                                                        ),
                                                    },
                                                }
                                            ]
                                        }
                                    }
                                ]
                            }
                        ]
                    ),
                )
            # Step 2: test role prefix stripping on Omni and normal text on Gemma.
            reply_text = "Assistant: Thanks, let me check." if "omni" in model else "One moment."
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse([{"choices": [{"delta": {"content": reply_text}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            body = json.loads(request.content.decode("utf-8"))
            tts_bodies.append(body)
            return httpx.Response(200, content=pcm_chunk)
        return httpx.Response(404)

    async def _run() -> None:
        settings = Settings(
            passive_mode=False,
            home_platform="standalone",
            media_transport="null",
            aec_require_native_engine=False,
            loom_speech_url="http://127.0.0.1:13320",
            loom_llm_url="http://127.0.0.1:13321",
            loom_tts_url="http://127.0.0.1:13320",
            loom_tts_model="Qwen/Qwen3-TTS-12Hz-1.7B",
            loom_tts_voice="aiden",
            loom_tts_supports_instructions=False,
            loom_tts_tone_voices={
                "friendly": "aiden",
                "firm": "gravelly",
                "neutral": "aiden",
            },
            loom_audio_input_enabled=False,
            live_vision_greeting=False,
        )
        lock = load_loom_lock(DEFAULT_LOCK_PATH)
        engine = LoomConversationEngine(
            settings=settings,
            lock=lock,
            http_transport=httpx.MockTransport(handler),
        )
        engine.llm_model_id = "google/gemma-4-E4B-it"
        engine.tts_model_id = "Qwen/Qwen3-TTS-12Hz-1.7B"

        try:
            # 1. Default zone (no overrides): Gemma spoken-first prompt, None Step-2 content, Qwen3-TTS tone_voices active.
            gemma_ctx = LoomSessionContext(session_id="s-front", zone_id="front_door")
            gemma_res = await engine.run_visitor_turn(
                ctx=gemma_ctx,
                pcm16_16k=b"\x00\x00" * 1600,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Hello, I have a delivery.",
            )
            assert gemma_res.assistant_reply == "One moment."
            gemma_step1, gemma_step2 = chat_bodies[0], chat_bodies[1]
            assert gemma_step1["model"] == "google/gemma-4-E4B-it"
            assert gemma_step1["chat_template_kwargs"] == {"enable_thinking": False}
            assert "QWEN3-OMNI GUARDRAILS:" not in gemma_step1["messages"][0]["content"]
            gemma_asst = next(m for m in gemma_step2["messages"] if m.get("tool_calls"))
            assert gemma_asst["content"] is None
            gemma_tool = next(m for m in gemma_step2["messages"] if m.get("role") == "tool")
            assert "next_action" not in json.loads(gemma_tool["content"])
            assert tts_bodies[-1]["model"] == "Qwen/Qwen3-TTS-12Hz-1.7B"
            assert tts_bodies[-1]["voice"] == "aiden"

            # 2. Primary suite Omni + Wave 7 Speech override: Qwen3-Omni hooks + tone_voices isolated.
            chat_bodies.clear()
            tts_bodies.clear()
            omni_ctx = LoomSessionContext(
                session_id="s-suite",
                zone_id="primary_suite",
                llm_model="qwen3-omni-thinker",
                tts_model="qwen3-omni-speech",
                tts_voice="chelsie",
            )
            omni_res = await engine.run_visitor_turn(
                ctx=omni_ctx,
                pcm16_16k=b"\x00\x00" * 1600,
                generation_id=2,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Hi, I have a delivery.",
            )
            assert omni_res.assistant_reply == "Thanks, let me check."
            omni_step1, omni_step2 = chat_bodies[0], chat_bodies[1]
            assert omni_step1["model"] == "qwen3-omni-thinker"
            assert "chat_template_kwargs" not in omni_step1
            assert "QWEN3-OMNI GUARDRAILS:" in omni_step1["messages"][0]["content"]
            omni_asst = next(m for m in omni_step2["messages"] if m.get("tool_calls"))
            assert omni_asst["content"] == ""
            omni_tool = next(m for m in omni_step2["messages"] if m.get("role") == "tool")
            assert "next_action" in json.loads(omni_tool["content"])
            assert tts_bodies[-1]["model"] == "qwen3-omni-speech"
            assert tts_bodies[-1]["voice"] == "chelsie"

            # Verify inline tone cue cannot leak global aiden onto qwen3-omni-speech.
            voice_ov, _ = engine._resolve_inline_tone_voice_and_atempo(omni_ctx, "friendly")
            assert voice_ov == "chelsie"

            # 3. Config A: qwen3-omni-thinker + global Qwen3-TTS aiden.
            tts_bodies.clear()
            cfg_a_ctx = LoomSessionContext(
                session_id="s-suite-a",
                zone_id="primary_suite",
                llm_model="qwen3-omni-thinker",
                tts_model="Qwen/Qwen3-TTS-12Hz-1.7B",
                tts_voice="aiden",
            )
            await engine.stream_tts_clause(
                "Hello from config A.",
                generation_id=3,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                voice_override="aiden",
                tts_model_override=cfg_a_ctx.tts_model,
            )
            assert tts_bodies[-1]["model"] == "Qwen/Qwen3-TTS-12Hz-1.7B"
            assert tts_bodies[-1]["voice"] == "aiden"

            # 4. Orchestrator cached-greeting isolation & announce routing.
            plat = StandalonePlatform(settings=settings)
            front_zone = VoiceZoneConfig(
                zone_id="front_door",
                display_name="Front Door",
                capabilities=frozenset({"duplex", "announce"}),
                aec_stream_delay_ms=0,
            )
            suite_zone = VoiceZoneConfig(
                zone_id="primary_suite",
                display_name="Primary Suite",
                capabilities=frozenset({"duplex", "announce"}),
                aec_stream_delay_ms=0,
                llm_model="qwen3-omni-thinker",
                tts_model="qwen3-omni-speech",
                tts_voice="chelsie",
            )
            front_bridge = _FakeZoneBridge("front_talk")
            suite_bridge = _FakeZoneBridge("suite_talk")
            stop_mic = asyncio.Event()

            async def _hold_mic() -> AsyncIterator[bytes]:
                await stop_mic.wait()
                if False:
                    yield b""

            orch = DoorbellOrchestrator(
                settings=settings,
                ha=plat,
                loom=engine,
                go2rtc=front_bridge,
                aec_factory=lambda: _FakeZoneAec(),  # type: ignore[arg-type, return-value]
                mic_stream_factory=_hold_mic,
                zones=(front_zone, suite_zone),
                zone_bridges={"front_door": front_bridge, "primary_suite": suite_bridge},
            )
            # No cached greeting yet: primary_suite live greeting must NOT populate global cache.
            tts_bodies.clear()
            ok_suite, _ = await orch.start_session(zone_id="primary_suite")
            assert ok_suite is True
            assert orch._active is not None
            if orch._active.turn_task is not None:
                await orch._active.turn_task
            assert tts_bodies[-1]["model"] == "qwen3-omni-speech"
            assert tts_bodies[-1]["voice"] == "chelsie"
            assert orch._cached_greeting_pcm24k == b""
            await orch.stop_active_session(reason="done")

            # Seed default front_door greeting cache; primary_suite must still bypass it.
            orch._cached_greeting_pcm24k = b"\x02\x00" * 480
            tts_bodies.clear()
            ok_front, _ = await orch.start_session(zone_id="front_door")
            assert ok_front is True
            assert tts_bodies == []  # used cached greeting
            await orch.stop_active_session(reason="done")

            ok_suite2, _ = await orch.start_session(zone_id="primary_suite")
            assert ok_suite2 is True
            assert orch._active is not None
            if orch._active.turn_task is not None:
                await orch._active.turn_task
            assert tts_bodies[-1]["model"] == "qwen3-omni-speech"
            assert tts_bodies[-1]["voice"] == "chelsie"
            await orch.stop_active_session(reason="done")

            # Announce on primary_suite with friendly/neutral must NOT leak aiden.
            chat_bodies.clear()
            tts_bodies.clear()
            ann_res = await orch.announce(
                zone_id="primary_suite",
                mode="styled",
                directive="Let them know a package arrived.",
                tone="friendly",
            )
            assert ann_res.ok is True
            assert chat_bodies[-1]["model"] == "qwen3-omni-thinker"
            assert tts_bodies[-1]["model"] == "qwen3-omni-speech"
            assert tts_bodies[-1]["voice"] == "chelsie"

            ann_verb = await orch.announce(
                zone_id="primary_suite",
                mode="verbatim",
                text="Test verbatim.",
                tone="neutral",
            )
            assert ann_verb.ok is True
            assert tts_bodies[-1]["model"] == "qwen3-omni-speech"
            assert tts_bodies[-1]["voice"] == "chelsie"

            # Announce on front_door continues using global model + tone_voices.
            tts_bodies.clear()
            ann_front = await orch.announce(
                zone_id="front_door",
                mode="verbatim",
                text="Front door test.",
                tone="firm",
            )
            assert ann_front.ok is True
            assert tts_bodies[-1]["model"] == "Qwen/Qwen3-TTS-12Hz-1.7B"
            assert tts_bodies[-1]["voice"] == "gravelly"

            # Config A via announce: llm_model=qwen3-omni-thinker + tts_model==global keeps tone_voices active.
            cfg_a_zone = VoiceZoneConfig(
                zone_id="suite_cfg_a",
                display_name="Suite Config A",
                capabilities=frozenset({"duplex", "announce"}),
                aec_stream_delay_ms=0,
                llm_model="qwen3-omni-thinker",
                tts_model="Qwen/Qwen3-TTS-12Hz-1.7B",
                tts_voice="aiden",
            )
            orch._zones["suite_cfg_a"] = cfg_a_zone
            orch._zone_bridges["suite_cfg_a"] = _FakeZoneBridge("suite_a_talk")
            tts_bodies.clear()
            ann_cfg_a = await orch.announce(
                zone_id="suite_cfg_a",
                mode="verbatim",
                text="Config A firm test.",
                tone="firm",
            )
            assert ann_cfg_a.ok is True
            assert tts_bodies[-1]["model"] == "Qwen/Qwen3-TTS-12Hz-1.7B"
            assert tts_bodies[-1]["voice"] == "gravelly"

            # HIGH #5: _speak_owner_utterance on cold context adapts Omni prompt and leaves Gemma untouched.
            ok_suite_owner, _ = await orch.start_session(zone_id="primary_suite")
            assert ok_suite_owner is True
            assert orch._active is not None
            orch._active.context.messages.clear()
            suite_gen = orch._active.barge_in.begin_assistant_turn()
            await orch._speak_owner_utterance(orch._active, "One moment please.", suite_gen)
            assert "QWEN3-OMNI GUARDRAILS:" in orch._active.context.messages[0]["content"]
            await orch.stop_active_session(reason="done")

            ok_front_owner, _ = await orch.start_session(zone_id="front_door")
            assert ok_front_owner is True
            assert orch._active is not None
            orch._active.context.messages.clear()
            front_gen = orch._active.barge_in.begin_assistant_turn()
            await orch._speak_owner_utterance(orch._active, "One moment please.", front_gen)
            assert "QWEN3-OMNI GUARDRAILS:" not in orch._active.context.messages[0]["content"]
            await orch.stop_active_session(reason="done")
            stop_mic.set()
        finally:
            stop_mic.set()
            await engine.aclose()

    asyncio.run(_run())


def test_per_zone_omni_trailing_clause_agent_event_and_think_stripping() -> None:
    from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
    from home_voice_agent.loom_lock import load_loom_lock
    from home_voice_agent.settings import DEFAULT_LOCK_PATH

    chat_bodies: list[dict[str, Any]] = []
    tts_bodies: list[dict[str, Any]] = []
    mode: dict[str, str] = {"kind": "trailing"}

    def _sse(events: list[dict[str, Any]]) -> bytes:
        return (
            b"".join(f"data: {json.dumps(ev)}\n\n".encode() for ev in events) + b"data: [DONE]\n\n"
        )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            chat_bodies.append(body)
            if mode["kind"] == "styled":
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": "<think>internal</think>Assistant: Please leave it there."
                                }
                            }
                        ]
                    },
                )
            if mode["kind"] == "agent_event":
                has_tool = any(m.get("role") == "tool" for m in body["messages"])
                if not has_tool:
                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        content=_sse(
                            [
                                {
                                    "choices": [
                                        {
                                            "delta": {
                                                "tool_calls": [
                                                    {
                                                        "index": 0,
                                                        "id": "call_ev",
                                                        "function": {
                                                            "name": "end_session",
                                                            "arguments": "{}",
                                                        },
                                                    }
                                                ]
                                            }
                                        }
                                    ]
                                }
                            ]
                        ),
                    )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse([{"choices": [{"delta": {"content": ""}}]}]),
                )
            # "trailing" and "greeting": single-step reply with no terminating punctuation/newline flush.
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse(
                    [
                        {
                            "choices": [
                                {"delta": {"content": "<think>hmm</think>Assistant: Sure thing"}}
                            ]
                        }
                    ]
                ),
            )
        if request.url.path == "/v1/audio/speech":
            tts_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, content=b"\x01\x00" * 160)
        return httpx.Response(404)

    async def _run() -> None:
        settings = Settings(
            passive_mode=True,
            loom_tts_model="Qwen/Qwen3-TTS-12Hz-1.7B",
            loom_tts_voice="aiden",
            loom_tts_supports_instructions=False,
            loom_tts_tone_voices={"friendly": "aiden", "neutral": "aiden"},
            loom_audio_input_enabled=False,
        )
        engine = LoomConversationEngine(
            settings=settings,
            lock=load_loom_lock(DEFAULT_LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        try:
            ctx = LoomSessionContext(
                session_id="s-suite-trail",
                zone_id="primary_suite",
                llm_model="qwen3-omni-thinker",
                tts_model="qwen3-omni-speech",
                tts_voice="chelsie",
            )
            # CRITICAL #1: Step-1 trailing clause routes to qwen3-omni-speech / chelsie.
            res = await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=b"\x00\x00" * 1600,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Thanks!",
            )
            assert res.assistant_reply == "Sure thing"
            assert tts_bodies[-1]["model"] == "qwen3-omni-speech"
            assert tts_bodies[-1]["voice"] == "chelsie"
            assert tts_bodies[-1]["input"] == "Sure thing"

            # HIGH #4: run_live_vision_greeting strips <think> and Assistant: for Omni.
            mode["kind"] = "greeting"
            tts_bodies.clear()
            g_ctx = LoomSessionContext(
                session_id="s-suite-greet",
                zone_id="primary_suite",
                llm_model="qwen3-omni-thinker",
                tts_model="qwen3-omni-speech",
                tts_voice="chelsie",
            )
            g_res = await engine.run_live_vision_greeting(
                ctx=g_ctx,
                snapshot_jpeg=None,
                generation_id=2,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
            )
            assert g_res.assistant_reply == "Sure thing"
            assert tts_bodies[-1]["model"] == "qwen3-omni-speech"
            assert tts_bodies[-1]["voice"] == "chelsie"
            assert tts_bodies[-1]["input"] == "Sure thing"

            # HIGH #4: generate_styled_announcement strips <think> and Assistant: for Omni.
            mode["kind"] = "styled"
            styled = await engine.generate_styled_announcement(
                directive="Tell them where to leave it.",
                llm_model_override="qwen3-omni-thinker",
            )
            assert styled == "Please leave it there."

            # HIGH #3: run_agent_event sends next_action in Step 2 and triggers empty-reply fallback.
            mode["kind"] = "agent_event"
            chat_bodies.clear()
            tts_bodies.clear()
            ev_ctx = LoomSessionContext(
                session_id="s-suite-ev",
                zone_id="primary_suite",
                llm_model="qwen3-omni-thinker",
                tts_model="qwen3-omni-speech",
                tts_voice="chelsie",
            )
            ev_res = await engine.run_agent_event(
                ctx=ev_ctx,
                event_text="[Event: owner said decline and close.]",
                generation_id=3,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
            )
            assert ev_res.end_session_requested is True
            step2_tool = next(m for m in chat_bodies[1]["messages"] if m.get("role") == "tool")
            assert "next_action" in json.loads(step2_tool["content"])
            assert "not interested" in ev_res.assistant_reply.lower()
            assert tts_bodies[-1]["model"] == "qwen3-omni-speech"
            assert tts_bodies[-1]["voice"] == "chelsie"

            # Empty live vision greeting falls back to resolved_greeting_text() on zone TTS.
            mode["kind"] = "agent_event"
            tts_bodies.clear()
            empty_g_ctx = LoomSessionContext(
                session_id="s-suite-greet-empty",
                zone_id="primary_suite",
                llm_model="qwen3-omni-thinker",
                tts_model="qwen3-omni-speech",
                tts_voice="chelsie",
            )
            empty_g_res = await engine.run_live_vision_greeting(
                ctx=empty_g_ctx,
                snapshot_jpeg=None,
                generation_id=4,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
            )
            assert empty_g_res.assistant_reply
            assert tts_bodies[-1]["model"] == "qwen3-omni-speech"
            assert tts_bodies[-1]["voice"] == "chelsie"
        finally:
            await engine.aclose()

    asyncio.run(_run())


def test_qwen3_omni_empty_post_tool_fallback_on_per_zone_engine() -> None:
    from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
    from home_voice_agent.loom_lock import load_loom_lock
    from home_voice_agent.settings import DEFAULT_LOCK_PATH

    def _sse(events: list[dict[str, Any]]) -> bytes:
        return (
            b"".join(f"data: {json.dumps(ev)}\n\n".encode() for ev in events) + b"data: [DONE]\n\n"
        )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            has_tool = any(m.get("role") == "tool" for m in body["messages"])
            if not has_tool:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_sse(
                        [
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "call_1",
                                                    "function": {
                                                        "name": "notify_occupants",
                                                        "arguments": json.dumps(
                                                            {"purpose": "package delivery"}
                                                        ),
                                                    },
                                                }
                                            ]
                                        }
                                    }
                                ]
                            }
                        ]
                    ),
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse([{"choices": [{"delta": {"content": ""}}]}]),
            )
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x01\x00" * 160)
        return httpx.Response(404)

    async def _run() -> None:
        engine = LoomConversationEngine(
            settings=Settings(passive_mode=True, loom_audio_input_enabled=False),
            lock=load_loom_lock(DEFAULT_LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        try:
            ctx = LoomSessionContext(session_id="s-omni-empty", llm_model="qwen3-omni-thinker")
            res = await engine.run_visitor_turn(
                ctx=ctx,
                pcm16_16k=b"\x00\x00" * 1600,
                generation_id=1,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Tengo un paquete.",
            )
            assert res.notification is not None
            assert "avisé" in res.assistant_reply.lower()
        finally:
            await engine.aclose()

    asyncio.run(_run())


class _FakeZoneBridge:
    def __init__(self, talk_stream: str) -> None:
        self._talk_stream = talk_stream

    @property
    def talk_drain_connecting(self) -> bool:
        return False

    @property
    def talk_drain_failed(self) -> bool:
        return False

    def describe_streams(self) -> dict[str, str]:
        return {"talk_stream": self._talk_stream}

    async def iter_mic_pcm16_16k(self) -> AsyncIterator[bytes]:
        if False:
            yield b""

    async def ensure_talk_drain(
        self,
        _session_id: str,
        *,
        epoch: int,
        on_talk_ready: Any,
        speaker_queue: Any,
        request_inbound_audio: bool = True,
    ) -> bool:
        del epoch, speaker_queue, request_inbound_audio
        on_talk_ready()
        return True

    async def stop_talk_drain(self) -> None:
        return None

    async def fetch_snapshot_jpeg(self) -> bytes | None:
        return None

    async def aclose(self) -> None:
        return None


class _FakeZoneAec:
    stream_delay_ms = 0

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def reset(self, *, stream_delay_ms: int | None = None) -> None:
        if stream_delay_ms is not None:
            self.stream_delay_ms = stream_delay_ms

    async def process_capture(self, pcm16_16k: bytes, *, sample_rate: int = 16000) -> Any:
        del sample_rate
        return AecCaptureFrame(
            pcm16_16k=pcm16_16k,
            engine="native_webrtc_apm",
            reference_ready=True,
            capture_peak=0,
            capture_rms=0,
            output_peak=0,
            output_rms=0,
            residual_echo_ratio=0.0,
            erle_db=0.0,
            residual_echo_likelihood=0.0,
            voice_detected=False,
            suppressed=False,
            delay_ms=0,
            divergent_filter_fraction=0.0,
        )


async def _empty_async_gen() -> AsyncIterator[bytes]:
    if False:
        yield b""
