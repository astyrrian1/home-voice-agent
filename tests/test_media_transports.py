from __future__ import annotations

import asyncio
import io
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from home_voice_agent.cli import build_redacted_config_summary
from home_voice_agent.main import create_app
from home_voice_agent.media_transports import (
    DirectRtspMediaTransport,
    NullMediaTransport,
    build_zone_transport,
)
from home_voice_agent.settings import Settings, _load_profile_yaml
from home_voice_agent.speaker_queue import DoorbellSpeakerQueue
from home_voice_agent.zones import VoiceZoneConfig, load_zones_config

REPO_ROOT = Path(__file__).resolve().parents[1]
STANDALONE_ZONES = REPO_ROOT / "zones.standalone.example.yaml"


def _minimal_jpeg() -> bytes:
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


def test_settings_media_transport_and_secret_rejection(tmp_path: Path) -> None:
    default_cfg = Settings(_env_file=None)  # type: ignore[call-arg]
    assert default_cfg.media_transport == "go2rtc"

    rtsp_cfg = Settings(_env_file=None, media_transport="rtsp_direct")  # type: ignore[call-arg]
    assert rtsp_cfg.media_transport == "rtsp_direct"

    null_cfg = Settings(_env_file=None, media_transport="null")  # type: ignore[call-arg]
    assert null_cfg.media_transport == "null"

    for secret_key in ("snapshot_auth_token", "media_talk_webhook_token"):
        overlay = tmp_path / f"ov_{secret_key}"
        overlay.mkdir()
        (overlay / "profile.yaml").write_text(f"{secret_key}: oops-secret\n", encoding="utf-8")
        with pytest.raises(ValueError, match=secret_key):
            _load_profile_yaml(overlay, Settings)


def test_zones_neutral_aliases_and_non_go2rtc_validation(tmp_path: Path) -> None:
    zones_file = tmp_path / "zones.yaml"
    zones_file.write_text(
        """
zones:
  - zone_id: front_cam
    display_name: Front Cam
    media_transport: rtsp_direct
    capabilities: [duplex, announce]
    audio_input_url: rtsp://198.51.100.10:554/audio
    snapshot_url: https://cam.example.test/front.jpg
    talk_webhook_url: https://hooks.example.test/talk
  - zone_id: virtual_kiosk
    display_name: Virtual Kiosk
    media_transport: "null"
    capabilities: [announce]
  - zone_id: legacy_go2rtc
    display_name: Legacy Porch
    media_transport: go2rtc
    capabilities: [duplex, announce]
    go2rtc_rtsp_url: rtsp://198.51.100.20:8554/porch?audio
    talk_target: porch_agent_talk
""",
        encoding="utf-8",
    )
    cfg = Settings(_env_file=None, zones_config_path=zones_file)  # type: ignore[call-arg]
    zones = load_zones_config(cfg)
    assert len(zones) == 3

    by_id = {z.zone_id: z for z in zones}
    assert by_id["front_cam"].media_transport == "rtsp_direct"
    assert by_id["front_cam"].go2rtc_rtsp_url == "rtsp://198.51.100.10:554/audio"
    assert by_id["front_cam"].snapshot_url == "https://cam.example.test/front.jpg"
    assert by_id["front_cam"].talk_webhook_url == "https://hooks.example.test/talk"
    assert by_id["front_cam"].to_public_dict()["media_transport"] == "rtsp_direct"

    assert by_id["virtual_kiosk"].media_transport == "null"
    assert by_id["virtual_kiosk"].go2rtc_talk_stream == ""

    assert by_id["legacy_go2rtc"].media_transport == "go2rtc"
    assert by_id["legacy_go2rtc"].go2rtc_talk_stream == "porch_agent_talk"

    # go2rtc zone missing talk target must still fail loudly
    bad_go2rtc = tmp_path / "bad_go2rtc.yaml"
    bad_go2rtc.write_text(
        """
zones:
  - zone_id: porch
    media_transport: go2rtc
    capabilities: [announce]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="go2rtc_talk_stream"):
        load_zones_config(Settings(_env_file=None, zones_config_path=bad_go2rtc))  # type: ignore[call-arg]

    # Invalid media_transport rejected
    bad_transport = tmp_path / "bad_transport.yaml"
    bad_transport.write_text(
        """
zones:
  - zone_id: porch
    media_transport: sip_magic
    capabilities: [announce]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="media_transport"):
        load_zones_config(Settings(_env_file=None, zones_config_path=bad_transport))  # type: ignore[call-arg]

    # Non-http(s) snapshot_url / talk_webhook_url rejected
    bad_snap = tmp_path / "bad_snap.yaml"
    bad_snap.write_text(
        """
zones:
  - zone_id: porch
    media_transport: rtsp_direct
    capabilities: [announce]
    snapshot_url: file:///etc/passwd
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="snapshot_url"):
        load_zones_config(Settings(_env_file=None, zones_config_path=bad_snap))  # type: ignore[call-arg]

    bad_talk = tmp_path / "bad_talk.yaml"
    bad_talk.write_text(
        """
zones:
  - zone_id: porch
    media_transport: rtsp_direct
    capabilities: [announce]
    talk_webhook_url: ftp://hooks.example.test/talk
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="talk_webhook_url"):
        load_zones_config(Settings(_env_file=None, zones_config_path=bad_talk))  # type: ignore[call-arg]


def test_direct_rtsp_transport_snapshot_and_talk_webhook() -> None:
    async def _run() -> None:
        snap_requests: list[tuple[str, str | None]] = []
        talk_requests: list[dict[str, Any]] = []
        jpg = _minimal_jpeg()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET":
                snap_requests.append((str(request.url), request.headers.get("authorization")))
                if "ok.jpg" in str(request.url):
                    return httpx.Response(200, content=jpg)
                if "notjpeg.jpg" in str(request.url):
                    return httpx.Response(200, content=b"<html>nope</html>")
                return httpx.Response(404)
            talk_requests.append(
                {
                    "url": str(request.url),
                    "auth": request.headers.get("authorization"),
                    "content_type": request.headers.get("content-type"),
                    "zone_id": request.headers.get("x-zone-id"),
                    "session_id": request.headers.get("x-session-id"),
                    "body": request.content,
                }
            )
            return httpx.Response(200, json={"ok": True})

        mock = httpx.MockTransport(handler)
        transport = DirectRtspMediaTransport(
            zone_id="front_cam",
            audio_input_url="rtsp://198.51.100.10:554/audio",
            snapshot_url="https://cam.example.test/ok.jpg",
            snapshot_auth_token="snap-tok",
            talk_webhook_url="https://hooks.example.test/talk",
            talk_webhook_token="talk-tok",
            passive_mode=False,
            http_transport=mock,
        )
        assert await transport.fetch_snapshot_jpeg() == jpg
        assert snap_requests[0] == ("https://cam.example.test/ok.jpg", "Bearer snap-tok")

        # Non-JPEG, 404, and non-http(s) return None cleanly
        for bad_url in (
            "https://cam.example.test/notjpeg.jpg",
            "https://cam.example.test/missing.jpg",
            "file:///etc/passwd",
        ):
            bad_t = DirectRtspMediaTransport(
                zone_id="front_cam",
                snapshot_url=bad_url,
                passive_mode=False,
                http_transport=mock,
            )
            assert await bad_t.fetch_snapshot_jpeg() is None
            await bad_t.aclose()

        # ensure_talk_drain marks ready, batches non-silent frames into 24 kHz mono WAV, and POSTs
        ready_called = False
        queue = DoorbellSpeakerQueue(
            session_id="sess-42", pace_realtime=False, wait_for_talk_ready=True
        )
        # 200 ms tone + close triggers EOF flush
        tone_frame = b"\x00\x04" * 480  # 480 samples = 20 ms at 24 kHz, RMS=1024
        queue.enqueue_pcm24k(tone_frame * 5, generation_id=1)
        queue.mark_generation_eof(generation_id=1)

        def _set_flag() -> None:
            nonlocal ready_called
            ready_called = True

        started = await transport.ensure_talk_drain(
            "sess-42",
            epoch=0,
            on_talk_ready=_set_flag,
            speaker_queue=queue,
            request_inbound_audio=False,
        )
        assert started is True
        assert ready_called is True
        await asyncio.sleep(0.05)
        queue.close()
        await transport.stop_talk_drain()
        await transport.aclose()

        assert len(talk_requests) == 1
        req = talk_requests[0]
        assert req["url"] == "https://hooks.example.test/talk"
        assert req["auth"] == "Bearer talk-tok"
        assert req["content_type"] == "audio/wav"
        assert req["zone_id"] == "front_cam"
        assert req["session_id"] == "sess-42"
        assert req["body"].startswith(b"RIFF")
        with wave.open(io.BytesIO(req["body"]), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 24000
            assert wf.getnframes() > 0

        # Without talk_webhook_url, still drains queue cleanly without HTTP calls
        no_hook = DirectRtspMediaTransport(
            zone_id="front_cam", passive_mode=False, http_transport=mock
        )
        q2 = DoorbellSpeakerQueue(session_id="sess-43", pace_realtime=False)
        q2.enqueue_pcm24k(tone_frame * 2, generation_id=1)
        q2.mark_generation_eof(generation_id=1)
        assert await no_hook.ensure_talk_drain("sess-43", speaker_queue=q2) is True
        q2.close()
        await no_hook.stop_talk_drain()
        await no_hook.aclose()
        assert len(talk_requests) == 1

    asyncio.run(_run())


def test_null_media_transport_drains_and_returns_no_mic() -> None:
    async def _run() -> None:
        transport = NullMediaTransport(zone_id="virtual", passive_mode=False)
        assert await transport.fetch_snapshot_jpeg() is None
        chunks = [chunk async for chunk in transport.iter_mic_pcm16_16k()]
        assert chunks == []

        ready = False

        def on_ready() -> None:
            nonlocal ready
            ready = True

        queue = DoorbellSpeakerQueue(
            session_id="sess-null", pace_realtime=False, wait_for_talk_ready=True
        )
        queue.enqueue_pcm24k(b"\x00\x02" * 480, generation_id=1)
        queue.mark_generation_eof(generation_id=1)
        assert await transport.ensure_talk_drain(
            "sess-null", on_talk_ready=on_ready, speaker_queue=queue
        )
        assert ready is True
        queue.close()
        await transport.stop_talk_drain()
        await transport.aclose()

    asyncio.run(_run())


def test_main_wires_non_go2rtc_transports_and_standalone_example_config_check() -> None:
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        home_platform="standalone",
        inference_backend="openai_compat",
        media_transport="null",
        frigate_mqtt_host="",
        zones_config_path=STANDALONE_ZONES,
        snapshot_auth_token=SecretStr("secret-snap-value-123"),
        media_talk_webhook_token=SecretStr("secret-talk-value-456"),
    )
    zones = load_zones_config(cfg)
    assert any(z.media_transport == "rtsp_direct" for z in zones)
    assert any(z.media_transport == "null" for z in zones)

    by_id = {z.zone_id: z for z in zones}
    rtsp_t = build_zone_transport(by_id["front_entry"], cfg, is_default=True)
    null_t = build_zone_transport(by_id["silent_kiosk"], cfg, is_default=False)
    assert isinstance(rtsp_t, DirectRtspMediaTransport)
    assert isinstance(null_t, NullMediaTransport)

    # Confirm explicit go2rtc zone still builds Go2RtcBridge
    from home_voice_agent.go2rtc_bridge import Go2RtcBridge

    go2_zone = VoiceZoneConfig(
        zone_id="porch",
        display_name="Porch",
        media_transport="go2rtc",
        go2rtc_rtsp_url="rtsp://192.0.2.20:8554/porch?audio",
        go2rtc_talk_stream="porch_talk",
    )
    assert isinstance(build_zone_transport(go2_zone, cfg, is_default=False), Go2RtcBridge)

    summary = build_redacted_config_summary(cfg)
    assert summary["media_transport"] == "null"
    assert summary["secrets_configured"]["snapshot_auth_token"] is True
    assert summary["secrets_configured"]["media_talk_webhook_token"] is True
    rendered = str(summary)
    assert "secret-snap-value-123" not in rendered
    assert "secret-talk-value-456" not in rendered

    app = create_app(settings=cfg)
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        hz = client.get("/healthz")
        assert hz.status_code == 200
        assert hz.json()["media_transport"] == "null"


def test_tier2_media_transport_edge_cases() -> None:
    from home_voice_agent.dsp import comfort_wakeup_frame, pcm16_rms
    from home_voice_agent.media_transports import _SILENCE_RMS_THRESHOLD
    from home_voice_agent.zones import default_zone_from_settings

    # 1. comfort_wakeup_frame(peak=36) RMS must stay below silence flush threshold
    assert pcm16_rms(comfort_wakeup_frame(peak=36)) < _SILENCE_RMS_THRESHOLD

    # 2. default_zone_from_settings must NOT leak placeholder go2rtc_rtsp_url into rtsp_direct/null
    rtsp_default = default_zone_from_settings(
        Settings(_env_file=None, media_transport="rtsp_direct", audio_input_url="")  # type: ignore[call-arg]
    )
    assert rtsp_default.go2rtc_rtsp_url == ""
    assert rtsp_default.go2rtc_talk_stream == ""

    # 3. Non-http(s) SNAPSHOT_URL / MEDIA_TALK_WEBHOOK_URL rejected even without zones.yaml
    with pytest.raises(ValueError, match="snapshot_url"):
        default_zone_from_settings(
            Settings(
                _env_file=None, media_transport="rtsp_direct", snapshot_url="file:///etc/passwd"
            )  # type: ignore[call-arg]
        )

    async def _run() -> None:
        # 4. passive_mode=True performs zero HTTP calls and spawns zero drain tasks
        passive_calls = 0

        def fail_handler(_req: httpx.Request) -> httpx.Response:
            nonlocal passive_calls
            passive_calls += 1
            return httpx.Response(500)

        passive_t = DirectRtspMediaTransport(
            zone_id="p",
            snapshot_url="https://cam.example.test/ok.jpg",
            talk_webhook_url="https://hooks.example.test/talk",
            passive_mode=True,
            http_transport=httpx.MockTransport(fail_handler),
        )
        assert await passive_t.fetch_snapshot_jpeg() is None
        assert (
            await passive_t.ensure_talk_drain(
                "s", speaker_queue=DoorbellSpeakerQueue(session_id="s")
            )
            is False
        )
        assert passive_calls == 0
        await passive_t.aclose()

        # 5. HTTP 500 sets talk_drain_failed=True, stop_talk_drain resets it to False
        err_t = DirectRtspMediaTransport(
            zone_id="e",
            talk_webhook_url="https://hooks.example.test/fail",
            passive_mode=False,
            http_transport=httpx.MockTransport(lambda _req: httpx.Response(500)),
        )
        q = DoorbellSpeakerQueue(session_id="s-err", pace_realtime=False)
        q.enqueue_pcm24k((b"\x00\x04" * 480) * 3, generation_id=1)
        q.mark_generation_eof(generation_id=1)
        await err_t.ensure_talk_drain("s-err", speaker_queue=q)
        await asyncio.sleep(0.05)
        q.close()
        assert err_t.talk_drain_failed is True
        await err_t.stop_talk_drain()
        assert err_t.talk_drain_failed is False
        await err_t.aclose()

        # 6. Cancel during in-flight POST does NOT re-POST the same buffer a second time
        post_count = 0
        post_started = asyncio.Event()

        async def slow_handler(_req: httpx.Request) -> httpx.Response:
            nonlocal post_count
            post_count += 1
            post_started.set()
            await asyncio.sleep(2.0)
            return httpx.Response(200)

        slow_t = DirectRtspMediaTransport(
            zone_id="slow",
            talk_webhook_url="https://hooks.example.test/slow",
            talk_webhook_timeout_seconds=5.0,
            passive_mode=False,
            http_transport=httpx.MockTransport(slow_handler),
        )
        q_slow = DoorbellSpeakerQueue(session_id="s-slow", pace_realtime=False)
        q_slow.enqueue_pcm24k((b"\x00\x04" * 480) * 2, generation_id=1)
        q_slow.mark_generation_eof(generation_id=1)
        await slow_t.ensure_talk_drain("s-slow", speaker_queue=q_slow)
        await asyncio.wait_for(post_started.wait(), timeout=1.0)
        q_slow.close()
        await slow_t.stop_talk_drain()
        assert post_count == 1
        await slow_t.aclose()

    asyncio.run(_run())
