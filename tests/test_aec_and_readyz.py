from __future__ import annotations

import asyncio
import math
import os
import struct
import sys
from pathlib import Path

import httpx
import pytest

from home_voice_agent.aec import AecUnavailableError, WebRtcApmClient
from home_voice_agent.main import create_app
from home_voice_agent.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def _sine_pcm16(freq_hz: float, sample_rate: int, duration_ms: int, amplitude: int = 8000) -> bytes:
    count = sample_rate * duration_ms // 1000
    return b"".join(
        struct.pack("<h", round(amplitude * math.sin(2.0 * math.pi * freq_hz * idx / sample_rate)))
        for idx in range(count)
    )


def test_aec_worker_cancels_correlated_speaker_echo_and_preserves_near_end_voice() -> None:
    async def _run() -> None:
        cmd = f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms 0"
        aec = WebRtcApmClient(command=cmd, stream_delay_ms=0, require_native_engine=True)
        await aec.start()
        try:
            # 1. Feed 24 kHz speaker audio (440 Hz tone) into render reference
            speaker_24k = _sine_pcm16(440.0, 24000, 40, amplitude=9000)
            await aec.observe_render(speaker_24k, sample_rate=24000)

            # 2. Pure coupled speaker echo at 16 kHz (attenuated 0.6x) -> should be suppressed strongly
            echo_16k = _sine_pcm16(440.0, 16000, 40, amplitude=5400)
            echo_frame = await aec.process_capture(echo_16k, sample_rate=16000)
            assert echo_frame.reference_ready is True
            assert echo_frame.output_rms < echo_frame.capture_rms * 0.25
            assert echo_frame.erle_db > 12.0
            assert echo_frame.voice_detected is False

            # 3. Visitor speech (uncorrelated 1100 Hz voice energy) over speaker echo -> preserved & detected
            await aec.observe_render(speaker_24k, sample_rate=24000)
            visitor_16k = _sine_pcm16(1100.0, 16000, 40, amplitude=6000)
            mixed = b"".join(
                struct.pack("<h", max(-32768, min(32767, e + v)))
                for (e,), (v,) in zip(
                    struct.iter_unpack("<h", echo_16k),
                    struct.iter_unpack("<h", visitor_16k),
                    strict=True,
                )
            )
            mixed_frame = await aec.process_capture(mixed, sample_rate=16000)
            assert mixed_frame.output_rms > 2500
            assert mixed_frame.voice_detected is True
        finally:
            await aec.stop()

    asyncio.run(_run())


def test_aec_rejects_non_native_engine_when_native_required() -> None:
    async def _run() -> None:
        cmd = f"{sys.executable} {DEV_WORKER} --engine dev_reference_aec --stream-delay-ms 0"
        aec = WebRtcApmClient(command=cmd, stream_delay_ms=0, require_native_engine=True)
        with pytest.raises(AecUnavailableError, match="native_webrtc_apm"):
            await aec.start()
        await aec.stop()

    asyncio.run(_run())


def test_readyz_is_passive_and_fails_closed_on_non_loom_or_missing_aec() -> None:
    external_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        external_calls.append(f"{request.method} {request.url}")
        if (
            request.url.host == "127.0.0.1"
            and request.url.port == 13320
            and request.url.path == "/v1/models"
        ):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {
                            "id": "ibm-granite/granite-speech-5.0-470m-turboctc",
                            "loom": {"kind": "recognition", "registration": "ready"},
                        },
                        {
                            "id": "Qwen/Qwen3-TTS-12Hz-1.7B",
                            "loom": {"kind": "speech", "registration": "ready"},
                        },
                    ],
                },
            )
        if (
            request.url.host == "127.0.0.1"
            and request.url.port == 13321
            and request.url.path == "/v1/models"
        ):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {
                            "id": "google/gemma-4-E4B-it",
                            "loom": {"kind": "text", "registration": "ready"},
                        }
                    ],
                },
            )
        raise AssertionError(f"Forbidden non-passive network call during /readyz: {request.url}")

    async def _run() -> None:
        worker_cmd = (
            os.environ.get("AEC_WORKER_COMMAND", "").strip()
            or f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}"
        )
        settings = Settings(
            passive_mode=True,
            loom_lock_path=LOCK_PATH,
            loom_speech_url="http://127.0.0.1:13320",
            loom_llm_url="http://127.0.0.1:13321",
            aec_worker_command=worker_cmd,
            aec_require_native_engine=True,
        )
        mock_transport = httpx.MockTransport(handler)
        app = create_app(settings=settings, http_transport=mock_transport)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            health = await client.get("/healthz")
            assert health.status_code == 200
            assert health.json()["passive_mode"] is True

            # 25 concurrent /readyz reads -> 200 OK and zero go2rtc or HA calls
            responses = await asyncio.gather(*(client.get("/readyz") for _ in range(25)))
            assert all(r.status_code == 200 for r in responses)
            body = responses[0].json()
            assert body["ok"] is True
            assert body["loom"]["engine"] == "loom"
            assert body["aec"]["engine"] == "native_webrtc_apm"
            assert all(
                "192.0.2.20" not in call and "192.0.2.30" not in call for call in external_calls
            )

            metrics = await client.get("/metrics")
            assert metrics.status_code == 200
            assert "home_voice_agent_passive_mode 1" in metrics.text

        # Now verify fail-closed 503 when LLM server lacks Loom provenance
        def bad_llm_handler(request: httpx.Request) -> httpx.Response:
            if request.url.port == 13321:
                return httpx.Response(
                    200,
                    json={"data": [{"id": "google/gemma-4-E4B-it", "owned_by": "llamacpp"}]},
                )
            return handler(request)

        bad_app = create_app(settings=settings, http_transport=httpx.MockTransport(bad_llm_handler))
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=bad_app), base_url="http://test"
            ) as client:
                bad_ready = await client.get("/readyz")
                assert bad_ready.status_code == 503
                assert bad_ready.json()["ok"] is False
                assert "loom" in bad_ready.json()["error"].lower()
        finally:
            await bad_app.state.aec_pool.close()
            await app.state.aec_pool.close()

    asyncio.run(_run())


def test_loopback_only_debug_ring_session_and_stop_endpoints() -> None:
    async def _run() -> None:
        settings = Settings(passive_mode=True, loom_lock_path=LOCK_PATH)
        app = create_app(settings=settings)

        # Non-loopback client IP must be rejected with 403 Forbidden
        lan_transport = httpx.ASGITransport(app=app, client=("192.0.2.55", 50000))
        async with httpx.AsyncClient(transport=lan_transport, base_url="http://test") as lan_client:
            assert (await lan_client.get("/v1/debug/session")).status_code == 403
            assert (await lan_client.post("/v1/debug/ring")).status_code == 403
            assert (await lan_client.post("/v1/debug/stop")).status_code == 403

        # Loopback client IP (127.0.0.1) succeeds and reports passive/idle state cleanly
        lo_transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50001))
        async with httpx.AsyncClient(transport=lo_transport, base_url="http://test") as lo_client:
            snap = await lo_client.get("/v1/debug/session")
            assert snap.status_code == 200
            assert snap.json()["passive_mode"] is True
            assert snap.json()["active_session_id"] is None

            ring = await lo_client.post("/v1/debug/ring")
            assert ring.status_code == 503  # passive_mode=True refuses active session trigger

    asyncio.run(_run())
