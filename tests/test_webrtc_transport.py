from __future__ import annotations

import asyncio
import contextlib
import io
import math
import socket
import struct
import time
from collections.abc import AsyncIterator
from fractions import Fraction
from pathlib import Path

import av
import httpx
import pytest
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.codecs import get_capabilities

from home_voice_agent.aec import WebRtcApmClient
from home_voice_agent.dsp import pcm16_rms
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import LoomConversationEngine
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.settings import Settings
from home_voice_agent.speaker_queue import DoorbellSpeakerQueue
from home_voice_agent.webrtc_transport import (
    Go2RtcWebRtcSession,
    SpeakerMediaTrack,
    WebRtcTransportError,
    extract_go2rtc_stream_name,
    iter_pyav_audio_pcm16_16k,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"


def _sine_pcm16(freq_hz: float, sample_rate: int, duration_ms: int, amplitude: int = 9000) -> bytes:
    samples = int(sample_rate * duration_ms / 1000)
    out = bytearray(samples * 2)
    for idx in range(samples):
        val = round(amplitude * math.sin(2.0 * math.pi * freq_hz * idx / sample_rate))
        struct.pack_into("<h", out, idx * 2, val)
    return bytes(out)


class _SineOpusTrack(MediaStreamTrack):
    """Real 48 kHz stereo sine-wave WebRTC audio track simulating go2rtc's Opus camera track."""

    kind = "audio"

    def __init__(self, freq_hz: float = 420.0) -> None:
        super().__init__()
        self._freq_hz = freq_hz
        self._pts = 0
        self._t0: float | None = None

    async def recv(self) -> av.AudioFrame:
        samples = 960  # 20 ms @ 48 kHz
        if self._t0 is None:
            self._t0 = time.monotonic()
        else:
            target = self._t0 + (self._pts / 48000.0)
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

        buf = bytearray(samples * 2 * 2)  # stereo s16
        for i in range(samples):
            sample_idx = self._pts + i
            val = round(8500 * math.sin(2.0 * math.pi * self._freq_hz * sample_idx / 48000.0))
            struct.pack_into("<hh", buf, i * 4, val, val)

        frame = av.AudioFrame(format="s16", layout="stereo", samples=samples)
        frame.sample_rate = 48000
        frame.pts = self._pts
        frame.time_base = Fraction(1, 48000)
        frame.planes[0].update(bytes(buf))
        self._pts += samples
        return frame


def _build_aac_16k_adts_bytes(duration_ms: int = 320) -> bytes:
    """Encode real 16 kHz mono AAC-LC ADTS bytes in-memory using PyAV."""
    buf = io.BytesIO()
    container = av.open(buf, mode="w", format="adts")
    stream = container.add_stream("aac", rate=16000)
    stream.layout = "mono"
    pcm = _sine_pcm16(460.0, 16000, duration_ms, amplitude=9500)
    samples = len(pcm) // 2
    frame = av.AudioFrame(format="s16", layout="mono", samples=samples)
    frame.sample_rate = 16000
    frame.pts = 0
    frame.planes[0].update(pcm)
    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()
    return buf.getvalue()


def test_extract_go2rtc_stream_name_matches_host_and_strips_query_and_slashes() -> None:
    assert (
        extract_go2rtc_stream_name(
            "rtsp://192.0.2.20:8554/front_doorbell?audio",
            go2rtc_base_url="http://192.0.2.20:1984",
        )
        == "front_doorbell"
    )
    assert (
        extract_go2rtc_stream_name(
            "rtsp://192.0.2.20:8554/library_sub/?audio&video=0",
            go2rtc_base_url="http://192.0.2.20:1984",
        )
        == "library_sub"
    )
    # Direct camera RTSP on a different host is not a go2rtc stream name
    assert (
        extract_go2rtc_stream_name(
            "rtsp://192.0.2.99:554/h264Preview_01_main",
            go2rtc_base_url="http://192.0.2.20:1984",
        )
        == ""
    )


def test_settings_default_to_loopback_webrtc_and_zero_ffmpeg_subprocess() -> None:
    cfg = Settings(loom_lock_path=LOCK_PATH)
    assert cfg.listen_host == "127.0.0.1"
    assert not hasattr(cfg, "go2rtc_transport")
    assert not hasattr(cfg, "public_base_url")

    containerfile = (REPO_ROOT / "Containerfile").read_text(encoding="utf-8")
    assert "ffmpeg" not in containerfile, "Containerfile should no longer install ffmpeg binary"

    for py_file in (REPO_ROOT / "src" / "home_voice_agent").rglob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        assert "self.ffmpeg_binary" not in source, f"Leftover ffmpeg subprocess in {py_file}"


def test_outbound_webrtc_backchannel_streams_pcmu_rtp_without_reverse_http_pull() -> None:
    async def _run() -> None:
        server_pcs: list[RTCPeerConnection] = []
        bg_tasks: list[asyncio.Task[None]] = []
        received_rms: list[float] = []
        got_speech = asyncio.Event()
        webrtc_calls: list[str] = []

        async def _go2rtc_webrtc_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/streams":
                # Pre-clear / stop is fine ONLY when src==""; reverse pull src=http... is forbidden!
                src = req.url.params.get("src", "")
                assert not src.startswith(("http://", "https://", "ffmpeg:")), (
                    f"Unexpected reverse HTTP pull on /api/streams: {src}"
                )
                return httpx.Response(200, json={})

            if req.url.path == "/api/webrtc" and req.method == "POST":
                stream_name = req.url.params.get("src", "")
                webrtc_calls.append(stream_name)
                payload = httpx.Response(200, content=req.content).json()
                offer_sdp: str = payload["sdp"]

                # Verify mid:0 is sendonly (speaker) and mid:1 is recvonly (mic), with zero external STUN srflx candidates
                assert "typ srflx" not in offer_sdp
                m_sections = offer_sdp.split("m=audio ")[1:]
                assert len(m_sections) == 2
                assert "a=sendonly" in m_sections[0]
                assert "a=recvonly" in m_sections[1]

                pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
                server_pcs.append(pc)

                @pc.on("track")
                def _on_track(track: MediaStreamTrack) -> None:
                    async def _consume() -> None:
                        resampler = av.AudioResampler(format="s16", layout="mono", rate=8000)
                        with contextlib.suppress(Exception):
                            while True:
                                frame = await track.recv()
                                if not isinstance(frame, av.AudioFrame):
                                    continue
                                for rf in resampler.resample(frame):
                                    pcm = bytes(rf.planes[0])[: rf.samples * 2]
                                    rms = pcm16_rms(pcm)
                                    if rms > 800.0:
                                        received_rms.append(rms)
                                        if len(received_rms) >= 3:
                                            got_speech.set()

                    bg_tasks.append(asyncio.create_task(_consume()))

                await pc.setRemoteDescription(
                    RTCSessionDescription(sdp=offer_sdp, type=payload["type"])
                )
                # Force PCMU/8000 on mid:0 and disable mid:1 (simulating AAC-only camera talk_stream in go2rtc)
                pcmu_codecs = [
                    c
                    for c in get_capabilities("audio").codecs
                    if c.mimeType.lower() == "audio/pcmu"
                ]
                assert pcmu_codecs
                transceivers = pc.getTransceivers()
                transceivers[0].setCodecPreferences(pcmu_codecs)
                if len(transceivers) > 1:
                    await transceivers[1].stop()

                answer = await pc.createAnswer()
                await pc.setLocalDescription(answer)
                return httpx.Response(
                    200,
                    json={"type": pc.localDescription.type, "sdp": pc.localDescription.sdp},
                )

            raise AssertionError(f"Unexpected HTTP call: {req.method} {req.url}")

        queue = DoorbellSpeakerQueue(
            session_id="webrtc-talk-1",
            keepalive_silence=True,
            initial_silence_preroll_seconds=0.04,
            wait_for_talk_ready=True,
            post_ready_settle_frames=2,
        )
        bridge = Go2RtcBridge(
            go2rtc_base_url="http://192.0.2.20:1984",
            rtsp_url="rtsp://192.0.2.20:8554/library_sub?audio",
            talk_stream="library_talk",
            passive_mode=False,
            http_transport=httpx.MockTransport(_go2rtc_webrtc_handler),
        )
        ready_called = False

        def _on_ready() -> None:
            nonlocal ready_called
            ready_called = True
            queue.mark_talk_ready()

        try:
            queue.enqueue_pcm24k(_sine_pcm16(440.0, 24000, 240, amplitude=10000), generation_id=1)
            queue.flush_generation_tail(generation_id=1)

            ok = await bridge.ensure_talk_drain(
                "webrtc-talk-1",
                epoch=queue.stream_epoch,
                on_talk_ready=_on_ready,
                speaker_queue=queue,
            )
            assert ok is True
            await asyncio.wait_for(got_speech.wait(), timeout=3.0)
            assert ready_called is True
            assert webrtc_calls == ["library_talk"]
            assert max(received_rms) > 1500.0

            # Barge-in flush + Turn 2 on the hot WebRTC connection MUST NOT redial /api/webrtc
            queue.flush_stale(min_generation_id=2)
            queue.enqueue_pcm24k(_sine_pcm16(520.0, 24000, 120, amplitude=9500), generation_id=2)
            queue.flush_generation_tail(generation_id=2)
            await bridge.ensure_talk_drain(
                "webrtc-talk-1",
                epoch=queue.stream_epoch,
                on_talk_ready=_on_ready,
                speaker_queue=queue,
            )
            assert webrtc_calls == ["library_talk"]
        finally:
            queue.close()
            await bridge.stop_talk_drain()
            await bridge.aclose()
            for t in bg_tasks:
                t.cancel()
            for pc in server_pcs:
                await pc.close()

    asyncio.run(_run())


def test_single_connection_full_duplex_webrtc_reuses_talk_peer_for_inbound_mic() -> None:
    async def _run() -> None:
        server_pcs: list[RTCPeerConnection] = []
        bg_tasks: list[asyncio.Task[None]] = []
        webrtc_calls: list[str] = []

        async def _duplex_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/streams":
                return httpx.Response(200, json={})
            if req.url.path == "/api/webrtc" and req.method == "POST":
                webrtc_calls.append(req.url.params.get("src", ""))
                payload = httpx.Response(200, content=req.content).json()
                pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
                server_pcs.append(pc)

                @pc.on("track")
                def _on_track(track: MediaStreamTrack) -> None:
                    async def _discard() -> None:
                        with contextlib.suppress(Exception):
                            while True:
                                await track.recv()

                    bg_tasks.append(asyncio.create_task(_discard()))

                await pc.setRemoteDescription(
                    RTCSessionDescription(sdp=payload["sdp"], type=payload["type"])
                )
                # Bind inbound Opus sine-wave track onto mid:1 (sendonly back to client)
                transceivers = pc.getTransceivers()
                assert len(transceivers) == 2
                transceivers[1].sender.replaceTrack(_SineOpusTrack(freq_hz=410.0))
                transceivers[1].direction = "sendonly"

                answer = await pc.createAnswer()
                await pc.setLocalDescription(answer)
                return httpx.Response(
                    200,
                    json={"type": pc.localDescription.type, "sdp": pc.localDescription.sdp},
                )
            raise AssertionError(f"Unexpected request: {req.method} {req.url}")

        queue = DoorbellSpeakerQueue(
            session_id="duplex-1",
            keepalive_silence=True,
        )
        bridge = Go2RtcBridge(
            go2rtc_base_url="http://192.0.2.20:1984",
            rtsp_url="rtsp://192.0.2.20:8554/front_doorbell?audio",
            talk_stream="duplex_doorbell_talk",
            passive_mode=False,
            http_transport=httpx.MockTransport(_duplex_handler),
        )
        try:
            await bridge.ensure_talk_drain(
                "duplex-1",
                speaker_queue=queue,
                on_talk_ready=queue.mark_talk_ready,
            )
            chunks: list[bytes] = []
            async for chunk in bridge.iter_mic_pcm16_16k():
                assert len(chunk) == 1280  # 40 ms @ 16 kHz mono PCM16
                chunks.append(chunk)
                if len(chunks) >= 4:
                    break
            assert len(chunks) == 4
            assert max(pcm16_rms(c) for c in chunks) > 1200.0
            # Reused the SINGLE talk_stream WebRTC PeerConnection for both speaker & mic!
            assert webrtc_calls == ["duplex_doorbell_talk"]
        finally:
            queue.close()
            await bridge.aclose()
            for t in bg_tasks:
                t.cancel()
            for pc in server_pcs:
                await pc.close()

    asyncio.run(_run())


def test_split_webrtc_mic_and_inprocess_pyav_aac_fallback_with_fast_cancel(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        # Part A: talk_stream has no Opus mic, so iter_mic_pcm16_16k connects WebRTC recvonly to front_doorbell
        server_pcs: list[RTCPeerConnection] = []
        webrtc_calls: list[str] = []

        async def _split_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/webrtc" and req.method == "POST":
                src = req.url.params.get("src", "")
                webrtc_calls.append(src)
                payload = httpx.Response(200, content=req.content).json()
                pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
                server_pcs.append(pc)
                await pc.setRemoteDescription(
                    RTCSessionDescription(sdp=payload["sdp"], type=payload["type"])
                )
                tr = pc.getTransceivers()[0]
                tr.sender.replaceTrack(_SineOpusTrack(freq_hz=480.0))
                tr.direction = "sendonly"
                answer = await pc.createAnswer()
                await pc.setLocalDescription(answer)
                return httpx.Response(
                    200,
                    json={"type": pc.localDescription.type, "sdp": pc.localDescription.sdp},
                )
            return httpx.Response(200, json={})

        bridge_webrtc_mic = Go2RtcBridge(
            go2rtc_base_url="http://192.0.2.20:1984",
            rtsp_url="rtsp://192.0.2.20:8554/front_doorbell?audio",
            talk_stream="front_doorbell_agent_talk",
            passive_mode=False,
            http_transport=httpx.MockTransport(_split_handler),
        )
        try:
            got: list[bytes] = []
            async for chunk in bridge_webrtc_mic.iter_mic_pcm16_16k():
                assert len(chunk) == 1280
                got.append(chunk)
                if len(got) >= 3:
                    break
            assert len(got) == 3
            assert max(pcm16_rms(c) for c in got) > 1200.0
            assert webrtc_calls == ["front_doorbell"]
        finally:
            await bridge_webrtc_mic.aclose()
            for pc in server_pcs:
                await pc.close()

        # Part B: AAC-only stream returns HTTP 500 codecs not matched -> falls back cleanly to in-process PyAV!
        aac_file = tmp_path / "sample_16k.aac"
        aac_file.write_bytes(_build_aac_16k_adts_bytes(duration_ms=320))

        def _aac_only_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/webrtc":
                return httpx.Response(
                    500,
                    text="streams: codecs not matched: audio:AAC => audio:OPUS, audio:PCMU",
                )
            return httpx.Response(200, json={})

        bridge_aac = Go2RtcBridge(
            go2rtc_base_url="http://192.0.2.20:1984",
            rtsp_url=str(aac_file),
            mic_stream="library_sub",
            talk_stream="library_talk",
            passive_mode=False,
            http_transport=httpx.MockTransport(_aac_only_handler),
        )
        try:
            aac_chunks = [c async for c in bridge_aac.iter_mic_pcm16_16k()]
            assert len(aac_chunks) >= 5
            assert all(len(c) == 1280 for c in aac_chunks[:-1])
            assert max(pcm16_rms(c) for c in aac_chunks) > 1200.0
        finally:
            await bridge_aac.aclose()

        # Part C: Stalled socket in iter_pyav_audio_pcm16_16k cancels in < 0.25s (door_open <=2.0s deadline!)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setblocking(False)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        accepted: list[socket.socket] = []

        async def _accept_and_stall() -> None:
            loop = asyncio.get_running_loop()
            conn, _ = await loop.sock_accept(srv)
            accepted.append(conn)
            await asyncio.sleep(5.0)

        stall_task = asyncio.create_task(_accept_and_stall())
        t0 = time.monotonic()

        async def _consume_stalled() -> None:
            async for _ in iter_pyav_audio_pcm16_16k(f"tcp://127.0.0.1:{port}"):
                pass

        read_task = asyncio.create_task(_consume_stalled())
        await asyncio.sleep(0.08)
        read_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(read_task, timeout=0.25)
        elapsed_cancel = time.monotonic() - t0
        assert elapsed_cancel < 0.35
        stall_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await stall_task
        for c_sock in accepted:
            c_sock.close()
        srv.close()

    asyncio.run(_run())


def test_tier2_review_webrtc_failure_modes_and_deadlock_guards(tmp_path: Path) -> None:
    import re
    import sys

    from pydantic import SecretStr

    dev_worker = REPO_ROOT / "scripts" / "dev_aec_worker.py"

    async def _run() -> None:
        # 1. >32 chunks PyAV EOF sentinel MUST NOT drop on QueueFull and deadlock (Critical #2)
        long_aac = tmp_path / "long_50_chunks.aac"
        long_aac.write_bytes(_build_aac_16k_adts_bytes(duration_ms=2100))

        async def _drain_long_aac() -> list[bytes]:
            it = iter_pyav_audio_pcm16_16k(str(long_aac), chunk_bytes=1280).__aiter__()
            first = await it.__anext__()
            # Pause briefly so pyav-mic-reader fills all 32 queue slots before pushing EOF None
            await asyncio.sleep(0.05)
            return [first, *[c async for c in it]]

        long_chunks = await asyncio.wait_for(_drain_long_aac(), timeout=2.0)
        assert len(long_chunks) >= 30

        # 2. Unreachable blackhole ICE candidate MUST fail start() and fall back to PyAV (Critical #1)
        server_pcs: list[RTCPeerConnection] = []

        async def _blackhole_ice_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/webrtc" and req.method == "POST":
                payload = httpx.Response(200, content=req.content).json()
                pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
                server_pcs.append(pc)
                await pc.setRemoteDescription(
                    RTCSessionDescription(sdp=payload["sdp"], type=payload["type"])
                )
                tr = pc.getTransceivers()[0]
                tr.sender.replaceTrack(_SineOpusTrack(freq_hz=450.0))
                tr.direction = "sendonly"
                ans = await pc.createAnswer()
                await pc.setLocalDescription(ans)
                # Replace host candidates with unreachable RFC 5737 TEST-NET-1 blackhole UDP endpoint
                dead_sdp = re.sub(
                    r"a=candidate:[^\r\n]+",
                    "a=candidate:1 1 udp 2130706431 192.0.2.99 9999 typ host",
                    pc.localDescription.sdp,
                )
                await asyncio.sleep(0)
                await pc.close()
                return httpx.Response(200, json={"type": "answer", "sdp": dead_sdp})
            return httpx.Response(200, json={})

        blackhole_bridge = Go2RtcBridge(
            go2rtc_base_url="http://192.0.2.20:1984",
            rtsp_url=str(long_aac),
            mic_stream="blackhole_mic",
            talk_stream="library_talk",
            webrtc_connect_timeout_seconds=0.35,
            passive_mode=False,
            http_transport=httpx.MockTransport(_blackhole_ice_handler),
        )
        try:
            fallback_chunks: list[bytes] = []
            async for chunk in blackhole_bridge.iter_mic_pcm16_16k():
                fallback_chunks.append(chunk)
                if len(fallback_chunks) >= 3:
                    break
            assert len(fallback_chunks) == 3
            assert max(pcm16_rms(c) for c in fallback_chunks) > 1000.0
        finally:
            await blackhole_bridge.aclose()
            for pc in server_pcs:
                await pc.close()
            server_pcs.clear()

        # 3. Rejected mid:0 speaker track (inactive/port 0) MUST raise WebRtcTransportError (Required #4)
        async def _reject_speaker_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/webrtc":
                payload = httpx.Response(200, content=req.content).json()
                pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
                server_pcs.append(pc)
                await pc.setRemoteDescription(
                    RTCSessionDescription(sdp=payload["sdp"], type=payload["type"])
                )
                transceivers = pc.getTransceivers()
                transceivers[0].direction = "inactive"  # Reject mid:0 speaker backchannel!
                transceivers[1].sender.replaceTrack(_SineOpusTrack(freq_hz=400.0))
                transceivers[1].direction = "sendonly"
                ans = await pc.createAnswer()
                await pc.setLocalDescription(ans)
                return httpx.Response(
                    200,
                    json={"type": pc.localDescription.type, "sdp": pc.localDescription.sdp},
                )
            return httpx.Response(200, json={})

        q_rej = DoorbellSpeakerQueue(session_id="rej-1")
        sess_rej = Go2RtcWebRtcSession(
            go2rtc_base_url="http://192.0.2.20:1984",
            stream="broken_talk",
            session_id="rej-1",
            speaker_queue=q_rej,
            connect_timeout_seconds=0.5,
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(_reject_speaker_handler)
            ) as client:
                with pytest.raises(WebRtcTransportError, match="speaker"):
                    await sess_rej.start(client)
        finally:
            q_rej.close()
            await sess_rej.aclose()
            for pc in server_pcs:
                await pc.close()
            server_pcs.clear()

        # 4. Async >80ms _dial_webrtc failure + explicit speaker_queue contract (Required #3 & Optional #9)
        async def _slow_fail_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/api/webrtc":
                await asyncio.sleep(0.14)
                return httpx.Response(500, text="camera unreachable")
            return httpx.Response(200, json={})

        slow_bridge = Go2RtcBridge(
            go2rtc_base_url="http://192.0.2.20:1984",
            rtsp_url="rtsp://192.0.2.20:8554/library_sub?audio",
            talk_stream="slow_fail_talk",
            passive_mode=False,
            http_transport=httpx.MockTransport(_slow_fail_handler),
        )
        q_slow = DoorbellSpeakerQueue(session_id="slow-1")
        try:
            with pytest.raises(ValueError, match="speaker_queue"):
                await slow_bridge.ensure_talk_drain("slow-1")

            await slow_bridge.ensure_talk_drain(
                "slow-1",
                speaker_queue=q_slow,
            )
            await asyncio.sleep(0.22)
            assert slow_bridge.talk_drain_failed is True
            # stop_talk_drain MUST NOT raise unhandled WebRtcTransportError
            await slow_bridge.stop_talk_drain()
        finally:
            q_slow.close()
            await slow_bridge.aclose()

        # 5. SpeakerMediaTrack paces BEFORE popping frame so mid-sleep barge-in flush drops stale speech (Required #7)
        q_pace = DoorbellSpeakerQueue(
            session_id="pace-1",
            keepalive_silence=False,
        )
        frame_iter = q_pace.iter_pcm24k_frames(pace_output=False)
        track = SpeakerMediaTrack(frame_iter)
        try:
            gen1_pcm = b"\x11\x00" * 480  # distinctive gen=1 pattern
            gen2_pcm = b"\x66\x01" * 480  # distinctive gen=2 pattern
            q_pace.enqueue_pcm24k(gen1_pcm * 3, generation_id=1)

            f0 = await track.recv()
            assert isinstance(f0, av.AudioFrame)
            assert bytes(f0.planes[0])[:4] == b"\x11\x00\x11\x00"

            # Immediately request packet 1 (just as aiortc RTCRtpSender does ~0.2ms later),
            # then trigger barge-in flush 5ms into the 20ms pacing window!
            recv_next = asyncio.create_task(track.recv())
            await asyncio.sleep(0.005)
            q_pace.flush_stale(min_generation_id=2)
            q_pace.enqueue_pcm24k(gen2_pcm, generation_id=2)

            f1 = await recv_next
            assert isinstance(f1, av.AudioFrame)
            assert bytes(f1.planes[0])[:4] == b"\x66\x01\x66\x01"
        finally:
            q_pace.close()
            aclose_fn = getattr(frame_iter, "aclose", None)
            if callable(aclose_fn):
                await aclose_fn()

        # 6. Startup TOCTOU: door_open firing during ensure_talk_drain pre-clear leaks zero WebRTC peers (Required #5)
        toctou_webrtc_dials = 0
        orch_ref: list[DoorbellOrchestrator] = []
        ha_ref: list[HomeAssistantBridge] = []

        async def _toctou_handler(req: httpx.Request) -> httpx.Response:
            nonlocal toctou_webrtc_dials
            if req.url.path == "/api/streams" and req.method == "POST":
                # Simulate door opening while pre-clearing talk stream!
                if ha_ref and orch_ref:
                    ha_ref[0].apply_state_snapshot(
                        [{"entity_id": "binary_sensor.front_door_contact", "state": "on"}]
                    )
                    await orch_ref[0].handle_door_opened()
                return httpx.Response(200, json={})
            if req.url.path == "/api/webrtc":
                toctou_webrtc_dials += 1
                return httpx.Response(500, text="must not dial after door_open")
            return httpx.Response(200, json={})

        t_transport = httpx.MockTransport(_toctou_handler)
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("local-tok"),
            aec_stream_delay_ms=0,
            aec_worker_command=f"{sys.executable} {dev_worker} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        ha = HomeAssistantBridge(settings=cfg, http_transport=t_transport)
        ha.apply_state_snapshot(
            [
                {"entity_id": cfg.ha_enabled_entity, "state": "on"},
                {"entity_id": cfg.ha_door_sensor_entity, "state": "off"},
            ]
        )
        ha_ref.append(ha)
        g2_toctou = Go2RtcBridge(
            go2rtc_base_url=cfg.go2rtc_base_url,
            rtsp_url=cfg.go2rtc_rtsp_url,
            talk_stream=cfg.go2rtc_talk_stream,
            passive_mode=False,
            http_transport=t_transport,
        )
        loom = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=t_transport,
        )

        async def _empty_mic() -> AsyncIterator[bytes]:
            if False:
                yield b""

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=ha,
            loom=loom,
            go2rtc=g2_toctou,
            aec_factory=lambda: WebRtcApmClient(
                command=cfg.aec_worker_command,
                stream_delay_ms=0,
                require_native_engine=True,
            ),
            mic_stream_factory=_empty_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480
        orch_ref.append(orch)
        try:
            started = await orch.handle_button_press(event_id="btn-toctou-1")
            assert started is False
            assert orch.active_session_id is None
            assert toctou_webrtc_dials == 0
        finally:
            await g2_toctou.aclose()
            await loom.aclose()

    asyncio.run(_run())
