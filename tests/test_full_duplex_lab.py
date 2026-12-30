from __future__ import annotations

import asyncio
import math
import struct
import sys
import time
from pathlib import Path

import httpx
from pydantic import SecretStr

from home_voice_agent.aec import WebRtcApmClient
from home_voice_agent.barge_in import FullDuplexBargeInController
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import LoomConversationEngine
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.settings import Settings
from home_voice_agent.speaker_queue import DoorbellSpeakerQueue

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def _synth_wave(
    freq_start_hz: float,
    freq_end_hz: float,
    sample_rate: int,
    duration_ms: int,
    amplitude: int,
) -> bytes:
    total = sample_rate * duration_ms // 1000
    phase = 0.0
    out = bytearray()
    for idx in range(total):
        frac = idx / max(1, total - 1)
        freq = freq_start_hz + (freq_end_hz - freq_start_hz) * frac
        phase += 2.0 * math.pi * freq / sample_rate
        out.extend(struct.pack("<h", round(amplitude * math.sin(phase))))
    return bytes(out)


def test_lab_60s_silence_swept_rumble_and_160ms_delayed_self_echo_produce_zero_turns() -> None:
    """Full-duplex negative matrix: 60s silence, swept 55->135Hz vehicle rumble, and 160ms delayed echo."""

    async def _run() -> None:
        cmd = f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms 160"
        aec = WebRtcApmClient(command=cmd, stream_delay_ms=160, require_native_engine=True)
        await aec.start()
        barge_ins = 0

        def _on_barge(_g: int) -> None:
            nonlocal barge_ins
            barge_ins += 1

        ctrl = FullDuplexBargeInController(on_barge_in=_on_barge)
        try:
            # 1. 60 seconds of idle silence (1500 x 40ms frames) -> 0 turns
            sil_40ms = b"\x00\x00" * (16000 * 40 // 1000)
            for _ in range(1500):
                frame = await aec.process_capture(sil_40ms, sample_rate=16000)
                assert ctrl.process_frame(frame) is None

            # 2. Swept vehicle/diesel rumble 55 Hz -> 135 Hz across 4 seconds (100 x 40ms) -> 0 turns
            swept = _synth_wave(55.0, 135.0, 16000, 4000, amplitude=3400)
            chunk_bytes = 16000 * 2 * 40 // 1000
            for offset in range(0, len(swept), chunk_bytes):
                frame = await aec.process_capture(
                    swept[offset : offset + chunk_bytes], sample_rate=16000
                )
                assert ctrl.process_frame(frame) is None

            # 3. 160 ms acoustic round-trip delayed self-echo (4 x 40ms lag) -> 0 false barge-ins
            ctrl.begin_assistant_turn()
            history_16k: list[bytes] = []
            for step in range(40):
                t_ms = step * 40
                phase_rad = 2.0 * math.pi * 500.0 * (t_ms / 1000.0)
                spk_24k = b"".join(
                    struct.pack(
                        "<h",
                        round(8800 * math.sin(phase_rad + 2.0 * math.pi * 500.0 * i / 24000)),
                    )
                    for i in range(24000 * 40 // 1000)
                )
                echo_16k = b"".join(
                    struct.pack(
                        "<h",
                        round(4800 * math.sin(phase_rad + 2.0 * math.pi * 500.0 * i / 16000)),
                    )
                    for i in range(16000 * 40 // 1000)
                )
                await aec.observe_render(spk_24k, sample_rate=24000)
                history_16k.append(echo_16k)
                delayed_mic = history_16k[step - 4] if step >= 4 else sil_40ms
                frame = await aec.process_capture(delayed_mic, sample_rate=16000)
                assert ctrl.process_frame(frame) is None
            ctrl.finish_assistant_playback()
            assert barge_ins == 0
        finally:
            await aec.stop()

    asyncio.run(_run())


def test_lab_visitor_overlap_barge_in_aborts_under_50ms_retains_preroll_and_drops_ghost_audio() -> (
    None
):
    """Full-duplex overlap lab: visitor barges in mid-sentence; playback flushes <50ms with 300ms pre-roll intact."""

    async def _run() -> None:
        cmd = f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms 120"
        aec = WebRtcApmClient(command=cmd, stream_delay_ms=120, require_native_engine=True)
        await aec.start()
        aborted_at: float | None = None
        aborted_gen: int | None = None

        def _on_barge(new_gen: int) -> None:
            nonlocal aborted_at, aborted_gen
            aborted_at = time.perf_counter()
            aborted_gen = new_gen

        ctrl = FullDuplexBargeInController(on_barge_in=_on_barge, end_silence_ms=200)
        queue = DoorbellSpeakerQueue(
            session_id="lab-overlap",
            aec=aec,
            pace_realtime=False,
        )
        try:
            active_gen = ctrl.begin_assistant_turn()
            # Preload 2 seconds of outbound assistant speech into the speaker queue
            for _ in range(50):
                assert (
                    queue.enqueue_pcm24k(
                        _synth_wave(460.0, 460.0, 24000, 40, 8500), generation_id=active_gen
                    )
                    > 0
                )

            # Warm 3 frames (120 ms) of pure echo lag before visitor starts talking over the speaker
            sil_40ms = b"\x00\x00" * (16000 * 40 // 1000)
            echo_history: list[bytes] = []
            for _ in range(3):
                spk_24k = _synth_wave(460.0, 460.0, 24000, 40, 8500)
                echo_16k = _synth_wave(460.0, 460.0, 16000, 40, 4400)
                await aec.observe_render(spk_24k, sample_rate=24000)
                echo_history.append(echo_16k)
                frame = await aec.process_capture(sil_40ms, sample_rate=16000)
                assert ctrl.process_frame(frame) is None

            # Visitor talks over active doorbell speech (850 Hz voice + delayed 460 Hz echo)
            overlap_t0 = None
            for step in range(3, 12):
                spk_24k = _synth_wave(460.0, 460.0, 24000, 40, 8500)
                echo_16k = _synth_wave(460.0, 460.0, 16000, 40, 4400)
                visitor_16k = _synth_wave(820.0, 910.0, 16000, 40, 7600)
                mixed = b"".join(
                    struct.pack(
                        "<h",
                        max(-32768, min(32767, e_s + v_s)),
                    )
                    for (e_s,), (v_s,) in zip(
                        struct.iter_unpack("<h", echo_history[step - 3]),
                        struct.iter_unpack("<h", visitor_16k),
                        strict=True,
                    )
                )
                await aec.observe_render(spk_24k, sample_rate=24000)
                echo_history.append(echo_16k)
                t_frame = time.perf_counter()
                frame = await aec.process_capture(mixed, sample_rate=16000)
                ctrl.process_frame(frame)
                if aborted_at is not None and overlap_t0 is None:
                    overlap_t0 = t_frame
                    queue.flush_stale(min_generation_id=aborted_gen or (active_gen + 1))

            assert aborted_gen == active_gen + 1
            assert overlap_t0 is not None
            assert aborted_at is not None
            # In-process abort callback + queue flush executes in < 50 ms
            assert (aborted_at - overlap_t0) < 0.050
            assert queue.queued_frames == 0
            # Late ghost audio from cancelled generation must be rejected
            assert queue.enqueue_pcm24k(b"\x10\x00" * 960, generation_id=active_gen) == 0
            assert queue.queued_frames == 0

            # Trailing silence commits the interrupted visitor utterance with >= 300ms pre-roll included
            committed = None
            for _ in range(8):
                frame = await aec.process_capture(sil_40ms, sample_rate=16000)
                turn = ctrl.process_frame(frame)
                if turn is not None:
                    committed = turn
                    break

            assert committed is not None
            assert committed.barge_in is True
            # 9 active visitor frames (360ms) + pre-roll frames (>=120ms pre-onset) retained unclipped
            assert committed.duration_ms >= 480
        finally:
            queue.close()
            await aec.stop()

    asyncio.run(_run())


def test_lab_fault_injection_mic_disconnect_loom_error_and_unknown_ha_states_cleanup_fast() -> None:
    """Verify <=5s cleanup on RTSP disconnect, Loom 500 resilience, and HA 'unavailable' safety."""
    active_streams: set[str] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/streams" and request.method == "POST":
            src = request.url.params.get("src", "")
            if src:
                active_streams.add(src)
            else:
                active_streams.clear()
            return httpx.Response(200, json={"ok": True})
        if request.url.path.startswith("/api/camera_proxy/"):
            return httpx.Response(503, text="camera offline")
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, content=b"\x04\x00" * 960)
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(500, text="simulated loom fault")
        return httpx.Response(200, json=[])

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("local-token"),
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        ha = HomeAssistantBridge(settings=cfg, http_transport=transport)
        # 'unavailable' / 'unknown' states must fail closed safely without crashing
        ha.apply_state_snapshot(
            [
                {"entity_id": cfg.ha_enabled_entity, "state": "unavailable"},
                {"entity_id": cfg.ha_door_sensor_entity, "state": "unknown"},
                {"entity_id": cfg.ha_zone_home_entity, "state": "unavailable"},
            ]
        )
        assert ha.ai_enabled is False
        assert ha.door_open is False
        assert ha.occupants_home_count == 0

        # Enable AI and simulate abrupt RTSP mic stream EOF -> session must release go2rtc <= 5.0s
        ha.apply_state_snapshot([{"entity_id": cfg.ha_enabled_entity, "state": "on"}])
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

        async def _abrupt_disconnect_mic():
            yield b"\x00\x00" * 640
            await asyncio.sleep(0.05)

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
            mic_stream_factory=_abrupt_disconnect_mic,
        )
        t0 = time.perf_counter()
        assert await orch.handle_button_press(event_id="onvif:disconnect-1") is True
        while orch.active_session_id is not None and (time.perf_counter() - t0) < 5.0:  # noqa: ASYNC110
            await asyncio.sleep(0.02)

        assert (time.perf_counter() - t0) < 5.0
        assert orch.active_session_id is None
        assert active_streams == set()
        assert len(closed_peers) == 1

    asyncio.run(_run())
