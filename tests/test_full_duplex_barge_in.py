from __future__ import annotations

import asyncio
import math
import struct
import sys
from pathlib import Path

import httpx

from home_voice_agent.aec import AecCaptureFrame, WebRtcApmClient
from home_voice_agent.barge_in import FullDuplexBargeInController
from home_voice_agent.dsp import apply_soft_limiter_pcm16
from home_voice_agent.main import create_app
from home_voice_agent.settings import Settings
from home_voice_agent.speaker_queue import DoorbellSpeakerQueue

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def _tone_pcm16(
    freq_hz: float,
    sample_rate: int,
    duration_ms: int,
    amplitude: int = 7000,
    mod_hz: float = 0.0,
    start_ms: int = 0,
) -> bytes:
    count = sample_rate * duration_ms // 1000
    start_sample = sample_rate * start_ms // 1000
    out: list[bytes] = []
    for idx in range(count):
        t = (start_sample + idx) / sample_rate
        env = 1.0 if mod_hz <= 0 else (0.55 + 0.45 * math.sin(2.0 * math.pi * mod_hz * t))
        sample = round(amplitude * env * math.sin(2.0 * math.pi * freq_hz * t))
        out.append(struct.pack("<h", max(-32768, min(32767, sample))))
    return b"".join(out)


def _silence_pcm16(sample_rate: int, duration_ms: int) -> bytes:
    return b"\x00\x00" * (sample_rate * duration_ms // 1000)


def test_self_echo_and_engine_rumble_never_trigger_false_barge_in_or_turns() -> None:
    async def _run() -> None:
        cmd = f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms 0"
        aec = WebRtcApmClient(command=cmd, stream_delay_ms=0, require_native_engine=True)
        await aec.start()
        barge_ins = 0
        controller = FullDuplexBargeInController(
            pre_roll_ms=300,
            onset_confirm_ms=160,
            end_silence_ms=520,
            on_barge_in=lambda _gen: _inc(),
        )

        def _inc() -> None:
            nonlocal barge_ins
            barge_ins += 1

        try:
            # 1. Active speaker playback + coupled self-echo for 2 full seconds (50 x 40ms chunks)
            gen_id = controller.begin_assistant_turn()
            assert gen_id == 1
            for _ in range(50):
                spk = _tone_pcm16(460.0, 24000, 40, amplitude=9500)
                await aec.observe_render(spk, sample_rate=24000)
                echo = _tone_pcm16(460.0, 16000, 40, amplitude=5700)
                frame = await aec.process_capture(echo, sample_rate=16000)
                completed = controller.process_frame(frame)
                assert completed is None
            controller.finish_assistant_playback()
            assert barge_ins == 0

            # 2. Sustained low-frequency 85 Hz diesel/engine rumble for 5 seconds -> 0 turns
            for _ in range(125):
                rumble = _tone_pcm16(85.0, 16000, 40, amplitude=2600)
                raw_frame = AecCaptureFrame(
                    pcm16_16k=rumble,
                    engine="native_webrtc_apm",
                    reference_ready=True,
                    capture_peak=2600,
                    capture_rms=1838,
                    output_peak=2600,
                    output_rms=1838,
                    residual_echo_ratio=0.0,
                    erle_db=20.0,
                    residual_echo_likelihood=0.01,
                    voice_detected=False,
                    suppressed=False,
                )
                assert controller.process_frame(raw_frame) is None
            assert barge_ins == 0

            # 3. Visitor speaks, then a sustained 950-RMS broadband wind gust blows (voice_detected=False):
            # turn MUST still commit cleanly after end_silence_ms instead of hanging open on wind energy!
            speech_pcm = _tone_pcm16(620.0, 16000, 40, amplitude=3500)
            wind_gust_pcm = _tone_pcm16(
                420.0, 16000, 40, amplitude=1350
            )  # ZCR=420Hz (in speech ZCR band!), RMS=954, but voice_detected=False
            for _ in range(4):
                assert (
                    controller.process_frame(
                        AecCaptureFrame(
                            pcm16_16k=speech_pcm,
                            engine="native_webrtc_apm",
                            reference_ready=True,
                            capture_peak=3500,
                            capture_rms=2475,
                            output_peak=3500,
                            output_rms=2475,
                            residual_echo_ratio=0.0,
                            erle_db=20.0,
                            residual_echo_likelihood=0.0,
                            voice_detected=True,
                            suppressed=False,
                        )
                    )
                    is None
                )
            wind_committed = None
            for _ in range(15):
                res = controller.process_frame(
                    AecCaptureFrame(
                        pcm16_16k=wind_gust_pcm,
                        engine="native_webrtc_apm",
                        reference_ready=True,
                        capture_peak=1350,
                        capture_rms=954,
                        output_peak=1350,
                        output_rms=954,
                        residual_echo_ratio=0.0,
                        erle_db=20.0,
                        residual_echo_likelihood=0.0,
                        voice_detected=False,
                        suppressed=False,
                    )
                )
                if res is not None:
                    wind_committed = res
                    break
            assert wind_committed is not None, (
                "Sustained wind gust (voice_detected=False) prevented turn commit!"
            )
        finally:
            await aec.stop()

    asyncio.run(_run())


def test_visitor_overlap_speech_triggers_barge_in_flushes_queue_and_keeps_300ms_preroll() -> None:
    async def _run() -> None:
        cmd = f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms 0"
        aec = WebRtcApmClient(command=cmd, stream_delay_ms=0, require_native_engine=True)
        await aec.start()
        queue = DoorbellSpeakerQueue(session_id="sess-1", aec=aec)
        aborted_gens: list[int] = []

        def _on_barge_in(new_gen_id: int) -> None:
            aborted_gens.append(new_gen_id)
            queue.flush_stale(min_generation_id=new_gen_id)

        controller = FullDuplexBargeInController(
            pre_roll_ms=300,
            onset_confirm_ms=160,
            end_silence_ms=480,
            on_barge_in=_on_barge_in,
        )

        try:
            # Enqueue 3 seconds of pre-cached greeting on generation 1
            gen1 = controller.begin_assistant_turn()
            greeting_pcm = _tone_pcm16(420.0, 24000, 3000, amplitude=8500)
            queue.enqueue_pcm24k(greeting_pcm, generation_id=gen1)
            assert queue.queued_frames > 100

            # Feed 320 ms (8 x 40ms) of quiet/echo pre-roll while greeting drains (2 x 20ms speaker frames per 40ms capture)
            for step in range(8):
                t_ms = step * 40
                drained_a = await queue.pop_next_frame_for_test()
                drained_b = await queue.pop_next_frame_for_test()
                assert drained_a is not None
                assert drained_b is not None
                echo = _tone_pcm16(420.0, 16000, 40, amplitude=4500, start_ms=t_ms)
                frame = await aec.process_capture(echo, sample_rate=16000)
                assert controller.process_frame(frame) is None

            # Visitor barges in mid-greeting with speech-band voice (950 Hz modulated) for 600 ms (15 x 40ms)
            for step in range(15):
                t_ms = 320 + step * 40
                spk_chunk = _tone_pcm16(420.0, 24000, 40, amplitude=8500, start_ms=t_ms)
                await aec.observe_render(spk_chunk, sample_rate=24000)
                echo = _tone_pcm16(420.0, 16000, 40, amplitude=4500, start_ms=t_ms)
                voice = _tone_pcm16(950.0, 16000, 40, amplitude=7500, mod_hz=6.0, start_ms=t_ms)
                mixed = b"".join(
                    struct.pack("<h", max(-32768, min(32767, e + v)))
                    for (e,), (v,) in zip(
                        struct.iter_unpack("<h", echo),
                        struct.iter_unpack("<h", voice),
                        strict=True,
                    )
                )
                frame = await aec.process_capture(mixed, sample_rate=16000)
                controller.process_frame(frame)

            # Barge-in must have fired once, advancing generation_id to 2 and flushing queued greeting frames!
            assert aborted_gens == [2]
            assert queue.queued_frames == 0

            # Stale late TTS audio arriving from cancelled generation 1 is rejected automatically
            queue.enqueue_pcm24k(greeting_pcm[:4800], generation_id=gen1)
            assert queue.queued_frames == 0

            # Visitor finishes speaking (560 ms silence -> 14 x 40ms) -> completed turn emitted with 300ms pre-roll!
            completed = None
            for _ in range(14):
                sil = _silence_pcm16(16000, 40)
                sil_frame = await aec.process_capture(sil, sample_rate=16000)
                res = controller.process_frame(sil_frame)
                if res is not None:
                    completed = res
                    break

            assert completed is not None
            assert completed.barge_in is True
            # 300ms pre-roll + 600ms speech + trailing silence >= 900ms of captured 16kHz PCM16
            assert completed.duration_ms >= 900
            assert len(completed.pcm16_16k) >= int(16000 * 2 * 0.9)
        finally:
            await aec.stop()

    asyncio.run(_run())


def test_legacy_wav_endpoint_removed_and_speaker_queue_soft_limits_24khz_pcm() -> None:
    async def _run() -> None:
        app = create_app(settings=Settings(passive_mode=True))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            gone = await client.get("/v1/audio/door-42.wav?token=anytoken123")
            assert gone.status_code == 404

        queue = DoorbellSpeakerQueue(session_id="door-42", aec=None, pace_realtime=False)
        pcm_200ms = _tone_pcm16(520.0, 24000, 200, amplitude=30000)
        queue.enqueue_pcm24k(pcm_200ms, generation_id=1)
        queue.mark_generation_eof(generation_id=1)

        collected = bytearray()
        async for chunk in queue.iter_pcm24k_frames():
            collected.extend(chunk)

        assert len(collected) == 9600
        samples = [s for (s,) in struct.iter_unpack("<h", bytes(collected))]
        # Soft limiter ceiling (0.85 * 32767 = 27852) prevents G.711/speaker saturation
        assert max(abs(s) for s in samples) <= 27860
        assert (
            max(abs(s) for (s,) in struct.iter_unpack("<h", apply_soft_limiter_pcm16(pcm_200ms)))
            <= 27860
        )

    asyncio.run(_run())
