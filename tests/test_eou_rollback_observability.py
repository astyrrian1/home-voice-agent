from __future__ import annotations

import asyncio
import json
import math
import struct
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

import voice_watch
from home_voice_agent.aec import AecCaptureFrame, WarmAecWorkerPool
from home_voice_agent.eou import (
    HeuristicEndOfUtterancePolicy,
    RecognitionObservation,
    score_turn_completeness,
)
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.main import create_app
from home_voice_agent.observability import EventBus
from home_voice_agent.orchestrator import DoorbellOrchestrator
from home_voice_agent.rocm_engine import RocmConversationEngine
from home_voice_agent.rocm_lock import load_rocm_lock
from home_voice_agent.settings import Settings
from home_voice_agent.standalone_platform import StandalonePlatform

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
ROCM_LOCK_PATH = REPO_ROOT / "locks" / "rocm-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


class _AsyncChunkStream(httpx.AsyncByteStream):
    def __init__(self, iterator: AsyncIterator[bytes]) -> None:
        self._iterator = iterator

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._iterator:
            yield chunk


class _FakeRtcPeer:
    def __init__(self, *, speaker_queue: Any = None, **_kw: object) -> None:
        self.speaker_queue = speaker_queue
        self.has_inbound_audio = False
        self._healthy = False

    @property
    def is_healthy(self) -> bool:
        return self._healthy

    async def start(self, _client: httpx.AsyncClient) -> None:
        self._healthy = True

    async def iter_inbound_pcm16_16k(self) -> AsyncIterator[bytes]:
        if False:
            yield b""

    async def aclose(self) -> None:
        self._healthy = False


def _speech_pcm_40ms() -> bytes:
    return b"".join(
        struct.pack("<h", round(7000 * math.sin(2.0 * math.pi * 800.0 * i / 16000.0)))
        for i in range(640)
    )


def _silence_pcm_40ms() -> bytes:
    return b"\x00\x00" * 640


def _make_dev_aec_cmd() -> str:
    return (
        f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm "
        "--stream-delay-ms {stream_delay_ms}"
    )


def test_heuristic_eou_policy_scores_boundary_phrases() -> None:
    policy = HeuristicEndOfUtterancePolicy()

    # Empty / noise -> 0.0
    for empty in ("", "   ", "...", "?!"):
        assert score_turn_completeness(empty) == 0.0
        dec = policy.evaluate(RecognitionObservation(text=empty))
        assert dec.commit_early is False
        assert dec.reason == "empty_or_noise"

    # Threshold=0.0 still must not commit empty/noise early
    assert policy.evaluate(RecognitionObservation(text="  "), threshold=0.0).commit_early is False

    # Terminal punctuation -> >= 0.85
    for complete in (
        "I am dropping off a package for the front porch.",
        "Is anyone home right now?",
        "Thanks so much!",
    ):
        assert score_turn_completeness(complete) >= 0.85
        dec = policy.evaluate(RecognitionObservation(text=complete))
        assert dec.commit_early is True
        assert dec.reason == "complete_turn"

    # Short complete acknowledgments (bare openers "hi"/"hello" removed!) -> >= 0.80
    for ack in (
        "yes",
        "no",
        "thanks",
        "thank you",
        "goodbye",
        "bye",
        "okay",
        "ok",
        "sure",
        "sounds good",
        "have a good day",
        "package",
        "delivery",
        "package delivery",
        "got a package",
        "leaving a package",
        "food delivery",
        "amazon",
        "ups",
        "fedex",
        "usps",
        "sí",
        "si",
        "gracias",
        "muchas gracias",
        "adiós",
        "adios",
        "paquete",
        "entrega",
        "de acuerdo",
        "está bien",
    ):
        assert score_turn_completeness(ack) >= 0.80
        assert policy.evaluate(RecognitionObservation(text=ack)).commit_early is True

    # Bare openers / short ambiguous periods MUST NOT early-commit
    for hold in (
        "Wait.",
        "Hold on.",
        "Hi.",
        "Hello.",
        "My name is.",
        "I have a package from.",
        "amazon for",
        "gracias por",
    ):
        assert policy.evaluate(RecognitionObservation(text=hold)).commit_early is False

    # Trailing incomplete words / fillers / comma / ellipsis -> <= 0.30
    for incomplete in (
        "Hi, I am here for a package and",
        "I left it by the",
        "I was wondering if",
        "Uh well um",
        "Please tell them I",
        "Hi, this is Alex,",
        "Hold on a second...",
    ):
        assert score_turn_completeness(incomplete) <= 0.30
        dec = policy.evaluate(RecognitionObservation(text=incomplete))
        assert dec.commit_early is False
        assert dec.reason == "incomplete_clause"

    # Moderate unpunctuated fragments
    assert score_turn_completeness("delivering a big box today") == 0.55
    assert score_turn_completeness("delivering box") == 0.40
    assert (
        policy.evaluate(RecognitionObservation(text="delivering a big box today")).commit_early
        is False
    )


def test_speculative_eou_off_default_on_early_commit_incomplete_and_speech_resumed() -> None:
    assert Settings().speculative_eou_enabled is False

    async def _run_scenario(
        *,
        enabled: bool,
        stt_text: str,
        resume_speech_during_peek: bool,
        peek_delay_s: float = 0.0,
    ) -> tuple[int, list[dict[str, Any]]]:
        stt_calls = 0
        peek_started = asyncio.Event()
        release_peek = asyncio.Event()

        def _handler(req: httpx.Request) -> httpx.Response:
            nonlocal stt_calls
            if req.url.path == "/v1/audio/transcriptions":
                stt_calls += 1
                if stt_calls == 1 and resume_speech_during_peek:
                    peek_started.set()
                return httpx.Response(200, json={"text": stt_text})
            if req.url.path == "/v1/chat/completions":
                sse = (
                    b'data: {"choices":[{"delta":{"content":"Got it, thanks!"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse
                )
            if req.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"\x04\x00" * 480)
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="loom",
            loom_lock_path=LOCK_PATH,
            aec_worker_command=_make_dev_aec_cmd(),
            aec_stream_delay_ms=0,
            end_silence_ms=480,
            speculative_eou_enabled=enabled,
            speculative_eou_pause_ms=120,
            speculative_eou_min_speech_ms=200,
            speculative_eou_threshold=0.75,
        )
        bus = EventBus()
        transport = httpx.MockTransport(_handler)
        plat = StandalonePlatform(settings=cfg)
        engine = LoomConversationEngine(
            settings=cfg, lock=load_loom_lock(LOCK_PATH), http_transport=transport
        )
        if peek_delay_s > 0.0:
            orig_stt = engine.transcribe_pcm16_16k

            async def _delayed_stt(pcm: bytes) -> tuple[str, float]:
                if stt_calls == 0:
                    peek_started.set()
                    await asyncio.wait_for(release_peek.wait(), timeout=2.0)
                return await orig_stt(pcm)

            engine.transcribe_pcm16_16k = _delayed_stt  # type: ignore[assignment,method-assign]

        bridge = Go2RtcBridge(
            go2rtc_base_url=cfg.go2rtc_base_url,
            rtsp_url=cfg.go2rtc_rtsp_url,
            talk_stream=cfg.go2rtc_talk_stream,
            passive_mode=False,
            http_transport=transport,
            webrtc_session_factory=_FakeRtcPeer,
        )
        pool = WarmAecWorkerPool(command=cfg.aec_worker_command, stream_delay_ms=0)
        mic_q: asyncio.Queue[bytes | None] = asyncio.Queue()

        async def _mic() -> AsyncIterator[bytes]:
            while True:
                item = await mic_q.get()
                if item is None:
                    return
                yield item

        class _FakeAec:
            stream_delay_ms = 0

            async def start(self) -> dict[str, Any]:
                return {}

            async def stop(self) -> None:
                return None

            async def reset(self, *, stream_delay_ms: int | None = None) -> None:
                if stream_delay_ms is not None:
                    self.stream_delay_ms = stream_delay_ms

            async def process_capture(
                self, pcm: bytes, *, sample_rate: int = 16000
            ) -> AecCaptureFrame:
                is_loud = pcm != _silence_pcm_40ms()
                rms = 5000 if is_loud else 10
                return AecCaptureFrame(
                    pcm16_16k=pcm,
                    engine="native_webrtc_apm",
                    reference_ready=False,
                    capture_peak=rms,
                    capture_rms=rms,
                    output_peak=rms,
                    output_rms=rms,
                    residual_echo_ratio=0.0,
                    erle_db=0.0,
                    residual_echo_likelihood=0.0,
                    voice_detected=is_loud,
                    suppressed=not is_loud,
                )

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=plat,
            loom=engine,
            go2rtc=bridge,
            event_bus=bus,
            aec_factory=_FakeAec,  # type: ignore[arg-type]
            mic_stream_factory=_mic,
        )
        orch._cached_greeting_pcm24k = b"\x01\x00" * 480
        try:
            ok, _ = await orch.start_session()
            assert ok is True
            assert orch._active is not None
            orch._active.barge_in.finish_assistant_playback()

            # 6 * 40ms = 240ms speech -> opens utterance (>= 200ms min_speech_ms)
            for _ in range(6):
                mic_q.put_nowait(_speech_pcm_40ms())
            # 3 * 40ms = 120ms pause -> triggers speculative peek when enabled
            for _ in range(3):
                mic_q.put_nowait(_silence_pcm_40ms())

            if enabled and resume_speech_during_peek:
                await asyncio.wait_for(peek_started.wait(), timeout=2.0)
                # Visitor resumes speaking while peek is in flight!
                mic_q.put_nowait(_speech_pcm_40ms())
                await asyncio.sleep(0.03)
                release_peek.set()
                await asyncio.sleep(0.05)
                # Now finish utterance with normal 480ms silence
                for _ in range(13):
                    mic_q.put_nowait(_silence_pcm_40ms())
            elif enabled:
                await asyncio.sleep(0.08)
                # For incomplete phrase, normal 480ms trailing silence is still required
                if score_turn_completeness(stt_text) < 0.75:
                    assert orch.event_bus.recent_events(limit=50)
                    for _ in range(10):
                        mic_q.put_nowait(_silence_pcm_40ms())
            else:
                for _ in range(10):
                    mic_q.put_nowait(_silence_pcm_40ms())

            for _ in range(40):
                if any(ev.event_type == "turn_completed" for ev in bus.recent_events(limit=50)):
                    break
                await asyncio.sleep(0.025)
            mic_q.put_nowait(None)
            peeks = [
                ev.to_dict() for ev in bus.recent_events(limit=50) if ev.event_type == "eou_peek"
            ]
            return stt_calls, peeks
        finally:
            await orch.stop_active_session(reason="done")
            await pool.close()
            await bridge.aclose()
            await engine.aclose()

    async def _run() -> None:
        # 1. Default OFF: exactly 1 STT call, zero peeks
        stt_off, peeks_off = await _run_scenario(
            enabled=False,
            stt_text="Package delivered.",
            resume_speech_during_peek=False,
        )
        assert stt_off == 1
        assert peeks_off == []

        # 2. ON + complete phrase: commits early and REUSES transcript (still only 1 STT call!)
        stt_on_ok, peeks_ok = await _run_scenario(
            enabled=True,
            stt_text="I have a package for you.",
            resume_speech_during_peek=False,
        )
        assert stt_on_ok == 1
        assert len(peeks_ok) == 1
        assert peeks_ok[0]["data"]["committed_early"] is True

        # 3. ON + incomplete phrase: does not commit early; waits for normal silence
        stt_inc, peeks_inc = await _run_scenario(
            enabled=True,
            stt_text="Hi I am here for the",
            resume_speech_during_peek=False,
        )
        assert stt_inc == 2
        assert len(peeks_inc) == 1
        assert peeks_inc[0]["data"]["committed_early"] is False

        # 4. ON + speech resumes during peek: drops stale peek cleanly & commits after normal silence
        stt_res, peeks_res = await _run_scenario(
            enabled=True,
            stt_text="Thanks very much.",
            resume_speech_during_peek=True,
            peek_delay_s=0.1,
        )
        assert stt_res == 2
        assert len(peeks_res) == 1
        assert peeks_res[0]["data"]["committed_early"] is False

    asyncio.run(_run())


@pytest.mark.parametrize("backend", ["loom", "rocm"])
def test_barge_in_checkpoint_rollback_on_loom_and_rocm(backend: str) -> None:
    seen_turn_bodies: list[dict[str, Any]] = []
    seen_headers: list[dict[str, str]] = []
    cancel_flag = False
    turn_idx = 0

    class _RollbackTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal cancel_flag, turn_idx
            if request.url.path == "/v1/chat/completions":
                body = json.loads((await request.aread()).decode("utf-8"))
                seen_headers.append(dict(request.headers))
                seen_turn_bodies.append(body)
                turn_idx += 1
                if turn_idx == 1:
                    # Emit one spoken clause (audio delivered) then barge-in cancels mid-stream
                    async def _sse_interrupt() -> AsyncIterator[bytes]:
                        nonlocal cancel_flag
                        yield (
                            b'data: {"choices":[{"delta":{"content":"Thanks for stopping by the front door today. "}}]}\n\n'
                        )
                        await asyncio.sleep(0.06)
                        cancel_flag = True
                        yield b'data: {"choices":[{"delta":{"content":"Unspoken tail clause."}}]}\n\n'
                        yield b"data: [DONE]\n\n"

                    return httpx.Response(
                        200,
                        headers={
                            "content-type": "text/event-stream",
                            "x-loom-checkpoint": "ckpt-dirty-must-rollback",
                        },
                        stream=_AsyncChunkStream(_sse_interrupt()),
                    )
                if turn_idx == 2:
                    # Next turn succeeds cleanly and must see <interrupted_prior_reply> once
                    sse = (
                        b'data: {"choices":[{"delta":{"content":"Of course, I will alert them."}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200,
                        headers={
                            "content-type": "text/event-stream",
                            "x-loom-checkpoint": "ckpt-clean-turn2",
                        },
                        content=sse,
                    )
                # Turn 3 must NOT still carry <interrupted_prior_reply>
                sse3 = (
                    b'data: {"choices":[{"delta":{"content":"Have a great day!"}}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    headers={
                        "content-type": "text/event-stream",
                        "x-loom-checkpoint": "ckpt-clean-turn3",
                    },
                    content=sse3,
                )
            if request.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"\x10\x00" * 960)
            raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        nonlocal cancel_flag
        engine: LoomConversationEngine
        if backend == "loom":
            cfg = Settings(inference_backend="loom", loom_lock_path=LOCK_PATH)
            engine = LoomConversationEngine(
                settings=cfg,
                lock=load_loom_lock(LOCK_PATH),
                http_transport=_RollbackTransport(),
            )
        else:
            cfg = Settings(inference_backend="rocm", rocm_lock_path=ROCM_LOCK_PATH)
            engine = RocmConversationEngine(
                settings=cfg,
                lock=load_rocm_lock(ROCM_LOCK_PATH),
                http_transport=_RollbackTransport(),
            )
        ctx = LoomSessionContext(
            session_id=f"rb-{backend}",
            loom_checkpoint="ckpt-pre",
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Hello!"},
            ],
        )
        pre_msgs = list(ctx.messages)
        delivered: list[bytes] = []
        res1 = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=1,
            is_cancelled=lambda: cancel_flag,
            on_tts_pcm24k=lambda c, _g: delivered.append(c),
            override_visitor_text="I have a parcel.",
        )
        assert res1.cancelled is True
        assert res1.barge_in_rolled_back is True
        assert res1.assistant_reply == ""
        assert delivered
        # Strictly rolled back messages & checkpoint!
        assert ctx.messages == pre_msgs
        assert ctx.loom_checkpoint == "ckpt-pre"
        assert "Thanks for stopping by" in ctx.interrupted_assistant_note
        assert "Unspoken tail" not in ctx.interrupted_assistant_note
        assert len(ctx.interrupted_assistant_note) <= 160

        # Turn 2 injects <interrupted_prior_reply> AND <interrupted_prior_visitor_utterance> once and clears both
        cancel_flag = False
        res2 = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=2,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            precomputed_transcript=("Actually it needs a signature.", 0.12),
        )
        assert res2.cancelled is False
        assert res2.barge_in_rolled_back is False
        assert res2.stt_latency_seconds == 0.12
        assert ctx.interrupted_assistant_note == ""
        assert ctx.interrupted_user_text == ""
        turn2_user = str(seen_turn_bodies[1]["messages"][-1]["content"])
        assert "<interrupted_prior_reply>" in turn2_user
        assert "Thanks for stopping by" in turn2_user
        assert (
            "<interrupted_prior_visitor_utterance>I have a parcel.</interrupted_prior_visitor_utterance>"
            in turn2_user
        )
        if backend == "loom":
            assert seen_headers[1].get("x-loom-checkpoint") == "ckpt-pre"

        # Turn 3 must NOT re-inject cleared interrupted notes
        await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=3,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="Thanks!",
        )
        turn3_user = str(seen_turn_bodies[2]["messages"][-1]["content"])
        assert "<interrupted_prior_reply>" not in turn3_user
        assert "<interrupted_prior_visitor_utterance>" not in turn3_user

        # Zero-spoken-clause rollback leaves interrupted_assistant_note empty
        pre_turn4_msgs = list(ctx.messages)
        pre_turn4_ckpt = ctx.loom_checkpoint
        res4 = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=4,
            is_cancelled=lambda: True,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="Never runs.",
        )
        assert res4.cancelled is True
        assert ctx.messages == pre_turn4_msgs
        assert ctx.loom_checkpoint == pre_turn4_ckpt
        assert ctx.interrupted_assistant_note == ""
        await engine.aclose()

    asyncio.run(_run())


def test_event_bus_ring_cap_drop_oldest_redaction_and_jsonl_error_safety(tmp_path: Path) -> None:
    log_file = tmp_path / "events.jsonl"
    bus = EventBus(max_events=3, subscriber_queue_size=2, event_log_path=str(log_file))
    q, history = bus.subscribe(replay=10)
    assert history == []

    for i in range(5):
        bus.emit(
            "turn_completed",
            session_id=f"s-{i}",
            zone_id="front_door",
            data={
                "idx": i,
                "first_audio_ms": 312.5,
                "api_key": "must-never-leak",
                "raw_audio_pcm": b"\x00\x01",
                "items": [b"raw", {"token": "secret", "keep": 1}],
                "msg": "Header Bearer sk-supersecret-123 and rtsp://admin:pw123@192.0.2.1/cam",
                "nested": {"authorization": "Bearer secret", "ok": True},
            },
        )
    bus.flush_log(timeout=1.0)
    # Ring buffer capped at 3; timing metric preserved; nested list/bytes/Bearer/URL auth scrubbed
    recent = bus.recent_events(limit=10)
    assert [ev.seq for ev in recent] == [3, 4, 5]
    assert recent[0].data["first_audio_ms"] == 312.5
    assert "api_key" not in recent[0].data
    assert "raw_audio_pcm" not in recent[0].data
    assert recent[0].data["items"] == [{"keep": 1}]
    assert "sk-supersecret-123" not in recent[0].data["msg"]
    assert "Bearer [REDACTED]" in recent[0].data["msg"]
    assert "pw123" not in recent[0].data["msg"]
    assert recent[0].data["nested"] == {"ok": True}

    # Slow subscriber dropped oldest 3 events non-blockingly and kept newest 2
    assert bus.dropped_count == 3
    assert [q.get_nowait().seq, q.get_nowait().seq] == [4, 5]
    bus.unsubscribe(q)

    # JSONL sink wrote all 5 redacted events off-loop
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 5
    assert all("api_key" not in line["data"] for line in lines)
    assert all(line["data"]["first_audio_ms"] == 312.5 for line in lines)

    # Unwritable JSONL path never crashes emit()
    bad_path = tmp_path / "dir_not_file"
    bad_path.mkdir()
    bad_bus = EventBus(event_log_path=str(bad_path))
    ev = bad_bus.emit("session_started", session_id="s-ok", zone_id="front_door")
    bad_bus.flush_log(timeout=0.5)
    assert ev.seq == 1


def test_observability_endpoints_auth_passive_mode_sse_and_voice_watch_cli() -> None:
    async def _run() -> None:
        cfg = Settings(
            passive_mode=True,
            event_api_token=SecretStr("obs-token"),
        )
        app = create_app(settings=cfg)
        bus: EventBus = app.state.event_bus
        bus.record_session_started(
            session_id="s-front",
            zone_id="front_door",
            trigger_reason="physical_button_edge",
        )
        bus.record_turn_completed(session_id="s-front", first_audio_seconds=0.412)
        bus.record_session_ended(session_id="s-front", reason="concierge_concluded")
        bus.emit("session_started", session_id="s-front", zone_id="front_door", data={"a": 1})
        bus.emit("session_started", session_id="s-gate", zone_id="side_gate", data={"a": 2})

        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 55555)),
                base_url="http://127.0.0.1",
            ) as client:
                # Auth enforced on both read-only endpoints
                assert (await client.get("/v1/sessions/recent")).status_code == 403
                assert (await client.get("/v1/events/stream")).status_code == 403

                auth = {"Authorization": "Bearer obs-token"}
                # Works even in PASSIVE_MODE=true!
                r_rec = await client.get("/v1/sessions/recent", headers=auth)
                assert r_rec.status_code == 200
                body = r_rec.json()
                assert body["active_session_id"] is None
                assert len(body["sessions"]) == 1
                assert body["sessions"][0]["session_id"] == "s-front"
                assert body["sessions"][0]["last_first_audio_ms"] == 412.0

                # Filtered SSE replay actually streams formatted id/event/data frames
                sse_route = next(
                    r for r in app.routes if getattr(r, "path", "") == "/v1/events/stream"
                )

                class _FakeReq:
                    async def is_disconnected(self) -> bool:
                        return True

                sse_resp = await sse_route.endpoint(  # type: ignore[attr-defined]
                    request=_FakeReq(),
                    session_id=None,
                    zone_id="side_gate",
                    replay=10,
                )
                assert sse_resp.media_type == "text/event-stream"
                chunks: list[str] = []
                async for part in sse_resp.body_iterator:
                    chunks.append(part.decode("utf-8") if isinstance(part, bytes) else str(part))
                joined = "".join(chunks)
                assert "event: session_started" in joined
                assert '"session_id":"s-gate"' in joined
                assert "s-front" not in joined
                # Subscriber cleanly removed after disconnect/completion
                assert bus.subscriber_count == 0

                # max_subscribers cap returns HTTP 503
                bus.max_subscribers = 1
                q_hold, _ = bus.subscribe(replay=0)
                try:
                    assert (await client.get("/v1/events/stream", headers=auth)).status_code == 503
                finally:
                    bus.unsubscribe(q_hold)
                    bus.max_subscribers = 16

                # Test EventBus subscribe replay filtering directly
                q_filt, hist = bus.subscribe(zone_id="side_gate", replay=10)
                assert len(hist) == 1
                assert hist[0].session_id == "s-gate"
                bus.unsubscribe(q_filt)

                # Confirm voice_watch helpers format output cleanly and parse CLI flags
                args = voice_watch.build_parser().parse_args(
                    ["--url", "http://127.0.0.1:8189", "--recent", "--zone", "side_gate", "--json"]
                )
                assert args.recent is True
                assert args.zone == "side_gate"
                assert args.json is True
                summary_text = voice_watch.format_recent_sessions(body)
                assert "s-front" in summary_text
                assert "fa_ms=412.0" in summary_text
                line = voice_watch.format_event_line(hist[0].to_dict())
                assert "session_started" in line
                assert "zone=side_gate" in line
                url = voice_watch._build_stream_url(
                    "http://127.0.0.1:8189/",
                    zone="side_gate",
                    session="s-gate",
                    replay=5,
                )
                assert "zone_id=side_gate" in url
                assert "session_id=s-gate" in url
                assert "replay=5" in url
        finally:
            await app.state.aec_pool.close()

    asyncio.run(_run())


def test_step2_barge_in_preserves_tool_boundary_and_live_greeting_preserves_image() -> None:
    notifications: list[str] = []
    step2_cancel = False
    call_idx = 0

    class _ToolRollbackTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal step2_cancel, call_idx
            if request.url.path == "/v1/chat/completions":
                call_idx += 1
                if call_idx == 1:
                    sse = (
                        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c_n1","type":"function",'
                        b'"function":{"name":"notify_occupants","arguments":"{\\"visitor_name\\":\\"Sam\\",\\"purpose\\":\\"Parcel\\"}"}}]}}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200,
                        headers={
                            "content-type": "text/event-stream",
                            "x-loom-checkpoint": "ckpt-after-step1",
                        },
                        content=sse,
                    )
                if call_idx == 2:

                    async def _step2_sse() -> AsyncIterator[bytes]:
                        nonlocal step2_cancel
                        yield b'data: {"choices":[{"delta":{"content":"I have notified them about your parcel. "}}]}\n\n'
                        await asyncio.sleep(0.05)
                        step2_cancel = True
                        yield b'data: {"choices":[{"delta":{"content":"Unspoken tail."}}]}\n\n'
                        yield b"data: [DONE]\n\n"

                    return httpx.Response(
                        200,
                        headers={"content-type": "text/event-stream"},
                        stream=_AsyncChunkStream(_step2_sse()),
                    )

                # Greeting barge-in test (call 3)
                async def _greet_sse() -> AsyncIterator[bytes]:
                    nonlocal step2_cancel
                    yield b'data: {"choices":[{"delta":{"content":"Welcome to the front door today! "}}]}\n\n'
                    await asyncio.sleep(0.05)
                    step2_cancel = True
                    yield b'data: {"choices":[{"delta":{"content":"How can I help?"}}]}\n\n'
                    yield b"data: [DONE]\n\n"

                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_AsyncChunkStream(_greet_sse()),
                )
            if request.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"\x10\x00" * 960)
            raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        nonlocal step2_cancel
        cfg = Settings(inference_backend="loom", loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=_ToolRollbackTransport(),
        )
        ctx = LoomSessionContext(session_id="tool-rb-1", loom_checkpoint="ckpt-pre")
        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=1,
            is_cancelled=lambda: step2_cancel,
            on_tts_pcm24k=lambda _c, _g: None,
            on_notification=lambda n: notifications.append(n.purpose),
            override_visitor_text="Hi, I am Sam with a parcel.",
        )
        assert res.cancelled is True
        assert res.barge_in_rolled_back is True
        assert notifications == ["Parcel"]
        assert ctx.notified_occupants is True
        assert ctx.interrupted_user_text == ""
        assert "notified them" in ctx.interrupted_assistant_note
        roles = [m["role"] for m in ctx.messages]
        assert roles == ["system", "user", "assistant", "tool", "assistant"]
        assert ctx.messages[2].get("tool_calls")
        assert ctx.messages[3]["name"] == "notify_occupants"
        assert ctx.messages[4]["content"] == "[notified; reply interrupted]"

        # Live vision greeting barge-in preserves the porch camera image turn
        step2_cancel = False
        greet_ctx = LoomSessionContext(session_id="greet-rb-1", loom_checkpoint="ckpt-0")
        g_res = await engine.run_live_vision_greeting(
            ctx=greet_ctx,
            snapshot_jpeg=b"\xff\xd8\xff\xe0img",
            person_detected=True,
            generation_id=1,
            is_cancelled=lambda: step2_cancel,
            on_tts_pcm24k=lambda _c, _g: None,
        )
        assert g_res.cancelled is True
        assert g_res.barge_in_rolled_back is True
        assert [m["role"] for m in greet_ctx.messages] == ["system", "user", "assistant"]
        assert any(
            isinstance(p, dict) and p.get("type") == "image_url"
            for p in greet_ctx.messages[1]["content"]
        )
        assert greet_ctx.loom_checkpoint == "ckpt-0"
        assert "Welcome to the front door" in greet_ctx.interrupted_assistant_note
        await engine.aclose()

    asyncio.run(_run())


def test_speculative_eou_peek_handles_http_error_empty_stt_and_concurrent_stop() -> None:
    async def _run() -> None:
        cfg = Settings(
            passive_mode=False,
            home_platform="standalone",
            inference_backend="loom",
            loom_lock_path=LOCK_PATH,
            aec_stream_delay_ms=0,
            speculative_eou_enabled=True,
        )
        mode = "http_500"

        def _handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/audio/transcriptions":
                if mode == "http_500":
                    return httpx.Response(500, text="boom")
                return httpx.Response(200, json={"text": "   "})
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        transport = httpx.MockTransport(_handler)
        plat = StandalonePlatform(settings=cfg)
        engine = LoomConversationEngine(
            settings=cfg, lock=load_loom_lock(LOCK_PATH), http_transport=transport
        )
        bridge = Go2RtcBridge(
            go2rtc_base_url=cfg.go2rtc_base_url,
            rtsp_url=cfg.go2rtc_rtsp_url,
            talk_stream=cfg.go2rtc_talk_stream,
            passive_mode=False,
            http_transport=transport,
            webrtc_session_factory=_FakeRtcPeer,
        )
        stop_mic = asyncio.Event()

        async def _idle_mic() -> AsyncIterator[bytes]:
            await stop_mic.wait()
            if False:
                yield b""

        class _NoopAec:
            stream_delay_ms = 0

            async def start(self) -> dict[str, Any]:
                return {}

            async def stop(self) -> None:
                return None

            async def reset(self, *, stream_delay_ms: int | None = None) -> None:
                return None

            async def process_capture(
                self, pcm: bytes, *, sample_rate: int = 16000
            ) -> AecCaptureFrame:
                return AecCaptureFrame(
                    pcm16_16k=pcm,
                    engine="native_webrtc_apm",
                    reference_ready=False,
                    capture_peak=0,
                    capture_rms=0,
                    output_peak=0,
                    output_rms=0,
                    residual_echo_ratio=0.0,
                    erle_db=0.0,
                    residual_echo_likelihood=0.0,
                    voice_detected=False,
                    suppressed=True,
                )

        orch = DoorbellOrchestrator(
            settings=cfg,
            ha=plat,
            loom=engine,
            go2rtc=bridge,
            aec_factory=_NoopAec,  # type: ignore[arg-type]
            mic_stream_factory=_idle_mic,
        )
        try:
            ok, _ = await orch.start_session()
            assert ok is True
            session = orch._active
            assert session is not None
            # 1. HTTP 500 during peek does not crash or start turn_task
            await orch._run_speculative_eou_peek(
                session=session,
                snap_epoch=1,
                snap_pcm=_speech_pcm_40ms(),
                snap_speech_ms=200,
                snap_silence_ms=160,
            )
            # 2. Empty STT during peek does not commit early
            mode = "empty"
            await orch._run_speculative_eou_peek(
                session=session,
                snap_epoch=1,
                snap_pcm=_speech_pcm_40ms(),
                snap_speech_ms=200,
                snap_silence_ms=160,
            )
            peeks = [
                ev for ev in orch.event_bus.recent_events(limit=10) if ev.event_type == "eou_peek"
            ]
            assert len(peeks) == 1
            assert peeks[0].data["committed_early"] is False
            # 3. Concurrent stop_active_session prevents _start_turn_task from spawning a zombie turn
            from home_voice_agent.barge_in import CompletedVisitorTurn

            await orch.stop_active_session(reason="concurrent_stop")
            await orch._start_turn_task(
                session,
                CompletedVisitorTurn(
                    pcm16_16k=_speech_pcm_40ms(),
                    duration_ms=40,
                    barge_in=False,
                    generation_id=1,
                ),
            )
            assert session.turn_task is None or session.turn_task.done()
        finally:
            stop_mic.set()
            await orch.stop_active_session(reason="done")
            await bridge.aclose()
            await engine.aclose()

    asyncio.run(_run())
