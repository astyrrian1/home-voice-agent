from __future__ import annotations

import asyncio
import contextlib
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from pydantic import SecretStr

from home_voice_agent.aec import AecCaptureFrame, WebRtcApmClient
from home_voice_agent.barge_in import FullDuplexBargeInController
from home_voice_agent.go2rtc_bridge import Go2RtcBridge
from home_voice_agent.ha_ws import HomeAssistantBridge
from home_voice_agent.loom_engine import LoomConversationEngine, LoomSessionContext
from home_voice_agent.loom_lock import load_loom_lock
from home_voice_agent.loom_text import (
    OccupantNotification,
    detect_verbal_notification_claim,
    extract_inline_tool_calls,
    extract_ready_clause,
    sanitize_tts_text,
)
from home_voice_agent.orchestrator import DoorbellOrchestrator, _ActiveDoorSession
from home_voice_agent.prompts import build_system_prompt, load_prompt_catalog
from home_voice_agent.settings import Settings
from home_voice_agent.speaker_queue import DoorbellSpeakerQueue

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "locks" / "loom-models.json"
DEV_WORKER = REPO_ROOT / "scripts" / "dev_aec_worker.py"


def _sine_pcm16(freq_hz: float, sample_rate: int, duration_ms: int, amplitude: int) -> bytes:
    n = sample_rate * duration_ms // 1000
    return b"".join(
        struct.pack("<h", round(amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)))
        for i in range(n)
    )


def _frame(pcm: bytes, *, rms: int, voice: bool = True, echo: float = 0.0) -> AecCaptureFrame:
    return AecCaptureFrame(
        pcm16_16k=pcm,
        engine="native_webrtc_apm",
        reference_ready=True,
        capture_peak=rms,
        capture_rms=rms,
        output_peak=rms,
        output_rms=rms,
        residual_echo_ratio=0.0,
        erle_db=20.0,
        residual_echo_likelihood=echo,
        voice_detected=voice,
        suppressed=not voice,
    )


def test_debiased_vision_prompt_and_raw_json_tool_leak_never_reaches_tts() -> None:
    catalog = load_prompt_catalog()
    vision_lower = catalog.vision_prefill_with_image.lower()
    assert "<untrusted_porch_camera_prefill>" in catalog.vision_prefill_with_image
    # Must NOT prime Gemma Vision to hallucinate packages or uniforms indoors
    assert "package" not in vision_lower
    assert "uniform" not in vision_lower

    sys_prompt = build_system_prompt(LoomSessionContext(session_id="sess-r10-prompt"))
    assert "never invent" in sys_prompt.lower() or "never assume" in sys_prompt.lower()

    # Exact Round 10 gen=5 raw JSON string emitted into delta.content (>110 chars with period)
    round10_json_leak = (
        '{"name":"notify_occupants","purpose":"Package delivery",'
        '"announcement":"A package delivery has arrived at fourteen hundred North Elm."} '
        "Please wait one moment."
    )
    # Streaming clause splitter MUST NOT split inside or across a JSON block before extraction
    clause, rem = extract_ready_clause(round10_json_leak)
    assert clause is None
    assert rem == round10_json_leak

    # Inline extractor must parse the notification AND strip the JSON cleanly
    stripped, notif, end_req = extract_inline_tool_calls(round10_json_leak)
    assert stripped == "Please wait one moment."
    assert notif is not None
    assert notif.purpose == "Package delivery"
    assert "fourteen hundred North Elm" in notif.announcement
    assert end_req is False

    # TTS sanitizer itself must never allow raw JSON tool objects through
    only_json = (
        '{"name":"notify_occupants","purpose":"Package delivery",'
        '"announcement":"A package delivery has arrived."}'
    )
    assert sanitize_tts_text(only_json) == ""

    # Token-truncated, single-quoted, or <|"|>-quoted malformed JSON tool leaks must ALSO strip & parse!
    truncated_leak = (
        'Wait one moment. {"name":"notify_occupants","purpose":"Urgent delivery",'
        '"announcement":"Delivery waiting at door'
    )
    assert sanitize_tts_text(truncated_leak) == "Wait one moment."
    t_stripped, t_notif, _ = extract_inline_tool_calls(truncated_leak)
    assert t_stripped == "Wait one moment."
    assert t_notif is not None
    assert t_notif.purpose == "Urgent delivery"

    gemma_quote_leak = (
        '{name:<|"|>notify_occupants<|"|>,purpose:<|"|>Service call<|"|>,'
        'announcement:<|"|>Technician at front door.<|"|>}'
    )
    assert sanitize_tts_text(gemma_quote_leak) == ""
    _, g_notif, _ = extract_inline_tool_calls(gemma_quote_leak)
    assert g_notif is not None
    assert g_notif.purpose == "Service call"

    assert (
        detect_verbal_notification_claim("I am notifying the resident of your arrival now.") is True
    )


def test_native_gemma4_two_step_tool_call_dispatches_ha_immediately_and_streams_contextual_reply() -> (
    None
):
    """Prove-It test for native Loom Gemma-4 tool loop (<tool_call|> EOS -> role='tool' -> spoken reply)."""
    chat_calls: list[tuple[dict[str, str], dict[str, Any]]] = []
    tts_inputs: list[str] = []
    timestamps: dict[str, float] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            headers = {k.lower(): v for k, v in request.headers.items()}
            chat_calls.append((headers, body))
            if len(chat_calls) == 1:
                # Step 1: Gemma emits native tool_calls with content=None and finish_reason="tool_calls"
                sse = (
                    b'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
                    b'data: {"choices":[{"delta":{"content":null,"tool_calls":[{"index":0,"id":"call_r10_0","type":"function","function":{"name":"notify_occupants","arguments":"{\\"announcement\\":\\"FedEx package delivery at the front door.\\",\\"purpose\\":\\"Package delivery\\",\\"affiliation\\":\\"FedEx\\"}"}}]},"finish_reason":null}]}\n\n'
                    b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    headers={
                        "content-type": "text/event-stream",
                        "x-loom-checkpoint": "ckpt-tool-1",
                    },
                    content=sse,
                )
            # Step 2: Engine sends assistant(tool_calls) + role="tool" on the SAME warm X-Loom-Session -> contextual speech!
            timestamps["step2_started"] = time.perf_counter()
            sse2 = (
                b'data: {"choices":[{"delta":{"content":"Thanks, please leave the package on the front bench."},"finish_reason":null}]}\n\n'
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream", "x-loom-checkpoint": "ckpt-tool-2"},
                content=sse2,
            )
        if request.url.path == "/v1/audio/speech":
            payload = json.loads(request.content.decode("utf-8"))
            tts_inputs.append(payload["input"])
            await asyncio.sleep(0.15)
            timestamps["tts_finished"] = time.perf_counter()
            return httpx.Response(200, content=b"\x10\x00" * 2400)
        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run() -> None:
        cfg = Settings(loom_lock_path=LOCK_PATH)
        engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(handler),
        )
        ctx = LoomSessionContext(session_id="sess-native-tool")
        notified: list[str] = []

        def _on_notify(n: OccupantNotification) -> None:
            timestamps["notified_at"] = time.perf_counter()
            notified.append(n.announcement)

        res = await engine.run_visitor_turn(
            ctx=ctx,
            pcm16_16k=b"",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            on_notification=_on_notify,
            override_visitor_text="Hi, FedEx dropping off a parcel.",
        )

        # Must have executed Step 1 (tool_calls) -> immediate HA callback -> Step 2 (role="tool" -> contextual reply)
        assert len(chat_calls) == 2
        step2_headers, step2_body = chat_calls[1]
        assert step2_headers.get("x-loom-session") == "sess-native-tool"
        assert step2_headers.get("x-loom-checkpoint") == "ckpt-tool-1"
        assert step2_body.get("tools")  # tools kept identical for 100% KV prefix match
        step2_msgs = step2_body["messages"]
        assert step2_msgs[-2]["role"] == "assistant"
        assert step2_msgs[-2]["tool_calls"][0]["id"] == "call_r10_0"
        assert step2_msgs[-1]["role"] == "tool"
        assert step2_msgs[-1]["tool_call_id"] == "call_r10_0"

        # HA notification fired right after Step 1 BEFORE Step 2 & outdoor TTS finished!
        assert notified == ["FedEx package delivery at the front door."]
        assert timestamps["notified_at"] <= timestamps["step2_started"]
        assert timestamps["notified_at"] < timestamps["tts_finished"]
        assert res.assistant_reply == "Thanks, please leave the package on the front bench."
        assert tts_inputs == ["Thanks, please leave the package on the front bench."]
        assert ctx.messages[-1] == {
            "role": "assistant",
            "content": "Thanks, please leave the package on the front bench.",
        }

        # Step-2 HTTP 500 failure must degrade gracefully to spoken fallback + preserve end_session_requested,
        # and mid-Step-2 asyncio.CancelledError must keep the executed tool boundary committed
        # with a minimal closed assistant placeholder (never stuck on role='tool').
        step2_mode = "http_500"
        step2_call_idx = 0

        async def resilience_handler(req: httpx.Request) -> httpx.Response:
            nonlocal step2_call_idx
            if req.url.path == "/v1/chat/completions":
                step2_call_idx += 1
                if step2_call_idx % 2 == 1:
                    sse = (
                        b'data: {"choices":[{"delta":{"content":null,"tool_calls":['
                        b'{"index":0,"id":"c1","type":"function","function":{"name":"notify_occupants","arguments":"{purpose:<|\\"|>Parcel<|\\"|>}"}},'
                        b'{"index":1,"id":"c2","type":"function","function":{"name":"end_session","arguments":"{}"}}'
                        b']},"finish_reason":"tool_calls"}]}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    return httpx.Response(
                        200, headers={"content-type": "text/event-stream"}, content=sse
                    )
                if step2_mode == "http_500":
                    return httpx.Response(500, text="loom transient step2 failure")
                await asyncio.sleep(10.0)
                return httpx.Response(200)
            if req.url.path == "/v1/audio/speech":
                return httpx.Response(200, content=b"\x08\x00" * 960)
            return httpx.Response(200, json={})

        res_engine = LoomConversationEngine(
            settings=cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=httpx.MockTransport(resilience_handler),
        )
        fallback_ctx = LoomSessionContext(session_id="sess-step2-500")
        fb_res = await res_engine.run_visitor_turn(
            ctx=fallback_ctx,
            pcm16_16k=b"",
            generation_id=1,
            is_cancelled=lambda: False,
            on_tts_pcm24k=lambda _c, _g: None,
            override_visitor_text="Left the parcel on the mat, goodbye!",
        )
        assert fb_res.notification is not None
        assert fb_res.end_session_requested is True
        assert fb_res.assistant_reply == ""
        assert fallback_ctx.messages[-1]["role"] == "assistant"

        step2_mode = "hang_cancel"
        cancel_ctx = LoomSessionContext(session_id="sess-step2-cancel")
        cancel_task = asyncio.create_task(
            res_engine.run_visitor_turn(
                ctx=cancel_ctx,
                pcm16_16k=b"",
                generation_id=2,
                is_cancelled=lambda: False,
                on_tts_pcm24k=lambda _c, _g: None,
                override_visitor_text="Hi, dropping off mail.",
            )
        )
        await asyncio.sleep(0.05)
        cancel_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cancel_task
        assert [m["role"] for m in cancel_ctx.messages] == [
            "system",
            "user",
            "assistant",
            "tool",
            "tool",
            "assistant",
        ]
        assert cancel_ctx.messages[-1]["content"] == "[notified; reply interrupted]"
        assert cancel_ctx.interrupted_assistant_note == ""
        await res_engine.aclose()
        await engine.aclose()

    asyncio.run(_run())


def test_echo_tail_1300ms_aec_lead_960ms_preroll_flush_continuous_aec_clock_and_self_echo_guard() -> (
    None
):
    cfg = Settings(loom_lock_path=LOCK_PATH)
    assert cfg.aec_render_lead_ms == 360
    assert cfg.post_playback_echo_tail_ms >= 1300

    # 1. finish_assistant_playback() purges echo-contaminated _pre_roll & _pending_frames and re-seeds clean silence
    ctrl = FullDuplexBargeInController()
    ctrl.begin_assistant_turn(echo_active=True)
    ctrl.set_echo_window_active(True, render_rms=3400.0)
    echo_marker = struct.pack("<h", 1485) * 640  # 40ms residual echo (<2200 barge floor)
    for _ in range(8):
        assert ctrl.process_frame(_frame(echo_marker, rms=1485, voice=True, echo=0.18)) is None
    assert any(pcm == echo_marker for pcm, _ in ctrl._pre_roll)

    ctrl.finish_assistant_playback()
    assert ctrl._pending_speech_ms == 0
    assert ctrl._pre_roll_total_ms >= 300
    # Zero echo frames survive in _pre_roll — every frame is pure digital silence!
    assert all(pcm == b"\x00" * len(pcm) for pcm, _ in ctrl._pre_roll)

    # 3. Orchestrator holds _recent_render_rms steady during in-flight go2rtc+doorbell camera tail (0..1100ms),
    #    and DoorbellSpeakerQueue preserves _delayed_render on flush_stale & clocks silence through AEC.
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        live_cfg = Settings(
            passive_mode=False,
            loom_lock_path=LOCK_PATH,
            ha_token=SecretStr("ha-local-token"),
            aec_stream_delay_ms=160,
            aec_worker_command=f"{sys.executable} {DEV_WORKER} --engine native_webrtc_apm --stream-delay-ms {{stream_delay_ms}}",
        )
        ha = HomeAssistantBridge(settings=live_cfg, http_transport=transport)
        go2rtc = Go2RtcBridge(
            go2rtc_base_url=live_cfg.go2rtc_base_url,
            rtsp_url=live_cfg.go2rtc_rtsp_url,
            talk_stream=live_cfg.go2rtc_talk_stream,
            passive_mode=True,
            http_transport=transport,
        )
        loom = LoomConversationEngine(
            settings=live_cfg,
            lock=load_loom_lock(LOCK_PATH),
            http_transport=transport,
        )
        orch = DoorbellOrchestrator(
            settings=live_cfg,
            ha=ha,
            loom=loom,
            go2rtc=go2rtc,
        )

        # Continuous AEC render clock across speech -> silence + _delayed_render preserved on flush_stale
        observed_render_frames = 0

        class _CountingAec:
            async def observe_render(self, pcm: bytes, sample_rate: int = 24000) -> None:
                nonlocal observed_render_frames
                _ = (pcm, sample_rate)
                observed_render_frames += 1

        q = DoorbellSpeakerQueue(
            session_id="aec-clock-check",
            aec=_CountingAec(),  # type: ignore[arg-type]
            pace_realtime=False,
            keepalive_silence=True,
            initial_silence_preroll_seconds=0.0,
            jitter_buffer_frames=0,
            aec_render_lead_ms=0,
        )
        q.enqueue_pcm24k(_sine_pcm16(440.0, 24000, 20, 4000), generation_id=1)
        it = q.iter_pcm24k_frames().__aiter__()
        _ = await it.__anext__()  # 1 speech frame
        _ = await it.__anext__()  # 1 keepalive silence frame -> MUST also advance AEC render clock!
        assert observed_render_frames == 2

        q._delayed_render.append((time.monotonic() + 0.96, b"\x10\x00" * 480))
        q.flush_stale(min_generation_id=2)
        assert len(q._delayed_render) == 1
        q.close()

        # _update_playback_state holds _recent_render_rms at 3500.0 at +500ms, decays at +1150ms, and finishes at +1310ms
        dummy_aec = WebRtcApmClient(
            command=live_cfg.aec_worker_command,
            stream_delay_ms=160,
            require_native_engine=True,
        )
        b_ctrl = FullDuplexBargeInController()
        b_ctrl.begin_assistant_turn(echo_active=True)
        b_ctrl.set_echo_window_active(True, render_rms=3500.0)
        q2 = DoorbellSpeakerQueue(session_id="tail-hold-2")
        sess = _ActiveDoorSession(
            session_id="tail-hold-2",
            trigger_event_id="ev-1",
            zone=orch.resolve_zone(None),
            bridge=orch.go2rtc,
            context=LoomSessionContext(session_id="tail-hold-2"),
            aec=dummy_aec,
            speaker_queue=q2,
            barge_in=b_ctrl,
        )
        sess.playback_empty_since = time.monotonic() - 0.50
        orch._update_playback_state(sess)
        assert b_ctrl.speaking_active is True
        assert b_ctrl.echo_window_active is True
        assert b_ctrl._recent_render_rms == 3500.0

        sess.playback_empty_since = time.monotonic() - 1.15
        orch._update_playback_state(sess)
        assert b_ctrl.speaking_active is True
        assert b_ctrl.echo_window_active is True
        assert b_ctrl._recent_render_rms == 2800.0

        sess.playback_empty_since = time.monotonic() - 1.38
        orch._update_playback_state(sess)
        assert b_ctrl.speaking_active is False
        assert b_ctrl.echo_window_active is False
        assert b_ctrl._recent_render_rms == 0.0

        # _drain_closing_utterance settles ~0.95s on normal close, and aborts immediately when door opens!
        ha.apply_state_snapshot(
            [
                {"entity_id": live_cfg.ha_enabled_entity, "state": "on"},
                {"entity_id": live_cfg.ha_door_sensor_entity, "state": "off"},
            ]
        )
        orch._active = sess
        gen_close = b_ctrl.begin_assistant_turn(echo_active=True)
        b_ctrl.set_echo_window_active(True, render_rms=3000.0)
        t_close = time.perf_counter()
        await orch._drain_closing_utterance(sess, gen_close)
        assert (time.perf_counter() - t_close) >= 0.85

        gen_abort = b_ctrl.begin_assistant_turn(echo_active=True)
        b_ctrl.set_echo_window_active(True, render_rms=3000.0)
        t_door = time.perf_counter()
        drain_task = asyncio.create_task(orch._drain_closing_utterance(sess, gen_abort))
        await asyncio.sleep(0.06)
        ha.apply_state_snapshot([{"entity_id": live_cfg.ha_door_sensor_entity, "state": "on"}])
        await drain_task
        assert (time.perf_counter() - t_door) < 0.35
        orch._active = None
        q2.close()
        await loom.aclose()
        await go2rtc.aclose()
        await ha.aclose()

    asyncio.run(_run())


def test_round11_no_got_it_parrot_fuzzy_greeting_echo_guard_and_legacy_wav_removed() -> None:
    from home_voice_agent.main import create_app

    # 1. System prompt must NOT contain canned 'Got it—' phrase or 'automated' identity
    rendered = build_system_prompt(LoomSessionContext(session_id="sess-r11"))
    assert "got it—" not in rendered.lower()
    assert "automated" not in rendered.lower()

    # 2. Legacy HTTP WAV fallback endpoint (/v1/audio/{session_id}.wav) is completely removed (404)
    async def _check_wav_removed() -> None:
        app = create_app(settings=Settings(passive_mode=True, loom_lock_path=LOCK_PATH))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.get("/v1/audio/door-ulaw.wav?token=anytoken123&codec=pcmu")
            assert resp.status_code == 404

    asyncio.run(_check_wav_removed())


def test_bare_tool_names_stripped_and_folks_inside_claim_detected() -> None:
    cleaned, notif, end_req = extract_inline_tool_calls("Got it, thank you. stay_silent")
    assert cleaned == "Got it, thank you."
    assert notif is None
    assert end_req is False

    assert (
        detect_verbal_notification_claim(
            "Got it, thank you. I'll let the folks inside know right away."
        )
        is True
    )
    assert (
        detect_verbal_notification_claim("I'm letting someone inside know you're here.") is True
    )
    assert detect_verbal_notification_claim("I'll let someone know right away.") is True
    assert detect_verbal_notification_claim("I'll let someone inside.") is False
